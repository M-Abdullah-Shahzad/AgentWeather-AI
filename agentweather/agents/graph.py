"""LangGraph workflow for forecasts, alerts, reports, drift and durable state."""

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from agentweather.agents.rules import ALERT_RULES, AUDIENCES, template_alert, template_report
from agentweather.config import Settings
from agentweather.feature_store.schemas import (
    AGENT_CALL_LOG,
    AGENT_FAILURE_LOG,
    ALERTS,
    FORECASTS,
    WEATHER_FEATURES,
    WEATHER_REPORTS,
)
from agentweather.feature_store.store import FeatureStore
from agentweather.features.schema import TS
from agentweather.monitoring.drift import (
    DriftResult,
    compare_data,
    record_drift,
)
from agentweather.monitoring.quality import assess_quality
from agentweather.training.dataset import FEATURES, prepare
from agentweather.training.inference import load_registered_champion
from agentweather.training.metrics import brier, primary, rmse
from agentweather.training.registry import LocalModelRegistry
from agentweather.training.targets import BY_NAME, TARGETS

log = logging.getLogger(__name__)


class WeatherState(TypedDict, total=False):
    run_id: str
    now: str
    previous_state: dict
    forecasts: list[dict]
    alerts: list[dict]
    report: str
    report_model: str
    report_fallback: bool
    report_created_at: str
    report_needed: bool
    drift_events: list[dict]
    drift_detected: bool
    data_quality: dict
    monitoring_notes: list[str]
    call_logs: list[dict]
    failure_logs: list[dict]
    persisted: bool


@dataclass
class AgentDependencies:
    settings: Settings
    store: FeatureStore
    forecast_provider: Callable[[pd.Timestamp, str], list[dict]] | None = None
    llm_call: Callable[[str, str], str] | None = None
    drift_checker: Callable[[pd.Timestamp], list[DriftResult]] | None = None
    dispatch: Callable[[], None] | None = None
    clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC")


def _utc_hour(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.floor("h")


def _run_id(now: pd.Timestamp) -> str:
    return f"agentweather-{now:%Y%m%dT%H00Z}"


def _forecast_from_champions(
    deps: AgentDependencies, now: pd.Timestamp, run_id: str
) -> list[dict]:
    features = deps.store.read(WEATHER_FEATURES)
    frame = prepare(features)
    usable = frame["window_complete"] & frame[FEATURES].notna().all(axis=1)
    origins = frame.index[usable]
    if not len(origins):
        raise ValueError("no complete feature row is available for inference")
    origin = origins[-1]
    forecasts = []
    model_root = f"{deps.settings.local_data_dir}/models"
    for target in TARGETS:
        model, entry = load_registered_champion(deps.settings, target.name, model_root)
        values = model.predict(frame, pd.DatetimeIndex([origin]))[0]
        if target.kind == "circular":
            directions = np.degrees(np.arctan2(values[:, 0], values[:, 1])) % 360
            values = directions[:, None]
        for horizon, output in enumerate(values, start=1):
            forecasts.append(
                {
                    "run_id": run_id,
                    "metric": target.name,
                    "target_ts": origin + pd.Timedelta(horizon, unit="h"),
                    "horizon": horizon,
                    "value": float(output[0]),
                    "forecast_at": now,
                    "model": entry["model"],
                    "model_version": str(entry.get("version", entry.get("run_id", "unknown"))),
                }
            )
    return forecasts


def _groq_call(settings: Settings, model: str, prompt: str) -> str:
    key = settings.groq_api_key.get_secret_value()
    if not key:
        raise RuntimeError("GROQ_API_KEY is unset")
    from langchain_groq import ChatGroq

    response = ChatGroq(
        model=model,
        api_key=key,
        timeout=settings.llm_timeout_seconds,
    ).invoke(prompt)
    text = response.content
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM returned an empty response")
    return text.strip()


def _llm_text(
    deps: AgentDependencies,
    state: WeatherState,
    agent: str,
    prompt: str,
    fallback: str,
) -> tuple[str, str, bool, list[dict], list[dict]]:
    call_logs, failure_logs = [], []
    models = (deps.settings.llm_model, deps.settings.llm_fallback_model)
    for attempt, model_name in enumerate(models, start=1):
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        call_id = str(
            uuid5(
                NAMESPACE_URL,
                f"{state['run_id']}:{agent}:{model_name}:{attempt}:{prompt_hash}",
            )
        )
        started = time.monotonic()
        try:
            response = (
                deps.llm_call(model_name, prompt)
                if deps.llm_call
                else _groq_call(deps.settings, model_name, prompt)
            )
            if not isinstance(response, str) or not response.strip():
                raise ValueError("LLM returned an empty response")
            call_logs.append(
                {
                    "call_id": call_id,
                    "called_at": _utc_hour(state["now"]),
                    "agent": agent,
                    "prompt": prompt,
                    "response": response.strip(),
                    "latency_ms": (time.monotonic() - started) * 1000,
                    "status": "ok",
                    "model": model_name,
                }
            )
            return response.strip(), model_name, False, call_logs, failure_logs
        except Exception as exc:  # provider boundary: log the failure without URL/key text
            call_logs.append(
                {
                    "call_id": call_id,
                    "called_at": _utc_hour(state["now"]),
                    "agent": agent,
                    "prompt": prompt,
                    "response": "",
                    "latency_ms": (time.monotonic() - started) * 1000,
                    "status": "error",
                    "model": model_name,
                }
            )
            failure_logs.append(
                {
                    "call_id": call_id,
                    "failed_at": _utc_hour(state["now"]),
                    "agent": agent,
                    "error_type": type(exc).__name__,
                    "message": f"{agent} provider attempt failed; details redacted",
                    "fallback_used": True,
                }
            )
            log.warning("%s provider attempt %d failed (%s)", agent, attempt, type(exc).__name__)
    return fallback, "template", True, call_logs, failure_logs


def _find_alert_contexts(forecasts: list[dict]) -> list[dict]:
    contexts = []
    for rule in ALERT_RULES:
        matches = [
            row
            for row in forecasts
            if row["metric"] == rule.metric and rule.matches(float(row["value"]))
        ]
        if not matches:
            continue
        row = min(matches, key=lambda item: item["target_ts"])
        contexts.append(
            {
                "metric": rule.metric,
                "value": float(row["value"]),
                "target_ts": row["target_ts"],
                "level": rule.level,
                "rule_id": rule.rule_id,
                "unit": rule.unit,
            }
        )
    return contexts


def _stable_alert_id(run_id: str, metric: str, rule_id: str, audience: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{run_id}:{metric}:{rule_id}:{audience}"))


def _data_drift_from_registry(deps: AgentDependencies, now: pd.Timestamp):
    if deps.settings.feature_store_backend == "local":
        registry = LocalModelRegistry(f"{deps.settings.local_data_dir}/models")
        candidates = [
            registry.current(target.name)
            for target in TARGETS
            if registry.current(target.name) is not None
        ]
    else:
        candidates = []
        for target in TARGETS:
            try:
                _, entry = load_registered_champion(
                    deps.settings, target.name, f"{deps.settings.local_data_dir}/models"
                )
                candidates.append(entry)
                break
            except KeyError:
                continue
    if not candidates:
        return [], ["no registered model reference distribution is available"]
    metadata = candidates[0].get("metadata", {})
    window = metadata.get("training_window", {})
    start, end = window.get("start"), window.get("end")
    if not start or not end:
        return [], ["registered model metadata has no training window"]
    features = deps.store.read(WEATHER_FEATURES)
    if features.empty:
        return [], ["no weather feature rows are available for drift checks"]
    features[TS] = pd.to_datetime(features[TS], utc=True)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    reference = features[(features[TS] >= start_ts) & (features[TS] <= end_ts)]
    current = features[(features[TS] > now - pd.Timedelta(7, unit="D")) & (features[TS] <= now)]
    current = current[current["window_complete"].astype(bool)]
    if len(reference) < 48 or len(current) < 2:
        return [], ["insufficient complete history for data drift comparison"]
    columns = [
        column
        for column in FEATURES
        if column in reference and column in current
        and reference[column].notna().sum() >= 2
        and current[column].notna().sum() >= 2
    ]
    if not columns:
        return [], ["no numeric features have enough values for drift comparison"]
    results = [
        compare_data(
            column,
            reference[column],
            current[column],
            psi_threshold=deps.settings.data_drift_psi_threshold,
        )
        for column in columns
    ]
    return results, []


def _model_drift_from_ledger(deps: AgentDependencies, now: pd.Timestamp):
    forecasts = deps.store.read(
        FORECASTS, now - pd.Timedelta(7, unit="D"), now
    )
    if forecasts.empty:
        return []
    features = deps.store.read(
        WEATHER_FEATURES, now - pd.Timedelta(7, unit="D"), now
    )
    if features.empty:
        return []
    features[TS] = pd.to_datetime(features[TS], utc=True)
    actuals = features.set_index(TS)
    results = []
    registry = LocalModelRegistry(f"{deps.settings.local_data_dir}/models")
    for target in TARGETS:
        entry = registry.current(target.name)
        if entry is None:
            continue
        metadata = entry.get("metadata", {})
        baseline = (
            metadata.get("validation", {}).get("overall", {}).get(primary(target))
        )
        if baseline is None or float(baseline) <= 0:
            continue
        rows = forecasts[
            (forecasts["metric"] == target.name)
            & (pd.to_datetime(forecasts["target_ts"], utc=True) <= now)
        ]
        if rows.empty:
            continue
        timestamps = pd.to_datetime(rows["target_ts"], utc=True)
        actual_column = "wind_dir_deg" if target.kind == "circular" else target.columns[0]
        matched = rows.assign(actual=timestamps.map(actuals[actual_column]))
        matched = matched.dropna(subset=["actual", "value"])
        if len(matched) < 2:
            continue
        y = matched["actual"].to_numpy(dtype="float64")
        prediction = matched["value"].to_numpy(dtype="float64")
        if target.kind == "probability":
            score = brier(y, prediction)
        elif target.kind == "circular":
            delta = np.abs((prediction - y + 180.0) % 360.0 - 180.0)
            score = float(delta.mean())
        else:
            score = rmse(y, prediction)
        ratio = score / float(baseline)
        results.append(
            DriftResult(
                metric=target.name,
                drift_type="model",
                score=ratio,
                threshold=deps.settings.model_drift_ratio_threshold,
                drifted=ratio >= deps.settings.model_drift_ratio_threshold,
                detail={
                    "recent_score": score,
                    "validation_score": float(baseline),
                    "n": int(len(matched)),
                },
            )
        )
    return results


def _dispatch_retraining(deps: AgentDependencies, now: pd.Timestamp) -> None:
    if deps.dispatch:
        deps.dispatch()
        return
    token = deps.settings.gh_dispatch_token.get_secret_value()
    if not token:
        raise RuntimeError("GH_DISPATCH_TOKEN is unset")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", deps.settings.gh_repository):
        raise ValueError("GH_REPOSITORY must be owner/repository")
    response = requests.post(
        f"https://api.github.com/repos/{deps.settings.gh_repository}/dispatches",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={
            "event_type": "drift-detected",
            "client_payload": {"triggered_at": now.isoformat()},
        },
        timeout=10,
    )
    if response.status_code != 204:
        raise RuntimeError(f"GitHub repository dispatch returned HTTP {response.status_code}")


def build_weather_graph(deps: AgentDependencies):
    def load_state(state: WeatherState) -> dict:
        now = _utc_hour(state.get("now", deps.clock()))
        run_id = state.get("run_id") or _run_id(now)
        previous = deps.store.read(
            FORECASTS, now - pd.Timedelta(24, unit="h"), now + pd.Timedelta(24, unit="h")
        )
        previous_state = {}
        if not previous.empty:
            previous = previous.sort_values("forecast_at")
            encoded = previous.iloc[-1]["shared_state"]
            if encoded:
                previous_state = json.loads(encoded)
        return {
            "now": now.isoformat(),
            "run_id": run_id,
            "previous_state": previous_state,
            "call_logs": [],
            "failure_logs": [],
            "monitoring_notes": [],
        }

    def forecast_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        provider = deps.forecast_provider or (
            lambda t, run: _forecast_from_champions(deps, t, run)
        )
        forecasts = provider(now, state["run_id"])
        if not forecasts:
            raise ValueError("forecast provider returned no forecast rows")
        normalized = []
        seen = set()
        for row in forecasts:
            metric = row.get("metric")
            if metric not in BY_NAME:
                raise ValueError(f"forecast provider returned unknown metric: {metric}")
            target_ts = pd.Timestamp(row["target_ts"])
            target_ts = (
                target_ts.tz_localize("UTC")
                if target_ts.tzinfo is None
                else target_ts.tz_convert("UTC")
            )
            horizon = int(row["horizon"])
            value = float(row["value"])
            if not 1 <= horizon <= 24 or not np.isfinite(value):
                raise ValueError("forecast horizon/value is invalid")
            target = BY_NAME[metric]
            lower, upper = (
                (0.0, 360.0)
                if target.kind == "circular"
                else (target.lower, target.upper)
            )
            if (lower is not None and value < lower) or (upper is not None and value > upper):
                raise ValueError(f"forecast value is outside physical range for {metric}")
            key = (metric, target_ts)
            if key in seen:
                raise ValueError(f"duplicate forecast key: {metric} {target_ts}")
            seen.add(key)
            normalized.append(
                {
                    "run_id": state["run_id"],
                    "metric": metric,
                    "target_ts": target_ts,
                    "horizon": horizon,
                    "value": value,
                    "forecast_at": now,
                    "model": str(row.get("model", "unknown")),
                    "model_version": str(row.get("model_version", "unknown")),
                    "shared_state": "",
                }
            )
        return {"forecasts": normalized}

    def alert_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        contexts = _find_alert_contexts(state["forecasts"])
        alerts, calls, failures = [], [], []
        for context in contexts:
            for audience in AUDIENCES:
                prompt = (
                    "Write one concise weather alert for the specified audience. "
                    "Use only the supplied metric, value, time, and rule. Do not invent "
                    "conditions, impacts, locations, or advice.\n"
                    f"Audience: {audience}\n"
                    f"Metric: {context['metric']}; value: {context['value']} {context['unit']}; "
                    f"time: {context['target_ts']}; rule: {context['rule_id']}."
                )
                fallback = template_alert(
                    context["metric"],
                    context["value"],
                    context["unit"],
                    str(context["target_ts"]),
                    audience,
                    context["rule_id"],
                )
                text, _, _, new_calls, new_failures = _llm_text(
                    deps, state, "alert", prompt, fallback
                )
                calls.extend(new_calls)
                failures.extend(new_failures)
                alert_id = _stable_alert_id(
                    state["run_id"], context["metric"], context["rule_id"], audience
                )
                alerts.append(
                    {
                        "alert_id": alert_id,
                        "created_at": now,
                        "metric": context["metric"],
                        "level": context["level"],
                        "audience": audience,
                        "message": text,
                        "rule_id": context["rule_id"],
                    }
                )
        local_hour = now.tz_convert(deps.settings.timezone).hour
        return {
            "alerts": alerts,
            "report_needed": bool(alerts) or local_hour == 6,
            "call_logs": state["call_logs"] + calls,
            "failure_logs": state["failure_logs"] + failures,
        }

    def report_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        city = deps.settings.city_name or "the configured city"
        fallback = template_report(state["forecasts"], state["alerts"], city)
        prompt = (
            "Write a concise news-style weather summary using only the verified "
            "forecast rows and alerts below. Do not add unsupported values or claims.\n"
            f"City: {city}\n"
            f"Forecast rows: {json.dumps(state['forecasts'], default=str)}\n"
            f"Alerts: {json.dumps(state['alerts'], default=str)}"
        )
        text, model_name, used_fallback, calls, failures = _llm_text(
            deps, state, "weather_report", prompt, fallback
        )
        return {
            "report": text,
            "report_model": model_name,
            "report_fallback": used_fallback,
            "report_created_at": now.isoformat(),
            "call_logs": state["call_logs"] + calls,
            "failure_logs": state["failure_logs"] + failures,
        }

    def drift_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        results, notes = [], []
        if deps.drift_checker:
            results.extend(deps.drift_checker(now))
        else:
            data_results, data_notes = _data_drift_from_registry(deps, now)
            results.extend(data_results)
            results.extend(_model_drift_from_ledger(deps, now))
            notes.extend(data_notes)
        triggered = [result for result in results if result.drifted]
        actions = {}
        dispatch_attempted = False
        for result in triggered:
            key = (result.metric, result.drift_type)
            if result.drift_type != "model":
                actions[key] = "logged"
                continue
            if dispatch_attempted:
                actions[key] = "retraining_already_requested"
                continue
            dispatch_attempted = True
            try:
                _dispatch_retraining(deps, now)
                actions[key] = "retraining_requested"
            except Exception as exc:  # dispatch boundary; preserve event and expose outcome
                actions[key] = "dispatch_failed"
                notes.append(f"retraining dispatch failed ({type(exc).__name__})")
                log.error("retraining dispatch failed (%s)", type(exc).__name__)
        record_drift(deps.store, triggered, now, actions=actions)
        features = deps.store.read(WEATHER_FEATURES, now - pd.Timedelta(24, unit="h"), now)
        quality = assess_quality(features, now=now).to_dict() if not features.empty else {
            "healthy": False,
            "stale": True,
            "reason": "no recent feature rows",
        }
        return {
            "drift_events": [
                {
                    **result.__dict__,
                    "action_taken": actions.get((result.metric, result.drift_type), "stable"),
                }
                for result in results
            ],
            "drift_detected": bool(triggered),
            "data_quality": quality,
            "monitoring_notes": state["monitoring_notes"] + notes,
        }

    def persist_state(state: WeatherState) -> dict:
        shared = {
            "run_id": state["run_id"],
            "alerts": state.get("alerts", []),
            "report": state.get("report"),
            "drift_events": state.get("drift_events", []),
            "data_quality": state.get("data_quality", {}),
            "monitoring_notes": state.get("monitoring_notes", []),
            "previous_state": state.get("previous_state", {}),
            "call_ids": [row["call_id"] for row in state.get("call_logs", [])],
            "failure_ids": [row["call_id"] for row in state.get("failure_logs", [])],
        }
        rows = [
            {**row, "shared_state": json.dumps(shared, default=str, allow_nan=False)}
            for row in state["forecasts"]
        ]
        deps.store.insert(FORECASTS, pd.DataFrame(rows))
        if state.get("alerts"):
            deps.store.insert(ALERTS, pd.DataFrame(state["alerts"]))
        if state.get("report") is not None:
            deps.store.insert(
                WEATHER_REPORTS,
                pd.DataFrame(
                    [
                        {
                            "report_id": state["run_id"],
                            "created_at": _utc_hour(state["now"]),
                            "text": state["report"],
                            "model": state["report_model"],
                            "fallback": state["report_fallback"],
                        }
                    ]
                ),
            )
        if state.get("call_logs"):
            deps.store.insert(AGENT_CALL_LOG, pd.DataFrame(state["call_logs"]))
        if state.get("failure_logs"):
            deps.store.insert(AGENT_FAILURE_LOG, pd.DataFrame(state["failure_logs"]))
        return {"persisted": True}

    builder = StateGraph(WeatherState)
    builder.add_node("load_state", load_state)
    builder.add_node("forecast_agent", forecast_agent)
    builder.add_node("alert_agent", alert_agent)
    builder.add_node("report_agent", report_agent)
    builder.add_node("drift_agent", drift_agent)
    builder.add_node("persist_state", persist_state)
    builder.add_edge(START, "load_state")
    builder.add_edge("load_state", "forecast_agent")
    builder.add_edge("forecast_agent", "alert_agent")
    builder.add_conditional_edges(
        "alert_agent",
        lambda state: "report_agent" if state["report_needed"] else "drift_agent",
        {"report_agent": "report_agent", "drift_agent": "drift_agent"},
    )
    builder.add_edge("report_agent", "drift_agent")
    builder.add_edge("drift_agent", "persist_state")
    builder.add_edge("persist_state", END)
    return builder.compile()


def run_weather_graph(
    settings: Settings,
    store: FeatureStore,
    now: pd.Timestamp | None = None,
    **dependencies,
) -> WeatherState:
    current = _utc_hour(now if now is not None else pd.Timestamp.now(tz="UTC"))
    deps = AgentDependencies(settings=settings, store=store, **dependencies)
    return build_weather_graph(deps).invoke(
        {"run_id": _run_id(current), "now": current.isoformat()}
    )
