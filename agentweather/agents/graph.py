"""LangGraph workflow for forecasts, alerts, reports, drift and durable state.

Runs share state through the Forecast Ledger: each run stores one compact JSON document
(active hazards, last report time, drift and data quality) on its first forecast row,
and the next run reads the newest one. A run never embeds an earlier run's state.
"""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypedDict
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from agentweather.agents.groq_free import LlmReply
from agentweather.agents.llm import LlmResult, call_with_fallback, same_numbers
from agentweather.agents.rules import (
    ALERT_RULES,
    AUDIENCES,
    RULE_NAMES,
    describe_value,
    forecast_digest,
    format_time,
    possible_limit,
    template_alert,
    template_report,
)
from agentweather.config import Settings
from agentweather.feature_store.schemas import (
    AGENT_CALL_LOG,
    AGENT_FAILURE_LOG,
    ALERTS,
    DRIFT_LOG,
    FORECASTS,
    WEATHER_FEATURES,
    WEATHER_REPORTS,
)
from agentweather.feature_store.store import FeatureStore
from agentweather.features.engineering import BASE_COLS
from agentweather.features.schema import TS
from agentweather.monitoring.drift import DriftResult, record_drift, seasonal_data_drift
from agentweather.monitoring.quality import assess_quality
from agentweather.training.confidence import confidence, typical_error
from agentweather.training.dataset import prepare, usable
from agentweather.training.inference import load_registered_champion
from agentweather.training.metrics import brier, primary, rmse
from agentweather.training.targets import BY_NAME, TARGETS, Target

log = logging.getLogger(__name__)

HOUR = pd.Timedelta(1, unit="h")
DAILY_REPORT_HOUR = 6  # local time
# Matured forecasts needed before recent error is compared with validation error
MIN_MATURED_FORECASTS = 24
TRAINING_WORKFLOW = "training-pipeline.yml"


class StaleFeaturesError(RuntimeError):
    """The newest usable feature row is too old to forecast the next 24 hours from."""


class WeatherState(TypedDict, total=False):
    run_id: str
    now: str
    previous_state: dict
    forecasts: list[dict]
    alerts: list[dict]  # alerts newly issued by this run
    active_alerts: dict[str, dict]  # every ongoing hazard, by rule
    last_report_at: str | None
    report: str
    report_model: str
    report_fallback: bool
    report_created_at: str
    report_needed: bool
    drift_events: list[dict]
    drift_detected: bool
    data_quality: dict
    failed_metrics: dict[str, str]  # metrics without a forecast this run, and why
    monitoring_notes: list[str]
    call_logs: list[dict]
    failure_logs: list[dict]
    persisted: bool


@dataclass
class AgentDependencies:
    settings: Settings
    store: FeatureStore
    forecast_provider: Callable[[pd.Timestamp, str], list[dict]] | None = None
    llm_call: Callable[[str, str], str | LlmReply] | None = None
    drift_checker: Callable[[pd.Timestamp], list[DriftResult]] | None = None
    dispatch: Callable[[], None] | None = None
    notify: Callable[[str, str], None] | None = None  # (title, body) to the team
    refresh: bool = False  # announce ongoing hazards and write the report again now
    clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC")
    # Champions loaded this run, so Hopsworks models are downloaded once per run
    champions: dict[str, tuple[Any, dict]] = field(default_factory=dict)
    failed_metrics: dict[str, str] = field(default_factory=dict)


def _utc_hour(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.floor("h")


def _run_id(now: pd.Timestamp) -> str:
    return f"agentweather-{now:%Y%m%dT%H00Z}"


def _champion(deps: AgentDependencies, target: str) -> tuple[Any, dict] | None:
    """(model, registry entry) from the configured backend, or None when the metric has no
    model that loads. One bad model must not take the other forecasts down with it."""
    if target not in deps.champions and target not in deps.failed_metrics:
        try:
            deps.champions[target] = load_registered_champion(
                deps.settings, target, f"{deps.settings.local_data_dir}/models"
            )
        except Exception as exc:  # any storage or unpickling error: skip this metric
            log.error("model for %s cannot be loaded (%s)", target, type(exc).__name__)
            reason = "no model is registered" if isinstance(exc, KeyError) else (
                f"the model cannot be loaded ({type(exc).__name__})"
            )
            deps.failed_metrics[target] = reason
    return deps.champions.get(target)


def _predict(model: Any, target: Target, frame: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    """24 forecast values; an error when any of them is missing."""
    values = model.predict(frame, pd.DatetimeIndex([origin]))[0]
    if target.kind == "circular":
        values = (np.degrees(np.arctan2(values[:, 0], values[:, 1])) % 360)[:, None]
    values = np.asarray(values[:, 0], dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("the model returned missing values")
    return values


def _version(entry: dict) -> str:
    return str(entry.get("version", entry.get("run_id", "unknown")))


def _forecast_from_champions(
    deps: AgentDependencies, now: pd.Timestamp, run_id: str
) -> list[dict]:
    features = deps.store.read(WEATHER_FEATURES)
    frame = prepare(features)
    frame = frame[frame.index <= now]
    origins = frame.index[usable(frame)]
    if not len(origins):
        raise StaleFeaturesError("no complete feature row is available for inference")
    origin = origins[-1]
    age = (now - origin) / HOUR
    if age > deps.settings.max_feature_age_hours:
        raise StaleFeaturesError(
            f"newest complete feature row is {age:.0f} h old ({origin:%Y-%m-%d %H:00} UTC); "
            f"the limit is {deps.settings.max_feature_age_hours} h. Run 'ingest' first."
        )
    forecasts = []
    for target in TARGETS:
        champion = _champion(deps, target.name)
        if champion is None:
            continue
        model, entry = champion
        try:
            values = _predict(model, target, frame, origin)
        except Exception as exc:  # model boundary: the other metrics still go out
            log.error("forecast of %s failed (%s)", target.name, type(exc).__name__)
            deps.failed_metrics[target.name] = f"the forecast failed ({type(exc).__name__})"
            continue
        metadata = entry.get("metadata", {})
        trust = confidence(target, metadata)
        for horizon, value in enumerate(values, start=1):
            target_ts = origin + pd.Timedelta(horizon, unit="h")
            if target_ts < now:  # already over when the origin lags a few hours
                continue
            forecasts.append(
                {
                    "run_id": run_id,
                    "metric": target.name,
                    "target_ts": target_ts,
                    "horizon": horizon,
                    "value": float(value),
                    "confidence": trust,
                    "typical_error": typical_error(target, metadata, horizon),
                    "forecast_at": now,
                    "model": entry["model"],
                    "model_version": _version(entry),
                }
            )
    if not forecasts:
        raise RuntimeError(
            "no model could produce a forecast: "
            + "; ".join(f"{metric}: {why}" for metric, why in deps.failed_metrics.items())
        )
    return forecasts


def _find_alert_contexts(forecasts: list[dict]) -> list[dict]:
    """The first hour that calls for an alert, for every rule."""
    contexts = []
    for rule in ALERT_RULES:
        matches = [
            row
            for row in forecasts
            if row["metric"] == rule.metric and rule.warns(float(row["value"]))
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
            }
        )
    return contexts


def _stable_alert_id(run_id: str, metric: str, rule_id: str, audience: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{run_id}:{metric}:{rule_id}:{audience}"))


def _report_due(now: pd.Timestamp, last_report_at: str | None, timezone: str) -> bool:
    """True from 06:00 local time until a report has been written since then, so a late
    or skipped scheduled run still produces the daily report."""
    local = now.tz_convert(timezone)
    if local.hour < DAILY_REPORT_HOUR:
        return False
    due_since = local.normalize() + pd.Timedelta(DAILY_REPORT_HOUR, unit="h")
    return last_report_at is None or pd.Timestamp(last_report_at) < due_since


def latest_shared_state(store: FeatureStore, now: pd.Timestamp) -> dict:
    """State saved by the newest run of the last 24 h, or {}."""
    day = pd.Timedelta(24, unit="h")
    ledger = store.read(FORECASTS, now - day, now + day)
    if ledger.empty:
        return {}
    made = pd.to_datetime(ledger["forecast_at"], utc=True)
    saved = ledger[(made <= now) & (made > now - day) & ledger["shared_state"].fillna("").ne("")]
    if saved.empty:
        return {}
    return json.loads(saved.sort_values("forecast_at").iloc[-1]["shared_state"])


def _data_drift(deps: AgentDependencies, now: pd.Timestamp):
    window = None
    for target in TARGETS:
        champion = _champion(deps, target.name)
        if champion is None:
            continue
        _, entry = champion
        window = entry.get("metadata", {}).get("training_window", {})
        break
    if window is None:
        return [], ["no registered model reference distribution is available"]
    if not window.get("start") or not window.get("end"):
        return [], ["registered model metadata has no training window"]
    features = deps.store.read(WEATHER_FEATURES)
    if features.empty:
        return [], ["no weather feature rows are available for drift checks"]
    # Base signals only: lags and rolling means repeat them, and calendar features
    # (hour, month, ...) differ from the training year by construction.
    return seasonal_data_drift(
        prepare(features)[BASE_COLS],
        BASE_COLS,
        now,
        pd.Timestamp(window["start"]),
        pd.Timestamp(window["end"]),
        deps.settings.data_drift_threshold,
    )


def _model_drift_from_ledger(deps: AgentDependencies, now: pd.Timestamp) -> list[DriftResult]:
    """Last week's forecast error of each current champion vs its validation error."""
    week = pd.Timedelta(7, unit="D")
    forecasts = deps.store.read(FORECASTS, now - week, now)
    features = deps.store.read(WEATHER_FEATURES, now - week, now)
    if forecasts.empty or features.empty:
        return []
    actuals = features.assign(**{TS: pd.to_datetime(features[TS], utc=True)}).set_index(TS)
    results = []
    for target in TARGETS:
        champion = _champion(deps, target.name)
        if champion is None:
            continue
        _, entry = champion
        overall = entry.get("metadata", {}).get("validation", {}).get("overall", {})
        baseline = overall.get(primary(target))
        if baseline is None or float(baseline) <= 0:
            continue
        # Only the current version: after retraining, the old model's errors say nothing
        rows = forecasts[
            (forecasts["metric"] == target.name)
            & (forecasts["model_version"] == _version(entry))
        ]
        # Imputed observations are estimates, not the truth to score against
        observed = actuals[(actuals["imputed_flags"].astype("int64") & target.input_bits) == 0]
        column = "wind_dir_deg" if target.kind == "circular" else target.columns[0]
        truth = (
            np.degrees(np.arctan2(observed["wind_dir_sin"], observed["wind_dir_cos"])) % 360
            if column == "wind_dir_deg"
            else observed[column]
        )
        matched = rows.assign(actual=pd.to_datetime(rows["target_ts"], utc=True).map(truth))
        matched = matched.dropna(subset=["actual", "value"])
        if len(matched) < MIN_MATURED_FORECASTS:
            continue
        y = matched["actual"].to_numpy(dtype="float64")
        prediction = matched["value"].to_numpy(dtype="float64")
        if target.kind == "probability":
            score = brier(y, prediction)
        elif target.kind == "circular":
            score = float(np.abs((prediction - y + 180.0) % 360.0 - 180.0).mean())
        else:
            score = rmse(y, prediction)
        ratio = score / float(baseline)
        threshold = deps.settings.model_drift_ratio_threshold
        results.append(
            DriftResult(
                metric=target.name,
                drift_type="model",
                score=ratio,
                threshold=threshold,
                drifted=ratio >= threshold,
                detail={
                    "recent_score": score,
                    "validation_score": float(baseline),
                    "n": int(len(matched)),
                },
            )
        )
    return results


def _github(deps: AgentDependencies, path: str, payload: dict, expected: tuple[int, ...]) -> None:
    """POST to this repository's GitHub API. In Actions the token is the workflow's own
    short-lived one, limited to the permissions the workflow declares."""
    token = deps.settings.gh_dispatch_token.get_secret_value()
    if not token:
        raise RuntimeError("GH_DISPATCH_TOKEN is unset")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", deps.settings.gh_repository):
        raise ValueError("GH_REPOSITORY must be owner/repository")
    response = requests.post(
        f"https://api.github.com/repos/{deps.settings.gh_repository}/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json=payload,
        timeout=10,
    )
    if response.status_code not in expected:
        raise RuntimeError(f"GitHub returned HTTP {response.status_code} for {path}")


def _dispatch_retraining(deps: AgentDependencies) -> None:
    if deps.dispatch:
        deps.dispatch()
        return
    _github(
        deps,
        f"actions/workflows/{TRAINING_WORKFLOW}/dispatches",
        {"ref": deps.settings.gh_ref, "inputs": {"mode": "full"}},
        (200, 204),
    )


def _notify_team(deps: AgentDependencies, now: pd.Timestamp, reasons: list[DriftResult]) -> None:
    """Tell the team by opening a GitHub issue, which notifies everyone watching."""
    title = f"Drift detected: retraining requested ({now:%Y-%m-%d %H:%M} UTC)"
    rows = [
        f"| {r.metric} | {r.drift_type} | {r.score:.3f} | {r.threshold:.3f} |" for r in reasons
    ]
    body = "\n".join(
        [
            "AgentWeather found drift and started the training pipeline. The new models "
            "replace the current ones only if they score better on validation.",
            "",
            "| Metric | Type | Score | Limit |",
            "|---|---|---|---|",
            *rows,
            "",
            "Next step: check the training run, then close this issue.",
        ]
    )
    if deps.notify:
        deps.notify(title, body)
    elif not deps.dispatch:  # a replaced dispatch never reaches GitHub, nor does this
        _github(deps, "issues", {"title": title, "body": body}, (201,))


def _retraining_actions(
    deps: AgentDependencies, now: pd.Timestamp, triggered: list[DriftResult]
) -> tuple[dict[tuple[str, str], str], list[str]]:
    """Request at most one retraining per cooldown period and say what was done.

    Any model drift requests it; data drift does once several signals drift together
    (a single unusual signal is usually just weather)."""
    actions = {(r.metric, r.drift_type): "logged" for r in triggered}
    data = [r for r in triggered if r.drift_type == "data"]
    reasons = [r for r in triggered if r.drift_type == "model"]
    if len(data) >= deps.settings.data_drift_retrain_signals:
        reasons += data
    if not reasons:
        return actions, []
    keys = [(r.metric, r.drift_type) for r in reasons]
    cooldown = pd.Timedelta(deps.settings.retrain_cooldown_hours, unit="h")
    recent = deps.store.read(DRIFT_LOG, now - cooldown, now)
    recent = recent[recent["action_taken"] == "retraining_requested"]
    if not recent.empty:
        # A re-run of the requesting hour keeps that event's action on record
        this_hour = recent[pd.to_datetime(recent["observed_at"], utc=True) == now]
        own = set(zip(this_hour["metric"], this_hour["drift_type"], strict=True))
        actions |= {k: "retraining_requested" if k in own else "retraining_cooldown" for k in keys}
        return actions, []
    try:
        _dispatch_retraining(deps)
    except Exception as exc:  # dispatch boundary; preserve event and expose outcome
        log.error("retraining dispatch failed (%s)", type(exc).__name__)
        actions |= dict.fromkeys(keys, "dispatch_failed")
        return actions, [f"retraining dispatch failed ({type(exc).__name__})"]
    actions |= dict.fromkeys(keys, "retraining_requested")
    try:
        _notify_team(deps, now, reasons)
    except Exception as exc:  # retraining is already running; only the message is missing
        log.error("team notification failed (%s)", type(exc).__name__)
        return actions, [f"team notification failed ({type(exc).__name__})"]
    return actions, []


def build_weather_graph(deps: AgentDependencies):
    def ask(state: WeatherState, agent: str, prompt: str, fallback: str, check=None) -> LlmResult:
        return call_with_fallback(
            deps.settings,
            state["run_id"],
            agent,
            prompt,
            fallback,
            _utc_hour(state["now"]),
            deps.llm_call,
            check,
        )

    def load_state(state: WeatherState) -> dict:
        now = _utc_hour(state.get("now", deps.clock()))
        return {
            "now": now.isoformat(),
            "run_id": state.get("run_id") or _run_id(now),
            "previous_state": {} if deps.refresh else latest_shared_state(deps.store, now),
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
                    "confidence": str(row.get("confidence", "unknown")),
                    "typical_error": row.get("typical_error"),
                    "forecast_at": now,
                    "model": str(row.get("model", "unknown")),
                    "model_version": str(row.get("model_version", "unknown")),
                    "shared_state": "",
                }
            )
        failed = dict(deps.failed_metrics)
        return {
            "forecasts": normalized,
            "failed_metrics": failed,
            "monitoring_notes": [f"no {metric} forecast: {why}" for metric, why in failed.items()],
            "failure_logs": [
                {
                    "call_id": str(uuid5(NAMESPACE_URL, f"{state['run_id']}:forecast:{metric}")),
                    "failed_at": now,
                    "agent": "forecast",
                    "error_type": "ModelUnavailable",
                    "message": f"{metric}: {why}",
                    "fallback_used": False,
                }
                for metric, why in failed.items()
            ],
        }

    def alert_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        previous = state["previous_state"].get("active_alerts", {})
        repeat = pd.Timedelta(deps.settings.alert_repeat_hours, unit="h")
        alerts, active, calls, failures = [], {}, [], []
        for context in _find_alert_contexts(state["forecasts"]):
            rule_id = context["rule_id"]
            known = previous.get(rule_id)
            hazard = {
                **context,
                "target_ts": str(context["target_ts"]),
                "first_seen": known["first_seen"] if known else now.isoformat(),
                "alerted_at": known["alerted_at"] if known else now.isoformat(),
                "alert_ids": known["alert_ids"] if known else [],
            }
            active[rule_id] = hazard
            if known and now - pd.Timestamp(known["alerted_at"]) < repeat:
                continue  # already announced and still ongoing
            hazard["alerted_at"], hazard["alert_ids"] = now.isoformat(), []
            for audience in AUDIENCES:
                fallback = template_alert(
                    context["metric"],
                    context["value"],
                    context["target_ts"],
                    audience,
                    rule_id,
                    deps.settings.timezone,
                )
                prompt = (
                    "Rewrite this verified weather alert as one clear, natural sentence. Keep "
                    "every value, category and time exactly as written and mention the "
                    "audience. It is a forecast. Do not add conditions, impacts, causes, "
                    "locations, or advice. Reply with the sentence only, without Markdown.\n"
                    f"Alert: {fallback}"
                )
                result = ask(state, "alert", prompt, fallback, same_numbers)
                calls.extend(result.calls)
                failures.extend(result.failures)
                alert_id = _stable_alert_id(
                    state["run_id"], context["metric"], rule_id, audience
                )
                hazard["alert_ids"].append(alert_id)
                alerts.append(
                    {
                        "alert_id": alert_id,
                        "created_at": now,
                        "metric": context["metric"],
                        "level": context["level"],
                        "audience": audience,
                        "message": result.text,
                        "rule_id": rule_id,
                    }
                )
        last_report_at = state["previous_state"].get("last_report_at")
        return {
            "alerts": alerts,
            "active_alerts": active,
            "last_report_at": last_report_at,
            "report_needed": bool(alerts)
            or _report_due(now, last_report_at, deps.settings.timezone),
            "call_logs": state["call_logs"] + calls,
            "failure_logs": state["failure_logs"] + failures,
        }

    def report_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        city = deps.settings.city_name or "the configured city"
        hazards = list(state["active_alerts"].values())
        hazard_lines = [
            f"{RULE_NAMES[h['rule_id']]} ({h['level']} level): "
            f"{describe_value(h['metric'], h['value'])} "
            f"from {format_time(h['target_ts'], deps.settings.timezone)}"
            f"{possible_limit(h['rule_id'], h['value'])}"
            for h in hazards
        ]
        prompt = (
            "Write a concise news-style weather report: two or three short paragraphs of plain "
            "text, with no title and no Markdown. Everything below is a forecast for the "
            "coming hours: write in the future tense and never mention measurements or past "
            "conditions. State the highs and lows of temperature, air quality and humidity "
            "with their times, then rain, wind and UV. Use only the verified forecast and "
            "active alerts below and keep their values and category names exactly. Do not add "
            "other values, causes, warnings or advice.\n"
            f"City: {city}\nForecast for the next 24 hours:\n"
            f"{forecast_digest(state['forecasts'], deps.settings.timezone)}\n"
            f"Active alerts: {'; '.join(hazard_lines) or 'none'}"
        )
        result = ask(
            state,
            "weather_report",
            prompt,
            template_report(state["forecasts"], hazards, city, deps.settings.timezone),
        )
        return {
            "report": result.text,
            "report_model": result.model,
            "report_fallback": result.fallback,
            "report_created_at": now.isoformat(),
            "last_report_at": now.isoformat(),
            "call_logs": state["call_logs"] + result.calls,
            "failure_logs": state["failure_logs"] + result.failures,
        }

    def drift_agent(state: WeatherState) -> dict:
        now = _utc_hour(state["now"])
        if deps.drift_checker:
            results, notes = list(deps.drift_checker(now)), []
        else:
            results, notes = _data_drift(deps, now)
            results = results + _model_drift_from_ledger(deps, now)
        triggered = [result for result in results if result.drifted]
        actions, dispatch_notes = _retraining_actions(deps, now, triggered)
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
            "monitoring_notes": state["monitoring_notes"] + notes + dispatch_notes,
        }

    def persist_state(state: WeatherState) -> dict:
        quality = state.get("data_quality", {})
        shared = {
            "run_id": state["run_id"],
            "previous_run_id": state["previous_state"].get("run_id"),
            "active_alerts": state.get("active_alerts", {}),
            "last_report_at": state.get("last_report_at"),
            "drifted": [
                {k: e[k] for k in ("metric", "drift_type", "score", "threshold", "action_taken")}
                for e in state.get("drift_events", [])
                if e["drifted"]
            ],
            "failed_metrics": state.get("failed_metrics", {}),
            "data_quality": {k: quality.get(k) for k in ("healthy", "stale", "staleness_hours")},
            "monitoring_notes": state.get("monitoring_notes", []),
        }
        # The ledger goes last: its state says alerts and reports exist, so a failure
        # part-way makes the next run issue them instead of assuming they were sent.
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
        rows = [dict(row) for row in state["forecasts"]]
        rows[0]["shared_state"] = json.dumps(shared, default=str, allow_nan=False)
        deps.store.insert(FORECASTS, pd.DataFrame(rows))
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
