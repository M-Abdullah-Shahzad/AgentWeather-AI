import json

import numpy as np
import pandas as pd
import pytest

from agentweather.agents import graph
from agentweather.agents.graph import (
    AgentDependencies,
    StaleFeaturesError,
    build_weather_graph,
    latest_shared_state,
)
from agentweather.agents.rules import (
    ALERT_RULES,
    AUDIENCES,
    describe_value,
    forecast_digest,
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
from agentweather.feature_store.store import MemoryStore
from agentweather.monitoring.drift import DriftResult
from agentweather.training.targets import TARGETS
from tests.training_fakes import synthetic_features


def _forecast_provider(overrides=None):
    values = {
        "aqi": 50.0,
        "temperature_c": 20.0,
        "precip_mm": 1.0,
        "rain_probability": 0.1,
        "humidity_pct": 50.0,
        "uv_index": 1.0,
        "wind_speed_ms": 3.0,
        "wind_dir_deg": 180.0,
    }
    values.update(overrides or {})

    def provide(now, run_id):
        return [
            {
                "metric": metric,
                "target_ts": now + pd.Timedelta(1, unit="h"),
                "horizon": 1,
                "value": value,
                "model": "ridge",
                "model_version": "v1",
            }
            for metric, value in values.items()
        ]

    return provide


@pytest.mark.parametrize("rule", ALERT_RULES, ids=lambda rule: rule.rule_id)
def test_each_alert_rule_has_a_clear_threshold(rule):
    if rule.operator == ">":
        assert not rule.matches(rule.threshold)
        assert rule.matches(rule.threshold + 1e-6)
        assert not rule.matches(rule.threshold - 1e-6)
    elif rule.operator == ">=":
        assert rule.matches(rule.threshold)
        assert not rule.matches(rule.threshold - 1e-6)
    else:
        assert not rule.matches(rule.threshold)
        assert rule.matches(rule.threshold - 1e-6)
        assert not rule.matches(rule.threshold + 1e-6)


def test_alerts_use_all_audiences_and_llm_failures_fall_back(tmp_path):
    def failing_llm(model, prompt):
        raise TimeoutError("provider URL contains a secret that must not be logged")

    now = pd.Timestamp("2026-01-01 03:00", tz="UTC")
    store = MemoryStore()
    deps = AgentDependencies(
        settings=Settings(
            _env_file=None,
            city_name="Lahore",
            local_data_dir=str(tmp_path),
            llm_model="primary",
            llm_fallback_model="backup",
        ),
        store=store,
        forecast_provider=_forecast_provider({"aqi": 151.0}),
        llm_call=failing_llm,
        drift_checker=lambda _: [],
    )
    state = build_weather_graph(deps).invoke({"now": now.isoformat()})

    assert {row["audience"] for row in state["alerts"]} == set(AUDIENCES)
    assert state["report"].startswith("Lahore 24-hour weather summary.")
    assert len(state["call_logs"]) == 8  # 3 alerts x 2 models, plus 2 report attempts
    assert len(state["failure_logs"]) == len(state["call_logs"])
    assert {row["status"] for row in state["call_logs"]} == {"error"}
    assert "secret" not in str(state["failure_logs"]).lower()
    assert len(store.read(FORECASTS)) == len(TARGETS)
    assert len(store.read(ALERTS)) == len(AUDIENCES)
    assert len(store.read(WEATHER_REPORTS)) == 1
    assert len(store.read(AGENT_CALL_LOG)) == 8
    assert len(store.read(AGENT_FAILURE_LOG)) == 8
    saved = [text for text in store.read(FORECASTS)["shared_state"] if text]
    assert len(saved) == 1 and state["run_id"] in saved[0]


def test_report_routes_daily_without_alert_and_skips_other_hours(tmp_path):
    now = pd.Timestamp("2026-01-01 06:00", tz="UTC")
    store = MemoryStore()
    deps = AgentDependencies(
        settings=Settings(_env_file=None, local_data_dir=str(tmp_path)),
        store=store,
        forecast_provider=_forecast_provider(),
        llm_call=lambda model, prompt: "Daily report from provided forecast values.",
        drift_checker=lambda _: [],
    )
    state = build_weather_graph(deps).invoke({"now": now.isoformat()})
    assert state["alerts"] == []
    assert state["report"] == "Daily report from provided forecast values."
    assert len(store.read(WEATHER_REPORTS)) == 1

    def run(at, into):
        return build_weather_graph(
            AgentDependencies(
                settings=deps.settings,
                store=into,
                forecast_provider=_forecast_provider(),
                llm_call=lambda model, prompt: "Report",
                drift_checker=lambda _: [],
            )
        ).invoke({"now": pd.Timestamp(at, tz="UTC").isoformat()})

    assert "report" not in run("2026-01-01 07:00", store)  # already written at 06:00
    assert "report" not in run("2026-01-01 05:00", MemoryStore())  # before 06:00
    assert "report" in run("2026-01-01 09:00", MemoryStore())  # the 06:00 run was skipped
    assert "report" in run("2026-01-02 06:00", store)  # next day


def test_model_drift_dispatches_once_and_persists_action(tmp_path):
    dispatched = []
    store = MemoryStore()
    now = pd.Timestamp("2026-01-01 07:00", tz="UTC")
    result = DriftResult("temperature_c", "model", 2.0, 1.5, True, {"n": 10.0})
    state = build_weather_graph(
        AgentDependencies(
            settings=Settings(_env_file=None, local_data_dir=str(tmp_path)),
            store=store,
            forecast_provider=_forecast_provider(),
            llm_call=lambda model, prompt: "not used",
            drift_checker=lambda _: [result],
            dispatch=lambda: dispatched.append(True),
        )
    ).invoke({"now": now.isoformat()})
    assert dispatched == [True]
    assert state["drift_detected"]
    assert store.read(DRIFT_LOG).iloc[0]["action_taken"] == "retraining_requested"


def test_missing_forecast_output_fails_instead_of_fabricating(tmp_path):
    deps = AgentDependencies(
        settings=Settings(_env_file=None, local_data_dir=str(tmp_path)),
        store=MemoryStore(),
        forecast_provider=lambda now, run_id: [],
        drift_checker=lambda _: [],
    )
    with pytest.raises(ValueError, match="no forecast rows"):
        build_weather_graph(deps).invoke(
            {"now": pd.Timestamp("2026-01-01", tz="UTC").isoformat()}
        )


def _day_of_forecasts(now, run_id="run", **overrides):
    rows = []
    for row in _forecast_provider(overrides)(now, run_id):
        rows += [
            {**row, "horizon": h, "target_ts": now + pd.Timedelta(h - 1, unit="h")}
            for h in range(1, 25)
        ]
    return rows


def _agents(tmp_path, store, *, overrides=None, drift=(), prompts=None, dispatched=None, **cfg):
    def llm(model, prompt):
        if prompts is not None:
            prompts.append(prompt)
        return "text"

    deps = AgentDependencies(
        settings=Settings(_env_file=None, local_data_dir=str(tmp_path), **cfg),
        store=store,
        forecast_provider=lambda now, run: _day_of_forecasts(now, run, **(overrides or {})),
        llm_call=llm,
        drift_checker=lambda _: list(drift),
        dispatch=lambda: dispatched.append(True) if dispatched is not None else None,
    )
    return lambda at: build_weather_graph(deps).invoke(
        {"now": pd.Timestamp(at, tz="UTC").isoformat()}
    )


# --- stale features -----------------------------------------------------------------


class _FlatModel:
    def predict(self, frame, origins):
        return np.full((len(origins), 24, 2), 0.5)


def _champion_settings(monkeypatch, tmp_path):
    entry = {"model": "ridge", "version": "v1", "metadata": {}}
    monkeypatch.setattr(
        graph, "load_registered_champion", lambda settings, target, root: (_FlatModel(), entry)
    )
    return Settings(_env_file=None, local_data_dir=str(tmp_path))


def test_forecast_refuses_features_from_days_ago(monkeypatch, tmp_path):
    store = MemoryStore()
    features = synthetic_features(days=10)
    store.insert(WEATHER_FEATURES, features)
    newest = features["ts"].max()
    deps = AgentDependencies(_champion_settings(monkeypatch, tmp_path), store)
    with pytest.raises(StaleFeaturesError, match="264 h old"):
        graph._forecast_from_champions(deps, newest + pd.Timedelta(11, unit="D"), "run")


def test_forecast_after_a_short_delay_skips_hours_already_over(monkeypatch, tmp_path):
    store = MemoryStore()
    features = synthetic_features(days=10)
    store.insert(WEATHER_FEATURES, features)
    now = features["ts"].max() + pd.Timedelta(4, unit="h")
    deps = AgentDependencies(_champion_settings(monkeypatch, tmp_path), store)
    rows = graph._forecast_from_champions(deps, now, "run")
    assert min(row["target_ts"] for row in rows) == now
    assert {row["horizon"] for row in rows} == set(range(4, 25))


# --- shared state -------------------------------------------------------------------


def test_shared_state_does_not_grow_from_run_to_run(tmp_path):
    store = MemoryStore()
    run = _agents(tmp_path, store, overrides={"aqi": 180.0})
    sizes = []
    for hour in range(8):
        state = run(f"2026-01-01 {hour:02d}:00")
        ledger = store.read(FORECASTS)
        saved = ledger[ledger["run_id"] == state["run_id"]]["shared_state"]
        assert (saved != "").sum() == 1  # one copy, not one per forecast row
        sizes.append(saved.str.len().max())
    assert max(sizes) - min(sizes) < 100
    latest = latest_shared_state(store, pd.Timestamp("2026-01-01 07:00", tz="UTC"))
    assert latest["previous_run_id"] == "agentweather-20260101T0600Z"
    assert "previous_state" not in json.dumps(latest)


# --- alerts -------------------------------------------------------------------------


def test_ongoing_hazard_is_announced_once_then_repeated_after_a_day(tmp_path):
    store, prompts = MemoryStore(), []
    run = _agents(tmp_path, store, overrides={"aqi": 180.0}, prompts=prompts)
    assert len(run("2026-01-01 07:00")["alerts"]) == len(AUDIENCES)
    calls = len(prompts)
    for hour in range(8, 14):
        state = run(f"2026-01-01 {hour:02d}:00")
        assert state["alerts"] == [] and "report" not in state
        assert list(state["active_alerts"]) == ["aqi_unhealthy"]
    assert len(prompts) == calls
    assert len(store.read(ALERTS)) == len(AUDIENCES)
    for hour in range(14, 24):
        run(f"2026-01-01 {hour:02d}:00")
    assert run("2026-01-02 06:00")["alerts"] == []
    assert len(run("2026-01-02 07:00")["alerts"]) == len(AUDIENCES)


def test_hazard_that_ends_and_returns_is_announced_again(tmp_path):
    store = MemoryStore()
    assert _agents(tmp_path, store, overrides={"aqi": 180.0})("2026-01-01 07:00")["alerts"]
    assert _agents(tmp_path, store)("2026-01-01 08:00")["active_alerts"] == {}
    assert _agents(tmp_path, store, overrides={"aqi": 180.0})("2026-01-01 09:00")["alerts"]


def test_report_prompt_is_compact_and_complete(tmp_path):
    prompts = []
    _agents(tmp_path, MemoryStore(), overrides={"aqi": 180.0}, prompts=prompts)(
        "2026-01-01 07:00"
    )
    report = prompts[-1]
    assert len(report) < 4000
    for name in ("Air quality index", "Temperature", "Chance of rain", "Wind direction"):
        assert name in report
    assert "Unhealthy air (high level): 180 (Unhealthy)" in report


def test_digest_and_template_report_state_highs_and_lows():
    now = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    rows = _day_of_forecasts(now)
    for row in rows:
        if row["metric"] == "temperature_c":
            row["value"] = -5.0 if row["horizon"] == 3 else float(row["horizon"])
    digest = forecast_digest(rows)
    assert "Temperature: low -5.0 °C at 02:00 UTC on 1 Jan, high 24.0 °C" in digest
    assert "low -5.0 °C at 07:00 PKT on 1 Jan" in forecast_digest(rows, "Asia/Karachi")
    local = template_report(rows, [], "Lahore", "Asia/Karachi")
    assert " PKT on " in local and "UTC" not in local
    report = template_report(rows, [{"metric": "aqi"}], "Lahore")
    assert "from -5.0 °C to 24.0 °C" in report
    assert "Alerts are active for air quality index." in report


def test_refresh_announces_ongoing_hazards_and_writes_the_report_again(tmp_path):
    store = MemoryStore()

    def run(refresh):
        deps = AgentDependencies(
            settings=Settings(_env_file=None, local_data_dir=str(tmp_path)),
            store=store,
            forecast_provider=_forecast_provider({"aqi": 180.0}),
            llm_call=lambda model, prompt: "Text",
            drift_checker=lambda _: [],
            refresh=refresh,
        )
        return build_weather_graph(deps).invoke({"now": "2026-01-01T10:00:00Z"})

    assert len(run(False)["alerts"]) == 3
    later = run(False)
    assert later["alerts"] == [] and not later.get("report")
    again = run(True)
    assert len(again["alerts"]) == 3 and again["report"] == "Text"


def test_air_quality_is_stated_with_its_official_category():
    assert describe_value("aqi", 150.4) == "150 (Unhealthy for sensitive groups)"
    assert describe_value("aqi", 224) == "224 (Very unhealthy)"
    assert describe_value("aqi", 320) == "320 (Hazardous)"
    assert describe_value("humidity_pct", 92) == "92%"
    assert describe_value("wind_dir_deg", 322) == "from the north-west (322°)"


# --- drift and retraining -----------------------------------------------------------


def _drift(metric, kind="data"):
    return DriftResult(metric, kind, 2.0, 1.5, True, {})


def test_persistent_model_drift_requests_retraining_once_per_cooldown(tmp_path):
    store, dispatched = MemoryStore(), []
    run = _agents(tmp_path, store, drift=[_drift("aqi", "model")], dispatched=dispatched)
    for hour in (7, 7, 8, 9):  # 07:00 is run twice
        run(f"2026-01-01 {hour:02d}:00")
    assert len(dispatched) == 1
    log = store.read(DRIFT_LOG).sort_values("observed_at")
    assert list(log["action_taken"]) == [
        "retraining_requested", "retraining_cooldown", "retraining_cooldown",
    ]
    run("2026-01-02 08:00")
    assert len(dispatched) == 2


@pytest.mark.parametrize(("signals", "requests_made"), [(2, 0), (3, 1)])
def test_data_drift_requests_retraining_when_several_signals_drift(
    tmp_path, signals, requests_made
):
    dispatched = []
    drift = [_drift(name) for name in ("aqi", "pm2_5", "humidity_pct")[:signals]]
    _agents(tmp_path, MemoryStore(), drift=drift, dispatched=dispatched)("2026-01-01 07:00")
    assert len(dispatched) == requests_made


@pytest.mark.parametrize("backend", ["local", "hopsworks"])
def test_model_drift_is_detected_on_every_backend(monkeypatch, tmp_path, backend):
    store = MemoryStore()
    features = synthetic_features(days=10)
    store.insert(WEATHER_FEATURES, features)
    now = features["ts"].max()
    observed = features.set_index("ts")["temperature_c"]
    hours = observed.index[-48:]
    for version, error in (("old", 50.0), ("current", 4.0)):
        store.insert(
            FORECASTS,
            pd.DataFrame(
                {
                    "run_id": version,
                    "metric": "temperature_c",
                    "target_ts": hours,
                    "horizon": 1,
                    "value": observed[hours].to_numpy() + error,
                    "forecast_at": hours,
                    "model": "ridge",
                    "model_version": version,
                    "shared_state": "",
                }
            ),
        )
    entry = {
        "model": "ridge",
        "version": "current",
        "metadata": {"validation": {"overall": {"rmse": 2.0}}},
    }

    def load(settings, target, root):
        assert settings.feature_store_backend == backend
        if target != "temperature_c":
            raise KeyError(target)
        return None, entry

    monkeypatch.setattr(graph, "load_registered_champion", load)
    settings = Settings(
        _env_file=None, local_data_dir=str(tmp_path), feature_store_backend=backend
    )
    results = graph._model_drift_from_ledger(AgentDependencies(settings, store), now)
    assert [r.metric for r in results] == ["temperature_c"]
    assert results[0].score == pytest.approx(2.0)  # only the current version's error
    assert results[0].drifted
