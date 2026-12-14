import pandas as pd
import pytest

from agentweather.agents.graph import AgentDependencies, build_weather_graph
from agentweather.agents.rules import ALERT_RULES, AUDIENCES
from agentweather.config import Settings
from agentweather.feature_store.schemas import (
    AGENT_CALL_LOG,
    AGENT_FAILURE_LOG,
    ALERTS,
    DRIFT_LOG,
    FORECASTS,
    WEATHER_REPORTS,
)
from agentweather.feature_store.store import MemoryStore
from agentweather.monitoring.drift import DriftResult
from agentweather.training.targets import TARGETS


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
    persisted = store.read(FORECASTS).iloc[0]["shared_state"]
    assert "previous_state" in persisted and state["run_id"] in persisted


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

    later = build_weather_graph(
        AgentDependencies(
            settings=deps.settings,
            store=MemoryStore(),
            forecast_provider=_forecast_provider(),
            llm_call=lambda model, prompt: "unused",
            drift_checker=lambda _: [],
        )
    ).invoke({"now": pd.Timestamp("2026-01-01 07:00", tz="UTC").isoformat()})
    assert "report" not in later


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
