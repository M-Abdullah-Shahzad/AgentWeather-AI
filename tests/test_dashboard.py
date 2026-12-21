import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agentweather.config import Settings
from dashboard import assistant, ui
from dashboard import data as dashboard_data
from dashboard.assistant import answer_weather_question

APP = Path(__file__).parents[1] / "dashboard" / "app.py"

FORECASTS = [
    {
        "run_id": "run-1",
        "metric": "temperature_c",
        "target_ts": f"2026-04-01T{hour:02d}:00:00Z",
        "horizon": horizon,
        "value": 20.0 + horizon / 10,
        "confidence": "high",
        "typical_error": 1.0,
        "forecast_at": "2026-04-01T00:00:00Z",
        "model": "ridge",
        "model_version": "1",
    }
    for horizon, hour in enumerate((1, 2), start=1)
]
ALERTS = [
    {
        "alert_id": "alert-1",
        "created_at": "2026-04-01T00:00:00Z",
        "metric": "temperature_c",
        "level": "high",
        "audience": "public",
        "message": "Extreme heat is forecast",
        "rule_id": "extreme_heat",
    }
]
CALLS = [
    {
        "call_id": "call-1",
        "called_at": "2026-04-01T00:00:00Z",
        "agent": "weather_report",
        "latency_ms": 10.0,
        "status": "ok",
        "model": "fallback",
        "prompt_tokens": 900,
        "completion_tokens": 100,
        "requests_left": 99,
        "tokens_left": 7000,
    }
]
FAILURES = [
    {
        "call_id": "call-2",
        "failed_at": "2026-04-01T00:00:00Z",
        "agent": "weather_report",
        "error_type": "RuntimeError",
        "fallback_used": True,
    }
]
REPORT = {
    "report_id": "report-1",
    "created_at": "2026-04-01T00:00:00Z",
    "text": "Verified weather summary.",
    "model": "template",
    "fallback": True,
}
DRIFT = [
    {
        "event_id": "drift-1",
        "observed_at": "2026-04-01T00:00:00Z",
        "metric": "temperature_c",
        "drift_type": "data",
        "score": 0.3,
        "threshold": 0.2,
        "action_taken": "none",
    }
]
QUALITY = {
    "healthy": True,
    "stale": False,
    "latest_observation": "2026-04-01T00:00:00Z",
    "staleness_hours": 1.0,
    "hours_checked": 24,
    "duplicate_hours": 0,
    "missing_fraction": {},
    "out_of_range": {},
    "station": {
        "hours_compared": 5,
        "mean_difference": -3.0,
        "mean_absolute_difference": 4.0,
        "latest_station_aqi": 160.0,
        "latest_station_ts": "2026-04-01T00:00:00Z",
    },
    "metrics_without_forecast": {},
    "notes": [],
}
FEATURES = pd.DataFrame(
    {
        "ts": pd.date_range("2026-03-30", periods=48, freq="h", tz="UTC"),
        "temperature_c": [20.0 + value / 10 for value in range(48)],
        "humidity_pct": [50.0 + value / 5 for value in range(48)],
        "window_missing_hours": [0] * 47 + [1],
        "window_complete": [True] * 48,
    }
)
EVALUATIONS = [
    {
        "run_id": run_id,
        "trained_at": trained_at,
        "target": "temperature_c",
        "model": model,
        "selected": model == "ridge",
        "production_ready": model == "ridge",
        "primary_metric": "rmse",
        "validation_score": score,
        "validation_relative": score / 2,
        "test_score": score,
        "test_skill": 1 - score / 2,
        "rmse": score,
        "mae": 0.8,
        "r2": None if model == "persistence" else 0.9,
    }
    for run_id, trained_at in (
        ("20260401T000000Z", "2026-04-01T00:00:00Z"),
        ("20260402T000000Z", "2026-04-02T00:00:00Z"),
    )
    for model, score in (("persistence", 2.0), ("ridge", 1.0))
]
EXPLANATIONS = [
    {
        "target": "temperature_c",
        "model": "ridge",
        "horizon_hours": 24,
        "output_semantics": "residual",
        "feature_names": ["temperature_c", "humidity_pct"],
        "shap_values": [[0.4, -0.2]],
    }
]


@pytest.fixture
def dashboard_data_fixtures(monkeypatch):
    values = {
        "load_forecasts": FORECASTS,
        "load_alerts": ALERTS,
        "load_active_alerts": ALERTS,
        "load_latest_report": REPORT,
        "load_drift_events": DRIFT,
        "load_quality": QUALITY,
        "load_agent_calls": CALLS,
        "load_agent_failures": FAILURES,
        "load_features": FEATURES,
        "load_evaluations": EVALUATIONS,
        "load_explanations": EXPLANATIONS,
    }
    for name, value in values.items():
        monkeypatch.setattr(
            dashboard_data, name, lambda *args, fixture=value, **kwargs: fixture
        )


PAGES = ["forecast", "alerts", "assistant", "history", "explain", "models", "drift"]


def open_page(name):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    if name != "forecast":
        app.switch_page(f"app_pages/{name}.py").run()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_with_data(dashboard_data_fixtures, page):
    app = open_page(page)
    assert not app.exception
    assert not app.error
    assert app.title


@pytest.mark.parametrize("page", PAGES)
def test_pages_explain_what_to_do_without_data(dashboard_data_fixtures, monkeypatch, page):
    for name in ("load_forecasts", "load_alerts", "load_active_alerts", "load_drift_events",
                 "load_agent_calls", "load_agent_failures", "load_evaluations",
                 "load_explanations"):
        monkeypatch.setattr(dashboard_data, name, lambda: [])
    monkeypatch.setattr(dashboard_data, "load_latest_report", lambda: None)
    monkeypatch.setattr(dashboard_data, "load_features", lambda days: pd.DataFrame())
    app = open_page(page)
    assert not app.exception
    assert not app.error
    assert app.title


@pytest.mark.parametrize("page", PAGES)
def test_pages_survive_an_unavailable_store_without_leaking_details(
    dashboard_data_fixtures, monkeypatch, page
):
    def unavailable(*args, **kwargs):
        raise RuntimeError("secret-host")

    for name in [n for n in dir(dashboard_data) if n.startswith("load_")]:
        monkeypatch.setattr(dashboard_data, name, unavailable)
    app = open_page(page)
    assert not app.exception
    if page != "assistant":  # loads data only once a question is asked
        assert app.error
    assert "secret-host" not in str([e.value for e in app.error])


def test_old_forecast_is_labelled_as_old(dashboard_data_fixtures):
    app = open_page("forecast")  # the fixture forecast is from April 2026
    assert "pipeline may have stopped" in app.warning[0].value


def test_current_value_is_the_nearest_hour_not_the_last(dashboard_data_fixtures):
    metrics = {m.label: m.value for m in open_page("forecast").metric}
    assert metrics["Temperature"] == "20.1 °C"


def test_active_hazards_differ_from_alert_history(dashboard_data_fixtures, monkeypatch):
    monkeypatch.setattr(dashboard_data, "load_active_alerts", lambda: [])
    metrics = {m.label: m.value for m in open_page("alerts").metric}
    assert metrics["Active hazards"] == "0"
    assert metrics["Alerts issued"] == "1"


@pytest.mark.parametrize(
    ("value", "name"), [(50.4, "Good"), (51, "Moderate"), (151, "Unhealthy"), (301, "Hazardous")]
)
def test_aqi_bands(value, name):
    assert ui.band(ui.AQI_BANDS, value)[0] == name


def test_every_model_input_has_a_readable_label():
    from agentweather.training.dataset import FEATURES, HORIZON_FEATURES

    labels = [ui.feature_label(name) for name in [*FEATURES, *HORIZON_FEATURES]]
    assert not [label for label in labels if "_" in label]
    assert len(set(labels)) == len(labels)
    assert ui.feature_label("aqi_roll_mean_24h") == "Air quality index, 24 h mean"


def test_data_comes_from_the_store_unless_an_api_is_configured(monkeypatch):
    from agentweather.feature_store.store import MemoryStore

    monkeypatch.setattr(dashboard_data, "_store", MemoryStore)
    monkeypatch.delenv("AGENTWEATHER_API_URL", raising=False)
    dashboard_data.load_forecasts.clear()
    assert dashboard_data.load_forecasts() == []

    requested = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return [{"from": "api"}]

    def get(url, params, timeout):
        requested.update(url=url, params=params)
        return Response()

    monkeypatch.setenv("AGENTWEATHER_API_URL", "http://api:8000/")
    monkeypatch.setattr(dashboard_data.requests, "get", get)
    dashboard_data.load_forecasts.clear()
    try:
        assert dashboard_data.load_forecasts() == [{"from": "api"}]
    finally:
        dashboard_data.load_forecasts.clear()
    assert requested["url"] == "http://api:8000/api/v1/forecasts"
    assert requested["params"]["latest"] is True


def test_load_features_reads_requested_utc_window(monkeypatch):
    observed = {}

    class Store:
        def read(self, group, start, end):
            observed.update(group=group, start=start, end=end)
            return FEATURES

    settings = Settings(_env_file=None, local_data_dir="data")
    monkeypatch.setattr(dashboard_data, "get_settings", lambda: settings)
    monkeypatch.setattr(dashboard_data, "open_store", lambda _: Store())
    dashboard_data.load_features.clear()
    try:
        result = dashboard_data.load_features(days=2)
    finally:
        dashboard_data.load_features.clear()

    assert result.equals(FEATURES)
    assert observed["end"].tzinfo is not None
    assert observed["end"] - observed["start"] == pd.Timedelta(2, unit="D")


def test_assistant_fallback_uses_only_saved_weather_data():
    response = answer_weather_question(
        "What is the temperature?",
        FORECASTS,
        ALERTS,
        REPORT,
        Settings(_env_file=None),
    )

    assert "Temperature: low 20.1 °C" in response and "high 20.2 °C" in response
    assert "Extreme heat is forecast" in response
    assert "Verified weather summary." in response


def test_assistant_does_not_make_up_values_without_context():
    response = answer_weather_question(
        "What is the temperature?",
        [],
        [],
        None,
        Settings(_env_file=None),
    )

    assert response == "No verified forecast, alert, or weather report is currently available."


def test_assistant_tries_the_backup_model_and_logs_every_attempt(monkeypatch):
    logged = {}
    monkeypatch.setattr(
        dashboard_data,
        "log_llm_attempts",
        lambda calls, failures: logged.update(calls=calls, failures=failures),
    )
    prompts = []

    def llm(model, prompt):
        prompts.append(prompt)
        if model == "primary":
            raise TimeoutError
        return "It will be 20.2 °C."

    settings = Settings(_env_file=None, llm_model="primary", llm_fallback_model="backup")
    answer = answer_weather_question("How warm?", FORECASTS, ALERTS, REPORT, settings, llm)
    assert answer == "It will be 20.2 °C."
    assert [row["status"] for row in logged["calls"]] == ["error", "ok"]
    assert {row["agent"] for row in logged["calls"]} == {"assistant"}
    assert len(logged["failures"]) == 1
    assert "How warm?" in prompts[0] and len(prompts[0]) < 5000


def test_assistant_attempts_are_stored_in_the_call_log(monkeypatch):
    from agentweather.agents.llm import call_with_fallback
    from agentweather.feature_store.schemas import AGENT_CALL_LOG, AGENT_FAILURE_LOG
    from agentweather.feature_store.store import MemoryStore

    store = MemoryStore()
    monkeypatch.setattr(dashboard_data, "_store", lambda: store)

    def down(model, prompt):
        raise TimeoutError

    now = pd.Timestamp("2026-04-01 10:37", tz="UTC")
    result = call_with_fallback(
        Settings(_env_file=None), "run", "assistant", "prompt", "fallback", now, down
    )
    dashboard_data.log_llm_attempts(result.calls, result.failures)
    assert result.text == "fallback" and result.fallback
    assert len(store.read(AGENT_CALL_LOG)) == len(store.read(AGENT_FAILURE_LOG)) == 2


def test_assistant_accepts_a_question_and_displays_its_answer(
    dashboard_data_fixtures, monkeypatch
):
    monkeypatch.setattr(
        assistant,
        "answer_weather_question",
        lambda question, forecasts, alerts, report: "Grounded response",
    )
    app = open_page("assistant")
    app.chat_input[0].set_value("What is forecast?").run()

    assert not app.exception
    assert app.session_state["weather_chat"][-1] == {
        "role": "assistant",
        "content": "Grounded response",
    }


def _text(app):
    return " ".join(str(e.value) for kind in ("caption", "markdown", "info") for e in app.get(kind))


def test_forecast_states_confidence_usual_error_and_missing_measures(
    dashboard_data_fixtures, monkeypatch
):
    weak = [{**FORECASTS[0], "metric": "precip_mm", "value": 0.0, "confidence": "low"}]
    monkeypatch.setattr(dashboard_data, "load_forecasts", lambda: FORECASTS + weak)
    app = open_page("forecast")
    text = _text(app)
    assert "High confidence" in text or "Low confidence" in text
    assert "Low confidence] Precipitation" in text
    assert "usually within" in text
    assert "no forecast for" in " ".join(w.value for w in app.warning)


def test_drift_page_shows_input_problems_and_a_recent_retraining_request(
    dashboard_data_fixtures, monkeypatch
):
    now = pd.Timestamp.now(tz="UTC").floor("h").isoformat()
    event = {**DRIFT[0], "observed_at": now, "action_taken": "retraining_requested"}
    bad = {
        **QUALITY,
        "healthy": False,
        "stale": True,
        "staleness_hours": 9.0,
        "out_of_range": {"humidity_pct": 2},
        "missing_fraction": {"pm2_5": 0.5},
        "notes": ["no aqi forecast: the model cannot be loaded"],
    }
    monkeypatch.setattr(dashboard_data, "load_drift_events", lambda: [event])
    monkeypatch.setattr(dashboard_data, "load_quality", lambda: bad)
    text = _text(open_page("drift"))
    assert "Retraining was requested" in text
    for part in ("newest hour is 9 h old", "Humidity outside", "PM2.5 missing for 50%",
                 "No aqi forecast"):
        assert part in text


def test_history_filters_and_explains_gaps(dashboard_data_fixtures):
    app = open_page("history")
    assert "There are no observations" in _text(app)  # the fixture has no air quality
    app.selectbox(key="eda_metric").select("temperature_c").run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Lowest"] == "20.0 °C" and metrics["Highest"] == "24.7 °C"
    assert metrics["Hours observed"] == "48"
    assert "48 of 720 hours are available" in _text(app)


def test_history_reads_through_the_api_when_one_is_configured(monkeypatch):
    asked = {}

    def get_json(base, path, params):
        asked.update(path=path, params=params)
        return [{"ts": "2026-04-01T00:00:00Z", "temperature_c": 20.0}]

    monkeypatch.setenv("AGENTWEATHER_API_URL", "http://api:8000")
    monkeypatch.setattr(dashboard_data, "_get_json", get_json)
    monkeypatch.setattr(
        dashboard_data, "_store", lambda: pytest.fail("the store must not be opened")
    )
    dashboard_data.load_features.clear()
    try:
        frame = dashboard_data.load_features(days=7)
    finally:
        dashboard_data.load_features.clear()
    assert asked["path"] == "observations" and asked["params"]["limit"] == 168
    assert str(frame["ts"].dt.tz) == "UTC"


def test_assistant_stops_at_the_session_limit(dashboard_data_fixtures, monkeypatch):
    monkeypatch.setattr(assistant, "SESSION_QUESTIONS", 1)
    monkeypatch.setattr(assistant, "answer_weather_question", lambda *args: "Answer")
    app = open_page("assistant")
    app.chat_input[0].set_value("One?").run()
    app.run()
    assert app.chat_input[0].disabled
    assert "free AI plan" in app.info[0].value


def test_assistant_leaves_part_of_the_free_plan_for_the_agents(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    recent = {"agent": "assistant", "called_at": now.isoformat()}
    old = {"agent": "assistant", "called_at": (now - pd.Timedelta(2, unit="D")).isoformat()}
    other = {"agent": "alert", "called_at": now.isoformat()}
    settings = Settings(_env_file=None, assistant_daily_calls=2)
    monkeypatch.setattr(dashboard_data, "log_llm_attempts", lambda *args: None)
    asked = []

    def ask(calls):
        monkeypatch.setattr(dashboard_data, "load_agent_calls", lambda: calls)
        return answer_weather_question(
            "Warm?", FORECASTS, [], REPORT, settings,
            lambda model, prompt: asked.append(model) or "AI answer",
        )

    assert ask([recent, old, other]) == "AI answer"
    limited = ask([recent, recent])
    assert "free AI answers are used up" in limited and "Verified weather summary." in limited
    assert len(asked) == 1


def test_every_loader_reads_the_store_and_the_api_alike(monkeypatch, tmp_path):
    """Each page's data comes from the same named query with and without the API."""
    from fastapi.testclient import TestClient

    from agentweather.api.app import create_app
    from agentweather.feature_store.store import MemoryStore

    store = MemoryStore()
    client = TestClient(create_app(store=store, settings=Settings(_env_file=None)))
    monkeypatch.setattr(dashboard_data, "_store", lambda: store)
    monkeypatch.setattr(dashboard_data, "_runs_dir", lambda: tmp_path)
    monkeypatch.setattr(
        dashboard_data.requests,
        "get",
        lambda url, params, timeout: client.get(url, params=params),
    )
    loaders = [
        dashboard_data.load_forecasts,
        dashboard_data.load_active_alerts,
        dashboard_data.load_alerts,
        dashboard_data.load_latest_report,
        dashboard_data.load_drift_events,
        dashboard_data.load_agent_calls,
        dashboard_data.load_agent_failures,
        dashboard_data.load_quality,
        dashboard_data.load_evaluations,
        dashboard_data.load_explanations,
    ]
    for loader in loaders:
        monkeypatch.delenv("AGENTWEATHER_API_URL", raising=False)
        loader.clear()
        from_store = loader()
        monkeypatch.setenv("AGENTWEATHER_API_URL", "http://testserver")
        loader.clear()
        assert loader() == from_store, loader.__name__
        loader.clear()


def test_results_of_older_runs_come_from_their_report_files(monkeypatch, tmp_path):
    for run, explained in (("run-1", True), ("run-2", False)):
        folder = tmp_path / run / "aqi"
        folder.mkdir(parents=True)
        (tmp_path / run / "report.json").write_text(json.dumps({"run": run}), encoding="utf-8")
        if explained:
            (folder / "explanation.json").write_text('{"target": "aqi"}', encoding="utf-8")
    stored = {"evaluations": [{"run_id": "run-2", "mape": 1.0}], "explanations": []}
    monkeypatch.setattr(dashboard_data, "_runs_dir", lambda: tmp_path)
    monkeypatch.setattr(dashboard_data, "_fetch", lambda path, query, **kwargs: stored[query])
    monkeypatch.setattr(
        dashboard_data,
        "evaluation_rows",
        lambda report: pd.DataFrame([{"run_id": report["run"], "mape": float("nan")}]),
    )
    dashboard_data.load_evaluations.clear()
    dashboard_data.load_explanations.clear()
    assert dashboard_data.load_evaluations() == [
        {"run_id": "run-2", "mape": 1.0},
        {"run_id": "run-1", "mape": None},
    ]
    assert dashboard_data.load_explanations() == [{"target": "aqi"}]
    dashboard_data.load_evaluations.clear()
    dashboard_data.load_explanations.clear()
