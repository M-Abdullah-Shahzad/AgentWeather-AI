from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agentweather.config import Settings
from dashboard import data as dashboard_data
from dashboard import views as dashboard_views
from dashboard.assistant import answer_weather_question

APP = Path(__file__).parents[1] / "dashboard" / "app.py"

FORECASTS = [
    {
        "run_id": "run-1",
        "metric": "temperature_c",
        "target_ts": f"2026-04-01T{hour:02d}:00:00Z",
        "horizon": horizon,
        "value": 20.0 + horizon / 10,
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
FEATURES = pd.DataFrame(
    {
        "ts": pd.date_range("2026-03-30", periods=48, freq="h", tz="UTC"),
        "temperature_c": [20.0 + value / 10 for value in range(48)],
        "humidity_pct": [50.0 + value / 5 for value in range(48)],
        "window_missing_hours": [0] * 47 + [1],
        "window_complete": [True] * 48,
    }
)
REPORTS = [
    {
        "run_id": "2026-04-01",
        "target": "temperature_c",
        "model": "ridge",
        "rmse": 1.0,
        "mae": 0.8,
        "r2": 0.9,
        "baseline_rmse": 2.0,
    }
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
        "load_latest_report": REPORT,
        "load_drift_events": DRIFT,
        "load_agent_calls": CALLS,
        "load_agent_failures": FAILURES,
        "load_features": FEATURES,
        "load_model_reports": REPORTS,
        "load_explanations": EXPLANATIONS,
    }
    for name, value in values.items():
        monkeypatch.setattr(
            dashboard_data, name, lambda *args, fixture=value, **kwargs: fixture
        )


@pytest.mark.parametrize(
    "page",
    [
        "Forecast",
        "Agent activity",
        "EDA",
        "Explainability",
        "Monitoring",
        "Assistant",
    ],
)
def test_dashboard_sections_render_with_fixture_data(dashboard_data_fixtures, page):
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    assert not app.exception

    app.segmented_control(key="dashboard_page").set_value(page).run()

    assert not app.exception
    assert not app.error
    assert app.header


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
        Settings(groq_api_key=""),
    )

    assert "temperature_c: 20.1 to 20.2 °C" in response
    assert "Extreme heat is forecast" in response
    assert "Verified weather summary." in response


def test_assistant_does_not_make_up_values_without_context():
    response = answer_weather_question(
        "What is the temperature?",
        [],
        [],
        None,
        Settings(groq_api_key=""),
    )

    assert response == "No verified forecast, alert, or weather report is currently available."


def test_assistant_accepts_a_question_and_displays_its_answer(
    dashboard_data_fixtures, monkeypatch
):
    monkeypatch.setattr(
        dashboard_views,
        "answer_weather_question",
        lambda question, forecasts, alerts, report: "Grounded response",
    )
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.segmented_control(key="dashboard_page").set_value("Assistant").run()

    app.chat_input[0].set_value("What is forecast?").run()

    assert not app.exception
    assert app.session_state["weather_chat"][-1] == {
        "role": "assistant",
        "content": "Grounded response",
    }
