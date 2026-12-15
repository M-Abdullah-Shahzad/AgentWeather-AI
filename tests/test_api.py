from datetime import UTC, datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agentweather.api.app import create_app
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


@pytest.fixture
def api():
    store = MemoryStore()
    settings = Settings(feature_store_backend="local")
    return TestClient(create_app(settings, store)), store


def test_health_and_ready(api):
    client, _ = api
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready", "feature_store": "local"}


def test_forecast_filters_to_latest_per_metric_and_time(api):
    client, store = api
    target = pd.Timestamp("2026-04-01T10:00:00Z")
    store.insert(
        FORECASTS,
        pd.DataFrame(
            [
                {
                    "run_id": run_id,
                    "metric": "temperature_c",
                    "target_ts": target,
                    "horizon": 1,
                    "value": value,
                    "forecast_at": forecast_at,
                    "model": "ridge",
                    "model_version": "1",
                    "shared_state": "{}",
                }
                for run_id, value, forecast_at in (
                    ("older", 20.0, target - pd.Timedelta(2, unit="h")),
                    ("newer", 22.0, target - pd.Timedelta(1, unit="h")),
                )
            ]
        ),
    )

    response = client.get("/api/v1/forecasts?metric=temperature_c&limit=1")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["run_id"] == "newer"
    assert response.json()[0]["value"] == 22.0


def test_forecast_rejects_reversed_range_and_oversized_limit(api):
    client, _ = api
    assert client.get(
        "/api/v1/forecasts?start=2026-04-02T00:00:00Z&end=2026-04-01T00:00:00Z"
    ).status_code == 422
    assert client.get("/api/v1/forecasts?limit=1001").status_code == 422


def test_alerts_filter_and_report_latest(api):
    client, store = api
    created_at = pd.Timestamp("2026-04-01T10:00:00Z")
    store.insert(
        ALERTS,
        pd.DataFrame(
            [
                {
                    "alert_id": "public",
                    "created_at": created_at,
                    "metric": "aqi",
                    "level": "high",
                    "audience": "public",
                    "message": "Unhealthy",
                    "rule_id": "aqi_unhealthy",
                },
                {
                    "alert_id": "workers",
                    "created_at": created_at,
                    "metric": "aqi",
                    "level": "high",
                    "audience": "outdoor_workers",
                    "message": "Unhealthy",
                    "rule_id": "aqi_unhealthy",
                },
            ]
        ),
    )
    store.insert(
        WEATHER_REPORTS,
        pd.DataFrame(
            [
                {
                    "report_id": report_id,
                    "created_at": created,
                    "text": report_id,
                    "model": "template",
                    "fallback": True,
                }
                for report_id, created in (
                    ("first", created_at),
                    ("latest", created_at + pd.Timedelta(1, unit="h")),
                )
            ]
        ),
    )

    assert [row["audience"] for row in client.get("/api/v1/alerts?audience=public").json()] == [
        "public"
    ]
    assert client.get("/api/v1/reports/latest").json()["report_id"] == "latest"


def test_drift_events_order_and_empty_report(api):
    client, store = api
    assert client.get("/api/v1/reports/latest").json() is None
    store.insert(
        DRIFT_LOG,
        pd.DataFrame(
            [
                {
                    "event_id": "older",
                    "observed_at": pd.Timestamp("2026-04-01T09:00:00Z"),
                    "metric": "temperature_c",
                    "drift_type": "data",
                    "score": 0.3,
                    "threshold": 0.2,
                    "action_taken": "none",
                },
                {
                    "event_id": "newer",
                    "observed_at": pd.Timestamp("2026-04-01T10:00:00Z"),
                    "metric": "temperature_c",
                    "drift_type": "data",
                    "score": 0.4,
                    "threshold": 0.2,
                    "action_taken": "dispatch",
                },
            ]
        ),
    )

    assert [row["event_id"] for row in client.get("/api/v1/monitoring/drift").json()] == [
        "newer",
        "older",
    ]


def test_store_errors_are_reported_as_unavailable(api):
    client, store = api

    def fail_read(*args, **kwargs):
        raise RuntimeError("private connection detail")

    store.read = fail_read
    response = client.get("/api/v1/forecasts")
    assert response.status_code == 503
    assert response.json() == {"detail": "feature store unavailable"}


def test_agent_activity_endpoints_expose_safe_fields_and_filters(api):
    client, store = api
    called_at = pd.Timestamp("2026-04-01T10:00:00Z")
    store.insert(
        AGENT_CALL_LOG,
        pd.DataFrame(
            [
                {
                    "call_id": "call-1",
                    "called_at": called_at,
                    "agent": "weather_report",
                    "prompt": "private prompt",
                    "response": "provider response",
                    "latency_ms": 10.0,
                    "status": "ok",
                    "model": "fallback",
                    "prompt_tokens": 900,
                    "completion_tokens": 100,
                    "requests_left": 99,
                    "tokens_left": 7000,
                },
                {
                    "call_id": "call-2",
                    "called_at": called_at,
                    "agent": "weather_report",
                    "prompt": "private prompt",
                    "response": "",
                    "latency_ms": 20.0,
                    "status": "error",
                    "model": "primary",
                    "prompt_tokens": 900,
                    "completion_tokens": 100,
                    "requests_left": 99,
                    "tokens_left": 7000,
                },
            ]
        ),
    )
    store.insert(
        AGENT_FAILURE_LOG,
        pd.DataFrame(
            [
                {
                    "call_id": "call-2",
                    "failed_at": called_at,
                    "agent": "weather_report",
                    "error_type": "RuntimeError",
                    "message": "provider attempt failed; details redacted",
                    "fallback_used": True,
                }
            ]
        ),
    )

    calls = client.get("/api/v1/agents/calls?status=error").json()
    failures = client.get("/api/v1/agents/failures").json()

    assert len(calls) == 1
    assert calls[0]["call_id"] == "call-2"
    assert calls[0]["prompt_tokens"] == 900 and calls[0]["requests_left"] == 99
    assert "prompt" not in calls[0] and "response" not in calls[0]
    assert failures[0]["fallback_used"] is True
    assert "message" not in failures[0]


def test_api_accepts_timezone_aware_datetime_parameter(api):
    client, _ = api
    response = client.get(
        "/api/v1/forecasts",
        params={
            "start": datetime(2026, 4, 1, tzinfo=UTC).isoformat(),
            "end": datetime(2026, 4, 2, tzinfo=UTC).isoformat(),
        },
    )
    assert response.status_code == 200


def test_active_alerts_exclude_hazards_that_are_over(api, tmp_path):
    from tests.test_agents import _agents

    client, store = api
    now = pd.Timestamp.now(tz="UTC").floor("h").tz_localize(None)
    hour = pd.Timedelta(1, unit="h")
    _agents(tmp_path, store, overrides={"aqi": 180.0, "uv_index": 9.0})(now - 2 * hour)
    _agents(tmp_path, store, overrides={"aqi": 180.0})(now - hour)

    assert len(client.get("/api/v1/alerts").json()) == 6
    active = client.get("/api/v1/alerts?active=true").json()
    assert {row["rule_id"] for row in active} == {"aqi_unhealthy"}
    assert len(client.get("/api/v1/alerts?active=true&audience=public").json()) == 1

    latest = client.get("/api/v1/forecasts?latest=true&limit=1000").json()
    assert len({row["run_id"] for row in latest}) == 1
    assert len(latest) == 8 * 24


def test_active_alerts_are_empty_when_the_agents_stopped(api, tmp_path):
    from tests.test_agents import _agents

    client, store = api
    _agents(tmp_path, store, overrides={"aqi": 180.0})("2026-01-01 07:00")
    assert len(client.get("/api/v1/alerts").json()) == 3
    assert client.get("/api/v1/alerts?active=true").json() == []
