"""FastAPI endpoints for the persisted weather intelligence outputs."""

import logging
from datetime import datetime
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from agentweather.config import Settings, get_settings
from agentweather.feature_store.factory import open_store
from agentweather.feature_store.schemas import (
    AGENT_CALL_LOG,
    AGENT_FAILURE_LOG,
    ALERTS,
    DRIFT_LOG,
    FORECASTS,
    WEATHER_REPORTS,
)
from agentweather.feature_store.store import FeatureStore

log = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: str


class ReadinessResponse(BaseModel):
    status: str
    feature_store: str


class ForecastRecord(BaseModel):
    run_id: str
    metric: str
    target_ts: datetime
    horizon: int
    value: float
    forecast_at: datetime
    model: str
    model_version: str


class AlertRecord(BaseModel):
    alert_id: str
    created_at: datetime
    metric: str
    level: str
    audience: str
    message: str
    rule_id: str


class ReportRecord(BaseModel):
    report_id: str
    created_at: datetime
    text: str
    model: str
    fallback: bool


class DriftRecord(BaseModel):
    event_id: str
    observed_at: datetime
    metric: str
    drift_type: str
    score: float
    threshold: float
    action_taken: str


class AgentCallRecord(BaseModel):
    call_id: str
    called_at: datetime
    agent: str
    latency_ms: float
    status: str
    model: str


class AgentFailureRecord(BaseModel):
    call_id: str
    failed_at: datetime
    agent: str
    error_type: str
    fallback_used: bool


def _records(frame: pd.DataFrame, model: type[BaseModel]) -> list[dict]:
    if frame.empty:
        return []
    return [model.model_validate(row).model_dump(mode="json") for row in frame.to_dict("records")]


def _store_error(operation: str, exc: Exception) -> HTTPException:
    log.error("API feature-store %s failed (%s)", operation, type(exc).__name__)
    return HTTPException(status_code=503, detail="feature store unavailable")


def _utc(value: datetime | None) -> pd.Timestamp | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if not isinstance(stamp, pd.Timestamp):
        raise ValueError("query time is invalid")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def create_app(
    settings: Settings | None = None,
    store: FeatureStore | None = None,
) -> FastAPI:
    """Create an API instance; dependencies can be injected for tests."""
    app_settings = settings or get_settings()
    feature_store = store or open_store(app_settings)
    app = FastAPI(title="AgentWeather API", version="1.0.0")
    app.state.settings = app_settings
    app.state.feature_store = feature_store

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadinessResponse, tags=["operations"])
    def ready() -> ReadinessResponse:
        try:
            feature_store.read(FORECASTS)
        except Exception as exc:
            raise _store_error("readiness check", exc) from None
        return ReadinessResponse(
            status="ready", feature_store=app_settings.feature_store_backend
        )

    @app.get("/api/v1/forecasts", response_model=list[ForecastRecord], tags=["weather"])
    def forecasts(
        metric: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> list[dict]:
        start_time, end_time = _utc(start), _utc(end)
        if start_time is not None and end_time is not None and start_time > end_time:
            raise HTTPException(status_code=422, detail="start must be at or before end")
        try:
            frame = feature_store.read(FORECASTS, start_time, end_time)
        except Exception as exc:
            raise _store_error("forecast query", exc) from None
        if metric is not None:
            frame = frame[frame["metric"] == metric]
        if not frame.empty:
            frame = (
                frame.sort_values(["forecast_at", "run_id"])
                .drop_duplicates(["metric", "target_ts"], keep="last")
                .sort_values(["target_ts", "metric"])
                .tail(limit)
            )
        return _records(frame, ForecastRecord)

    @app.get("/api/v1/alerts", response_model=list[AlertRecord], tags=["weather"])
    def alerts(
        audience: str | None = None,
        level: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> list[dict]:
        start_time, end_time = _utc(start), _utc(end)
        if start_time is not None and end_time is not None and start_time > end_time:
            raise HTTPException(status_code=422, detail="start must be at or before end")
        try:
            frame = feature_store.read(ALERTS, start_time, end_time)
        except Exception as exc:
            raise _store_error("alert query", exc) from None
        if audience is not None:
            frame = frame[frame["audience"] == audience]
        if level is not None:
            frame = frame[frame["level"] == level]
        frame = frame.sort_values("created_at", ascending=False).head(limit)
        return _records(frame, AlertRecord)

    @app.get("/api/v1/reports/latest", response_model=ReportRecord | None, tags=["weather"])
    def latest_report() -> dict | None:
        try:
            frame = feature_store.read(WEATHER_REPORTS)
        except Exception as exc:
            raise _store_error("report query", exc) from None
        if frame.empty:
            return None
        row = frame.sort_values("created_at").iloc[-1].to_dict()
        return ReportRecord.model_validate(row).model_dump(mode="json")

    @app.get("/api/v1/monitoring/drift", response_model=list[DriftRecord], tags=["monitoring"])
    def drift_events(
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> list[dict]:
        start_time, end_time = _utc(start), _utc(end)
        if start_time is not None and end_time is not None and start_time > end_time:
            raise HTTPException(status_code=422, detail="start must be at or before end")
        try:
            frame = feature_store.read(DRIFT_LOG, start_time, end_time)
        except Exception as exc:
            raise _store_error("drift query", exc) from None
        frame = frame.sort_values("observed_at", ascending=False).head(limit)
        return _records(frame, DriftRecord)

    @app.get("/api/v1/agents/calls", response_model=list[AgentCallRecord], tags=["agents"])
    def agent_calls(
        agent: str | None = None,
        status: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> list[dict]:
        start_time, end_time = _utc(start), _utc(end)
        if start_time is not None and end_time is not None and start_time > end_time:
            raise HTTPException(status_code=422, detail="start must be at or before end")
        try:
            frame = feature_store.read(AGENT_CALL_LOG, start_time, end_time)
        except Exception as exc:
            raise _store_error("agent-call query", exc) from None
        if agent is not None:
            frame = frame[frame["agent"] == agent]
        if status is not None:
            frame = frame[frame["status"] == status]
        frame = frame.sort_values("called_at", ascending=False).head(limit)
        return _records(frame, AgentCallRecord)

    @app.get(
        "/api/v1/agents/failures", response_model=list[AgentFailureRecord], tags=["agents"]
    )
    def agent_failures(
        agent: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> list[dict]:
        start_time, end_time = _utc(start), _utc(end)
        if start_time is not None and end_time is not None and start_time > end_time:
            raise HTTPException(status_code=422, detail="start must be at or before end")
        try:
            frame = feature_store.read(AGENT_FAILURE_LOG, start_time, end_time)
        except Exception as exc:
            raise _store_error("agent-failure query", exc) from None
        if agent is not None:
            frame = frame[frame["agent"] == agent]
        frame = frame.sort_values("failed_at", ascending=False).head(limit)
        return _records(frame, AgentFailureRecord)

    return app


app = create_app()
