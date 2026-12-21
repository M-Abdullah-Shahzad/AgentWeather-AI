"""FastAPI endpoints for the persisted weather intelligence outputs."""

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from agentweather.agents.rules import ALERT_RULES, AUDIENCES, METRIC_UNITS
from agentweather.api.queries import (
    AgentCallRecord,
    AgentFailureRecord,
    AlertRecord,
    DriftRecord,
    EvaluationRecord,
    ForecastRecord,
    ObservationRecord,
    QualityRecord,
    ReportRecord,
    WeatherQueries,
)
from agentweather.config import Settings, get_settings
from agentweather.feature_store.factory import open_store
from agentweather.feature_store.schemas import INGESTION_LOG
from agentweather.feature_store.store import FeatureStore

log = logging.getLogger(__name__)

Limit = Annotated[int, Query(ge=1, le=1000)]
# One year of hours, so the history charts need one request
ObservationLimit = Annotated[int, Query(ge=1, le=8784)]
# Filters accept known values only: a typo is an error, not an empty result
Metric = Literal[tuple(METRIC_UNITS)]
Audience = Literal[AUDIENCES]
Level = Literal[tuple(sorted({rule.level for rule in ALERT_RULES}))]
CallingAgent = Literal["alert", "weather_report", "assistant"]
FailingAgent = Literal["alert", "weather_report", "assistant", "forecast"]
CallStatus = Literal["ok", "error"]


class HealthResponse(BaseModel):
    status: str


class ReadinessResponse(BaseModel):
    status: str
    feature_store: str


def _utc(value: datetime | None) -> pd.Timestamp | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _range(
    start: datetime | None, end: datetime | None
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    first, last = _utc(start), _utc(end)
    if first is not None and last is not None and first > last:
        raise HTTPException(status_code=422, detail="start must be at or before end")
    return first, last


def _run(operation: str, query: Callable[[], Any]) -> Any:
    try:
        return query()
    except Exception as exc:
        log.error("API feature-store %s failed (%s)", operation, type(exc).__name__)
        raise HTTPException(status_code=503, detail="feature store unavailable") from None


def create_app(
    settings: Settings | None = None,
    store: FeatureStore | None = None,
) -> FastAPI:
    """Create an API instance; dependencies can be injected for tests."""
    app_settings = settings or get_settings()
    feature_store = store or open_store(app_settings)
    queries = WeatherQueries(feature_store)
    app = FastAPI(title="AgentWeather API", version="1.0.0")
    app.state.settings = app_settings
    app.state.feature_store = feature_store

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadinessResponse, tags=["operations"])
    def ready() -> ReadinessResponse:
        now = pd.Timestamp.now(tz="UTC")
        _run("readiness check", lambda: feature_store.read(INGESTION_LOG, now, now))
        return ReadinessResponse(
            status="ready", feature_store=app_settings.feature_store_backend
        )

    @app.get("/api/v1/forecasts", response_model=list[ForecastRecord], tags=["weather"])
    def forecasts(
        metric: Metric | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Limit = 200,
        latest: bool = False,
    ) -> list[dict]:
        first, last = _range(start, end)
        return _run(
            "forecast query", lambda: queries.forecasts(metric, first, last, limit, latest)
        )

    @app.get("/api/v1/alerts", response_model=list[AlertRecord], tags=["weather"])
    def alerts(
        audience: Audience | None = None,
        level: Level | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Limit = 200,
        active: bool = False,
    ) -> list[dict]:
        first, last = _range(start, end)
        return _run(
            "alert query",
            lambda: queries.alerts(audience, level, first, last, limit, active),
        )

    @app.get("/api/v1/reports/latest", response_model=ReportRecord | None, tags=["weather"])
    def latest_report() -> dict | None:
        return _run("report query", queries.latest_report)

    @app.get("/api/v1/observations", response_model=list[ObservationRecord], tags=["weather"])
    def observations(
        start: datetime | None = None,
        end: datetime | None = None,
        limit: ObservationLimit = 168,
    ) -> list[dict]:
        first, last = _range(start, end)
        return _run("observation query", lambda: queries.observations(first, last, limit))

    @app.get("/api/v1/monitoring/quality", response_model=QualityRecord, tags=["monitoring"])
    def quality() -> dict:
        return _run("quality query", queries.quality)

    @app.get("/api/v1/monitoring/drift", response_model=list[DriftRecord], tags=["monitoring"])
    def drift_events(
        start: datetime | None = None, end: datetime | None = None, limit: Limit = 200
    ) -> list[dict]:
        first, last = _range(start, end)
        return _run("drift query", lambda: queries.drift_events(first, last, limit))

    @app.get(
        "/api/v1/models/evaluations", response_model=list[EvaluationRecord], tags=["models"]
    )
    def evaluations(limit: Limit = 1000) -> list[dict]:
        return _run("evaluation query", lambda: queries.evaluations(limit))

    @app.get("/api/v1/models/explanations", response_model=list[dict], tags=["models"])
    def explanations() -> list[dict]:
        return _run("explanation query", queries.explanations)

    @app.get("/api/v1/agents/calls", response_model=list[AgentCallRecord], tags=["agents"])
    def agent_calls(
        agent: CallingAgent | None = None,
        status: CallStatus | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Limit = 200,
    ) -> list[dict]:
        first, last = _range(start, end)
        return _run(
            "agent-call query", lambda: queries.agent_calls(agent, status, first, last, limit)
        )

    @app.get(
        "/api/v1/agents/failures", response_model=list[AgentFailureRecord], tags=["agents"]
    )
    def agent_failures(
        agent: FailingAgent | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Limit = 200,
    ) -> list[dict]:
        first, last = _range(start, end)
        return _run(
            "agent-failure query", lambda: queries.agent_failures(agent, first, last, limit)
        )

    return app


app = create_app()
