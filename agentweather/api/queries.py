"""Read queries over the Feature Store, shared by the HTTP API and the dashboard."""

import json
from datetime import datetime

import pandas as pd
from pydantic import BaseModel

from agentweather.agents.graph import latest_shared_state
from agentweather.feature_store.schemas import (
    AGENT_CALL_LOG,
    AGENT_FAILURE_LOG,
    ALERTS,
    DRIFT_LOG,
    FORECASTS,
    MODEL_EVALUATIONS,
    MODEL_EXPLANATIONS,
    WEATHER_REPORTS,
    FeatureGroupSpec,
)
from agentweather.feature_store.store import FeatureStore

DAY = pd.Timedelta(24, unit="h")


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
    prompt_tokens: int
    completion_tokens: int
    requests_left: int
    tokens_left: int


class AgentFailureRecord(BaseModel):
    call_id: str
    failed_at: datetime
    agent: str
    error_type: str
    fallback_used: bool


class EvaluationRecord(BaseModel):
    run_id: str
    trained_at: datetime
    target: str
    model: str
    selected: bool
    production_ready: bool
    primary_metric: str
    validation_score: float | None
    validation_relative: float | None
    test_score: float | None
    test_skill: float | None
    rmse: float | None
    mae: float | None
    r2: float | None


def _records(frame: pd.DataFrame, model: type[BaseModel]) -> list[dict]:
    if frame.empty:
        return []
    rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
    return [model.model_validate(row).model_dump(mode="json") for row in rows]


def _now(now: pd.Timestamp | None) -> pd.Timestamp:
    return now if now is not None else pd.Timestamp.now(tz="UTC")


class WeatherQueries:
    def __init__(self, store: FeatureStore) -> None:
        self.store = store

    def forecasts(
        self, metric=None, start=None, end=None, limit: int = 200, latest: bool = False
    ) -> list[dict]:
        """Newest forecast per metric and hour; `latest` keeps only the newest run."""
        if latest and start is None:
            start = _now(None) - 2 * DAY  # enough to show an outage as old data
        frame = self.store.read(FORECASTS, start, end)
        if latest and not frame.empty:
            newest = frame.sort_values(["forecast_at", "run_id"]).iloc[-1]["run_id"]
            frame = frame[frame["run_id"] == newest]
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

    def alerts(
        self,
        audience=None,
        level=None,
        start=None,
        end=None,
        limit: int = 200,
        active: bool = False,
        now: pd.Timestamp | None = None,
    ) -> list[dict]:
        """Issued alerts; `active` keeps those whose hazard is still forecast by the
        newest agent run of the last 24 h."""
        if active:
            hazards = latest_shared_state(self.store, _now(now)).get("active_alerts", {})
            ids = {alert_id for hazard in hazards.values() for alert_id in hazard["alert_ids"]}
            if not ids:
                return []
            issued = [pd.Timestamp(h["alerted_at"]) for h in hazards.values()]
            frame = self.store.read(ALERTS, min(issued), None)
            frame = frame[frame["alert_id"].isin(ids)]
        else:
            frame = self.store.read(ALERTS, start, end)
        if audience is not None:
            frame = frame[frame["audience"] == audience]
        if level is not None:
            frame = frame[frame["level"] == level]
        return _records(
            frame.sort_values("created_at", ascending=False).head(limit), AlertRecord
        )

    def latest_report(self) -> dict | None:
        rows = self._newest(WEATHER_REPORTS, ReportRecord, None, None, 1)
        return rows[0] if rows else None

    def drift_events(self, start=None, end=None, limit: int = 200) -> list[dict]:
        return self._newest(DRIFT_LOG, DriftRecord, start, end, limit)

    def agent_calls(
        self, agent=None, status=None, start=None, end=None, limit: int = 200
    ) -> list[dict]:
        return self._newest(
            AGENT_CALL_LOG, AgentCallRecord, start, end, limit, agent=agent, status=status
        )

    def agent_failures(self, agent=None, start=None, end=None, limit: int = 200) -> list[dict]:
        return self._newest(
            AGENT_FAILURE_LOG, AgentFailureRecord, start, end, limit, agent=agent
        )

    def evaluations(self, limit: int = 1000) -> list[dict]:
        return self._newest(MODEL_EVALUATIONS, EvaluationRecord, None, None, limit)

    def explanations(self) -> list[dict]:
        """The newest SHAP explanation of each forecast target."""
        frame = self.store.read(MODEL_EXPLANATIONS)
        if frame.empty:
            return []
        newest = frame.sort_values(["trained_at", "run_id"]).drop_duplicates(
            "target", keep="last"
        )
        return [json.loads(payload) for payload in newest.sort_values("target")["payload"]]

    def _newest(
        self, spec: FeatureGroupSpec, model: type[BaseModel], start, end, limit: int, **equals
    ) -> list[dict]:
        frame = self.store.read(spec, start, end)
        for column, value in equals.items():
            if value is not None:
                frame = frame[frame[column] == value]
        return _records(
            frame.sort_values(spec.event_time, ascending=False).head(limit), model
        )
