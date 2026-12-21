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
    RAW_OBSERVATIONS,
    WEATHER_FEATURES,
    WEATHER_REPORTS,
    FeatureGroupSpec,
)
from agentweather.feature_store.store import FeatureStore
from agentweather.features.schema import TS
from agentweather.monitoring.quality import assess_quality

DAY = pd.Timedelta(24, unit="h")


class ForecastRecord(BaseModel):
    run_id: str
    metric: str
    target_ts: datetime
    horizon: int
    value: float
    confidence: str
    typical_error: float | None
    forecast_at: datetime
    model: str
    model_version: str


class ObservationRecord(BaseModel):
    """One observed hour; gaps were filled when `imputed` is true."""

    ts: datetime
    aqi: float | None
    temperature_c: float | None
    precip_mm: float | None
    humidity_pct: float | None
    uv_index: float | None
    wind_speed_ms: float | None
    pressure_hpa: float | None
    pm2_5: float | None
    imputed: bool


class StationCheck(BaseModel):
    """Computed air quality against the city's AQICN station, a separate measurement."""

    hours_compared: int
    mean_difference: float | None  # computed minus station
    mean_absolute_difference: float | None
    latest_station_aqi: float | None
    latest_station_ts: datetime | None


class QualityRecord(BaseModel):
    healthy: bool
    stale: bool
    latest_observation: datetime | None
    staleness_hours: float | None
    hours_checked: int
    duplicate_hours: int
    missing_fraction: dict[str, float]  # columns with gaps only
    out_of_range: dict[str, int]
    station: StationCheck
    metrics_without_forecast: dict[str, str]
    notes: list[str]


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

    def observations(self, start=None, end=None, limit: int = 168) -> list[dict]:
        """The newest `limit` observed hours, oldest first."""
        if start is None and end is None:
            start = _now(None) - pd.Timedelta(limit, unit="h")
        frame = self.store.read(WEATHER_FEATURES, start, end)
        if frame.empty:
            return []
        frame = frame.sort_values(TS).drop_duplicates(TS, keep="last").tail(limit)
        return _records(
            frame.assign(imputed=frame["imputed_flags"].fillna(0).astype("int64") != 0),
            ObservationRecord,
        )

    def quality(self, now: pd.Timestamp | None = None) -> dict:
        """Input checks for the last 24 h, the station comparison for the last 7 days and
        what the newest agent run could not do."""
        now = _now(now)
        week = self.store.read(WEATHER_FEATURES, now - 7 * DAY, now)
        state = latest_shared_state(self.store, now)
        day = week[pd.to_datetime(week[TS], utc=True) > now - DAY]
        report = assess_quality(day, now=now)
        missing = {k: v for k, v in report.missing_fraction.items() if v > 0}
        return QualityRecord(
            healthy=report.healthy,
            stale=report.stale,
            latest_observation=report.latest_observation,
            staleness_hours=report.staleness_hours,
            hours_checked=report.rows,
            duplicate_hours=report.duplicate_timestamps,
            missing_fraction=missing,
            out_of_range=report.out_of_range,
            station=self._station(week, now),
            metrics_without_forecast=state.get("failed_metrics", {}),
            notes=state.get("monitoring_notes", []),
        ).model_dump(mode="json")

    def _station(self, features: pd.DataFrame, now: pd.Timestamp) -> StationCheck:
        raw = self.store.read(RAW_OBSERVATIONS, now - 7 * DAY, now)
        station = raw.assign(**{TS: pd.to_datetime(raw[TS], utc=True)})
        station = station.dropna(subset=["aqi_aqicn"]).sort_values(TS)
        station = station.drop_duplicates(TS, keep="last").set_index(TS)["aqi_aqicn"]
        computed = features.assign(**{TS: pd.to_datetime(features[TS], utc=True)})
        computed = computed.drop_duplicates(TS, keep="last").set_index(TS)["aqi"]
        gap = (computed - station).dropna()
        return StationCheck(
            hours_compared=len(gap),
            mean_difference=float(gap.mean()) if len(gap) else None,
            mean_absolute_difference=float(gap.abs().mean()) if len(gap) else None,
            latest_station_aqi=float(station.iloc[-1]) if len(station) else None,
            latest_station_ts=station.index[-1] if len(station) else None,
        )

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
