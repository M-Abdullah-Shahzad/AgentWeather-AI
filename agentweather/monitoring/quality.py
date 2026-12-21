"""Input freshness, missingness and physical-range checks for weather observations."""

from dataclasses import asdict, dataclass

import pandas as pd

from agentweather.feature_store.schemas import RANGES
from agentweather.features.schema import TS

# AQICN has no history and reports irregularly, so gaps in it are expected
OPTIONAL_COLUMNS = {"aqi_aqicn"}


@dataclass(frozen=True)
class QualityReport:
    rows: int
    duplicate_timestamps: int
    missing_fraction: dict[str, float]
    out_of_range: dict[str, int]
    latest_observation: str | None
    staleness_hours: float | None
    stale: bool
    healthy: bool

    def to_dict(self) -> dict:
        return asdict(self)


def assess_quality(
    frame: pd.DataFrame,
    now: pd.Timestamp | None = None,
    max_staleness_hours: float = 3.0,
    max_missing_fraction: float = 0.2,
) -> QualityReport:
    if max_staleness_hours < 0 or not 0 <= max_missing_fraction <= 1:
        raise ValueError("invalid quality thresholds")
    if TS not in frame.columns:
        raise ValueError(f"weather frame must include {TS}")
    times = pd.to_datetime(frame[TS], utc=True, errors="coerce")
    valid_times = times.dropna()
    latest = valid_times.max() if not valid_times.empty else None
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
    stale_hours = (
        float((current - latest).total_seconds() / 3600) if latest is not None else None
    )
    stale = stale_hours is None or stale_hours > max_staleness_hours
    missing = {
        column: float(frame[column].isna().mean())
        for column in frame.columns
        if column != TS and pd.api.types.is_numeric_dtype(frame[column])
    }
    out_of_range = {}
    for column, (lower, upper) in RANGES.items():
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid = pd.Series(False, index=frame.index)
        if lower is not None:
            invalid |= values < lower
        if upper is not None:
            invalid |= values > upper
        if invalid.any():
            out_of_range[column] = int(invalid.sum())
    duplicates = int(times.duplicated().sum())
    healthy = (
        not stale
        and duplicates == 0
        and not out_of_range
        and all(
            value <= max_missing_fraction
            for column, value in missing.items()
            if column not in OPTIONAL_COLUMNS
        )
    )
    return QualityReport(
        rows=len(frame),
        duplicate_timestamps=duplicates,
        missing_fraction=missing,
        out_of_range=out_of_range,
        latest_observation=None if latest is None else latest.isoformat(),
        staleness_hours=stale_hours,
        stale=stale,
        healthy=healthy,
    )
