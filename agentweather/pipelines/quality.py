"""Data quality: delayed vs missing raw hours, gap reports and training-row selection.

Hopsworks makes inserted rows readable only after offline materialisation, which
can lag. An hour with no readable raw row is therefore one of:

* **delayed**: a run recorded writing it (ingestion_log), or it is so recent that
  the log itself may not be readable yet. The data exists; features computed now
  would differ from features computed later, so the row is marked incomplete.
* **missing**: no run wrote it (source outage, skipped cron, the backfill/live gap).
  This is a genuine gap; imputation handles it identically in backfill and live.
"""

import logging

import pandas as pd

from agentweather.feature_store.schemas import WEATHER_FV
from agentweather.features.schema import TS

log = logging.getLogger(__name__)

# Default for Settings.delay_grace_hours: absent hours this recent, newer than any
# readable log row, are treated as delayed (they may still become readable).
LOG_GRACE = pd.Timedelta(6, unit="h")


def classify_absent(
    absent: set, logs: pd.DataFrame, now: pd.Timestamp, grace: pd.Timedelta = LOG_GRACE
) -> tuple[set, set]:
    """Split absent hours into (delayed, missing) using the readable ingestion log.

    `grace` should exceed the usual write-to-read delay (see visibility_latency_s in
    ingestion_log): past it, an unlogged absent hour counts as genuinely missing."""
    written: set = set()
    covered: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    latest_hourly = None  # newest readable hourly run; logs are written in order
    if logs is not None and not logs.empty:
        hourly = logs[logs["mode"] == "hourly"]
        if not hourly.empty:
            latest_hourly = pd.to_datetime(hourly["run_hour"], utc=True).max()
        wrote = logs[logs["rows_raw"].fillna(0) > 0]
        for _, row in wrote.iterrows():
            start = pd.Timestamp(row["range_start"]).tz_convert("UTC")
            end = pd.Timestamp(row["range_end"]).tz_convert("UTC")
            if row["mode"] == "hourly":
                # An hourly run wrote rows stamped with these hours
                written.update(pd.date_range(start, end, freq="h"))
            else:
                covered.append((start, end))  # a backfill fetched this whole range

    delayed, missing = set(), set()
    for h in absent:
        if h in written:
            delayed.add(h)
        elif any(s <= h <= e for s, e in covered):
            missing.add(h)  # a run covered this hour and found no data
        elif h > now - grace and (latest_hourly is None or h > latest_hourly):
            delayed.add(h)  # newer than any readable log: may still appear
        else:
            missing.add(h)
    return delayed, missing


def gap_ranges(present: set, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple]:
    """Contiguous runs of hours in [start, end] with no raw row: [(first, last, n)]."""
    gaps, cur = [], None
    for h in pd.date_range(start, end, freq="h", tz="UTC"):
        if h in present:
            if cur:
                gaps.append((cur[0], cur[1], cur[2]))
                cur = None
        else:
            cur = (cur[0], h, cur[2] + 1) if cur else (h, h, 1)
    if cur:
        gaps.append(cur)
    return gaps


def training_frame(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Same layout as `weather_fv.training_data`: features + helpers + labels."""
    left = features[[TS, *WEATHER_FV.features, "window_complete", "imputed_flags"]]
    right = targets[[TS, *WEATHER_FV.labels, "target_imputed_flags"]]
    return left.merge(right, on=TS, how="left")


def inference_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Same layout as `weather_fv.get_batch_data`: features + inference helpers."""
    return features[[TS, *WEATHER_FV.features, "window_complete", "imputed_flags"]]


def select_training_rows(
    df: pd.DataFrame, labels: list[str] | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rows fit for training on `labels` (default: all), plus how many were excluded
    and why (never silent).

    Excluded: incomplete windows (delayed data), rows where any requested label is
    missing (not due yet, unobserved or imputed label hour), and rows whose features
    are missing (warm-up hours, long gaps). Train per target with `labels=[...]` so a
    missing label for one target does not drop the row for the others."""
    labels = list(labels or WEATHER_FV.labels)
    complete = df["window_complete"].astype(bool)
    has_label = df[labels].notna().all(axis=1)
    has_features = df[list(WEATHER_FV.features)].notna().all(axis=1)
    reasons = {
        "total": len(df),
        "incomplete_window": int((~complete).sum()),
        "no_label": int((complete & ~has_label).sum()),
        "missing_features": int((complete & has_label & ~has_features).sum()),
    }
    keep = complete & has_label & has_features
    reasons["kept"] = int(keep.sum())
    excluded = reasons["total"] - reasons["kept"]
    if excluded:
        log.warning("training rows excluded: %s", reasons)
    return df[keep].reset_index(drop=True), reasons
