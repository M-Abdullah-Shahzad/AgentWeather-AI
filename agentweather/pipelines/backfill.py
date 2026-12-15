"""Historical backfill with the same transformation as the hourly run.

* Fetches history in date chunks (no gaps, no overlaps) and writes raw rows.
* Stops at `history_cutoff()` (now - 5 days): Open-Meteo's newest days are
  provisional. The hourly run covers live hours; the 5-day gap between the two is
  closed by re-running the backfill later (`--fill-gaps`).
* Builds features for [start, end] from the fetched rows plus 7 days of readable
  raw history before `start` (lag/rolling warm-up), exactly like the hourly window.
* Feature rows the hourly run served with a complete window are never touched.
  Rows a backfill wrote earlier are recomputed (same values for the same data), so
  re-running a backfill repairs rows from a chunk whose API call failed. Upserts
  on the primary key mean repeated backfills never create duplicates.
* Hours of a chunk where a source failed are "unavailable": their rows, and rows
  whose window contains them, are written with window_complete = False so they are
  excluded from training until a later backfill succeeds.
"""

import logging
from collections.abc import Callable
from datetime import date

import pandas as pd

from agentweather.config import Settings
from agentweather.feature_store.schemas import (
    INGESTION_LOG,
    RAW_OBSERVATIONS,
    WEATHER_FEATURES,
    WEATHER_FV,
    WEATHER_TARGETS,
)
from agentweather.feature_store.store import FeatureStore
from agentweather.features.schema import TS
from agentweather.ingestion.collect import Collection, collect_history, history_cutoff
from agentweather.pipelines import core
from agentweather.pipelines.hourly import RunReport, log_row
from agentweather.pipelines.quality import classify_absent, gap_ranges

log = logging.getLogger(__name__)

CHUNK_DAYS = 30


def run_backfill(
    settings: Settings,
    store: FeatureStore,
    start: date,
    end: date,
    now: pd.Timestamp | None = None,
    *,
    collect: Callable[..., Collection] = collect_history,
    chunk_days: int = CHUNK_DAYS,
) -> RunReport:
    started_at = pd.Timestamp.now(tz="UTC")
    cutoff = history_cutoff(now.floor("h") if now is not None else None)
    range_start = pd.Timestamp(start, tz="UTC")
    range_end = min(pd.Timestamp(end, tz="UTC") + pd.Timedelta(23, unit="h"), cutoff)
    report = RunReport(
        run_id=f"backfill-{range_start:%Y%m%d}-{range_end:%Y%m%dT%H00Z}",
        run_hour=range_end,
        mode="backfill",
    )
    if range_end < range_start:
        report.status = "nothing_to_do"
        report.notes.append(f"range ends after the backfill cutoff {cutoff}")
        return report

    # 1. Fetch and store raw rows chunk by chunk
    fetched, unavailable = [], set()
    for chunk_start, chunk_end in core.date_chunks(start, range_end.date(), chunk_days):
        c = collect(settings, chunk_start, chunk_end, now=now)
        for name, st in c.status.items():
            key = f"{name}[{chunk_start:%Y-%m-%d}]"
            report.source_status[key] = st
        if not all(core.status_ok(st) for st in c.status.values()):
            first = pd.Timestamp(chunk_start, tz="UTC")
            last = min(pd.Timestamp(chunk_end, tz="UTC") + pd.Timedelta(23, unit="h"), range_end)
            unavailable |= set(core.hours(first, last))
            report.notes.append(f"source failure in chunk {chunk_start}..{chunk_end}")
        raw, nulled = core.raw_rows(c, report.run_id, started_at)
        for col, n in nulled.items():
            report.nulled_values[col] = report.nulled_values.get(col, 0) + n
        if not raw.empty:
            report.rows_raw += store.insert(RAW_OBSERVATIONS, raw)
            fetched.append(raw)
    fetched_raw = core.merge_raw(*fetched)

    # 2. Warm-up window before `start` from readable history
    window_start = range_start - pd.Timedelta(core.WINDOW_HOURS, unit="h")
    warm = store.read(RAW_OBSERVATIONS, window_start, range_start - core.HOUR)
    window_raw = core.merge_raw(warm, fetched_raw)
    present = set(pd.to_datetime(window_raw[TS], utc=True)) if not window_raw.empty else set()
    all_hours = core.hours(window_start, range_end)

    # Inside the fetched range an absent hour is genuinely missing; only warm-up
    # hours can be delayed (written by an earlier run, not yet readable).
    warm_absent = {h for h in all_hours if h < range_start and h not in present}
    logs = store.read(INGESTION_LOG, window_start, range_end)
    grace = pd.Timedelta(settings.delay_grace_hours, unit="h")
    delayed, _ = classify_absent(warm_absent, logs, started_at.floor("h"), grace)
    delayed |= unavailable

    # 3. Features and labels; rows the hourly run served complete are kept as served
    built = core.build(window_raw, window_start, range_end)
    quality = core.window_quality(all_hours, present, delayed)
    features = core.feature_rows(built, quality, "backfill", started_at)
    features = features[features[TS] >= range_start]
    existing = store.read(WEATHER_FEATURES, range_start, range_end)
    if not existing.empty:
        served = existing["window_complete"].astype(bool) & (existing["run_mode"] == "hourly")
        features = features[~features[TS].isin(existing[served][TS])]
    if not features.empty:
        report.rows_features = store.insert(WEATHER_FEATURES, features)

    targets = core.target_rows(built, started_at)
    # Same rule as the hourly run: only labels whose hour was actually observed (and
    # not in a chunk where a source failed). Labels are never served, so recomputing
    # existing ones is safe.
    observed = present - unavailable
    targets = targets[(targets[TS] >= range_start) & targets["target_ts"].isin(observed)]
    if not targets.empty:
        report.rows_targets = store.insert(WEATHER_TARGETS, targets)
    store.ensure_feature_view(WEATHER_FV)

    last = quality[quality[TS] == range_end].iloc[0]
    report.window_missing_hours = int(last["window_missing_hours"])
    report.window_delayed_hours = int(last["window_delayed_hours"])
    gaps = gap_ranges(present, range_start, range_end)
    if gaps:
        report.notes.append(f"{sum(g[2] for g in gaps)} hours with no data in {len(gaps)} gaps")
    if not all(core.status_ok(s) for s in report.source_status.values()):
        report.status = "partial"

    finished_at = pd.Timestamp.now(tz="UTC")
    store.insert(INGESTION_LOG, log_row(report, started_at, finished_at, range_start, range_end))
    return report


def fill_gaps_range(
    store: FeatureStore, days: int, now: pd.Timestamp | None = None
) -> tuple[date, date] | None:
    """Date range from the earliest hour without raw data or without a feature row in
    the last `days` days to the cutoff, or None."""
    now = (now if now is not None else pd.Timestamp.now(tz="UTC")).floor("h")
    cutoff = history_cutoff(now)
    start = cutoff - pd.Timedelta(days, unit="D")
    raw = store.read(RAW_OBSERVATIONS, start, cutoff)
    present = set(pd.to_datetime(raw[TS], utc=True)) if not raw.empty else set()
    rows = store.read(WEATHER_FEATURES, start, cutoff)
    present &= set(pd.to_datetime(rows[TS], utc=True)) if not rows.empty else set()
    gaps = gap_ranges(present, start, cutoff)
    if not gaps:
        return None
    return gaps[0][0].date(), cutoff.date()
