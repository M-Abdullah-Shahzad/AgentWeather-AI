"""Hourly ingestion: collect the current hour, store it, and write features and labels.

For run hour H (feature hour F = H - 1, the newest hour whose observations are in):
1. Collect live sources; write their rows to `raw_observations` (upsert).
2. Read readable raw rows for [H - 192 h, H - 1 h] and add this run's rows.
3. Fetch absent hours that no readable log accounts for from Open-Meteo, so an outage
   does not leave lag features empty. Classify the rest as delayed or missing
   (see quality.py).
4. Build features with the shared transformation (core.build) and write:
   * the feature row for F, plus repairs among the 24 h before F (after an outage,
     back to its first recovered hour): rows written with
     an incomplete window that are now complete, and rows that are missing entirely
     (e.g. an interrupted run) once no readable log says they were written;
   * label rows for t in [H - 48 h, H - 24 h] whose label hour was observed.
5. Measure how long this run's raw rows take to become readable.
6. Write one `ingestion_log` row (source status, counts, quality, latency).

Every write is an upsert on the primary key, so a retried run never duplicates rows.
A run that fails part-way leaves no log row; the next runs repair what it missed.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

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
from agentweather.ingestion.collect import Collection, collect_live, collect_recent
from agentweather.pipelines import core
from agentweather.pipelines.quality import classify_absent

log = logging.getLogger(__name__)

REPAIR_HOURS = 24
# Extra history so every repaired row's own 7-day window is in memory
READ_HOURS = core.WINDOW_HOURS + REPAIR_HOURS + 1


def status_category(status: str) -> str:
    return status.split(":", 1)[0].strip()


@dataclass
class RunReport:
    run_id: str
    run_hour: pd.Timestamp
    mode: str
    source_status: dict[str, str] = field(default_factory=dict)
    nulled_values: dict[str, int] = field(default_factory=dict)
    rows_raw: int = 0
    rows_features: int = 0
    rows_targets: int = 0
    window_missing_hours: int = 0
    window_delayed_hours: int = 0
    visibility_latency_s: float | None = None
    visibility_timed_out: bool = False
    status: str = "ok"
    notes: list[str] = field(default_factory=list)


def wait_until_visible(
    store: FeatureStore,
    written: pd.DataFrame,
    timeout_s: float,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    first_wait_s: float = 5.0,
) -> tuple[float | None, bool]:
    """Poll until every (source, ts) row in `written` is readable.
    Returns (latency in seconds or None, timed_out)."""
    if written.empty or timeout_s <= 0:
        return None, False
    stamps = pd.to_datetime(written[TS], utc=True)
    keys = set(zip(written["source"], stamps, strict=True))
    t0, wait = clock(), first_wait_s
    while True:
        back = store.read(RAW_OBSERVATIONS, stamps.min(), stamps.max())
        seen = set(zip(back["source"], pd.to_datetime(back[TS], utc=True), strict=True))
        elapsed = clock() - t0
        if keys <= seen:
            return round(elapsed, 1), False
        if elapsed >= timeout_s:
            return None, True
        sleep(min(wait, max(0.0, timeout_s - elapsed)))
        wait = min(wait * 2, 60.0)


def log_row(report: RunReport, started_at, finished_at, range_start, range_end) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run_id": report.run_id,
                "run_hour": report.run_hour,
                "mode": report.mode,
                "range_start": range_start,
                "range_end": range_end,
                "started_at": started_at,
                "finished_at": finished_at,
                # Categories only: raw status text can quote request details
                "source_status": json.dumps(
                    {k: status_category(v) for k, v in sorted(report.source_status.items())}
                ),
                "rows_raw": report.rows_raw,
                "rows_features": report.rows_features,
                "rows_targets": report.rows_targets,
                "window_missing_hours": report.window_missing_hours,
                "window_delayed_hours": report.window_delayed_hours,
                "visibility_latency_s": (
                    float("nan")
                    if report.visibility_latency_s is None
                    else report.visibility_latency_s
                ),
                "visibility_timed_out": report.visibility_timed_out,
                "status": report.status,
            }
        ]
    )


def _written_feature_hours(logs: pd.DataFrame) -> set:
    """Feature hours that readable hourly log rows say were written."""
    if logs is None or logs.empty:
        return set()
    done = logs[(logs["mode"] == "hourly") & (logs["rows_features"].fillna(0) > 0)]
    return set(pd.to_datetime(done["run_hour"], utc=True) - core.FEATURE_LAG)


def _recover(
    settings: Settings,
    store: FeatureStore,
    catch_up: Callable[[Settings, pd.Timestamp, int], Collection],
    hour: pd.Timestamp,
    missing: set,
    report: RunReport,
    started_at: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch and store raw rows for `missing` hours; rows of other hours are ignored."""
    past_hours = int((hour - min(missing)) / core.HOUR)
    raw, _ = core.raw_rows(catch_up(settings, hour, past_hours), report.run_id, started_at)
    if raw.empty:
        report.notes.append(f"could not recover {len(missing)} missing hours")
        return raw
    raw = raw[pd.to_datetime(raw[TS], utc=True).isin(missing)].reset_index(drop=True)
    if not raw.empty:
        report.rows_raw += store.insert(RAW_OBSERVATIONS, raw)
        report.notes.append(f"recovered {raw[TS].nunique()} of {len(missing)} missing hours")
    return raw


def run_hourly(
    settings: Settings,
    store: FeatureStore,
    now: pd.Timestamp | None = None,
    *,
    collect: Callable[[Settings, pd.Timestamp], Collection] = collect_live,
    catch_up: Callable[[Settings, pd.Timestamp, int], Collection] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> RunReport:
    if catch_up is None and collect is collect_live:
        catch_up = collect_recent
    started_at = pd.Timestamp.now(tz="UTC")
    hour = (now if now is not None else started_at).floor("h")
    feature_hour = hour - core.FEATURE_LAG
    grace = pd.Timedelta(settings.delay_grace_hours, unit="h")
    report = RunReport(run_id=f"hourly-{hour:%Y%m%dT%H00Z}", run_hour=hour, mode="hourly")

    # 1. Collect and store this hour's raw rows
    collection = collect(settings, hour)
    report.source_status = dict(collection.status)
    raw_now, report.nulled_values = core.raw_rows(collection, report.run_id, started_at)
    if report.nulled_values:
        log.warning("out-of-range raw values set to missing: %s", report.nulled_values)
    report.rows_raw = store.insert(RAW_OBSERVATIONS, raw_now) if not raw_now.empty else 0
    if raw_now.empty:
        report.status = "no_data"
        report.notes.append("no source returned data for this hour")
    elif not all(core.status_ok(s) for s in report.source_status.values()):
        report.status = "partial"

    # 2. Window: readable history plus this run's rows
    read_start = hour - pd.Timedelta(READ_HOURS, unit="h")
    history = store.read(RAW_OBSERVATIONS, read_start, hour - core.HOUR)
    window_raw = core.merge_raw(history, raw_now)
    present = set(pd.to_datetime(window_raw[TS], utc=True)) if not window_raw.empty else set()

    # 3. Delayed vs missing
    all_hours = core.hours(read_start, hour)
    absent = {h for h in all_hours if h not in present}
    logs = store.read(INGESTION_LOG, read_start, hour)
    # No readable log says these hours were written, so nobody is known to have them:
    # fetch them now. Hours with a log only wait to become readable.
    _, unlogged = classify_absent(absent, logs, hour, pd.Timedelta(0, unit="h"))
    unlogged = {h for h in unlogged if h < hour}
    repair_from = feature_hour - pd.Timedelta(REPAIR_HOURS, unit="h")
    if unlogged and catch_up is not None:
        recovered = _recover(settings, store, catch_up, hour, unlogged, report, started_at)
        if not recovered.empty:
            # Write feature rows for the whole outage, each with its own 7-day window
            repair_from = min(repair_from, recovered[TS].min())
            read_start = min(read_start, repair_from - pd.Timedelta(core.WINDOW_HOURS, unit="h"))
            history = store.read(RAW_OBSERVATIONS, read_start, hour - core.HOUR)
            logs = store.read(INGESTION_LOG, read_start, hour)
            all_hours = core.hours(read_start, hour)
            window_raw = core.merge_raw(history, recovered, raw_now)
            present = set(pd.to_datetime(window_raw[TS], utc=True))
            absent = {h for h in all_hours if h not in present}
    delayed, _missing = classify_absent(absent, logs, hour, grace)
    # This run's rows are in memory, so the run hour can't be delayed. If no source
    # stamped it (providers report their own measurement time), it is just missing.
    delayed.discard(hour)

    # 4. Features (row F plus repairs) and labels
    built = core.build(window_raw, read_start, hour)
    quality = core.window_quality(all_hours, present, delayed)
    features = core.feature_rows(built, quality, "hourly", started_at)

    emit = {feature_hour}
    recent = store.read(WEATHER_FEATURES, repair_from, feature_hour - core.HOUR)
    have = set(pd.to_datetime(recent[TS], utc=True)) if not recent.empty else set()
    stale = set(recent[~recent["window_complete"].astype(bool)][TS]) if have else set()
    complete_now = set(features[features["window_complete"]][TS])
    fixed = stale & complete_now
    # Rows no readable log says were written (interrupted or skipped runs) and whose raw
    # data is here. Within the grace period the row may only be delayed, so it is
    # rewritten only from a complete window: the upsert then cannot make it worse, and
    # a forecast made right after an outage has yesterday's values. Hours with no data
    # at all (the backfill/live gap, which the backfill fills) are left alone.
    written = _written_feature_hours(logs)
    lost = {
        h
        for h in core.hours(repair_from, feature_hour - core.HOUR)
        if h in present
        and h not in have
        and h not in written
        and (h <= hour - grace or h in complete_now)
    }
    if fixed:
        report.notes.append(f"repaired {len(fixed)} feature rows now complete")
    if lost:
        report.notes.append(f"rewrote {len(lost)} feature rows no earlier run wrote")
    emit |= fixed | lost
    out_features = features[features[TS].isin(emit)]
    this_row = out_features[out_features[TS] == feature_hour].iloc[0]
    report.window_missing_hours = int(this_row["window_missing_hours"])
    report.window_delayed_hours = int(this_row["window_delayed_hours"])
    if not bool(this_row["window_complete"]):
        report.status = "incomplete_window" if report.status == "ok" else report.status
        report.notes.append(
            f"{report.window_delayed_hours} delayed hours in window; row marked incomplete"
        )
    report.rows_features = store.insert(WEATHER_FEATURES, out_features)

    targets = core.target_rows(built, started_at)
    lo, hi = hour - 2 * core.HORIZON, hour - core.HORIZON
    targets = targets[(targets[TS] >= lo) & (targets[TS] <= hi)]
    # Only labels whose hour was actually observed (and is readable): never a label
    # produced purely by imputation across a gap, nor one from a delayed hour.
    targets = targets[targets["target_ts"].isin(present)]
    if not targets.empty:
        report.rows_targets = store.insert(WEATHER_TARGETS, targets)
    store.ensure_feature_view(WEATHER_FV)

    # 5. Write-to-read visibility of this run's raw rows (their exact keys)
    report.visibility_latency_s, report.visibility_timed_out = wait_until_visible(
        store, raw_now, settings.visibility_timeout_seconds, sleep=sleep, clock=clock
    )
    if report.visibility_timed_out:
        report.notes.append(
            f"raw rows not readable within {settings.visibility_timeout_seconds}s "
            "(later runs treat these hours as delayed, not missing)"
        )

    # 6. Run log. range_* = the hours this run's raw rows are stamped with, so later
    # runs can tell "written but not yet readable" from "never written".
    finished_at = pd.Timestamp.now(tz="UTC")
    if raw_now.empty:
        first = last = hour
    else:
        stamped = pd.to_datetime(raw_now[TS], utc=True)
        first, last = stamped.min(), stamped.max()
    store.insert(INGESTION_LOG, log_row(report, started_at, finished_at, first, last))
    return report
