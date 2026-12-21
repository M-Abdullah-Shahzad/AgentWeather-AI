"""Acceptance tests 3-9 for M2 plus parity, leakage, label alignment and delay handling.

All tests use MemoryStore (Hopsworks upsert semantics, optional write-to-read
delay) and synthetic sources from pipeline_fakes; nothing touches the network.
"""

import json
import logging
from datetime import date

import numpy as np
import pandas as pd
import pytest

from agentweather.cli import print_report
from agentweather.feature_store.schemas import (
    INGESTION_LOG,
    RAW_OBSERVATIONS,
    WEATHER_FEATURES,
    WEATHER_FV,
    WEATHER_TARGETS,
)
from agentweather.feature_store.store import MemoryStore, StoreReadError
from agentweather.features.schema import QUALITY_COLS, TS
from agentweather.ingestion.collect import Collection, history_cutoff
from agentweather.pipelines import core
from agentweather.pipelines.backfill import fill_gaps_range, run_backfill
from agentweather.pipelines.hourly import run_hourly, wait_until_visible
from agentweather.pipelines.quality import (
    classify_absent,
    gap_ranges,
    inference_frame,
    select_training_rows,
    training_frame,
)
from tests.pipeline_fakes import H0, collection, history, hours_back, live, settings

HOUR = pd.Timedelta(1, unit="h")
DAY = pd.Timedelta(1, unit="D")
# Columns that legitimately differ between two runs computing the same hour
RUN_META = ["computed_at", "run_mode"]


def seed(store, hrs, skip=()):
    """Raw rows as if earlier runs had written them (readable, no log rows)."""
    raw, _ = core.raw_rows(collection(hrs, skip=skip), "seed", H0)
    store.insert(RAW_OBSERVATIONS, raw)


def row_at(store, spec, ts):
    df = store.read(spec, ts, ts)
    assert len(df) == 1, f"expected one {spec.name} row at {ts}, got {len(df)}"
    return df.iloc[0]


def assert_rows_equal(a: pd.Series, b: pd.Series, drop=RUN_META):
    a, b = a.drop(drop), b.drop(drop)
    for col in a.index:
        x, y = a[col], b[col]
        if isinstance(x, float) or isinstance(y, float):
            assert (pd.isna(x) and pd.isna(y)) or np.isclose(x, y), f"{col}: {x} != {y}"
        else:
            assert x == y, f"{col}: {x} != {y}"


def backfill_to(store, end_hour=H0, days=20, skip=(), calls=None):
    """Backfill [end_hour - days, end_hour] with the cutoff placed just after end_hour."""
    now = end_hour + 5 * DAY + HOUR
    start = (end_hour - days * DAY).date()
    return run_backfill(
        settings(), store, start, end_hour.date(), now=now, collect=history(skip, calls)
    )


# --- 3. idempotency ---------------------------------------------------------------


def test_same_hour_twice_gives_one_row_per_group():
    store = MemoryStore()
    seed(store, hours_back(200, H0 - HOUR))
    run_hourly(settings(), store, now=H0, collect=live())
    counts = {name: len(df) for name, df in store.tables.items()}
    run_hourly(settings(), store, now=H0, collect=live())
    assert {name: len(df) for name, df in store.tables.items()} == counts
    assert len(store.read(WEATHER_FEATURES, H0 - HOUR, H0 - HOUR)) == 1  # feature hour H-1
    assert len(store.read(INGESTION_LOG)) == 1


def test_repeated_backfill_creates_no_duplicates_and_same_values():
    store = MemoryStore()
    first = backfill_to(store)
    counts = {name: len(df) for name, df in store.tables.items() if name != INGESTION_LOG.name}
    before = {spec.name: store.read(spec) for spec in (WEATHER_FEATURES, WEATHER_TARGETS)}
    second = backfill_to(store)
    assert {n: len(df) for n, df in store.tables.items() if n != INGESTION_LOG.name} == counts
    # Backfilled rows are recomputed (that is how failed chunks get repaired) and
    # come out identical.
    assert first.rows_features == second.rows_features > 0
    for spec in (RAW_OBSERVATIONS, WEATHER_FEATURES, WEATHER_TARGETS):
        df = store.read(spec)
        assert not df.duplicated(list(spec.primary_key)).any()
        if spec.name in before:
            pd.testing.assert_frame_equal(
                df.drop(columns="computed_at"), before[spec.name].drop(columns="computed_at")
            )


# --- 4. historical and live features are identical ----------------------------------


def stamped_previous_hour():
    """Providers that stamp a reading with its measurement hour: at run hour H the
    newest observation is for H - 1."""
    return lambda settings_, hour: collection([hour - HOUR])


@pytest.mark.parametrize("gaps", [(), (H0 - 30 * HOUR, *[H0 - h * HOUR for h in range(40, 50)])])
@pytest.mark.parametrize("stamp", ["run_hour", "previous_hour"])
def test_backfill_and_hourly_features_are_identical(gaps, stamp):
    backfilled = MemoryStore()
    backfill_to(backfilled, skip=gaps)

    # The run at H0 + 1 serves the row for H0, whichever hour providers stamp.
    live_store = MemoryStore()
    if stamp == "run_hour":
        seed(live_store, hours_back(20 * 24, H0), skip=gaps)  # earlier runs wrote ..H0
        collect = live()
    else:
        seed(live_store, hours_back(20 * 24, H0 - HOUR), skip=gaps)
        collect = stamped_previous_hour()  # this run brings H0 itself
    s = settings(visibility_timeout_seconds=30)
    report = run_hourly(s, live_store, now=H0 + HOUR, collect=collect, sleep=lambda x: None)
    assert report.visibility_timed_out is False  # the exact keys written are found

    a = row_at(backfilled, WEATHER_FEATURES, H0)
    b = row_at(live_store, WEATHER_FEATURES, H0)
    assert_rows_equal(a, b)
    assert a["window_complete"] and b["window_complete"]
    assert a["window_missing_hours"] == len(gaps)


# --- 5. labels are exactly 24 h ahead ------------------------------------------------


def test_targets_are_observations_24h_later():
    store = MemoryStore()
    backfill_to(store)
    feats = store.read(WEATHER_FEATURES).set_index(TS)
    targets = store.read(WEATHER_TARGETS).set_index(TS)
    assert (targets["target_ts"] - targets.index == 24 * HOUR).all()
    later = feats.loc[targets["target_ts"]]
    for name, src in [("temperature_c", "temperature_c"), ("aqi", "aqi"), ("uv_index", "uv_index")]:
        np.testing.assert_allclose(targets[f"target_{name}"], later[src].to_numpy())
    np.testing.assert_allclose(targets["target_rain_probability"], later["is_raining"].to_numpy())
    # The newest 24 h have no label yet
    assert targets.index.max() == feats.index.max() - 24 * HOUR


def test_hourly_label_row_matches_backfill():
    backfilled = MemoryStore()
    backfill_to(backfilled)
    live_store = MemoryStore()
    seed(live_store, hours_back(20 * 24, H0 - HOUR))
    report = run_hourly(settings(), live_store, now=H0, collect=live())
    assert report.rows_targets == 25  # labels for H0-48h .. H0-24h
    t = H0 - 24 * HOUR
    assert_rows_equal(
        row_at(backfilled, WEATHER_TARGETS, t),
        row_at(live_store, WEATHER_TARGETS, t),
        drop=["computed_at"],
    )


# --- no future information in features ----------------------------------------------


def test_features_do_not_use_future_observations():
    hrs = hours_back(300, H0 + 48 * HOUR)
    raw, _ = core.raw_rows(collection(hrs), "r", H0)
    future = core.raw_rows(collection([h for h in hrs if h > H0], shift=40.0), "r", H0)[0]
    changed = core.merge_raw(raw, future)  # same past, very different future

    start = H0 - 200 * HOUR
    a = core.build(raw, start, H0 + 48 * HOUR).set_index(TS).loc[H0]
    b = core.build(changed, start, H0 + 48 * HOUR).set_index(TS).loc[H0]
    feature_cols = [c for c in a.index if not c.startswith("target_")]
    assert_rows_equal(a[feature_cols], b[feature_cols], drop=[])
    assert a["target_temperature_c"] != b["target_temperature_c"]  # labels do look ahead


# --- 6. chunking and the 5-day cutoff -------------------------------------------------


def test_date_chunks_cover_range_without_gaps_or_overlaps():
    chunks = core.date_chunks(date(2026, 1, 1), date(2026, 3, 15), 30)
    assert chunks[0][0] == date(2026, 1, 1) and chunks[-1][1] == date(2026, 3, 15)
    for (_, end), (nxt, _) in zip(chunks, chunks[1:], strict=False):
        assert (nxt - end).days == 1
    assert all((e - s).days < 30 for s, e in chunks)
    assert core.date_chunks(date(2026, 1, 2), date(2026, 1, 1), 30) == []


def test_backfill_fetches_in_chunks_and_never_past_cutoff():
    calls = []
    store = MemoryStore()
    now = H0
    report = run_backfill(
        settings(),
        store,
        date(2026, 1, 1),
        date(2026, 3, 31),
        now=now,
        collect=history(calls=calls),
    )
    cutoff = history_cutoff(now)
    assert calls == core.date_chunks(date(2026, 1, 1), cutoff.date(), 30)
    assert store.read(RAW_OBSERVATIONS)[TS].max() <= cutoff
    assert store.read(WEATHER_FEATURES)[TS].max() == cutoff
    assert report.run_hour == cutoff


def test_backfill_entirely_after_cutoff_does_nothing():
    store = MemoryStore()
    report = run_backfill(settings(), store, H0.date(), H0.date(), now=H0, collect=history())
    assert report.status == "nothing_to_do" and not store.tables


# --- 7. source outage ------------------------------------------------------------------


def _failing(settings_, hour):
    c = Collection()

    def boom():
        raise RuntimeError("HTTP 500 for https://api.example/x?appid=SECRET123")

    c.add("owm_weather", boom)
    c.add("owm_air", boom)
    return c


def test_outage_still_writes_a_feature_row_and_logs_status():
    store = MemoryStore()
    seed(store, hours_back(200, H0 - HOUR))
    run_hourly(settings(), store, now=H0, collect=_failing)  # H0 never observed
    report = run_hourly(settings(), store, now=H0 + HOUR, collect=_failing)
    assert report.status == "no_data" and report.rows_raw == 0
    row = row_at(store, WEATHER_FEATURES, H0)
    assert not np.isnan(row["temperature_c"])  # carried forward from H0-1 (short gap)
    assert row["imputed_flags"] > 0
    assert row["window_complete"]  # a logged run found no data: missing, not delayed
    logged = row_at(store, INGESTION_LOG, H0 + HOUR)
    assert json.loads(logged["source_status"]) == {"owm_air": "error", "owm_weather": "error"}


def test_one_failed_source_marks_run_partial():
    def some_fail(settings_, hour):
        c = collection([hour])
        c.add("aqicn", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        return c

    store = MemoryStore()
    seed(store, hours_back(200, H0 - HOUR))
    assert run_hourly(settings(), store, now=H0, collect=some_fail).status == "partial"


# --- delayed vs missing, visibility, repair ---------------------------------------------


def test_delayed_hours_mark_row_incomplete_until_readable_then_repair():
    store = MemoryStore()
    seed(store, hours_back(200, H0 - 2 * HOUR))
    run_hourly(settings(), store, now=H0 - HOUR, collect=live())

    store.delayed = True  # Hopsworks lag: the H0 run's writes are not readable yet
    run_hourly(settings(), store, now=H0, collect=live())
    store.delayed = False
    # The H0+1 run serves row H0, but raw H0 is written and not readable: delayed
    report = run_hourly(settings(), store, now=H0 + HOUR, collect=live())
    assert report.window_delayed_hours == 1
    assert report.status == "incomplete_window"
    assert not row_at(store, WEATHER_FEATURES, H0)["window_complete"]

    store.make_visible()
    repair = run_hourly(settings(), store, now=H0 + 2 * HOUR, collect=live())
    assert any("repaired 1" in n for n in repair.notes)
    assert row_at(store, WEATHER_FEATURES, H0)["window_complete"]


def test_genuinely_missing_hours_do_not_block_the_window():
    store = MemoryStore()
    old_gap = H0 - 30 * HOUR
    seed(store, hours_back(200, H0 - 2 * HOUR), skip=[old_gap])
    run_hourly(settings(), store, now=H0 - HOUR, collect=live())  # readable log at H0-1
    report = run_hourly(settings(), store, now=H0, collect=live())  # serves H0-1
    assert report.window_missing_hours == 1 and report.window_delayed_hours == 0
    assert row_at(store, WEATHER_FEATURES, H0 - HOUR)["window_complete"]


def test_classify_absent_rules():
    hourly_log = {
        "mode": "hourly",
        "rows_raw": 3,
        "run_hour": H0 - 50 * HOUR,
        "range_start": H0 - 50 * HOUR,
        "range_end": H0 - 50 * HOUR,
    }
    backfill_log = {
        "mode": "backfill",
        "rows_raw": 100,
        "run_hour": H0 - 60 * HOUR,
        "range_start": H0 - 100 * HOUR,
        "range_end": H0 - 60 * HOUR,
    }
    logs = pd.DataFrame([hourly_log, backfill_log])
    absent = {H0 - 50 * HOUR, H0 - 70 * HOUR, H0 - 2 * HOUR, H0 - 40 * HOUR}
    delayed, missing = classify_absent(absent, logs, H0)
    assert delayed == {H0 - 50 * HOUR, H0 - 2 * HOUR}  # logged as written; too recent
    assert missing == {H0 - 70 * HOUR, H0 - 40 * HOUR}  # covered by backfill; old & unlogged


def test_visibility_latency_is_measured_and_times_out():
    written, _ = core.raw_rows(collection([H0 - HOUR, H0]), "r", H0)
    store = MemoryStore()
    store.insert(RAW_OBSERVATIONS, written)
    clock = iter(range(0, 1000, 10))
    latency, timed_out = wait_until_visible(
        store, written, 60, sleep=lambda s: None, clock=lambda: next(clock)
    )
    assert timed_out is False and latency == 10.0

    # Polls the exact keys written: one readable hour out of two is not enough
    partial = MemoryStore()
    partial.insert(RAW_OBSERVATIONS, written[written[TS] == H0])
    clock = iter(range(0, 1000, 10))
    latency, timed_out = wait_until_visible(
        partial, written, 60, sleep=lambda s: None, clock=lambda: next(clock)
    )
    assert timed_out is True and latency is None

    pending = MemoryStore(delayed=True)
    pending.insert(RAW_OBSERVATIONS, written)
    clock = iter(range(0, 1000, 10))
    latency, timed_out = wait_until_visible(
        pending, written, 60, sleep=lambda s: None, clock=lambda: next(clock)
    )
    assert timed_out is True and latency is None


def test_hourly_run_records_visibility_in_log():
    store = MemoryStore()
    seed(store, hours_back(200, H0 - HOUR))
    s = settings(visibility_timeout_seconds=30)
    report = run_hourly(s, store, now=H0, collect=live(), sleep=lambda x: None)
    assert report.visibility_timed_out is False and report.visibility_latency_s is not None
    assert row_at(store, INGESTION_LOG, H0)["visibility_latency_s"] == report.visibility_latency_s


# --- gaps (the 5-day backfill/live gap) ------------------------------------------------


def add_feature_rows(store, until=None):
    raw = store.read(RAW_OBSERVATIONS)
    present = set(raw["ts"])
    start, end = min(present), until or max(present)
    built = core.build(raw, start, end)
    quality = core.window_quality(core.hours(start, end), present, set())
    rows = core.feature_rows(built, quality, "backfill", end)
    store.insert(WEATHER_FEATURES, rows[rows["ts"].isin(present)])


def test_gap_ranges_and_fill_gaps_range():
    present = set(hours_back(10, H0)) - {H0 - 3 * HOUR, H0 - 4 * HOUR, H0 - 8 * HOUR}
    gaps = gap_ranges(present, H0 - 9 * HOUR, H0)
    assert gaps == [(H0 - 8 * HOUR, H0 - 8 * HOUR, 1), (H0 - 4 * HOUR, H0 - 3 * HOUR, 2)]

    store = MemoryStore()
    now = H0 + 10 * DAY
    cutoff = history_cutoff(now)
    seed(store, hours_back(31 * 24, cutoff), skip=hours_back(24, cutoff - 3 * DAY))
    add_feature_rows(store)
    assert fill_gaps_range(store, 30, now=now) == ((cutoff - 4 * DAY + HOUR).date(), cutoff.date())
    complete = MemoryStore()
    seed(complete, hours_back(31 * 24, cutoff))
    add_feature_rows(complete, until=cutoff - 2 * DAY)
    # Raw data without a feature row is a gap too
    missing_rows = ((cutoff - 2 * DAY + HOUR).date(), cutoff.date())
    assert fill_gaps_range(complete, 30, now=now) == missing_rows
    add_feature_rows(complete)
    assert fill_gaps_range(complete, 30, now=now) is None


def test_backfill_closes_the_gap_without_touching_served_rows():
    store = MemoryStore()
    seed(store, hours_back(10 * 24, H0 - 6 * DAY))  # backfilled history
    run_hourly(settings(), store, now=H0, collect=live())  # go-live: a 6-day gap before H0
    # The never-written hours just before go-live are within the log grace period,
    # so the go-live row (H0-1) starts incomplete...
    assert not row_at(store, WEATHER_FEATURES, H0 - HOUR)["window_complete"]
    # ...and is repaired by a later hourly run once those hours count as missing.
    for i in range(1, 8):
        run_hourly(settings(), store, now=H0 + i * HOUR, collect=live())
    served = row_at(store, WEATHER_FEATURES, H0)
    assert served["window_complete"] and served["run_mode"] == "hourly"
    assert served["window_missing_hours"] > 100

    later = H0 + 6 * DAY
    span = fill_gaps_range(store, 30, now=later)
    assert span is not None
    run_backfill(settings(), store, *span, now=later, collect=history())
    assert_rows_equal(row_at(store, WEATHER_FEATURES, H0), served, drop=[])  # unchanged
    gap_hour = H0 - 2 * DAY
    assert row_at(store, WEATHER_FEATURES, gap_hour)["run_mode"] == "backfill"


# --- 8. training and inference columns --------------------------------------------------


def test_training_and_inference_columns_match():
    store = MemoryStore()
    backfill_to(store)
    features, targets = store.read(WEATHER_FEATURES), store.read(WEATHER_TARGETS)
    train, infer = training_frame(features, targets), inference_frame(features)
    labels_and_helpers = [*WEATHER_FV.labels, "target_imputed_flags"]
    assert [c for c in train.columns if c not in labels_and_helpers] == list(infer.columns)
    assert list(infer.columns[1 : 1 + len(WEATHER_FV.features)]) == list(WEATHER_FV.features)
    assert not set(QUALITY_COLS) - {"window_complete"} & set(train.columns)


def test_training_rows_exclude_incomplete_windows_loudly(caplog):
    store = MemoryStore()
    backfill_to(store)
    train = training_frame(store.read(WEATHER_FEATURES), store.read(WEATHER_TARGETS))
    train.loc[train.index[-30], "window_complete"] = False
    with caplog.at_level(logging.WARNING):
        rows, reasons = select_training_rows(train)
    assert reasons["incomplete_window"] == 1
    assert reasons["no_label"] == 24
    assert reasons["missing_features"] > 0  # warm-up hours at the start of history
    assert reasons["kept"] == len(rows)
    assert rows["window_complete"].all() and rows[list(WEATHER_FV.labels)].notna().all().all()
    assert "training rows excluded" in caplog.text


# --- 9. no credentials in output ---------------------------------------------------------


def test_no_credentials_in_log_rows_or_cli_output(capsys):
    store = MemoryStore()
    seed(store, hours_back(200, H0 - HOUR))
    report = run_hourly(settings(), store, now=H0, collect=_failing)
    print_report(report)
    printed = capsys.readouterr().out
    stored = store.read(INGESTION_LOG).to_json()
    assert "SECRET123" not in printed and "SECRET123" not in stored
    assert "source owm_weather: error" in printed
    assert f"feature_hour={H0 - HOUR:%Y-%m-%dT%H:00Z}" in printed


def test_no_labels_for_unobserved_hours():
    gap = [H0 - h * HOUR for h in range(60, 90)]  # 30 h: longer than any imputation rule
    store = MemoryStore()
    backfill_to(store, skip=gap)
    targets = store.read(WEATHER_TARGETS)
    assert not targets["target_ts"].isin(gap).any()

    live_store = MemoryStore()
    seed(live_store, hours_back(20 * 24, H0 - HOUR), skip=[H0 - 10 * HOUR])
    run_hourly(settings(), live_store, now=H0, collect=live())
    written = live_store.read(WEATHER_TARGETS)["target_ts"]
    assert len(written) == 24 and H0 - 10 * HOUR not in set(written)  # label hours H0-24..H0


# --- review regressions -------------------------------------------------------------------


def test_labels_from_imputed_observations_are_blanked():
    # The air source misses one hour while the weather source reports it, so the hour
    # is "present" but its pollutants are imputed (carried forward). The AQI label for
    # that hour must not be the imputed value; the other labels stay.
    label_hour = H0 - 30 * HOUR
    raw, _ = core.raw_rows(collection(hours_back(300, H0)), "r", H0)
    raw = raw[~((raw["source"] == "owm_air") & (raw[TS] == label_hour))]
    built = core.build(raw, H0 - 299 * HOUR, H0)
    targets = core.target_rows(built, H0).set_index(TS)
    row = targets.loc[label_hour - 24 * HOUR]
    assert row["target_imputed_flags"] != 0
    assert np.isnan(row["target_aqi"])
    assert not np.isnan(row["target_temperature_c"])
    assert targets.drop(index=label_hour - 24 * HOUR)["target_aqi"].notna().all()

    # Training per target keeps the row for targets whose label is real
    feats = core.feature_rows(
        built, core.window_quality(built[TS], set(built[TS]), set()), "backfill", H0
    )
    train = training_frame(feats, targets.reset_index())
    t = label_hour - 24 * HOUR
    aqi_rows, _ = select_training_rows(train, labels=["target_aqi"])
    temp_rows, _ = select_training_rows(train, labels=["target_temperature_c"])
    assert t not in set(aqi_rows[TS]) and t in set(temp_rows[TS])


def test_failed_backfill_chunk_is_incomplete_and_a_rerun_repairs_it():
    bad_chunk_start = (H0 - 10 * DAY).date()

    def flaky(fail):
        good = history()

        def fn(settings_, start, end, now=None):
            c = good(settings_, start, end, now=now)
            if fail and start == bad_chunk_start:
                c = Collection()
                c.add("owm_air", lambda: (_ for _ in ()).throw(RuntimeError("HTTP 503")))
            return c

        return fn

    store = MemoryStore()
    now = H0 + 5 * DAY + HOUR
    start = (H0 - 20 * DAY).date()
    first = run_backfill(
        settings(), store, start, H0.date(), now=now, collect=flaky(True), chunk_days=5
    )
    assert first.status == "partial"
    hit = H0 - 8 * DAY  # inside the failed chunk
    assert not row_at(store, WEATHER_FEATURES, hit)["window_complete"]
    assert store.read(WEATHER_TARGETS, hit - DAY, hit - DAY).empty  # label hour unavailable

    second = run_backfill(
        settings(), store, start, H0.date(), now=now, collect=flaky(False), chunk_days=5
    )
    assert second.status == "ok"
    assert row_at(store, WEATHER_FEATURES, hit)["window_complete"]
    clean = MemoryStore()
    backfill_to(clean)
    assert_rows_equal(row_at(store, WEATHER_FEATURES, hit), row_at(clean, WEATHER_FEATURES, hit))
    assert_rows_equal(
        row_at(store, WEATHER_TARGETS, hit - DAY),
        row_at(clean, WEATHER_TARGETS, hit - DAY),
        drop=["computed_at"],
    )


class CrashOnFeatures(MemoryStore):
    """Raw rows are written, then the run dies before the feature row is written."""

    crash = True

    def insert(self, spec, df):
        if self.crash and spec.name == WEATHER_FEATURES.name:
            raise RuntimeError("runner killed")
        return super().insert(spec, df)


def test_interrupted_run_feature_row_is_written_by_a_later_run():
    store = CrashOnFeatures()
    store.crash = False
    seed(store, hours_back(200, H0 - HOUR))
    run_hourly(settings(), store, now=H0, collect=live())
    store.crash = True
    with pytest.raises(RuntimeError, match="runner killed"):
        run_hourly(settings(), store, now=H0 + HOUR, collect=live())  # would serve H0
    store.crash = False
    assert store.read(WEATHER_FEATURES, H0, H0).empty

    # The window is complete, so the next run can write the row without waiting: even if
    # it was only unreadable, the upsert stores the same values.
    run_hourly(settings(), store, now=H0 + 2 * HOUR, collect=live())
    backfilled = MemoryStore()
    backfill_to(backfilled)
    assert_rows_equal(row_at(store, WEATHER_FEATURES, H0), row_at(backfilled, WEATHER_FEATURES, H0))


class FailingReads(MemoryStore):
    def read(self, spec, start=None, end=None):
        if spec.name == RAW_OBSERVATIONS.name:
            raise StoreReadError("reading raw_observations failed after 3 attempts")
        return super().read(spec, start, end)


def test_unreadable_store_aborts_the_run_without_writing_features():
    store = FailingReads()
    with pytest.raises(StoreReadError):
        run_hourly(settings(), store, now=H0, collect=live())
    assert WEATHER_FEATURES.name not in store.tables
    assert INGESTION_LOG.name not in store.tables


def test_grace_period_comes_from_settings():
    absent = {H0 - 3 * HOUR}
    empty_logs = pd.DataFrame()
    assert classify_absent(absent, empty_logs, H0, pd.Timedelta(6, unit="h"))[0] == absent
    assert classify_absent(absent, empty_logs, H0, pd.Timedelta(2, unit="h"))[1] == absent
    assert settings(delay_grace_hours=2).delay_grace_hours == 2


def test_first_run_on_an_empty_store_during_an_outage():
    # Go-live while every source is down: nothing to build from, but the run must
    # still finish, log the errors and write a row that is never used for training.
    store = MemoryStore()
    report = run_hourly(settings(), store, now=H0, collect=_failing)
    assert report.status == "no_data"
    row = row_at(store, WEATHER_FEATURES, H0 - HOUR)
    assert np.isnan(row["temperature_c"])
    assert not row["window_complete"]  # recent never-seen hours may still arrive
    assert len(store.read(INGESTION_LOG)) == 1


# --- recovery after an outage -------------------------------------------------------


def test_outage_is_recovered_so_the_next_run_can_forecast():
    from agentweather.training.dataset import prepare, usable

    store = MemoryStore()
    backfill_to(store, end_hour=H0 - 80 * HOUR)  # nothing collected for the 78 h after
    calls = []

    def catch_up(s, hour, past_hours):
        calls.append(past_hours)
        return collection(hours_back(past_hours + 1, hour), shift=1.0)

    before = len(store.read(RAW_OBSERVATIONS))
    report = run_hourly(settings(), store, now=H0, collect=live(), catch_up=catch_up)
    assert calls == [78]
    assert report.window_missing_hours == 0
    assert any("recovered 78 of 78 missing hours" in note for note in report.notes)
    assert len(store.read(RAW_OBSERVATIONS)) == before + 79 * 3  # only absent hours and H0
    frame = prepare(store.read(WEATHER_FEATURES))
    # Every hour since the outage began has its row, each with a complete 7-day window
    assert list(frame.index[usable(frame)][-79:]) == hours_back(79, H0 - HOUR)
    assert row_at(store, WEATHER_FEATURES, H0 - 60 * HOUR)["window_missing_hours"] == 0

    run_hourly(settings(), store, now=H0 + HOUR, collect=live(), catch_up=catch_up)
    assert calls == [78]  # no gap left, no extra request


def test_failed_recovery_does_not_stop_the_run():
    store = MemoryStore()
    seed(store, hours_back(200, H0 - 50 * HOUR))
    report = run_hourly(
        settings(), store, now=H0, collect=live(), catch_up=lambda *args: Collection()
    )
    assert report.rows_features >= 1
    assert any("could not recover" in note for note in report.notes)
