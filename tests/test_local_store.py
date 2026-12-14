"""LocalStore: Parquet-backed Feature Store with the same semantics as MemoryStore."""

import os
import threading
import time

import pandas as pd
import pytest

from agentweather.feature_store import local
from agentweather.feature_store.factory import open_store
from agentweather.feature_store.local import LocalStore, LockTimeout, file_lock
from agentweather.feature_store.schemas import (
    INGESTION_LOG,
    RAW_OBSERVATIONS,
    WEATHER_FEATURES,
    WEATHER_FV,
    WEATHER_TARGETS,
)
from agentweather.feature_store.store import HopsworksStore, MemoryStore
from agentweather.features.schema import TS
from agentweather.pipelines import core
from agentweather.pipelines.hourly import run_hourly
from tests.pipeline_fakes import H0, collection, hours_back, live, settings

HOUR = pd.Timedelta(1, unit="h")


def _raw(hours, shift=0.0):
    return core.raw_rows(collection(hours, shift=shift), "r", H0)[0]


def test_roundtrip_upsert_and_range_reads(tmp_path):
    store = LocalStore(tmp_path)
    assert store.read(RAW_OBSERVATIONS).empty
    assert store.insert(RAW_OBSERVATIONS, _raw(hours_back(5))) == 15
    assert store.insert(RAW_OBSERVATIONS, _raw([H0], shift=10.0)) == 3  # same keys

    again = LocalStore(tmp_path)  # a new process sees the same data
    df = again.read(RAW_OBSERVATIONS)
    assert len(df) == 15 and not df.duplicated(["source", TS]).any()
    assert str(df[TS].dt.tz) == "UTC"
    latest = df[(df[TS] == H0) & (df["source"] == "owm_weather")].iloc[0]
    expected = _raw([H0], shift=10.0)
    assert (
        latest["temperature_c"]
        == expected[expected["source"] == "owm_weather"].iloc[0]["temperature_c"]
    )
    window = again.read(RAW_OBSERVATIONS, H0 - 2 * HOUR, H0 - HOUR)
    assert set(window[TS]) == {H0 - 2 * HOUR, H0 - HOUR}


def test_empty_insert_writes_nothing(tmp_path):
    store = LocalStore(tmp_path)
    assert store.insert(RAW_OBSERVATIONS, pd.DataFrame(columns=RAW_OBSERVATIONS.column_names)) == 0
    assert not list(tmp_path.glob("*.parquet"))


def test_hourly_run_gives_same_rows_as_memory_store(tmp_path):
    disk, memory = LocalStore(tmp_path), MemoryStore()
    for store in (disk, memory):
        store.insert(RAW_OBSERVATIONS, _raw(hours_back(200, H0 - HOUR)))
        run_hourly(settings(), store, now=H0, collect=live())
        run_hourly(settings(), store, now=H0, collect=live())  # idempotent re-run
    for spec in (RAW_OBSERVATIONS, WEATHER_FEATURES, WEATHER_TARGETS, INGESTION_LOG):
        a, b = disk.read(spec), memory.read(spec)
        run_times = ("computed_at", "ingested_at", "started_at", "finished_at")
        drop = [c for c in run_times if c in a.columns]
        pd.testing.assert_frame_equal(a.drop(columns=drop), b.drop(columns=drop))


def test_concurrent_writers_lose_no_rows(tmp_path):
    store = LocalStore(tmp_path)
    errors = []

    def write(hour):
        try:
            LocalStore(tmp_path).insert(RAW_OBSERVATIONS, _raw([hour]))
        except Exception as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(h,)) for h in hours_back(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(store.read(RAW_OBSERVATIONS)) == 12 * 3
    assert not list(tmp_path.glob("*.lock")) and not list(tmp_path.glob("*.tmp"))


def test_lock_times_out_while_held_and_stale_locks_are_broken(tmp_path, monkeypatch):
    lock = tmp_path / "g.lock"
    with file_lock(lock), pytest.raises(LockTimeout), file_lock(lock, timeout_s=0.2):
        pass
    assert not lock.exists()

    lock.write_text("12345")  # left behind by a crashed writer
    old = time.time() - local.STALE_LOCK_S - 5
    os.utime(lock, (old, old))
    with file_lock(lock, timeout_s=0.2):
        assert lock.exists()
    assert not lock.exists()


def test_feature_view_definition_is_recorded(tmp_path):
    LocalStore(tmp_path).ensure_feature_view(WEATHER_FV)
    assert (tmp_path / "feature_views" / "weather_fv_v1.json").exists()


def test_factory_picks_backend(tmp_path):
    store = open_store(settings(local_data_dir=str(tmp_path)))
    assert isinstance(store, LocalStore) and store.root == tmp_path / "feature_store"
    hops = open_store(settings(feature_store_backend="hopsworks"))
    assert isinstance(hops, HopsworksStore)
