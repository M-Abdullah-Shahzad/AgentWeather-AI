"""Live Hopsworks round trip. Skipped unless explicitly enabled:

    $env:RUN_HOPSWORKS_INTEGRATION = "1"; pytest tests/test_hopsworks_integration.py

Uses `*_test` feature groups (never the production ones) and deletes them afterwards.
Measures write-to-read visibility latency and checks that re-inserting the same
rows does not create duplicates.
"""

import os
import time

import pandas as pd
import pytest

from agentweather.config import Settings
from agentweather.feature_store.schemas import RAW_OBSERVATIONS
from agentweather.feature_store.store import HopsworksStore
from agentweather.pipelines import core
from tests.pipeline_fakes import collection

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_HOPSWORKS_INTEGRATION") != "1",
    reason="set RUN_HOPSWORKS_INTEGRATION=1 (and Hopsworks credentials) to run",
)


def test_write_read_back_and_reinsert_without_duplicates():
    settings = Settings()
    if not settings.hopsworks_api_key.get_secret_value():
        pytest.skip("HOPSWORKS_API_KEY is not set")
    store = HopsworksStore(settings, suffix="_test")
    hour = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    raw, _ = core.raw_rows(collection([hour]), "integration", hour)
    try:
        t0 = time.monotonic()
        store.insert(RAW_OBSERVATIONS, raw, wait=True)
        back = store.read(RAW_OBSERVATIONS, hour, hour)
        print(f"write-to-read visibility with wait_for_job: {time.monotonic() - t0:.1f}s")
        assert len(back) == len(raw)
        pd.testing.assert_frame_equal(
            back[["source", "temperature_c", "pm2_5"]].sort_values("source").reset_index(drop=True),
            raw[["source", "temperature_c", "pm2_5"]].sort_values("source").reset_index(drop=True),
            check_dtype=False,
        )
        store.insert(RAW_OBSERVATIONS, raw, wait=True)
        assert len(store.read(RAW_OBSERVATIONS, hour, hour)) == len(raw)
    finally:
        store.delete_groups()
