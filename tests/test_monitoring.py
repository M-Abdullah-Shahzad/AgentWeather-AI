import numpy as np
import pandas as pd
import pytest

from agentweather.feature_store.schemas import DRIFT_LOG
from agentweather.feature_store.store import MemoryStore
from agentweather.features.schema import TS
from agentweather.monitoring.drift import (
    compare_data,
    compare_model_error,
    population_stability_index,
    record_drift,
)
from agentweather.monitoring.quality import assess_quality


def test_psi_and_ks_detect_a_real_distribution_shift():
    reference = np.linspace(0, 1, 200)
    stable = np.linspace(0, 1, 200)
    shifted = np.linspace(2, 3, 200)
    assert population_stability_index(reference, stable) < 0.01
    result = compare_data("temperature_c", reference, shifted)
    assert result.drifted
    assert result.detail["ks_pvalue"] < 0.05


def test_drift_rejects_insufficient_and_invalid_inputs():
    with pytest.raises(ValueError, match="at least two"):
        population_stability_index([1], [1, 2])
    with pytest.raises(ValueError, match="bins"):
        population_stability_index([1, 2], [1, 2], bins=1)


def test_model_drift_uses_recent_rmse_ratio():
    result = compare_model_error("temperature_c", [0, 1, 2], [0, 3, 2], 1.0, 1.0)
    assert result.drifted
    assert result.score == pytest.approx(np.sqrt(4 / 3))
    with pytest.raises(ValueError, match="same number"):
        compare_model_error("temperature_c", [1, 2], [1], 1.0)


def test_only_drift_events_are_persisted():
    store = MemoryStore()
    now = pd.Timestamp("2026-01-01 03:45", tz="UTC")
    stable = compare_data("temperature_c", np.arange(10), np.arange(10))
    shifted = compare_data("humidity_pct", np.arange(10), np.arange(10) + 10)
    assert record_drift(store, [stable], now) == 0
    assert store.read(DRIFT_LOG).empty
    assert record_drift(store, [stable, shifted], now) == 1
    row = store.read(DRIFT_LOG).iloc[0]
    assert row["metric"] == "humidity_pct"
    assert row["action_taken"] == "logged"
    assert row["observed_at"] == pd.Timestamp("2026-01-01 03:00", tz="UTC")


def test_quality_checks_detect_stale_duplicate_and_invalid_values():
    now = pd.Timestamp("2026-01-01 04:00", tz="UTC")
    frame = pd.DataFrame(
        {
            TS: [now - pd.Timedelta(5, unit="h"), now - pd.Timedelta(5, unit="h")],
            "temperature_c": [20.0, 80.0],
            "humidity_pct": [50.0, np.nan],
        }
    )
    result = assess_quality(frame, now=now)
    assert not result.healthy and result.stale
    assert result.duplicate_timestamps == 1
    assert result.out_of_range == {"temperature_c": 1}
    assert result.missing_fraction["humidity_pct"] == 0.5


def test_quality_rejects_missing_timestamp_and_bad_thresholds():
    with pytest.raises(ValueError, match="include ts"):
        assess_quality(pd.DataFrame({"temperature_c": [1.0]}))
    with pytest.raises(ValueError, match="thresholds"):
        assess_quality(pd.DataFrame({TS: []}), max_missing_fraction=2.0)
