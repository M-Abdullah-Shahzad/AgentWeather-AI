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
    seasonal_data_drift,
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


def test_gaps_in_the_optional_station_feed_are_healthy():
    now = pd.Timestamp("2026-12-14 12:00", tz="UTC")
    frame = pd.DataFrame({TS: [now], "temperature_c": [12.0], "aqi_aqicn": [float("nan")]})
    result = assess_quality(frame, now=now)
    assert result.missing_fraction["aqi_aqicn"] == 1
    assert result.healthy
    assert not assess_quality(frame.assign(temperature_c=float("nan")), now=now).healthy


def test_quality_rejects_missing_timestamp_and_bad_thresholds():
    with pytest.raises(ValueError, match="include ts"):
        assess_quality(pd.DataFrame({"temperature_c": [1.0]}))
    with pytest.raises(ValueError, match="thresholds"):
        assess_quality(pd.DataFrame({TS: []}), max_missing_fraction=2.0)


def _three_years(seed=0):
    index = pd.date_range("2024-01-01", "2026-12-01", freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    weather = pd.Series(rng.normal(size=len(index))).ewm(halflife=36).mean() * 12
    season = 12 * np.sin(2 * np.pi * (index.dayofyear.to_numpy() - 100) / 365)
    return pd.DataFrame({"temperature_c": 20 + season + weather.to_numpy()}, index=index)


def test_ordinary_winter_week_is_not_data_drift_but_a_shift_is():
    frame = _three_years()
    start, end = frame.index[0], frame.index[-1]
    flagged = []
    for now in pd.date_range("2026-01-15", "2026-11-25", freq="14D", tz="UTC"):
        results, notes = seasonal_data_drift(frame, ["temperature_c"], now, start, end)
        assert len(results) == 1 and notes == []
        flagged.append(results[0].drifted)
    assert np.mean(flagged) < 0.25

    shifted = frame.copy()
    shifted.iloc[-168:] += 25
    results, _ = seasonal_data_drift(shifted, ["temperature_c"], end, start, end)
    assert results[0].drifted


def test_data_drift_without_enough_history_is_reported_not_guessed():
    frame = _three_years()
    now = frame.index[-1]
    few = pd.concat([frame.iloc[:-168], frame.iloc[-3:]])
    results, notes = seasonal_data_drift(few, ["temperature_c"], now, frame.index[0], now)
    assert results == [] and "temperature_c" in notes[0]


def test_small_difference_on_a_huge_sample_is_not_drift():
    rng = np.random.default_rng(0)
    result = compare_data("x", rng.normal(size=20000), rng.normal(0.08, 1, size=20000))
    assert result.detail["ks_pvalue"] < 0.05 and not result.drifted


def test_recording_the_same_hour_twice_keeps_one_event():
    store = MemoryStore()
    shifted = compare_data("humidity_pct", np.arange(10), np.arange(10) + 10)
    now = pd.Timestamp("2026-01-01 03:00", tz="UTC")
    record_drift(store, [shifted], now)
    record_drift(store, [shifted], now)
    assert len(store.read(DRIFT_LOG)) == 1


@pytest.mark.parametrize(
    "change",
    [lambda s: s + 10, lambda s: s * 1.8 + 32, lambda s: s * 0 + s.iloc[0]],
    ids=["10 °C too high", "Fahrenheit", "stuck sensor"],
)
def test_a_broken_sensor_is_data_drift(change):
    frame = _three_years()
    end = frame.index[-1]
    broken = frame.copy()
    broken.iloc[-168:, 0] = change(broken["temperature_c"].iloc[-168:])
    before, _ = seasonal_data_drift(frame, ["temperature_c"], end, frame.index[0], end)
    after, _ = seasonal_data_drift(broken, ["temperature_c"], end, frame.index[0], end)
    assert not before[0].drifted
    assert after[0].drifted and after[0].score > before[0].score


def test_a_dry_week_is_not_rain_drift():
    index = pd.date_range("2024-01-01", "2026-12-01", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    rainy_week = rng.random(200)[np.arange(len(index)) // 168] < 0.5  # rain comes in spells
    wet = rainy_week & (rng.random(len(index)) < 0.05)
    frame = pd.DataFrame({"precip_mm": np.where(wet, rng.gamma(1, 2, len(index)), 0.0)}, index)
    frame.iloc[-168:] = 0.0
    results, _ = seasonal_data_drift(frame, ["precip_mm"], index[-1], index[0], index[-1])
    assert not results[0].drifted
