import numpy as np
import pandas as pd
import pytest

from agentweather.features.engineering import (
    TARGET_SOURCES,
    build_features,
    feature_columns,
    wind_dir_from_components,
)
from agentweather.features.schema import OBSERVATION_COLS


def _frame(hours=72):
    ts = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ts": ts})
    for col in OBSERVATION_COLS:
        df[col] = rng.uniform(0, 30, hours)
    df["wind_dir_deg"] = rng.uniform(0, 360, hours)
    df["imputed_flags"] = 0
    return df


def test_targets_are_values_24h_later():
    df = build_features(_frame())
    assert df["target_temperature_c"].iloc[0] == df["temperature_c"].iloc[24]
    assert df["target_rain_probability"].iloc[0] == df["is_raining"].iloc[24]


def test_newest_24h_have_no_target():
    df = build_features(_frame())
    for name in TARGET_SOURCES:
        assert df[f"target_{name}"].tail(24).isna().all()
        assert df[f"target_{name}"].head(48).notna().all()


def test_features_exclude_targets_and_keys():
    df = build_features(_frame())
    cols = feature_columns(df)
    assert "ts" not in cols
    assert not any(c.startswith("target_") for c in cols)
    assert {"hour_sin", "aqi_lag_24h", "temperature_c_roll_mean_6h", "pm2_5_diff_1h"} <= set(cols)


def test_lag_features_use_past_values_only():
    df = build_features(_frame())
    assert df["temperature_c_lag_1h"].iloc[5] == df["temperature_c"].iloc[4]


def test_wind_dir_roundtrip():
    deg = np.array([0.0, 90.0, 180.0, 359.0])
    rad = np.deg2rad(deg)
    np.testing.assert_allclose(wind_dir_from_components(np.sin(rad), np.cos(rad)), deg, atol=1e-9)


def test_missing_hour_is_rejected():
    """Regression (#4): with a missing hour, shift(-24) would point 25 h ahead."""
    df = _frame().drop(index=10)
    with pytest.raises(ValueError, match="contiguous"):
        build_features(df)


def test_duplicate_hour_is_rejected():
    df = _frame()
    df = pd.concat([df, df.iloc[[5]]])
    with pytest.raises(ValueError, match="duplicate"):
        build_features(df)


def test_redundant_columns_excluded_from_features():
    """Regression (#9): raw degrees and the duplicate AQI column are not model inputs."""
    cols = feature_columns(build_features(_frame()))
    assert "wind_dir_deg" not in cols and "aqi_calc" not in cols
    assert {"wind_dir_sin", "wind_dir_cos", "aqi"} <= set(cols)
