import numpy as np
import pandas as pd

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
