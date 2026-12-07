"""Feature engineering and 24 h-ahead target creation."""

import numpy as np
import pandas as pd

from agentweather.config import FORECAST_HORIZON_HOURS
from agentweather.features.aqi import aqi_series
from agentweather.features.schema import RAIN_THRESHOLD_MM, TS

# Base signals that get lag / rolling / rate-of-change features
BASE_COLS = [
    "aqi",
    "temperature_c",
    "precip_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "pressure_hpa",
    "pm2_5",
]
LAGS = [1, 3, 6, 24]
WINDOWS = [3, 6, 24]

# Model output → the observed column whose value 24 h later is the label
TARGET_SOURCES = {
    "aqi": "aqi",
    "temperature_c": "temperature_c",
    "precip_mm": "precip_mm",
    "rain_probability": "is_raining",
    "humidity_pct": "humidity_pct",
    "uv_index": "uv_index",
    "wind_speed_ms": "wind_speed_ms",
    # Direction is learned as sin/cos and converted back to degrees
    "wind_dir_sin": "wind_dir_sin",
    "wind_dir_cos": "wind_dir_cos",
}


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df[TS], utc=True)
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["day_of_year"] = ts.dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    rad = np.deg2rad(df["wind_dir_deg"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    df["is_raining"] = (df["precip_mm"] >= RAIN_THRESHOLD_MM).astype(float)
    df.loc[df["precip_mm"].isna(), "is_raining"] = np.nan

    new = {}
    for col in BASE_COLS:
        s = df[col]
        for lag in LAGS:
            new[f"{col}_lag_{lag}h"] = s.shift(lag)
        for w in WINDOWS:
            roll = s.rolling(w, min_periods=max(1, w // 2))
            new[f"{col}_roll_mean_{w}h"] = roll.mean()
            new[f"{col}_roll_std_{w}h"] = roll.std()
        new[f"{col}_diff_1h"] = s.diff(1)
        new[f"{col}_diff_3h"] = s.diff(3)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def add_targets(df: pd.DataFrame, horizon: int = FORECAST_HORIZON_HOURS) -> pd.DataFrame:
    """target_<name> = observation `horizon` hours later. The newest `horizon`
    rows have no target and are used only for forecasting."""
    for name, src in TARGET_SOURCES.items():
        df[f"target_{name}"] = df[src].shift(-horizon)
    return df


def build_features(imputed: pd.DataFrame) -> pd.DataFrame:
    """Turn an imputed, contiguous hourly frame into model features and targets."""
    df = imputed.sort_values(TS).reset_index(drop=True).copy()
    df["aqi_calc"] = aqi_series(df)  # recompute after pollutant imputation
    df["aqi"] = df["aqi_calc"]
    df = add_time_features(df)
    df = add_derived_features(df)
    df = add_targets(df)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columns usable as model inputs (everything except keys, targets and bookkeeping)."""
    exclude = {TS, "imputed_flags", "aqi_aqicn"}
    return [
        c
        for c in df.columns
        if c not in exclude and not c.startswith("target_") and pd.api.types.is_numeric_dtype(df[c])
    ]


def wind_dir_from_components(sin: np.ndarray, cos: np.ndarray) -> np.ndarray:
    return (np.rad2deg(np.arctan2(sin, cos)) + 360) % 360
