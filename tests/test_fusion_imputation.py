import numpy as np
import pandas as pd

from agentweather.features.fusion import fuse
from agentweather.features.imputation import describe_flags, impute

T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")


def _hours(n):
    return pd.date_range(T0, periods=n, freq="h")


def test_fuse_priority_and_hour_alignment():
    primary = pd.DataFrame({"ts": [T0 + pd.Timedelta(minutes=10)], "temperature_c": [20.0]})
    secondary = pd.DataFrame(
        {
            "ts": [T0, T0 + pd.Timedelta(hours=1)],
            "temperature_c": [99.0, 21.0],
            "pm2_5": [9.0, 10.0],
        }
    )
    out = fuse([primary, secondary]).set_index("ts")
    assert out.loc[T0, "temperature_c"] == 20.0  # primary wins
    assert out.loc[T0 + pd.Timedelta(hours=1), "temperature_c"] == 21.0  # gap filled
    assert out.loc[T0, "aqi"] == 50  # computed from pm2_5 = 9.0
    assert (out["aqi"] == out["aqi_calc"]).all()


def test_fuse_skips_empty_sources():
    df = pd.DataFrame({"ts": [T0], "humidity_pct": [50.0]})
    out = fuse([pd.DataFrame(), df, None])
    assert out["humidity_pct"].iloc[0] == 50.0


def _series_frame(values, col="temperature_c"):
    return pd.DataFrame({"ts": _hours(len(values)), col: values})


def test_short_gap_interpolated():
    out = impute(_series_frame([1.0, np.nan, np.nan, 4.0]))
    assert out["temperature_c"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert "temperature_c" in describe_flags(int(out["imputed_flags"].iloc[1]))
    assert out["imputed_flags"].iloc[0] == 0


def test_medium_gap_uses_previous_day():
    values = list(range(24)) + [np.nan] * 6 + list(range(30, 48))
    out = impute(_series_frame([float(v) if not pd.isna(v) else v for v in values]))
    # hours 24-29 copy hours 0-5
    assert out["temperature_c"].iloc[24:30].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_long_gap_left_missing():
    values = [1.0] * 24 + [np.nan] * 30 + [1.0]
    out = impute(_series_frame(values))
    assert out["temperature_c"].isna().sum() == 30


def test_missing_hours_are_reindexed():
    df = pd.DataFrame({"ts": [T0, T0 + pd.Timedelta(hours=2)], "humidity_pct": [40.0, 60.0]})
    out = impute(df)
    assert len(out) == 3
    assert out["humidity_pct"].iloc[1] == 50.0


def test_wind_direction_wraps_through_north():
    out = impute(_series_frame([350.0, np.nan, 10.0], col="wind_dir_deg"))
    filled = out["wind_dir_deg"].iloc[1]
    assert filled < 5 or filled > 355
