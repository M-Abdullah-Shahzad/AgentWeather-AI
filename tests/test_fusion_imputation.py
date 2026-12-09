import numpy as np
import pandas as pd

from agentweather.features.fusion import fuse
from agentweather.features.imputation import describe_flags, impute

T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")


def _hours(n):
    return pd.date_range(T0, periods=n, freq="h")


def test_fuse_priority_and_hour_alignment():
    primary = pd.DataFrame({"ts": [T0 + pd.Timedelta(10, unit="min")], "temperature_c": [20.0]})
    secondary = pd.DataFrame(
        {
            "ts": [T0, T0 + pd.Timedelta(1, unit="h")],
            "temperature_c": [99.0, 21.0],
            "pm2_5": [9.0, 10.0],
        }
    )
    out = fuse([primary, secondary]).set_index("ts")
    assert out.loc[T0, "temperature_c"] == 20.0  # primary wins
    assert out.loc[T0 + pd.Timedelta(1, unit="h"), "temperature_c"] == 21.0  # gap filled
    assert out.loc[T0, "aqi"] == 50  # computed from pm2_5 = 9.0
    assert (out["aqi"] == out["aqi_calc"]).all()


def test_fuse_skips_empty_sources():
    df = pd.DataFrame({"ts": [T0], "humidity_pct": [50.0]})
    out = fuse([pd.DataFrame(), df, None])
    assert out["humidity_pct"].iloc[0] == 50.0


def _series_frame(values, col="temperature_c"):
    return pd.DataFrame({"ts": _hours(len(values)), col: values})


def test_short_gap_carries_last_value_forward():
    out = impute(_series_frame([1.0, np.nan, np.nan, 4.0]))
    assert out["temperature_c"].tolist() == [1.0, 1.0, 1.0, 4.0]
    assert "temperature_c" in describe_flags(int(out["imputed_flags"].iloc[1]))
    assert out["imputed_flags"].iloc[0] == 0


def test_fill_never_uses_future_values():
    """Regression (#6): a filled value must not depend on observations after it."""
    base = [1.0, 2.0, np.nan, np.nan, 50.0, 60.0]
    changed_future = [1.0, 2.0, np.nan, np.nan, -99.0, -99.0]
    a = impute(_series_frame(base))["temperature_c"].iloc[2:4].tolist()
    b = impute(_series_frame(changed_future))["temperature_c"].iloc[2:4].tolist()
    assert a == b == [2.0, 2.0]


def test_trailing_gap_at_live_edge_is_filled():
    """Regression (#5): the newest hours are filled when a source is down."""
    out = impute(_series_frame([1.0, 2.0, 3.0, 4.0, np.nan, np.nan]))
    assert out["temperature_c"].tolist()[-2:] == [4.0, 4.0]


def test_medium_gap_uses_previous_day_for_diurnal_columns():
    values = [float(v) for v in range(24)] + [np.nan] * 6 + [float(v) for v in range(30, 48)]
    out = impute(_series_frame(values))
    # hours 24-29 copy hours 0-5
    assert out["temperature_c"].iloc[24:30].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_medium_gap_persists_slow_columns():
    values = [5.0] * 23 + [7.0] + [np.nan] * 6 + [9.0]
    out = impute(_series_frame(values, col="wind_speed_ms"))
    assert out["wind_speed_ms"].iloc[24:30].tolist() == [7.0] * 6


def test_medium_rain_gap_left_missing():
    """Regression (#10): no invented rain (or dryness) for long gaps."""
    values = [0.0] * 24 + [np.nan] * 6 + [0.0]
    out = impute(_series_frame(values, col="precip_mm"))
    assert out["precip_mm"].iloc[24:30].isna().all()
    short = impute(_series_frame([0.5, np.nan, 0.0], col="precip_mm"))
    assert short["precip_mm"].iloc[1] == 0.5


def test_long_gap_left_missing():
    values = [1.0] * 24 + [np.nan] * 30 + [1.0]
    out = impute(_series_frame(values))
    assert out["temperature_c"].isna().sum() == 30


def test_missing_hours_are_reindexed():
    df = pd.DataFrame({"ts": [T0, T0 + pd.Timedelta(2, unit="h")], "humidity_pct": [40.0, 60.0]})
    out = impute(df)
    assert len(out) == 3
    assert out["humidity_pct"].iloc[1] == 40.0


def test_wind_direction_carried_without_arithmetic():
    out = impute(_series_frame([350.0, np.nan, 10.0], col="wind_dir_deg"))
    assert out["wind_dir_deg"].iloc[1] == 350.0


def test_fuse_averages_wind_direction_as_vector():
    """Regression (#8): 350° and 10° in the same hour average to ~0°, not 180°."""
    w = pd.DataFrame({"ts": [T0, T0 + pd.Timedelta(30, unit="min")], "wind_dir_deg": [350.0, 10.0]})
    d = fuse([w])["wind_dir_deg"].iloc[0]
    assert d < 1e-6 or d > 360 - 1e-6
