import pandas as pd
import pytest

from agentweather.ingestion import aqicn, openmeteo, openweather
from agentweather.ingestion.http import ApiError

DT = 1765123456  # 2025-12-07 16:04:16 UTC


def test_openweather_current_weather():
    payload = {
        "dt": DT,
        "main": {"temp": 21.5, "humidity": 60, "pressure": 1012},
        "wind": {"speed": 3.2, "deg": 270},
        "clouds": {"all": 40},
        "rain": {"1h": 0.8},
    }
    row = openweather.parse_current_weather(payload).iloc[0]
    assert row["ts"] == pd.Timestamp("2025-12-07 16:00", tz="UTC")
    assert row["temperature_c"] == 21.5
    assert row["precip_mm"] == 0.8
    assert row["wind_dir_deg"] == 270


def test_openweather_no_rain_key_means_zero():
    payload = {"dt": DT, "main": {"temp": 10}, "wind": {}}
    assert openweather.parse_current_weather(payload).iloc[0]["precip_mm"] == 0.0


def test_openweather_air_pollution():
    payload = {"list": [{"dt": DT, "main": {"aqi": 2}, "components": {"pm2_5": 12.3, "o3": 50.0}}]}
    row = openweather.parse_air_pollution(payload).iloc[0]
    assert row["pm2_5"] == 12.3
    assert row["o3"] == 50.0


def test_aqicn_feed_ok_and_missing_value():
    ok = {"status": "ok", "data": {"aqi": 87, "time": {"v": DT}}}
    assert aqicn.parse_feed(ok).iloc[0]["aqi_aqicn"] == 87
    dash = {"status": "ok", "data": {"aqi": "-", "time": {"v": DT}}}
    assert pd.isna(aqicn.parse_feed(dash).iloc[0]["aqi_aqicn"])


def test_aqicn_error_status():
    with pytest.raises(ApiError):
        aqicn.parse_feed({"status": "error", "data": "Invalid key"})


def test_openmeteo_hourly():
    payload = {
        "hourly": {
            "time": ["2026-11-01T00:00", "2026-11-01T01:00"],
            "temperature_2m": [5.0, 4.5],
            "precipitation": [0.0, 0.2],
        }
    }
    df = openmeteo.parse_hourly(
        payload, {"temperature_2m": "temperature_c", "precipitation": "precip_mm"}
    )
    assert list(df.columns) == ["ts", "temperature_c", "precip_mm"]
    assert df["ts"].dt.tz is not None
    assert df["precip_mm"].tolist() == [0.0, 0.2]
