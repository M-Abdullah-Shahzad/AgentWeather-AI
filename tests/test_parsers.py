import pandas as pd
import pytest

from agentweather.ingestion import aqicn, openmeteo, openweather
from agentweather.ingestion.http import ApiError

DT = 1765123456  # 2025-12-07 16:04:16 UTC


def test_openweather_current_weather():
    payload = {
        "dt": DT,
        "main": {"temp": 21.5, "humidity": 60, "pressure": 1016, "grnd_level": 991},
        "wind": {"speed": 3.2, "deg": 270},
        "clouds": {"all": 40},
        "rain": {"1h": 0.8},
    }
    row = openweather.parse_current_weather(payload).iloc[0]
    assert row["ts"] == pd.Timestamp("2025-12-07 16:00", tz="UTC")
    assert row["temperature_c"] == 21.5
    assert row["precip_mm"] == 0.8
    assert row["wind_dir_deg"] == 270
    assert row["pressure_hpa"] == 991  # surface pressure, like the training history


def test_openweather_sea_level_pressure_is_never_used_as_surface_pressure():
    payload = {"dt": DT, "main": {"temp": 10, "pressure": 1016}, "wind": {}}
    assert pd.isna(openweather.parse_current_weather(payload).iloc[0]["pressure_hpa"])


def test_openweather_no_rain_key_means_zero():
    payload = {"dt": DT, "main": {"temp": 10}, "wind": {}}
    assert openweather.parse_current_weather(payload).iloc[0]["precip_mm"] == 0.0


def test_openweather_air_pollution():
    payload = {"list": [{"dt": DT, "main": {"aqi": 2}, "components": {"pm2_5": 12.3, "o3": 50.0}}]}
    row = openweather.parse_air_pollution(payload).iloc[0]
    assert row["pm2_5"] == 12.3
    assert row["o3"] == 50.0


# Real AQICN format (captured from the live API): `v` is LOCAL wall time as an epoch.
AQICN_TIME = {
    "s": "2026-12-07 22:00:00",
    "tz": "+08:00",
    "v": 1796680800,
    "iso": "2026-12-07T22:00:00+08:00",
}


def test_aqicn_feed_ok_and_missing_value():
    ok = {"status": "ok", "data": {"aqi": 87, "time": AQICN_TIME}}
    assert aqicn.parse_feed(ok).iloc[0]["aqi_aqicn"] == 87
    dash = {"status": "ok", "data": {"aqi": "-", "time": AQICN_TIME}}
    assert pd.isna(aqicn.parse_feed(dash).iloc[0]["aqi_aqicn"])


def test_aqicn_time_converted_to_utc():
    """Regression (#2): 22:00 at UTC+8 is 14:00 UTC, not 22:00 UTC."""
    ok = {"status": "ok", "data": {"aqi": 87, "time": AQICN_TIME}}
    assert aqicn.parse_feed(ok).iloc[0]["ts"] == pd.Timestamp("2026-12-07 14:00", tz="UTC")


@pytest.mark.parametrize(
    ("tz", "v_local", "expected_utc"),
    [
        ("+05:00", "2026-12-07 10:30", "2026-12-07 05:00"),
        ("-03:30", "2026-12-07 10:00", "2026-12-07 13:00"),
    ],
)
def test_aqicn_time_fallback_without_iso(tz, v_local, expected_utc):
    v = int(pd.Timestamp(v_local, tz="UTC").timestamp())  # local wall time as epoch
    assert aqicn.parse_time({"v": v, "tz": tz}) == pd.Timestamp(expected_utc, tz="UTC")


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


def test_openweather_onecall_uv_uses_measurement_time():
    """Regression (#11): UV is stamped with the API's time, not the job's run time."""
    df = openweather.parse_onecall_uv({"current": {"dt": DT, "uvi": 4.2}})
    assert df.iloc[0]["ts"] == pd.Timestamp("2025-12-07 16:00", tz="UTC")
    assert df.iloc[0]["uv_index"] == 4.2
    assert openweather.parse_onecall_uv({"current": {"dt": DT}}) is None


def test_openmeteo_current_uv_uses_measurement_time():
    df = openmeteo.parse_current_uv({"current": {"time": "2026-12-07T15:45", "uv_index": 1.5}})
    assert df.iloc[0]["ts"] == pd.Timestamp("2026-12-07 15:00", tz="UTC")
    assert openmeteo.parse_current_uv({"current": {}}) is None


def test_openweather_requests_send_the_location_and_read_each_endpoint(monkeypatch):
    asked = []
    replies = {
        "/2.5/weather": {
            "dt": DT,
            "main": {"temp": 20.0, "humidity": 50, "pressure": 1010},
            "wind": {"speed": 2.0, "deg": 90},
            "clouds": {"all": 10},
        },
        "/2.5/air_pollution": {"list": [{"dt": DT, "components": {"pm2_5": 12.0}}]},
        "/2.5/air_pollution/history": {"list": [{"dt": DT, "components": {"pm2_5": 11.0}}]},
        "/3.0/onecall": {"current": {"dt": DT, "uvi": 4.2}},
    }

    def get_json(url, params, *args, **kwargs):
        path = url.split("/data", 1)[1]
        asked.append((path, params["lat"], params["lon"]))
        return replies[path]

    monkeypatch.setattr(openweather, "get_json", get_json)
    hour = pd.Timestamp(DT, unit="s", tz="UTC")
    assert openweather.fetch_current_weather(1.0, 2.0, "k")["temperature_c"].iloc[0] == 20.0
    assert openweather.fetch_air_pollution(1.0, 2.0, "k")["pm2_5"].iloc[0] == 12.0
    past = openweather.fetch_air_pollution_history(1.0, 2.0, "k", hour, hour)
    assert past["pm2_5"].iloc[0] == 11.0
    assert openweather.fetch_uv_onecall(1.0, 2.0, "k")["uv_index"].iloc[0] == 4.2
    assert len(asked) == 4 and {a[1:] for a in asked} == {(1.0, 2.0)}
