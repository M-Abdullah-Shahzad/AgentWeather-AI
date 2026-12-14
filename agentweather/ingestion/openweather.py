"""OpenWeather clients: current weather, air pollution (live + history), One Call UV."""

from datetime import UTC, datetime

import pandas as pd

from agentweather.features.schema import TS
from agentweather.ingestion.http import ApiError, get_json

BASE = "https://api.openweathermap.org/data"

# OpenWeather pollutant keys → canonical names (all µg/m³)
_POLLUTANT_MAP = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "o3": "o3",
    "no2": "no2",
    "so2": "so2",
    "co": "co",
}


def _hour(epoch: int) -> pd.Timestamp:
    return pd.Timestamp(datetime.fromtimestamp(epoch, tz=UTC)).floor("h")


def parse_current_weather(payload: dict) -> pd.DataFrame:
    main = payload.get("main", {})
    wind = payload.get("wind", {})
    rain = payload.get("rain", {}) or {}
    snow = payload.get("snow", {}) or {}
    row = {
        TS: _hour(payload["dt"]),
        "temperature_c": main.get("temp"),
        "humidity_pct": main.get("humidity"),
        # Surface pressure, as in the Open-Meteo history. `pressure` is reduced to sea
        # level (about 25 hPa higher in Lahore), so it is not a substitute.
        "pressure_hpa": main.get("grnd_level"),
        "cloud_pct": (payload.get("clouds") or {}).get("all"),
        "wind_speed_ms": wind.get("speed"),
        "wind_dir_deg": wind.get("deg"),
        # No rain key means no rain in the last hour
        "precip_mm": float(rain.get("1h", 0.0)) + float(snow.get("1h", 0.0)),
    }
    return pd.DataFrame([row])


def parse_air_pollution(payload: dict) -> pd.DataFrame:
    rows = []
    for item in payload.get("list", []):
        comps = item.get("components", {})
        row = {TS: _hour(item["dt"])}
        row.update({canon: comps.get(key) for key, canon in _POLLUTANT_MAP.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_current_weather(lat: float, lon: float, api_key: str) -> pd.DataFrame:
    payload = get_json(
        f"{BASE}/2.5/weather", {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}
    )
    return parse_current_weather(payload)


def fetch_air_pollution(lat: float, lon: float, api_key: str) -> pd.DataFrame:
    payload = get_json(f"{BASE}/2.5/air_pollution", {"lat": lat, "lon": lon, "appid": api_key})
    return parse_air_pollution(payload)


def fetch_air_pollution_history(
    lat: float, lon: float, api_key: str, start: datetime, end: datetime
) -> pd.DataFrame:
    payload = get_json(
        f"{BASE}/2.5/air_pollution/history",
        {
            "lat": lat,
            "lon": lon,
            "appid": api_key,
            "start": int(start.timestamp()),
            "end": int(end.timestamp()),
        },
        timeout=60,
    )
    return parse_air_pollution(payload)


def parse_onecall_uv(payload: dict) -> pd.DataFrame | None:
    current = payload.get("current") or {}
    if current.get("uvi") is None or current.get("dt") is None:
        return None
    return pd.DataFrame([{TS: _hour(current["dt"]), "uv_index": float(current["uvi"])}])


def fetch_uv_onecall(lat: float, lon: float, api_key: str) -> pd.DataFrame | None:
    """Current UV index (stamped with its measurement time) from One Call 3.0.
    Returns None if the subscription doesn't include One Call."""
    try:
        payload = get_json(
            f"{BASE}/3.0/onecall",
            {
                "lat": lat,
                "lon": lon,
                "appid": api_key,
                "exclude": "minutely,hourly,daily,alerts",
            },
        )
    except ApiError:
        return None
    return parse_onecall_uv(payload)
