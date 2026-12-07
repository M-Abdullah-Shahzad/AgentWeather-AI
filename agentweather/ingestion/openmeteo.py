"""Open-Meteo clients (no API key): historical weather, historical air quality + UV, live UV."""

from datetime import date

import pandas as pd

from agentweather.features.schema import TS
from agentweather.ingestion.http import get_json

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST = "https://api.open-meteo.com/v1/forecast"

_WEATHER_VARS = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_dir_deg",
    "surface_pressure": "pressure_hpa",
    "cloud_cover": "cloud_pct",
}

_AQ_VARS = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "ozone": "o3",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
    "uv_index": "uv_index",
}


def parse_hourly(payload: dict, mapping: dict[str, str]) -> pd.DataFrame:
    hourly = payload.get("hourly", {})
    df = pd.DataFrame({canon: hourly.get(src) for src, canon in mapping.items()})
    df.insert(0, TS, pd.to_datetime(hourly.get("time", []), utc=True))
    return df


def fetch_weather_history(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    payload = get_json(
        ARCHIVE,
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(_WEATHER_VARS),
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
        timeout=60,
    )
    return parse_hourly(payload, _WEATHER_VARS)


def fetch_air_quality_history(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Pollutants (µg/m³) and UV index. Open-Meteo's `us_aqi` is not used: AQI is recomputed
    from concentrations so that every source uses the same formula."""
    payload = get_json(
        AIR_QUALITY,
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(_AQ_VARS),
            "timezone": "UTC",
        },
        timeout=60,
    )
    return parse_hourly(payload, _AQ_VARS)


def parse_current_uv(payload: dict) -> pd.DataFrame | None:
    current = payload.get("current") or {}
    if current.get("uv_index") is None or not current.get("time"):
        return None
    ts = pd.Timestamp(current["time"], tz="UTC").floor("h")  # requested with timezone=UTC
    return pd.DataFrame([{TS: ts, "uv_index": float(current["uv_index"])}])


def fetch_current_uv(lat: float, lon: float) -> pd.DataFrame | None:
    """Current UV index stamped with Open-Meteo's own observation time."""
    payload = get_json(
        FORECAST, {"latitude": lat, "longitude": lon, "current": "uv_index", "timezone": "UTC"}
    )
    return parse_current_uv(payload)
