"""Open-Meteo clients (no API key): historical and recent weather, air quality and UV.

Recent hours come from the forecast APIs' model analysis, which Open-Meteo revises
for a few days. They are stored under the same source names as the archive, so a
later backfill over those hours replaces the raw values with archive values; feature
rows the hourly run already served are not recomputed (see HISTORY_SAFE_LAG)."""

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
    times = hourly.get("time", [])
    # A variable missing from the response becomes a column of missing values
    df = pd.DataFrame(
        {canon: hourly.get(src) or [None] * len(times) for src, canon in mapping.items()},
        index=range(len(times)),
    )
    df.insert(0, TS, pd.to_datetime(times, utc=True))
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


# Hours before the current one re-fetched by each live run, so a missed run's hours
# are filled by the next one.
RECENT_PAST_HOURS = 2


def _recent(
    url: str, lat: float, lon: float, mapping: dict[str, str], past_hours: int, **extra
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(mapping),
        "past_hours": past_hours,
        "forecast_hours": 1,  # the current hour; later hours are dropped by max_ts anyway
        "timezone": "UTC",
        **extra,
    }
    return parse_hourly(get_json(url, params), mapping)


def fetch_recent_weather(
    lat: float, lon: float, past_hours: int = RECENT_PAST_HOURS
) -> pd.DataFrame:
    """Weather for the current hour and the `past_hours` before it."""
    return _recent(FORECAST, lat, lon, _WEATHER_VARS, past_hours, wind_speed_unit="ms")


def fetch_recent_air_quality(
    lat: float, lon: float, past_hours: int = RECENT_PAST_HOURS
) -> pd.DataFrame:
    """Pollutants and UV for the current hour and the `past_hours` before it."""
    return _recent(AIR_QUALITY, lat, lon, _AQ_VARS, past_hours)
