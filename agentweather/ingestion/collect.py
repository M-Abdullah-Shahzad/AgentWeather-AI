"""Collect raw observations from every source, in priority order.

A failing source is logged and skipped rather than aborting the run; the
imputation step fills the resulting gaps. The status of each source is returned
so the pipeline can store it with the raw data.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

import pandas as pd

from agentweather.config import Settings
from agentweather.features.schema import TS
from agentweather.ingestion import aqicn, openmeteo, openweather

log = logging.getLogger(__name__)


@dataclass
class Collection:
    """Frames in priority order (highest first) plus per-source status."""

    frames: list[pd.DataFrame] = field(default_factory=list)
    status: dict[str, str] = field(default_factory=dict)
    raw: dict[str, pd.DataFrame] = field(default_factory=dict)

    def add(self, name: str, fn: Callable[[], pd.DataFrame | None]) -> None:
        try:
            df = fn()
        except Exception as exc:  # noqa: BLE001 - any source failure is non-fatal
            log.warning("source %s failed: %s", name, exc)
            self.status[name] = f"error: {exc}"[:300]
            return
        if df is None or df.empty:
            self.status[name] = "empty"
            return
        self.status[name] = "ok"
        self.frames.append(df)
        self.raw[name] = df.assign(source=name)


def _require_location(s: Settings) -> tuple[float, float]:
    if s.city_lat is None or s.city_lon is None:
        raise ValueError("CITY_LAT and CITY_LON must be set in .env")
    return s.city_lat, s.city_lon


def _uv_frame(value: float | None) -> pd.DataFrame | None:
    if value is None:
        return None
    now = pd.Timestamp.now(tz="UTC").floor("h")
    return pd.DataFrame([{TS: now, "uv_index": float(value)}])


def collect_live(s: Settings) -> Collection:
    """Current hour from OpenWeather (weather, pollutants, UV) and AQICN."""
    lat, lon = _require_location(s)
    c = Collection()
    if s.openweather_api_key:
        c.add(
            "owm_weather",
            lambda: openweather.fetch_current_weather(lat, lon, s.openweather_api_key),
        )
        c.add("owm_air", lambda: openweather.fetch_air_pollution(lat, lon, s.openweather_api_key))
        c.add(
            "owm_uv",
            lambda: _uv_frame(openweather.fetch_uv_onecall(lat, lon, s.openweather_api_key)),
        )
    else:
        c.status["openweather"] = "skipped: no OPENWEATHER_API_KEY"
    if "owm_uv" not in c.raw:
        c.add("openmeteo_uv", lambda: _uv_frame(openmeteo.fetch_current_uv(lat, lon)))
    if s.aqicn_api_token:
        c.add("aqicn", lambda: aqicn.fetch_feed(lat, lon, s.aqicn_api_token))
    else:
        c.status["aqicn"] = "skipped: no AQICN_API_TOKEN"
    return c


def collect_history(s: Settings, start: date, end: date) -> Collection:
    """Historical observations for the backfill.

    Weather comes from Open-Meteo's archive (OpenWeather history is a paid API).
    Pollutants come from OpenWeather's air-pollution history when a key is set,
    with Open-Meteo air quality filling gaps and supplying the UV index.
    """
    lat, lon = _require_location(s)
    c = Collection()
    c.add("openmeteo_weather", lambda: openmeteo.fetch_weather_history(lat, lon, start, end))
    if s.openweather_api_key:
        start_dt = datetime.combine(start, time.min, tzinfo=UTC)
        end_dt = datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC)
        c.add(
            "owm_air_history",
            lambda: openweather.fetch_air_pollution_history(
                lat, lon, s.openweather_api_key, start_dt, end_dt
            ),
        )
    c.add("openmeteo_air", lambda: openmeteo.fetch_air_quality_history(lat, lon, start, end))
    return c
