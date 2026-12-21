"""Collect raw observations from every source, in priority order.

A failing source is logged and skipped rather than aborting the run; the
imputation step fills the resulting gaps. The status of each source is returned
so the pipeline can store it with the raw data. Status and log messages are
redacted so credentials never reach logs or the Feature Store.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

import pandas as pd

from agentweather.config import Settings
from agentweather.features.schema import TS
from agentweather.ingestion import aqicn, openmeteo, openweather
from agentweather.ingestion.http import redact

log = logging.getLogger(__name__)

# Open-Meteo serves model *forecasts* for the most recent days (even future hours)
# and revises them later. Backfill stops this far behind the current hour.
HISTORY_SAFE_LAG = timedelta(days=5)
# Each live run re-fetches this many earlier hours, so one missed run leaves no gap
LIVE_OVERLAP_HOURS = 2


def _now_hour() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("h")


@dataclass
class Collection:
    """Frames in priority order (highest first) plus per-source status.

    Rows later than `max_ts` are dropped on arrival (no future or provisional data).
    """

    max_ts: pd.Timestamp | None = None
    frames: list[pd.DataFrame] = field(default_factory=list)
    status: dict[str, str] = field(default_factory=dict)
    raw: dict[str, pd.DataFrame] = field(default_factory=dict)

    def add(self, name: str, fn: Callable[[], pd.DataFrame | None]) -> None:
        try:
            df = fn()
        except Exception as exc:  # noqa: BLE001 - any source failure is non-fatal
            msg = redact(f"{type(exc).__name__}: {exc}")
            log.warning("source %s failed: %s", name, msg)
            self.status[name] = f"error: {msg}"[:300]
            return
        if df is not None and not df.empty and self.max_ts is not None:
            ts = pd.to_datetime(df[TS], utc=True)
            dropped = int((ts > self.max_ts).sum())
            df = df[ts <= self.max_ts]
            if dropped:
                log.info("source %s: dropped %d rows after %s", name, dropped, self.max_ts)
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


def _add_recent_pollution(c: Collection, s: Settings, past_hours: int) -> None:
    """OpenWeather's hourly pollution for the last `past_hours` hours: the source the
    training history uses. Open-Meteo's AQI differs from it by about 60 points in Lahore,
    so hours filled only from Open-Meteo would look like a jump in air quality."""
    lat, lon = _require_location(s)
    key = s.openweather_api_key.get_secret_value()
    if not key:
        return
    end = (c.max_ts if c.max_ts is not None else _now_hour()).to_pydatetime()
    start = end - timedelta(hours=past_hours)
    c.add(
        "owm_air_history",
        lambda: openweather.fetch_air_pollution_history(lat, lon, key, start, end),
    )


def collect_live(s: Settings, now: pd.Timestamp | None = None) -> Collection:
    """Current hour from OpenWeather (weather, pollutants, UV) and AQICN, with
    Open-Meteo (no key) as the lower-priority source for every variable: it fills
    whatever OpenWeather lacks and keeps ingestion working without any API key."""
    lat, lon = _require_location(s)
    c = Collection(max_ts=now if now is not None else _now_hour())
    owm_key = s.openweather_api_key.get_secret_value()
    aqicn_token = s.aqicn_api_token.get_secret_value()

    if owm_key:
        c.add("owm_weather", lambda: openweather.fetch_current_weather(lat, lon, owm_key))
        c.add("owm_air", lambda: openweather.fetch_air_pollution(lat, lon, owm_key))
        _add_recent_pollution(c, s, LIVE_OVERLAP_HOURS)
        if s.openweather_one_call:
            c.add("owm_uv", lambda: openweather.fetch_uv_onecall(lat, lon, owm_key))
        else:  # Open-Meteo supplies the UV index below
            c.status["owm_uv"] = "skipped: OPENWEATHER_ONE_CALL is off"
    else:
        c.status["openweather"] = "skipped: no OPENWEATHER_API_KEY"
    c.add("openmeteo_weather", lambda: openmeteo.fetch_recent_weather(lat, lon))
    if "owm_uv" not in c.raw:
        c.add("openmeteo_uv", lambda: openmeteo.fetch_current_uv(lat, lon))
    c.add("openmeteo_air", lambda: openmeteo.fetch_recent_air_quality(lat, lon))
    if aqicn_token:
        c.add("aqicn", lambda: aqicn.fetch_feed(lat, lon, aqicn_token))
    else:
        c.status["aqicn"] = "skipped: no AQICN_API_TOKEN"
    return c


def collect_recent(s: Settings, now: pd.Timestamp, past_hours: int) -> Collection:
    """The last `past_hours` hours from the sources the backfill uses, to recover hours
    no run collected.

    Covers the days between the backfill cutoff and now, which would otherwise leave
    the 24 h lag features empty (and forecasting impossible) after any outage."""
    lat, lon = _require_location(s)
    c = Collection(max_ts=now)
    c.add("openmeteo_weather", lambda: openmeteo.fetch_recent_weather(lat, lon, past_hours))
    _add_recent_pollution(c, s, past_hours)
    c.add("openmeteo_air", lambda: openmeteo.fetch_recent_air_quality(lat, lon, past_hours))
    return c


def history_cutoff(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Latest hour the backfill may store."""
    return (now if now is not None else _now_hour()) - HISTORY_SAFE_LAG


def collect_history(
    s: Settings, start: date, end: date, now: pd.Timestamp | None = None
) -> Collection:
    """Historical observations for the backfill.

    Weather comes from Open-Meteo's archive (OpenWeather history is a paid API).
    Pollutants come from OpenWeather's air-pollution history when a key is set,
    with Open-Meteo air quality filling gaps and supplying the UV index.
    Rows after `history_cutoff()` are dropped, whatever `end` is.
    """
    lat, lon = _require_location(s)
    c = Collection(max_ts=history_cutoff(now))
    owm_key = s.openweather_api_key.get_secret_value()

    c.add("openmeteo_weather", lambda: openmeteo.fetch_weather_history(lat, lon, start, end))
    if owm_key:
        start_dt = datetime.combine(start, time.min, tzinfo=UTC)
        end_dt = datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC)
        c.add(
            "owm_air_history",
            lambda: openweather.fetch_air_pollution_history(lat, lon, owm_key, start_dt, end_dt),
        )
    c.add("openmeteo_air", lambda: openmeteo.fetch_air_quality_history(lat, lon, start, end))
    return c
