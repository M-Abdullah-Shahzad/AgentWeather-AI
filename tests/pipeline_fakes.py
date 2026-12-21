"""Synthetic sources for pipeline tests: deterministic hourly values, no network."""

import numpy as np
import pandas as pd

from agentweather.config import Settings
from agentweather.ingestion.collect import Collection

H0 = pd.Timestamp("2026-03-10 12:00", tz="UTC")

SOURCES = {
    "owm_weather": [
        "temperature_c",
        "humidity_pct",
        "precip_mm",
        "wind_speed_ms",
        "wind_dir_deg",
        "pressure_hpa",
        "cloud_pct",
    ],
    "owm_air": ["pm2_5", "pm10", "o3", "no2", "so2", "co"],
    "openmeteo_uv": ["uv_index"],
}


def obs(h: pd.Timestamp, shift: float = 0.0) -> dict[str, float]:
    k = h.value // 3_600_000_000_000
    return {
        "temperature_c": 20 + 5 * np.sin(k / 24 * 2 * np.pi) + shift,
        "humidity_pct": 50 + 20 * np.cos(k / 24 * 2 * np.pi),
        "precip_mm": 0.4 if k % 11 == 0 else 0.0,
        "wind_speed_ms": 3 + k % 5,
        "wind_dir_deg": float(k * 37 % 360),
        "pressure_hpa": 1005 + k % 7,
        "cloud_pct": float(k * 13 % 100),
        "pm2_5": 30.0 + k % 17,
        "pm10": 60.0 + k % 23,
        "o3": 40.0,
        "no2": 20.0,
        "so2": 5.0,
        "co": 300.0,
        "uv_index": max(0.0, 6 * np.sin((k % 24 - 6) / 12 * np.pi)),
    }


def collection(hours, skip=(), shift: float = 0.0) -> Collection:
    """All synthetic sources for `hours`, except hours listed in `skip`."""
    hours = [h for h in hours if h not in set(skip)]
    c = Collection()
    for name, cols in SOURCES.items():
        rows = [{"ts": h, **{col: obs(h, shift)[col] for col in cols}} for h in hours]
        c.add(name, lambda rows=rows: pd.DataFrame(rows))
    return c


def live(skip=()):
    """collect_live replacement: the run hour's observations."""
    return lambda settings, hour: collection([hour], skip=skip)


def history(skip=(), calls: list | None = None):
    """collect_history replacement covering [start, end] (whole days), cut at the cutoff."""
    from agentweather.ingestion.collect import history_cutoff

    def fn(settings, start, end, now=None):
        if calls is not None:
            calls.append((start, end))
        first = pd.Timestamp(start, tz="UTC")
        last = min(pd.Timestamp(end, tz="UTC") + pd.Timedelta(23, unit="h"), history_cutoff(now))
        return collection(pd.date_range(first, last, freq="h"), skip=skip)

    return fn


def settings(**kw) -> Settings:
    base = {"city_lat": 31.5204, "city_lon": 74.3587, "visibility_timeout_seconds": 0}
    return Settings(_env_file=None, **{**base, **kw})


def hours_back(n: int, end: pd.Timestamp = H0) -> list[pd.Timestamp]:
    return list(pd.date_range(end - pd.Timedelta(n - 1, unit="h"), end, freq="h"))
