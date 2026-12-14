"""Synthetic `weather_features` history built with the real transformation path."""

import numpy as np
import pandas as pd

from agentweather.feature_store.schemas import WEATHER_FEATURES, validate
from agentweather.pipelines import core
from tests.pipeline_fakes import H0, collection

HOUR = pd.Timedelta(1, unit="h")


def synthetic_features(days: int = 90, end: pd.Timestamp = H0, noise: float = 0.3) -> pd.DataFrame:
    """Hourly feature rows for `days` days ending at `end`: daily cycles plus a
    little deterministic noise, every row complete."""
    hours = pd.date_range(end - pd.Timedelta(days, unit="D") + HOUR, end, freq="h")
    raw, _ = core.raw_rows(collection(hours), "synthetic", end)
    rng = np.random.default_rng(7)
    for col in ("temperature_c", "humidity_pct", "pm2_5", "wind_speed_ms"):
        raw[col] = raw[col] + rng.normal(0, noise, len(raw)) * raw[col].notna()
    raw["humidity_pct"] = raw["humidity_pct"].clip(0, 100)
    raw["wind_speed_ms"] = raw["wind_speed_ms"].clip(lower=0)
    built = core.build(raw, hours[0], hours[-1])
    quality = core.window_quality(built[core.TS], set(built[core.TS]), set())
    rows = core.feature_rows(built, quality, "backfill", end)
    rows["window_complete"] = True  # synthetic history has no gaps
    return validate(rows, WEATHER_FEATURES)
