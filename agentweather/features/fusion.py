"""Fuse several sources into one record per UTC hour.

Rules
-----
* Every source is floored to the hour; duplicates within a source are averaged.
* When two sources provide the same column, the first source in the list wins
  (source priority) and later sources only fill its gaps.
* `aqi_calc` is the EPA AQI computed from the fused pollutant concentrations.
  The target `aqi` always equals `aqi_calc`, so training data (backfill) and
  live data use the same definition. AQICN's station value is kept as a
  separate feature, `aqi_aqicn`, because AQICN offers no history.
"""

import numpy as np
import pandas as pd

from agentweather.features.aqi import aqi_series
from agentweather.features.schema import OBSERVATION_COLS, TS


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Floor to the hour and average duplicates within one source.
    Wind direction is averaged as a vector (350° and 10° → 0°, not 180°)."""
    df = df.copy()
    df[TS] = pd.to_datetime(df[TS], utc=True).dt.floor("h")
    has_dir = "wind_dir_deg" in df.columns
    if has_dir:
        rad = np.deg2rad(df["wind_dir_deg"])
        df["_dir_sin"], df["_dir_cos"] = np.sin(rad), np.cos(rad)
    out = df.groupby(TS).mean(numeric_only=True)
    if has_dir:
        out["wind_dir_deg"] = (np.rad2deg(np.arctan2(out["_dir_sin"], out["_dir_cos"])) + 360) % 360
        out = out.drop(columns=["_dir_sin", "_dir_cos"])
    return out


def normalise_source(df: pd.DataFrame) -> pd.DataFrame:
    """One source's rows as one row per UTC hour (the form stored in raw_observations)."""
    return _normalise(df).reset_index()


def fuse(sources: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine sources in priority order (highest first)."""
    frames = [_normalise(s) for s in sources if s is not None and not s.empty]
    if not frames:
        return pd.DataFrame(columns=[TS, *OBSERVATION_COLS])

    fused = frames[0]
    for frame in frames[1:]:
        fused = fused.combine_first(frame)

    fused = fused.sort_index()
    for col in OBSERVATION_COLS:
        if col not in fused.columns:
            fused[col] = float("nan")

    fused["aqi_calc"] = aqi_series(fused)
    fused["aqi"] = fused["aqi_calc"]
    fused = fused.reset_index()
    return fused[[TS, *OBSERVATION_COLS]]
