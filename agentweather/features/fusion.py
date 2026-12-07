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

import pandas as pd

from agentweather.features.aqi import aqi_series
from agentweather.features.schema import OBSERVATION_COLS, TS


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TS] = pd.to_datetime(df[TS], utc=True).dt.floor("h")
    return df.groupby(TS).mean(numeric_only=True)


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
