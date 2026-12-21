"""Missing-value imputation for API downtime and sensor gaps.

Every rule is **causal**: a filled value at hour t only uses observations from
hours ≤ t. Training data is therefore filled exactly the way live data is filled
at forecast time (no look-ahead leakage), and gaps at the newest hours, where no
later value exists yet, are filled too.

Strategy (per column, on a complete hourly index)
-------------------------------------------------
1. Gaps of up to SHORT_GAP hours: carry the last observed value forward.
2. Gaps of up to LONG_GAP hours, depending on how the variable behaves:
   * DIURNAL_COLS (strong daily cycle): the value 24 h earlier.
   * PERSIST_COLS (slowly varying): carry the last observed value forward.
   * precip_mm: left missing. Neither yesterday's rain nor the last reading
     is a defensible guess for a long rain gap.
3. Longer gaps stay missing; those rows are dropped before training.

`imputed_flags` is a bitmask: bit i is set when column IMPUTE_COLS[i] was filled.
"""

import numpy as np
import pandas as pd

from agentweather.features.schema import POLLUTANT_COLS, TS, WEATHER_COLS

SHORT_GAP = 3
LONG_GAP = 24

# aqi_aqicn is deliberately left sparse; aqi_calc / aqi are recomputed after imputation.
IMPUTE_COLS = WEATHER_COLS + POLLUTANT_COLS

DIURNAL_COLS = {"temperature_c", "humidity_pct", "uv_index", *POLLUTANT_COLS}
PERSIST_COLS = {"pressure_hpa", "cloud_pct", "wind_speed_ms", "wind_dir_deg"}


def _gap_lengths(isna: pd.Series) -> pd.Series:
    """For each missing value, the length of the gap it belongs to (0 when present).
    A gap at the end of the series counts the hours missing so far."""
    run_id = (isna != isna.shift()).cumsum()
    lengths = isna.groupby(run_id).transform("sum")
    return lengths.where(isna, 0)


def _impute_series(s: pd.Series, medium: str | None) -> pd.Series:
    """`medium` is "previous_day", "persist" or None (leave medium gaps missing)."""
    isna = s.isna()
    if not isna.any():
        return s
    gaps = _gap_lengths(isna)
    carried = s.ffill()  # last observed value, never a later one

    out = s.copy()
    short = isna & (gaps <= SHORT_GAP)
    out[short] = carried[short]

    medium_mask = out.isna() & (gaps <= LONG_GAP)
    if medium == "persist":
        out[medium_mask] = carried[medium_mask]
    elif medium == "previous_day" and medium_mask.any():
        # In time order, so a filled value can seed the next day's gap.
        for ts in out.index[medium_mask]:
            prev = ts - pd.Timedelta(24, unit="h")
            if prev in out.index and not pd.isna(out.at[prev]):
                out.at[ts] = out.at[prev]
    return out


def _medium_strategy(col: str) -> str | None:
    if col in DIURNAL_COLS:
        return "previous_day"
    if col in PERSIST_COLS:
        return "persist"
    return None


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Return a complete hourly frame with gaps filled and an `imputed_flags` column."""
    if df.empty:
        return df.assign(imputed_flags=pd.Series(dtype="int64"))

    frame = df.copy()
    frame[TS] = pd.to_datetime(frame[TS], utc=True)
    frame = frame.set_index(TS).sort_index()
    full_index = pd.date_range(frame.index.min(), frame.index.max(), freq="h", name=TS)
    frame = frame.reindex(full_index)

    flags = np.zeros(len(frame), dtype=np.int64)
    for bit, col in enumerate(IMPUTE_COLS):
        if col not in frame:
            continue
        before = frame[col].isna().to_numpy()
        frame[col] = _impute_series(frame[col], _medium_strategy(col))
        filled = before & frame[col].notna().to_numpy()
        flags |= filled.astype(np.int64) << bit

    frame["imputed_flags"] = flags
    return frame.reset_index()


def describe_flags(mask: int) -> list[str]:
    """Names of the columns that were imputed for a given bitmask."""
    return [col for bit, col in enumerate(IMPUTE_COLS) if mask >> bit & 1]
