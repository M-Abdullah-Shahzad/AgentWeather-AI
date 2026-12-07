"""Missing-value imputation for API downtime and sensor gaps.

Strategy (applied per column on a complete hourly index)
---------------------------------------------------------
1. Gaps of up to SHORT_GAP hours: time-based linear interpolation.
2. Gaps of up to LONG_GAP hours: the value from 24 h earlier (daily seasonality).
3. Longer gaps stay missing. Those rows are dropped before training.

Wind direction is interpolated through its sin/cos components so that the gap
between 350° and 10° is filled through 0°, not through 180°.
`imputed_flags` is a bitmask: bit i is set when column IMPUTE_COLS[i] was filled.
"""

import numpy as np
import pandas as pd

from agentweather.features.schema import POLLUTANT_COLS, TS, WEATHER_COLS

SHORT_GAP = 3
LONG_GAP = 24

# aqi_aqicn is deliberately left sparse; aqi_calc / aqi are recomputed after imputation.
IMPUTE_COLS = WEATHER_COLS + POLLUTANT_COLS


def _gap_lengths(isna: pd.Series) -> pd.Series:
    """For each missing value, the length of the gap it belongs to (0 when present)."""
    run_id = (isna != isna.shift()).cumsum()
    lengths = isna.groupby(run_id).transform("sum")
    return lengths.where(isna, 0)


def _impute_series(s: pd.Series) -> pd.Series:
    isna = s.isna()
    if not isna.any():
        return s
    gaps = _gap_lengths(isna)

    out = s.copy()
    interp = s.interpolate(method="time", limit_area="inside")
    short = isna & (gaps <= SHORT_GAP)
    out[short] = interp[short]

    medium = out.isna() & (gaps <= LONG_GAP)
    if medium.any():
        # Fill in time order so a filled value can seed the next day's gap.
        for ts in out.index[medium]:
            prev = ts - pd.Timedelta(hours=24)
            if prev in out.index and not pd.isna(out.at[prev]):
                out.at[ts] = out.at[prev]
    return out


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
    missing_before = {c: frame[c].isna().to_numpy() for c in IMPUTE_COLS if c in frame}

    # Wind direction through its vector components
    if "wind_dir_deg" in frame:
        rad = np.deg2rad(frame["wind_dir_deg"])
        sin_f = _impute_series(np.sin(rad))
        cos_f = _impute_series(np.cos(rad))
        frame["wind_dir_deg"] = (np.rad2deg(np.arctan2(sin_f, cos_f)) + 360) % 360

    for col in IMPUTE_COLS:
        if col in frame and col != "wind_dir_deg":
            frame[col] = _impute_series(frame[col])

    for bit, col in enumerate(IMPUTE_COLS):
        if col in missing_before:
            filled = missing_before[col] & frame[col].notna().to_numpy()
            flags |= filled.astype(np.int64) << bit

    frame["imputed_flags"] = flags
    return frame.reset_index()


def describe_flags(mask: int) -> list[str]:
    """Names of the columns that were imputed for a given bitmask."""
    return [col for bit, col in enumerate(IMPUTE_COLS) if mask >> bit & 1]
