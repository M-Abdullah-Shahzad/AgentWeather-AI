"""US EPA AQI computed from pollutant concentrations (µg/m³).

Uses the 2024 EPA breakpoints. Hourly concentrations stand in for the official
averaging periods (24 h PM, 8 h O3/CO), which is the usual approach for hourly
forecasting systems. Gas concentrations are converted from µg/m³ to ppb/ppm at 25 °C.
"""

import math

import numpy as np
import pandas as pd

# (C_low, C_high, I_low, I_high)
_PM25 = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]
_PM10 = [
    (0, 54, 0, 50),
    (55, 154, 51, 100),
    (155, 254, 101, 150),
    (255, 354, 151, 200),
    (355, 424, 201, 300),
    (425, 604, 301, 500),
]
# O3 in ppm: 8-hour table up to 0.200, 1-hour table above it
_O3 = [
    (0.000, 0.054, 0, 50),
    (0.055, 0.070, 51, 100),
    (0.071, 0.085, 101, 150),
    (0.086, 0.105, 151, 200),
    (0.106, 0.200, 201, 300),
    (0.201, 0.404, 201, 300),
    (0.405, 0.604, 301, 500),
]
_NO2 = [
    (0, 53, 0, 50),
    (54, 100, 51, 100),
    (101, 360, 101, 150),
    (361, 649, 151, 200),
    (650, 1249, 201, 300),
    (1250, 2049, 301, 500),
]
_SO2 = [
    (0, 35, 0, 50),
    (36, 75, 51, 100),
    (76, 185, 101, 150),
    (186, 304, 151, 200),
    (305, 604, 201, 300),
    (605, 1004, 301, 500),
]
_CO = [
    (0.0, 4.4, 0, 50),
    (4.5, 9.4, 51, 100),
    (9.5, 12.4, 101, 150),
    (12.5, 15.4, 151, 200),
    (15.5, 30.4, 201, 300),
    (30.5, 50.4, 301, 500),
]

# Molar volume at 25 °C / molecular weight → ppb per µg/m³
_MOLAR_VOLUME = 24.45
_MW = {"o3": 48.00, "no2": 46.01, "so2": 64.07, "co": 28.01}


def _ugm3_to_ppb(value: float, gas: str) -> float:
    return value * _MOLAR_VOLUME / _MW[gas]


def _sub_index(conc: float | None, table: list, decimals: int) -> float | None:
    if conc is None or (isinstance(conc, float) and math.isnan(conc)) or conc < 0:
        return None
    factor = 10**decimals
    c = math.floor(conc * factor) / factor  # EPA truncation
    for c_lo, c_hi, i_lo, i_hi in table:
        if c <= c_hi:
            c_lo_eff = min(c_lo, c)
            return (i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo_eff) + i_lo
    return 500.0  # beyond the scale


def sub_indices(pm2_5=None, pm10=None, o3=None, no2=None, so2=None, co=None) -> dict:
    """Per-pollutant AQI. Inputs are µg/m³."""
    return {
        "pm2_5": _sub_index(pm2_5, _PM25, 1),
        "pm10": _sub_index(pm10, _PM10, 0),
        "o3": _sub_index(None if o3 is None else _ugm3_to_ppb(o3, "o3") / 1000, _O3, 3),
        "no2": _sub_index(None if no2 is None else _ugm3_to_ppb(no2, "no2"), _NO2, 0),
        "so2": _sub_index(None if so2 is None else _ugm3_to_ppb(so2, "so2"), _SO2, 0),
        "co": _sub_index(None if co is None else _ugm3_to_ppb(co, "co") / 1000, _CO, 1),
    }


def compute_aqi(**concentrations) -> float | None:
    """Overall AQI = the highest pollutant sub-index. None if no pollutant is available."""
    values = [v for v in sub_indices(**concentrations).values() if v is not None]
    return round(max(values)) if values else None


def aqi_series(df: pd.DataFrame) -> pd.Series:
    """Row-wise AQI for a frame with pollutant columns."""
    cols = ["pm2_5", "pm10", "o3", "no2", "so2", "co"]
    present = [c for c in cols if c in df.columns]

    def _row(row) -> float:
        kwargs = {c: (None if pd.isna(row[c]) else float(row[c])) for c in present}
        aqi = compute_aqi(**kwargs)
        return np.nan if aqi is None else float(aqi)

    return df.apply(_row, axis=1) if len(df) else pd.Series(dtype=float)
