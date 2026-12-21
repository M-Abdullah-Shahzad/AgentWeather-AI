"""The one transformation path shared by backfill and hourly ingestion.

raw rows (per source, per hour) → fuse (fixed source priority) → impute → build_features
→ split into `weather_features` rows and `weather_targets` rows.

Backfill and the hourly run differ only in which hours they pass in and which rows
they keep. Because imputation and feature engineering are causal and the hourly
window (WINDOW_HOURS) covers every lookback, both produce identical features for
the same hour (see tests/test_pipelines.py).
"""

from datetime import date, timedelta

import pandas as pd

from agentweather.config import FORECAST_HORIZON_HOURS
from agentweather.feature_store.schemas import (
    RAW_OBSERVATIONS,
    TARGET_COLS,
    WEATHER_FEATURES,
    WEATHER_TARGETS,
    null_out_of_range,
)
from agentweather.features.engineering import build_features
from agentweather.features.fusion import fuse, normalise_source
from agentweather.features.imputation import IMPUTE_COLS, impute
from agentweather.features.schema import POLLUTANT_COLS, QUALITY_COLS, TS, WEATHER_COLS
from agentweather.ingestion.collect import Collection

# Raw window an hourly run rebuilds features from. 7 days covers the 24 h lags and
# rolling windows and the "same hour yesterday" imputation chains with margin.
WINDOW_HOURS = 168
HOUR = pd.Timedelta(1, unit="h")
HORIZON = pd.Timedelta(FORECAST_HORIZON_HOURS, unit="h")
# The hourly run at hour H writes the feature row for H - 1: the newest hour whose
# observations are complete. Providers stamp readings with their own measurement
# time, so at H the current hour is often not observed yet, while backfill rows
# always have it; writing H - 1 keeps live rows built from the same kind of data.
FEATURE_LAG = HOUR

# Highest priority first. The sources the training history is built from come first, so a
# live hour looks like the hours the models learned from; current readings from the other
# sources fill what those lack. Live and historical sources never disagree on order, so a
# window mixing backfilled and live hours fuses exactly as each would on its own.
SOURCE_PRIORITY = [
    "openmeteo_weather",
    "owm_air_history",
    "owm_weather",
    "owm_air",
    "owm_uv",
    "openmeteo_uv",
    "openmeteo_air",
    "aqicn",
]

RAW_VALUE_COLS = WEATHER_COLS + POLLUTANT_COLS + ["aqi_aqicn"]


def hours(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h", tz="UTC", name=TS)


def raw_rows(
    collection: Collection, run_id: str, ingested_at: pd.Timestamp
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Collected frames as `raw_observations` rows: one row per (source, hour),
    out-of-range values nulled. Returns the rows and the nulled count per column."""
    frames = []
    for name, df in collection.raw.items():
        norm = normalise_source(df.drop(columns=["source"], errors="ignore"))
        norm = norm.reindex(columns=[TS, *RAW_VALUE_COLS])
        norm.insert(0, "source", name)
        frames.append(norm)
    if not frames:
        return pd.DataFrame(columns=RAW_OBSERVATIONS.column_names), {}
    raw = pd.concat(frames, ignore_index=True)
    raw, nulled = null_out_of_range(raw)
    raw["run_id"] = run_id
    raw["ingested_at"] = ingested_at
    return raw[RAW_OBSERVATIONS.column_names], nulled


def merge_raw(*frames: pd.DataFrame) -> pd.DataFrame:
    """Union of raw frames; for the same (source, ts) the later frame wins."""
    parts = [f for f in frames if f is not None and not f.empty]
    if not parts:
        return pd.DataFrame(columns=RAW_OBSERVATIONS.column_names)
    out = pd.concat(parts, ignore_index=True)
    out[TS] = pd.to_datetime(out[TS], utc=True)
    return out.drop_duplicates(["source", TS], keep="last").reset_index(drop=True)


def _priority(source: str) -> tuple[int, str]:
    rank = SOURCE_PRIORITY.index(source) if source in SOURCE_PRIORITY else len(SOURCE_PRIORITY)
    return rank, source


def fuse_raw(raw: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for source in sorted(raw["source"].dropna().unique(), key=_priority):
        part = raw[raw["source"] == source]
        frames.append(part[[TS, *RAW_VALUE_COLS]].astype({c: "float64" for c in RAW_VALUE_COLS}))
    return fuse(frames)


def build(raw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Features and targets for every hour in [start, end] from the raw rows given.

    Hours with no raw row at all still get a row (imputed from the past where the
    rules allow), so a full outage at the newest hour still produces features.
    """
    if not raw.empty:
        t = pd.to_datetime(raw[TS], utc=True)
        raw = raw.assign(**{TS: t})[(t >= start) & (t <= end)]
    fused = fuse_raw(raw) if not raw.empty else fuse([])
    frame = pd.DataFrame({TS: hours(start, end)}).merge(fused, on=TS, how="left")
    # With no raw rows at all (empty store and a full outage) the merged columns are
    # untyped; values are always numeric.
    value_cols = [c for c in frame.columns if c != TS]
    frame[value_cols] = frame[value_cols].astype("float64")
    return build_features(impute(frame))


def window_quality(
    built_hours: pd.DatetimeIndex, present: set, delayed: set, window: int = WINDOW_HOURS
) -> pd.DataFrame:
    """Per hour t: how many of the `window` hours ending at t had no raw row, and how
    many of those are delayed (written but not yet readable) rather than missing."""
    idx = pd.DatetimeIndex(built_hours)
    absent = pd.Series([h not in present for h in idx], index=idx, dtype="int64")
    late = pd.Series([h in delayed for h in idx], index=idx, dtype="int64")
    missing = absent.rolling(window, min_periods=1).sum().astype("int64")
    delayed_n = late.rolling(window, min_periods=1).sum().astype("int64")
    # Hours before the first built hour are outside what we hold: count them as absent
    before = pd.Series(range(len(idx)), index=idx)
    missing = missing + (window - 1 - before).clip(lower=0)
    return pd.DataFrame(
        {
            TS: idx,
            "window_hours": window,
            "window_missing_hours": missing.to_numpy(),
            "window_delayed_hours": delayed_n.to_numpy(),
            "window_complete": (delayed_n == 0).to_numpy(),
        }
    )


def feature_rows(
    built: pd.DataFrame, quality: pd.DataFrame, run_mode: str, computed_at: pd.Timestamp
) -> pd.DataFrame:
    base = [c for c in WEATHER_FEATURES.column_names if c not in QUALITY_COLS]
    out = built[base].merge(quality, on=TS, how="left")
    out["run_mode"] = run_mode
    out["computed_at"] = computed_at
    return out[WEATHER_FEATURES.column_names]


def _bits(columns: list[str]) -> int:
    return sum(1 << IMPUTE_COLS.index(c) for c in columns)


# Observed columns each label is computed from. A label is blanked when any of them
# was imputed at the label hour: an imputed label (e.g. a carried-forward value) would
# equal the lag features and reward persistence.
TARGET_INPUT_BITS = {
    "target_aqi": _bits(POLLUTANT_COLS),
    "target_temperature_c": _bits(["temperature_c"]),
    "target_precip_mm": _bits(["precip_mm"]),
    "target_rain_probability": _bits(["precip_mm"]),
    "target_humidity_pct": _bits(["humidity_pct"]),
    "target_uv_index": _bits(["uv_index"]),
    "target_wind_speed_ms": _bits(["wind_speed_ms"]),
    "target_wind_dir_sin": _bits(["wind_dir_deg"]),
    "target_wind_dir_cos": _bits(["wind_dir_deg"]),
}
assert set(TARGET_INPUT_BITS) == set(TARGET_COLS)


def target_rows(built: pd.DataFrame, computed_at: pd.Timestamp) -> pd.DataFrame:
    """Rows whose label hour (ts + 24 h) is inside `built`. Each label is kept only
    if every observation it depends on was actually observed at the label hour."""
    built = built.sort_values(TS).reset_index(drop=True)
    out = built[[TS, *TARGET_COLS]].copy()
    out["target_ts"] = out[TS] + HORIZON
    out["target_imputed_flags"] = built["imputed_flags"].shift(-FORECAST_HORIZON_HOURS)
    out = out[out["target_ts"] <= built[TS].max()].copy()
    flags = out["target_imputed_flags"].astype("int64")
    out["target_imputed_flags"] = flags
    for col, bits in TARGET_INPUT_BITS.items():
        out.loc[(flags & bits) != 0, col] = float("nan")
    out["computed_at"] = computed_at
    return out[WEATHER_TARGETS.column_names]


def status_ok(status: str) -> bool:
    """Source status → True for ok, False for an error; skipped/empty count as ok."""
    return not status.startswith("error")


def date_chunks(start: date, end: date, days: int) -> list[tuple[date, date]]:
    """Consecutive inclusive [start, end] date ranges of at most `days` days."""
    if end < start:
        return []
    chunks, cur = [], start
    while cur <= end:
        last = min(cur + timedelta(days=days - 1), end)
        chunks.append((cur, last))
        cur = last + timedelta(days=1)
    return chunks
