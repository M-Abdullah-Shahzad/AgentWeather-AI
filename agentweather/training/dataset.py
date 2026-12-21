"""Supervised datasets for multi-horizon forecasting, with leakage-safe splits.

Every model forecasts h = 1..24 hours ahead from an origin hour t, using only what
is known at t: the `weather_features` row for t (all features are causal: lags,
rolling windows and imputation look backwards only) and, for sequence models, the
rows before it.

Splits are chronological with an embargo: an origin belongs to a period only if all
its labels (t + 1 .. t + 24 h) fall inside that period, so no training label lies
in the validation or test period.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from agentweather.feature_store.schemas import WEATHER_FV
from agentweather.features.engineering import BASE_COLS
from agentweather.features.schema import TS
from agentweather.training.targets import Target

MAX_HORIZON = 24
HORIZONS = np.arange(1, MAX_HORIZON + 1)
REPORT_HORIZONS = (1, 6, 12, 24)
FEATURES = list(WEATHER_FV.features)
# Signals whose value 24 h before the forecast hour (t + h - 24 <= t, so known at the
# origin) is given to the tabular models: "same hour yesterday" per horizon.
SEASONAL_SOURCES = [*BASE_COLS, "wind_dir_sin", "wind_dir_cos", "is_raining"]
HORIZON_FEATURES = [
    "horizon_h",
    "target_hour_sin",
    "target_hour_cos",
    *[f"{c}_same_hour_yesterday" for c in SEASONAL_SOURCES],
]
HOUR = pd.Timedelta(1, unit="h")


def prepare(features: pd.DataFrame) -> pd.DataFrame:
    """`weather_features` rows as a contiguous hourly frame indexed by UTC time.
    Hours without a row are added empty and marked incomplete."""
    if features.empty:
        raise ValueError("no feature rows to train on")
    df = features.copy()
    df[TS] = pd.to_datetime(df[TS], utc=True)
    df = df.drop_duplicates(TS, keep="last").set_index(TS).sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name=TS)
    df = df.reindex(full)
    df["window_complete"] = df["window_complete"].astype("boolean").fillna(False).astype(bool)
    df["imputed_flags"] = df["imputed_flags"].fillna(-1).astype("int64")  # -1: no row at all
    return df


def label_matrix(frame: pd.DataFrame, target: Target, h: int) -> np.ndarray:
    """Labels for horizon h for every row: values at t + h, NaN where any input
    of the label was imputed (or the hour has no row). Shape (n, outputs)."""
    values = frame[list(target.columns)].shift(-h).to_numpy(dtype="float64")
    flags = frame["imputed_flags"].shift(-h).fillna(-1).astype("int64").to_numpy()
    bad = (flags < 0) | ((flags & target.input_bits) != 0)
    values[bad] = np.nan
    return values


def usable(frame: pd.DataFrame) -> pd.Series:
    """Origins fit to forecast from: complete window and every feature present."""
    return frame["window_complete"] & frame[FEATURES].notna().all(axis=1)


@dataclass(frozen=True)
class Period:
    name: str
    start: pd.Timestamp  # first label hour allowed
    end: pd.Timestamp  # last label hour allowed

    def origins(self, frame: pd.DataFrame, step_h: int = 1) -> pd.DatetimeIndex:
        """Usable origins whose 24 labels all fall inside [start, end]."""
        lo, hi = self.start - HOUR, self.end - MAX_HORIZON * HOUR
        idx = frame.index[(frame.index >= lo) & (frame.index <= hi) & usable(frame).to_numpy()]
        if step_h > 1:
            idx = idx[((idx - idx[0]) // HOUR) % step_h == 0] if len(idx) else idx
        return idx


def chronological_split(
    frame: pd.DataFrame, val_days: int, test_days: int
) -> tuple[Period, Period, Period]:
    """train | validation | test, in time order. Each period's origins only see
    labels inside it, so an origin within 24 h of a boundary is dropped (embargo)."""
    end = frame.index.max()
    test_start = end - pd.Timedelta(test_days, unit="D") + HOUR
    val_start = test_start - pd.Timedelta(val_days, unit="D")
    if val_start - frame.index.min() < pd.Timedelta(30, unit="D"):
        raise ValueError("not enough history: need 30 days of training data")
    return (
        Period("train", frame.index.min(), val_start - HOUR),
        Period("validation", val_start, test_start - HOUR),
        Period("test", test_start, end),
    )


def test_period(frame: pd.DataFrame, test_days: int) -> Period:
    """The final `test_days` days: held out from every choice, reported only."""
    end = frame.index.max()
    start = end - pd.Timedelta(test_days, unit="D") + HOUR
    if start - frame.index.min() < pd.Timedelta(60, unit="D"):
        raise ValueError("not enough history: need 60 days before the test period")
    return Period("test", start, end)


def validation_folds(
    frame: pd.DataFrame, before: pd.Timestamp, folds: int, fold_days: int, spacing_days: int
) -> list[Period]:
    """`folds` periods of `fold_days`, spaced `spacing_days` apart, ending just before
    `before` and reaching back across the year, so model selection sees every season
    (a single recent window can be all monsoon, or all smog season). Oldest first;
    folds with under 30 days of history before them are dropped."""
    out = []
    for k in range(folds):
        end = before - HOUR - pd.Timedelta(k * spacing_days, unit="D")
        start = end - pd.Timedelta(fold_days, unit="D") + HOUR
        if start - frame.index.min() >= pd.Timedelta(30, unit="D"):
            out.append(Period(f"val{folds - k}", start, end))
    if not out:
        raise ValueError("not enough history for any validation fold")
    return out[::-1]


def walk_forward_folds(test: Period, folds: int) -> list[Period]:
    """Consecutive slices of the test period; each is predicted by a model refit on
    everything before it (rolling origin)."""
    span = (test.end - test.start + HOUR) / folds
    out = []
    for k in range(folds):
        start = test.start + span * k
        end = test.end if k == folds - 1 else test.start + span * (k + 1) - HOUR
        out.append(Period(f"fold{k + 1}", start.floor("h"), end.floor("h")))
    return out


def forecast_times(origins: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Forecast hours t + 1 .. t + 24 for each origin, flattened origin-major."""
    steps = (HORIZONS * 3600).astype("timedelta64[s]")
    flat = (origins.tz_convert("UTC").tz_localize(None).to_numpy()[:, None] + steps).ravel()
    return pd.DatetimeIndex(flat).tz_localize("UTC")


def horizon_features(origins: pd.DatetimeIndex, horizons: np.ndarray) -> np.ndarray:
    hour = (origins.hour.to_numpy() + horizons) % 24
    return np.column_stack(
        [horizons, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
    ).astype("float64")


@dataclass
class Stacked:
    """One row per (origin, horizon): origin features + horizon features → label."""

    X: np.ndarray
    y: np.ndarray  # (n, outputs)
    reference: np.ndarray  # (n, outputs): same hour yesterday, else the origin's value
    origins: pd.DatetimeIndex
    horizons: np.ndarray
    columns: list[str]


def stack(
    frame: pd.DataFrame,
    origins: pd.DatetimeIndex,
    target: Target | None,
    horizons_per_origin: int | None = None,
    seed: int = 0,
    reference_cols: list[str] | None = None,
) -> Stacked:
    """Rows for `origins` × horizons. With `horizons_per_origin`, a fixed-seed random
    subset of horizons per origin (training rows; keeps fits tractable). With no
    target, labels are left empty (inference)."""
    pos = frame.index.get_indexer(origins)
    if (pos < 0).any():
        raise KeyError("origins missing from the frame")
    if horizons_per_origin is None:
        rep = np.repeat(pos, MAX_HORIZON)
        hs = np.tile(HORIZONS, len(pos))
    else:
        rng = np.random.default_rng(seed)
        rep = np.repeat(pos, horizons_per_origin)
        hs = np.concatenate(
            [rng.choice(HORIZONS, horizons_per_origin, replace=False) for _ in pos]
        ) if len(pos) else np.array([], dtype=int)
    base = frame[FEATURES].to_numpy(dtype="float64")[rep]
    seasonal_pos = rep + hs - MAX_HORIZON  # t + h - 24 <= t
    seasonal = frame[SEASONAL_SOURCES].to_numpy(dtype="float64")[np.clip(seasonal_pos, 0, None)]
    seasonal[seasonal_pos < 0] = np.nan
    X = np.column_stack([base, horizon_features(frame.index[rep], hs), seasonal])
    reference = _reference(frame, reference_cols or [], rep, seasonal_pos)
    if target is None:
        y = np.full((len(rep), 1), np.nan)
    else:
        labels = np.stack([label_matrix(frame, target, int(h)) for h in HORIZONS])  # (24,n,o)
        y = labels[hs - 1, rep]
    keep = np.ones(len(rep), dtype=bool) if target is None else ~np.isnan(y).any(axis=1)
    return Stacked(
        X=X[keep],
        y=y[keep],
        reference=reference[keep],
        origins=frame.index[rep][keep],
        horizons=hs[keep],
        columns=FEATURES + HORIZON_FEATURES,
    )


def _reference(
    frame: pd.DataFrame, cols: list[str], rep: np.ndarray, seasonal_pos: np.ndarray
) -> np.ndarray:
    """Per row: each column's value 24 h before the forecast hour, falling back to the
    origin's value. Both are known at the origin."""
    if not cols:
        return np.empty((len(rep), 0))
    values = frame[cols].to_numpy(dtype="float64")
    ref = values[np.clip(seasonal_pos, 0, None)]
    ref[seasonal_pos < 0] = np.nan
    missing = np.isnan(ref)
    ref[missing] = values[rep][missing]
    return ref


def reference_grid(
    frame: pd.DataFrame, origins: pd.DatetimeIndex, cols: list[str]
) -> np.ndarray:
    """`_reference` for every origin and horizon: shape (n_origins, 24, len(cols))."""
    pos = frame.index.get_indexer(origins)
    rep = np.repeat(pos, MAX_HORIZON)
    seasonal_pos = rep + np.tile(HORIZONS, len(pos)) - MAX_HORIZON
    return _reference(frame, cols, rep, seasonal_pos).reshape(len(pos), MAX_HORIZON, len(cols))


def label_grid(frame: pd.DataFrame, origins: pd.DatetimeIndex, target: Target) -> np.ndarray:
    """Labels for every origin and horizon: shape (n_origins, 24, outputs)."""
    pos = frame.index.get_indexer(origins)
    labels = np.stack([label_matrix(frame, target, int(h)) for h in HORIZONS])  # (24,n,o)
    return np.transpose(labels[:, pos], (1, 0, 2))
