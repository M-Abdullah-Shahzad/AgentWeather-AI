"""Statistical data and forecast-performance drift checks."""

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from agentweather.feature_store.schemas import DRIFT_LOG
from agentweather.feature_store.store import FeatureStore


@dataclass(frozen=True)
class DriftResult:
    metric: str
    drift_type: str
    score: float
    threshold: float
    drifted: bool
    detail: dict[str, float]


def _finite(values: pd.Series | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype="float64").ravel()
    array = array[np.isfinite(array)]
    if len(array) < 2:
        raise ValueError(f"{name} needs at least two finite observations")
    return array


def population_stability_index(
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    bins: int = 10,
) -> float:
    """PSI using reference quantile bins; handles constant reference values."""
    ref = _finite(reference, "reference")
    cur = _finite(current, "current")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        center = edges[0]
        edges = np.array([-np.inf, center, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(ref, bins=edges)[0].astype("float64") / len(ref)
    observed = np.histogram(cur, bins=edges)[0].astype("float64") / len(cur)
    epsilon = 1e-6
    expected = np.clip(expected, epsilon, None)
    observed = np.clip(observed, epsilon, None)
    expected /= expected.sum()
    observed /= observed.sum()
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def compare_data(
    metric: str,
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    psi_threshold: float = 0.2,
) -> DriftResult:
    """PSI decides. The KS p-value is reported only: with thousands of reference rows it
    falls below 0.05 for differences far too small to matter."""
    ref, cur = _finite(reference, "reference"), _finite(current, "current")
    psi = population_stability_index(ref, cur)
    ks = ks_2samp(ref, cur)
    return DriftResult(
        metric=metric,
        drift_type="data",
        score=psi,
        threshold=psi_threshold,
        drifted=psi >= psi_threshold,
        detail={"psi": psi, "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue)},
    )


# Data drift compares the live week with ordinary weeks of the same season. Each signal is
# judged on two things: its weekly average, after removing the usual daily cycle and the
# season's trend, and its weekly spread (a stuck sensor has none). Both are counted in
# standard deviations of past weeks, so a signal that varies a lot needs a larger change.
# The limits come from scripts/evaluate_drift.py (docs/evaluation/drift.md).
LIVE_DAYS = 7
SEASON_HALF_WIDTH_DAYS = 45
MIN_LIVE_ROWS = 48
MIN_WEEK_ROWS = LIVE_DAYS * 12
MIN_REFERENCE_WEEKS = 8
SPREAD_WEIGHT = 0.7  # the spread varies more from week to week than the average
MIN_SPREAD_SD = 0.1  # of the logarithm: spreads within about 10 % are always ordinary
SKEWED = frozenset({"aqi", "pm2_5", "precip_mm"})  # many low values, a few very high


def _season_day(index: pd.DatetimeIndex, now: pd.Timestamp) -> np.ndarray:
    """Days between each hour's date and today's date, ignoring the year (-182 to 182)."""
    return (index.dayofyear.to_numpy() - now.dayofyear + 182) % 365 - 182


def _seasonal_terms(index: pd.DatetimeIndex, now: pd.Timestamp) -> np.ndarray:
    day = _season_day(index, now) / SEASON_HALF_WIDTH_DAYS
    hour = 2 * np.pi * index.hour.to_numpy() / 24
    return np.column_stack(
        [np.ones(len(index)), day, day**2]
        + [f(k * hour) for k in (1, 2) for f in (np.sin, np.cos)]
    )


def _weekly(values: pd.Series, statistic: str) -> pd.Series:
    weeks = values.groupby(values.index.floor(f"{LIVE_DAYS}D"))
    return weeks.agg(statistic)[weeks.size() >= MIN_WEEK_ROWS]


def _compare_week(
    column: str, reference: pd.Series, live: pd.Series, now: pd.Timestamp, threshold: float
) -> DriftResult | None:
    """The live week against past weeks, or None with too few of them."""
    if column in SKEWED:
        reference, live = np.log1p(reference.clip(lower=0)), np.log1p(live.clip(lower=0))
    terms = _seasonal_terms(reference.index, now)
    usual = np.linalg.lstsq(terms, reference.to_numpy(), rcond=None)[0]
    averages = _weekly(reference - terms @ usual, "mean")
    spreads = _weekly(reference, "std")
    if len(averages) < MIN_REFERENCE_WEEKS:
        return None
    average_sd = max(float(averages.std()), 1e-9)
    shift = float((live.to_numpy() - _seasonal_terms(live.index, now) @ usual).mean())
    small = 0.05 * float(spreads.median()) + 1e-6  # keeps the logarithm of zero finite
    logs = np.log(spreads + small)
    spread = float(np.log(live.std() + small) - logs.median())
    average_score = abs(shift) / average_sd
    spread_score = abs(spread) / max(float(logs.std()), MIN_SPREAD_SD)
    score = max(average_score, SPREAD_WEIGHT * spread_score)
    return DriftResult(
        metric=column,
        drift_type="data",
        score=score,
        threshold=threshold,
        drifted=score >= threshold,
        detail={
            "average_score": average_score,
            "spread_score": spread_score,
            "reference_weeks": float(len(averages)),
        },
    )


def seasonal_data_drift(
    features: pd.DataFrame,
    columns: list[str],
    now: pd.Timestamp,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    threshold: float = 2.5,
) -> tuple[list[DriftResult], list[str]]:
    """Drift of the last 7 days per column, plus notes on columns that can't be judged.

    `features` is indexed by UTC hour."""
    week = pd.Timedelta(LIVE_DAYS, unit="D")
    live = features[(features.index > now - week) & (features.index <= now)]
    last_reference = min(train_end, now - week)
    reference = features[(features.index >= train_start) & (features.index <= last_reference)]
    near = np.abs(_season_day(reference.index, now)) <= SEASON_HALF_WIDTH_DAYS
    reference = reference[near]
    results, skipped = [], []
    for column in columns:
        cur, ref = live[column].dropna(), reference[column].dropna()
        enough = len(cur) >= MIN_LIVE_ROWS and len(ref) >= MIN_REFERENCE_WEEKS * MIN_WEEK_ROWS
        result = _compare_week(column, ref, cur, now, threshold) if enough else None
        if result is None:
            skipped.append(column)
        else:
            results.append(result)
    notes = (
        [f"insufficient history for data drift comparison: {', '.join(skipped)}"]
        if skipped
        else []
    )
    return results, notes


def compare_model_error(
    metric: str,
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
    validation_rmse: float,
    ratio_threshold: float = 1.5,
) -> DriftResult:
    actual_values = np.asarray(actual, dtype="float64").ravel()
    predicted_values = np.asarray(predicted, dtype="float64").ravel()
    if len(actual_values) != len(predicted_values):
        raise ValueError("actual and predicted must have the same number of observations")
    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    y = _finite(actual_values[valid], "actual")
    pred = _finite(predicted_values[valid], "predicted")
    if len(y) != len(pred):
        raise ValueError("actual and predicted must have the same number of observations")
    if not np.isfinite(validation_rmse) or validation_rmse <= 0:
        raise ValueError("validation_rmse must be finite and positive")
    rmse = float(np.sqrt(np.mean(np.square(y - pred))))
    ratio = rmse / validation_rmse
    return DriftResult(
        metric=metric,
        drift_type="model",
        score=ratio,
        threshold=ratio_threshold,
        drifted=ratio >= ratio_threshold,
        detail={"recent_rmse": rmse, "validation_rmse": float(validation_rmse)},
    )


def record_drift(
    store: FeatureStore,
    results: list[DriftResult],
    observed_at=None,
    actions: dict[tuple[str, str], str] | None = None,
) -> int:
    """Persist only threshold-crossing events; never turn a failed check into no drift."""
    events = [result for result in results if result.drifted]
    if not events:
        return 0
    now = pd.Timestamp.now(tz="UTC") if observed_at is None else pd.Timestamp(observed_at)
    now = (now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")).floor("h")
    rows = pd.DataFrame(
        [
            {
                # Deterministic, so a re-run of the same hour replaces its events
                "event_id": str(
                    uuid5(
                        NAMESPACE_URL, f"{now.isoformat()}:{result.drift_type}:{result.metric}"
                    )
                ),
                "observed_at": now,
                "metric": result.metric,
                "drift_type": result.drift_type,
                "score": result.score,
                "threshold": result.threshold,
                "action_taken": (
                    actions.get((result.metric, result.drift_type))
                    if actions is not None
                    else None
                )
                or ("retraining_requested" if result.drift_type == "model" else "logged"),
            }
            for result in events
        ]
    )
    return store.insert(DRIFT_LOG, rows)
