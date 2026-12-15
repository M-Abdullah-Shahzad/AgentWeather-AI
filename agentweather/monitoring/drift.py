"""Statistical data and forecast-performance drift checks."""

from dataclasses import asdict, dataclass
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from agentweather.config import Settings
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


# Data drift compares the live week with the same season in the training data. Hourly
# weather is autocorrelated, so even an ordinary week has a high PSI against its season;
# the threshold is therefore what ordinary weeks of that season reach.
LIVE_DAYS = 7
SEASON_HALF_WIDTH_DAYS = 45
NORMAL_WEEK_QUANTILE = 0.95
MIN_LIVE_ROWS = 48
MIN_REFERENCE_WEEKS = 8


def _same_season(index: pd.DatetimeIndex, now: pd.Timestamp) -> np.ndarray:
    distance = np.abs(index.dayofyear.to_numpy() - now.dayofyear)
    return np.minimum(distance, 365 - distance) <= SEASON_HALF_WIDTH_DAYS


def seasonal_data_drift(
    features: pd.DataFrame,
    columns: list[str],
    now: pd.Timestamp,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    psi_floor: float = 0.2,
) -> tuple[list[DriftResult], list[str]]:
    """Drift of the last 7 days per column, plus notes on columns that can't be judged.

    `features` is indexed by UTC hour. The threshold per column is the larger of
    `psi_floor` and the 95th percentile of the PSI of past weeks in the same season."""
    week = pd.Timedelta(LIVE_DAYS, unit="D")
    live = features[(features.index > now - week) & (features.index <= now)]
    last_reference = min(train_end, now - week)
    reference = features[(features.index >= train_start) & (features.index <= last_reference)]
    reference = reference[_same_season(reference.index, now)]
    results, skipped = [], []
    for column in columns:
        cur, ref = live[column].dropna(), reference[column].dropna()
        weeks = [
            block
            for _, block in ref.groupby(ref.index.floor(f"{LIVE_DAYS}D"))
            if len(block) >= LIVE_DAYS * 12
        ]
        if len(cur) < MIN_LIVE_ROWS or len(weeks) < MIN_REFERENCE_WEEKS:
            skipped.append(column)
            continue
        normal = np.quantile(
            [population_stability_index(ref, block) for block in weeks], NORMAL_WEEK_QUANTILE
        )
        results.append(compare_data(column, ref, cur, max(psi_floor, float(normal))))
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


def monitor_features(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    settings: Settings,
    store: FeatureStore | None = None,
    observed_at=None,
) -> list[DriftResult]:
    results = []
    for column in reference.columns.intersection(current.columns):
        if not pd.api.types.is_numeric_dtype(reference[column]):
            continue
        results.append(
            compare_data(
                column,
                reference[column],
                current[column],
                psi_threshold=settings.data_drift_psi_threshold,
            )
        )
    if store is not None:
        record_drift(store, results, observed_at)
    return results


def serialize_result(result: DriftResult) -> dict:
    return asdict(result)
