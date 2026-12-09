"""Scikit-learn models on the stacked (origin, horizon) table.

One estimator per target output covers all 24 horizons: the horizon and the
forecast hour's time of day are inputs, so the model learns how far ahead it is
forecasting. Rain probability uses the classifier counterpart of each family.

Regression outputs are learned as the change from a reference known at the origin:
the value 24 h before the forecast hour (else the origin's value). Trees cannot
extrapolate beyond the levels seen in training (a warmer winter, an unusually
polluted week); forecasting the change keeps them anchored to current conditions.

Feature selection runs on the training rows only: constant columns are dropped,
and of any pair correlated above `max_corr` the later column is dropped (lags and
rolling means of slow signals are near-duplicates).
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.training.dataset import HORIZON_FEATURES, MAX_HORIZON, stack
from agentweather.training.models.base import Forecaster

SEED = 42


def select_columns(X: np.ndarray, columns: list[str], max_corr: float = 0.98) -> list[int]:
    """Indices of columns to keep, decided on training rows only. Horizon features
    (the trailing HORIZON_FEATURES columns) are always kept."""
    sample = X[np.random.default_rng(SEED).permutation(len(X))[:20000]]
    keep: list[int] = []
    n_feat = X.shape[1] - len(HORIZON_FEATURES)
    std = sample.std(axis=0)
    candidates = [i for i in range(n_feat) if std[i] > 1e-12]
    if candidates:
        corr = np.abs(np.corrcoef(sample[:, candidates], rowvar=False))
        for a, i in enumerate(candidates):
            if all(corr[a, candidates.index(j)] <= max_corr for j in keep):
                keep.append(i)
    return keep + list(range(n_feat, X.shape[1]))


def _ridge(kind: str, alpha: float) -> BaseEstimator:
    # Linear models need complete inputs: medians learned on the training rows fill the
    # few gaps (e.g. "same hour yesterday" before the first day of history).
    pre = (SimpleImputer(strategy="median"), StandardScaler())
    if kind == "probability":
        return make_pipeline(*pre, LogisticRegression(C=1 / alpha, max_iter=2000))
    return make_pipeline(*pre, Ridge(alpha=alpha))


def _gradient_boosting(
    kind: str, learning_rate: float, max_leaf_nodes: int, max_iter: int
) -> BaseEstimator:
    cls = HistGradientBoostingClassifier if kind == "probability" else HistGradientBoostingRegressor
    return cls(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=SEED,
    )


def _random_forest(
    kind: str, min_samples_leaf: int, max_depth: int | None, n_estimators: int
) -> BaseEstimator:
    cls = RandomForestClassifier if kind == "probability" else RandomForestRegressor
    return cls(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        max_features=0.33,
        max_samples=0.3,
        n_jobs=-1,
        random_state=SEED,
    )


# Factories are partials of module-level functions so fitted models can be pickled.
def ridge(alpha: float = 1.0) -> Callable[[str], BaseEstimator]:
    return partial(_ridge, alpha=alpha)


def gradient_boosting(
    learning_rate: float = 0.1, max_leaf_nodes: int = 31, max_iter: int = 300
) -> Callable[[str], BaseEstimator]:
    return partial(
        _gradient_boosting,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=max_iter,
    )


def random_forest(
    min_samples_leaf: int = 5, max_depth: int | None = None, n_estimators: int = 100
) -> Callable[[str], BaseEstimator]:
    return partial(
        _random_forest,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        n_estimators=n_estimators,
    )


class TabularForecaster(Forecaster):
    family = "machine_learning"

    def __init__(
        self,
        name: str,
        make: Callable[[str], BaseEstimator],
        params: dict[str, Any],
        horizons_per_origin: int = 2,
        max_corr: float = 0.98,
    ) -> None:
        super().__init__()
        self.name, self.make, self._params = name, make, params
        self.horizons_per_origin, self.max_corr = horizons_per_origin, max_corr
        self.estimators: list[BaseEstimator] = []
        self.keep: list[int] = []
        self.columns: list[str] = []

    def fit(self, frame, target, period):
        self.target = target
        self.residual = target.kind != "probability"
        data = stack(
            frame,
            period.origins(frame),
            target,
            self.horizons_per_origin,
            seed=SEED,
            reference_cols=list(target.columns),
        )
        if len(data.y) < 50:
            raise ValueError(f"{self.name}: only {len(data.y)} training rows for {target.name}")
        self.keep = select_columns(data.X, data.columns, self.max_corr)
        self.columns = [data.columns[i] for i in self.keep]
        X = data.X[:, self.keep]
        self.estimators = []
        for k in range(target.outputs):
            est = clone(self.make(target.kind))
            y = data.y[:, k]
            if self.residual:
                y = y - data.reference[:, k]
            est.fit(X, (y >= 0.5).astype(int) if target.kind == "probability" else y)
            self.estimators.append(est)
        self.n_train_rows = len(X)
        return self

    def _predict(self, frame, origins):
        data = stack(frame, origins, None, reference_cols=list(self.target.columns))
        X = data.X[:, self.keep]
        outs = []
        for k, est in enumerate(self.estimators):
            if self.target.kind == "probability":
                outs.append(est.predict_proba(X)[:, 1])
            else:
                outs.append(est.predict(X) + data.reference[:, k])
        return np.stack(outs, axis=-1).reshape(len(origins), MAX_HORIZON, self.target.outputs)

    def params(self):
        return {**self._params, "n_features": len(self.keep), "residual": self.residual}


def candidates(fast: bool = False) -> dict[str, list[TabularForecaster]]:
    """Hyper-parameter grids per family (tuned on the validation period)."""
    if fast:
        return {
            "ridge": [TabularForecaster("ridge", ridge(1.0), {"alpha": 1.0})],
            "gradient_boosting": [
                TabularForecaster(
                    "gradient_boosting", gradient_boosting(max_iter=50), {"max_iter": 50}
                )
            ],
            "random_forest": [
                TabularForecaster(
                    "random_forest", random_forest(n_estimators=20), {"n_estimators": 20}
                )
            ],
        }
    return {
        # Run 1 picked alpha = 1000 (the grid's edge) for 7 of 8 targets: grid widened.
        "ridge": [TabularForecaster("ridge", ridge(a), {"alpha": a}) for a in (1.0, 100.0, 1e4)],
        "gradient_boosting": [
            TabularForecaster(
                "gradient_boosting",
                gradient_boosting(lr, leaves),
                {"learning_rate": lr, "max_leaf_nodes": leaves},
            )
            for lr, leaves in ((0.1, 15), (0.05, 63))
        ],
        "random_forest": [
            TabularForecaster(
                "random_forest",
                random_forest(leaf, depth, n_estimators=60),
                {"min_samples_leaf": leaf, "max_depth": depth, "n_estimators": 60},
            )
            for leaf, depth in ((5, None), (20, 16))
        ],
    }
