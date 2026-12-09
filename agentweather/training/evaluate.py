"""Scoring forecasts per horizon, and rolling-origin (walk-forward) evaluation."""

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agentweather.training.dataset import HOUR, REPORT_HORIZONS, Period, label_grid
from agentweather.training.metrics import score
from agentweather.training.models.base import Forecaster
from agentweather.training.targets import Target


@dataclass
class Evaluation:
    model: str
    overall: dict[str, float]
    by_horizon: dict[int, dict[str, float]] = field(default_factory=dict)
    n_origins: int = 0

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "n_origins": self.n_origins,
            "overall": self.overall,
            "by_horizon": {str(h): m for h, m in self.by_horizon.items()},
        }


def scores(
    name: str, target: Target, pred: np.ndarray, labels: np.ndarray, horizons=REPORT_HORIZONS
) -> Evaluation:
    """pred, labels: (n_origins, 24, outputs)."""
    return Evaluation(
        model=name,
        overall=score(target, labels, pred),
        by_horizon={h: score(target, labels[:, h - 1], pred[:, h - 1]) for h in horizons},
        n_origins=len(pred),
    )


def evaluate(
    model: Forecaster, frame: pd.DataFrame, target: Target, origins: pd.DatetimeIndex
) -> tuple[Evaluation, np.ndarray, np.ndarray]:
    pred = model.predict(frame, origins)
    labels = label_grid(frame, origins, target)
    return scores(model.name, target, pred, labels), pred, labels


def walk_forward(
    template: Forecaster,
    frame: pd.DataFrame,
    target: Target,
    folds: list[Period],
    data_start: pd.Timestamp,
    step_h: int,
) -> tuple[Evaluation, list[Evaluation]]:
    """Refit on everything before each fold, then forecast the fold's origins.
    Returns the pooled evaluation and one per fold."""
    preds, labels, per_fold = [], [], []
    for fold in folds:
        history = Period("history", data_start, fold.start - HOUR)
        model = copy.deepcopy(template).fit(frame, target, history)
        origins = fold.origins(frame, step_h)
        pred, lab = model.predict(frame, origins), label_grid(frame, origins, target)
        preds.append(pred)
        labels.append(lab)
        per_fold.append(scores(fold.name, target, pred, lab, horizons=()))
    pooled = scores(template.name, target, np.concatenate(preds), np.concatenate(labels))
    return pooled, per_fold
