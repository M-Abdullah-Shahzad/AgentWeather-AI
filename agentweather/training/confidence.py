"""How far a forecast can be trusted, from the model's score on its walk-forward test.

high / medium / low per metric, plus the typical error per horizon in the metric's unit:

* regression: share of the variation explained (R²), at least 0.75 / 0.4;
* rain probability: ROC AUC, at least 0.9 / 0.75;
* wind direction: mean angle error, at most 20° / 45°;
* a model that failed the readiness gate is always low.
"""

from typing import Any

from agentweather.training.targets import Target

LEVELS = {  # kind: (metric, high limit, medium limit, higher is better)
    "regression": ("r2", 0.75, 0.4, True),
    "probability": ("roc_auc", 0.9, 0.75, True),
    "circular": ("angular_mae", 20.0, 45.0, False),
}
# A Brier score has no unit a reader can use, so probabilities carry no typical error
ERROR_METRIC = {"regression": "mae", "circular": "angular_mae"}


def confidence(target: Target, metadata: dict[str, Any]) -> str:
    """Confidence in a registered model's forecasts; `unknown` without a test score."""
    metric, high, medium, higher_is_better = LEVELS[target.kind]
    score = metadata.get("test", {}).get("overall", {}).get(metric)
    if score is None:
        return "unknown"
    if not metadata.get("production_ready", False):
        return "low"
    sign = 1 if higher_is_better else -1
    if sign * score >= sign * high:
        return "high"
    return "medium" if sign * score >= sign * medium else "low"


def typical_error(target: Target, metadata: dict[str, Any], horizon: int) -> float | None:
    """Mean absolute error of the test forecasts made `horizon` hours ahead."""
    metric = ERROR_METRIC.get(target.kind)
    if metric is None:
        return None
    test = metadata.get("test", {})
    scores = test.get("by_horizon", {}).get(str(horizon)) or test.get("overall", {})
    return scores.get(metric)
