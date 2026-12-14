"""Forecast metrics. Every function ignores pairs where the label is missing."""

import numpy as np

from agentweather.training.targets import Target

# MAPE is undefined near zero; labels below this are excluded from it
MAPE_FLOOR = 1.0


def _pairs(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(y, dtype="float64").ravel(), np.asarray(p, dtype="float64").ravel()
    keep = ~np.isnan(y) & ~np.isnan(p)
    return y[keep], p[keep]


def mae(y, p) -> float:
    y, p = _pairs(y, p)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse(y, p) -> float:
    y, p = _pairs(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def r2(y, p) -> float:
    y, p = _pairs(y, p)
    if len(y) < 2:
        return float("nan")
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def mape(y, p) -> float:
    """Mean absolute percentage error (%) over labels >= MAPE_FLOOR."""
    y, p = _pairs(y, p)
    keep = np.abs(y) >= MAPE_FLOOR
    if not keep.any():
        return float("nan")
    return float(np.mean(np.abs((y[keep] - p[keep]) / y[keep])) * 100)


def brier(y, p) -> float:
    y, p = _pairs(y, p)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def roc_auc(y, p) -> float:
    """Area under the ROC curve; NaN when only one class is present."""
    from sklearn.metrics import roc_auc_score

    y, p = _pairs(y, p)
    classes = y >= 0.5
    if classes.all() or not classes.any():
        return float("nan")
    return float(roc_auc_score(classes, p))


def angle_deg(sin: np.ndarray, cos: np.ndarray) -> np.ndarray:
    return (np.rad2deg(np.arctan2(sin, cos)) + 360) % 360


def angular_mae(y: np.ndarray, p: np.ndarray) -> float:
    """Mean absolute angle difference (degrees, 0-180) between (sin, cos) pairs."""
    y, p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
    keep = ~np.isnan(y).any(axis=-1) & ~np.isnan(p).any(axis=-1)
    if not keep.any():
        return float("nan")
    a, b = angle_deg(*y[keep].T), angle_deg(*p[keep].T)
    diff = np.abs(a - b) % 360
    return float(np.mean(np.minimum(diff, 360 - diff)))


def primary(target: Target) -> str:
    """The metric models are selected on (lower is better)."""
    return {"regression": "rmse", "probability": "brier", "circular": "angular_mae"}[target.kind]


def score(target: Target, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """All metrics that are meaningful for the target. y, p: (..., outputs)."""
    if target.kind == "circular":
        return {"angular_mae": angular_mae(y, p), "n": int((~np.isnan(y).any(axis=-1)).sum())}
    y1, p1 = y[..., 0], p[..., 0]
    n = int((~np.isnan(y1)).sum())
    if target.kind == "probability":
        y_, p_ = _pairs(y1, p1)
        acc = float(np.mean((p_ >= 0.5) == (y_ >= 0.5))) if len(y_) else float("nan")
        return {"brier": brier(y1, p1), "roc_auc": roc_auc(y1, p1), "accuracy": acc, "n": n}
    out = {"rmse": rmse(y1, p1), "mae": mae(y1, p1), "r2": r2(y1, p1), "n": n}
    if target.mape:
        out["mape"] = mape(y1, p1)
    return out
