"""SHAP explanations for fitted tabular forecasts."""

from pathlib import Path
from typing import Any

import numpy as np

from agentweather.training.dataset import FEATURES, prepare, stack
from agentweather.training.models.blend import HorizonBlend
from agentweather.training.models.tabular import TabularForecaster


def explain_tabular(
    model: TabularForecaster,
    background: np.ndarray,
    samples: np.ndarray,
    output_index: int = 0,
    max_background: int = 100,
) -> dict[str, Any]:
    """Explain one estimator's fitted residual/probability output on selected features."""
    if not model.estimators or not model.columns:
        raise RuntimeError("model must be fitted before it can be explained")
    if not 0 <= output_index < len(model.estimators):
        raise IndexError("output_index is outside the model outputs")
    if background.ndim != 2 or samples.ndim != 2:
        raise ValueError("background and samples must be two-dimensional arrays")
    if background.shape[1] != len(model.columns) or samples.shape[1] != len(model.columns):
        raise ValueError("explanation inputs must match the fitted feature count")
    if len(background) == 0 or len(samples) == 0:
        raise ValueError("background and samples must not be empty")
    import shap

    estimator = model.estimators[output_index]
    if model.target is not None and model.target.kind == "probability":
        def predict(values):
            return estimator.predict_proba(values)[:, 1]
    else:
        predict = estimator.predict
    background = background[:max_background]
    explainer = shap.Explainer(predict, background)
    values = explainer(samples, max_evals=2 * len(model.columns) + 1)
    shap_values = np.asarray(values.values)
    base_values = np.asarray(values.base_values)
    return {
        "target": model.target.name if model.target else None,
        "model": model.name,
        "output_index": output_index,
        "output_semantics": "probability" if model.target and model.target.kind == "probability"
        else "residual from same-hour-yesterday reference",
        "feature_names": model.columns,
        "base_values": base_values.tolist(),
        "shap_values": shap_values.tolist(),
        "explained_samples": len(samples),
    }


def save_explanation(explanation: dict[str, Any], path: str | Path) -> Path:
    import json

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(explanation, allow_nan=False, indent=2), encoding="utf-8")
    return output


def explain_latest_forecast(
    model: TabularForecaster | HorizonBlend, features, max_background: int = 100
) -> dict[str, Any]:
    """Explain the 24-hour output at the latest complete feature origin. Of a blend, the
    learned model is explained; its share of the current value is reported beside it."""
    now_share = 0.0
    if isinstance(model, HorizonBlend):
        now_share = model.weight * float(np.exp(-23 / model.decay_h))
        model = model.base
    if model.target is None:
        raise RuntimeError("model must be fitted before it can be explained")
    frame = prepare(features)
    usable = frame["window_complete"] & frame[FEATURES].notna().all(axis=1)
    origins = frame.index[usable]
    if len(origins) == 0:
        raise ValueError("no complete feature origin is available to explain")
    origin = origins[-1:]
    background_origins = origins[-max_background:]
    background = stack(
        frame,
        background_origins,
        None,
        reference_cols=list(model.target.columns),
    )
    sample = stack(
        frame,
        origin,
        None,
        reference_cols=list(model.target.columns),
    )
    last_horizon = np.flatnonzero(sample.horizons == 24)
    if len(last_horizon) != 1:
        raise RuntimeError("could not locate the 24-hour forecast row")
    result = explain_tabular(
        model,
        background.X[:, model.keep],
        sample.X[last_horizon, :][:, model.keep],
        output_index=0,
    )
    result["origin"] = origin[0].isoformat()
    result["horizon_hours"] = 24
    result["now_share"] = now_share
    return result
