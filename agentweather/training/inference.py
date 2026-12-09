"""Load and validate deployable champion models."""

import joblib
import pandas as pd

from agentweather.training.registry import LocalModelRegistry


def load_champion(registry_root: str, target: str):
    registry = LocalModelRegistry(registry_root)
    entry = registry.current(target)
    if entry is None:
        raise KeyError(f"no champion registered for {target}")
    path = registry.root / "champions" / target / "model.joblib"
    model = joblib.load(path)
    if getattr(model, "target", None) is not None and model.target.name != target:
        raise RuntimeError(f"champion model target mismatch: expected {target}")
    return model, entry


def predict_champion(registry_root: str, target: str, frame: pd.DataFrame, origin: pd.Timestamp):
    model, entry = load_champion(registry_root, target)
    origin = pd.Timestamp(origin).tz_convert("UTC")
    if origin not in frame.index:
        raise KeyError(f"inference origin missing: {origin}")
    predictions = model.predict(frame, pd.DatetimeIndex([origin]))[0]
    return predictions, entry
