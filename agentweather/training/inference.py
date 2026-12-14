"""Load and validate deployable champion models."""

import json
from pathlib import Path

import joblib
import pandas as pd

from agentweather.config import Settings
from agentweather.training.metrics import primary
from agentweather.training.registry import LocalModelRegistry
from agentweather.training.targets import BY_NAME


def load_champion(registry_root: str, target: str):
    if target not in BY_NAME:
        raise KeyError(f"unknown forecast target: {target}")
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
    origin = pd.Timestamp(origin)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    if origin not in frame.index:
        raise KeyError(f"inference origin missing: {origin}")
    predictions = model.predict(frame, pd.DatetimeIndex([origin]))[0]
    return predictions, entry


def load_registered_champion(
    settings: Settings, target: str, local_root: str | Path
):
    """Load the selected champion from the configured backend."""
    if settings.feature_store_backend == "local":
        model, entry = load_champion(str(Path(local_root)), target)
        return model, entry
    if target not in BY_NAME:
        raise KeyError(f"unknown forecast target: {target}")
    key = settings.hopsworks_api_key.get_secret_value()
    if not key or not settings.hopsworks_project:
        raise RuntimeError("Hopsworks credentials are required to load a registered model")
    import hopsworks

    kwargs = {"project": settings.hopsworks_project, "api_key_value": key}
    if settings.hopsworks_host:
        kwargs["host"] = settings.hopsworks_host
    project = hopsworks.login(**kwargs)
    metric = primary(BY_NAME[target])
    registered = project.get_model_registry().get_best_model(
        name=f"agentweather-{target}", metric=metric, direction="min"
    )
    if registered is None:
        raise KeyError(f"no Hopsworks champion registered for {target}")
    download_root = Path(local_root) / "hopsworks-downloads" / target
    download_root.mkdir(parents=True, exist_ok=True)
    downloaded = Path(registered.download(local_path=str(download_root)))
    model_path = downloaded / "model.joblib" if downloaded.is_dir() else downloaded
    if not model_path.is_file():
        raise FileNotFoundError(f"registered model artifact missing for {target}")
    metadata_path = model_path.parent / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    return joblib.load(model_path), {
        "target": target,
        "model": metadata.get("model", registered.name),
        "metric": metric,
        "score": (registered.training_metrics or {}).get(metric),
        "version": registered.version,
        "metadata": metadata,
    }
