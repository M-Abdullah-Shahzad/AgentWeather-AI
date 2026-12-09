"""Pick the Feature Store backend from settings (single place for the choice)."""

from pathlib import Path

from agentweather.config import Settings
from agentweather.feature_store.store import FeatureStore


def open_store(settings: Settings) -> FeatureStore:
    if settings.feature_store_backend == "hopsworks":
        from agentweather.feature_store.store import HopsworksStore

        return HopsworksStore(settings)
    from agentweather.feature_store.local import LocalStore

    return LocalStore(Path(settings.local_data_dir) / "feature_store")
