"""Model Registry: local champion state plus optional Hopsworks registration."""

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from agentweather.config import Settings

log = logging.getLogger(__name__)


class RegistryDecision:
    def __init__(
        self,
        target: str,
        promoted: bool,
        model: str,
        metric: str,
        candidate_score: float,
        champion_score: float | None,
        reason: str,
    ) -> None:
        self.target = target
        self.promoted = promoted
        self.model = model
        self.metric = metric
        self.candidate_score = candidate_score
        self.champion_score = champion_score
        self.reason = reason

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "promoted": self.promoted,
            "model": self.model,
            "metric": self.metric,
            "candidate_score": self.candidate_score,
            "champion_score": self.champion_score,
            "reason": self.reason,
        }


class LocalModelRegistry:
    """One current champion per target, persisted as JSON and model artifact copies."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"

    def _state(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, state: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def current(self, target: str) -> dict[str, Any] | None:
        return self._state().get(target)

    def promote(
        self,
        target: str,
        model_name: str,
        metric: str,
        candidate_score: float,
        run_dir: str | Path,
        metadata: dict[str, Any],
    ) -> RegistryDecision:
        state = self._state()
        champion = state.get(target)
        champion_score = champion.get("score") if champion else None
        promoted = champion_score is None or candidate_score < champion_score
        if promoted:
            target_dir = self.root / "champions" / target
            target_dir.mkdir(parents=True, exist_ok=True)
            source = Path(run_dir) / target
            shutil.copy2(source / "model.joblib", target_dir / "model.joblib")
            entry = {
                "target": target,
                "model": model_name,
                "metric": metric,
                "score": float(candidate_score),
                "run_id": metadata.get("run_id"),
                "data_hash": metadata.get("data_hash"),
                "feature_contract": metadata.get("feature_contract"),
                "metadata": metadata,
            }
            state[target] = entry
            self._write(state)
            reason = (
                "new target champion"
                if champion_score is None
                else "validation score improved"
            )
        else:
            reason = "validation score did not improve"
        decision = RegistryDecision(
            target, promoted, model_name, metric, candidate_score, champion_score, reason
        )
        log.info(
            "registry %s %s: candidate=%.6f champion=%s",
            target,
            "promoted" if promoted else "kept",
            candidate_score,
            champion_score,
        )
        return decision


class HopsworksModelRegistry:
    """Optional managed registry adapter; safe to import without credentials."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def promote(
        self,
        target: str,
        model_name: str,
        metric: str,
        candidate_score: float,
        run_dir: str | Path,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        key = self.settings.hopsworks_api_key.get_secret_value()
        if not key or not self.settings.hopsworks_project:
            raise RuntimeError("Hopsworks credentials are required for the managed model registry")
        import hopsworks

        project = hopsworks.login(
            project=self.settings.hopsworks_project,
            api_key_value=key,
            host=self.settings.hopsworks_host or None,
        )
        mr = project.get_model_registry()
        model = mr.python.create_model(
            name=f"agentweather-{target}",
            metrics={metric: float(candidate_score)},
            description=f"AgentWeather {target} champion",
        )
        model.save(str(Path(run_dir) / target))
        return {"backend": "hopsworks", "target": target, "model": model_name}


def open_model_registry(settings: Settings, root: str | Path):
    if settings.feature_store_backend == "hopsworks":
        return HopsworksModelRegistry(settings)
    return LocalModelRegistry(root)
