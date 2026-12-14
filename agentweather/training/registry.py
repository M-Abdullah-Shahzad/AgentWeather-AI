"""Model Registry: local champion state plus optional Hopsworks registration."""

import json
import logging
import math
import re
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

    def _record_decision(self, decision: RegistryDecision) -> None:
        with (self.root / "decisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(decision.to_dict(), allow_nan=False) + "\n")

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
        if not re.fullmatch(r"[a-z0-9_]+", target):
            raise ValueError(f"invalid model target name: {target}")
        if not math.isfinite(candidate_score):
            raise ValueError("candidate validation score must be finite")
        state = self._state()
        champion = state.get(target)
        champion_score = champion.get("score") if champion else None
        promoted = champion_score is None or candidate_score < champion_score
        if promoted:
            run_id = metadata.get("run_id")
            if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
                raise ValueError("model metadata must include a safe run_id")
            target_dir = self.root / "champions" / target
            target_dir.mkdir(parents=True, exist_ok=True)
            source = Path(run_dir) / target
            version_dir = self.root / "versions" / target / run_id
            version_dir.mkdir(parents=True, exist_ok=False)
            shutil.copy2(source / "model.joblib", version_dir / "model.joblib")
            (version_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
            )
            shutil.copy2(source / "model.joblib", target_dir / "model.joblib")
            entry = {
                "target": target,
                "model": model_name,
                "metric": metric,
                "score": float(candidate_score),
                "run_id": run_id,
                "version": run_id,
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
        self._record_decision(decision)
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
        name = f"agentweather-{target}"
        incumbent = mr.get_best_model(name=name, metric=metric, direction="min")
        incumbent_score = (
            (incumbent.training_metrics or {}).get(metric) if incumbent is not None else None
        )
        if incumbent_score is not None and candidate_score >= float(incumbent_score):
            decision = RegistryDecision(
                target,
                False,
                model_name,
                metric,
                candidate_score,
                float(incumbent_score),
                "validation score did not improve",
            )
            log.info("registry %s kept existing Hopsworks version %s", target, incumbent.version)
            return decision.to_dict()
        model = mr.python.create_model(
            name=name,
            metrics={metric: float(candidate_score)},
            description=f"AgentWeather {target} champion from run {metadata.get('run_id')}",
            tags=[
                {"name": "target", "value": target},
                {"name": "model_family", "value": model_name},
                {"name": "run_id", "value": str(metadata.get("run_id", ""))},
            ],
        )
        model.save(str(Path(run_dir) / target))
        decision = RegistryDecision(
            target,
            True,
            model_name,
            metric,
            candidate_score,
            float(incumbent_score) if incumbent_score is not None else None,
            "new target champion" if incumbent is None else "validation score improved",
        )
        log.info("registry %s promoted Hopsworks model version %s", target, model.version)
        return decision.to_dict()


def open_model_registry(settings: Settings, root: str | Path):
    if settings.feature_store_backend == "hopsworks":
        return HopsworksModelRegistry(settings)
    return LocalModelRegistry(root)
