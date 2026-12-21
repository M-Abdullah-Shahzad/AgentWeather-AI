"""Model Registry: local champion state plus optional Hopsworks registration.

The promotion score is validation error relative to persistence on the same folds. A raw
error is not comparable between runs: their folds cover different dates, so a model
validated in an easy season would hold its place for ever.
"""

import json
import logging
import math
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agentweather.config import Settings
from agentweather.hopsworks_login import login

log = logging.getLogger(__name__)

# The same model refit on newer data replaces a champion of this age even without a better
# score, so the deployed parameters never fall far behind the data.
MAX_CHAMPION_AGE = timedelta(days=30)

# A champion trained by an older method (artifacts.METHOD) is replaced by the same model
# trained the current way, unless that scores worse by more than this share.
METHOD_CHANGE_TOLERANCE = 0.05

# Yearly mean or spread moving by more than this share of the spread: history was revised
REVISED_HISTORY_SHIFT = 0.05


def history_revised(old: dict | None, new: dict | None) -> bool:
    """Whether the target's history differs from what the champion was trained on (see
    artifacts.history_levels). Scores on different histories cannot be compared: in Lahore
    two pollution providers give AQI series of very different difficulty."""
    if not new:
        return False
    shared = set(old or {}) & set(new)
    if not shared:
        return True
    return any(
        abs(before - after) > REVISED_HISTORY_SHIFT * max(new[year][1], 1e-9)
        for year in shared
        for before, after in zip(old[year], new[year], strict=True)
    )


def other_sklearn(old: str | None, new: str | None) -> bool:
    """Whether two scikit-learn versions differ in their minor version. Saved models cannot
    be loaded across one, so such a champion must be replaced."""
    if not old or not new:
        return False
    return old.split(".")[:2] != new.split(".")[:2]


def _sklearn(metadata: dict[str, Any]) -> str | None:
    return (metadata.get("libraries") or {}).get("scikit-learn")


def promotion_metric(metric: str) -> str:
    """Registry name of `metric` expressed relative to persistence."""
    return f"{metric}_vs_persistence"


@dataclass(frozen=True)
class Incumbent:
    model: str | None
    score: float | None  # None: registered without a comparable score
    trained_at: datetime | None
    history_revised: bool = False
    other_sklearn: bool = False
    same_method: bool = True  # trained the way this code trains (artifacts.METHOD)


def decide(
    incumbent: Incumbent | None,
    candidate_model: str,
    candidate_score: float,
    same_folds: dict[str, float] | None = None,
    now: datetime | None = None,
) -> tuple[bool, float | None, str]:
    """(promote, incumbent score used, reason). `same_folds` holds this run's score per
    model family: when the incumbent's family is in it, both are judged on equal data."""
    if incumbent is None:
        return True, None, "new target champion"
    if incumbent.other_sklearn:
        return True, None, "champion was saved by another scikit-learn version"
    if incumbent.history_revised:
        return True, None, "champion was trained on a different version of the history"
    score = incumbent.score
    if incumbent.model != candidate_model and incumbent.same_method:
        rescored = (same_folds or {}).get(incumbent.model or "")
        if rescored is not None and math.isfinite(rescored):
            score = rescored
    if score is None:
        return True, None, "champion has no comparable score"
    if candidate_score < score:
        return True, score, "validation score improved"
    if (
        incumbent.model == candidate_model
        and not incumbent.same_method
        and candidate_score <= score * (1 + METHOD_CHANGE_TOLERANCE)
    ):
        return True, score, "the same model, trained by the current method"
    age = (now or datetime.now(UTC)) - incumbent.trained_at if incumbent.trained_at else None
    if incumbent.model == candidate_model and age is not None and age > MAX_CHAMPION_AGE:
        return True, score, f"refit of a champion older than {MAX_CHAMPION_AGE.days} days"
    return False, score, "validation score did not improve"


def _parse_time(value: Any) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def open_hopsworks_registry(settings: Settings):
    return login(settings).get_model_registry()


def hopsworks_champion(registry, target: str):
    """The newest version: only promoted models are registered, so it is the champion."""
    versions = registry.get_models(f"agentweather_{target}") or []
    return max(versions, key=lambda model: int(model.version), default=None)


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
        same_folds: dict[str, float] | None = None,
    ) -> RegistryDecision:
        if not re.fullmatch(r"[a-z0-9_]+", target):
            raise ValueError(f"invalid model target name: {target}")
        if not math.isfinite(candidate_score):
            raise ValueError("candidate validation score must be finite")
        state = self._state()
        champion = state.get(target)
        incumbent = None
        if champion:
            stored = champion.get("metadata", {})
            incumbent = Incumbent(
                champion.get("model"),
                champion.get("score")
                if champion.get("metric") == metric
                # registered before scores were relative to persistence
                else stored.get("validation_relative_to_persistence"),
                _parse_time(stored.get("trained_at")),
                history_revised(stored.get("history_levels"), metadata.get("history_levels")),
                other_sklearn(_sklearn(stored), _sklearn(metadata)),
                stored.get("method") == metadata.get("method"),
            )
        promoted, champion_score, reason = decide(
            incumbent, model_name, candidate_score, same_folds
        )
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
            if (source / "explanation.json").is_file():
                shutil.copy2(source / "explanation.json", version_dir / "explanation.json")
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
        same_folds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if not math.isfinite(candidate_score):
            raise ValueError("candidate validation score must be finite")
        mr = open_hopsworks_registry(self.settings)
        champion = hopsworks_champion(mr, target)
        incumbent = None
        if champion is not None:
            try:
                about = json.loads(champion.description or "{}")
            except json.JSONDecodeError:
                about = {}
            score = (champion.training_metrics or {}).get(metric)
            incumbent = Incumbent(
                about.get("model"),
                None if score is None else float(score),
                _parse_time(about.get("trained_at")),
                history_revised(about.get("history_levels"), metadata.get("history_levels")),
                other_sklearn(about.get("scikit_learn"), _sklearn(metadata)),
                about.get("method") == metadata.get("method"),
            )
        promoted, incumbent_score, reason = decide(
            incumbent, model_name, candidate_score, same_folds
        )
        decision = RegistryDecision(
            target, promoted, model_name, metric, candidate_score, incumbent_score, reason
        )
        if not promoted:
            log.info("registry %s kept existing Hopsworks version %s", target, champion.version)
            return decision.to_dict()
        # The description carries what later runs need to judge this version. (Tags would
        # need schemas created in the project first.)
        model = mr.python.create_model(
            name=f"agentweather_{target}",
            metrics={metric: float(candidate_score)},
            description=json.dumps(
                {
                    "model": model_name,
                    "run_id": metadata.get("run_id"),
                    "trained_at": metadata.get("trained_at"),
                    "history_levels": metadata.get("history_levels"),
                    "scikit_learn": _sklearn(metadata),
                    "method": metadata.get("method"),
                }
            ),
        )
        model.save(str(Path(run_dir) / target))
        log.info("registry %s promoted Hopsworks model version %s", target, model.version)
        return decision.to_dict()


def open_model_registry(settings: Settings, root: str | Path):
    if settings.feature_store_backend == "hopsworks":
        return HopsworksModelRegistry(settings)
    return LocalModelRegistry(root)
