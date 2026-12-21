"""Training results as Feature Store rows, so any dashboard host can show them."""

import json
from pathlib import Path

import pandas as pd

from agentweather.feature_store.schemas import MODEL_EVALUATIONS, MODEL_EXPLANATIONS
from agentweather.feature_store.store import FeatureStore


def _trained_at(run_id: str) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(run_id, format="%Y%m%dT%H%M%SZ", utc=True)).floor("h")


def evaluation_rows(report: dict) -> pd.DataFrame:
    """One row per (target, model) of a run's report.json."""
    rows = []
    for target, result in report.get("targets", {}).items():
        metric = result["primary_metric"]
        for model, evaluation in result["test"].items():
            test = evaluation["overall"]
            rows.append(
                {
                    "run_id": report["run_id"],
                    "trained_at": _trained_at(report["run_id"]),
                    "target": target,
                    "model": model,
                    "selected": model == result["selected"],
                    "production_ready": model == result["selected"]
                    and bool(result.get("production_ready", False)),
                    "primary_metric": metric,
                    "validation_score": result["validation"][model]["overall"].get(metric),
                    "validation_relative": result.get(
                        "validation_relative_to_persistence", {}
                    ).get(model),
                    "test_score": test.get(metric),
                    "test_skill": result.get("test_skill_vs_persistence", {}).get(model)
                    if isinstance(result.get("test_skill_vs_persistence"), dict)
                    else None,
                    "rmse": test.get("rmse"),
                    "mae": test.get("mae"),
                    "r2": test.get("r2"),
                }
            )
    return pd.DataFrame(rows, columns=MODEL_EVALUATIONS.column_names)


def explanation_rows(run_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(run_dir.glob("*/explanation.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_id": run_dir.name,
                "trained_at": _trained_at(run_dir.name),
                "target": payload["target"],
                "model": payload["model"],
                "payload": json.dumps(payload, allow_nan=False),
            }
        )
    return pd.DataFrame(rows, columns=MODEL_EXPLANATIONS.column_names)


def store_results(store: FeatureStore, run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    for spec, rows in (
        (MODEL_EVALUATIONS, evaluation_rows(report)),
        (MODEL_EXPLANATIONS, explanation_rows(run_dir)),
    ):
        if not rows.empty:
            store.insert(spec, rows)
