"""Training run artifacts: per-target model files, metadata and evaluation reports.

Layout of one run (run_id = UTC time of the run):
    <root>/<run_id>/report.json     every metric, period, parameter and note
    <root>/<run_id>/report.md       the same as readable tables
    <root>/<run_id>/<target>/model.joblib
    <root>/<run_id>/<target>/metadata.json

The metadata pins what a model needs at inference time (feature columns and the
schema/transform fingerprints of the features it was trained on), where it came from
(data window, data hash, code commit, library versions) and how good it is.
"""

import contextlib
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from agentweather.feature_store.schemas import (
    SCHEMA_FINGERPRINTS,
    TRANSFORM_FINGERPRINTS,
    WEATHER_FEATURES,
    WEATHER_FV,
)
from agentweather.training.dataset import FEATURES, HORIZON_FEATURES, REPORT_HORIZONS
from agentweather.training.metrics import primary
from agentweather.training.pipeline import TargetResult, TrainingResult, skill

LIBRARIES = ("numpy", "pandas", "scikit-learn", "statsmodels", "torch", "joblib")

COMPLETE_YEAR_HOURS = 8500
# How forecasts are built; raise it when scores of older champions stop being comparable.
# 2: learned models are blended with the current value (models/blend.py)
# 3: the blend has its own share of the current value for each hour ahead
METHOD = 3


def feature_contract() -> dict[str, Any]:
    """What the features must look like for a model to be valid on them."""
    return {
        "weather_features_version": WEATHER_FEATURES.version,
        "weather_features_fingerprint": SCHEMA_FINGERPRINTS[
            (WEATHER_FEATURES.name, WEATHER_FEATURES.version)
        ],
        "weather_fv_fingerprint": SCHEMA_FINGERPRINTS[(WEATHER_FV.name, WEATHER_FV.version)],
        "transform_fingerprint": TRANSFORM_FINGERPRINTS[WEATHER_FEATURES.version],
        "features": FEATURES,
        "horizon_features": HORIZON_FEATURES,
    }


def data_hash(features: pd.DataFrame) -> str:
    """Content hash of the training data (row order independent of the read order)."""
    df = features.sort_values("ts").reset_index(drop=True)
    cols = ["ts", *FEATURES]
    return hashlib.sha256(pd.util.hash_pandas_object(df[cols], index=False).values).hexdigest()[:16]


def history_levels(features: pd.DataFrame, column: str) -> dict[str, list[float]]:
    """{year: [mean, standard deviation]} of a target for each complete year. They only
    change when stored history is revised, e.g. refetched from another provider."""
    year = pd.to_datetime(features["ts"], utc=True).dt.year
    stats = features.groupby(year)[column].agg(["mean", "std", "count"])
    stats = stats[stats["count"] >= COMPLETE_YEAR_HOURS]
    return {
        str(y): [round(float(row["mean"]), 4), round(float(row["std"]), 4)]
        for y, row in stats.iterrows()
    }


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for lib in LIBRARIES:
        with contextlib.suppress(importlib_metadata.PackageNotFoundError):
            out[lib] = importlib_metadata.version(lib)
    return out


def _clean(value: Any) -> Any:
    """JSON-safe: NaN → None, numpy scalars → Python."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def target_metadata(
    tr: TargetResult, result: TrainingResult, run_id: str, hash_: str, trained_at: str
) -> dict[str, Any]:
    metric = primary(tr.target)
    return _clean(
        {
            "run_id": run_id,
            "target": tr.target.name,
            "kind": tr.target.kind,
            "unit": tr.target.unit,
            "model": tr.selected,
            "family": tr.model.family,
            "params": tr.params.get(tr.selected, {}),
            "method": METHOD,
            "primary_metric": metric,
            "validation": tr.validation[tr.selected].to_dict(),
            "validation_relative_to_persistence": tr.validation_relative[tr.selected],
            "test": tr.test[tr.selected].to_dict(),
            "test_skill_vs_persistence": skill(tr.test, tr.target, tr.selected),
            "production_ready": tr.production_ready,
            "readiness_reasons": tr.readiness_reasons,
            "trained_at": trained_at,
            "training_window": {
                "start": str(result.data_start),
                "end": str(result.periods["test"].end),
            },
            "periods": {k: [str(p.start), str(p.end)] for k, p in result.periods.items()},
            "data_hash": hash_,
            "feature_contract": feature_contract(),
            "code_commit": _git_commit(),
            "libraries": _versions(),
            "notes": tr.notes,
        }
    )


def report(result: TrainingResult, run_id: str, hash_: str) -> dict[str, Any]:
    targets = {}
    for name, tr in result.results.items():
        targets[name] = {
            "selected": tr.selected,
            "primary_metric": primary(tr.target),
            "unit": tr.target.unit,
            "validation": {f: ev.to_dict() for f, ev in tr.validation.items()},
            "validation_relative_to_persistence": tr.validation_relative,
            "validation_folds": {
                f: [e.overall for e in evs] for f, evs in tr.validation_folds.items()
            },
            "test": {f: ev.to_dict() for f, ev in tr.test.items()},
            "test_folds": {f: [e.overall for e in evs] for f, evs in tr.test_folds.items()},
            "production_ready": tr.production_ready,
            "readiness_reasons": tr.readiness_reasons,
            "test_skill_vs_persistence": {f: skill(tr.test, tr.target, f) for f in tr.test},
            "params": tr.params,
            "notes": tr.notes,
        }
    return _clean(
        {
            "run_id": run_id,
            "data_hash": hash_,
            "n_hours": result.n_rows,
            "periods": {k: [str(p.start), str(p.end)] for k, p in result.periods.items()},
            "config": vars(result.config),
            "targets": targets,
        }
    )


def _fmt(v: Any) -> str:
    return "–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def markdown(rep: dict[str, Any]) -> str:
    p = rep["periods"]
    val = [k for k in p if k.startswith("val")]
    lines = [
        f"# Training run {rep['run_id']}",
        "",
        f"Data: {rep['n_hours']} hours, hash `{rep['data_hash']}`.",
        "",
        "- Validation (model selection): rolling origin over "
        + ", ".join(f"{p[k][0][:10]}..{p[k][1][:10]}" for k in val)
        + "; each fold refits on all data before it. Score = mean over folds of "
        "error / persistence error (below 1 beats persistence).",
        f"- Test (reporting only): {p['test'][0][:10]}..{p['test'][1][:10]}, walk-forward "
        f"in {rep['config']['folds']} folds with a refit before each. Never used for a choice.",
        "",
    ]
    for name, t in rep["targets"].items():
        m = t["primary_metric"]
        status = "production-ready" if t["production_ready"] else "NOT production-ready"
        lines += [
            f"## {name} ({t['unit']}) — selected: **{t['selected']}** ({status})",
            "",
            f"| model | validation {m} / persistence | validation {m} | test {m} | "
            + " | ".join(f"test h={h}" for h in REPORT_HORIZONS)
            + " | test folds | test skill vs persistence |",
            "|---|---|---|---|" + "---|" * len(REPORT_HORIZONS) + "---|---|",
        ]
        for fam, ev in t["test"].items():
            row = [
                f"**{fam}**" if fam == t["selected"] else fam,
                _fmt(t["validation_relative_to_persistence"][fam]),
                _fmt(t["validation"][fam]["overall"][m]),
                _fmt(ev["overall"][m]),
            ]
            row += [_fmt(ev["by_horizon"][str(h)][m]) for h in REPORT_HORIZONS]
            row.append(" / ".join(_fmt(f[m]) for f in t["test_folds"][fam]))
            row.append(_fmt(t["test_skill_vs_persistence"][fam]))
            lines.append("| " + " | ".join(row) + " |")
        extra = {k: v for k, v in t["test"][t["selected"]]["overall"].items() if k != m}
        lines += ["", f"Selected model, all test metrics: {_clean(extra)}"]
        lines += [f"- Not production-ready: {r}" for r in t["readiness_reasons"]]
        lines += [f"- {n}" for n in t["notes"]] + [""]
    return "\n".join(lines)


def save_run(result: TrainingResult, features: pd.DataFrame, root: str | Path) -> Path:
    trained_at = datetime.now(UTC).replace(microsecond=0)
    run_id = trained_at.strftime("%Y%m%dT%H%M%SZ")
    hash_ = data_hash(features)
    out = Path(root) / run_id
    out.mkdir(parents=True, exist_ok=False)
    for name, tr in result.results.items():
        folder = out / name
        folder.mkdir()
        joblib.dump(tr.model, folder / "model.joblib", compress=3)
        meta = target_metadata(tr, result, run_id, hash_, trained_at.isoformat())
        meta["history_levels"] = history_levels(features, tr.target.columns[0])
        (folder / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    rep = report(result, run_id, hash_)
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    (out / "report.md").write_text(markdown(rep), encoding="utf-8")
    return out
