"""Training pipeline: tune, select, walk-forward test, refit, save.

For each target:
1. Split the feature history chronologically: train | validation | test, with an
   embargo so no origin's labels cross into the next period.
2. Tune each family's hyper-parameters on the validation period (fit on train).
3. Select the model with the best validation score on the target's primary metric
   (RMSE, Brier score or angular MAE). Baselines compete too: if nothing beats
   persistence on validation, persistence is selected and the report says so.
4. Walk-forward test: every family's tuned configuration is refit before each test
   fold on all data up to it and scored on that fold. The test period is never used
   for any choice; it only reports how the choices generalise.
5. Refit the selected configuration on all data; that is the deployable model.
"""

import copy
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agentweather.training.dataset import (
    Period,
    prepare,
    test_period,
    validation_folds,
    walk_forward_folds,
)
from agentweather.training.evaluate import Evaluation, walk_forward
from agentweather.training.metrics import primary
from agentweather.training.models.base import Forecaster, NotApplicable
from agentweather.training.models.baselines import Climatology, Persistence, SeasonalPersistence
from agentweather.training.targets import BY_NAME, TARGETS, Target

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    test_days: int = 60
    folds: int = 2  # walk-forward test folds
    val_folds: int = 4  # validation folds spread across the year before the test period
    val_fold_days: int = 21
    val_spacing_days: int = 91
    eval_step_h: int = 3  # forecast origins every 3 h in validation and test
    fast: bool = False  # small grids (tests, smoke runs)
    sarimax: bool = True
    lstm: bool = True  # used only if torch is installed
    targets: tuple[str, ...] = tuple(t.name for t in TARGETS)


@dataclass
class TargetResult:
    target: Target
    selected: str
    model: Forecaster
    validation: dict[str, Evaluation]
    test: dict[str, Evaluation]
    params: dict[str, dict]
    notes: list[str] = field(default_factory=list)
    validation_relative: dict[str, float] = field(default_factory=dict)
    validation_folds: dict[str, list[Evaluation]] = field(default_factory=dict)
    test_folds: dict[str, list[Evaluation]] = field(default_factory=dict)
    production_ready: bool = False
    readiness_reasons: list[str] = field(default_factory=list)


@dataclass
class TrainingResult:
    periods: dict[str, Period]
    results: dict[str, TargetResult]
    config: TrainConfig
    n_rows: int
    data_start: pd.Timestamp | None = None


def _candidates(
    target: Target, config: TrainConfig, notes: list[str]
) -> dict[str, list[Forecaster]]:
    from agentweather.training.models.tabular import candidates

    families: dict[str, list[Forecaster]] = {
        "persistence": [Persistence()],
        "seasonal_persistence": [SeasonalPersistence()],
        "climatology": [Climatology()],
        **candidates(config.fast),
    }
    if config.sarimax:
        from agentweather.training.models import sarimax

        ok, reason = sarimax.available()
        if not ok:
            notes.append(f"sarimax: unavailable in this environment ({reason})")
        elif sarimax.SarimaxForecaster.applicable(target):
            kw = {"fit_days": 14, "context_days": 7} if config.fast else {}
            families["sarimax"] = [sarimax.SarimaxForecaster(**kw)]
    if config.lstm:
        from agentweather.training.models import lstm

        if lstm.available():
            kw = {"epochs": 2, "hidden": 8} if config.fast else {}
            families["lstm"] = [lstm.LstmForecaster(**kw)]
        else:
            notes.append("lstm: torch is not installed")
    return families


BASELINES = ("persistence", "seasonal_persistence", "climatology")


def relative(
    per_fold: list[Evaluation], reference: list[Evaluation], metric: str, pooled: bool = False
) -> float:
    """Mean over folds of error / reference error: scale-free, so a high-error season
    (winter smog for AQI) does not decide alone. Below 1: better than the reference.

    `pooled` divides the folds' total errors instead. Rain amount needs it: in a dry
    fold the reference error is near zero, so its ratio would outweigh every wet fold."""
    pairs = [
        (f.overall[metric], r.overall[metric])
        for f, r in zip(per_fold, reference, strict=True)
        if r.overall[metric] > 0 and not np.isnan(f.overall[metric])
    ]
    if not pairs:
        return float("nan")
    if pooled:
        return float(sum(f for f, _ in pairs) / sum(r for _, r in pairs))
    return float(np.mean([f / r for f, r in pairs]))


def readiness(
    selected: str, validation: dict[str, float], test: dict[str, Evaluation], metric: str
) -> tuple[bool, list[str]]:
    """Production-readiness gate (see docs/evaluation/M3_EVALUATION.md):
    1. a learned model was selected (not a baseline);
    2. on validation it beats persistence and seasonal persistence;
    3. on the walk-forward test it is no worse than the best baseline."""
    reasons = []
    if selected in BASELINES:
        reasons.append(f"a baseline ({selected}) was selected")
    for base in ("persistence", "seasonal_persistence"):
        if base in validation and not validation[selected] < validation[base]:
            reasons.append(f"does not beat {base} on validation")
    best_base = min(
        (test[b].overall[metric] for b in BASELINES if b in test), default=float("inf")
    )
    if test[selected].overall[metric] > best_base:
        reasons.append(f"loses to the best baseline on the test period ({metric})")
    return not reasons, reasons


def train_target(
    frame: pd.DataFrame,
    target: Target,
    val_folds: list[Period],
    test: Period,
    config: TrainConfig,
) -> TargetResult:
    metric = primary(target)
    data_start = frame.index.min()
    notes: list[str] = []
    families = _candidates(target, config, notes)

    # 1. Rolling-origin validation for every configuration of every family
    reference = walk_forward(
        Persistence(), frame, target, val_folds, data_start, config.eval_step_h
    )[1]
    validation: dict[str, Evaluation] = {}
    val_folds_scores: dict[str, list[Evaluation]] = {}
    val_relative: dict[str, float] = {}
    tuned: dict[str, Forecaster] = {}
    params: dict[str, dict] = {}
    for family, grid in families.items():
        best = None
        for template in grid:
            try:
                pooled, per_fold = walk_forward(
                    template, frame, target, val_folds, data_start, config.eval_step_h
                )
            except NotApplicable:
                break
            except ValueError as exc:
                notes.append(f"{family}: skipped ({exc})")
                continue
            rel = relative(per_fold, reference, metric, pooled=target.mostly_zero)
            if not np.isnan(rel) and (best is None or rel < best[0]):
                best = (rel, template, pooled, per_fold)
        if best is None:
            continue
        val_relative[family], tuned[family] = best[0], best[1]
        validation[family], val_folds_scores[family] = best[2], best[3]
        params[family] = _describe(best[1])
        log.info("%s %s: validation relative %s=%.4f", target.name, family, metric, best[0])
    if not validation:
        raise ValueError(f"no model could be trained for {target.name}")
    selected = min(val_relative, key=val_relative.get)
    if selected in BASELINES:
        notes.append(f"no model beat the {selected} baseline on validation")

    # 2. Walk-forward test of every tuned family (reporting only)
    test_scores: dict[str, Evaluation] = {}
    test_folds_scores: dict[str, list[Evaluation]] = {}
    folds = walk_forward_folds(test, config.folds)
    for family, template in tuned.items():
        test_scores[family], test_folds_scores[family] = walk_forward(
            template, frame, target, folds, data_start, config.eval_step_h
        )
    ready, reasons = readiness(selected, val_relative, test_scores, metric)

    # 3. The deployable model: the selected configuration refit on all data
    final = copy.deepcopy(tuned[selected]).fit(frame, target, Period("all", data_start, test.end))
    params[selected] = final.params()
    return TargetResult(
        target=target,
        selected=selected,
        model=final,
        validation=validation,
        test=test_scores,
        params=params,
        notes=notes,
        validation_relative=val_relative,
        validation_folds=val_folds_scores,
        test_folds=test_folds_scores,
        production_ready=ready,
        readiness_reasons=reasons,
    )


def _describe(template: Forecaster) -> dict:
    """Hyper-parameters of an unfitted configuration."""
    return dict(getattr(template, "_params", {}))


def run_training(features: pd.DataFrame, config: TrainConfig | None = None) -> TrainingResult:
    config = config or TrainConfig()
    frame = prepare(features)
    test = test_period(frame, config.test_days)
    val_folds = validation_folds(
        frame, test.start, config.val_folds, config.val_fold_days, config.val_spacing_days
    )
    log.info("validation folds %s; test %s..%s", [f.start for f in val_folds], test.start, test.end)
    results = {}
    for name in config.targets:
        results[name] = train_target(frame, BY_NAME[name], val_folds, test, config)
    periods = {f.name: f for f in val_folds}
    periods["test"] = test
    return TrainingResult(
        periods=periods,
        results=results,
        config=config,
        n_rows=len(frame),
        data_start=frame.index.min(),
    )


def skill(test: dict[str, Evaluation], target: Target, family: str) -> float:
    """1 - error / persistence error on the test period (> 0: better than persistence)."""
    metric = primary(target)
    base = test.get("persistence")
    if base is None or family not in test:
        return float("nan")
    ref = base.overall[metric]
    return float(1 - test[family].overall[metric] / ref) if ref > 0 else float("nan")

