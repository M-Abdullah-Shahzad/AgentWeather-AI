"""How good are the hazard alerts? Replays the champions' forecasts over unseen periods.

Every champion configuration is refitted on the data before each period (four 21-day
periods across the year and the 60-day test period), so nothing it forecasts was used to
train it. The alert rules are then applied to the forecast and to what really happened.

    python scripts/evaluate_alerts.py            # writes docs/evaluation/alerts.md
"""

import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentweather.agents.rules import ALERT_RULES, RULE_NAMES  # noqa: E402
from agentweather.config import get_settings  # noqa: E402
from agentweather.feature_store.factory import open_store  # noqa: E402
from agentweather.feature_store.schemas import WEATHER_FEATURES  # noqa: E402
from agentweather.training.dataset import (  # noqa: E402
    HOUR,
    Period,
    label_grid,
    prepare,
    test_period,
    validation_folds,
    walk_forward_folds,
)
from agentweather.training.inference import load_champion  # noqa: E402
from agentweather.training.pipeline import TrainConfig  # noqa: E402
from agentweather.training.targets import BY_NAME  # noqa: E402

COLUMNS = (
    "Hazard",
    "Rule",
    "Model",
    "Forecasts with the hazard",
    "Precision, next 24 h",
    "Recall, next 24 h",
    "Precision, exact hour",
    "Recall, exact hour",
)
HEADER = f"| {' | '.join(COLUMNS)} |\n" + "|---" * len(COLUMNS) + "|"


def counts(forecast: np.ndarray, actual: np.ndarray) -> tuple[int, int, int]:
    return (
        int((forecast & actual).sum()),
        int((forecast & ~actual).sum()),
        int((~forecast & actual).sum()),
    )


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def replay(frame, name: str, root: str, periods: list[Period]):
    target = BY_NAME[name]
    model, entry = load_champion(root, name)
    predictions, labels = [], []
    for period in periods:
        history = Period("history", frame.index.min(), period.start - HOUR)
        fitted = copy.deepcopy(model).fit(frame, target, history)
        origins = period.origins(frame, 3)
        predictions.append(fitted.predict(frame, origins))
        labels.append(label_grid(frame, origins, target))
    return entry["model"], np.concatenate(predictions)[:, :, 0], np.concatenate(labels)[:, :, 0]


def main() -> None:
    settings = get_settings()
    config = TrainConfig()
    frame = prepare(open_store(settings).read(WEATHER_FEATURES))
    test = test_period(frame, config.test_days)
    periods = [
        *validation_folds(
            frame, test.start, config.val_folds, config.val_fold_days, config.val_spacing_days
        ),
        *walk_forward_folds(test, config.folds),
    ]
    rows, done, total = [], {}, 0
    for rule in ALERT_RULES:
        if rule.metric not in done:
            done[rule.metric] = replay(
                frame, rule.metric, f"{settings.local_data_dir}/models", periods
            )
        model, forecast, actual = done[rule.metric]
        known = ~np.isnan(actual).any(axis=1) & ~np.isnan(forecast).any(axis=1)
        matches = np.vectorize(rule.matches, otypes=[bool])
        said, was = matches(forecast[known]), matches(actual[known])
        total = max(total, int(known.sum()))
        hour = counts(said, was)
        run = counts(said.any(axis=1), was.any(axis=1))
        rows.append(
            f"| {RULE_NAMES[rule.rule_id]} | {rule.operator} {rule.threshold:g} {rule.unit} "
            f"| {model} | {percent(int(was.any(axis=1).sum()), len(was))} "
            f"| {percent(run[0], run[0] + run[1])} | {percent(run[0], run[0] + run[2])} "
            f"| {percent(hour[0], hour[0] + hour[1])} | {percent(hour[0], hour[0] + hour[2])} |"
        )
        print(rows[-1], flush=True)
    spans = ", ".join(f"{p.start:%Y-%m-%d} to {p.end:%Y-%m-%d}" for p in periods)
    text = f"""# Alert quality

Written by `python scripts/evaluate_alerts.py`. {total:,} forecasts, one every 3 hours, over
periods the models had not seen: {spans}.

*Precision*: how often an alert was right. *Recall*: how many real hazards were announced.
"Next 24 h" asks whether the hazard happens at any time in the forecast; "exact hour" asks
for the right hour. `n/a`: the hazard was never forecast (precision) or never happened
(recall).

{HEADER}
""" + "\n".join(rows) + "\n"
    (ROOT / "docs" / "evaluation" / "alerts.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
