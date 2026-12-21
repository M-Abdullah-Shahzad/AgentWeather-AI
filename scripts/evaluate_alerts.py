"""How good are the hazard alerts, and at which forecast value should each one warn?

Replays the champions' forecasts over the last two years, refitting every model on the
data before each 30-day period, so no forecast used its own future. The first year chooses
each rule's trigger: best F1 score for "does the hazard happen in the next 24 hours?",
among triggers that are right at least half the time. The second year measures the alerts,
without the days on which training validated the models: those chose the model settings.

    python scripts/evaluate_alerts.py            # about 30 minutes; writes
                                                 # docs/evaluation/alerts.md

`--cache DIR` keeps the forecasts, so the rules can be changed and judged again in seconds.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentweather.agents.rules import ALERT_RULES, RULE_NAMES, AlertRule  # noqa: E402
from agentweather.config import get_settings  # noqa: E402
from agentweather.feature_store.factory import open_store  # noqa: E402
from agentweather.feature_store.schemas import WEATHER_FEATURES  # noqa: E402
from agentweather.training.dataset import HOUR, Period, label_grid, prepare  # noqa: E402
from agentweather.training.inference import load_champion  # noqa: E402
from agentweather.training.models.baselines import Persistence  # noqa: E402
from agentweather.training.models.blend import HorizonBlend, blend  # noqa: E402
from agentweather.training.targets import BY_NAME  # noqa: E402

PERIOD = pd.Timedelta(30, unit="D")
DAY = pd.Timedelta(24, unit="h")
CHOOSING, MEASURING = 12, 12  # periods
MIN_EVENTS = 20  # forecasts with the hazard in the first year; fewer cannot place a trigger
MIN_PRECISION = 0.5  # people stop reading alerts that are usually wrong
# Candidate triggers, from the hazard limit towards ordinary values
CANDIDATES = {
    "aqi_unhealthy": np.arange(150, 99, -5),
    "extreme_heat": np.arange(40, 35.9, -0.5),
    "heavy_precipitation": (10, 8, 6, 5, 4, 3, 2.5, 2, 1.5, 1, 0.75, 0.5, 0.3, 0.2),
    "rain_likely": np.arange(0.6, 0.049, -0.05),
    "high_humidity": np.arange(90, 79, -1),
    "low_humidity": np.arange(20, 31, 1),
    "extreme_uv": np.arange(8, 5.9, -0.25),
    "extreme_cold": np.arange(-10, -5.9, 0.5),
    "strong_wind": np.arange(17, 7.9, -1),
}
COLUMNS = (
    "Hazard",
    "Hazard limit",
    "Warns at a forecast of",
    "Hazard happened",
    "Precision",
    "Recall",
    "Precision without trigger",
    "Recall without trigger",
)


def replay(frame: pd.DataFrame, name: str, root: str, periods: list[Period], cache: Path | None):
    """(forecasts, observations, usable for choosing, usable for measuring, origins) for
    every third hour."""
    target = BY_NAME[name]
    champion, entry = load_champion(root, name)
    weight, decay_h, model = 0.0, 1.0, champion
    if isinstance(champion, HorizonBlend):
        weight, decay_h, model = champion.weight, champion.decay_h, champion.base
    about = json.dumps(
        [entry["model"], model.params(), str(periods[0].start), str(periods[-1].end)], default=str
    )
    path = cache / f"{name}.npz" if cache else None
    saved = dict(np.load(path)) if path and path.exists() else None
    if saved is None or str(saved["about"]) != about:
        parts: dict[str, list] = {"model": [], "now": [], "actual": [], "period": [], "origin": []}
        for i, period in enumerate(periods):
            history = Period("history", frame.index.min(), period.start - HOUR)
            origins = period.origins(frame, 3)
            fitted = copy.deepcopy(model).fit(frame, target, history)
            parts["model"].append(fitted.predict(frame, origins))
            now = Persistence().fit(frame, target, history)
            parts["now"].append(now.predict(frame, origins))
            parts["actual"].append(label_grid(frame, origins, target))
            parts["period"].append(np.full(len(origins), i))
            parts["origin"].append(origins.tz_convert(None).to_numpy("datetime64[ns]"))
        saved = {k: np.concatenate(v) for k, v in parts.items()} | {"about": about}
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **saved)
    forecast = blend(saved["model"], saved["now"], weight, decay_h, target)[:, :, 0]
    actual = saved["actual"][:, :, 0]
    known = ~np.isnan(actual).any(axis=1) & ~np.isnan(forecast).any(axis=1)
    origins = pd.DatetimeIndex(saved["origin"], tz="UTC")
    validated = np.zeros(len(origins), dtype=bool)
    for label, (start, stop) in entry["metadata"]["periods"].items():
        if label.startswith("val"):  # with a day around it, as each forecast spans 24 hours
            validated |= (origins >= pd.Timestamp(start) - DAY) & (
                origins <= pd.Timestamp(stop) + DAY
            )
    first = saved["period"] < CHOOSING
    return (
        forecast[known],
        actual[known],
        first[known],
        (~first & ~validated)[known],
        origins[known],
    )


def days(rule: AlertRule, values: np.ndarray, limit: float) -> np.ndarray:
    """Whether any of each forecast's 24 hours is beyond `limit`."""
    extreme = values.min(axis=1) if rule.operator == "<" else values.max(axis=1)
    return np.array([rule._beyond(v, limit) for v in extreme])


def quality(said: np.ndarray, was: np.ndarray) -> tuple[float, float, float]:
    """(precision, recall, F1); NaN where nothing was said or nothing happened."""
    hits = int((said & was).sum())
    precision = hits / said.sum() if said.any() else float("nan")
    recall = hits / was.sum() if was.any() else float("nan")
    f1 = 2 * hits / (said.sum() + was.sum()) if said.any() or was.any() else float("nan")
    return precision, recall, f1


def percent(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{100 * value:.0f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    cache = parser.parse_args().cache
    settings = get_settings()
    frame = prepare(open_store(settings).read(WEATHER_FEATURES))
    end, n = frame.index.max(), CHOOSING + MEASURING
    periods = [
        Period(f"p{i}", end - PERIOD * (n - i) + HOUR, end - PERIOD * (n - i - 1))
        for i in range(n)
    ]
    rows, choices, done, rain, total = [], [], {}, {}, 0
    for rule in ALERT_RULES:
        if rule.metric not in done:
            done[rule.metric] = replay(
                frame, rule.metric, f"{settings.local_data_dir}/models", periods, cache
            )
        forecast, actual, first, second, origins = done[rule.metric]
        name = RULE_NAMES[rule.rule_id]
        was = days(rule, actual, 0.5 if rule.metric == "rain_probability" else rule.threshold)
        events = int(was[first].sum())
        if events >= MIN_EVENTS:
            scored = [
                (*quality(days(rule, forecast[first], c), was[first]), float(c))
                for c in CANDIDATES[rule.rule_id]
            ]
            # On equal scores the first candidate, the closest to the hazard limit, wins
            best = max((s for s in scored if s[0] >= MIN_PRECISION), key=lambda s: s[2])
            choices.append(f"| {name} | {events} | {best[3]:g} {rule.unit} | {best[2]:.2f} |")
        else:
            choices.append(f"| {name} | {events} | none: too few to choose from | – |")
        trigger = rule.threshold if rule.trigger is None else rule.trigger
        seen = was[second]
        precision, recall, _ = quality(days(rule, forecast[second], trigger), seen)
        before = quality(days(rule, forecast[second], rule.threshold), seen)
        total = max(total, int(second.sum()))
        limit = (
            "rain in the hour"
            if rule.metric == "rain_probability"
            else f"{rule.operator} {rule.threshold:g} {rule.unit}"
        )
        rows.append(
            f"| {name} | {limit} | {trigger:g} {rule.unit} | {percent(seen.mean())} "
            f"| {percent(precision)} | {percent(recall)} "
            f"| {percent(before[0])} | {percent(before[1])} |"
        )
        if rule.rule_id in ("heavy_precipitation", "rain_likely"):
            rain[rule.rule_id] = pd.DataFrame(
                {"was": seen, "said": days(rule, forecast[second], trigger)}, origins[second]
            )
        print(choices[-1], rows[-1], sep="\n", flush=True)
    both = rain["heavy_precipitation"].join(rain["rain_likely"], rsuffix="_rain", how="inner")
    covered = both.loc[both["was"], "said_rain"].mean()
    text = f"""# Alert quality

Written by `python scripts/evaluate_alerts.py`. {total:,} forecasts, one every 3 hours, from
{periods[CHOOSING].start:%Y-%m-%d} to {periods[-1].end:%Y-%m-%d}. Every model was refitted each
30 days on earlier data only. Left out are the days on which training validated the models,
because the model settings were chosen on them.

*Precision*: how often an alert was right. *Recall*: how many real hazards were announced.
Both ask whether the hazard happens at any time in the next 24 hours. `n/a`: no alert was
given (precision) or the hazard never happened (recall).

| {" | ".join(COLUMNS)} |
{"|---" * len(COLUMNS)}|
{chr(10).join(rows)}

Heavy rain is beyond these models: they forecast that it will rain, not how hard. The general
rain alert was active for {percent(covered)} of the forecasts that were followed by heavy rain.

## How the triggers were chosen

A model forecasts the average of what may happen, so its values rarely reach the extremes the
weather reaches. Each alert therefore warns at a less extreme forecast, chosen for the best
balance of precision and recall (F1 score), among those right at least half the time, on the
year before the table above
({periods[0].start:%Y-%m-%d} to {periods[CHOOSING - 1].end:%Y-%m-%d}). At least {MIN_EVENTS}
forecasts with the hazard were needed.

| Hazard | Forecasts with the hazard | Best trigger | F1 score |
|---|---|---|---|
{chr(10).join(choices)}
"""
    (ROOT / "docs" / "evaluation" / "alerts.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
