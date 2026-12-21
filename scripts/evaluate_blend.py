"""Does the blend with the current value beat "no change" in the first hours?

Uses the replayed forecasts of scripts/evaluate_alerts.py (each model refitted every 30 days
on earlier data only). The first year chooses the blend, the second year measures it,
without the days on which training validated the models. Two ways to blend are compared:
one share of the current value that decays with the hours ahead (artifacts.METHOD 2), and
a share for each hour ahead (METHOD 3, models/blend.py).

    python scripts/evaluate_blend.py --cache DIR   # DIR as given to evaluate_alerts.py;
                                                   # writes docs/evaluation/blend.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_alerts import CHOOSING, DAY, MEASURING, PERIOD  # noqa: E402

from agentweather.config import get_settings  # noqa: E402
from agentweather.feature_store.factory import open_store  # noqa: E402
from agentweather.feature_store.schemas import WEATHER_FEATURES  # noqa: E402
from agentweather.training.dataset import HORIZONS, HOUR, Period, prepare  # noqa: E402
from agentweather.training.inference import load_champion  # noqa: E402
from agentweather.training.models.blend import SHARES, blend, decaying  # noqa: E402
from agentweather.training.targets import BY_NAME  # noqa: E402

TARGETS = (
    "aqi",
    "temperature_c",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "rain_probability",
    "precip_mm",
)
# The single decaying share that METHOD 2 chose from
DECAYING = [(0.0, 1.0)] + [(w / 10, d) for w in range(1, 11) for d in (1, 2, 4, 8, 16)]
SHOWN = (1, 6, 24)


def replayed(name: str, root: str, cache: Path, frame: pd.DataFrame, periods: list[Period]):
    """(model, now, actual, choosing, measuring) from the cache, filling it if needed."""
    from evaluate_alerts import replay

    replay(frame, name, root, periods, cache)
    saved = dict(np.load(cache / f"{name}.npz"))
    _, entry = load_champion(root, name)
    origins = pd.DatetimeIndex(saved["origin"], tz="UTC")
    validated = np.zeros(len(origins), dtype=bool)
    for label, (start, stop) in entry["metadata"]["periods"].items():
        if label.startswith("val"):
            validated |= (origins >= pd.Timestamp(start) - DAY) & (
                origins <= pd.Timestamp(stop) + DAY
            )
    actual = saved["actual"]
    known = ~np.isnan(actual[:, :, 0]).any(axis=1) & ~np.isnan(saved["model"][:, :, 0]).any(axis=1)
    first = saved["period"] < CHOOSING
    starts = sorted({f"{h:02d}" for h in origins.hour})
    return saved["model"], saved["now"], actual, known & first, known & ~first & ~validated, starts


def errors(pred: np.ndarray, actual: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Mean squared error for each hour ahead (the Brier score, for the rain chance)."""
    return np.nanmean((pred[rows, :, 0] - actual[rows, :, 0]) ** 2, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    cache = parser.parse_args().cache
    settings = get_settings()
    root = f"{settings.local_data_dir}/models"
    frame = prepare(open_store(settings).read(WEATHER_FEATURES))
    end, n = frame.index.max(), CHOOSING + MEASURING
    periods = [
        Period(f"p{i}", end - PERIOD * (n - i) + HOUR, end - PERIOD * (n - i - 1))
        for i in range(n)
    ]
    rows = []
    for name in TARGETS:
        target = BY_NAME[name]
        model, now, actual, first, second, starts = replayed(name, root, cache, frame, periods)

        def mse(shares, sample, model=model, now=now, actual=actual, target=target):
            return errors(blend(model, now, shares, target), actual, sample)

        one = min(DECAYING, key=lambda s: mse(decaying(*s), first).mean())
        by_hour = {share: mse(np.full(len(HORIZONS), share), first) for share in SHARES}
        each = np.array(
            [min(SHARES, key=lambda s, h=h: by_hour[s][h]) for h in range(len(HORIZONS))]
        )
        ways = {
            "model alone": np.zeros(len(HORIZONS)),
            "no change": np.ones(len(HORIZONS)),
            "one decaying share": decaying(*one),
            "share per hour": each,
        }
        brier = target.kind == "probability"
        for way, shares in ways.items():
            e = mse(shares, second)
            e = e if brier else np.sqrt(e)
            overall = e.mean() if brier else float(np.sqrt(np.mean(e**2)))
            cells = " | ".join(f"{e[h - 1]:.3g}" for h in SHOWN)
            rows.append(f"| {name} | {way} | {cells} | {overall:.3g} |")
        print(*rows[-4:], sep="\n", flush=True)
    measured = int(second.sum())
    header = " | ".join(f"{h} h" for h in SHOWN)
    text = f"""# Blend with the current value

Written by `python scripts/evaluate_blend.py --cache DIR`. {measured:,} forecasts, one every
3 hours, from {periods[CHOOSING].start:%Y-%m-%d} to {periods[-1].end:%Y-%m-%d}, without the
days on which training validated the models. Every model was refitted each 30 days on
earlier data only. Each blend was chosen on the year before
({periods[0].start:%Y-%m-%d} to {periods[CHOOSING - 1].end:%Y-%m-%d}).

Error by hour ahead: RMSE in the target's unit; Brier score for the rain chance. Lower is
better. *No change* repeats the value observed at the forecast time.

Forecasts start at {", ".join(starts)}:00 UTC. On winter days OpenWeather, the first source of
air quality, often drops by 60 to 150 index points from 06:00 to 07:00 UTC, so the error one hour
ahead depends on these start hours. Compare ways of forecasting within one table, not across runs.

| Target | Forecast | {header} | All 24 hours |
|---|---|{"---|" * len(SHOWN)}---|
{chr(10).join(rows)}
"""
    (ROOT / "docs" / "evaluation" / "blend.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
