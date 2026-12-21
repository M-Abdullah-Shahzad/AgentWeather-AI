"""Command line for the pipelines (used locally, in Docker and in GitHub Actions).

    python -m agentweather.cli check-config            # loaded settings, secrets as set/unset
    python -m agentweather.cli collect                 # one live collection, summary only
    python -m agentweather.cli check-hopsworks         # read-only Feature Store check
    python -m agentweather.cli check-groq              # free plan and models (no tokens)
    python -m agentweather.cli ingest                  # hourly run: raw → features → labels
    python -m agentweather.cli backfill --start 2025-12-01 --end 2026-12-01
    python -m agentweather.cli backfill --fill-gaps --days 30
    python -m agentweather.cli check-gaps --days 30    # read-only: hours with no raw data
    python -m agentweather.cli train [--fast]          # tune, select, evaluate, save models

Output never contains credential values or raw source error messages (which can
include request URLs); source status is reduced to its category.
"""

import argparse
import json
import logging
import sys
from datetime import date

import pandas as pd

from agentweather.config import Settings

SECRET_FIELDS = {
    "openweather_api_key",
    "aqicn_api_token",
    "hopsworks_api_key",
    "groq_api_key",
    "gh_dispatch_token",
}


def _plain(value: object) -> object:
    getter = getattr(value, "get_secret_value", None)
    return getter() if callable(getter) else value


def describe_settings(s: Settings) -> dict[str, str]:
    """Setting name -> printable value; secrets become 'set' / 'unset'."""
    out: dict[str, str] = {}
    for name in type(s).model_fields:
        value = _plain(getattr(s, name))
        if name in SECRET_FIELDS:
            out[name] = "set" if value else "unset"
        else:
            out[name] = "" if value is None else str(value)
    return out


def status_category(status: str) -> str:
    """'error: HTTPError ... ?appid=...' -> 'error'. Drops details that may hold secrets."""
    return status.split(":", 1)[0].strip()


def cmd_check_config(s: Settings) -> int:
    for name, value in describe_settings(s).items():
        print(f"{name}={value}")
    if s.city_lat is None or s.city_lon is None:
        print("WARNING: CITY_LAT / CITY_LON are not set; 'collect' will fail.", file=sys.stderr)
        return 1
    return 0


def cmd_collect(s: Settings) -> int:
    from agentweather.features.fusion import fuse
    from agentweather.ingestion.collect import collect_live

    c = collect_live(s)
    for name, status in c.status.items():
        print(f"source {name}: {status_category(status)}")
    if not c.frames:
        print("no source returned data", file=sys.stderr)
        return 1
    fused = fuse(c.frames)
    print(f"fused rows={len(fused)} columns={len(fused.columns)}")
    return 0


def _store(s: Settings):
    from agentweather.feature_store.factory import open_store

    return open_store(s)


def print_report(report) -> None:
    print(f"run_id={report.run_id} mode={report.mode} status={report.status}")
    for name, st in sorted(report.source_status.items()):
        print(f"source {name}: {status_category(st)}")
    print(
        f"rows raw={report.rows_raw} features={report.rows_features} targets={report.rows_targets}"
    )
    print(
        f"window missing_hours={report.window_missing_hours} "
        f"delayed_hours={report.window_delayed_hours}"
    )
    if report.nulled_values:
        print(f"out-of-range values set to missing: {report.nulled_values}")
    if report.mode == "hourly":
        from agentweather.pipelines.core import FEATURE_LAG

        print(f"feature_hour={report.run_hour - FEATURE_LAG:%Y-%m-%dT%H:00Z}")
        latency = "timed out" if report.visibility_timed_out else f"{report.visibility_latency_s}s"
        print(f"raw write-to-read visibility: {latency}")
    for note in report.notes:
        print(f"note: {note}")


def cmd_check_hopsworks(s: Settings) -> int:
    from agentweather.feature_store.store import HopsworksStore

    for key, value in HopsworksStore(s).check().items():
        print(f"{key}: {value}")
    return 0


def cmd_check_groq(s: Settings) -> int:
    from agentweather.agents.groq_free import verify_free_plan

    active = verify_free_plan(s)
    print("plan: free")
    for model in (s.llm_model, s.llm_fallback_model):
        print(f"{model}: {'active' if model in active else 'not available'}")
    return 0 if {s.llm_model, s.llm_fallback_model} <= active else 1


def cmd_ingest(s: Settings) -> int:
    from agentweather.pipelines.hourly import run_hourly

    report = run_hourly(s, _store(s))
    print_report(report)
    return 1 if report.status == "no_data" else 0


def cmd_backfill(s: Settings, args: argparse.Namespace) -> int:
    from agentweather.pipelines.backfill import fill_gaps_range, run_backfill

    store = _store(s)
    if args.fill_gaps:
        span = fill_gaps_range(store, args.days)
        if span is None:
            print(f"no gaps in the last {args.days} days before the backfill cutoff")
            return 0
        start, end = span
    else:
        start, end = args.start, args.end
    print(f"backfill {start} .. {end}")
    report = run_backfill(s, store, start, end)
    print_report(report)
    return 0


def cmd_check_gaps(s: Settings, days: int) -> int:
    from agentweather.feature_store.schemas import RAW_OBSERVATIONS
    from agentweather.features.schema import TS
    from agentweather.ingestion.collect import history_cutoff
    from agentweather.pipelines.quality import gap_ranges

    now = pd.Timestamp.now(tz="UTC").floor("h")
    start = now - pd.Timedelta(days, unit="D")
    raw = _store(s).read(RAW_OBSERVATIONS, start, now)
    present = set(pd.to_datetime(raw[TS], utc=True)) if not raw.empty else set()
    gaps = gap_ranges(present, start, now)
    print(
        f"readable raw hours {len(present)} of {days * 24 + 1}; backfill cutoff {history_cutoff()}"
    )
    for first, last, n in gaps:
        print(f"gap {first:%Y-%m-%d %H:00} .. {last:%Y-%m-%d %H:00} UTC ({n} h)")
    if not gaps:
        print("no gaps")
    return 0


def cmd_train(s: Settings, args: argparse.Namespace) -> int:
    from pathlib import Path

    from agentweather.feature_store.schemas import WEATHER_FEATURES
    from agentweather.training.artifacts import save_run
    from agentweather.training.metrics import primary
    from agentweather.training.pipeline import TrainConfig, run_training

    logging.getLogger("agentweather.training").setLevel(logging.INFO)
    store = _store(s)
    features = store.read(WEATHER_FEATURES)
    if args.days:
        start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(args.days, unit="D")
        features = features[features["ts"] >= start]
    print(f"training on {len(features)} feature rows")
    config = TrainConfig(fast=args.fast, sarimax=not args.no_sarimax, lstm=not args.no_lstm)
    if args.targets:
        config.targets = tuple(args.targets.split(","))
    result = run_training(features, config)
    out = save_run(result, features, Path(s.local_data_dir) / "models" / "runs")
    from agentweather.training.explainability import explain_latest_forecast, save_explanation
    from agentweather.training.models.tabular import TabularForecaster
    from agentweather.training.registry import open_model_registry, promotion_metric
    from agentweather.training.results import store_results

    # Explanations first, so the registered artifact folder includes them
    for name, tr in result.results.items():
        if isinstance(getattr(tr.model, "base", tr.model), TabularForecaster):
            explanation = explain_latest_forecast(tr.model, features)
            path = save_explanation(explanation, out / name / "explanation.json")
            print(f"explanation {name}: {path}")
    registry = open_model_registry(s, Path(s.local_data_dir) / "models")
    for name, tr in result.results.items():
        meta = json.loads((out / name / "metadata.json").read_text(encoding="utf-8"))
        score = tr.validation_relative[tr.selected]
        decision = registry.promote(
            name,
            tr.selected,
            promotion_metric(primary(tr.target)),
            score,
            out,
            meta,
            same_folds=tr.validation_relative,
        )
        if hasattr(decision, "to_dict"):
            decision = decision.to_dict()
        print(
            f"registry {name}: {'promoted' if decision['promoted'] else 'kept'} "
            f"(score={score:.3f} of persistence; {decision['reason']})"
        )
    store_results(store, out)
    for name, tr in result.results.items():
        metric = primary(tr.target)
        value = tr.test[tr.selected].overall[metric]
        print(f"{name}: {tr.selected} (test {metric}={value:.3f})")
    print(f"artifacts: {out}")
    return 0


def cmd_agents(s: Settings, refresh: bool = False) -> int:
    from agentweather.agents.graph import run_weather_graph

    state = run_weather_graph(s, _store(s), refresh=refresh)
    print(
        f"agent_run={state['run_id']} forecasts={len(state['forecasts'])} "
        f"alerts={len(state['alerts'])} report={'yes' if state.get('report') else 'no'} "
        f"drift={state['drift_detected']}"
    )
    for note in state.get("monitoring_notes", []):
        print(f"monitoring note: {note}")
    # Everything else was saved; the exit code makes a partial run visible to the scheduler
    return 1 if state.get("failed_metrics") else 0


def _date(text: str) -> date:
    return date.fromisoformat(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentweather")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config")
    sub.add_parser("collect")
    sub.add_parser("check-hopsworks")
    sub.add_parser("check-groq")
    sub.add_parser("ingest")
    bf = sub.add_parser("backfill")
    bf.add_argument("--start", type=_date)
    bf.add_argument("--end", type=_date)
    bf.add_argument("--fill-gaps", action="store_true")
    bf.add_argument("--days", type=int, default=30)
    gaps = sub.add_parser("check-gaps")
    gaps.add_argument("--days", type=int, default=30)
    agents = sub.add_parser("agent-run")
    agents.add_argument(
        "--refresh", action="store_true", help="write alerts and the report again now"
    )
    tr = sub.add_parser("train")
    tr.add_argument("--fast", action="store_true", help="small grids (smoke runs)")
    tr.add_argument("--targets", help="comma-separated subset, e.g. aqi,temperature_c")
    tr.add_argument("--days", type=int, help="only the most recent N days of history")
    tr.add_argument("--no-sarimax", action="store_true")
    tr.add_argument("--no-lstm", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "backfill" and not args.fill_gaps and not (args.start and args.end):
        parser.error("backfill needs --start and --end, or --fill-gaps")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # Source-failure warnings can quote request details; the per-source status
    # printed by each command reports failures without them.
    logging.getLogger("agentweather.ingestion").setLevel(logging.ERROR)
    s = Settings()
    commands = {
        "check-config": lambda: cmd_check_config(s),
        "collect": lambda: cmd_collect(s),
        "check-hopsworks": lambda: cmd_check_hopsworks(s),
        "check-groq": lambda: cmd_check_groq(s),
        "ingest": lambda: cmd_ingest(s),
        "backfill": lambda: cmd_backfill(s, args),
        "check-gaps": lambda: cmd_check_gaps(s, args.days),
        "train": lambda: cmd_train(s, args),
        "agent-run": lambda: cmd_agents(s, args.refresh),
    }
    try:
        return commands[args.command]()
    except RuntimeError as exc:  # configuration problems (e.g. missing Hopsworks settings)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
