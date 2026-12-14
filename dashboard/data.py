"""Cached dashboard data accessors for the HTTP API and local analytics artifacts."""

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

from agentweather.config import get_settings
from agentweather.feature_store.factory import open_store
from agentweather.feature_store.schemas import WEATHER_FEATURES

API_TIMEOUT_SECONDS = 8


def _api_url() -> str:
    return os.environ.get("AGENTWEATHER_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _get_json(path: str) -> Any:
    try:
        response = requests.get(f"{_api_url()}{path}", timeout=API_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"AgentWeather API request failed ({path})") from exc
    return response.json()


@st.cache_data(ttl=300)
def load_forecasts() -> list[dict]:
    return _get_json("/api/v1/forecasts?limit=1000")


@st.cache_data(ttl=300)
def load_alerts() -> list[dict]:
    return _get_json("/api/v1/alerts?limit=1000")


@st.cache_data(ttl=300)
def load_latest_report() -> dict | None:
    return _get_json("/api/v1/reports/latest")


@st.cache_data(ttl=300)
def load_drift_events() -> list[dict]:
    return _get_json("/api/v1/monitoring/drift?limit=1000")


@st.cache_data(ttl=300)
def load_agent_calls() -> list[dict]:
    return _get_json("/api/v1/agents/calls?limit=1000")


@st.cache_data(ttl=300)
def load_agent_failures() -> list[dict]:
    return _get_json("/api/v1/agents/failures?limit=1000")


@st.cache_data(ttl=900)
def load_features(days: int = 30) -> pd.DataFrame:
    settings = get_settings()
    store = open_store(settings)
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days, unit="D")
    if not isinstance(start, pd.Timestamp) or not isinstance(end, pd.Timestamp):
        raise RuntimeError("could not construct a feature-store time range")
    return store.read(WEATHER_FEATURES, start, end)


@st.cache_data(ttl=900)
def load_model_reports() -> list[dict]:
    root = Path(get_settings().local_data_dir) / "models" / "runs"
    reports = []
    for path in sorted(root.glob("*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for target, result in report.get("targets", {}).items():
            selected = result.get("selected")
            metrics = result.get("test", {}).get(selected, {}).get("overall", {})
            baseline = result.get("test", {}).get("persistence", {}).get("overall", {})
            if selected and metrics:
                reports.append(
                    {
                        "run_id": report.get("run_id", path.parent.name),
                        "target": target,
                        "model": selected,
                        "rmse": metrics.get("rmse"),
                        "mae": metrics.get("mae"),
                        "r2": metrics.get("r2"),
                        "baseline_rmse": baseline.get("rmse"),
                    }
                )
    return reports


@st.cache_data(ttl=900)
def load_explanations() -> list[dict]:
    root = Path(get_settings().local_data_dir) / "models" / "runs"
    reports = sorted(root.glob("*/report.json"))
    if not reports:
        return []
    run_root = reports[-1].parent
    explanations = []
    for path in sorted(run_root.glob("*/explanation.json")):
        explanations.append(json.loads(path.read_text(encoding="utf-8")))
    return explanations
