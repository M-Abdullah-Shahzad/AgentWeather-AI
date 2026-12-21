"""Cached data for the dashboard.

With AGENTWEATHER_API_URL set (Docker Compose does), records come from the HTTP API.
Without it they are read straight from the configured Feature Store, so a single
Streamlit process is enough locally and on a free host.
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from agentweather.api.queries import WeatherQueries
from agentweather.config import get_settings
from agentweather.feature_store.factory import open_store
from agentweather.feature_store.schemas import AGENT_CALL_LOG, AGENT_FAILURE_LOG, WEATHER_FEATURES
from agentweather.training.results import evaluation_rows

API_TIMEOUT_SECONDS = 8


@st.cache_resource
def _store():
    return open_store(get_settings())


def _get_json(base_url: str, path: str, params: dict):
    try:
        response = requests.get(
            f"{base_url.rstrip('/')}/api/v1/{path}", params=params, timeout=API_TIMEOUT_SECONDS
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"AgentWeather API request failed ({path})") from exc
    return response.json()


def _fetch(path: str, query: str, **params):
    """Records from the API path, or from the WeatherQueries method of the same data."""
    base_url = os.environ.get("AGENTWEATHER_API_URL", "")
    if base_url:
        return _get_json(base_url, path, params)
    return getattr(WeatherQueries(_store()), query)(**params)


@st.cache_data(ttl=300, show_spinner="Loading the forecast")
def load_forecasts() -> list[dict]:
    """The newest agent run's forecasts."""
    return _fetch("forecasts", "forecasts", latest=True, limit=1000)


@st.cache_data(ttl=300, show_spinner=False)
def load_active_alerts() -> list[dict]:
    return _fetch("alerts", "alerts", active=True, limit=1000)


@st.cache_data(ttl=300, show_spinner=False)
def load_alerts() -> list[dict]:
    return _fetch("alerts", "alerts", limit=1000)


@st.cache_data(ttl=300, show_spinner=False)
def load_latest_report() -> dict | None:
    return _fetch("reports/latest", "latest_report")


@st.cache_data(ttl=300, show_spinner=False)
def load_drift_events() -> list[dict]:
    return _fetch("monitoring/drift", "drift_events", limit=1000)


@st.cache_data(ttl=300, show_spinner=False)
def load_agent_calls() -> list[dict]:
    return _fetch("agents/calls", "agent_calls", limit=1000)


@st.cache_data(ttl=300, show_spinner=False)
def load_agent_failures() -> list[dict]:
    return _fetch("agents/failures", "agent_failures", limit=1000)


@st.cache_data(ttl=300, show_spinner=False)
def load_quality() -> dict:
    return _fetch("monitoring/quality", "quality")


@st.cache_data(ttl=900, show_spinner="Loading observations")
def load_features(days: int = 30) -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC")
    if os.environ.get("AGENTWEATHER_API_URL", ""):
        start = end - pd.Timedelta(days, unit="D")
        rows = _fetch(
            "observations",
            "observations",
            start=start.isoformat(),
            end=end.isoformat(),
            limit=days * 24,
        )
        frame = pd.DataFrame(rows)
        return frame.assign(ts=pd.to_datetime(frame["ts"], utc=True)) if rows else frame
    return _store().read(WEATHER_FEATURES, end - pd.Timedelta(days, unit="D"), end)


def _runs_dir() -> Path:
    return Path(get_settings().local_data_dir) / "models" / "runs"


@st.cache_data(ttl=900, show_spinner=False)
def load_evaluations() -> list[dict]:
    """Every model's scores per training run. Runs made before results were stored in
    the Feature Store are read from their local report files."""
    rows = list(_fetch("models/evaluations", "evaluations", limit=1000))
    stored = {row["run_id"] for row in rows}
    for path in sorted(_runs_dir().glob("*/report.json")):
        if path.parent.name not in stored:
            frame = evaluation_rows(json.loads(path.read_text(encoding="utf-8")))
            rows += frame.astype(object).where(frame.notna(), None).to_dict("records")
    return rows


@st.cache_data(ttl=900, show_spinner=False)
def load_explanations() -> list[dict]:
    stored = _fetch("models/explanations", "explanations")
    if stored:
        return stored
    for run in sorted(_runs_dir().glob("*/"), reverse=True):
        files = sorted(run.glob("*/explanation.json"))
        if files:
            return [json.loads(path.read_text(encoding="utf-8")) for path in files]
    return []


def log_llm_attempts(calls: list[dict], failures: list[dict]) -> None:
    """Record the assistant's LLM calls next to the agents' own."""
    for spec, rows in ((AGENT_CALL_LOG, calls), (AGENT_FAILURE_LOG, failures)):
        if rows:
            _store().insert(spec, pd.DataFrame(rows))
    load_agent_calls.clear()
    load_agent_failures.clear()
