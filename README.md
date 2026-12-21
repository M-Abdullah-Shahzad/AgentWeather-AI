<div align="center">

# 🌦️ AgentWeather AI

**24-hour-ahead weather and air-quality forecasting on a serverless ML stack, with a LangGraph agent layer that forecasts, raises alerts, writes news-style reports and watches for drift.**

[![CI](https://github.com/M-Abdullah-Shahzad/AgentWeather-AI/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/M-Abdullah-Shahzad/AgentWeather-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Hopsworks](https://img.shields.io/badge/Feature%20Store-Hopsworks-1EB182)
![LangGraph](https://img.shields.io/badge/agents-LangGraph-1C3C3C)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

[Live Dashboard](#-dashboard) · [Architecture](#-architecture) · [Agents](#-agentic-layer) · [Quick Start](#-quick-start) · [Project Report](docs/REPORT.md) · [Project Plan](docs/PROJECT_PLAN.md)

</div>

---

## 📌 Overview

AgentWeather forecasts **six weather and air-quality metrics** for one city over the next 24 hours. When credentials and repository secrets are configured, GitHub Actions automates hourly data collection, scheduled model training, and forecast generation. The Streamlit dashboard can run locally or in Docker; no hosted dashboard is currently configured. Four agents in a single LangGraph graph turn forecasts into alerts and reports, and every decision they make is logged.

| Metric | Output | Unit |
|---|---|---|
| 🏭 Air Quality Index | `aqi` | US EPA AQI |
| 🌡️ Temperature | `temperature_c` | °C |
| 🌧️ Precipitation | `precip_mm`, `rain_probability` | mm/h, 0–1 |
| 💧 Humidity | `humidity_pct` | % |
| ☀️ UV Index | `uv_index` | index |
| 🌬️ Wind | `wind_speed_ms`, `wind_dir_deg` | m/s, ° |

## ✨ Features

- **Automated feature pipeline:** pulls data from OpenWeather, Open-Meteo and AQICN every hour, fuses and time-aligns the sources, fills gaps with a documented imputation strategy, and adds time, lag, rolling and rate-of-change features.
- **Historical backfill:** the same transformation code runs over past dates, with 24 h-shifted targets.
- **Multi-family modelling:** SARIMAX (statistical), Ridge, Random Forest and Gradient Boosting (classical ML) and an LSTM (deep learning), each benchmarked against three baselines using RMSE, MAE and R². The winner is blended with the current value, which makes the next few hours far more accurate.
- **Gated Model Registry:** a new model replaces the current one only if it scores better on validation.
- **Agentic layer:** Forecast, Alert, Weather Report and Drift agents share state through a Forecast Ledger.
- **Forecast confidence:** every forecast carries a confidence level and its typical error.
- **Partial failures:** a model that cannot be loaded is skipped and reported; the other forecasts still go out.
- **LLM fallbacks:** primary model → backup model → deterministic template, so the system still produces output when the LLM is unavailable. Only Groq's free plan is ever used.
- **Full observability:** forecast ledger, LLM call log, failure log and drift log, all stored in the Feature Store.
- **Explainability:** SHAP explanations for each forecast, shown on the dashboard.
- **Monitoring:** seasonal data drift that notices stuck sensors and unit errors, matured-forecast model drift, source freshness, missingness and physical-range checks.

## 🏗️ Architecture

![AgentWeather system architecture](docs/diagrams/system-architecture.svg)

| Layer | Technology |
|---|---|
| Data sources | OpenWeather (pollution), Open-Meteo (weather, UV, history), AQICN (station check) |
| Feature Store & Model Registry | Hopsworks |
| Modelling | statsmodels (SARIMAX), scikit-learn, PyTorch (LSTM) |
| Explainability | SHAP |
| Agents | LangGraph + Groq LLM API |
| Orchestration | GitHub Actions (hourly + daily cron, drift-triggered training) |
| Dashboard | Streamlit (local or Docker) |

## 🤖 Agentic Layer

![LangGraph agent run](docs/diagrams/agent-graph.svg)

| Agent | Runs | Responsibility |
|---|---|---|
| **Forecast Agent** | Hourly, after ingestion | Loads the latest features and best models, produces the 24 h forecast for every metric, writes it to the Forecast Ledger |
| **Alert Agent** | Every run | Applies hazard rules to all six metrics, warns at forecast values [chosen on past data](docs/evaluation/alerts.md), and writes alerts for the **general public**, **sensitive groups** and **outdoor workers** |
| **Weather Report Agent** | Daily from 06:00 local time, and after any new alert | Writes one news-style weather report from the forecasts and alerts |
| **Drift Agent** | Every run | Checks **data drift** (live features vs training features) and **model drift** (recent error vs validation error); above the threshold it logs the event, starts a training run and tells the team with a GitHub issue |

Run the graph after ingestion with `python -m agentweather.cli agent-run`. It writes
the 24-hour Forecast Ledger, audience-specific alerts, conditional daily/alert reports,
LLM attempt/failure logs, drift events, and the shared graph state to the configured
Feature Store. The deterministic alert/report templates remain available if both Groq
models fail or no Groq key is configured.

- **No stale forecasts:** the run stops if the newest feature row is older than
  `MAX_FEATURE_AGE_HOURS`.
- **No repeated alerts:** a hazard is announced when it appears, and again
  after `ALERT_REPEAT_HOURS` if it is still forecast. The daily report is written once,
  from 06:00 local time.
- **Drift:** live data is compared with the same season in the history
  ([how well that works](docs/evaluation/drift.md)). Retraining is
  requested when `DATA_DRIFT_RETRAIN_SIGNALS` signals drift together or one model's error
  passes its limit, at most once per `RETRAIN_COOLDOWN_HOURS`.

## 📊 Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard reads the configured Feature Store directly. To read through the HTTP API
instead (as Docker Compose does), set `AGENTWEATHER_API_URL`.

| Page | Shows |
|---|---|
| Forecast | Current hour and next 24 hours for every measure with its confidence, weather report, active alerts |
| Alerts and agents | Active hazards by audience, alert history, every AI call with its result and latency |
| Assistant | Questions answered only from the saved forecast, alerts and report; 10 per session and `ASSISTANT_DAILY_CALLS` per day |
| History | Daily averages, typical day, distribution and correlations for any measure |
| Why this forecast | SHAP influences behind the 24-hour-ahead forecast |
| Model quality | Selected models, model comparison and improvement across training runs |
| Drift | Input data checks, comparison with the AQICN station, data and model drift, retraining requests |

Times use `TIMEZONE` from `.env`. Light and dark themes are in `.streamlit/config.toml`.

## 🚀 Quick Start

**Prerequisites:** Python 3.13, Git, and free API keys for [OpenWeather](https://openweathermap.org/api), [AQICN](https://aqicn.org/api/), [Hopsworks](https://www.hopsworks.ai/) and [Groq](https://console.groq.com/).

```bash
git clone https://github.com/M-Abdullah-Shahzad/AgentWeather-AI.git
cd AgentWeather-AI

# Windows
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
# macOS / Linux
bash scripts/setup.sh
```

The setup script creates a `.venv`, installs every dependency and copies `.env.example` to `.env`. Fill in your keys and city:

```dotenv
CITY_NAME=...
CITY_LAT=...
CITY_LON=...
OPENWEATHER_API_KEY=...
AQICN_API_TOKEN=...
HOPSWORKS_API_KEY=...
HOPSWORKS_PROJECT=...
GROQ_API_KEY=...
```

For GitHub Actions, add the same keys as **repository secrets**. No GitHub token is needed.

All requirements files install the exact versions in `constraints.txt`.

## 🗄️ Feature Store (Hopsworks)

Feature groups: `raw_observations`, `weather_features` (one row per hour; the run at hour H serves the row for H − 1), `weather_targets` (24 h-ahead labels, written 24 h later) and `ingestion_log`. They're joined in the feature view `weather_fv`. Backfill and hourly ingestion share one transformation, so training and live inference use identical feature definitions. Design and quality rules: [docs/PROJECT_PLAN.md §3–4](docs/PROJECT_PLAN.md).

**Backend.** `FEATURE_STORE_BACKEND=local` (the default) stores the feature groups as Parquet files under `LOCAL_DATA_DIR` (`data/` locally, a named volume in Docker). It needs no account, and Open-Meteo needs no key, so everything below works with only `CITY_*` set. Set `FEATURE_STORE_BACKEND=hopsworks` to use the managed Feature Store. The scheduled GitHub workflow always does.

**1. Credentials** (optional for the local backend). In `.env` (local / Docker):

| Variable | Where to get it |
|---|---|
| `HOPSWORKS_API_KEY` | Hopsworks → Account settings → API keys |
| `HOPSWORKS_PROJECT` | Your Hopsworks project name |
| `OPENWEATHER_API_KEY` | openweathermap.org (free plan) |
| `AQICN_API_TOKEN` | aqicn.org/data-platform/token (optional) |
| `CITY_NAME`, `CITY_LAT`, `CITY_LON` | `Lahore`, `31.5204`, `74.3587` |

**2. Check the connection** (read-only):

```powershell
docker compose run --rm pipeline check-config
docker compose run --rm pipeline check-hopsworks
```

**3. Backfill history, then ingest hourly:**

```powershell
docker compose run --rm pipeline backfill --start 2025-12-01 --end 2026-12-07   # stops 5 days ago
docker compose run --rm pipeline ingest                                         # one hourly run
docker compose run --rm pipeline check-gaps --days 30                           # hours with no data
docker compose run --rm pipeline backfill --fill-gaps --days 30                 # close gaps older than 5 days
```

Without Docker, use `python -m agentweather.cli <command>` with the same arguments.

**4. Schedule it.** `.github/workflows/feature-pipeline.yml` runs `ingest` at minute 5 of every hour, and has a manual run with `ingest`, `check-hopsworks`, `check-gaps` and `backfill-fill-gaps`. It needs these settings on the repository:

```powershell
gh secret set HOPSWORKS_API_KEY
gh secret set OPENWEATHER_API_KEY
gh secret set AQICN_API_TOKEN
gh variable set HOPSWORKS_PROJECT --body "<your project>"
gh variable set CITY_NAME --body "Lahore"
gh variable set CITY_LAT --body "31.5204"
gh variable set CITY_LON --body "74.3587"
```

Optional variables: `HOPSWORKS_HOST` (self-hosted clusters), `VISIBILITY_TIMEOUT_SECONDS` (default 300) and `DELAY_GRACE_HOURS` (default 6). Secrets are passed only to the steps that run the pipeline, not to the dependency install.

GitHub runs scheduled workflows only from the default branch (`main`), so the hourly schedule starts when the workflow reaches `main`.

**Warm-up after go-live.** The backfill stops 5 days ago, because Open-Meteo's newest days are provisional. The first live hours therefore follow a gap: lag features fill in after about 24 h, and rows whose window is uncertain are marked incomplete, then repaired automatically. After 5 days, run `backfill --fill-gaps` to close the gap. `check-gaps` and the `window_missing_hours` value in `ingestion_log` show what's still missing.

**Verified on a live Hopsworks project** with `*_test` feature groups: backfill, hourly ingestion, agent runs, model promotion and read-back without duplicates. New rows were readable in about 2 seconds. Repeat the check with `RUN_HOPSWORKS_INTEGRATION=1 pytest tests/test_hopsworks_integration.py`; it deletes its groups afterwards.

**After an outage.** The next hourly run fetches the missing hours of the last 8 days from Open-Meteo and rewrites the last 24 hours of features, so forecasts continue at once. Older feature rows stay missing until `backfill --fill-gaps` runs.

## HTTP API

The FastAPI service reads forecasts and monitoring records from the configured
Feature Store. Start it locally with:

```powershell
uvicorn agentweather.api.app:app --host 127.0.0.1 --port 8000
```

`/health` is a liveness check; `/ready` checks Feature Store access. The read
endpoints are `/api/v1/forecasts`, `/api/v1/alerts`, `/api/v1/observations`,
`/api/v1/reports/latest`, `/api/v1/monitoring/drift`, `/api/v1/monitoring/quality`,
`/api/v1/models/evaluations`, `/api/v1/models/explanations`,
`/api/v1/agents/calls`, and `/api/v1/agents/failures`. List endpoints support
documented filters, time bounds, and a maximum `limit` of 1,000 (8,784 hours for
observations). An unknown filter value is an error (422). Interactive
API documentation is available at `/docs`.

The API is unauthenticated and is intended for local or trusted-network use.
Keep it bound to loopback or put an authenticated reverse proxy in front of it;
agent execution remains under pipeline scheduling and cannot be triggered by an
HTTP request.

## 🐳 Docker

Docker Compose runs the API, Streamlit dashboard, and one-shot pipeline from a
shared non-root application image. The API and dashboard are bound to loopback
only because the API has no authentication; put an authenticated reverse proxy
in front of them before exposing them beyond the local machine. Hopsworks remains
the managed Feature Store and GitHub Actions remains the scheduler. With the
default `FEATURE_STORE_BACKEND=local`, all three services share a named Parquet
volume; set it to `hopsworks` in `.env` to use the remote Feature Store instead.

**Security gate:** the newest Hopsworks release (5.3.1, 17 December 2026) and its `main` branch still have a dependency constraint that resolves
`fsspec` below 2025.12, while `pip-audit` reports `PYSEC-2026-4217` for that
compatible release. The fixed `fsspec` release is outside Hopsworks' declared
range. CI keeps failing the dependency audit until the upstream constraint is fixed or a
supported replacement is chosen; nothing is suppressed. The owner approved the 21 December 2026
release with this finding open: AgentWeather never opens the reference files it concerns.

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage build: `runtime` (slim, non-root) and `test` (adds pytest + ruff) |
| `docker-compose.yml` | `api`, `dashboard`, one-shot `pipeline`, and `test` (profile `test`) services |
| `docker-compose.dev.yml` | Development override: mounts local source so edits apply without rebuilding |
| `requirements-pipeline.txt`, `requirements-service.txt` | Image dependencies; Torch is omitted, so Docker training skips the optional LSTM family. Scheduled pipelines install `requirements-training.txt`, which adds CPU Torch |
| `.dockerignore` | Whitelist; `.env`, `.venv`, `.git` and data never enter the build |

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (WSL 2 backend on Windows) with Compose v2.24 or newer. Check with `docker compose version`.

**Environment:** copy `.env.example` to `.env` and fill it in (`Copy-Item .env.example .env`). The one-shot `pipeline` container receives it at run time; the API and dashboard get only the settings they use. It is never copied into an image.

All commands below run from the repository root in Windows PowerShell:

```powershell
# Build
docker compose build                       # application image
docker compose --profile test build        # application + test images

# Start the API and dashboard
docker compose up --build -d api dashboard
# Dashboard: http://127.0.0.1:8501
# API docs:  http://127.0.0.1:8000/docs
# Health:    http://127.0.0.1:8000/health and /ready

# Run a one-shot pipeline command
docker compose run --rm pipeline check-config   # settings shown only as set/unset
docker compose run --rm pipeline collect        # one live collection run

# Tests (ruff + pytest inside the container)
docker compose --profile test run --rm test

# Development: use local source without rebuilding
docker compose -f docker-compose.yml -f docker-compose.dev.yml run --rm pipeline collect
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build -d api dashboard
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile test run --rm test

# Logs and cleanup
docker compose logs api dashboard          # service logs
docker compose down --remove-orphans       # stop and remove containers and network
docker image rm agentweather-app:local agentweather-test:local
```

`run --rm` prints output directly and removes the container afterwards. To keep a container for `docker compose logs`, use `docker compose up pipeline` instead.

**Troubleshooting**

| Symptom | Fix |
|---|---|
| `error during connect ... docker_engine` | Docker Desktop isn't running. Start it and wait for "Engine running". |
| `CITY_LAT / CITY_LON are not set` | Fill `CITY_LAT` and `CITY_LON` in `.env`, or pass `-e CITY_LAT=... -e CITY_LON=...`. |
| `env_file ... required` / unknown `path` key | Compose is older than v2.24. Update Docker Desktop. |
| Code changes not picked up | Rebuild (`docker compose build`) or use the `docker-compose.dev.yml` override. |
| `source openweather: error` | Check the key in `.env`. Error details are hidden on purpose because they can contain the request URL. |
| Dashboard shows no forecasts | Run ingestion and agents against a configured local or Hopsworks Feature Store. |
| Slow first build | `hopsworks[python]` pulls pyarrow and deltalake. Later builds reuse the cached layer. |

## 🧪 Testing

```bash
ruff check .        # lint
pytest              # unit tests
pytest --cov=agentweather --cov-report=term-missing   # with coverage
docker compose --profile test run --rm test           # same checks inside Docker
```

| Part | What is tested |
|---|---|
| Ingestion | API payload parsers (incl. missing keys and error responses), retry behaviour |
| Features | EPA AQI breakpoints, source fusion priority, imputation rules, lag/rolling features, 24 h target shift (no leakage) |
| Feature Store | Feature-group schemas, idempotent hourly writes, backfill/live parity |
| Training | Time-based split, metrics, each model vs baseline, registry promotion gate |
| Agents | Alert rules and triggers, LLM fallback chain, graph routing, drift, models that fail, GitHub requests |
| Pipelines | Outage recovery, interrupted runs, delayed data |
| API | Every endpoint, filters, bounds, store failures |
| Dashboard | Streamlit `AppTest` for every page: with data, without data, and with the store unavailable |

**Quality gates:** a `pre-push` Git hook blocks pushes when lint or tests fail. Branch protection on `dev`, `staging` and `main` blocks merging until the CI jobs `lint-test`, `docker` and `dependency-audit` pass.

## 🗂️ Project Structure

```
AgentWeather-AI/
├── agentweather/            # Core Python package
│   ├── ingestion/           # OpenWeather, AQICN, Open-Meteo clients
│   ├── features/            # Fusion, imputation, feature engineering
│   ├── feature_store/       # Feature group specs, validation, Hopsworks adapter
│   ├── pipelines/           # Backfill, hourly ingestion, data quality
│   ├── training/            # Baseline, SARIMAX, Ridge/RF, LSTM, evaluation
│   ├── agents/              # LangGraph graph + four agents + LLM fallbacks
│   ├── monitoring/          # Drift detection & logging
│   └── config.py            # Settings loaded from .env
├── dashboard/               # Streamlit app
├── notebooks/               # EDA
├── tests/                   # Unit tests
├── docs/                    # Project plan, report, diagrams
├── scripts/                 # Environment setup
└── .github/workflows/       # CI + scheduled pipelines
```

## 🔁 CI/CD & Branching

| Workflow | Trigger | Purpose |
|---|---|---|
| `ci.yml` | Push / PR to `dev`, `staging`, `main` | Three required jobs: Ruff and tests, dependency audit, Docker build and container tests |
| `feature-pipeline.yml` | Hourly ingest, daily gap repair, manual | Ingest → features → labels → agent graph |
| `training-pipeline.yml` | Daily cron, Drift Agent, manual | Train, evaluate, register, run agents and save reports |

![Branching strategy](docs/diagrams/branching.svg)

Work happens on `feature/*` branches cut from **`dev`**. Each release candidate is promoted to **`staging`** for an end-to-end check, then to **`main`** (production). See [CONTRIBUTING.md](CONTRIBUTING.md).

## 🗺️ Roadmap

The implementation for ingestion, feature engineering, training, registry, monitoring,
agents, API, dashboard, automation and Compose is present and released to `main`.

- [x] Load the production Feature Store and Model Registry (21 December 2026).
- [x] Release to `main` (21 December 2026, with the owner's approval of the open `fsspec` finding).
- [ ] Resolve the Hopsworks `fsspec` security conflict without suppressing the audit (waiting for Hopsworks).
- [ ] Deploy the dashboard and publish its URL.

The exact release evidence and remaining external actions are recorded in
[`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md).

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">
Built by <a href="https://github.com/M-Abdullah-Shahzad">M. Abdullah Shahzad</a>
</div>
