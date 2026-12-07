# AgentWeather — Project Plan

24-hour-ahead forecasts for six weather and air-quality metrics, built on a serverless stack (Hopsworks, GitHub Actions, Streamlit Community Cloud) with a LangGraph agent layer on top.

---

## 1. Scope

| Metric | Model output column(s) | Unit |
|---|---|---|
| Air Quality Index | `aqi` | US EPA AQI (0–500) |
| Temperature | `temperature_c` | °C |
| Precipitation | `precip_mm`, `rain_probability` | mm/h, 0–1 |
| Humidity | `humidity_pct` | % |
| UV Index | `uv_index` | index |
| Wind | `wind_speed_ms`, `wind_dir_deg` | m/s, degrees |

Wind direction is modelled as `sin`/`cos` components and converted back to degrees, so 359° and 1° count as neighbours.

---

## 2. Data sources

| Use | Source | Notes |
|---|---|---|
| Live weather | OpenWeather Current Weather API | Hourly via GitHub Actions |
| Live UV | OpenWeather One Call 3.0 (fallback: Open-Meteo) | One Call needs a free-tier subscription |
| Live pollutants | OpenWeather Air Pollution API | PM2.5, PM10, O₃, NO₂, SO₂, CO |
| Live AQI | AQICN feed API | Station-level US AQI |
| Historical weather (backfill) | Open-Meteo Archive API | OpenWeather's history API is paid; Open-Meteo is free and has the same variables |
| Historical pollutants (backfill) | OpenWeather Air Pollution History | Available from Nov 2020 |

**Fusion rule:** every source is floored to the hour (UTC). When two sources provide the same column, the higher-priority source wins and the others only fill its gaps (live: OpenWeather → Open-Meteo; backfill: OpenWeather pollution history → Open-Meteo air quality). `aqi_calc` is the US EPA AQI (2024 breakpoints) computed from the fused pollutant concentrations. The target `aqi` always equals `aqi_calc`, so training and live data share one definition. AQICN has no history, so its station value is kept as a separate feature (`aqi_aqicn`) instead of the target.

**Imputation** (every rule uses only past values, so training data is filled exactly as live data is at forecast time):
1. Gaps ≤ 3 h: carry the last observed value forward.
2. Gaps 3–24 h: temperature, humidity, UV and pollutants (daily cycle) take the value from 24 h earlier; wind, pressure and cloud cover carry the last value forward; precipitation is left missing.
3. Longer gaps: left missing; those rows are dropped from training.

An `imputed_flags` bitmask column records which fields were filled.

**Testing**
- Parsers: recorded sample payloads for each API, including missing keys (no `rain` key → 0 mm, AQICN `"-"` → missing, error status → `ApiError`).
- AQI: every EPA breakpoint boundary, gas unit conversion, out-of-scale cap, no-data case.
- Fusion: hour alignment, source priority, empty or failed sources skipped.
- Imputation: short / medium / long gaps, no use of future values, gaps at the newest hours, per-column strategies, flag bitmask.
- Security: API keys are redacted from error messages, logs and source status; settings never print keys.
- Time handling: AQICN local time → UTC; backfill never stores provisional or future hours.
- Smoke run: 14 days of real Open-Meteo history through fuse → impute → features.

---

## 3. Feature Store design (Hopsworks)

| Feature group | Primary key / event time | Contents |
|---|---|---|
| `raw_observations` v1 | `source`, `ts` | Untouched API payloads, flattened |
| `weather_features` v1 | `ts` | Fused + imputed values, time features (hour, dow, month, cyclical sin/cos), lags (1, 3, 6, 24 h), rolling means/std (3, 6, 24 h), rate of change, `target_*` = value shifted −24 h |
| `forecasts` v1 (**Forecast Ledger**) | `run_id`, `metric`, `target_ts` | Every forecast: run time, metric, horizon, value, model name/version, plus the shared graph state |
| `alerts` v1 | `alert_id` | Metric, level, audience (public / sensitive / outdoor workers), message, rule id |
| `weather_reports` v1 | `report_id` | News-style report text, model used, fallback flag |
| `agent_call_log` v1 | `call_id` | Agent, prompt, response, latency (ms), status, model |
| `agent_failure_log` v1 | `call_id` | Failed LLM calls: error type, message, fallback used |
| `drift_log` v1 | `event_id` | Time, metric, drift type (data/model), score, threshold, action taken |

**Feature view:** `weather_fv` v1 joins `weather_features` with labels `target_*`. Rows from the newest 24 h have no label, so they are used only for inference.

**Testing**
- Schema tests: every frame written to a feature group matches its declared columns, types and primary key (no nulls in keys, no duplicate `ts`).
- The Hopsworks client is mocked in unit tests; one integration test (skipped without `HOPSWORKS_API_KEY`) writes to and reads back from a `*_test` feature group.

---

## 4. Pipelines

### 4.1 Feature pipeline: `pipelines/feature_pipeline.py` (hourly)
Fetch → validate → fuse → impute → engineer → insert into `raw_observations` and `weather_features` → then run the agent graph.

**Testing:** end-to-end run with mocked APIs and a mocked feature store; idempotency (running the same hour twice gives one row); a source outage still produces a row.

### 4.2 Backfill: `pipelines/backfill.py` (one-off, manual dispatch)
Uses the same transformation code as the hourly pipeline, run over a date range (target: ≥ 12 months). It creates the 24 h-shifted targets.

**Testing:** the backfill and the hourly pipeline produce identical features for the same hour; date chunking has no gaps or overlaps; the target shift is exactly 24 h, with no leakage.

### 4.3 Training pipeline: `pipelines/training_pipeline.py` (daily + on drift)
- Read `weather_fv`; time-based split: train = all but the last 30 days, validation = last 30 days.
- Models per target:
  | Family | Model |
  |---|---|
  | Baseline | Persistence (value 24 h ago) |
  | Statistical | SARIMAX (daily seasonality, exogenous time features) |
  | Classical ML | Ridge and Random Forest |
  | Deep learning | LSTM (PyTorch, 48 h lookback window) |
- Metrics: RMSE, MAE, R² per target and per model, plus skill relative to the baseline.
- Registry: keep the best model per target. **A new model replaces the current one only if its validation RMSE is lower**; the decision is logged either way.
- SHAP values are computed for the tree/linear models and saved as a model artifact for the dashboard.

**Testing**
- Time split: every validation timestamp is later than every training timestamp.
- Each model trains and predicts on a small synthetic series with known structure and beats the persistence baseline on it.
- Metric functions are checked against hand-computed RMSE / MAE / R².
- Registry gate: a worse model is **not** promoted; a better one is; the decision is logged either way.
- Wind direction and rain probability outputs stay in range (0–360°, 0–1).

---

## 5. Agentic layer (LangGraph)

One `StateGraph`; its state is saved to the Forecast Ledger after every run.

```
START → load_state → forecast_agent → alert_agent ─┬─ (new alert or daily slot) → report_agent ─┐
                                                   └───────────────────────────────────────────┴→ drift_agent → persist_state → END
```

| Agent | Trigger | Behaviour | LLM? |
|---|---|---|---|
| **Forecast** | Hourly, after ingestion | Load latest features + best models, predict 24 h ahead, write to `forecasts` | No |
| **Alert** | Every run | Fixed threshold rules for all six metrics (e.g. AQI > 150, temp > 40 °C, UV ≥ 8, wind > 17 m/s, precip > 10 mm/h); LLM writes audience-specific text | Yes, with **template fallback** |
| **Weather Report** | Daily at 06:00 local, or after a new alert | News-style report from forecasts + alerts | Yes, with **template fallback** |
| **Drift** | Every run | Data drift: PSI/KS of the last 7 days of live features vs the training distribution. Model drift: rolling RMSE of matured forecasts ÷ validation RMSE. Crossing a threshold → log, notify, dispatch the training workflow | No |

**LLM resilience:** primary Groq model → fallback Groq model → deterministic template. Every attempt goes to `agent_call_log`; failures also go to `agent_failure_log`.

**Testing**
- Alert rules: a table-driven test per metric and threshold, for each of the three audiences.
- LLM fallbacks: a fake LLM that times out or errors → the backup model is tried, then the template; every attempt is logged with its status.
- Graph routing: the report runs after a new alert or in the daily slot and is skipped otherwise; the state is persisted at the end of every run.
- Drift: synthetic shifted data crosses the threshold and triggers a dispatch; unshifted data does not.

---

## 6. CI/CD (GitHub Actions)

| Workflow | Trigger | Job |
|---|---|---|
| `ci.yml` | Push / PR to `dev`, `staging`, `main` | Ruff + pytest |
| `feature-pipeline.yml` | `cron: '5 * * * *'` + manual | Ingest → features → agent graph |
| `training-pipeline.yml` | `cron: '30 2 * * *'`, `repository_dispatch: drift-detected`, manual | Train, evaluate, register |
| `backfill.yml` | Manual (`workflow_dispatch` with date range) | Historical backfill |

All secrets come from repository secrets. Actions are pinned to commit SHAs and each workflow gets least-privilege `permissions:`.

**Testing gates: nothing is pushed or merged unless the tests pass**

| Gate | Where | Blocks |
|---|---|---|
| `pre-push` hook (`.githooks/pre-push`) | Local machine | `git push` when `ruff check` or `pytest` fails |
| CI `lint-test` job | GitHub Actions | Marks the PR red |
| Branch protection on `dev`, `staging`, `main` | GitHub | Merging a PR until `lint-test` passes; direct pushes; also applies to admins |

Every PR uses the template in `.github/pull_request_template.md`, which has a required **Testing** section.

---

## 7. Dashboard (Streamlit Community Cloud)

| Tab | Content |
|---|---|
| **Forecast** | 24 h charts for all six metrics + the news-style report |
| **Agent Activity** | Live alerts by audience, recent agent runs, latency |
| **EDA** | Distributions, seasonality, correlations, missing-data map |
| **Explainability** | SHAP summary + per-forecast waterfall |
| **Monitoring** | Drift events, drift scores vs thresholds, model metrics history, failed LLM calls |

**Testing:** Streamlit `AppTest` runs every tab with fixture data and checks that it renders without exceptions; data-loading functions are unit-tested; the deployed URL gets a manual check on each `main` release.

---

## 8. Branching strategy

```
feature/<name> ──► dev ──► staging ──► main
```

- `main`: production; the deployed dashboard and scheduled workflows run from here.
- `staging`: release candidate; verify the full pipeline end to end.
- `dev`: integration branch; every feature PR targets `dev`.
- `feature/*`, `fix/*`, `docs/*`: short-lived, branched from `dev`.

Scheduled workflows run on the default branch (`main`) only.

---

## 9. Milestones

| # | Branch | Deliverable | Testing (must pass before merge) |
|---|---|---|---|
| M0 | `feature/setup` | Repo, environment, plan, README, diagrams ✅ | Config tests, lint |
| M1 | `feature/ingestion` | API clients, fusion, imputation, feature engineering | Parser, AQI, fusion, imputation, feature/target tests + real-data smoke run |
| M2 | `feature/feature-store` | Hopsworks feature groups, hourly pipeline, backfill | Schema tests, mocked pipeline run, idempotency, backfill/live parity |
| M3 | `feature/eda` | EDA notebook + findings for the report | Notebook executes top to bottom in CI |
| M4 | `feature/training` | Baseline, SARIMAX, Ridge/RF, LSTM, evaluation, registry gate, SHAP | Split, metric, per-model and registry-gate tests |
| M5 | `feature/agents` | LangGraph graph, four agents, LLM fallbacks, all logs | Alert-rule tables, fallback chain, routing, drift trigger |
| M6 | `feature/cicd` | GitHub Actions workflows, drift → training dispatch | Workflow lint (actionlint), dry-run via `workflow_dispatch` |
| M7 | `feature/dashboard` | Streamlit app, deployed publicly | `AppTest` per tab with fixture data |
| M8 | `docs/report` | Final report: data sources, imputation, models, issues and fixes, agent performance | Links and figures checked |

---

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Free-tier API rate limits / downtime | Retries with backoff (tenacity); imputation; raw payloads kept |
| OpenWeather history is paid | Backfill from Open-Meteo + OWM air-pollution history; documented in the report |
| Groq quota / outages | Fallback model → deterministic templates; all failures logged |
| GitHub cron delays (can lag 10–30 min) | Pipelines are idempotent and keyed on the hour |
| Hopsworks free-tier limits | Small feature groups, online store disabled where it isn't needed |
| LSTM training time in Actions | CPU-sized network, early stopping, capped epochs |

---

## 11. Inputs needed

- City name + coordinates
- `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY` + project name, `GROQ_API_KEY`
- A fine-grained GitHub token (`GH_DISPATCH_TOKEN`, Actions: write) so the Drift Agent can trigger retraining
