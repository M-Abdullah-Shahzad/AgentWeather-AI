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
| Live UV | Open-Meteo | OpenWeather's One Call 3.0 is a subscription that needs a payment card; it is used only when `OPENWEATHER_ONE_CALL=true` |
| Live pollutants | OpenWeather Air Pollution History, then its spot reading, then Open-Meteo | The history endpoint comes first because the models are trained on it |
| Station AQI | AQICN feed API | Independent check of the calculated AQI, shown on the Drift page |
| Historical weather (backfill) | Open-Meteo Archive API | OpenWeather's history API is paid; Open-Meteo is free and has the same variables |
| Historical pollutants (backfill) | OpenWeather Air Pollution History | Available from Nov 2020 |

**Fusion rule:** every source is floored to the hour (UTC). When two sources provide the same column, the higher-priority source wins and the others only fill its gaps (weather: Open-Meteo first, because the archive models learn from is Open-Meteo's; pollution: OpenWeather history first; the same order live and in backfill). `aqi_calc` is the US EPA AQI (2024 breakpoints) computed from the fused pollutant concentrations. The target `aqi` always equals `aqi_calc`, so training and live data share one definition. AQICN has no history, so its station value is kept as a separate feature (`aqi_aqicn`) instead of the target.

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

Code: `agentweather/feature_store/` (specs, validation, backends) and `agentweather/pipelines/` (backfill, hourly, quality). Feature groups are offline with upsert on the primary key, so re-running an hour or a backfill range never creates duplicates.

**Backends** (`FEATURE_STORE_BACKEND`, chosen in `feature_store/factory.py`):
- **`hopsworks`:** the managed Feature Store. The scheduled GitHub workflow always uses it, because a runner's disk is discarded.
- **`local`** (default): one Parquet file per feature group version under `LOCAL_DATA_DIR/feature_store`, with the same validation, upsert and range-read behaviour. It needs no account, so Docker Compose, training, the API and the dashboard run without Hopsworks credentials.
  - Writes are single-writer: an exclusive lock file per group, then an atomic file replace, so readers never see a partial file.
  - Writes are readable immediately, so the delayed-data logic is only exercised by Hopsworks and `MemoryStore` tests.

**Sources without keys.** The live run always adds Open-Meteo weather and air quality, at lower priority than OpenWeather. It fills what OpenWeather lacks and keeps ingestion working with no API key. Each run re-fetches the previous 2 hours, so a missed run is filled by the next one.

| Feature group | Primary key / event time | Written | Contents |
|---|---|---|---|
| `raw_observations` v1 | `source`, `ts` | Every run | Each source's parsed values per hour (before fusion), out-of-range values nulled |
| `weather_features` v1 | `ts` | Once per hour | Fused + imputed values, time features, lags (1, 3, 6, 24 h), rolling mean/std (3, 6, 24 h), rate of change, `imputed_flags`, window quality (`window_*`) |
| `weather_targets` v1 | `ts` (feature hour) | 24 h later | `target_*` = observations at `ts + 24 h`, `target_imputed_flags` |
| `ingestion_log` v1 | `run_id` / `run_hour` | Every run | Source status (categories only), rows written, window quality, write-to-read visibility latency |
| `forecasts` v2 (**Forecast Ledger**) | `run_id`, `metric`, `target_ts` | M5 | Every forecast: run time, metric, horizon, value, confidence, typical error, model name/version, plus the shared graph state |
| `alerts` v1 | `alert_id` | M5 | Metric, level, audience (public / sensitive / outdoor workers), message, rule id |
| `weather_reports` v1 | `report_id` | M5 | News-style report text, model used, fallback flag |
| `agent_call_log` v2 | `call_id` | M5 | Agent, prompt, response, latency (ms), status, model, tokens and free-plan requests left |
| `agent_failure_log` v1 | `call_id` | M5 | Failed LLM calls and models that could not forecast: error type, message, fallback used |
| `drift_log` v2 | `event_id` | M5 | Time, metric, drift type (data/model), score, threshold, action taken |

The local Feature Store stores the same observability groups as per-group Parquet
files; each group is schema-fingerprinted and validated before upsert. `train`
records its validation-gated champion version and a durable promotion decision,
then writes a SHAP explanation for the selected tabular model's 24-hour output.
The monitoring helpers report seasonal data drift, recent forecast error drift,
input freshness, duplicate timestamps, missingness and physical-range violations.

**Why labels live in their own group.** A feature row the hourly run served with a complete window is never rewritten, so training sees exactly the features inference saw. Labels arrive 24 h later in `weather_targets`. A label is written only when its hour was observed, and each `target_*` value is blanked when any observation it depends on was imputed at the label hour (for example, the air source missed the hour while the weather source reported it). Otherwise a carried-forward value would become a label that equals the lag features and rewards persistence.

**Feature view:** `weather_fv` v1 = `weather_features` (model features only) left-joined with `weather_targets` on `ts`; labels are the `target_*` columns. `window_complete`, `imputed_flags` and `target_imputed_flags` are helper columns, returned with the data but never model inputs. Rows without a label yet (newest 24 h) are used only for inference.

**Schema validation.** Every frame is checked against its spec before writing: exact columns, fixed dtypes, non-null unique primary key, UTC whole-hour event times; a mismatch aborts the write. The `weather_features` columns are derived from `build_features()`.

**Schema versioning.** Hopsworks fixes a group's schema per version, and served rows are never rewritten, so any change goes into a new version:
- `SCHEMA_FINGERPRINTS` freezes the columns of every feature group, and the feature and label lists of `weather_fv`, per version.
- `TRANSFORM_FINGERPRINTS` freezes the feature values `build_features()` produces from a fixed input, so a change in how features are computed is caught even when the columns stay the same.

A change fails a test until the version is bumped and a new entry is added. Old entries stay.

**Testing**
- Schemas equal the `build_features` output; a changed schema or changed feature values fail until the version is bumped; validation rejects bad frames.
- `MemoryStore` (upsert semantics, optional write-to-read delay) stands in for Hopsworks in unit tests; the adapter is tested against a fake client (read retries, lookup errors, feature view deferral).

**Hopsworks behaviour: checked vs assumed.** Checked against the hopsworks 5.2.5 client source: `insert` defaults to upsert, `write_options={"wait_for_job": ...}`, `get_feature_group` returns `None` for a missing group, `get_or_create_feature_group` returns an unsaved group, and the signatures of `Query.join`, `get_or_create_feature_view` and `login`. Verified against a live project on `*_test` groups (15 December 2026): upserts replace changed values, time filters select the right hours, new rows are readable in about 2 s, and an hourly run takes about 5 minutes.
- One integration test (`RUN_HOPSWORKS_INTEGRATION=1`) writes to and reads back from `*_test` groups, re-inserts without duplicates, then deletes them.

---

## 4. Pipelines

Both pipelines run the same transformation (`pipelines/core.py`): raw rows → fuse (fixed source priority) → impute → `build_features` → feature rows and label rows. They differ only in which hours they process.

### 4.1 Hourly ingestion: `python -m agentweather.cli ingest` (`feature-pipeline.yml`, minute 5 of every hour)
The run at hour H serves the feature row for **F = H − 1**. Providers stamp readings with their measurement hour, so at H the current hour is often not observed yet, while a backfilled row always has its own hour. Serving H − 1 keeps live rows built from the same data as backfilled ones.

1. Collect live sources; upsert their rows into `raw_observations`.
2. Read the readable raw rows for the last 8 days and add this run's rows. A 7-day window covers every lag, rolling window and imputation chain; the extra day lets recent rows be repaired.
3. Classify each hour with no readable raw row:
   - **delayed:** a run logged writing it, or it is newer than any readable log and younger than `DELAY_GRACE_HOURS` (default 6)
   - **missing:** genuinely no data
4. Write the feature row for F (`window_complete = False` when its window has delayed hours), plus repairs among the 24 h before F:
   - rows written incomplete that can now be computed completely
   - rows no run wrote (an interrupted run), once they are older than the grace period and no readable log shows them written

   Write labels for hours 24–48 h ago whose label hour is readable.
5. Poll until every `(source, ts)` row this run wrote is readable (up to `VISIBILITY_TIMEOUT_SECONDS`) and record the latency.
6. Write an `ingestion_log` row.

A Feature Store read that fails is retried (3 attempts with backoff), then aborts the run. An empty result would look like missing data and could mark hours missing or rewrite rows. A run that dies part-way writes no log row, and later runs repair what it missed.

**Testing:**
- A re-run of the same hour gives one row per group.
- A full source outage still writes an imputed row and logs the error.
- Delayed hours mark the row incomplete, and a later run repairs it; genuinely missing hours do not.
- Visibility latency is measured against the exact keys written, and timeouts are recorded.
- A row lost to an interrupted run is written later, with the backfill's values.
- A failed read aborts the run without writing anything.

### 4.2 Backfill: `python -m agentweather.cli backfill --start … --end …` / `--fill-gaps`
Fetches history in 30-day chunks up to the cutoff (now − 5 days; Open-Meteo's newest days are provisional) and builds features with 7 days of readable history before `start` as warm-up.
- Rows the hourly run served with a complete window are never touched.
- Rows an earlier backfill wrote are recomputed: the same data gives the same values, and a chunk whose API call failed gets repaired.
- Hours of a chunk where a source failed are treated as unavailable: rows whose window contains them are written `window_complete = False`, and no labels are written for them, until a backfill succeeds.

**Warm-up and the 5-day gap.** After go-live, the hours between the backfill cutoff and the first hourly run have no data. Hourly rows count them as missing (lag features need ~24 h of live data to fill in; long gaps stay missing and those rows drop out of training). Rows whose window is still uncertain are marked incomplete and repaired automatically. Once the gap is older than the cutoff (≥ 5 days after go-live), `backfill --fill-gaps` (or the workflow's `backfill-fill-gaps` option) fetches it. `check-gaps` lists every hour with no raw data, and each run logs `window_missing_hours`.

**Testing:** backfill and hourly produce identical features and labels for the same hour, with and without gaps; features never change when future observations change; labels equal the observations exactly 24 h later and the newest 24 h have none; chunks have no gaps or overlaps and nothing past the cutoff is stored; repeated backfills create no duplicates and the same values; a failed chunk leaves rows incomplete and a re-run repairs them; gap filling leaves served rows untouched; labels from imputed observations are blanked.

### 4.3 Training pipeline: `python -m agentweather.cli train` (`agentweather/training/`)
Every model forecasts **h = 1..24 hours** ahead from an origin hour t, using only what is known at t.

**Labels.** Labels for horizon h are the observed values at t + h from `weather_features`. For h = 24 they equal the `weather_targets` labels (a test checks this). A label is missing when any input it depends on was imputed at t + h, using the same rule as `core.TARGET_INPUT_BITS`.

**Splits.**
- Chronological: four 21-day validation folds spread over the year, then a 60-day test.
- With an **embargo**: an origin belongs to a period only if all 24 of its labels fall inside it.
- Origins must have a complete window and every feature present (`select_training_rows` rules).

**Models (per target):**

| Family | Models | Notes |
|---|---|---|
| Baselines | persistence, seasonal persistence (same hour yesterday), climatology (month × hour of day) | Every model must beat these. A baseline is selected if nothing does |
| Statistical | SARIMAX, daily seasonality as Fourier terms | ADF test picks d, AIC picks (p, q); NaNs for imputed hours. Not used for precipitation (zero-inflated), rain probability or wind direction |
| Machine learning | Ridge / logistic, Random Forest, HistGradientBoosting (scikit-learn) | One model per output covers all horizons (horizon and forecast-hour inputs, plus "same hour yesterday" per signal) |
| Deep learning | LSTM (PyTorch, CPU, optional) | 48 h sequences → 24 outputs; competes like any family |

**Machine learning details:**
- Regression outputs are learned as the change from the same hour yesterday (trees can't extrapolate to unseen levels).
- Feature selection is fitted on training rows only: constant and near-duplicate (|r| > 0.98) columns are dropped.
- Hyper-parameters are tuned on validation.

**Selection and testing:**
1. Each family is tuned on validation.
2. Each learned family is blended with the current value for the first hours (`models/blend.py`). A fold is scored with a blend learned on the other folds.
3. The target's model is the one with the best validation score on its primary metric (RMSE, Brier score or angular MAE).
4. Every family is then scored on the test period walk-forward: refit before each of 2 folds on all data up to it. The test period is never used for a choice.
5. The selected configuration is refit on all data and saved.

**Metrics:**
- RMSE, MAE and R² for every regression target.
- MAPE only for AQI and humidity, which stay far from zero.
- Brier score, ROC AUC and accuracy for rain probability.
- Angular MAE for wind direction.
- Each is reported overall, per horizon (1, 6, 12, 24 h), and as skill relative to persistence.

**Artifacts:** `LOCAL_DATA_DIR/models/runs/<run_id>/`, containing:
- per target: `model.joblib` and `metadata.json` (params, metrics, training window, data hash, code commit, library versions, and the feature contract with the schema and transform fingerprints)
- `report.json` and `report.md`

**Testing:**
- Labels match `weather_targets`; imputed label hours are masked.
- Splits are chronological with the embargo; incomplete windows are never origins.
- **No model sees the future:** predictions are unchanged when later rows change. This is checked for every family and verified to catch a deliberately leaky model.
- Fitting uses no labels outside the training period.
- Metrics match hand-computed values; angular error wraps at north.
- Baselines do what they claim; learned models beat persistence on a daily cycle.
- Outputs stay in physical ranges; training is reproducible.
- A baseline is selected, with a note, when nothing beats it.
- Saved models reload and predict identically.

---|---|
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
| **Alert** | Every run | Hazard limits for all six metrics (e.g. AQI > 150, temp > 40 °C, UV ≥ 8, wind > 17 m/s, precip > 10 mm/h), each with the forecast value that calls for a warning (`docs/evaluation/alerts.md`); LLM writes audience-specific text | Yes, with **template fallback** |
| **Weather Report** | Daily at 06:00 local, or after a new alert | News-style report from forecasts + alerts | Yes, with **template fallback** |
| **Drift** | Every run | Data drift: weekly average and spread of each signal against past weeks of the same season, in standard deviations (`docs/evaluation/drift.md`). Model drift: error of last week's forecasts ÷ validation error. Crossing a threshold → log, start the training workflow, open a GitHub issue | No |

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
| `ci.yml` | Push / PR to `dev`, `staging`, `main` | Three jobs: `lint-test` (Ruff, pytest with coverage), `dependency-audit`, `docker` |
| `feature-pipeline.yml` | Hourly ingest, daily gap repair, manual maintenance | Ingest → features → labels → agents |
| `training-pipeline.yml` | `cron: '30 2 * * *'`, started by the Drift Agent, manual | Train, evaluate, register, run agents, save reports |

All secrets come from repository secrets. The Drift Agent uses the run's own short-lived GitHub token. Every requirements file installs the versions in `constraints.txt`. Actions are pinned to commit SHAs and each workflow gets least-privilege `permissions:`.

**Testing gates: nothing is pushed or merged unless the tests pass**

| Gate | Where | Blocks |
|---|---|---|
| `pre-push` hook (`.githooks/pre-push`) | Local machine | `git push` when `ruff check` or `pytest` fails |
| CI `lint-test`, `docker` and `dependency-audit` jobs | GitHub Actions | Mark the PR red |
| Branch protection on `dev`, `staging`, `main` | GitHub | Merging a PR until all three CI jobs pass; direct pushes; also applies to admins |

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
| M1 | `feature/ingestion` | API clients, fusion, imputation, feature engineering ✅ | Parser, AQI, fusion, imputation, feature/target tests + real-data smoke run |
| M2 | `feature/feature-store` (+ `feature/local-backend`) | Feature groups, hourly pipeline, backfill, local backend ✅ | Schema tests, mocked pipeline run, idempotency, backfill/live parity |
| M3 | `feature/training` | Baselines, SARIMAX, Ridge/RF/GBM, LSTM, walk-forward evaluation, artifacts | Label, split, leakage, metric, model and pipeline tests |
| M4 | `feature/registry` | Model registry (local + Hopsworks), champion gate, inference service | Registry gate, compatibility and loading tests |
| M5 | `feature/monitoring` | SHAP explanations, data/prediction drift, staleness, source health | Explanation, drift and monitoring tests |
| M6 | `feature/agents` | LangGraph multi-agent assistant with Groq and deterministic fallbacks | Routing, failure, fallback and no-fabrication tests |
| M7 | `feature/api` | FastAPI read API for forecasts, alerts, reports, drift, agent activity, health and readiness | Endpoint success/failure, filtering and bounds tests |
| M8 | `feature/dashboard` | Forecast, agent activity, EDA, SHAP, monitoring and grounded AI chat dashboard | `AppTest` per section with fixture data |
| M9 | `feature/automation` | Hourly ingestion, daily backfill, scheduled/drift-triggered retraining, registry updates and dependency security checks | Workflow safety tests, dependency audits, dry runs |
| M10 | `feature/deployment` | Docker Compose services (API, dashboard, pipeline) | Compose up, health checks |
| M11 | `docs/release` | End-to-end verification and final documentation | Full-flow checks |

M11 documentation: the project report (`docs/REPORT.md`), verified results and blockers
(`docs/RELEASE_READINESS.md`) and the deployment guide (`docs/DEPLOYMENT.md`).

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
| Hopsworks pins vulnerable `fsspec` | `pip-audit` reports `PYSEC-2026-4217` for the compatible `fsspec<2025.12.0`; its fixed release (`2026.6.0`) conflicts with Hopsworks 5.2.5. Keep the audit blocking and do not deploy the pipeline image until Hopsworks supports a patched release or an approved replacement is selected. |

---

## 11. Inputs needed

- City: Lahore, Pakistan (31.5204, 74.3587), set through `CITY_*` in `.env` / repository variables, never in code
- `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY` + project name, `GROQ_API_KEY`
- No GitHub token: the workflows use the one GitHub gives each run
