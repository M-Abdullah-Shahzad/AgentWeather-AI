# AgentWeather AI: project audit report

**Date:** 15 December 2026
**Audited:** the local working tree on `fix/audit-bugs-and-dashboard` (last commit `b074dc6`, plus
34 modified or removed files and several new ones that are not committed), PR #16, and the
`dev`, `staging` and `main` branches.
**Method:** code reading, the full test suite, live calls to every provider, the running API,
dashboard and containers, and GitHub. No code was changed during the audit.

Labels used below: **Verified** (seen working or failing in this audit), **Unverified** (not
exercised), **Blocked** (cannot be done until something outside the code changes).

---

## Executive summary

**Verdict: the application works, but it is not ready for production.**

- **Completion: 83%** of the assignment's requirements (26 complete, 8 partial, 2 missing, of 36).
- **Nothing is released.** `main` and `staging` hold only the initial scaffold. There is no
  public dashboard, and the hourly and daily workflows have never run.
- **28 open issues:** 1 Critical, 3 High, 12 Medium, 12 Low. Another **10 are fixed on this
  computer but not committed**, so PR #16 and `dev` still contain them.
- **Tests:** 307 passed, 0 failed, 1 skipped, 92% coverage. Lint has 1 error.
- **CI on PR #16 fails**, only because of the dependency audit (`fsspec`, one vulnerability).
- **Forecasts:** 7 of 8 outputs pass the project's readiness checks. Rain amount does not.

The four problems that matter most:

1. Hopsworks requires a version of `fsspec` with a known high-severity vulnerability. No
   supported fix exists.
2. Rain alerts never fire. In 1,108 forecasts of unseen data, "Rain likely" was never raised,
   although it rained in 35% of those 24-hour windows.
3. The data-drift check misses large shifts. A week with AQI raised by 100, or temperature by
   8 °C, was not flagged.
4. PR #7 can merge the old `dev` into `main` with green checks, because `dev` has no
   dependency audit.

---

## 1. Completion

### Against the assignment

The requirements come from `PROJECT OVERVIEW.md`, with duplicates merged. A complete item counts
1, a partial item 0.5: (26 + 4) / 36 = **83%**. Counting only complete items gives 72%.

| # | Requirement | Status | Evidence or gap |
|---|---|---|---|
| 1 | Fetch weather and pollutants (OpenWeather, AQICN) | Complete | All sources answered live; see issue M10 for AQICN |
| 2 | Fuse and time-align sources | Complete | One row per hour, no duplicates |
| 3 | Documented imputation | Complete | Tests; 1 imputed row in 25,911 |
| 4 | Time and derived features | Complete | Tests |
| 5 | Features and raw data in Hopsworks | Partial | Works live on test tables; the production project is empty |
| 6 | Run hourly | Partial | Workflow written, never run |
| 7 | Backfill with the same pipeline | Complete | 1 Jan 2024 to today, no gaps |
| 8 | Targets 24 hours ahead | Complete | 25,793 label rows, no nulls |
| 9 | Newest 24 hours used for forecasting only | Complete | Tests |
| 10 | Train from the Feature Store | Complete | Full run on 15 December |
| 11 | Three model families | Complete | SARIMAX, scikit-learn models, LSTM |
| 12 | Time-based split | Complete | Four validation periods, 60-day test |
| 13 | Compare with the value 24 hours ago | Complete | Every model, every output |
| 14 | RMSE, MAE, R² | Complete | Brier score and angle error where those suit better |
| 15 | Model Registry with a promotion gate | Partial | Works locally. Works on Hopsworks only with an uncommitted fix |
| 16 | Train daily and on drift | Partial | Workflow written, never run |
| 17 | Four agents in one graph with shared state | Complete | Live runs |
| 18 | Forecast Agent | Complete | 192 forecasts per run (8 outputs × 24 hours) |
| 19 | Alert Agent for all six metrics | Partial | Rain alerts never fire (H1) |
| 20 | Weather Report Agent | Complete | Live report written by Groq |
| 21 | Drift Agent detects, alerts the team, retrains | Partial | Insensitive (H2); no team notification (M8) |
| 22 | LLM fallbacks | Complete | Backup model, then template |
| 23 | Data drift and model drift | Complete | Both are implemented |
| 24 | Forecast Ledger | Complete | |
| 25 | Agent call log and failure log | Complete | Includes tokens and remaining quota |
| 26 | Drift log | Complete | |
| 27 | All logs in the Feature Store | Partial | Same position as item 5 |
| 28 | Dashboard on a public host | **Missing** | No deployment, no URL |
| 29 | Forecasts for six metrics and the written report | Complete | |
| 30 | Agent Activity panel with alerts | Complete | |
| 31 | EDA and SHAP in the dashboard | Complete | |
| 32 | Drift events and failed agent calls | Complete | |
| 33 | EDA of each metric | Complete | Notebook and 6 figures, not committed |
| 34 | Explainability | Complete | SHAP for all 8 outputs |
| 35 | Repository contains the automated system | Partial | Not on `main` |
| 36 | Project report | **Missing** | `docs/REPORT.md` does not exist |

### By milestone

Each milestone is scored on five gates: **built**, **tests pass**, **seen working at runtime**,
**current code merged into `dev`**, and **no open Critical or High issue**. Every milestone has
changes waiting in PR #16 or the working tree, so none passes the fourth gate.

| Milestone | Built | Tests | Runtime | Merged | No High issue | Progress |
|---|---|---|---|---|---|---|
| M1 Ingestion and features | Yes | Yes | Yes | No | Yes | 80% |
| M2 Feature Store | Yes | Yes | Yes | No | No (C1) | 60% |
| M3 Training | Yes | Yes | Yes | No | Yes | 80% |
| M4 Model registry | Yes | Yes | Yes | No | Yes | 80% |
| M5 Monitoring and SHAP | Yes | Yes | Yes | No | No (H2) | 60% |
| M6 Agents | Yes | Yes | Yes | No | No (H1) | 60% |
| M7 API | Yes | Yes | Yes | No | Yes | 80% |
| M8 Dashboard | Yes | Yes | Yes | No | Yes | 80% |
| M9 Automation | Yes | Yes | No | No | No (H3) | 40% |
| M10 Docker | Yes | Yes | Yes | No | Yes | 80% |
| M11 Release and documentation | No | Yes | No | No | No | 20% |

The average is **65%**. It is lower than the 83% above because it also counts merging and release.

---

## 2. Features

**Complete:** ingestion, fusion, imputation, feature engineering, backfill, training of 8 outputs,
local model registry, four LangGraph agents, Groq text with fallbacks, all logs, SHAP, EDA, a
7-page dashboard, a 10-endpoint API, Docker images and Compose services.

**Partly complete:** Hopsworks in production, hourly and daily automation, alerts (rain), drift
detection, release branches, documentation.

**Missing:** public dashboard, project report, drift notification to the team.

---

## 3. Issues

| | Critical | High | Medium | Low | Total |
|---|---|---|---|---|---|
| Open | 1 | 3 | 12 | 12 | **28** |
| Fixed locally, not committed | 1 | 3 | 4 | 2 | **10** |
| **Unique issues** | 2 | 6 | 16 | 14 | **38** |

Repeated occurrences are counted once. For example, the `fsspec` finding appears in 4 of the 6
requirements files but is one issue.

### Open

| ID | Severity | Issue | Evidence |
|---|---|---|---|
| C1 | Critical | `fsspec 2025.10.0` has `PYSEC-2026-4217` (code execution through a hostile reference file). Hopsworks requires `fsspec<2025.12.0`; the fix is 2026.6.0 | `pip-audit`: 4 files affected. The newest Hopsworks release, 5.3.0, has the same limit |
| H1 | High | "Rain likely" (≥ 60%) and "Heavy rain" (> 10 mm/h) never fire, so rain hazards are never announced | 0% recall in 1,108 forecasts; section 5 |
| H2 | High | The data-drift check misses large shifts. Its limits adapt to the most unusual past weeks (AQI limit 8.9, against a base of 0.2) | AQI +100 and temperature +8 °C for a week: not flagged. A stuck humidity sensor: flagged |
| H3 | High | PR #7 (`dev` → `main`) can be merged with green checks, although `dev` installs Hopsworks and therefore the vulnerable package. `dev`'s CI has no audit step | GitHub reports it CLEAN at `dff2cbc` |
| M1 | Medium | One hour ahead, the chosen models are worse than assuming no change, for 4 outputs | Error against persistence: AQI 38.2 / 21.4, humidity 5.2 / 4.2, wind speed 0.49 / 0.40, wind direction 36° / 21° |
| M2 | Medium | The rain-amount model fails the readiness check, but is still served without a warning on the Forecast page | R² −0.37; error 0.116 against 0.105 for climatology |
| M3 | Medium | Heat, UV and humidity alerts miss many hazards | Recall 12%, 17% and 65%; heat rests on few cases |
| M4 | Medium | If one of the 8 models fails to load, the whole agent run fails and no forecast is saved | Reproduced |
| M5 | Medium | Branch protection requires only `lint-test`, so a pull request with a failing Docker job can merge | GitHub settings, 3 branches |
| M6 | Medium | `GH_DISPATCH_TOKEN` is a classic token with full `repo` and `workflow` access. It only needs access to this repository. It expires on 13 January 2027, after which retraining requests fail | Token headers |
| M7 | Medium | The feature view name ignores the test suffix. A test run created `weather_fv` from test tables under the production name, and the test cleanup then failed | Reproduced live, then cleaned up |
| M8 | Medium | Drift is logged but nobody is notified, although the assignment and README say the team is alerted | No notification code exists |
| M9 | Medium | The Assistant has no usage limit and shares the 100 free Groq calls a day with the agents. On a public site, visitors could use them up | Code; Groq headers |
| M10 | Medium | AQICN is collected but adds almost nothing: 1 stored value, 6 hours old when fetched, and empty in all training data | Feature Store |
| M11 | Medium | README, `RELEASE_READINESS.md` and `PROJECT_PLAN.md` are out of date (source priority, Hopsworks, Groq and secrets status) | Document review |
| M12 | Medium | Most dependencies have no upper limit and there is no lock file. This already broke model loading once (F2) | Requirements files |
| L1 | Low | Lint error in `scripts/evaluate_alerts.py` (import order). It blocks the next push | `ruff`: 1 error |
| L2 | Low | The API answers unknown metrics, levels and audiences with an empty list instead of an error | 3 requests returned 200 |
| L3 | Low | Every container receives every secret, including ones it does not use | `docker-compose.yml` |
| L4 | Low | The local store still has 54 drift events and one day of forecasts from before the fixes. They distort the Drift page | Feature Store |
| L5 | Low | The dashboard shows Streamlit's Deploy button and "None" in table cells | Screenshots |
| L6 | Low | The cold (< −10 °C) and strong-wind (> 17 m/s) rules have never been met: the extremes since 2024 are 2.7 °C and 10.2 m/s | Feature Store |
| L7 | Low | Low test coverage: History page 32%, SHAP module 55%, dashboard data 70%, inference and OpenWeather client 74% | Coverage report |
| L8 | Low | Dependabot does not watch `dashboard/requirements.txt` or Docker, and its security updates are off | GitHub settings |
| L9 | Low | `pip-audit` cannot check the CPU build of Torch | Audit output |
| L10 | Low | OpenWeather's UV endpoint always returns nothing. Open-Meteo supplies UV | Live calls |
| L11 | Low | AQI is calculated from single hours and capped at 500. 9.6% of hours are at the cap, so worse smog looks the same | Feature Store |
| L12 | Low | The History page reads the Feature Store directly even when the dashboard is set to use the API | Code |

### Fixed locally, not committed

| ID | Severity | Issue | Check |
|---|---|---|---|
| F1 | Critical | Hopsworks rejects `-` in model names, so every model promotion would have failed | Promotion, rejection and download retested live |
| F2 | High | scikit-learn was not pinned; version 1.10 cannot load models saved by 1.9, which stopped all forecasts | Container run |
| F3 | High | Live and training data used different pollution sources, which differ by about 60 AQI points | Tests, live run |
| F4 | High | Hours recovered after an outage had no feature rows, and gap repair missed them | Live: 116 of 116 hours recovered |
| F5 | Medium | An old model trained on different data kept its place by an unfair comparison | Tests |
| F6 | Medium | The rain-amount model was chosen by a score that breaks in dry periods | Tests |
| F7 | Medium | AI text gave a wrong AQI category and wind direction, and invented advice | Live output |
| F8 | Medium | Repeated AI calls overwrote each other in the log, so tokens were undercounted | Tests |
| F9 | Low | Reports and alerts used UTC instead of local time | Live output |
| F10 | Low | The Model quality page could show an older run | Tests |

---

## 4. Tests and CI

| Check | Result |
|---|---|
| Tests, working tree | **307 passed, 0 failed, 1 skipped**; 92% coverage (4,043 statements) |
| Skipped test | The live Hopsworks test, off by default. It was run separately and passed on 15 December |
| Lint, working tree | **1 error** (L1) |
| Tests in Docker | 296 passed, 8 skipped, before the last few local changes |
| CI on PR #16 (`b074dc6`) | **Failed.** Tests: 285 passed, 2 skipped, 90% coverage. Lint and Docker: passed. Only the audit failed |
| PR #16 | Open, blocked by the failed check |
| PR #15 | Open; its commits are all in PR #16 |
| PR #7 | Open and mergeable into `main`; see H3 |

CI has not seen the uncommitted work.

---

## 5. Data and forecasts

### Data quality (verified)

- 25,911 consecutive hours from 1 January 2024, with no missing hours, duplicates or values out
  of range.
- 76,856 raw rows and 25,793 label rows. One hour was imputed.
- The newest data was under 2 hours old.

### Model accuracy

Test period: 16 October to 15 December 2026, never used to choose a model. *Improvement* is the
error reduction compared with assuming no change.

| Output | Model | Test error | MAE | R² | Improvement | Ready |
|---|---|---|---|---|---|---|
| AQI | Gradient boosting | RMSE 42.9 | 29.6 | 0.76 | 19% | Yes |
| Temperature | Gradient boosting | RMSE 0.91 °C | 0.65 | 0.97 | 81% | Yes |
| Rain amount | Ridge | RMSE 0.116 mm/h | 0.054 | −0.37 | −1% | **No** |
| Chance of rain | Random forest | Brier 0.030 | n/a | n/a | 42% | Yes |
| Humidity | Gradient boosting | RMSE 5.95% | 4.26 | 0.85 | 69% | Yes |
| UV index | Gradient boosting | RMSE 0.26 | 0.09 | 0.95 | 85% | Yes |
| Wind speed | Ridge | RMSE 0.55 m/s | 0.43 | 0.07 | 22% | Yes |
| Wind direction | Ridge | 46° mean error | n/a | n/a | 15% | Yes |

Wind passes the readiness rule but is weak: it explains 7% of the variation in speed.

Accuracy on live forecasts is **unverified**. The current models have produced only one hour that
can already be compared with reality. The 24 forecasts before that came from a replaced model, and
their AQI error averaged more than 150 points because of F3.

### Alert quality

1,108 forecasts over six periods, each made by models trained only on earlier data. *Precision* is
how often an alert was right; *recall* is how many real hazards were announced, both within the
next 24 hours. Full table: [evaluation/alerts.md](evaluation/alerts.md).

| Alert | Hazard present | Precision | Recall |
|---|---|---|---|
| Unhealthy air | 84% | 97% | 88% |
| High humidity | 42% | 87% | 65% |
| **Rain likely** | 35% | never raised | **0%** |
| Very high UV | 6% | 57% | 17% |
| Low humidity | 4% | 96% | 62% |
| Extreme heat | 1% | 100% | 12% |
| **Heavy rain** | 1% | never raised | **0%** |
| Extreme cold, strong wind | 0% | n/a | n/a |

### Drift detection

Replaying 50 weekly checks over 2026 gave a warning in 13 weeks and one retraining request, so
false alarms are rare. The price is the missed shifts described in H2.

---

## 6. Live integrations

| Service | Status | Evidence |
|---|---|---|
| OpenWeather | Verified | Weather, pollution and pollution history work; UV is empty (L10) |
| Open-Meteo | Verified | All three feeds work |
| AQICN | Verified | Answers; limited value (M10) |
| Groq | Verified | Free plan confirmed, both models active. All 37 logged calls succeeded, with a typical response of 1.2 s |
| Groq limits | Partly verified | 100 calls a day and 8,000 tokens a minute per model. The rate-limit fallback is tested with simulated replies only |
| Hopsworks data | Verified | Backfill, two ingests and two agent runs on test tables; no duplicates; new rows readable in about 2 s |
| Hopsworks registry | Verified with F1 | Fails with the code in PR #16 |
| Hopsworks production | Unverified | No tables or models exist yet |
| API | Verified | All 10 endpoints returned 200; bad dates and limits are rejected |
| GitHub dispatch | Unverified | The token is valid, but the target workflow is not on `main` |

**Cost protection:** before any AI call, the app confirms that the Groq key is on the free plan. If
it cannot, it uses templates. The check relies on a Groq error code that is not documented; if
Groq changes it, AI text stops but nothing is charged.

---

## 7. Security

| Check | Result |
|---|---|
| Dependency audit | 1 vulnerability in 1 package (C1), in 4 of 6 files. The CI and service files are clean |
| Secrets in the repository or its history | None of the five keys found |
| GitHub secret scanning and push protection | On |
| Workflow actions | Pinned to exact commits, read-only permissions, secrets only on the steps that need them |
| Containers | Non-root, no extra privileges, no `.env` inside the image |
| API | No login. It listens on this computer only and must not be exposed without a proxy that has one |
| Excess access | M6 (GitHub token) and L3 (containers) |

AgentWeather does not open the kind of file that triggers C1, which lowers the practical risk. The
vulnerable package is still installed, so the audit should keep failing.

---

## 8. Docker, deployment and workflows

| Item | Status |
|---|---|
| Docker images | Verified: build and run |
| Compose stack | Verified: ingest, agents, API and all 7 dashboard pages, on ports 18000 and 18501. Port 8000 is reserved on this computer by another project's container |
| CI workflow | Verified: runs on every pull request |
| Feature workflow (hourly) | Unverified. GitHub only schedules workflows that are on `main` |
| Training workflow (daily) | Unverified, for the same reason |
| GitHub secrets and variables | Verified: 5 secrets and 7 variables are set |
| Streamlit Community Cloud | Not started. Requirements file and steps are ready, untested |

On Hopsworks, one ingest took about 5 minutes and one agent run 1 to 4 minutes. That fits the
25-minute limit, but the time to install dependencies on GitHub has not been measured.

---

## 9. Remaining tasks

| # | Priority | Task | Depends on |
|---|---|---|---|
| 1 | 1 | Fix L1, rerun the tests, commit and push the local work to PR #16 | None |
| 2 | 1 | Close PR #7, or keep it unmerged until `dev` has the audit (H3) | Owner |
| 3 | 1 | Resolve C1: wait for Hopsworks, or approve another route | Hopsworks or owner |
| 4 | 1 | Fix rain alerts: choose the limit from validation data (H1) | Task 1 |
| 5 | 1 | Make drift detection notice large shifts (H2) | Task 1 |
| 6 | 1 | Write the project report; update README, plan and readiness documents (M11) | Tasks 4 and 5 for final numbers |
| 7 | 2 | Keep forecasting when one model fails (M4); mark rain amount as low confidence (M2) | Task 1 |
| 8 | 2 | Replace the GitHub token with a fine-grained one (M6) | Owner |
| 9 | 2 | Suffix the feature view name (M7); require the Docker check (M5) | Task 1; owner for M5 |
| 10 | 2 | Merge PR #16 into `dev`, then promote to `staging` and `main` | Tasks 1 to 5; owner approval |
| 11 | 2 | First production load of Hopsworks, then run both workflows once | Task 10 |
| 12 | 2 | Deploy the dashboard and publish its URL | Task 11; owner's Streamlit account |
| 13 | 2 | Limit Assistant use before the site is public (M9) | Before task 12 |
| 14 | 3 | Improve hour-1 forecasts and weak alerts (M1, M3); add a drift notification (M8); lock dependencies (M12); decide on AQICN (M10) | Task 1 |
| 15 | 3 | Low-severity issues L2 to L12 | None |

---

## 10. What blocks a production release

1. **C1, the vulnerable dependency.** Blocked outside this project. The required check stays red,
   so PR #16 cannot merge.
2. **Uncommitted work.** PR #16 still contains F1 and F2. Released as it is, no model could be
   registered and forecasts could stop.
3. **H1 and H2.** The system would run, but would not warn about rain and would miss large changes
   in its data.
4. **No release.** The workflows cannot run until the code is on `main`, which needs the owner's
   approval.
5. **No public dashboard and no report.** Both are required for submission. The dashboard needs
   the owner's Streamlit account.

---

## Verdict

AgentWeather is a working application with good test coverage, clean data and useful forecasts for
temperature, humidity, UV and air quality. About **83% of the assignment is done and 17% remains**.
The audit found **38 unique issues: 28 still open and 10 fixed but not committed**.

It becomes production-ready when the local work is committed, the `fsspec` decision is made, rain
alerts and drift detection are fixed, the code reaches `main`, both workflows have run successfully
against Hopsworks, and the dashboard and report are published.
