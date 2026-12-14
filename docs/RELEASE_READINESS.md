# AgentWeather Release Readiness

## Executable status

The implementation is present for M1–M10: ingestion and backfill, feature store,
training and registry, SHAP and monitoring, LangGraph agents, FastAPI, Streamlit,
GitHub Actions, and Docker Compose.

The repository is not promoted to `staging` or `main` until the remaining external
checks below are complete.

## Verified locally

- Keyless live Open-Meteo weather, UV, and air-quality ingestion completed
  successfully. OpenWeather and AQICN were skipped because their keys are unset.
- The latest ingestion wrote 7 raw observations, 2 feature rows, and 6 target
  rows. Its feature window reported 160 missing historical hours; the latest
  feature row was complete.
- A training run on 25,631 stored feature rows produced models for all eight
  forecast outputs, validation-gated local champions, a report, and SHAP
  explanations for supported tabular models.
- The LangGraph run loaded those champions and persisted 192 forecasts, 6
  alerts, a weather report, and 54 drift records. All 14 LLM attempts failed
  with `NotFoundError` and were written to the call and failure logs; deterministic
  report/alert fallbacks were used.
- FastAPI `TestClient` returned 200 for `/health`, `/ready`, forecasts, alerts,
  latest report, drift, agent calls, and agent failures. It returned all 192
  persisted forecast rows across eight metrics.
- All six Streamlit pages rendered through `AppTest` using the actual local
  FastAPI responses and local Feature Store/model artifacts.
- Ruff passes for the workspace. The complete pytest suite passes: 230 passed,
  1 skipped; coverage is 88%.
- Workflow safety tests verify secret scoping, no expression injection in shell
  scripts, and full-SHA action pins.
- Docker Compose configuration validation passes for the base and development
  overrides.

## Security dependency status

Hopsworks 5.2.5 declares `fsspec<2025.12.0`. `pip-audit` resolves
`fsspec 2025.10.0` and reports `PYSEC-2026-4217` / `CVE-2026-104851`, fixed in
`fsspec 2026.6.0`. The fixed package conflicts with Hopsworks' declared range,
and Hopsworks 5.2.4 and 5.2.5 use the same cap. The current Hopsworks upstream
`python/pyproject.toml` also retains this bound, so installing from its unreleased
main branch would not resolve it.

The advisory describes high-severity code execution through
`fsspec.implementations.reference.ReferenceFileSystem` when a caller opens a
hostile Kerchunk reference document. AgentWeather's configured Open-Meteo,
OpenWeather, and AQICN ingestion paths do not open reference files, but that
does not make the vulnerable installed dependency safe or make its audit finding
go away.

No supported Hopsworks version currently permits the patched `fsspec`. Forcing
the patched version would contradict the SDK's declared dependency constraint;
editing package metadata or ignoring the finding would conceal that conflict.
Neither is used here. The runtime audit remains blocking until Hopsworks ships
a compatible release or a supported, tested alternative replaces that client.

The CI audit is intentionally blocking. It is not suppressed or weakened.
`requirements-ci.txt` is audited separately and has no known vulnerability.
PR #15's hosted Docker job passed. Its `lint-test` job fails on the runtime
dependency audit before reaching lint/tests; the pipeline requirements audit
also independently resolves the same vulnerable `fsspec`.

## External blockers

The following cannot be asserted complete without credentials or infrastructure:

- Live Hopsworks project connection and real upsert/read latency.
- Live Hopsworks model registry promotion.
- Live OpenWeather and AQICN calls.
- Groq text generation: the configured model IDs are not accessible to the
  current account, and the other currently listed models may incur charges.
  No paid model was selected or called.
- A credentialed Hopsworks forecast → agent graph → API → dashboard flow. The
  local end-to-end flow was verified using the Parquet Feature Store.
- Public dashboard deployment and deployed URL.
- Credentialed GitHub Actions scheduled workflow execution.

The Docker CI job on PR #15 successfully built and tested the image, validated
Compose, ran the pipeline smoke test, and checked that the image runs as
non-root without `.env` files. Docker Desktop's local daemon had previously
returned an HTTP 500/connection reset; hosted CI is the successful Docker
verification.

## Remaining release actions

1. Keep PR #15 unmerged until the runtime and pipeline audits are clean. Use
   Hopsworks only after its package metadata supports patched `fsspec`, or replace
   it with an independently supported and tested integration.
2. Obtain a Groq model entitlement compatible with the configured model IDs, or
   explicitly authorize a currently available paid model.
3. Configure repository secrets and variables for live ingestion and training.
4. Run the live Hopsworks integration test with
   `RUN_HOPSWORKS_INTEGRATION=1`.
5. Docker build and container tests have passed in GitHub Actions; repeat them
   after any dependency or deployment changes.
6. Run the deployed dashboard smoke test and publish the public URL.
7. Merge only when lint, tests, Docker, and the dependency audit are green.
