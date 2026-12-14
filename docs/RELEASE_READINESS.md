# AgentWeather Release Readiness

## Executable status

The implementation is present for M1–M10: ingestion and backfill, feature store,
training and registry, SHAP and monitoring, LangGraph agents, FastAPI, Streamlit,
GitHub Actions, and Docker Compose.

The repository is not promoted to `staging` or `main` until the remaining external
checks below are complete.

## Verified locally

- Keyless live Open-Meteo weather and air-quality collection works.
- One local ingestion produced 7 raw rows, 1 feature row, and 3 target rows.
- The local store retained 51,270 raw rows and 25,630 feature rows.
- `/health`, `/ready`, and `/api/v1/forecasts` return successfully with a local
  FastAPI `TestClient`.
- Ruff passes for the workspace.
- 22 focused API, dashboard, and workflow tests pass.
- A prior complete suite run passed 230 tests with 1 skipped and 88% coverage.
- Workflow safety tests verify secret scoping, no expression injection in shell
  scripts, and full-SHA action pins.
- Docker Compose configuration validation passes for the base and development
  overrides.

## Security dependency status

Hopsworks 5.2.5 declares `fsspec<2025.12.0`. `pip-audit` resolves
`fsspec 2025.10.0` and reports `PYSEC-2026-4217` / `CVE-2026-104851`, fixed in
`fsspec 2026.6.0`. The fixed package conflicts with Hopsworks' declared range,
and Hopsworks 5.2.4 and 5.2.5 use the same cap. No compatible Hopsworks release
is available to remove the advisory by changing the project pin.

The CI audit is intentionally blocking. It is not suppressed or weakened.
`requirements-ci.txt` is audited separately and has no known vulnerability.

## External blockers

The following cannot be asserted complete without credentials or infrastructure:

- Live Hopsworks project connection and real upsert/read latency.
- Live Hopsworks model registry promotion.
- Live OpenWeather, AQICN, and Groq calls.
- A complete live forecast → agent graph → persisted ledger → API → dashboard flow.
- Public dashboard deployment and deployed URL.
- Docker image build completion and container health checks.
- GitHub Actions execution against repository secrets.

Docker Desktop previously returned an HTTP 500/connection reset while building,
and Windows Application Control blocked a local native `ormsgpack` load during
full-suite collection. These are environment blockers, not test failures caused
by repository assertions.

## Remaining release actions

1. Use Hopsworks only after its package metadata supports a patched `fsspec`
   release, or obtain approval for an independently supported replacement.
2. Configure repository secrets and variables for live ingestion and training.
3. Run the live Hopsworks integration test with
   `RUN_HOPSWORKS_INTEGRATION=1`.
4. Run Docker build and container tests in GitHub Actions or a permitted Docker
   host.
5. Run the deployed dashboard smoke test and publish the public URL.
6. Merge only when lint, tests, Docker, and the dependency audit are green.
