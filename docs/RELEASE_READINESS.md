# AgentWeather Release Readiness

## Executable status

The implementation is present for M1–M10: ingestion and backfill, feature store,
training and registry, SHAP and monitoring, LangGraph agents, FastAPI, Streamlit,
GitHub Actions, and Docker Compose.

The repository is not promoted to `staging` or `main` until the remaining external
checks below are complete.

## Verified locally (14 December 2026)

- Live OpenWeather, AQICN and Open-Meteo ingestion succeeded with real keys. OpenWeather
  One Call UV returned no data; Open-Meteo supplies UV instead.
- On a copy of the local store with a 6-day gap, one run recovered 182 of 182 missing hours
  and rewrote 22 feature rows. No hour was missing from the window afterwards.
- The agent graph then wrote 192 forecasts starting at the current hour and 3 alerts. A
  second run an hour later repeated none of them. The language model was stubbed to fail,
  so the report and alerts used the standard templates.
- A read-only Hopsworks login succeeded. The project has no feature groups yet.
- All seven dashboard pages were opened in Chrome against that store.
- The champions used above come from an earlier fast training run without SARIMAX or LSTM.

## Testing

- `ruff check .` and `pytest` pass. The only skipped test is the live Hopsworks integration
  test, which needs `RUN_HOPSWORKS_INTEGRATION=1`.
- Every fixed defect has a regression test.
- Workflow tests verify secret scoping, no expression injection in shell scripts, and
  full-SHA action pins.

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

The following are not verified yet:

- Hopsworks writes, read latency and model registry promotion.
- Groq text generation. The earlier default models were retired; the defaults are now
  `openai/gpt-oss-120b` and `openai/gpt-oss-20b`, which the account lists but which have
  not been called.
- The scheduled workflows, including the CPU Torch install for LSTM training.
- The Docker image built from the current code.
- Public dashboard deployment and URL.

The Docker CI job on PR #15 successfully built and tested the image, validated
Compose, ran the pipeline smoke test, and checked that the image runs as
non-root without `.env` files. Docker Desktop's local daemon had previously
returned an HTTP 500/connection reset; hosted CI is the successful Docker
verification.

## Remaining release actions

1. Keep PR #15 unmerged until the runtime and pipeline audits are clean. Use
   Hopsworks only after its package metadata supports patched `fsspec`, or replace
   it with an independently supported and tested integration.
2. Set the new Groq model IDs in `.env` and the repository variables, then confirm one run
   writes its report with a language model.
3. Configure repository secrets and variables for live ingestion and training.
4. Run the live Hopsworks integration test with
   `RUN_HOPSWORKS_INTEGRATION=1`.
5. Docker build and container tests have passed in GitHub Actions; repeat them
   after any dependency or deployment changes.
6. Run the deployed dashboard smoke test and publish the public URL.
7. Merge only when lint, tests, Docker, and the dependency audit are green.
