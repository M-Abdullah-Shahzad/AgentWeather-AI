# syntax=docker/dockerfile:1
# AgentWeather pipeline image.
#   runtime (default): slim, non-root, runtime dependencies only
#   test:              runtime + pytest/ruff + tests, used by `docker compose --profile test`
# Secrets are never baked in: .dockerignore whitelists source files only, and
# settings come from the environment at run time (env_file: .env in compose).

ARG PYTHON_VERSION=3.13

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements-pipeline.txt /tmp/
RUN pip install -r /tmp/requirements-pipeline.txt

FROM python:${PYTHON_VERSION}-slim AS runtime
LABEL org.opencontainers.image.title="agentweather-pipeline" \
      org.opencontainers.image.source="https://github.com/M-Abdullah-Shahzad/AgentWeather-AI"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app app \
 && mkdir /app && chown app:app /app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app agentweather/ ./agentweather/
USER app
ENTRYPOINT ["python", "-m", "agentweather.cli"]
CMD ["check-config"]

FROM runtime AS test
USER root
COPY requirements-ci.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-ci.txt
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app tests/ ./tests/
USER app
ENTRYPOINT []
CMD ["sh", "-c", "ruff check . && pytest --cov=agentweather --cov-report=term-missing"]
