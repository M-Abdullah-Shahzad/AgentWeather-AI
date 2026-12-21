# syntax=docker/dockerfile:1
# AgentWeather application image.
#   runtime (default): slim, non-root, application dependencies only
#   test:              runtime + pytest/ruff + tests, used by `docker compose --profile test`
# Secrets are never baked in: .dockerignore whitelists source files only, and
# settings come from the environment at run time (env_file: .env in compose).

ARG PYTHON_VERSION=3.13

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends binutils \
 && rm -rf /var/lib/apt/lists/*
RUN python -m venv --without-pip /opt/venv
COPY constraints.txt requirements-pipeline.txt requirements-service.txt /tmp/
# The pip cache lives in a BuildKit cache mount, so it speeds up rebuilds without
# entering the image. The base image's pip installs into the venv (no pip inside it).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip --python /opt/venv/bin/python install \
        -r /tmp/requirements-pipeline.txt \
        -r /tmp/requirements-service.txt
# Torch is intentionally omitted: training skips the optional LSTM family when
# Torch is unavailable. Size trims that do not change behaviour: bundled test suites of
# pandas/numpy/pyarrow and debug symbols in compiled extensions (hopsworks[python]
# pulls pyarrow, deltalake and librdkafka, which ship unstripped).
RUN cd /opt/venv/lib/python3.13/site-packages \
 && rm -rf pandas/tests pyarrow/tests numpy/tests numpy/*/tests \
 && find . -name '*.so*' -type f -exec strip --strip-unneeded {} +

FROM python:${PYTHON_VERSION}-slim AS runtime
LABEL org.opencontainers.image.title="agentweather-pipeline" \
      org.opencontainers.image.source="https://github.com/M-Abdullah-Shahzad/AgentWeather-AI"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app app \
 && mkdir -p /app/data && chown -R app:app /app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app agentweather/ ./agentweather/
COPY --chown=app:app dashboard/ ./dashboard/
COPY --chown=app:app .streamlit/config.toml ./.streamlit/config.toml
USER app
ENTRYPOINT ["python", "-m", "agentweather.cli"]
CMD ["check-config"]

FROM runtime AS test
USER root
COPY constraints.txt requirements-ci.txt /tmp/
# The runtime venv has no pip of its own; use the base image's pip to install into it.
RUN /usr/local/bin/python -m pip --python /opt/venv/bin/python install \
    --no-cache-dir --disable-pip-version-check -r /tmp/requirements-ci.txt
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app tests/ ./tests/
USER app
ENTRYPOINT []
CMD ["sh", "-c", "ruff check . && pytest --cov=agentweather --cov=dashboard --cov-report=term-missing"]
