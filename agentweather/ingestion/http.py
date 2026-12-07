"""Shared HTTP helper with retries for flaky free-tier APIs."""

import logging
from typing import Any

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 20


class ApiError(RuntimeError):
    """Raised when an API returns an unusable response."""


class _Retryable(Exception):
    pass


@retry(
    retry=retry_if_exception_type(_Retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    reraise=True,
)
def _get(url: str, params: dict[str, Any], timeout: int) -> requests.Response:
    try:
        resp = requests.get(url, params=params, timeout=timeout)
    except (requests.ConnectionError, requests.Timeout) as exc:
        raise _Retryable(str(exc)) from exc
    if resp.status_code == 429 or resp.status_code >= 500:
        raise _Retryable(f"HTTP {resp.status_code}")
    return resp


def get_json(url: str, params: dict[str, Any], timeout: int = DEFAULT_TIMEOUT) -> Any:
    """GET a JSON document, retrying on network errors, 429 and 5xx."""
    try:
        resp = _get(url, params, timeout)
    except _Retryable as exc:
        raise ApiError(f"{url} failed after retries: {exc}") from exc
    if resp.status_code != 200:
        raise ApiError(f"{url} returned HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()
