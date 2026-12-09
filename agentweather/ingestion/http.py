"""Shared HTTP helper with retries for flaky free-tier APIs.

Errors never carry credentials: `requests` puts the full URL, including query
parameters such as `appid=` or `token=`, into its exception messages, so every
message raised from here goes through `redact()`, and the original exception
is not chained.
"""

import logging
import re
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

# Query/body parameters that carry credentials in the APIs we call
_SECRET_PARAMS = re.compile(r"(?i)\b(appid|token|api_?key|apikey|access_token|key)=([^&\s'\"<>)]+)")


def redact(text: str) -> str:
    """Mask credential values in URLs / error text (`appid=abc` → `appid=***`)."""
    return _SECRET_PARAMS.sub(r"\1=***", text)


class ApiError(RuntimeError):
    """Raised when an API returns an unusable response. The message is redacted."""

    def __init__(self, message: str) -> None:
        super().__init__(redact(message))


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
        raise _Retryable(f"{type(exc).__name__}: {redact(str(exc))}") from None
    if resp.status_code == 429 or resp.status_code >= 500:
        raise _Retryable(f"HTTP {resp.status_code}")
    return resp


def get_json(url: str, params: dict[str, Any], timeout: int = DEFAULT_TIMEOUT) -> Any:
    """GET a JSON document, retrying on network errors, 429 and 5xx."""
    try:
        resp = _get(url, params, timeout)
    except _Retryable as exc:
        raise ApiError(f"{url} failed after retries: {exc}") from None
    if resp.status_code != 200:
        raise ApiError(f"{url} returned HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return resp.json()
    except ValueError:
        raise ApiError(f"{url} returned invalid JSON: {resp.text[:200]}") from None
