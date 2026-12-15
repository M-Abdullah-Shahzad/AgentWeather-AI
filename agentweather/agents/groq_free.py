"""Groq access that only ever runs on the free plan.

Before text is requested, two read-only calls (no tokens) must confirm that
* the key belongs to a free-plan organisation: Groq refuses paid-plan features such as
  the Batch API with the code `not_available_for_plan`. A free organisation has no payment
  method, so it is limited, never billed;
* the model is active for this key.
Any other answer, including no answer, refuses the call and the agents use their
templates. The result is kept for `PLAN_CHECK_SECONDS`, so a later upgrade is noticed.

A model that answers 429 is left alone until the time Groq gives, across agent calls.
"""

import time
from dataclasses import dataclass

import requests

from agentweather.config import Settings

BASE_URL = "https://api.groq.com/openai/v1"
PLAN_CHECK_SECONDS = 3600
DEFAULT_RETRY_SECONDS = 60.0
MAX_OUTPUT_TOKENS = 1500  # includes the model's reasoning; free plans allow 8,000 a minute


class FreePlanRequired(RuntimeError):
    """The key is not confirmed to be on the free plan, so nothing is sent."""


class ModelUnavailable(RuntimeError):
    """The configured model is not active for this key."""


class RateLimited(RuntimeError):
    """The free-plan limit is reached; no request is made until it resets."""

    def __init__(self, retry_after_s: float) -> None:
        super().__init__("Groq free-plan rate limit reached")
        self.retry_after_s = retry_after_s
        self.status_code = 429


class IncompleteReply(RuntimeError):
    """The reply was cut off at the output limit."""


@dataclass
class LlmReply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests_left: int = -1  # today, for this model; -1 = not reported
    tokens_left: int = -1  # this minute, for this model
    complete: bool = True


_checked: dict[str, tuple[float, frozenset[str]]] = {}  # key -> (time, active models)
_blocked_until: dict[tuple[str, str], float] = {}  # (key, model) -> monotonic time


def reset() -> None:
    _checked.clear()
    _blocked_until.clear()


def _key(settings: Settings) -> str:
    key = settings.groq_api_key.get_secret_value()
    if not key:
        raise RuntimeError("GROQ_API_KEY is unset")
    return key


def _get(path: str, key: str, timeout: float) -> requests.Response:
    return requests.get(
        f"{BASE_URL}/{path}", headers={"Authorization": f"Bearer {key}"}, timeout=timeout
    )


def verify_free_plan(settings: Settings) -> frozenset[str]:
    """Active model ids, once the free plan is confirmed. Uses no tokens."""
    key = _key(settings)
    known = _checked.get(key)
    if known and time.monotonic() - known[0] < PLAN_CHECK_SECONDS:
        return known[1]
    _checked.pop(key, None)
    response = _get("batches?limit=1", key, settings.llm_timeout_seconds)
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        code = None
    if response.status_code != 403 or code != "not_available_for_plan":
        raise FreePlanRequired("the Groq key is not confirmed to be on the free plan")
    response = _get("models", key, settings.llm_timeout_seconds)
    response.raise_for_status()
    models = frozenset(m["id"] for m in response.json()["data"] if m.get("active"))
    _checked[key] = (time.monotonic(), models)
    return models


def _number(value, default, kind=int):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return default


def groq_call(settings: Settings, model: str, prompt: str) -> LlmReply:
    """One request, without hidden retries or a change of model."""
    key = _key(settings)
    if model not in verify_free_plan(settings):
        raise ModelUnavailable("the model is not active for this Groq key")
    wait = _blocked_until.get((key, model), 0.0) - time.monotonic()
    if wait > 0:
        raise RateLimited(wait)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
        "temperature": 0.2,  # reports restate data; they should not vary
        "service_tier": "on_demand",
    }
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    response = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=body,
        timeout=settings.llm_timeout_seconds,
    )
    if response.status_code == 429:
        wait = _number(response.headers.get("retry-after"), DEFAULT_RETRY_SECONDS, float)
        _blocked_until[(key, model)] = time.monotonic() + wait
        raise RateLimited(wait)
    response.raise_for_status()
    data = response.json()
    usage = data.get("usage") or {}
    choice = data["choices"][0]
    return LlmReply(
        text=choice["message"].get("content") or "",
        prompt_tokens=_number(usage.get("prompt_tokens"), 0),
        completion_tokens=_number(usage.get("completion_tokens"), 0),
        requests_left=_number(response.headers.get("x-ratelimit-remaining-requests"), -1),
        tokens_left=_number(response.headers.get("x-ratelimit-remaining-tokens"), -1),
        complete=choice.get("finish_reason") != "length",
    )
