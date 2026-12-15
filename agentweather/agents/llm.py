"""LLM calls with a model fallback chain and a log row for every attempt.

Groq is reached only through `groq_free`, which refuses to run on a paid plan.
"""

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

import pandas as pd

from agentweather.agents.groq_free import IncompleteReply, LlmReply, RateLimited, groq_call
from agentweather.config import Settings

log = logging.getLogger(__name__)


@dataclass
class LlmResult:
    text: str
    model: str
    fallback: bool
    calls: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)


class ChangedValue(ValueError):
    """The reply does not state the verified values."""


def same_numbers(reply: str, verified: str) -> bool:
    """Whether a rewritten text states exactly the numbers of the verified text."""
    return set(re.findall(r"\d+(?:\.\d+)?", reply)) == set(re.findall(r"\d+(?:\.\d+)?", verified))


def _failure_message(agent: str, exc: Exception) -> str:
    """What failed, without provider text (it can quote request details)."""
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    parts = [f"{agent} provider attempt failed"]
    if status:
        parts.append(f"HTTP {status}")
    if isinstance(exc, RateLimited):
        parts.append(f"retry after {exc.retry_after_s:.0f} s")
    return "; ".join([*parts, "details redacted"])


def call_with_fallback(
    settings: Settings,
    run_id: str,
    agent: str,
    prompt: str,
    fallback: str,
    now: pd.Timestamp,
    llm_call: Callable[[str, str], str | LlmReply] | None = None,
    check: Callable[[str, str], bool] | None = None,
) -> LlmResult:
    """Primary model, then backup model, then `fallback` text. Failure rows never hold
    provider messages, which can quote request details. `check(reply, fallback)` can reject
    a reply, such as one with other values than the verified text."""
    call = llm_call or (lambda model, text: groq_call(settings, model, text))
    stamp = now.floor("h")
    calls, failures = [], []
    for attempt, model in enumerate((settings.llm_model, settings.llm_fallback_model), start=1):
        call_id = f"{run_id}:{agent}:{attempt}:{uuid4()}"  # a repeated run is a new call
        started = time.monotonic()
        text, error, reply = "", None, LlmReply("")
        try:
            response = call(model, prompt)
            reply = response if isinstance(response, LlmReply) else LlmReply(response)
            if not isinstance(reply.text, str) or not reply.text.strip():
                raise ValueError("LLM returned an empty response")
            if not reply.complete:
                raise IncompleteReply("LLM reply was cut off")
            if check and not check(reply.text, fallback):
                raise ChangedValue("LLM reply changed the verified values")
            text = reply.text.strip()
        except Exception as exc:  # provider boundary
            error = type(exc).__name__
            message = _failure_message(agent, exc)
            log.warning("attempt %d: %s (%s)", attempt, message, error)
        calls.append(
            {
                "call_id": call_id,
                "called_at": stamp,
                "agent": agent,
                "prompt": prompt,
                "response": text,
                "latency_ms": (time.monotonic() - started) * 1000,
                "status": "error" if error else "ok",
                "model": model,
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "requests_left": reply.requests_left,
                "tokens_left": reply.tokens_left,
            }
        )
        if error is None:
            return LlmResult(text, model, False, calls, failures)
        failures.append(
            {
                "call_id": call_id,
                "failed_at": stamp,
                "agent": agent,
                "error_type": error,
                "message": message,
                "fallback_used": True,
            }
        )
    return LlmResult(fallback, "template", True, calls, failures)
