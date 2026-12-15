"""LLM calls with a model fallback chain and a log row for every attempt."""

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import NAMESPACE_URL, uuid5

import pandas as pd

from agentweather.config import Settings

log = logging.getLogger(__name__)


@dataclass
class LlmResult:
    text: str
    model: str
    fallback: bool
    calls: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)


def groq_call(settings: Settings, model: str, prompt: str) -> str:
    key = settings.groq_api_key.get_secret_value()
    if not key:
        raise RuntimeError("GROQ_API_KEY is unset")
    from langchain_groq import ChatGroq

    response = ChatGroq(model=model, api_key=key, timeout=settings.llm_timeout_seconds).invoke(
        prompt
    )
    return response.content


def call_with_fallback(
    settings: Settings,
    run_id: str,
    agent: str,
    prompt: str,
    fallback: str,
    now: pd.Timestamp,
    llm_call: Callable[[str, str], str] | None = None,
) -> LlmResult:
    """Primary model, then backup model, then `fallback` text. Failure rows never hold
    provider messages, which can quote request details."""
    call = llm_call or (lambda model, text: groq_call(settings, model, text))
    stamp = now.floor("h")
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    calls, failures = [], []
    for attempt, model in enumerate((settings.llm_model, settings.llm_fallback_model), start=1):
        call_id = str(
            uuid5(NAMESPACE_URL, f"{run_id}:{agent}:{model}:{attempt}:{prompt_hash}")
        )
        started = time.monotonic()
        text, error = "", None
        try:
            response = call(model, prompt)
            if not isinstance(response, str) or not response.strip():
                raise ValueError("LLM returned an empty response")
            text = response.strip()
        except Exception as exc:  # provider boundary
            error = type(exc).__name__
            log.warning("%s provider attempt %d failed (%s)", agent, attempt, error)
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
                "message": f"{agent} provider attempt failed; details redacted",
                "fallback_used": True,
            }
        )
    return LlmResult(fallback, "template", True, calls, failures)
