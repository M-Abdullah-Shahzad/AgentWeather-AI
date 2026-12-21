"""The free-plan guard: nothing is generated unless the plan and model are confirmed."""

from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from agentweather import cli
from agentweather.agents import groq_free
from agentweather.agents.llm import call_with_fallback, same_numbers
from agentweather.config import Settings

FREE = (403, {"error": {"code": "not_available_for_plan"}})
NOW = pd.Timestamp("2026-04-01 10:00", tz="UTC")


def _settings(key="G-SECRET"):
    return Settings(
        _env_file=None, groq_api_key=key, llm_model="primary", llm_fallback_model="backup"
    )


def _response(status, body, headers=None):
    def raise_for_status():
        if status >= 400:
            raise requests.HTTPError(response=SimpleNamespace(status_code=status))

    return SimpleNamespace(
        status_code=status,
        json=lambda: body,
        headers=headers or {},
        raise_for_status=raise_for_status,
    )


def _reply(text="Clear skies.", finish="stop"):
    return _response(
        200,
        {
            "choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        },
        {"x-ratelimit-remaining-requests": "98", "x-ratelimit-remaining-tokens": "7850"},
    )


@pytest.fixture
def groq(monkeypatch):
    """Fake Groq: `plan` answers the plan check, `chat` maps a model to its answer."""
    groq_free.reset()
    api = SimpleNamespace(plan=FREE, active=["primary", "backup"], chat={}, sent=[], checks=0)

    def get(url, headers, timeout):
        if "/batches" in url:
            api.checks += 1
            return _response(*api.plan)
        return _response(
            200, {"data": [{"id": m, "active": True} for m in api.active]}
        )

    def post(url, headers, json, timeout):
        api.sent.append(json)
        return api.chat.get(json["model"], _reply())

    monkeypatch.setattr(groq_free.requests, "get", get)
    monkeypatch.setattr(groq_free.requests, "post", post)
    yield api
    groq_free.reset()


def _ask(settings=None):
    return call_with_fallback(
        settings or _settings(), "run", "weather_report", "prompt", "template text", NOW
    )


def test_free_plan_reply_logs_tokens_and_limits(groq):
    result = _ask()
    assert result.text == "Clear skies." and result.model == "primary" and not result.fallback
    call = result.calls[0]
    assert (call["prompt_tokens"], call["completion_tokens"]) == (120, 30)
    assert (call["requests_left"], call["tokens_left"]) == (98, 7850)
    again = _ask()
    assert again.calls[0]["call_id"] != call["call_id"]  # every call's tokens are counted
    assert groq.checks == 1  # the plan check is kept for a while


@pytest.mark.parametrize(
    "plan",
    [
        (200, {"data": []}),  # paid plan: the Batch API answers
        (403, {"error": {"code": "something_else"}}),
        (401, {"error": {"code": "invalid_api_key"}}),
        (500, {}),
        (403, "not json"),
    ],
)
def test_nothing_is_generated_unless_the_free_plan_is_confirmed(groq, plan):
    groq.plan = plan
    result = _ask()
    assert groq.sent == []
    assert result.text == "template text" and result.model == "template"
    assert {row["error_type"] for row in result.failures} == {"FreePlanRequired"}


def test_an_upgrade_is_noticed_when_the_check_expires(groq, monkeypatch):
    assert not _ask().fallback
    groq.plan = (200, {"data": []})
    monkeypatch.setattr(groq_free, "PLAN_CHECK_SECONDS", 0)
    assert _ask().fallback
    assert len(groq.sent) == 1


def test_only_the_configured_models_are_ever_used(groq):
    groq.active = ["something-else"]
    result = _ask()
    assert groq.sent == [] and result.fallback
    assert {row["error_type"] for row in result.failures} == {"ModelUnavailable"}


def test_rate_limited_model_is_left_alone_until_the_limit_resets(groq):
    limited = _response(429, {}, {"retry-after": "120"})
    groq.chat = {"primary": limited}
    first, second = _ask(), _ask()
    assert first.model == second.model == "backup"
    assert [body["model"] for body in groq.sent] == ["primary", "backup", "backup"]
    failure = first.failures[0]
    assert failure["error_type"] == "RateLimited"
    assert "HTTP 429; retry after 120 s" in failure["message"]

    groq.chat["backup"] = limited
    assert _ask().text == "template text"


def test_http_errors_and_cut_off_replies_fall_back_without_details(groq):
    groq.chat = {"primary": _response(503, {}), "backup": _reply("Half a sen", "length")}
    result = _ask()
    assert result.text == "template text"
    assert [row["error_type"] for row in result.failures] == ["HTTPError", "IncompleteReply"]
    assert "HTTP 503" in result.failures[0]["message"]
    assert result.calls[1]["completion_tokens"] == 30  # used tokens are still counted
    assert "G-SECRET" not in str(result.failures) + str(result.calls)


def test_reply_with_other_values_than_the_verified_text_is_rejected(groq):
    verified = "Unhealthy air: 229 (Very unhealthy) from 20:00 PKT on 15 Dec."
    groq.chat = {
        "primary": _reply("Expect an AQI of 230 from 20:00 PKT on 15 Dec."),
        "backup": _reply("From 20:00 PKT on 15 Dec, an AQI of 229 (Very unhealthy) is expected."),
    }
    result = call_with_fallback(
        _settings(), "run", "alert", "prompt", verified, NOW, check=same_numbers
    )
    assert result.model == "backup"
    assert [row["error_type"] for row in result.failures] == ["ChangedValue"]


def test_missing_key_never_contacts_groq(groq):
    assert _ask(_settings("")).fallback
    assert groq.checks == 0 and groq.sent == []


def test_check_groq_command(groq, capsys):
    assert cli.cmd_check_groq(_settings()) == 0
    assert "plan: free" in capsys.readouterr().out
    groq_free.reset()
    groq.active = ["primary"]
    assert cli.cmd_check_groq(_settings()) == 1
    assert groq.sent == []
