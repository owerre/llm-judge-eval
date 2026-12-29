"""Unit tests for provider retries, rate limiting, JSON extraction, and HTTP handling."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from llm_judge_eval.config import ProviderConfig, load_config
from llm_judge_eval.providers.base import (
    MalformedJudgeOutputError,
    ProviderError,
    RateLimitError,
    TokenBucketRateLimiter,
    call_with_retries,
    parse_judge_json,
)
from llm_judge_eval.providers.openai_compat import OpenAICompatibleProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_parse_judge_json_handles_fenced_and_raw() -> None:
    assert parse_judge_json('{"score": 4, "rationale": "ok"}')["score"] == 4
    fenced = 'Here is my verdict:\n```json\n{"winner": "A", "confidence": 0.9}\n```'
    assert parse_judge_json(fenced)["winner"] == "A"
    with pytest.raises(MalformedJudgeOutputError):
        parse_judge_json("not valid json at all")


@pytest.mark.unit
def test_unescaped_quotes_are_repaired_in_the_rationale_only() -> None:
    reply = (
        '{"winner": "B", "confidence": 0.72, '
        '"rationale": "Gives the "I" statement, and \\"why\\"."}'
    )
    parsed = parse_judge_json(reply)
    assert (parsed["winner"], parsed["confidence"]) == ("B", 0.72)
    assert parsed["rationale"] == 'Gives the "I" statement, and "why".'

    with pytest.raises(MalformedJudgeOutputError):
        parse_judge_json('{"winner": "B" or "A", "rationale": "Hard to say"}')
    # A verdict given after the rationale is not trusted.
    late = parse_judge_json('{"rationale": "The "first" one", "winner": "A"}')
    assert "winner" not in late


@pytest.mark.unit
def test_call_with_retries_recovers_from_transient_rate_limit() -> None:
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RateLimitError("429")
        return "ok"

    slept: list[float] = []
    result = call_with_retries(flaky, max_retries=3, sleep_fn=slept.append)
    assert result == "ok"
    assert attempts["n"] == 3
    assert len(slept) == 2


@pytest.mark.unit
def test_call_with_retries_does_not_retry_non_retryable() -> None:
    def fatal() -> str:
        raise ProviderError("bad request", retryable=False)

    with pytest.raises(ProviderError, match="bad request"):
        call_with_retries(fatal, max_retries=3, sleep_fn=lambda _: None)


@pytest.mark.unit
def test_token_bucket_rate_limiter_acquires_cleanly() -> None:
    limiter = TokenBucketRateLimiter(rate_per_second=1000.0, capacity=5.0)
    for _ in range(5):
        limiter.acquire()


@pytest.mark.unit
def test_openai_compat_provider_with_mock_transport() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="rate limited")
        body = {
            "choices": [
                {"message": {"content": json.dumps({"score": 4.5, "pass_probability": 0.9})}}
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
        }
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = ProviderConfig(
        type="openai_compat", model="gpt-4o-mini", max_retries=2, rate_limit_rps=1000.0
    )
    provider = OpenAICompatibleProvider(cfg, client=client)

    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-not-real"}):
        completion = provider.complete("sys", "user")

    assert calls["n"] == 2
    assert parse_judge_json(completion.content)["score"] == 4.5
    assert completion.usage.total_tokens == 150
    assert completion.usage.estimated_cost_usd > 0.0


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["dropped", "html", "empty", "null_usage"])
def test_openai_compat_provider_recovers_from_one_bad_reply(failure: str) -> None:
    calls = {"n": 0}

    def reply(content: str | None, usage: dict[str, int] | None) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}], "usage": usage}
        )

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            if failure == "dropped":
                raise httpx.ReadError("connection reset", request=request)
            if failure == "html":
                return httpx.Response(200, text="<html>gateway</html>")
            if failure == "empty":
                return reply(None, None)
        return reply('{"score": 4}', None)

    cfg = ProviderConfig(type="openai_compat", max_retries=1, rate_limit_rps=1000.0)
    provider = OpenAICompatibleProvider(
        cfg, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-not-real"}):
        completion = provider.complete("sys", "user")
    assert parse_judge_json(completion.content)["score"] == 4
    assert calls["n"] == (1 if failure == "null_usage" else 2)


@pytest.mark.unit
def test_settings_a_model_rejects_can_be_left_out() -> None:
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    default = ProviderConfig(type="openai_compat")
    haiku = load_config(REPO_ROOT / "configs/pairwise_haiku.yaml").provider
    keys = {"OPENAI_API_KEY": "test-key-not-real", "ANTHROPIC_API_KEY": "test-key-not-real"}
    with patch.dict(os.environ, keys):
        for cfg in (default, haiku):
            OpenAICompatibleProvider(cfg, client=client).complete("sys", "user")

    assert sent[0]["temperature"] == 0.0
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[1]["model"] == "claude-haiku-5-5"
    assert "temperature" not in sent[1]
    assert "response_format" not in sent[1]
