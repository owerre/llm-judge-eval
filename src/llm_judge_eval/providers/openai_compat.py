"""OpenAI-compatible HTTP judge provider with rate limiting, retries, and cost telemetry."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from llm_judge_eval.config import ProviderConfig
from llm_judge_eval.providers.base import (
    JudgeCompletion,
    ProviderError,
    RateLimitError,
    TokenBucketRateLimiter,
    call_with_retries,
    estimate_cost_usd,
)
from llm_judge_eval.schemas import UsageStats


class OpenAICompatibleProvider:
    """HTTP provider compatible with OpenAI, vLLM, OpenRouter, Together, and Ollama APIs."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._rate_limiter = TokenBucketRateLimiter(config.rate_limit_rps)
        self._client = client if client is not None else httpx.Client()

    @property
    def name(self) -> str:
        return "openai_compat"

    @property
    def model(self) -> str:
        return self._config.model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> JudgeCompletion:
        _ = metadata  # local bookkeeping such as sample ids is never sent to the API
        headers = {"Authorization": f"Bearer {self._api_key()}"}
        payload = self._payload(system_prompt, user_prompt)

        def _request() -> JudgeCompletion:
            self._rate_limiter.acquire()
            start = time.perf_counter()
            response = self._post(payload, headers)
            latency_ms = (time.perf_counter() - start) * 1000.0
            return self._parse(response, latency_ms)

        return call_with_retries(_request, max_retries=self._config.max_retries)

    def _api_key(self) -> str:
        api_key = os.environ.get(self._config.api_key_env, "").strip()
        if not api_key:
            raise ProviderError(
                f"Missing API key in environment variable '{self._config.api_key_env}'",
                retryable=False,
            )
        return api_key

    def _payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._config.model,
            "max_tokens": self._config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # Some models answer HTTP 400 to these two, so each can be left out in the config.
        if self._config.temperature is not None:
            payload["temperature"] = self._config.temperature
        if self._config.response_format != "none":
            payload["response_format"] = {"type": self._config.response_format}
        return payload

    def _post(self, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        url = f"{self._config.base_url.rstrip('/')}/chat/completions"
        try:
            response = self._client.post(
                url, json=payload, headers=headers, timeout=self._config.timeout_seconds
            )
        except httpx.TransportError as exc:
            raise ProviderError(f"Network error calling judge API: {exc}", retryable=True) from exc
        if response.status_code == 429:
            raise RateLimitError("Upstream LLM provider returned HTTP 429 rate limit")
        if response.status_code >= 500:
            raise ProviderError(
                f"Upstream LLM provider returned HTTP {response.status_code}", retryable=True
            )
        if response.status_code >= 400:
            raise ProviderError(
                f"Judge API rejected request (HTTP {response.status_code}): {response.text[:300]}",
                retryable=False,
            )
        return response

    def _parse(self, response: httpx.Response, latency_ms: float) -> JudgeCompletion:
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                "Judge API returned a body that is not JSON", retryable=True
            ) from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"Unexpected chat completion response structure: {exc}", retryable=False
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Judge API returned an empty completion", retryable=True)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cost = estimate_cost_usd(
            prompt_tokens,
            completion_tokens,
            self._config.input_cost_per_1k_usd,
            self._config.output_cost_per_1k_usd,
        )
        return JudgeCompletion(
            content=content,
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=int(usage.get("total_tokens", prompt_tokens + completion_tokens)),
                latency_ms=round(latency_ms, 2),
                estimated_cost_usd=round(cost, 6),
            ),
        )
