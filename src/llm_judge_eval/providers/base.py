"""Provider protocol, token-bucket rate limiter, retry helper, and JSON output parser."""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.schemas import UsageStats

logger = logging.getLogger("llm_judge_eval.providers")


class ProviderError(RuntimeError):
    """Base exception for judge provider failures."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class RateLimitError(ProviderError):
    """Raised when an upstream LLM provider returns HTTP 429 or throttling."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class MalformedJudgeOutputError(ProviderError):
    """Raised when a judge response cannot be parsed into valid structured JSON."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


@dataclass(frozen=True)
class JudgeCompletion:
    """Raw completion returned by any JudgeProvider implementation."""

    content: str
    usage: UsageStats


class JudgeProvider(Protocol):
    """Model-agnostic interface for LLM-as-a-Judge providers."""

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> JudgeCompletion: ...


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter for bounding API request rate."""

    def __init__(self, rate_per_second: float, capacity: float | None = None) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self._rate = rate_per_second
        self._capacity = capacity if capacity is not None else max(1.0, rate_per_second)
        self._tokens = self._capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> None:
        """Block until the requested number of tokens is available."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                wait_seconds = (tokens - self._tokens) / self._rate
            time.sleep(wait_seconds)


def call_with_retries[T](
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 0.25,
    max_delay_seconds: float = 8.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute a callable with exponential backoff and jitter on retryable ProviderErrors."""
    attempt = 0
    while True:
        try:
            return fn()
        except ProviderError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            delay = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            jittered = delay * (0.75 + 0.5 * random.random())
            log_event(
                logger,
                logging.WARNING,
                "Retrying provider call after transient failure",
                attempt=attempt + 1,
                max_retries=max_retries,
                delay_seconds=round(jittered, 3),
                error=str(exc),
            )
            sleep_fn(jittered)
            attempt += 1


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


_CLOSING_RATIONALE_RE = re.compile(r'(.*?"rationale"\s*:\s*")(.*)("\s*\})', re.DOTALL)
_BARE_QUOTE_RE = re.compile(r'(?<!\\)"')


def _loads_with_quoted_rationale(text: str) -> Any:
    """Load JSON, allowing unescaped quotes inside a closing rationale.

    Models often quote the answers there. Only that text is repaired: the verdict before it must
    be valid as it is, and anything after it becomes part of the rationale.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _CLOSING_RATIONALE_RE.fullmatch(text)
        if match is None:
            raise
        start, rationale, end = match.groups()
        return json.loads(start + _BARE_QUOTE_RE.sub(r"\"", rationale) + end)


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from a judge completion."""
    text = raw_text.strip()
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = _loads_with_quoted_rationale(text)
    except json.JSONDecodeError as exc:
        raise MalformedJudgeOutputError(f"Invalid JSON from judge: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MalformedJudgeOutputError("Judge JSON payload must be an object")
    return parsed


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1k: float,
    output_cost_per_1k: float,
) -> float:
    """Estimate USD inference cost from token counts and per-1K token rates."""
    return (prompt_tokens / 1000.0) * input_cost_per_1k + (
        completion_tokens / 1000.0
    ) * output_cost_per_1k
