"""Model-agnostic LLM judge providers and factory."""

from __future__ import annotations

from llm_judge_eval.config import ProviderConfig
from llm_judge_eval.providers.base import (
    JudgeCompletion,
    JudgeProvider,
    MalformedJudgeOutputError,
    ProviderError,
    RateLimitError,
    TokenBucketRateLimiter,
    parse_judge_json,
)
from llm_judge_eval.providers.mock import MockJudgeProvider
from llm_judge_eval.providers.openai_compat import OpenAICompatibleProvider


def build_provider(config: ProviderConfig) -> JudgeProvider:
    """Instantiate a judge provider from configuration."""
    if config.type == "mock":
        return MockJudgeProvider(config)
    if config.type == "openai_compat":
        return OpenAICompatibleProvider(config)
    raise ValueError(f"Unsupported provider type: {config.type}")


__all__ = [
    "JudgeCompletion",
    "JudgeProvider",
    "MalformedJudgeOutputError",
    "MockJudgeProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "RateLimitError",
    "TokenBucketRateLimiter",
    "build_provider",
    "parse_judge_json",
]
