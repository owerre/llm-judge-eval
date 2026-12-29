"""Model-agnostic LLM judge providers and factory."""

from __future__ import annotations

from pathlib import Path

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
from llm_judge_eval.providers.recorded import RecordedJudgeProvider

# These judges never read the rubric, so their results say nothing about a rubric change.
RUBRIC_BLIND_PROVIDERS = frozenset({"mock", "recorded"})


def build_provider(config: ProviderConfig, root: Path | None = None) -> JudgeProvider:
    """Create the configured judge provider. Relative paths are resolved against `root`."""
    if config.type == "mock":
        return MockJudgeProvider(config)
    if config.type == "recorded":
        return RecordedJudgeProvider(config, root if root is not None else Path.cwd())
    if config.type == "openai_compat":
        return OpenAICompatibleProvider(config)
    raise ValueError(f"Unsupported provider type: {config.type}")


__all__ = [
    "RUBRIC_BLIND_PROVIDERS",
    "JudgeCompletion",
    "JudgeProvider",
    "MalformedJudgeOutputError",
    "MockJudgeProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "RateLimitError",
    "RecordedJudgeProvider",
    "TokenBucketRateLimiter",
    "build_provider",
    "parse_judge_json",
]
