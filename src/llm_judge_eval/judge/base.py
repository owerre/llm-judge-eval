"""Shared judge behavior: retries, failure limits, usage accounting, and logging."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.providers.base import (
    JudgeProvider,
    MalformedJudgeOutputError,
    ProviderError,
    call_with_retries,
    parse_judge_json,
)
from llm_judge_eval.schemas import (
    EvalMode,
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
    Rubric,
    UsageStats,
)

logger = logging.getLogger("llm_judge_eval.judge")


class Judge[
    SampleT: PointwiseSample | PairwiseSample,
    JudgmentT: PointwiseJudgment | PairwiseJudgment,
](ABC):
    """Judges a list of samples with one rubric.

    Subclasses say how to judge one sample. Human labels are never sent to the provider.
    """

    mode: ClassVar[EvalMode]

    def __init__(
        self,
        provider: JudgeProvider,
        rubric: Rubric,
        *,
        max_retries: int = 2,
        max_parse_errors: int = 5,
    ) -> None:
        if rubric.mode != self.mode:
            raise ValueError(
                f"Rubric '{rubric.id}' has mode='{rubric.mode}', expected '{self.mode}'"
            )
        self._provider = provider
        self._rubric = rubric
        self._max_retries = max_retries
        self._max_parse_errors = max_parse_errors

    def evaluate(self, samples: Sequence[SampleT]) -> tuple[list[JudgmentT], UsageStats]:
        """Judge every sample, stopping once more than `max_parse_errors` have no usable answer."""
        judgments: list[JudgmentT] = []
        failures = 0
        for sample in samples:
            calls: list[UsageStats] = []
            try:
                judgment = self._judge_sample(sample, calls)
            except ProviderError as exc:
                failures += 1
                self._log_failure(sample.sample_id, exc)
                if failures > self._max_parse_errors:
                    raise ProviderError(
                        f"Exceeded max_parse_errors ({self._max_parse_errors}): {exc}",
                        retryable=False,
                    ) from exc
                judgment = self._unscored(sample, str(exc))
            judgment.group_id = sample.group_id
            judgment.usage = UsageStats.total(calls)
            judgments.append(judgment)

        usage = UsageStats.total([j.usage for j in judgments])
        log_event(
            logger,
            logging.INFO,
            f"Completed {self.mode} judge evaluation",
            n_samples=len(judgments),
            parse_errors=failures,
            total_tokens=usage.total_tokens,
            cost_usd=usage.estimated_cost_usd,
        )
        return judgments, usage

    @abstractmethod
    def _judge_sample(self, sample: SampleT, calls: list[UsageStats]) -> JudgmentT:
        """Judge one sample, or raise ProviderError when the judge gives no usable answer."""

    @abstractmethod
    def _unscored(self, sample: SampleT, error: str) -> JudgmentT:
        """Build the placeholder recorded for a sample the judge could not answer."""

    def _ask[T](
        self,
        prompts: tuple[str, str],
        parse: Callable[[dict[str, Any]], T],
        *,
        metadata: dict[str, Any],
        calls: list[UsageStats],
    ) -> T:
        """Ask the judge and validate its answer, asking again when the answer is unusable.

        Providers retry their own transport failures, so those are not retried a second time here.
        Every completion is added to `calls`, including unusable ones: they cost money too.
        """
        system_prompt, user_prompt = prompts

        def _attempt() -> T:
            try:
                completion = self._provider.complete(
                    system_prompt, user_prompt, metadata={"mode": self.mode, **metadata}
                )
            except MalformedJudgeOutputError:
                raise
            except ProviderError as exc:
                raise ProviderError(str(exc), retryable=False) from exc
            calls.append(completion.usage)
            return parse(parse_judge_json(completion.content))

        return call_with_retries(_attempt, max_retries=self._max_retries)

    @staticmethod
    def _log_failure(sample_id: str, error: ProviderError, **fields: Any) -> None:
        log_event(
            logger,
            logging.ERROR,
            "Judge evaluation failed for sample",
            sample_id=sample_id,
            error=str(error),
            **fields,
        )
