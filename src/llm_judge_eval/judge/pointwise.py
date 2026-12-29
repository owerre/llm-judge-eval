"""Pointwise judge: scores one response, optionally over repeated trials."""

from __future__ import annotations

from typing import Any, ClassVar, NamedTuple

import numpy as np

from llm_judge_eval.judge.base import Judge
from llm_judge_eval.judge.parsing import parse_numeric_score
from llm_judge_eval.providers.base import (
    JudgeProvider,
    MalformedJudgeOutputError,
    ProviderError,
)
from llm_judge_eval.rubrics import render_pointwise_prompt
from llm_judge_eval.schemas import (
    EvalMode,
    PointwiseJudgment,
    PointwiseSample,
    Rubric,
    UsageStats,
)


class _Verdict(NamedTuple):
    score: float
    pass_probability: float
    rationale: str


class PointwiseJudge(Judge[PointwiseSample, PointwiseJudgment]):
    """Averages the score and pass probability of `consistency_trials` calls per sample."""

    mode: ClassVar[EvalMode] = "pointwise"

    def __init__(
        self,
        provider: JudgeProvider,
        rubric: Rubric,
        *,
        consistency_trials: int = 1,
        max_retries: int = 2,
        max_parse_errors: int = 5,
        max_concurrency: int = 1,
    ) -> None:
        super().__init__(
            provider,
            rubric,
            max_retries=max_retries,
            max_parse_errors=max_parse_errors,
            max_concurrency=max_concurrency,
        )
        self._trials = consistency_trials

    def _judge_sample(self, sample: PointwiseSample, calls: list[UsageStats]) -> PointwiseJudgment:
        prompts = render_pointwise_prompt(self._rubric, sample)
        verdicts: list[_Verdict] = []
        error: str | None = None
        for trial in range(self._trials):
            try:
                verdicts.append(
                    self._ask(
                        prompts,
                        self._parse,
                        metadata={
                            "sample_id": sample.sample_id,
                            "content_hash": sample.content_hash(),
                            "trial": trial,
                        },
                        calls=calls,
                    )
                )
            except ProviderError as exc:
                if not verdicts:
                    raise
                # Earlier trials still count; the error is kept in the report.
                self._log_failure(sample.sample_id, exc, trial=trial)
                error = str(exc)
                break

        probability = float(np.mean([v.pass_probability for v in verdicts]))
        predicted_pass = probability >= self._rubric.pass_threshold
        return PointwiseJudgment(
            sample_id=sample.sample_id,
            raw_score=round(float(np.mean([v.score for v in verdicts])), 4),
            normalized_prob=round(probability, 4),
            predicted_pass=predicted_pass,
            human_score=sample.human_score,
            human_pass=sample.human_pass,
            is_correct=predicted_pass == sample.human_pass,
            rationale=verdicts[0].rationale,
            parse_error=error,
            trial_scores=[round(v.score, 4) for v in verdicts],
        )

    def _unscored(self, sample: PointwiseSample, error: str) -> PointwiseJudgment:
        return PointwiseJudgment(
            sample_id=sample.sample_id,
            raw_score=float(self._rubric.scale_min),
            normalized_prob=0.0,
            predicted_pass=False,
            human_score=sample.human_score,
            human_pass=sample.human_pass,
            is_correct=False,
            scored=False,
            parse_error=error,
        )

    def _parse(self, reply: dict[str, Any]) -> _Verdict:
        low, high = self._rubric.scale_min, self._rubric.scale_max
        if "score" not in reply:
            raise MalformedJudgeOutputError("Pointwise JSON missing 'score' field")
        score = parse_numeric_score(reply["score"], low, high)
        if "pass_probability" in reply:
            probability = parse_numeric_score(reply["pass_probability"], 0, 1)
        else:
            probability = (score - low) / float(high - low)
        return _Verdict(score, probability, str(reply.get("rationale", "")))
