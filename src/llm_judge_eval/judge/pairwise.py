"""Pairwise judge: compares two responses, optionally in both orders."""

from __future__ import annotations

from typing import Any, ClassVar, NamedTuple

from llm_judge_eval.judge.base import Judge
from llm_judge_eval.judge.parsing import parse_numeric_score, parse_preference
from llm_judge_eval.providers.base import JudgeProvider
from llm_judge_eval.rubrics import render_pairwise_prompt
from llm_judge_eval.schemas import (
    EvalMode,
    PairwiseJudgment,
    PairwisePreference,
    PairwiseSample,
    Rubric,
    UsageStats,
)

_INVERTED: dict[PairwisePreference, PairwisePreference] = {"A": "B", "B": "A", "tie": "tie"}


def _mean_confidence(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else (first + second) / 2.0


class _Verdict(NamedTuple):
    winner: PairwisePreference
    confidence: float | None
    rationale: str
    position_consistent: bool | None


class PairwiseJudge(Judge[PairwiseSample, PairwiseJudgment]):
    """Judges A/B and, with `check_position_swap`, B/A; verdicts that disagree become a tie."""

    mode: ClassVar[EvalMode] = "pairwise"

    def __init__(
        self,
        provider: JudgeProvider,
        rubric: Rubric,
        *,
        check_position_swap: bool = True,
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
        self._check_position_swap = check_position_swap

    def _judge_sample(self, sample: PairwiseSample, calls: list[UsageStats]) -> PairwiseJudgment:
        original = self._judge_order(sample, calls, swap=False)
        final, confidence = original.winner, original.confidence
        swapped_winner: PairwisePreference | None = None
        # Without a swap here, a recorded judge may still know whether its own swap agreed.
        consistent = original.position_consistent

        if self._check_position_swap:
            swapped = self._judge_order(sample, calls, swap=True)
            swapped_winner = _INVERTED[swapped.winner]
            consistent = original.winner == swapped_winner
            if consistent:
                confidence = _mean_confidence(original.confidence, swapped.confidence)
            else:
                final, confidence = "tie", 0.5

        return PairwiseJudgment(
            sample_id=sample.sample_id,
            preference_ab=original.winner,
            preference_ba_mapped=swapped_winner,
            final_preference=final,
            confidence=None if confidence is None else round(confidence, 4),
            position_consistent=consistent,
            human_preference=sample.human_preference,
            is_correct=final == sample.human_preference,
            rationale=original.rationale,
        )

    def _unscored(self, sample: PairwiseSample, error: str) -> PairwiseJudgment:
        return PairwiseJudgment(
            sample_id=sample.sample_id,
            preference_ab="tie",
            final_preference="tie",
            human_preference=sample.human_preference,
            is_correct=False,
            scored=False,
            parse_error=error,
        )

    def _judge_order(
        self, sample: PairwiseSample, calls: list[UsageStats], *, swap: bool
    ) -> _Verdict:
        return self._ask(
            render_pairwise_prompt(self._rubric, sample, swap=swap),
            self._parse,
            metadata={
                "sample_id": sample.sample_id,
                "content_hash": sample.content_hash(),
                "swap": swap,
            },
            calls=calls,
        )

    @staticmethod
    def _parse(reply: dict[str, Any]) -> _Verdict:
        confidence, consistent = reply.get("confidence"), reply.get("position_consistent")
        return _Verdict(
            parse_preference(reply.get("winner")),
            None if confidence is None else parse_numeric_score(confidence, 0, 1),
            str(reply.get("rationale", "")),
            consistent if isinstance(consistent, bool) else None,
        )
