"""Paired significance tests between a baseline report and a candidate report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from llm_judge_eval.schemas import (
    EvaluationReport,
    PairwiseJudgment,
    PointwiseJudgment,
    SignificanceTestResult,
)
from llm_judge_eval.stats.significance import mcnemar_test, paired_permutation_test

MIN_PAIRED_SAMPLES = 5


def _groups[JudgmentT: PointwiseJudgment | PairwiseJudgment](
    judgments: Mapping[str, JudgmentT], ids: Sequence[str]
) -> list[str]:
    return [judgments[i].group_id or i for i in ids]


class PairedComparison:
    """Tests whether the candidate's per-sample results differ from the baseline's.

    Correctness uses McNemar's test, which assumes independent samples. When samples share a
    question, it uses a permutation test that flips whole questions instead. Pointwise Brier
    errors always use a permutation test, by question where there is one.
    A test is skipped when labels are missing or fewer than `MIN_PAIRED_SAMPLES` pairs exist.
    """

    def __init__(
        self, baseline: EvaluationReport, candidate: EvaluationReport, *, alpha: float
    ) -> None:
        self._verdicts: SignificanceTestResult | None = None
        self._probabilities: SignificanceTestResult | None = None
        if baseline.mode != candidate.mode:
            return
        if candidate.mode == "pointwise":
            before = {r.sample_id: r for r in baseline.pointwise_results}
            after = {r.sample_id: r for r in candidate.pointwise_results}
            self._test_correctness(before, after, alpha)
            self._test_brier_errors(before, after, alpha)
        else:
            self._test_correctness(
                {r.sample_id: r for r in baseline.pairwise_results},
                {r.sample_id: r for r in candidate.pairwise_results},
                alpha,
            )

    @property
    def tests(self) -> list[SignificanceTestResult]:
        """The tests that could run."""
        return [t for t in (self._verdicts, self._probabilities) if t is not None]

    @property
    def confirms_worse_verdicts(self) -> bool:
        return self._supports_drop(self._verdicts)

    @property
    def confirms_worse_probabilities(self) -> bool:
        return self._supports_drop(self._probabilities)

    @staticmethod
    def _supports_drop(test: SignificanceTestResult | None) -> bool:
        """A test that could not run counts as support: missing evidence is not good news."""
        return test is None or bool(test.statistically_significant and test.candidate_worse)

    def _test_correctness[JudgmentT: PointwiseJudgment | PairwiseJudgment](
        self, before: Mapping[str, JudgmentT], after: Mapping[str, JudgmentT], alpha: float
    ) -> None:
        common = sorted(before.keys() & after)
        pairs = [(before[i].is_correct, after[i].is_correct) for i in common]
        if len(pairs) < MIN_PAIRED_SAMPLES or any(b is None or a is None for b, a in pairs):
            return
        old, new = [int(bool(b)) for b, _ in pairs], [int(bool(a)) for _, a in pairs]
        if any(after[i].group_id for i in common):
            result = paired_permutation_test(old, new, alpha=alpha, groups=_groups(after, common))
            result.test_name = "verdicts_permutation_by_group"
        else:
            result = mcnemar_test(old, new, alpha=alpha)
        result.candidate_worse = sum(new) < sum(old)
        self._verdicts = result

    def _test_brier_errors(
        self,
        before: Mapping[str, PointwiseJudgment],
        after: Mapping[str, PointwiseJudgment],
        alpha: float,
    ) -> None:
        common = [i for i in sorted(before.keys() & after) if before[i].scored and after[i].scored]
        pairs = [(before[i].brier_error, after[i].brier_error) for i in common]
        old = [b for b, _ in pairs if b is not None]
        new = [a for _, a in pairs if a is not None]
        if len(pairs) < MIN_PAIRED_SAMPLES or not len(old) == len(new) == len(pairs):
            return
        result = paired_permutation_test(old, new, alpha=alpha, groups=_groups(after, common))
        result.candidate_worse = sum(new) > sum(old)
        self._probabilities = result
