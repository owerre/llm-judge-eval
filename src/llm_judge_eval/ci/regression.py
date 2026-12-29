"""Paired significance tests between a baseline report and a candidate report."""

from __future__ import annotations

from collections.abc import Mapping

from llm_judge_eval.schemas import (
    EvaluationReport,
    PairwiseJudgment,
    PointwiseJudgment,
    SignificanceTestResult,
)
from llm_judge_eval.stats.significance import mcnemar_test, paired_permutation_test

MIN_PAIRED_SAMPLES = 5


class PairedComparison:
    """Tests whether the candidate's per-sample results differ from the baseline's.

    Correctness uses McNemar's test. Pointwise Brier errors use a sign-flip permutation test.
    A test is skipped when labels are missing or fewer than `MIN_PAIRED_SAMPLES` pairs exist.
    """

    def __init__(
        self, baseline: EvaluationReport, candidate: EvaluationReport, *, alpha: float
    ) -> None:
        self.tests: list[SignificanceTestResult] = []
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

    def confirms_regression(self, test_name: str) -> bool:
        """Whether `test_name` supports a drop. A test that could not run counts as support."""
        matching = [t for t in self.tests if t.test_name == test_name]
        return not matching or any(
            t.statistically_significant and t.candidate_worse for t in matching
        )

    def _test_correctness[JudgmentT: PointwiseJudgment | PairwiseJudgment](
        self, before: Mapping[str, JudgmentT], after: Mapping[str, JudgmentT], alpha: float
    ) -> None:
        pairs = [(before[i].is_correct, after[i].is_correct) for i in sorted(before.keys() & after)]
        if len(pairs) < MIN_PAIRED_SAMPLES or any(b is None or a is None for b, a in pairs):
            return
        old, new = [int(bool(b)) for b, _ in pairs], [int(bool(a)) for _, a in pairs]
        result = mcnemar_test(old, new, alpha=alpha)
        result.candidate_worse = sum(new) < sum(old)
        self.tests.append(result)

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
        result = paired_permutation_test(old, new, alpha=alpha)
        result.candidate_worse = sum(new) > sum(old)
        self.tests.append(result)
