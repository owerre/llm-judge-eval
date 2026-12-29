"""Samples that share a question are not independent, and the statistics must know it."""

from __future__ import annotations

import numpy as np
import pytest

from llm_judge_eval.stats import bootstrap_ci, cross_validated_calibration, paired_permutation_test

pytestmark = pytest.mark.unit

# 20 questions with 10 samples each. Every sample of a question has the same result.
GROUPS = [f"q{i // 10}" for i in range(200)]
CORRECT = np.array([int((i // 10) % 2 == 0) for i in range(200)])


def _mean_equal(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


def test_bootstrap_by_group_is_wider() -> None:
    truth = np.ones(200, dtype=int)
    alone = bootstrap_ci(truth, CORRECT, _mean_equal)
    grouped = bootstrap_ci(truth, CORRECT, _mean_equal, groups=GROUPS)
    assert grouped.estimate == alone.estimate == 0.5
    assert grouped.upper - grouped.lower > 2 * (alone.upper - alone.lower)


def test_three_bad_questions_are_not_thirty_independent_failures() -> None:
    before = [1.0] * 200
    after = [0.0 if i < 30 else 1.0 for i in range(200)]
    assert paired_permutation_test(before, after).p_value < 0.001
    assert paired_permutation_test(before, after, groups=GROUPS).p_value > 0.2


def test_calibration_never_learns_from_the_question_it_corrects() -> None:
    """Labels follow the question, not the probability, so honest folds find nothing to learn."""
    rng = np.random.default_rng(0)
    probs = np.repeat(rng.uniform(0.2, 0.8, 20), 10)
    _, leaky, _ = cross_validated_calibration(probs, CORRECT, method="isotonic")
    _, honest, _ = cross_validated_calibration(probs, CORRECT, method="isotonic", groups=GROUPS)
    assert honest.calibrated_brier > leaky.calibrated_brier + 0.1


def test_replies_of_exactly_zero_or_one_do_not_ruin_the_fit() -> None:
    """A judge that says 100% and is right 85% of the time must come out near 85%."""
    rng = np.random.default_rng(1)
    truth = rng.uniform(size=600) < 0.5
    says_pass = np.where(rng.uniform(size=600) < 0.85, truth, ~truth)
    for method in ("platt", "temperature"):
        corrected, summary, _ = cross_validated_calibration(
            says_pass.astype(float).tolist(), truth.astype(int).tolist(), method=method
        )
        assert corrected[says_pass].mean() == pytest.approx(0.85, abs=0.04)
        assert summary.calibrated_ece < 0.05 < summary.raw_ece


def test_groups_must_match_the_samples() -> None:
    with pytest.raises(ValueError, match="one entry per sample"):
        paired_permutation_test([1.0, 0.0], [0.0, 1.0], groups=["a"])
