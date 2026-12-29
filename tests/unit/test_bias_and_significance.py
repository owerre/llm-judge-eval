"""Unit tests for position bias, verbosity bias, judge consistency, and significance tests."""

from __future__ import annotations

import numpy as np
import pytest

from llm_judge_eval.schemas import (
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
)
from llm_judge_eval.stats.bias import compute_pairwise_bias, compute_pointwise_bias
from llm_judge_eval.stats.significance import bootstrap_ci, mcnemar_test, paired_permutation_test


@pytest.mark.unit
def test_position_bias_detects_first_slot_flip() -> None:
    samples = [
        PairwiseSample(
            sample_id=f"p-{i}",
            prompt="q",
            response_a="short",
            response_b="longer text",
            human_preference="A",
        )
        for i in range(4)
    ]
    # Always picks slot 1 (A in AB, B-mapped in BA) -> 100% flip & first-slot rate
    judgments = [
        PairwiseJudgment(
            sample_id=f"p-{i}",
            preference_ab="A",
            preference_ba_mapped="B",
            final_preference="tie",
            confidence=0.5,
            position_consistent=False,
        )
        for i in range(4)
    ]
    bias = compute_pairwise_bias(samples, judgments)
    assert bias.position_flip_rate == pytest.approx(1.0)
    assert bias.position_first_slot_rate == pytest.approx(1.0)
    assert bias.position_n_pairs == 4


@pytest.mark.unit
def test_verbosity_bias_and_consistency_diagnostics() -> None:
    samples = [
        PointwiseSample(
            sample_id=f"s-{i}",
            prompt="q",
            response="x" * (50 + i * 80),
            human_score=3,
            human_pass=True,
        )
        for i in range(8)
    ]
    # Judge linearly rewards length even though human score is constant 3
    judgments = [
        PointwiseJudgment(
            sample_id=f"s-{i}",
            raw_score=min(5.0, 1.5 + i * 0.45),
            normalized_prob=0.6,
            predicted_pass=True,
            trial_scores=[min(5.0, 1.5 + i * 0.45), min(5.0, 1.5 + i * 0.45)],
        )
        for i in range(8)
    ]
    bias = compute_pointwise_bias(samples, judgments)
    assert bias.verbosity_score_spearman is not None and bias.verbosity_score_spearman > 0.9
    assert bias.verbosity_error_spearman is not None and bias.verbosity_error_spearman > 0.9
    assert bias.consistency_exact_match == pytest.approx(1.0)
    assert bias.consistency_mean_std == pytest.approx(0.0)


@pytest.mark.unit
def test_mcnemar_and_permutation_significance() -> None:
    # Strong degradation: baseline right on 18/20, candidate right on 5/20
    base = [1] * 18 + [0] * 2
    cand = [1] * 5 + [0] * 15
    res = mcnemar_test(base, cand, alpha=0.05)
    assert res.statistically_significant is True
    assert res.p_value < 0.01

    # Identical scores -> p = 1.0, not significant
    same = paired_permutation_test([0.8, 0.6, 0.9, 0.4], [0.8, 0.6, 0.9, 0.4], n_permutations=500)
    assert same.statistically_significant is False
    assert same.p_value == 1.0

    # Bootstrap CI bounds contain point estimate
    ci = bootstrap_ci(
        np.array([1, 1, 1, 0, 0, 1, 0, 1]),
        np.array([1, 1, 0, 0, 0, 1, 0, 1]),
        lambda a, b: float(np.mean(a == b)),
        n_bootstrap=500,
    )
    assert ci.lower <= ci.estimate <= ci.upper


@pytest.mark.unit
def test_partial_verbosity_bias_false_positive_rate_under_null() -> None:
    """With zero length bias, partial Spearman controlling for human_score stays calibrated."""
    rng = np.random.default_rng(123)
    false_positives = 0
    n_runs = 100
    for _ in range(n_runs):
        # Dataset where human_score correlates strongly with response length
        human_scores = rng.integers(1, 6, size=60)
        lengths = (60 + 40 * human_scores + rng.normal(0, 25, size=60)).clip(30).astype(int)
        # Judge has ZERO length bias: depends only on human_score + independent noise
        judge_scores = np.clip(human_scores + rng.normal(0, 0.5, size=60), 1.0, 5.0)
        samples = [
            PointwiseSample(
                sample_id=f"s-{i}",
                prompt="q",
                response="a" * int(lengths[i]),
                human_score=int(human_scores[i]),
                human_pass=bool(human_scores[i] >= 4),
            )
            for i in range(60)
        ]
        judgments = [
            PointwiseJudgment(
                sample_id=f"s-{i}",
                raw_score=float(judge_scores[i]),
                normalized_prob=0.5,
                predicted_pass=True,
            )
            for i in range(60)
        ]
        bias = compute_pointwise_bias(samples, judgments)
        if bias.verbosity_error_p_value is not None and bias.verbosity_error_p_value < 0.05:
            false_positives += 1
    assert false_positives <= 12, f"Expected ~5% FPR under null, got {false_positives}%"
