"""Unit tests verifying statistical metrics against analytical ground truth."""

from __future__ import annotations

import math

import pytest

from llm_judge_eval.schemas import (
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
)
from llm_judge_eval.stats.metrics import (
    brier_score,
    compute_pairwise_metrics,
    compute_pointwise_metrics,
    expected_calibration_error,
)


@pytest.mark.unit
def test_brier_score_exact_values() -> None:
    assert brier_score([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]) == pytest.approx(0.0)
    assert brier_score([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    assert brier_score([1, 0], [0.8, 0.2]) == pytest.approx(0.04)


@pytest.mark.unit
def test_expected_calibration_error_perfect_and_miscalibrated() -> None:
    # 5 at 0.8 (4/5 positive -> 0 error); 5 at 0.2 (1/5 positive -> 0 error)
    y_true = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    y_prob = [0.8, 0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 0.2, 0.2, 0.2]
    assert expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.0, abs=1e-9)

    # Completely overconfident wrong predictions
    assert expected_calibration_error(
        [0, 0, 1, 1], [0.95, 0.95, 0.05, 0.05], n_bins=10
    ) == pytest.approx(0.95)


@pytest.mark.unit
def test_pointwise_metrics_perfect_agreement() -> None:
    samples = [
        PointwiseSample(
            sample_id=f"s-{i}",
            prompt="q",
            response="r",
            human_score=5 if i < 5 else 1,
            human_pass=i < 5,
        )
        for i in range(10)
    ]
    judgments = [
        PointwiseJudgment(
            sample_id=f"s-{i}",
            raw_score=5.0 if i < 5 else 1.0,
            normalized_prob=0.95 if i < 5 else 0.05,
            predicted_pass=i < 5,
        )
        for i in range(10)
    ]
    m = compute_pointwise_metrics(samples, judgments, use_calibrated=False, n_bootstrap=200)
    assert m.accuracy == 1.0
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0
    assert m.cohens_kappa == 1.0
    assert m.weighted_kappa == 1.0
    assert m.spearman_rho == pytest.approx(1.0)
    assert m.brier_score is not None and math.isclose(m.brier_score, 0.0025, abs_tol=1e-4)
    assert m.accuracy_ci is not None and m.accuracy_ci.lower == 1.0


@pytest.mark.unit
def test_pairwise_metrics_agreement() -> None:
    samples = [
        PairwiseSample(
            sample_id="p1", prompt="q", response_a="a", response_b="b", human_preference="A"
        ),
        PairwiseSample(
            sample_id="p2", prompt="q", response_a="a", response_b="b", human_preference="B"
        ),
        PairwiseSample(
            sample_id="p3", prompt="q", response_a="a", response_b="b", human_preference="tie"
        ),
    ]
    judgments = [
        PairwiseJudgment(sample_id="p1", preference_ab="A", final_preference="A", confidence=0.9),
        PairwiseJudgment(sample_id="p2", preference_ab="B", final_preference="B", confidence=0.8),
        PairwiseJudgment(sample_id="p3", preference_ab="A", final_preference="tie", confidence=0.5),
    ]
    m = compute_pairwise_metrics(samples, judgments, n_bootstrap=200)
    assert m.accuracy == 1.0
    assert m.cohens_kappa == 1.0
