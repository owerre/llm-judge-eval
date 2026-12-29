"""Statistical evaluation metrics, calibration, bias diagnostics, and significance testing."""

from llm_judge_eval.stats.bias import compute_pairwise_bias, compute_pointwise_bias
from llm_judge_eval.stats.calibration import (
    ScoreCalibrator,
    build_calibrator,
    cross_validated_calibration,
)
from llm_judge_eval.stats.metrics import (
    brier_score,
    compute_pairwise_metrics,
    compute_pointwise_metrics,
    compute_reference_points,
    compute_slices,
    expected_calibration_error,
)
from llm_judge_eval.stats.significance import (
    bootstrap_ci,
    mcnemar_test,
    paired_permutation_test,
)

__all__ = [
    "ScoreCalibrator",
    "bootstrap_ci",
    "brier_score",
    "build_calibrator",
    "compute_pairwise_bias",
    "compute_pairwise_metrics",
    "compute_pointwise_bias",
    "compute_pointwise_metrics",
    "compute_reference_points",
    "compute_slices",
    "cross_validated_calibration",
    "expected_calibration_error",
    "mcnemar_test",
    "paired_permutation_test",
]
