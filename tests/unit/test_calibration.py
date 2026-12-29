"""Unit tests verifying Platt, Isotonic, and Temperature calibration."""

from __future__ import annotations

import numpy as np
import pytest

from llm_judge_eval.stats.calibration import build_calibrator, cross_validated_calibration


def _synthetic_overconfident_judge(n: int = 200, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    latent = rng.normal(0.0, 1.4, size=n)
    true_probs = 1.0 / (1.0 + np.exp(-latent))
    y_true = rng.binomial(1, true_probs)
    # Judge is systematically overconfident & shifted upward
    raw_probs = 1.0 / (1.0 + np.exp(-(3.0 * latent + 1.2)))
    return raw_probs, y_true


@pytest.mark.unit
@pytest.mark.parametrize("method", ["platt", "isotonic", "temperature"])
def test_calibration_reduces_brier_and_ece_out_of_fold(method: str) -> None:
    raw_probs, y_true = _synthetic_overconfident_judge()
    oof, summary, full_cal = cross_validated_calibration(
        raw_probs.tolist(),
        y_true.tolist(),
        method=method,  # type: ignore[arg-type]
        n_folds=5,
        ece_bins=10,
        seed=42,
    )
    assert oof.shape == raw_probs.shape
    assert np.all((oof >= 0.0) & (oof <= 1.0))
    assert summary.calibrated_brier < summary.raw_brier
    assert summary.calibrated_ece < summary.raw_ece
    assert summary.brier_improvement > 0.0
    assert summary.ece_improvement > 0.0
    assert isinstance(full_cal.parameters(), dict)


@pytest.mark.unit
def test_unfitted_calibrator_raises() -> None:
    cal = build_calibrator("platt")
    with pytest.raises(RuntimeError, match="fitted"):
        cal.predict([0.5, 0.7])


@pytest.mark.unit
@pytest.mark.parametrize("method", ["platt", "isotonic", "temperature", "none"])
def test_one_class_of_labels_leaves_probabilities_unchanged(method: str) -> None:
    calibrator = build_calibrator(method).fit([0.2, 0.9], [1, 1])  # type: ignore[arg-type]
    assert calibrator.predict([0.3]) == pytest.approx([0.3])
    assert calibrator.parameters() == {}
