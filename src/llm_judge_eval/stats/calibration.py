"""Probabilistic judge score calibration (Platt, Isotonic, Temperature) with out-of-fold eval."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from llm_judge_eval.schemas import CalibrationMethod, CalibrationSummary
from llm_judge_eval.stats.metrics import brier_score, expected_calibration_error

_EPS = 1e-6


def _to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, _EPS, 1.0 - _EPS)
    return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float64)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), dtype=np.float64)


class ScoreCalibrator:
    """Calibrates raw judge probabilities against human binary ground truth."""

    def __init__(self, method: CalibrationMethod = "platt") -> None:
        self.method = method
        self._platt: LogisticRegression | None = None
        self._isotonic: IsotonicRegression | None = None
        self._temperature: float = 1.0
        self._fitted = False

    def fit(
        self,
        probs: Sequence[float] | np.ndarray,
        y_true: Sequence[int] | np.ndarray,
    ) -> ScoreCalibrator:
        """Fit calibration mapping from raw judge probabilities to empirical human pass rates."""
        p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0 - _EPS)
        y = np.asarray(y_true, dtype=np.int64)
        if p.size == 0 or p.size != y.size:
            raise ValueError("probs and y_true must be non-empty and have matching lengths")

        if self.method == "none" or len(np.unique(y)) < 2:
            self._fitted = True
            return self

        if self.method == "platt":
            logits = _to_logits(p).reshape(-1, 1)
            model = LogisticRegression(solver="lbfgs")
            model.fit(logits, y)
            self._platt = model
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self._isotonic = iso
        elif self.method == "temperature":
            logits = _to_logits(p)

            def _nll(temp: float) -> float:
                scaled = _sigmoid(logits / temp)
                clipped = np.clip(scaled, _EPS, 1.0 - _EPS)
                return float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))

            res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
            self._temperature = float(res.x)
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")

        self._fitted = True
        return self

    def predict(self, probs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Transform raw judge probabilities into calibrated probabilities."""
        if not self._fitted:
            raise RuntimeError("ScoreCalibrator must be fitted before calling predict()")
        p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0 - _EPS)
        if self.method == "none":
            return p
        if self.method == "platt" and self._platt is not None:
            logits = _to_logits(p).reshape(-1, 1)
            return np.asarray(self._platt.predict_proba(logits)[:, 1], dtype=np.float64)
        if self.method == "isotonic" and self._isotonic is not None:
            return np.clip(np.asarray(self._isotonic.predict(p), dtype=np.float64), 0.0, 1.0)
        if self.method == "temperature":
            return _sigmoid(_to_logits(p) / self._temperature)
        return p

    def parameters(self) -> dict[str, Any]:
        """Inspect fitted calibrator parameters for auditability."""
        if self.method == "platt" and self._platt is not None:
            return {
                "slope": round(float(self._platt.coef_[0][0]), 4),
                "intercept": round(float(self._platt.intercept_[0]), 4),
            }
        if self.method == "temperature":
            return {"temperature": round(self._temperature, 4)}
        if self.method == "isotonic" and self._isotonic is not None:
            return {"n_thresholds": len(self._isotonic.X_thresholds_)}
        return {}


def cross_validated_calibration(
    probs: Sequence[float],
    y_true: Sequence[int],
    *,
    method: CalibrationMethod = "platt",
    n_folds: int = 5,
    ece_bins: int = 10,
    pass_threshold: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, CalibrationSummary, ScoreCalibrator]:
    """Evaluate judge calibration using strict Stratified K-Fold out-of-fold predictions.

    Out-of-fold calibration prevents optimistic leakage when evaluating Brier/ECE improvement
    on the same human-annotated dataset. Also returns a full-data fitted calibrator.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)

    class_counts = np.bincount(y) if y.size > 0 else np.array([0])
    min_class = int(np.min(class_counts[class_counts > 0])) if np.any(class_counts > 0) else 0
    effective_folds = min(n_folds, max(2, min_class)) if len(np.unique(y)) >= 2 else 1

    oof_probs = np.copy(p)
    if method != "none" and effective_folds >= 2:
        skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
        for train_idx, val_idx in skf.split(p.reshape(-1, 1), y):
            fold_cal = ScoreCalibrator(method=method).fit(p[train_idx], y[train_idx])
            oof_probs[val_idx] = fold_cal.predict(p[val_idx])

    full_cal = ScoreCalibrator(method=method).fit(p, y)

    raw_brier = brier_score(y.tolist(), p.tolist())
    cal_brier = brier_score(y.tolist(), oof_probs.tolist())
    raw_ece = expected_calibration_error(y.tolist(), p.tolist(), n_bins=ece_bins)
    cal_ece = expected_calibration_error(y.tolist(), oof_probs.tolist(), n_bins=ece_bins)
    raw_acc = float(np.mean((p >= pass_threshold).astype(int) == y))
    cal_acc = float(np.mean((oof_probs >= pass_threshold).astype(int) == y))

    summary = CalibrationSummary(
        method=method,
        n_folds=effective_folds,
        raw_brier=round(raw_brier, 4),
        calibrated_brier=round(cal_brier, 4),
        raw_ece=round(raw_ece, 4),
        calibrated_ece=round(cal_ece, 4),
        raw_accuracy=round(raw_acc, 4),
        calibrated_accuracy=round(cal_acc, 4),
        brier_improvement=round(raw_brier - cal_brier, 4),
        ece_improvement=round(raw_ece - cal_ece, 4),
        parameters=full_cal.parameters(),
    )
    return oof_probs, summary, full_cal
