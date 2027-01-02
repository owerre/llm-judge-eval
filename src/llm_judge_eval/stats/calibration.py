"""Probabilistic judge score calibration (Platt, Isotonic, Temperature) with out-of-fold eval."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from llm_judge_eval.schemas import CalibrationMethod, CalibrationSummary
from llm_judge_eval.stats.metrics import brier_score, expected_calibration_error

_EPS = 1e-6
# Judges often answer exactly 0 or 1. Taken literally, their log-odds are so extreme that a few
# of them decide the whole fit, so no reply counts as more certain than 1% or 99%.
_MAX_CERTAINTY = 0.99


def _clip(probs: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0 - _EPS))


def _to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1.0 - _MAX_CERTAINTY, _MAX_CERTAINTY)
    return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float64)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), dtype=np.float64)


class ScoreCalibrator(ABC):
    """Maps raw judge probabilities to calibrated pass rates.

    Labels with only one class cannot be calibrated, so the probabilities then stay unchanged.
    """

    def __init__(self) -> None:
        self._fitted = False
        self._active = False

    def fit(self, probs: Sequence[float] | np.ndarray, y_true: Sequence[int] | np.ndarray) -> Self:
        """Fit the mapping on raw probabilities and binary human labels."""
        p = _clip(probs)
        y = np.asarray(y_true, dtype=np.int64)
        if p.size == 0 or p.size != y.size:
            raise ValueError("probs and y_true must be non-empty and have matching lengths")
        self._active = len(np.unique(y)) >= 2
        if self._active:
            self._fit(p, y)
        self._fitted = True
        return self

    def predict(self, probs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Transform raw judge probabilities into calibrated probabilities."""
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted before calling predict()")
        p = _clip(probs)
        return self._predict(p) if self._active else p

    def parameters(self) -> dict[str, Any]:
        """Fitted parameters for the report; empty when no mapping was fitted."""
        return self._parameters() if self._active else {}

    @abstractmethod
    def _fit(self, p: np.ndarray, y: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, p: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def _parameters(self) -> dict[str, Any]: ...


class IdentityCalibrator(ScoreCalibrator):
    """Leaves probabilities unchanged."""

    def _fit(self, p: np.ndarray, y: np.ndarray) -> None:
        return None

    def _predict(self, p: np.ndarray) -> np.ndarray:
        return p

    def _parameters(self) -> dict[str, Any]:
        return {}


class PlattCalibrator(ScoreCalibrator):
    """Logistic regression on the judge's log-odds."""

    def __init__(self) -> None:
        super().__init__()
        self._model = LogisticRegression(solver="lbfgs")

    def _fit(self, p: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(_to_logits(p).reshape(-1, 1), y)

    def _predict(self, p: np.ndarray) -> np.ndarray:
        probs = self._model.predict_proba(_to_logits(p).reshape(-1, 1))[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def _parameters(self) -> dict[str, Any]:
        return {
            "slope": round(float(self._model.coef_[0][0]), 4),
            "intercept": round(float(self._model.intercept_[0]), 4),
        }


class IsotonicCalibrator(ScoreCalibrator):
    """Monotonic step mapping; needs more labels than the parametric methods."""

    def __init__(self) -> None:
        super().__init__()
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def _fit(self, p: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(p, y)

    def _predict(self, p: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(self._model.predict(p), dtype=np.float64), 0.0, 1.0)

    def _parameters(self) -> dict[str, Any]:
        return {"n_thresholds": len(self._model.X_thresholds_)}


class TemperatureCalibrator(ScoreCalibrator):
    """Divides the log-odds by one temperature that minimizes the negative log-likelihood."""

    def __init__(self) -> None:
        super().__init__()
        self._temperature = 1.0

    def _fit(self, p: np.ndarray, y: np.ndarray) -> None:
        logits = _to_logits(p)

        def _nll(temperature: float) -> float:
            q = _clip(_sigmoid(logits / temperature))
            return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

        self._temperature = float(minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded").x)

    def _predict(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(_to_logits(p) / self._temperature)

    def _parameters(self) -> dict[str, Any]:
        return {"temperature": round(self._temperature, 4)}


_CALIBRATORS: dict[CalibrationMethod, type[ScoreCalibrator]] = {
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
    "temperature": TemperatureCalibrator,
    "none": IdentityCalibrator,
}


def build_calibrator(method: CalibrationMethod) -> ScoreCalibrator:
    """Create an unfitted calibrator for a configured method."""
    return _CALIBRATORS[method]()


def cross_validated_calibration(
    probs: Sequence[float] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    *,
    method: CalibrationMethod = "platt",
    n_folds: int = 5,
    ece_bins: int = 10,
    pass_threshold: float = 0.5,
    seed: int = 42,
    groups: Sequence[str] | None = None,
) -> tuple[np.ndarray, CalibrationSummary, ScoreCalibrator]:
    """Evaluate judge calibration using strict stratified k-fold, out-of-fold predictions.

    Samples in the same group (answers to one question) always land in the same fold.

    Out-of-fold calibration prevents optimistic leakage when evaluating Brier/ECE improvement
    on the same human-annotated dataset. Also returns a full-data fitted calibrator.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)

    class_counts = np.bincount(y) if y.size > 0 else np.array([0])
    min_class = int(np.min(class_counts[class_counts > 0])) if np.any(class_counts > 0) else 0
    clusters = np.asarray(groups if groups is not None else np.arange(y.size))
    n_clusters = len(np.unique(clusters))
    can_split = len(np.unique(y)) >= 2 and n_clusters >= 2
    effective_folds = min(n_folds, max(2, min_class), n_clusters) if can_split else 1

    oof_probs = np.copy(p)
    if method != "none" and effective_folds >= 2:
        folds = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
        for train_idx, val_idx in folds.split(p.reshape(-1, 1), y, groups=clusters):
            if len(np.unique(y[train_idx])) < 2:
                continue
            fold_cal = build_calibrator(method).fit(p[train_idx], y[train_idx])
            oof_probs[val_idx] = fold_cal.predict(p[val_idx])

    # Reports store 4 decimals. Score those same values, or a point on a bin edge can switch bins.
    oof_probs = np.round(oof_probs, 4)
    full_cal = build_calibrator(method).fit(p, y)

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
