"""Bootstrap confidence intervals and paired statistical significance tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import binomtest

from llm_judge_eval.schemas import ConfidenceInterval, SignificanceTestResult


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute percentile bootstrap confidence interval for a paired metric."""
    n = int(y_true.size)
    if n == 0 or n != int(y_pred.size):
        raise ValueError("y_true and y_pred must be non-empty and have matching lengths")

    estimate = float(metric_fn(y_true, y_pred))
    rng = np.random.default_rng(seed)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        samples[i] = float(metric_fn(y_true[idx], y_pred[idx]))

    alpha = 1.0 - confidence_level
    lower = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return ConfidenceInterval(
        estimate=round(estimate, 4),
        lower=round(lower, 4),
        upper=round(upper, 4),
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
    )


def mcnemar_test(
    baseline_correct: Sequence[int],
    candidate_correct: Sequence[int],
    *,
    alpha: float = 0.05,
) -> SignificanceTestResult:
    """Exact two-sided McNemar test on paired binary correctness outcomes."""
    base = np.asarray(baseline_correct, dtype=np.int64)
    cand = np.asarray(candidate_correct, dtype=np.int64)
    if base.size == 0 or base.size != cand.size:
        raise ValueError("baseline_correct and candidate_correct must have equal non-zero lengths")

    b = int(np.sum((base == 1) & (cand == 0)))  # baseline right, candidate wrong
    c = int(np.sum((base == 0) & (cand == 1)))  # baseline wrong, candidate right
    discordant = b + c
    if discordant == 0:
        return SignificanceTestResult(
            test_name="mcnemar_exact",
            statistic=0.0,
            p_value=1.0,
            statistically_significant=False,
            alpha=alpha,
        )

    p_value = float(binomtest(min(b, c), n=discordant, p=0.5, alternative="two-sided").pvalue)
    chi2_stat = float(((abs(b - c) - 1) ** 2) / discordant) if discordant > 0 else 0.0
    return SignificanceTestResult(
        test_name="mcnemar_exact",
        statistic=round(chi2_stat, 4),
        p_value=round(p_value, 6),
        statistically_significant=p_value < alpha,
        alpha=alpha,
    )


def paired_permutation_test(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_permutations: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> SignificanceTestResult:
    """Two-sided paired sign-flip permutation test on per-sample score or error differences."""
    base = np.asarray(baseline_scores, dtype=np.float64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    if base.size == 0 or base.size != cand.size:
        raise ValueError("baseline_scores and candidate_scores must have equal non-zero lengths")

    diffs = cand - base
    observed = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return SignificanceTestResult(
            test_name="paired_permutation",
            statistic=0.0,
            p_value=1.0,
            statistically_significant=False,
            alpha=alpha,
        )

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, diffs.size))
    perm_means = np.mean(signs * diffs, axis=1)
    p_value = float((np.sum(np.abs(perm_means) >= abs(observed)) + 1) / (n_permutations + 1))

    return SignificanceTestResult(
        test_name="paired_permutation",
        statistic=round(observed, 4),
        p_value=round(p_value, 6),
        statistically_significant=p_value < alpha,
        alpha=alpha,
    )
