"""Agreement, ranking, and probabilistic calibration metrics against human ground truth."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

from llm_judge_eval.schemas import (
    ClassificationMetrics,
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
    ReferencePoints,
    SliceMetrics,
)
from llm_judge_eval.stats.significance import bootstrap_ci


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Compute Brier score: mean squared error between binary labels and predicted probabilities."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_prob must be non-empty and have identical lengths")
    return float(np.mean((yp - yt) ** 2))


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_prob must be non-empty and have identical lengths")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(yt.size)
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        mask = (yp >= low) & (yp <= high) if idx == n_bins - 1 else (yp >= low) & (yp < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(yt[mask]))
        bin_conf = float(np.mean(yp[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def safe_kappa(
    y_true: Sequence[int] | Sequence[str],
    y_pred: Sequence[int] | Sequence[str],
    *,
    weights: str | None = None,
) -> float:
    if len(set(y_true)) <= 1 and len(set(y_pred)) <= 1:
        return 1.0 if list(y_true) == list(y_pred) else 0.0
    val = float(cohen_kappa_score(y_true, y_pred, weights=weights))
    return 0.0 if np.isnan(val) else val


def krippendorff_alpha_nominal(vote_counts: Sequence[Mapping[str, int]]) -> float | None:
    """Nominal Krippendorff's alpha for categorical items with variable numbers of raters.

    Items with fewer than two votes are ignored because they carry no inter-rater pair.
    Returns None when no multi-vote items exist or expected disagreement is zero.
    """
    multi = [counts for counts in vote_counts if sum(counts.values()) >= 2]
    if not multi:
        return None

    totals_by_label: dict[str, int] = {}
    n_total = 0
    observed_num = 0.0
    for counts in multi:
        m_i = sum(counts.values())
        n_total += m_i
        disagree_i = m_i * m_i - sum(v * v for v in counts.values())
        observed_num += disagree_i / (m_i - 1)
        for label, count in counts.items():
            totals_by_label[label] = totals_by_label.get(label, 0) + count

    if n_total < 2:
        return None
    d_o = observed_num / n_total
    d_e = (n_total * n_total - sum(v * v for v in totals_by_label.values())) / (
        n_total * (n_total - 1)
    )
    if d_e <= 0.0:
        return 1.0 if d_o == 0.0 else None
    return round(float(1.0 - d_o / d_e), 4)


def compute_pointwise_metrics(
    samples: list[PointwiseSample],
    judgments: list[PointwiseJudgment],
    *,
    use_calibrated: bool = True,
    pass_threshold: float = 0.5,
    ece_bins: int = 10,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ClassificationMetrics:
    """Compute full agreement, ranking, and calibration metrics for pointwise evaluations."""
    by_id = {j.sample_id: j for j in judgments}
    y_true_bin: list[int] = []
    y_pred_bin: list[int] = []
    y_true_ord: list[int] = []
    y_pred_ord: list[int] = []
    raw_scores: list[float] = []
    probs: list[float] = []

    for s in samples:
        j = by_id[s.sample_id]
        prob = (
            j.calibrated_prob
            if (use_calibrated and j.calibrated_prob is not None)
            else j.normalized_prob
        )
        y_true_bin.append(1 if s.human_pass else 0)
        y_pred_bin.append(1 if prob >= pass_threshold else 0)
        y_true_ord.append(s.human_score)
        y_pred_ord.append(int(np.clip(round(j.raw_score), 1, 5)))
        raw_scores.append(j.raw_score)
        probs.append(prob)

    acc = float(accuracy_score(y_true_bin, y_pred_bin))
    prec = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
    rec = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
    f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    kappa = safe_kappa(y_true_bin, y_pred_bin)
    w_kappa = safe_kappa(y_true_ord, y_pred_ord, weights="quadratic")

    if len(set(y_true_ord)) <= 1 or len(set(raw_scores)) <= 1:
        rho, rho_p = 0.0, 1.0
    else:
        rho_res = spearmanr(y_true_ord, raw_scores)
        rho = 0.0 if np.isnan(float(rho_res.statistic)) else float(rho_res.statistic)
        rho_p = 1.0 if np.isnan(float(rho_res.pvalue)) else float(rho_res.pvalue)

    brier = brier_score(y_true_bin, probs)
    ece = expected_calibration_error(y_true_bin, probs, n_bins=ece_bins)

    groups = [s.cluster for s in samples]
    yt_arr = np.asarray(y_true_bin)
    yp_arr = np.asarray(y_pred_bin)

    acc_ci = bootstrap_ci(
        yt_arr,
        yp_arr,
        lambda a, b: float(np.mean(a == b)),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
        groups=groups,
    )
    kappa_ci = bootstrap_ci(
        yt_arr,
        yp_arr,
        lambda a, b: safe_kappa(a.tolist(), b.tolist()),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed + 1,
        groups=groups,
    )

    return ClassificationMetrics(
        n_samples=len(samples),
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        cohens_kappa=round(kappa, 4),
        weighted_kappa=round(w_kappa, 4),
        spearman_rho=round(rho, 4),
        spearman_p_value=round(rho_p, 6),
        brier_score=round(brier, 4),
        ece=round(ece, 4),
        accuracy_ci=acc_ci,
        kappa_ci=kappa_ci,
    )


def compute_pairwise_metrics(
    samples: list[PairwiseSample],
    judgments: list[PairwiseJudgment],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ClassificationMetrics:
    """Compute agreement metrics for pairwise A/B/tie judgments against human preferences."""
    by_id = {j.sample_id: j for j in judgments}
    y_true = [s.human_preference for s in samples]
    y_pred = [by_id[s.sample_id].final_preference for s in samples]

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = safe_kappa(y_true, y_pred)

    groups = [s.cluster for s in samples]
    label_to_int = {"A": 0, "B": 1, "tie": 2}
    yt_arr = np.asarray([label_to_int[x] for x in y_true])
    yp_arr = np.asarray([label_to_int[x] for x in y_pred])

    acc_ci = bootstrap_ci(
        yt_arr,
        yp_arr,
        lambda a, b: float(np.mean(a == b)),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
        groups=groups,
    )
    kappa_ci = bootstrap_ci(
        yt_arr,
        yp_arr,
        lambda a, b: safe_kappa(a.tolist(), b.tolist()),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed + 1,
        groups=groups,
    )

    return ClassificationMetrics(
        n_samples=len(samples),
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        cohens_kappa=round(kappa, 4),
        accuracy_ci=acc_ci,
        kappa_ci=kappa_ci,
    )


def compute_slices(
    dimension: str, values: Sequence[str], y_true: Sequence[str], y_pred: Sequence[str]
) -> list[SliceMetrics]:
    """Agreement within each value of one dimension, such as every question category."""
    rows: dict[str, list[tuple[str, str]]] = {}
    for value, truth, predicted in zip(values, y_true, y_pred, strict=True):
        rows.setdefault(value, []).append((truth, predicted))
    slices = []
    for value, pairs in sorted(rows.items()):
        truths, predictions = [t for t, _ in pairs], [p for _, p in pairs]
        slices.append(
            SliceMetrics(
                dimension=dimension,
                value=value,
                n_samples=len(pairs),
                accuracy=round(float(accuracy_score(truths, predictions)), 4),
                cohens_kappa=round(safe_kappa(truths, predictions), 4),
            )
        )
    return slices


def compute_reference_points(
    samples: list[PairwiseSample], judgments: list[PairwiseJudgment]
) -> ReferencePoints:
    """Agreement between people, and the score of the rule "the longer answer wins".

    A judge cannot be expected to match people more often than people match each other, and it
    has to beat a rule that never reads the answers.
    """
    truth = [s.human_preference for s in samples]
    longer = ["A" if len(s.response_a) >= len(s.response_b) else "B" for s in samples]
    voter_voter, judge_voter, unanimous = [], [], []
    for s, j in zip(samples, judgments, strict=True):
        n = s.n_votes
        if n < 2:
            continue
        voter_voter.append(sum(v * (v - 1) for v in s.votes.values()) / (n * (n - 1)))
        judge_voter.append(s.votes.get(j.final_preference, 0) / n)
        unanimous.append(max(s.votes.values()) == n)

    # Published agreement rates often leave ties out, which makes them much higher.
    same_votes = vote_pairs = matched = decisive = 0
    for s, j in zip(samples, judgments, strict=True):
        a, b = s.votes.get("A", 0), s.votes.get("B", 0)
        same_votes += a * (a - 1) // 2 + b * (b - 1) // 2
        vote_pairs += (a + b) * (a + b - 1) // 2
        if j.final_preference != "tie":
            matched += s.votes.get(j.final_preference, 0)
            decisive += a + b

    def _mean(values: Sequence[float]) -> float | None:
        return round(float(np.mean(values)), 4) if values else None

    return ReferencePoints(
        n_multi_vote_pairs=len(unanimous),
        unanimous_rate=_mean(unanimous),
        voter_voter_agreement=_mean(voter_voter),
        judge_voter_agreement=_mean(judge_voter),
        voter_voter_agreement_without_ties=(
            round(same_votes / vote_pairs, 4) if vote_pairs else None
        ),
        judge_voter_agreement_without_ties=round(matched / decisive, 4) if decisive else None,
        longer_answer_accuracy=round(float(accuracy_score(truth, longer)), 4),
        longer_answer_kappa=round(safe_kappa(truth, longer), 4),
    )
