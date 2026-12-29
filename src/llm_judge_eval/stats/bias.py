"""Diagnostics for judge position bias, verbosity bias, and repeated-trial consistency."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from llm_judge_eval.schemas import (
    BiasDiagnostics,
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
)


def _safe_spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    if len(x) < 3 or len(set(x)) <= 1 or len(set(y)) <= 1:
        return 0.0, 1.0
    res = spearmanr(x, y)
    rho = 0.0 if np.isnan(float(res.statistic)) else float(res.statistic)
    pval = 1.0 if np.isnan(float(res.pvalue)) else float(res.pvalue)
    return round(rho, 4), round(pval, 6)


def compute_pointwise_bias(
    samples: list[PointwiseSample],
    judgments: list[PointwiseJudgment],
) -> BiasDiagnostics:
    """Measure verbosity bias and multi-trial consistency on pointwise judgments.

    Verbosity bias is measured both as raw correlation(length, judge_score) and crucially as
    correlation(length, judge_score - human_score), which isolates genuine length bias from
    cases where longer answers are legitimately more complete.
    """
    by_id = {j.sample_id: j for j in judgments}
    lengths: list[float] = []
    judge_scores: list[float] = []
    signed_errors: list[float] = []

    exact_matches: list[float] = []
    trial_stds: list[float] = []
    max_trials = 1

    for s in samples:
        j = by_id[s.sample_id]
        lengths.append(float(len(s.response)))
        judge_scores.append(j.raw_score)
        signed_errors.append(j.raw_score - float(s.human_score))
        if len(j.trial_scores) >= 2:
            max_trials = max(max_trials, len(j.trial_scores))
            rounded = [round(t) for t in j.trial_scores]
            exact_matches.append(1.0 if len(set(rounded)) == 1 else 0.0)
            trial_stds.append(float(np.std(j.trial_scores, ddof=0)))

    v_score_rho, v_score_p = _safe_spearman(lengths, judge_scores)
    v_err_rho, v_err_p = _safe_spearman(lengths, signed_errors)

    return BiasDiagnostics(
        verbosity_score_spearman=v_score_rho,
        verbosity_score_p_value=v_score_p,
        verbosity_error_spearman=v_err_rho,
        verbosity_error_p_value=v_err_p,
        consistency_exact_match=round(float(np.mean(exact_matches)), 4) if exact_matches else None,
        consistency_mean_std=round(float(np.mean(trial_stds)), 4) if trial_stds else None,
        consistency_n_trials=max_trials,
    )


def compute_pairwise_bias(
    samples: list[PairwiseSample],
    judgments: list[PairwiseJudgment],
) -> BiasDiagnostics:
    """Measure AB/BA position flip rate, first-slot preference, and length preference."""
    by_id = {j.sample_id: j for j in judgments}
    checked = [j for j in judgments if j.position_consistent is not None]

    flip_rate: float | None = None
    first_slot_rate: float | None = None
    if checked:
        flips = sum(1 for j in checked if not j.position_consistent)
        flip_rate = round(flips / len(checked), 4)
        # Count picks of slot 1 (A in AB, B-mapped in BA)
        slot1_picks = 0
        total_slots = 0
        for j in checked:
            if j.preference_ab != "tie":
                total_slots += 1
                if j.preference_ab == "A":
                    slot1_picks += 1
            if j.preference_ba_mapped is not None and j.preference_ba_mapped != "tie":
                total_slots += 1
                # In swapped presentation (B first, A second), picking slot 1 maps back to "B"
                if j.preference_ba_mapped == "B":
                    slot1_picks += 1
        first_slot_rate = round(slot1_picks / total_slots, 4) if total_slots > 0 else 0.5

    # Verbosity bias in pairwise: does length(A) - length(B) correlate with choosing A over B?
    len_diffs: list[float] = []
    pref_num: list[float] = []
    for s in samples:
        j = by_id[s.sample_id]
        len_diffs.append(float(len(s.response_a) - len(s.response_b)))
        pref_num.append(
            1.0 if j.final_preference == "A" else -1.0 if j.final_preference == "B" else 0.0
        )

    v_rho, v_p = _safe_spearman(len_diffs, pref_num)

    return BiasDiagnostics(
        position_flip_rate=flip_rate,
        position_first_slot_rate=first_slot_rate,
        position_n_pairs=len(checked),
        verbosity_score_spearman=v_rho,
        verbosity_score_p_value=v_p,
    )
