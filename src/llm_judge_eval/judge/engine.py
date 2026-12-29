"""Pointwise and pairwise LLM-as-a-Judge execution engine."""

from __future__ import annotations

import logging

import numpy as np

from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.providers.base import (
    JudgeProvider,
    MalformedJudgeOutputError,
    parse_judge_json,
)
from llm_judge_eval.rubrics import render_pairwise_prompt, render_pointwise_prompt
from llm_judge_eval.schemas import (
    PairwiseJudgment,
    PairwisePreference,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
    Rubric,
    UsageStats,
)

logger = logging.getLogger("llm_judge_eval.judge")


def _sum_usage(items: list[UsageStats]) -> UsageStats:
    return UsageStats(
        prompt_tokens=sum(u.prompt_tokens for u in items),
        completion_tokens=sum(u.completion_tokens for u in items),
        total_tokens=sum(u.total_tokens for u in items),
        latency_ms=round(sum(u.latency_ms for u in items), 2),
        estimated_cost_usd=round(sum(u.estimated_cost_usd for u in items), 6),
    )


def _invert_preference(pref: PairwisePreference) -> PairwisePreference:
    if pref == "A":
        return "B"
    if pref == "B":
        return "A"
    return "tie"


def _parse_preference(raw: object) -> PairwisePreference:
    val = str(raw).strip().upper()
    if val in {"A", "RESPONSE A", "FIRST"}:
        return "A"
    if val in {"B", "RESPONSE B", "SECOND"}:
        return "B"
    if val in {"TIE", "DRAW", "EQUAL"}:
        return "tie"
    raise MalformedJudgeOutputError(f"Unrecognized pairwise winner value: {raw!r}")


class JudgeEngine:
    """Executes pointwise and pairwise judge evaluations with consistency & swap controls."""

    def __init__(self, provider: JudgeProvider, rubric: Rubric) -> None:
        self._provider = provider
        self._rubric = rubric

    def evaluate_pointwise(
        self,
        samples: list[PointwiseSample],
        *,
        consistency_trials: int = 1,
    ) -> tuple[list[PointwiseJudgment], UsageStats]:
        """Score every pointwise sample, optionally running repeated trials for consistency."""
        if self._rubric.mode != "pointwise":
            raise ValueError(
                f"Rubric '{self._rubric.id}' has mode='{self._rubric.mode}', expected 'pointwise'"
            )
        results: list[PointwiseJudgment] = []
        all_usage: list[UsageStats] = []
        span = float(self._rubric.scale_max - self._rubric.scale_min)

        for sample in samples:
            system_prompt, user_prompt = render_pointwise_prompt(self._rubric, sample)
            trial_scores: list[float] = []
            trial_probs: list[float] = []
            sample_usages: list[UsageStats] = []
            rationale = ""

            for trial in range(consistency_trials):
                completion = self._provider.complete(
                    system_prompt,
                    user_prompt,
                    metadata={
                        "mode": "pointwise",
                        "sample_id": sample.sample_id,
                        "trial": trial,
                        "human_score": sample.human_score,
                        "response_length": len(sample.response),
                    },
                )
                parsed = parse_judge_json(completion.content)
                if "score" not in parsed:
                    raise MalformedJudgeOutputError("Pointwise JSON missing 'score' field")

                score = float(
                    np.clip(
                        float(parsed["score"]),
                        self._rubric.scale_min,
                        self._rubric.scale_max,
                    )
                )
                if "pass_probability" in parsed:
                    prob = float(np.clip(float(parsed["pass_probability"]), 0.0, 1.0))
                else:
                    prob = float(np.clip((score - self._rubric.scale_min) / span, 0.0, 1.0))

                trial_scores.append(score)
                trial_probs.append(prob)
                sample_usages.append(completion.usage)
                if trial == 0:
                    rationale = str(parsed.get("rationale", ""))

            mean_score = float(np.mean(trial_scores))
            mean_prob = float(np.mean(trial_probs))
            sample_usage = _sum_usage(sample_usages)
            all_usage.append(sample_usage)

            results.append(
                PointwiseJudgment(
                    sample_id=sample.sample_id,
                    raw_score=round(mean_score, 4),
                    normalized_prob=round(mean_prob, 4),
                    predicted_pass=mean_prob >= self._rubric.pass_threshold,
                    rationale=rationale,
                    trial_scores=[round(s, 4) for s in trial_scores],
                    usage=sample_usage,
                )
            )

        total_usage = _sum_usage(all_usage)
        log_event(
            logger,
            logging.INFO,
            "Completed pointwise judge evaluation",
            n_samples=len(results),
            trials=consistency_trials,
            total_tokens=total_usage.total_tokens,
            cost_usd=total_usage.estimated_cost_usd,
        )
        return results, total_usage

    def evaluate_pairwise(
        self,
        samples: list[PairwiseSample],
        *,
        check_position_swap: bool = True,
    ) -> tuple[list[PairwiseJudgment], UsageStats]:
        """Evaluate pairwise samples with optional AB/BA order swap to detect position bias."""
        if self._rubric.mode != "pairwise":
            raise ValueError(
                f"Rubric '{self._rubric.id}' has mode='{self._rubric.mode}', expected 'pairwise'"
            )
        results: list[PairwiseJudgment] = []
        all_usage: list[UsageStats] = []

        for sample in samples:
            sys_ab, usr_ab = render_pairwise_prompt(self._rubric, sample, swap=False)
            comp_ab = self._provider.complete(
                sys_ab,
                usr_ab,
                metadata={
                    "mode": "pairwise",
                    "sample_id": sample.sample_id,
                    "swap": False,
                    "human_preference": sample.human_preference,
                    "response_a_length": len(sample.response_a),
                    "response_b_length": len(sample.response_b),
                },
            )
            parsed_ab = parse_judge_json(comp_ab.content)
            pref_ab = _parse_preference(parsed_ab.get("winner"))
            conf_ab = float(np.clip(float(parsed_ab.get("confidence", 0.5)), 0.0, 1.0))
            rationale = str(parsed_ab.get("rationale", ""))
            sample_usages = [comp_ab.usage]

            pref_ba_mapped: PairwisePreference | None = None
            position_consistent: bool | None = None
            final_pref: PairwisePreference = pref_ab
            final_conf = conf_ab

            if check_position_swap:
                sys_ba, usr_ba = render_pairwise_prompt(self._rubric, sample, swap=True)
                comp_ba = self._provider.complete(
                    sys_ba,
                    usr_ba,
                    metadata={
                        "mode": "pairwise",
                        "sample_id": sample.sample_id,
                        "swap": True,
                        "human_preference": sample.human_preference,
                        "response_a_length": len(sample.response_a),
                        "response_b_length": len(sample.response_b),
                    },
                )
                parsed_ba = parse_judge_json(comp_ba.content)
                raw_ba = _parse_preference(parsed_ba.get("winner"))
                pref_ba_mapped = _invert_preference(raw_ba)
                conf_ba = float(np.clip(float(parsed_ba.get("confidence", 0.5)), 0.0, 1.0))
                sample_usages.append(comp_ba.usage)

                position_consistent = pref_ab == pref_ba_mapped
                if position_consistent:
                    final_pref = pref_ab
                    final_conf = (conf_ab + conf_ba) / 2.0
                else:
                    # Position-inconsistent decisions resolve conservatively to tie
                    final_pref = "tie"
                    final_conf = 0.5

            sample_usage = _sum_usage(sample_usages)
            all_usage.append(sample_usage)
            results.append(
                PairwiseJudgment(
                    sample_id=sample.sample_id,
                    preference_ab=pref_ab,
                    preference_ba_mapped=pref_ba_mapped,
                    final_preference=final_pref,
                    confidence=round(final_conf, 4),
                    position_consistent=position_consistent,
                    rationale=rationale,
                    usage=sample_usage,
                )
            )

        total_usage = _sum_usage(all_usage)
        log_event(
            logger,
            logging.INFO,
            "Completed pairwise judge evaluation",
            n_samples=len(results),
            swap_checked=check_position_swap,
            total_tokens=total_usage.total_tokens,
            cost_usd=total_usage.estimated_cost_usd,
        )
        return results, total_usage
