"""Pointwise and pairwise LLM-as-a-Judge execution engine with retries and parse resilience."""

from __future__ import annotations

import logging
import re

import numpy as np

from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.providers.base import (
    JudgeProvider,
    MalformedJudgeOutputError,
    ProviderError,
    call_with_retries,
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

_FRACTION_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*(\d+(?:\.\d+)?)\s*$", re.I)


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


def _parse_numeric_score(raw: object, scale_min: int, scale_max: int) -> float:
    """Parse numeric or fractional judge scores such as 4, '4.5', '4/5', or '4 out of 5'."""
    if isinstance(raw, (int, float)):
        return float(np.clip(float(raw), scale_min, scale_max))
    if isinstance(raw, str):
        frac = _FRACTION_RE.match(raw)
        if frac:
            num = float(frac.group(1))
            den = float(frac.group(2))
            if den <= 0:
                raise MalformedJudgeOutputError(f"Invalid score denominator in {raw!r}")
            scaled = scale_min + (num / den) * (scale_max - scale_min)
            return float(np.clip(scaled, scale_min, scale_max))
        try:
            return float(np.clip(float(raw.strip()), scale_min, scale_max))
        except ValueError as exc:
            raise MalformedJudgeOutputError(f"Non-numeric score value: {raw!r}") from exc
    raise MalformedJudgeOutputError(f"Unsupported score value type: {raw!r}")


class JudgeEngine:
    """Executes pointwise and pairwise judge evaluations with retries, swaps, and error caps."""

    def __init__(
        self,
        provider: JudgeProvider,
        rubric: Rubric,
        *,
        max_retries: int = 2,
        max_parse_errors: int = 5,
    ) -> None:
        self._provider = provider
        self._rubric = rubric
        self._max_retries = max_retries
        self._max_parse_errors = max_parse_errors

    def _call_and_parse(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        metadata: dict[str, object],
    ) -> tuple[dict[str, object], UsageStats]:
        def _attempt() -> tuple[dict[str, object], UsageStats]:
            completion = self._provider.complete(
                system_prompt,
                user_prompt,
                metadata=metadata,
            )
            parsed = parse_judge_json(completion.content)
            return parsed, completion.usage

        return call_with_retries(_attempt, max_retries=self._max_retries)

    def evaluate_pointwise(
        self,
        samples: list[PointwiseSample],
        *,
        consistency_trials: int = 1,
    ) -> tuple[list[PointwiseJudgment], UsageStats]:
        """Score every pointwise sample without ever leaking human labels to the provider."""
        if self._rubric.mode != "pointwise":
            raise ValueError(
                f"Rubric '{self._rubric.id}' has mode='{self._rubric.mode}', expected 'pointwise'"
            )
        results: list[PointwiseJudgment] = []
        all_usage: list[UsageStats] = []
        parse_errors = 0
        span = float(self._rubric.scale_max - self._rubric.scale_min)

        for sample in samples:
            system_prompt, user_prompt = render_pointwise_prompt(self._rubric, sample)
            trial_scores: list[float] = []
            trial_probs: list[float] = []
            sample_usages: list[UsageStats] = []
            rationale = ""
            error_msg: str | None = None

            for trial in range(consistency_trials):
                try:
                    parsed, usage = self._call_and_parse(
                        system_prompt,
                        user_prompt,
                        metadata={
                            "mode": "pointwise",
                            "sample_id": sample.sample_id,
                            "trial": trial,
                        },
                    )
                    if "score" not in parsed:
                        raise MalformedJudgeOutputError("Pointwise JSON missing 'score' field")
                    score = _parse_numeric_score(
                        parsed["score"], self._rubric.scale_min, self._rubric.scale_max
                    )
                    if "pass_probability" in parsed:
                        prob = float(
                            np.clip(
                                _parse_numeric_score(parsed["pass_probability"], 0, 1),
                                0.0,
                                1.0,
                            )
                        )
                    else:
                        prob = float(np.clip((score - self._rubric.scale_min) / span, 0.0, 1.0))
                    trial_scores.append(score)
                    trial_probs.append(prob)
                    sample_usages.append(usage)
                    if trial == 0:
                        rationale = str(parsed.get("rationale", ""))
                except ProviderError as exc:
                    error_msg = str(exc)
                    log_event(
                        logger,
                        logging.ERROR,
                        "Judge evaluation failed for sample",
                        sample_id=sample.sample_id,
                        trial=trial,
                        error=error_msg,
                    )
                    break

            sample_usage = _sum_usage(sample_usages)
            all_usage.append(sample_usage)

            if not trial_scores:
                parse_errors += 1
                if parse_errors > self._max_parse_errors:
                    raise ProviderError(
                        f"Exceeded max_parse_errors ({self._max_parse_errors}): {error_msg}",
                        retryable=False,
                    )
                results.append(
                    PointwiseJudgment(
                        sample_id=sample.sample_id,
                        raw_score=float(self._rubric.scale_min),
                        normalized_prob=0.0,
                        predicted_pass=False,
                        human_score=sample.human_score,
                        human_pass=sample.human_pass,
                        is_correct=(not sample.human_pass),
                        rationale="",
                        parse_error=error_msg,
                        trial_scores=[],
                        usage=sample_usage,
                    )
                )
                continue

            mean_score = float(np.mean(trial_scores))
            mean_prob = float(np.mean(trial_probs))
            pred_pass = mean_prob >= self._rubric.pass_threshold
            results.append(
                PointwiseJudgment(
                    sample_id=sample.sample_id,
                    raw_score=round(mean_score, 4),
                    normalized_prob=round(mean_prob, 4),
                    predicted_pass=pred_pass,
                    human_score=sample.human_score,
                    human_pass=sample.human_pass,
                    is_correct=(pred_pass == sample.human_pass),
                    rationale=rationale,
                    parse_error=error_msg,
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
            parse_errors=parse_errors,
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
        """Evaluate pairwise samples with optional AB/BA swap and zero ground-truth leakage."""
        if self._rubric.mode != "pairwise":
            raise ValueError(
                f"Rubric '{self._rubric.id}' has mode='{self._rubric.mode}', expected 'pairwise'"
            )
        results: list[PairwiseJudgment] = []
        all_usage: list[UsageStats] = []
        parse_errors = 0

        for sample in samples:
            sys_ab, usr_ab = render_pairwise_prompt(self._rubric, sample, swap=False)
            sample_usages: list[UsageStats] = []
            try:
                parsed_ab, usage_ab = self._call_and_parse(
                    sys_ab,
                    usr_ab,
                    metadata={"mode": "pairwise", "sample_id": sample.sample_id, "swap": False},
                )
                pref_ab = _parse_preference(parsed_ab.get("winner"))
                conf_ab = float(
                    np.clip(_parse_numeric_score(parsed_ab.get("confidence", 0.5), 0, 1), 0.0, 1.0)
                )
                rationale = str(parsed_ab.get("rationale", ""))
                sample_usages.append(usage_ab)

                pref_ba_mapped: PairwisePreference | None = None
                position_consistent: bool | None = None
                final_pref: PairwisePreference = pref_ab
                final_conf = conf_ab

                if check_position_swap:
                    sys_ba, usr_ba = render_pairwise_prompt(self._rubric, sample, swap=True)
                    parsed_ba, usage_ba = self._call_and_parse(
                        sys_ba,
                        usr_ba,
                        metadata={"mode": "pairwise", "sample_id": sample.sample_id, "swap": True},
                    )
                    raw_ba = _parse_preference(parsed_ba.get("winner"))
                    pref_ba_mapped = _invert_preference(raw_ba)
                    conf_ba = float(
                        np.clip(
                            _parse_numeric_score(parsed_ba.get("confidence", 0.5), 0, 1), 0.0, 1.0
                        )
                    )
                    sample_usages.append(usage_ba)

                    position_consistent = pref_ab == pref_ba_mapped
                    if position_consistent:
                        final_pref = pref_ab
                        final_conf = (conf_ab + conf_ba) / 2.0
                    else:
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
                        human_preference=sample.human_preference,
                        is_correct=(final_pref == sample.human_preference),
                        rationale=rationale,
                        usage=sample_usage,
                    )
                )
            except ProviderError as exc:
                parse_errors += 1
                sample_usage = _sum_usage(sample_usages)
                all_usage.append(sample_usage)
                if parse_errors > self._max_parse_errors:
                    raise ProviderError(
                        f"Exceeded max_parse_errors ({self._max_parse_errors}): {exc}",
                        retryable=False,
                    ) from exc
                results.append(
                    PairwiseJudgment(
                        sample_id=sample.sample_id,
                        preference_ab="tie",
                        final_preference="tie",
                        confidence=0.5,
                        human_preference=sample.human_preference,
                        is_correct=(sample.human_preference == "tie"),
                        parse_error=str(exc),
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
            parse_errors=parse_errors,
            total_tokens=total_usage.total_tokens,
            cost_usd=total_usage.estimated_cost_usd,
        )
        return results, total_usage
