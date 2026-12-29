"""High-level evaluation pipeline orchestrating datasets, rubrics, judge, calibration, and bias."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from llm_judge_eval.config import EvalConfig
from llm_judge_eval.datasets import load_pairwise_dataset, load_pointwise_dataset
from llm_judge_eval.judge import JudgeEngine
from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.providers import JudgeProvider, ProviderError, build_provider
from llm_judge_eval.rubrics import load_rubric
from llm_judge_eval.schemas import CalibrationSummary, EvaluationReport
from llm_judge_eval.stats import (
    compute_pairwise_bias,
    compute_pairwise_metrics,
    compute_pointwise_bias,
    compute_pointwise_metrics,
    cross_validated_calibration,
)

logger = logging.getLogger("llm_judge_eval.pipeline")


def _fingerprint(items: Sequence[BaseModel]) -> str:
    """Hash the full content (text and labels), so an edited dataset never passes as the same."""
    joined = "\n".join(sorted(item.model_dump_json() for item in items))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def run_evaluation(
    config: EvalConfig,
    *,
    provider: JudgeProvider | None = None,
    base_dir: Path | None = None,
) -> EvaluationReport:
    """Run an end-to-end pointwise or pairwise evaluation, calibration, and bias audit."""
    root = base_dir if base_dir is not None else Path.cwd()
    rubric_path = Path(config.rubric_path)
    if not rubric_path.is_absolute():
        rubric_path = root / rubric_path
    dataset_path = Path(config.dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = root / dataset_path

    rubric = load_rubric(rubric_path)
    active_provider = provider if provider is not None else build_provider(config.provider)
    engine = JudgeEngine(
        active_provider,
        rubric,
        max_retries=config.provider.max_retries,
        max_parse_errors=config.max_parse_errors,
    )
    is_simulated = active_provider.name == "mock"

    log_event(
        logger,
        logging.INFO,
        "Starting evaluation run",
        run_name=config.run_name,
        mode=config.mode,
        rubric_id=rubric.id,
        rubric_version=rubric.version,
        provider=active_provider.name,
        model=active_provider.model,
    )

    if config.mode == "pointwise":
        samples = load_pointwise_dataset(dataset_path)
        fingerprint = _fingerprint(samples)
        judgments, usage = engine.evaluate_pointwise(
            samples, consistency_trials=config.consistency_trials
        )

        # Samples the judge could not answer are left out of the metrics and the calibration fit.
        # They are limited by max_parse_error_rate and count as wrong in the regression test.
        by_id = {j.sample_id: j for j in judgments if j.scored}
        scored_samples = [s for s in samples if s.sample_id in by_id]
        if not scored_samples:
            raise ProviderError("The judge gave no usable answer for any sample")
        raw_probs = [by_id[s.sample_id].normalized_prob for s in scored_samples]
        y_true = [1 if s.human_pass else 0 for s in scored_samples]

        calibration_summary: CalibrationSummary | None = None
        if config.calibration.method != "none":
            oof_probs, calibration_summary, _ = cross_validated_calibration(
                raw_probs,
                y_true,
                method=config.calibration.method,
                n_folds=config.calibration.n_folds,
                ece_bins=config.calibration.ece_bins,
                pass_threshold=rubric.pass_threshold,
                seed=config.calibration.seed,
            )
            for s, cal_p in zip(scored_samples, oof_probs, strict=True):
                j = by_id[s.sample_id]
                j.calibrated_prob = round(float(cal_p), 4)
                j.predicted_pass = j.calibrated_prob >= rubric.pass_threshold
                j.is_correct = j.predicted_pass == s.human_pass

        metrics = compute_pointwise_metrics(
            scored_samples,
            judgments,
            use_calibrated=config.calibration.method != "none",
            pass_threshold=rubric.pass_threshold,
            ece_bins=config.calibration.ece_bins,
            n_bootstrap=config.calibration.n_bootstrap,
            confidence_level=config.calibration.confidence_level,
            seed=config.calibration.seed,
        )
        bias = compute_pointwise_bias(scored_samples, judgments)
        parse_errors = sum(1 for j in judgments if j.parse_error is not None)

        return EvaluationReport(
            run_name=config.run_name,
            mode="pointwise",
            provider_name=active_provider.name,
            model_name=active_provider.model,
            rubric_id=rubric.id,
            rubric_version=rubric.version,
            dataset_path=str(config.dataset_path),
            dataset_fingerprint=fingerprint,
            rubric_fingerprint=_fingerprint([rubric]),
            pass_threshold=rubric.pass_threshold,
            parse_errors=parse_errors,
            simulated_telemetry=is_simulated,
            metrics=metrics,
            calibration=calibration_summary,
            bias=bias,
            usage=usage,
            pointwise_results=judgments,
            metadata={"consistency_trials": config.consistency_trials},
        )

    pw_samples = load_pairwise_dataset(dataset_path)
    fingerprint = _fingerprint(pw_samples)
    pw_judgments, usage = engine.evaluate_pairwise(
        pw_samples, check_position_swap=config.check_position_swap
    )
    scored_ids = {j.sample_id for j in pw_judgments if j.scored}
    scored_pairs = [s for s in pw_samples if s.sample_id in scored_ids]
    if not scored_pairs:
        raise ProviderError("The judge gave no usable answer for any pair")
    scored_judgments = [j for j in pw_judgments if j.scored]
    metrics = compute_pairwise_metrics(
        scored_pairs,
        scored_judgments,
        n_bootstrap=config.calibration.n_bootstrap,
        confidence_level=config.calibration.confidence_level,
        seed=config.calibration.seed,
    )
    bias = compute_pairwise_bias(scored_pairs, scored_judgments)
    parse_errors = sum(1 for j in pw_judgments if j.parse_error is not None)

    return EvaluationReport(
        run_name=config.run_name,
        mode="pairwise",
        provider_name=active_provider.name,
        model_name=active_provider.model,
        rubric_id=rubric.id,
        rubric_version=rubric.version,
        dataset_path=str(config.dataset_path),
        dataset_fingerprint=fingerprint,
        rubric_fingerprint=_fingerprint([rubric]),
        pass_threshold=rubric.pass_threshold,
        parse_errors=parse_errors,
        simulated_telemetry=is_simulated,
        metrics=metrics,
        calibration=None,
        bias=bias,
        usage=usage,
        pairwise_results=pw_judgments,
        metadata={"check_position_swap": config.check_position_swap},
    )
