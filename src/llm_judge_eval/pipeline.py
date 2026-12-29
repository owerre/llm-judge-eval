"""High-level evaluation pipeline orchestrating datasets, rubrics, judge, calibration, and bias."""

from __future__ import annotations

import logging
from pathlib import Path

from llm_judge_eval.config import EvalConfig
from llm_judge_eval.datasets import load_pairwise_dataset, load_pointwise_dataset
from llm_judge_eval.judge import JudgeEngine
from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.providers import JudgeProvider, build_provider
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
    engine = JudgeEngine(active_provider, rubric)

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
        judgments, usage = engine.evaluate_pointwise(
            samples, consistency_trials=config.consistency_trials
        )

        by_id = {j.sample_id: j for j in judgments}
        raw_probs = [by_id[s.sample_id].normalized_prob for s in samples]
        y_true = [1 if s.human_pass else 0 for s in samples]

        calibration_summary: CalibrationSummary | None = None
        if config.calibration.method != "none":
            oof_probs, calibration_summary, _ = cross_validated_calibration(
                raw_probs,
                y_true,
                method=config.calibration.method,
                n_folds=config.calibration.n_folds,
                ece_bins=config.calibration.ece_bins,
                seed=config.calibration.seed,
            )
            for s, cal_p in zip(samples, oof_probs, strict=True):
                j = by_id[s.sample_id]
                j.calibrated_prob = round(float(cal_p), 4)
                j.predicted_pass = j.calibrated_prob >= rubric.pass_threshold

        metrics = compute_pointwise_metrics(
            samples,
            judgments,
            use_calibrated=config.calibration.method != "none",
            ece_bins=config.calibration.ece_bins,
            n_bootstrap=config.calibration.n_bootstrap,
            confidence_level=config.calibration.confidence_level,
            seed=config.calibration.seed,
        )
        bias = compute_pointwise_bias(samples, judgments)

        return EvaluationReport(
            run_name=config.run_name,
            mode="pointwise",
            provider_name=active_provider.name,
            model_name=active_provider.model,
            rubric_id=rubric.id,
            rubric_version=rubric.version,
            dataset_path=str(config.dataset_path),
            metrics=metrics,
            calibration=calibration_summary,
            bias=bias,
            usage=usage,
            pointwise_results=judgments,
            metadata={"consistency_trials": config.consistency_trials},
        )

    # Pairwise mode
    pw_samples = load_pairwise_dataset(dataset_path)
    pw_judgments, usage = engine.evaluate_pairwise(
        pw_samples, check_position_swap=config.check_position_swap
    )
    metrics = compute_pairwise_metrics(
        pw_samples,
        pw_judgments,
        n_bootstrap=config.calibration.n_bootstrap,
        confidence_level=config.calibration.confidence_level,
        seed=config.calibration.seed,
    )
    bias = compute_pairwise_bias(pw_samples, pw_judgments)

    return EvaluationReport(
        run_name=config.run_name,
        mode="pairwise",
        provider_name=active_provider.name,
        model_name=active_provider.model,
        rubric_id=rubric.id,
        rubric_version=rubric.version,
        dataset_path=str(config.dataset_path),
        metrics=metrics,
        calibration=None,
        bias=bias,
        usage=usage,
        pairwise_results=pw_judgments,
        metadata={"check_position_swap": config.check_position_swap},
    )
