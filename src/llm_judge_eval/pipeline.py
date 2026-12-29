"""Evaluation pipelines: load the inputs, run the judge, and build the report."""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from llm_judge_eval.config import EvalConfig
from llm_judge_eval.datasets import load_pairwise_dataset, load_pointwise_dataset
from llm_judge_eval.judge import Judge, PairwiseJudge, PointwiseJudge
from llm_judge_eval.logging_utils import log_event
from llm_judge_eval.progress import ProgressFile
from llm_judge_eval.providers import JudgeProvider, ProviderError, build_provider
from llm_judge_eval.rubrics import load_rubric
from llm_judge_eval.schemas import (
    BiasDiagnostics,
    CalibrationSummary,
    ClassificationMetrics,
    EvalMode,
    EvaluationReport,
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
    ReferencePoints,
    SliceMetrics,
)
from llm_judge_eval.stats import (
    compute_pairwise_bias,
    compute_pairwise_metrics,
    compute_pointwise_bias,
    compute_pointwise_metrics,
    compute_reference_points,
    compute_slices,
    cross_validated_calibration,
)

logger = logging.getLogger("llm_judge_eval.pipeline")


def _fingerprint(items: Sequence[BaseModel]) -> str:
    """Hash the full content (text and labels), so an edited dataset never passes as the same."""
    joined = "\n".join(sorted(item.model_dump_json() for item in items))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class _Analysis:
    metrics: ClassificationMetrics
    bias: BiasDiagnostics
    calibration: CalibrationSummary | None = None
    reference: ReferencePoints | None = None
    slices: list[SliceMetrics] = field(default_factory=list)


class EvaluationPipeline[
    SampleT: PointwiseSample | PairwiseSample,
    JudgmentT: PointwiseJudgment | PairwiseJudgment,
](ABC):
    """Runs one evaluation. Subclasses supply the dataset, the judge, and the analysis."""

    mode: ClassVar[EvalMode]

    def __init__(self, config: EvalConfig, provider: JudgeProvider, root: Path) -> None:
        self._config = config
        self._provider = provider
        self._rubric = load_rubric(root / config.rubric_path)
        self._dataset_path = root / config.dataset_path

    def run(self, progress_path: Path | None = None, *, resume: bool = False) -> EvaluationReport:
        """Judge the dataset and return the full report.

        With `progress_path`, finished judgments are saved there until the report is complete.
        """
        config, rubric = self._config, self._rubric
        log_event(
            logger,
            logging.INFO,
            "Starting evaluation run",
            run_name=config.run_name,
            mode=self.mode,
            rubric_id=rubric.id,
            rubric_version=rubric.version,
            provider=self._provider.name,
            model=self._provider.model,
        )
        samples = self._load_samples()
        judge = self._build_judge()
        progress: ProgressFile[SampleT, JudgmentT] | None = None
        if progress_path is not None:
            progress = ProgressFile(
                progress_path, self._judgment_type(), settings=self._judge_settings(), resume=resume
            )
        try:
            judgments, usage = judge.evaluate(samples, progress)
        finally:
            if progress is not None:
                progress.close()

        # Samples the judge could not answer are left out of the metrics and the calibration fit.
        # They are limited by max_parse_error_rate and count as wrong in the regression test.
        scored = [(s, j) for s, j in zip(samples, judgments, strict=True) if j.scored]
        if not scored:
            raise ProviderError("The judge gave no usable answer for any sample")
        analysis = self._analyze([s for s, _ in scored], [j for _, j in scored])

        report = EvaluationReport(
            run_name=config.run_name,
            mode=self.mode,
            provider_name=self._provider.name,
            model_name=self._provider.model,
            rubric_id=rubric.id,
            rubric_version=rubric.version,
            dataset_path=config.dataset_path,
            dataset_fingerprint=_fingerprint(samples),
            rubric_fingerprint=_fingerprint([rubric]),
            pass_threshold=rubric.pass_threshold,
            parse_errors=sum(1 for j in judgments if j.parse_error is not None),
            simulated_telemetry=self._provider.name == "mock",
            metrics=analysis.metrics,
            calibration=analysis.calibration,
            bias=analysis.bias,
            reference=analysis.reference,
            slices=analysis.slices,
            usage=usage,
            pointwise_results=[j for j in judgments if isinstance(j, PointwiseJudgment)],
            pairwise_results=[j for j in judgments if isinstance(j, PairwiseJudgment)],
            metadata=self._metadata(),
        )
        if progress is not None:
            progress.finish()
        return report

    def _judge_settings(self) -> str:
        """Everything besides the sample that can change a judgment."""
        provider = self._config.provider.model_dump(
            exclude={"api_key_env", "timeout_seconds", "max_retries", "rate_limit_rps"}
            | {"max_concurrency"}
        )
        return json.dumps(
            [self.mode, provider, self._metadata(), _fingerprint([self._rubric])], sort_keys=True
        )

    @abstractmethod
    def _judgment_type(self) -> type[JudgmentT]: ...

    @abstractmethod
    def _load_samples(self) -> list[SampleT]: ...

    @abstractmethod
    def _build_judge(self) -> Judge[SampleT, JudgmentT]: ...

    @abstractmethod
    def _analyze(self, samples: list[SampleT], judgments: list[JudgmentT]) -> _Analysis: ...

    @abstractmethod
    def _metadata(self) -> dict[str, Any]: ...


class PointwisePipeline(EvaluationPipeline[PointwiseSample, PointwiseJudgment]):
    """Scores single responses and calibrates the pass probabilities out of fold."""

    mode: ClassVar[EvalMode] = "pointwise"

    def _judgment_type(self) -> type[PointwiseJudgment]:
        return PointwiseJudgment

    def _load_samples(self) -> list[PointwiseSample]:
        return load_pointwise_dataset(self._dataset_path, self._config.split)

    def _build_judge(self) -> PointwiseJudge:
        return PointwiseJudge(
            self._provider,
            self._rubric,
            consistency_trials=self._config.consistency_trials,
            max_retries=self._config.provider.max_retries,
            max_parse_errors=self._config.max_parse_errors,
            max_concurrency=self._config.provider.max_concurrency,
        )

    def _analyze(
        self, samples: list[PointwiseSample], judgments: list[PointwiseJudgment]
    ) -> _Analysis:
        settings = self._config.calibration
        calibration = self._calibrate(samples, judgments) if settings.method != "none" else None
        metrics = compute_pointwise_metrics(
            samples,
            judgments,
            use_calibrated=calibration is not None,
            pass_threshold=self._rubric.pass_threshold,
            ece_bins=settings.ece_bins,
            n_bootstrap=settings.n_bootstrap,
            confidence_level=settings.confidence_level,
            seed=settings.seed,
        )
        slices = compute_slices(
            "category",
            [s.category for s in samples],
            [str(s.human_pass) for s in samples],
            [str(j.predicted_pass) for j in judgments],
        )
        bias = compute_pointwise_bias(samples, judgments)
        return _Analysis(metrics, bias, calibration, slices=slices)

    def _calibrate(
        self, samples: list[PointwiseSample], judgments: list[PointwiseJudgment]
    ) -> CalibrationSummary:
        """Write each judgment's out-of-fold probability and verdict, and return the summary."""
        settings = self._config.calibration
        threshold = self._rubric.pass_threshold
        probabilities, summary, _ = cross_validated_calibration(
            [j.normalized_prob for j in judgments],
            [int(s.human_pass) for s in samples],
            method=settings.method,
            n_folds=settings.n_folds,
            ece_bins=settings.ece_bins,
            pass_threshold=threshold,
            seed=settings.seed,
            groups=[s.cluster for s in samples],
        )
        for sample, judgment, probability in zip(samples, judgments, probabilities, strict=True):
            judgment.calibrated_prob = round(float(probability), 4)
            judgment.predicted_pass = judgment.calibrated_prob >= threshold
            judgment.is_correct = judgment.predicted_pass == sample.human_pass
        return summary

    def _metadata(self) -> dict[str, Any]:
        return {"consistency_trials": self._config.consistency_trials}


class PairwisePipeline(EvaluationPipeline[PairwiseSample, PairwiseJudgment]):
    """Compares response pairs and audits position bias."""

    mode: ClassVar[EvalMode] = "pairwise"

    def _judgment_type(self) -> type[PairwiseJudgment]:
        return PairwiseJudgment

    def _load_samples(self) -> list[PairwiseSample]:
        return load_pairwise_dataset(self._dataset_path, self._config.split)

    def _build_judge(self) -> PairwiseJudge:
        return PairwiseJudge(
            self._provider,
            self._rubric,
            check_position_swap=self._config.check_position_swap,
            max_retries=self._config.provider.max_retries,
            max_parse_errors=self._config.max_parse_errors,
            max_concurrency=self._config.provider.max_concurrency,
        )

    def _analyze(
        self, samples: list[PairwiseSample], judgments: list[PairwiseJudgment]
    ) -> _Analysis:
        settings = self._config.calibration
        metrics = compute_pairwise_metrics(
            samples,
            judgments,
            n_bootstrap=settings.n_bootstrap,
            confidence_level=settings.confidence_level,
            seed=settings.seed,
        )
        truth = [s.human_preference for s in samples]
        verdicts = [j.final_preference for j in judgments]
        slices = compute_slices("category", [s.category for s in samples], truth, verdicts)
        voted = any(s.votes for s in samples)
        if voted:
            slices += compute_slices("voters", [_voter_group(s) for s in samples], truth, verdicts)
        return _Analysis(
            metrics,
            compute_pairwise_bias(samples, judgments),
            reference=compute_reference_points(samples, judgments) if voted else None,
            slices=slices,
        )

    def _metadata(self) -> dict[str, Any]:
        return {"check_position_swap": self._config.check_position_swap}


def _voter_group(sample: PairwiseSample) -> str:
    if sample.n_votes < 2:
        return "one vote"
    return "all agree" if max(sample.votes.values()) == sample.n_votes else "disagree"


def run_evaluation(
    config: EvalConfig,
    *,
    provider: JudgeProvider | None = None,
    base_dir: Path | None = None,
    progress_path: Path | None = None,
    resume: bool = False,
) -> EvaluationReport:
    """Run the pipeline for `config.mode`. Relative paths are resolved against `base_dir`.

    `progress_path` saves finished judgments during the run, and `resume` continues from them.
    """
    pipeline_type = PointwisePipeline if config.mode == "pointwise" else PairwisePipeline
    root = base_dir if base_dir is not None else Path.cwd()
    judge = provider if provider is not None else build_provider(config.provider, root)
    return pipeline_type(config, judge, root).run(progress_path, resume=resume)
