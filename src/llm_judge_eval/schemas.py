"""Core Pydantic v2 data models for rubrics, datasets, judge outputs, metrics, and CI gates."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

EvalMode = Literal["pointwise", "pairwise"]
CalibrationMethod = Literal["platt", "isotonic", "temperature", "none"]
PairwisePreference = Literal["A", "B", "tie"]


class RubricCriterion(BaseModel):
    """Single scoring criterion inside an evaluation rubric."""

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    weight: float = Field(default=1.0, gt=0.0)


class Rubric(BaseModel):
    """Version-controlled evaluation rubric and prompt template."""

    id: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    mode: EvalMode
    title: str
    scale_min: int = Field(default=1, ge=0)
    scale_max: int = Field(default=5, ge=1)
    pass_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    system_prompt: str
    user_prompt_template: str
    criteria: list[RubricCriterion] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_scale(self) -> Rubric:
        if self.scale_max <= self.scale_min:
            raise ValueError("scale_max must be strictly greater than scale_min")
        return self


class PointwiseSample(BaseModel):
    """Human-annotated pointwise evaluation example."""

    sample_id: str
    prompt: str
    context: str = ""
    response: str
    human_score: int = Field(..., ge=1, le=5)
    human_pass: bool
    category: str = "general"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PairwiseSample(BaseModel):
    """Human-annotated pairwise A/B evaluation example."""

    sample_id: str
    prompt: str
    context: str = ""
    response_a: str
    response_b: str
    human_preference: PairwisePreference
    category: str = "general"
    metadata: dict[str, Any] = Field(default_factory=dict)


class UsageStats(BaseModel):
    """Token usage, latency, and estimated USD cost for a single call or aggregate run."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)

    @classmethod
    def total(cls, items: Sequence[UsageStats]) -> UsageStats:
        """Add up the usage of several calls."""
        return cls(
            prompt_tokens=sum(u.prompt_tokens for u in items),
            completion_tokens=sum(u.completion_tokens for u in items),
            total_tokens=sum(u.total_tokens for u in items),
            latency_ms=round(sum(u.latency_ms for u in items), 2),
            estimated_cost_usd=round(sum(u.estimated_cost_usd for u in items), 6),
        )


class PointwiseJudgment(BaseModel):
    """Structured output of a pointwise judge evaluation."""

    sample_id: str
    raw_score: float
    normalized_prob: float = Field(..., ge=0.0, le=1.0)
    calibrated_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    predicted_pass: bool
    human_score: int | None = None
    human_pass: bool | None = None
    is_correct: bool | None = None
    rationale: str = ""
    parse_error: str | None = None
    scored: bool = Field(default=True, description="False when the judge gave no usable answer")
    trial_scores: list[float] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)

    @property
    def brier_error(self) -> float | None:
        """Squared error of the calibrated (else raw) probability, or None without a label."""
        if self.human_pass is None:
            return None
        prob = self.calibrated_prob if self.calibrated_prob is not None else self.normalized_prob
        return (prob - float(self.human_pass)) ** 2


class PairwiseJudgment(BaseModel):
    """Structured output of a pairwise judge evaluation (including optional swapped-order check)."""

    sample_id: str
    preference_ab: PairwisePreference
    preference_ba_mapped: PairwisePreference | None = None
    final_preference: PairwisePreference
    confidence: float = Field(..., ge=0.0, le=1.0)
    position_consistent: bool | None = None
    human_preference: PairwisePreference | None = None
    is_correct: bool | None = None
    rationale: str = ""
    parse_error: str | None = None
    scored: bool = Field(default=True, description="False when the judge gave no usable answer")
    usage: UsageStats = Field(default_factory=UsageStats)


class ConfidenceInterval(BaseModel):
    """Bootstrap confidence interval for a point estimate."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float = 0.95
    n_bootstrap: int = 1000


class ClassificationMetrics(BaseModel):
    """Agreement, ranking, and probabilistic calibration metrics against human labels."""

    n_samples: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    cohens_kappa: float
    weighted_kappa: float | None = None
    spearman_rho: float | None = None
    spearman_p_value: float | None = None
    brier_score: float | None = None
    ece: float | None = None
    accuracy_ci: ConfidenceInterval | None = None
    kappa_ci: ConfidenceInterval | None = None


class CalibrationSummary(BaseModel):
    """Before-and-after calibration performance evaluated strictly on held-out folds."""

    method: CalibrationMethod
    n_folds: int
    raw_brier: float
    calibrated_brier: float
    raw_ece: float
    calibrated_ece: float
    raw_accuracy: float
    calibrated_accuracy: float
    brier_improvement: float
    ece_improvement: float
    parameters: dict[str, Any] = Field(default_factory=dict)


class BiasDiagnostics(BaseModel):
    """Position bias, verbosity bias, and repeated-trial judge consistency metrics."""

    position_flip_rate: float | None = None
    position_first_slot_rate: float | None = None
    position_n_pairs: int = 0
    verbosity_score_spearman: float | None = None
    verbosity_score_p_value: float | None = None
    verbosity_error_spearman: float | None = None
    verbosity_error_p_value: float | None = None
    consistency_exact_match: float | None = None
    consistency_mean_std: float | None = None
    consistency_n_trials: int = 1


class EvaluationReport(BaseModel):
    """Complete machine-readable evaluation artifact."""

    report_version: str = "1.0"
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    run_name: str
    mode: EvalMode
    provider_name: str
    model_name: str
    rubric_id: str
    rubric_version: str
    dataset_path: str
    dataset_fingerprint: str = ""
    rubric_fingerprint: str = ""
    pass_threshold: float = 0.5
    parse_errors: int = 0
    simulated_telemetry: bool = False
    metrics: ClassificationMetrics
    calibration: CalibrationSummary | None = None
    bias: BiasDiagnostics
    usage: UsageStats
    pointwise_results: list[PointwiseJudgment] = Field(default_factory=list)
    pairwise_results: list[PairwiseJudgment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SignificanceTestResult(BaseModel):
    """Statistical hypothesis test comparing candidate vs baseline."""

    test_name: str
    statistic: float
    p_value: float
    statistically_significant: bool
    candidate_worse: bool | None = None
    alpha: float = 0.05


class MetricCheck(BaseModel):
    """Single quality gate or regression check outcome."""

    name: str
    passed: bool
    actual: float
    threshold: float
    baseline: float | None = None
    delta: float | None = None
    message: str


class GateDecision(BaseModel):
    """Final CI/CD quality gate decision."""

    passed: bool
    candidate_run: str
    baseline_run: str | None = None
    checks: list[MetricCheck] = Field(default_factory=list)
    significance: list[SignificanceTestResult] = Field(default_factory=list)
    summary: str
