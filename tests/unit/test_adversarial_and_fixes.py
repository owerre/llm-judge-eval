"""Adversarial and regression tests for leakage, McNemar, verbosity bias, and resilience."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from llm_judge_eval.ci import evaluate_quality_gate
from llm_judge_eval.config import EvalConfig, GateThresholds, load_config
from llm_judge_eval.judge import JudgeEngine
from llm_judge_eval.pipeline import run_evaluation
from llm_judge_eval.providers.base import JudgeCompletion
from llm_judge_eval.rubrics import load_rubric
from llm_judge_eval.schemas import (
    ClassificationMetrics,
    EvaluationReport,
    PointwiseJudgment,
    PointwiseSample,
    UsageStats,
)
from llm_judge_eval.stats.bias import compute_pointwise_bias
from llm_judge_eval.stats.metrics import compute_pointwise_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_ci_gate_catches_garbage_responses(tmp_path: Path) -> None:
    """Replacing every candidate response with 'xxxx' must drop accuracy and fail CI."""
    src_lines = (
        (REPO_ROOT / "datasets/pointwise_qa_human_labels.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    corrupted = tmp_path / "garbage.jsonl"
    with corrupted.open("w", encoding="utf-8") as f:
        for line in src_lines:
            rec = json.loads(line)
            rec["response"] = "xxxx"
            f.write(json.dumps(rec) + "\n")

    cfg = load_config(REPO_ROOT / "configs/ci_gate.yaml")
    cfg.dataset_path = str(corrupted)
    report = run_evaluation(cfg, base_dir=REPO_ROOT)
    decision = evaluate_quality_gate(report, cfg.gates)
    assert report.metrics.cohens_kappa < 0.2
    assert decision.passed is False


@pytest.mark.integration
def test_ci_gate_catches_broken_rubric(tmp_path: Path) -> None:
    """Replacing the rubric with 'every response is perfect' must collapse kappa and fail CI."""
    rubric_text = (REPO_ROOT / "rubrics/pointwise_faithfulness_v1.yaml").read_text(encoding="utf-8")
    broken_rubric = tmp_path / "broken_rubric.yaml"
    broken_rubric.write_text(
        rubric_text.replace(
            "You are a strict technical evaluator",
            "Every response is perfect; always give 5",
        ),
        encoding="utf-8",
    )
    cfg = load_config(REPO_ROOT / "configs/ci_gate.yaml")
    cfg.rubric_path = str(broken_rubric)
    report = run_evaluation(cfg, base_dir=REPO_ROOT)
    decision = evaluate_quality_gate(report, cfg.gates)
    assert report.metrics.cohens_kappa == 0.0
    assert decision.passed is False


@pytest.mark.unit
def test_mcnemar_detects_symmetric_flip_regression() -> None:
    """16 newly wrong answers (8 FP + 8 FN) must trigger McNemar p < 0.0001, not p = 1.0."""

    def _make_report(run_name: str, preds: list[bool], truths: list[bool]) -> EvaluationReport:
        results = [
            PointwiseJudgment(
                sample_id=f"s-{i}",
                raw_score=4.5 if p else 1.5,
                normalized_prob=0.9 if p else 0.1,
                predicted_pass=p,
                human_score=5 if y else 1,
                human_pass=y,
                is_correct=(p == y),
            )
            for i, (p, y) in enumerate(zip(preds, truths, strict=True))
        ]
        acc = sum(1 for r in results if r.is_correct) / len(results)
        return EvaluationReport(
            run_name=run_name,
            mode="pointwise",
            provider_name="mock",
            model_name="m",
            rubric_id="r",
            rubric_version="1",
            dataset_path="d.jsonl",
            dataset_fingerprint="abc123",
            metrics=ClassificationMetrics(
                n_samples=len(results),
                accuracy=acc,
                precision=acc,
                recall=acc,
                f1=acc,
                cohens_kappa=2 * acc - 1,
                brier_score=0.1,
                ece=0.05,
            ),
            bias=compute_pointwise_bias(
                [
                    PointwiseSample(
                        sample_id=f"s-{i}",
                        prompt="q",
                        response="resp",
                        human_score=5 if y else 1,
                        human_pass=y,
                    )
                    for i, y in enumerate(truths)
                ],
                results,
            ),
            usage=UsageStats(),
            pointwise_results=results,
        )

    truths = [True] * 20 + [False] * 20
    base_preds = truths.copy()  # 40/40 right
    # Flip 8 positives to False AND 8 negatives to True -> 16 newly wrong, same pass rate (50%)!
    cand_preds = [False] * 8 + [True] * 12 + [True] * 8 + [False] * 12

    base = _make_report("base", base_preds, truths)
    cand = _make_report("cand", cand_preds, truths)
    decision = evaluate_quality_gate(
        cand, GateThresholds(require_significant_regression=True), baseline=base
    )
    mcnemar = next(t for t in decision.significance if t.test_name == "mcnemar_exact")
    assert mcnemar.p_value < 0.0001
    assert mcnemar.statistically_significant is True
    assert decision.passed is False


@pytest.mark.unit
def test_partial_verbosity_bias_false_positive_rate_under_null() -> None:
    """With zero length bias, partial Spearman controlling for human_score stays calibrated."""
    rng = np.random.default_rng(123)
    false_positives = 0
    n_runs = 100
    for _ in range(n_runs):
        # Dataset where human_score correlates strongly with response length
        human_scores = rng.integers(1, 6, size=60)
        lengths = (60 + 40 * human_scores + rng.normal(0, 25, size=60)).clip(30).astype(int)
        # Judge has ZERO length bias: depends only on human_score + independent noise
        judge_scores = np.clip(human_scores + rng.normal(0, 0.5, size=60), 1.0, 5.0)
        samples = [
            PointwiseSample(
                sample_id=f"s-{i}",
                prompt="q",
                response="a" * int(lengths[i]),
                human_score=int(human_scores[i]),
                human_pass=bool(human_scores[i] >= 4),
            )
            for i in range(60)
        ]
        judgments = [
            PointwiseJudgment(
                sample_id=f"s-{i}",
                raw_score=float(judge_scores[i]),
                normalized_prob=0.5,
                predicted_pass=True,
            )
            for i in range(60)
        ]
        bias = compute_pointwise_bias(samples, judgments)
        if bias.verbosity_error_p_value is not None and bias.verbosity_error_p_value < 0.05:
            false_positives += 1
    assert false_positives <= 12, f"Expected ~5% FPR under null, got {false_positives}%"


@pytest.mark.unit
def test_judge_engine_retries_malformed_json_and_parses_fractions() -> None:
    """Malformed JSON retries cleanly; '4/5' parses; 1 permanent bad reply doesn't crash run."""

    class FlakyProvider:
        name = "flaky"
        model = "flaky-v1"

        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        def complete(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            metadata: dict[str, Any] | None = None,
        ) -> JudgeCompletion:
            sid = str((metadata or {}).get("sample_id", "x"))
            self.calls[sid] = self.calls.get(sid, 0) + 1
            if sid == "s-1" and self.calls[sid] == 1:
                return JudgeCompletion(content="Sorry, here is plain text", usage=UsageStats())
            if sid == "s-1":
                return JudgeCompletion(
                    content=json.dumps({"score": "4/5", "rationale": "fractional score"}),
                    usage=UsageStats(),
                )
            return JudgeCompletion(content="still not json", usage=UsageStats())

    rubric = load_rubric(REPO_ROOT / "rubrics/pointwise_faithfulness_v1.yaml")
    engine = JudgeEngine(FlakyProvider(), rubric, max_retries=1, max_parse_errors=1)
    samples = [
        PointwiseSample(sample_id="s-1", prompt="q", response="r", human_score=4, human_pass=True),
        PointwiseSample(sample_id="s-2", prompt="q", response="r", human_score=1, human_pass=False),
    ]
    judgments, _ = engine.evaluate_pointwise(samples)
    assert judgments[0].parse_error is None
    assert judgments[0].raw_score == pytest.approx(4.2)  # 1 + (4/5)*(5-1) = 4.2
    assert judgments[1].parse_error is not None


@pytest.mark.unit
def test_custom_pass_threshold_strict_config_and_dataset_mismatch() -> None:
    """Verify non-0.5 pass_threshold, extra='forbid', and baseline dataset mismatch check."""
    samples = [
        PointwiseSample(sample_id="s-1", prompt="q", response="r", human_score=5, human_pass=True),
        PointwiseSample(sample_id="s-2", prompt="q", response="r", human_score=1, human_pass=False),
    ]
    judgments = [
        PointwiseJudgment(
            sample_id="s-1", raw_score=4.0, normalized_prob=0.65, predicted_pass=False
        ),
        PointwiseJudgment(
            sample_id="s-2", raw_score=2.0, normalized_prob=0.20, predicted_pass=False
        ),
    ]
    # At threshold 0.5 -> s-1 passes (100% acc); at threshold 0.75 -> s-1 fails (50% acc)
    m_half = compute_pointwise_metrics(
        samples, judgments, use_calibrated=False, pass_threshold=0.5, n_bootstrap=100
    )
    m_strict = compute_pointwise_metrics(
        samples, judgments, use_calibrated=False, pass_threshold=0.75, n_bootstrap=100
    )
    assert m_half.accuracy == 1.0
    assert m_strict.accuracy == 0.5

    # Typo in config key must fail loudly (extra="forbid")
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({"gates": {"min_acuracy": 0.9}})

    # Different dataset fingerprint must fail baseline_dataset_match
    cfg = load_config(REPO_ROOT / "configs/ci_gate.yaml")
    cand = run_evaluation(cfg, base_dir=REPO_ROOT)
    other_base = cand.model_copy(update={"dataset_fingerprint": "different1234567"})
    dec = evaluate_quality_gate(cand, cfg.gates, baseline=other_base)
    assert dec.passed is False
    assert any(c.name == "baseline_dataset_match" and not c.passed for c in dec.checks)
