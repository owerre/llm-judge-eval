"""Regression checks look at correctness, not only at the pass rate."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_judge_eval.ci import QualityGate
from llm_judge_eval.config import GateThresholds
from llm_judge_eval.schemas import (
    ClassificationMetrics,
    EvaluationReport,
    PointwiseJudgment,
    PointwiseSample,
    UsageStats,
)
from llm_judge_eval.stats.bias import compute_pointwise_bias

REPO_ROOT = Path(__file__).resolve().parents[2]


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
    decision = QualityGate(GateThresholds(require_significant_regression=True)).evaluate(cand, base)
    mcnemar = next(t for t in decision.significance if t.test_name == "mcnemar_exact")
    assert mcnemar.p_value < 0.0001
    assert mcnemar.statistically_significant is True
    assert decision.passed is False
