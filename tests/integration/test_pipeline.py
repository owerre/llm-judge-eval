"""Integration tests for full pointwise & pairwise pipelines, calibration, and report artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_judge_eval.ci import QualityGate
from llm_judge_eval.config import load_config
from llm_judge_eval.pipeline import run_evaluation
from llm_judge_eval.reporting import load_report, render_markdown_report, write_artifacts

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"


@pytest.mark.integration
def test_pointwise_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(FIXTURES / "configs/pointwise.yaml")
    report = run_evaluation(cfg, base_dir=FIXTURES)

    assert report.mode == "pointwise"
    assert report.metrics.n_samples == 60
    assert report.calibration is not None
    assert report.calibration.calibrated_ece <= report.calibration.raw_ece
    assert report.bias.consistency_n_trials == 2
    assert report.usage.total_tokens > 0
    assert report.usage.estimated_cost_usd > 0.0

    written = write_artifacts(tmp_path, report)
    reloaded = load_report(written["report_json"])
    assert reloaded.metrics.accuracy == report.metrics.accuracy
    md = render_markdown_report(reloaded)
    assert "Agreement & Probabilistic Metrics" in md
    assert "Out-of-Fold Calibration" in md


@pytest.mark.integration
def test_pairwise_pipeline_with_position_swap_and_gate() -> None:
    cfg = load_config(FIXTURES / "configs/pairwise.yaml")
    report = run_evaluation(cfg, base_dir=FIXTURES)

    assert report.mode == "pairwise"
    assert report.metrics.n_samples == 40
    assert report.bias.position_n_pairs == 40
    assert report.bias.position_flip_rate is not None

    decision = QualityGate(cfg.gates).evaluate(report)
    assert decision.passed is True
