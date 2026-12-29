"""End-to-end tests for CLI commands and CI regression gate pass/fail exit codes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner, Result

from llm_judge_eval.cli import app
from llm_judge_eval.reporting import load_report

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
runner = CliRunner()


@pytest.mark.e2e
def test_cli_evaluate_and_ci_gate_pass_and_regression_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(FIXTURES)

    # 1. Generate a fresh baseline via CLI `evaluate`
    base_dir = tmp_path / "baseline"
    res_eval = runner.invoke(
        app,
        ["evaluate", "--config", "configs/pointwise.yaml", "--output-dir", str(base_dir)],
    )
    assert res_eval.exit_code == 0, res_eval.output
    baseline_json = base_dir / "report.json"
    assert baseline_json.exists()
    assert (base_dir / "report.md").exists()

    # 2. Run `ci-gate` against identical config -> must PASS (exit code 0)
    ci_pass_dir = tmp_path / "ci_pass"
    res_pass = runner.invoke(
        app,
        [
            "ci-gate",
            "--config",
            "configs/pointwise.yaml",
            "--baseline",
            str(baseline_json),
            "--output-dir",
            str(ci_pass_dir),
        ],
    )
    assert res_pass.exit_code == 0, res_pass.output
    assert (ci_pass_dir / "gate.json").exists()

    # 3. Create a degraded candidate config (high noise + negative shift) -> must FAIL (exit code 1)
    degraded_cfg = yaml.safe_load((FIXTURES / "configs/pointwise.yaml").read_text(encoding="utf-8"))
    degraded_cfg["RUN_NAME"] = "degraded-candidate"
    degraded_cfg["provider"]["MOCK_NOISE_STD"] = 1.8
    degraded_cfg["provider"]["MOCK_QUALITY_SHIFT"] = -1.2
    degraded_path = tmp_path / "degraded.yaml"
    degraded_path.write_text(yaml.safe_dump(degraded_cfg), encoding="utf-8")

    ci_fail_dir = tmp_path / "ci_fail"
    res_fail = runner.invoke(
        app,
        [
            "ci-gate",
            "--config",
            str(degraded_path),
            "--baseline",
            str(baseline_json),
            "--output-dir",
            str(ci_fail_dir),
        ],
    )
    assert res_fail.exit_code == 1, res_fail.output
    assert "FAIL" in (ci_fail_dir / "report.md").read_text(encoding="utf-8")


@pytest.mark.e2e
def test_cli_inspect_rubric(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(FIXTURES)
    res = runner.invoke(app, ["inspect-rubric", "rubrics/pointwise.yaml"])
    assert res.exit_code == 0, res.output
    assert "factual_grounding" in res.output


@pytest.mark.e2e
def test_env_file_is_read_from_the_folder_the_command_runs_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_ENV_FILE_TEST", "placeholder")  # restores the variable afterwards
    monkeypatch.delenv("JUDGE_ENV_FILE_TEST")
    (tmp_path / ".env").write_text("JUDGE_ENV_FILE_TEST=from-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["evaluate", "--config", "missing.yaml"])
    assert os.environ.get("JUDGE_ENV_FILE_TEST") == "from-file"


@pytest.mark.e2e
def test_compare_judges_prints_both_judges_and_rejects_different_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("COLUMNS", "120")

    def compare(*names: str) -> Result:
        args = [part for name in names for part in ("--config", f"configs/{name}.yaml")]
        return runner.invoke(app, ["compare-judges", *args, "--output-dir", str(tmp_path)])

    pairwise = compare("pairwise_gpt4", "pairwise_haiku_recorded")
    assert pairwise.exit_code == 0, pairwise.output
    for text in ("gpt-4", "claude-haiku-5-5", "67.2%", "65.6%", "16.0%", "9.7%"):
        assert text in pairwise.output
    assert (tmp_path / "pairwise-haiku-recorded" / "report.md").exists()

    pointwise = compare("pointwise_gpt4", "pointwise_haiku_recorded")
    assert pointwise.exit_code == 0, pointwise.output
    assert "0.102 → 0.025" in pointwise.output
    assert "0.064 → 0.044" in pointwise.output
    for name in ("pointwise-gpt4", "pointwise-haiku-recorded"):
        report = load_report(tmp_path / name / "report.json")
        assert report.calibration is not None
        assert report.metrics.ece == report.calibration.calibrated_ece

    assert compare("pairwise_gpt4").exit_code == 2
    assert compare("pairwise_gpt4", "pairwise_gpt4").exit_code == 2
    assert compare("pairwise_gpt4", "pointwise_gpt4").exit_code == 2
