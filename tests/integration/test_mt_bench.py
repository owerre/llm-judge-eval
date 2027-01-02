"""The committed MT-Bench data, GPT-4 verdicts, baselines, and published claims."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

from llm_judge_eval.ci import QualityGate
from llm_judge_eval.config import load_config
from llm_judge_eval.datasets import load_pairwise_dataset, load_pointwise_dataset
from llm_judge_eval.pipeline import run_evaluation
from llm_judge_eval.providers import ProviderError
from llm_judge_eval.reporting import load_report
from llm_judge_eval.rubrics import load_rubric, render_pairwise_prompt, render_pointwise_prompt
from llm_judge_eval.schemas import EvaluationReport

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "datasets/mt_bench"

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pairwise() -> EvaluationReport:
    return run_evaluation(load_config(REPO_ROOT / "configs/pairwise_gpt4.yaml"), base_dir=REPO_ROOT)


@pytest.fixture(scope="module")
def pointwise() -> EvaluationReport:
    return run_evaluation(
        load_config(REPO_ROOT / "configs/pointwise_gpt4.yaml"), base_dir=REPO_ROOT
    )


@pytest.mark.parametrize("mode", ["pairwise", "pointwise"])
def test_committed_baselines_reproduce_and_pass(mode: str, request: pytest.FixtureRequest) -> None:
    report: EvaluationReport = request.getfixturevalue(mode)
    baseline = load_report(REPO_ROOT / f"baselines/{mode}_gpt4.json")
    assert report.metrics.accuracy == pytest.approx(baseline.metrics.accuracy, abs=1e-3)
    assert report.metrics.cohens_kappa == pytest.approx(baseline.metrics.cohens_kappa, abs=1e-3)
    gates = load_config(REPO_ROOT / f"configs/{mode}_gpt4.yaml").gates
    assert QualityGate(gates).evaluate(report, baseline).passed


def test_labels_are_the_most_common_vote_and_no_question_is_in_both_splits() -> None:
    splits = defaultdict(set)
    for sample in load_pairwise_dataset(DATA / "pairwise.jsonl"):
        splits[sample.cluster].add(sample.split)
        top = max(sample.votes.values())
        leaders = [label for label, count in sample.votes.items() if count == top]
        assert sample.human_preference == (leaders[0] if len(leaders) == 1 else "tie")
    for rated in load_pointwise_dataset(DATA / "pointwise.jsonl"):
        splits[rated.cluster].add(rated.split)
        assert rated.human_pass == (rated.metadata["win_share"] >= 0.5)
        assert rated.metadata["n_votes"] >= 3
    assert len(splits) == 80
    assert all(len(names) == 1 for names in splits.values())
    assert sum(names == {"dev"} for names in splits.values()) == 24


def test_prompts_never_reveal_labels_votes_or_model_names() -> None:
    """Checked by rendering twice: changing everything a judge must not see changes nothing."""
    pair = load_pairwise_dataset(DATA / "pairwise.jsonl")[0]
    rubric = load_rubric(REPO_ROOT / "rubrics/pairwise_chat_quality_v1.yaml")
    hidden = pair.model_copy(
        update={"human_preference": "tie", "votes": {}, "metadata": {}, "sample_id": "x"}
    )
    assert render_pairwise_prompt(rubric, pair) == render_pairwise_prompt(rubric, hidden)
    answer = load_pointwise_dataset(DATA / "pointwise.jsonl")[0]
    rubric = load_rubric(REPO_ROOT / "rubrics/pointwise_chat_quality_v1.yaml")
    hidden_answer = answer.model_copy(
        update={"human_score": 3, "human_pass": False, "metadata": {}, "sample_id": "x"}
    )
    assert render_pointwise_prompt(rubric, answer) == render_pointwise_prompt(rubric, hidden_answer)


def test_judge_matches_people_about_as_often_as_people_match_each_other(
    pairwise: EvaluationReport,
) -> None:
    reference = pairwise.reference
    assert reference is not None
    assert reference.voter_voter_agreement is not None
    assert reference.judge_voter_agreement == pytest.approx(
        reference.voter_voter_agreement, abs=0.02
    )
    assert pairwise.metrics.cohens_kappa > reference.longer_answer_kappa + 0.25
    # The MT-Bench paper leaves ties out and reports more than 80% for both.
    assert reference.judge_voter_agreement_without_ties == pytest.approx(0.86, abs=0.01)
    assert reference.voter_voter_agreement_without_ties == pytest.approx(0.83, abs=0.01)
    # Recorded verdicts say whether the order mattered, not which slot was picked.
    assert pairwise.bias.position_flip_rate == pytest.approx(0.16, abs=0.01)
    assert pairwise.bias.position_first_slot_rate is None
    voters = {s.value: s.accuracy for s in pairwise.slices if s.dimension == "voters"}
    assert voters["all agree"] > 0.8 > 0.5 > voters["disagree"]


def test_published_haiku_results_reproduce(pairwise: EvaluationReport) -> None:
    cfg = load_config(REPO_ROOT / "configs/pairwise_haiku_recorded.yaml")
    haiku = run_evaluation(cfg, base_dir=REPO_ROOT)
    assert haiku.metrics.n_samples == 1814
    assert haiku.metrics.accuracy == pytest.approx(0.656, abs=1e-3)
    assert haiku.metrics.cohens_kappa == pytest.approx(0.477, abs=1e-3)
    assert haiku.reference is not None
    assert haiku.reference.judge_voter_agreement == pytest.approx(0.675, abs=1e-3)
    assert haiku.bias.position_flip_rate == pytest.approx(0.097, abs=1e-3)
    assert haiku.bias.position_flip_rate is not None
    assert pairwise.bias.position_flip_rate is not None
    assert haiku.bias.position_flip_rate < pairwise.bias.position_flip_rate


def test_calibration_improves_real_ratings(pointwise: EvaluationReport) -> None:
    calibration = pointwise.calibration
    assert calibration is not None
    assert calibration.calibrated_ece < calibration.raw_ece / 2
    assert calibration.calibrated_brier < calibration.raw_brier


def test_published_haiku_calibration_reproduces(pointwise: EvaluationReport) -> None:
    cfg = load_config(REPO_ROOT / "configs/pointwise_haiku_recorded.yaml")
    haiku = run_evaluation(cfg, base_dir=REPO_ROOT).calibration
    gpt4 = pointwise.calibration
    assert haiku is not None and gpt4 is not None
    assert haiku.raw_ece == pytest.approx(0.064, abs=1e-3)
    assert haiku.calibrated_ece == pytest.approx(0.044, abs=1e-3)
    assert haiku.raw_brier == pytest.approx(0.133, abs=1e-3)
    assert haiku.calibrated_brier == pytest.approx(0.130, abs=1e-3)
    assert haiku.raw_ece < gpt4.raw_ece


def test_gate_blocks_the_longer_answer_rule(pairwise: EvaluationReport) -> None:
    cfg = load_config(REPO_ROOT / "configs/pairwise_longer_answer.yaml")
    decision = QualityGate(cfg.gates).evaluate(run_evaluation(cfg, base_dir=REPO_ROOT), pairwise)
    failed = {c.name for c in decision.checks if not c.passed}
    assert {"min_cohens_kappa", "accuracy_regression", "kappa_regression"} <= failed
    assert decision.significance[0].test_name == "verdicts_permutation_by_group"
    assert decision.significance[0].candidate_worse is True


def test_recorded_judge_cannot_approve_a_rubric_change(
    tmp_path: Path, pairwise: EvaluationReport
) -> None:
    cfg = load_config(REPO_ROOT / "configs/pairwise_gpt4.yaml")
    rubric = yaml.safe_load((REPO_ROOT / cfg.rubric_path).read_text(encoding="utf-8"))
    rubric["system_prompt"] = "Always answer A."
    changed = tmp_path / "rubric.yaml"
    changed.write_text(yaml.safe_dump(rubric), encoding="utf-8")
    cfg.rubric_path = str(changed)
    decision = QualityGate(cfg.gates).evaluate(run_evaluation(cfg, base_dir=REPO_ROOT), pairwise)
    assert [c.name for c in decision.checks if not c.passed] == ["rubric_unchanged_offline"]


def test_edited_answer_is_not_judged_by_an_old_verdict(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs/pairwise_gpt4.yaml")
    lines = (REPO_ROOT / cfg.dataset_path).read_text(encoding="utf-8").split("\n")
    first = json.loads(lines[0])
    first["response_a"] += " One more sentence."
    edited = tmp_path / "edited.jsonl"
    edited.write_text("\n".join([json.dumps(first), *lines[1:]]), encoding="utf-8")
    cfg.dataset_path = str(edited)
    with pytest.raises(ProviderError, match="changed after its verdict was recorded"):
        run_evaluation(cfg, base_dir=REPO_ROOT)


def test_one_split_can_be_judged_alone() -> None:
    cfg = load_config(REPO_ROOT / "configs/pairwise_gpt4.yaml")
    sizes = {}
    for split in ("dev", "eval"):
        cfg.split = split
        sizes[split] = run_evaluation(cfg, base_dir=REPO_ROOT).metrics.n_samples
    assert sum(sizes.values()) == 1814
    assert 0 < sizes["dev"] < sizes["eval"]
    cfg.split = "missing"
    with pytest.raises(ValueError, match="no samples in split"):
        run_evaluation(cfg, base_dir=REPO_ROOT)
