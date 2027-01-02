"""The notebook's study of judges: fair targets, whole-question intervals, and planning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from llm_judge_eval.analysis import DropPlanner, JudgeComparison, most_common
from llm_judge_eval.config import load_config
from llm_judge_eval.datasets import load_pairwise_dataset
from llm_judge_eval.pipeline import run_evaluation
from llm_judge_eval.reporting.plots import plot_smallest_drop, save_readme_plots
from llm_judge_eval.stats.metrics import krippendorff_alpha_nominal

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study() -> JudgeComparison:
    configs = {"GPT-4": "pairwise_gpt4", "Haiku 5.5": "pairwise_haiku_recorded"}
    reports = {
        name: run_evaluation(load_config(ROOT / f"configs/{file}.yaml"), base_dir=ROOT)
        for name, file in configs.items()
    }
    samples = load_pairwise_dataset(ROOT / "datasets/mt_bench/pairwise.jsonl")
    return JudgeComparison(samples, reports, n_bootstrap=200)


@pytest.mark.parametrize(
    ("votes", "choice"),
    [
        ({"A": 2, "B": 1, "tie": 0}, "A"),
        ({"A": 1, "B": 1, "tie": 0}, "tie"),
        ({"A": 1, "B": 1, "tie": 2}, "tie"),
    ],
)
def test_most_common_vote_is_a_tie_without_a_leader(votes: dict[str, int], choice: str) -> None:
    assert most_common(votes) == choice


def test_labels_match_the_votes(study: JudgeComparison) -> None:
    votes = study.pairs[["votes_A", "votes_B", "votes_tie"]].to_numpy()
    expected = [most_common(dict(zip(("A", "B", "tie"), row, strict=True))) for row in votes]
    assert study.pairs["people"].tolist() == expected


def test_accuracy_gap_could_be_chance_but_the_flip_gap_is_not(study: JudgeComparison) -> None:
    accuracy, accuracy_test = study.gap("right", "GPT-4", "Haiku 5.5")
    flips, flips_test = study.gap("flipped", "GPT-4", "Haiku 5.5")

    assert accuracy.lower < 0 < accuracy.upper
    assert not accuracy_test.statistically_significant
    assert flips.upper < 0
    assert flips_test.statistically_significant


def test_vote_share_credits_every_voter(study: JudgeComparison) -> None:
    pairs = study.pairs
    unanimous = pairs["voters"] == "all agree"
    share = study.vote_share("GPT-4")
    assert share.between(0, 1).all()
    assert (share[unanimous] == pairs.loc[unanimous, "GPT-4 right"].astype(float)).all()


def test_one_person_is_scored_against_the_others(study: JudgeComparison) -> None:
    fair = study.against_other_voters()
    # With their own vote in the label, one person would look far better than this.
    assert 0.55 < fair["One person"] < 0.70


def test_stricter_rules_accept_fewer_verdicts(study: JudgeComparison) -> None:
    rules = study.policies("Haiku 5.5", "GPT-4")
    assert rules.loc["Accept every verdict", "accepted"] == 1
    agree, winner = "Both judges agree", "Both judges agree on a winner"
    assert rules.loc[winner, "accepted"] < rules.loc[agree, "accepted"] < 1
    all_right = rules.loc["Accept every verdict", "agrees with people"]
    assert rules.loc[agree, "agrees with people"] > all_right


def test_planner_needs_four_times_the_questions_for_half_the_drop() -> None:
    pairs = pd.DataFrame(
        {
            "question": [f"q{i // 2}" for i in range(40)],
            "old right": [True, False] * 20,
            "new right": [i % 3 == 0 for i in range(40)],
        }
    )
    planner = DropPlanner(pairs, "old", "new")
    assert planner.smallest_drop(400) == pytest.approx(planner.smallest_drop(100) / 2)
    needed = planner.questions_needed(0.05)
    assert planner.smallest_drop(needed) <= 0.05 < planner.smallest_drop(needed - 1)


def test_krippendorff_alpha_nominal_edge_cases_and_mt_bench(study: JudgeComparison) -> None:
    assert krippendorff_alpha_nominal([{"A": 1, "B": 0, "tie": 0}]) is None
    assert (
        krippendorff_alpha_nominal([{"A": 3, "B": 0, "tie": 0}, {"A": 0, "B": 2, "tie": 0}]) == 1.0
    )
    alpha = study.krippendorff_alpha()
    assert alpha is not None
    assert alpha == pytest.approx(0.4854, abs=1e-3)


def test_model_win_rates_detect_shared_strong_model_inflation(study: JudgeComparison) -> None:
    rates = study.model_win_rates()
    assert len(rates) == 6
    assert rates.loc["gpt-4", "GPT-4 vs people"] > 0.10
    assert rates.loc["gpt-4", "Haiku 5.5 vs people"] > 0.10
    assert rates.loc["gpt-4", "GPT-4 p"] < 0.01
    assert rates.loc["gpt-4", "Haiku 5.5 p"] < 0.01


def test_readme_charts_are_redrawn_identically_for_both_themes(tmp_path: Path) -> None:
    drops = pd.Series({10: 0.11, 80: 0.04})
    charts = {"drop": lambda theme: plot_smallest_drop(drops, {80: "All"}, 0.02, theme)}
    save_readme_plots(charts, tmp_path)
    first = {path.name: path.read_text() for path in tmp_path.iterdir()}
    save_readme_plots(charts, tmp_path)
    assert set(first) == {"drop-dark.svg", "drop-light.svg"}
    assert first == {path.name: path.read_text() for path in tmp_path.iterdir()}
