"""Side-by-side study of several judges on the same voted pairs, for the notebook."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from llm_judge_eval.schemas import (
    ConfidenceInterval,
    EvaluationReport,
    PairwisePreference,
    PairwiseSample,
    SignificanceTestResult,
)
from llm_judge_eval.stats import bootstrap_ci, paired_permutation_test
from llm_judge_eval.stats.metrics import krippendorff_alpha_nominal, safe_kappa

CHOICES: tuple[PairwisePreference, ...] = ("A", "B", "tie")
RowStatistic = Callable[[pd.DataFrame], float]


def most_common(votes: Mapping[str, int]) -> str:
    """The choice with the most votes, or `tie` when no choice leads."""
    best = max(votes.values())
    leaders = [choice for choice in CHOICES if votes.get(choice, 0) == best]
    return leaders[0] if len(leaders) == 1 else "tie"


class JudgeComparison:
    """One row per pair: what people chose, and what every judge chose.

    Every interval and test resamples whole questions, because pairs that share a question rise
    and fall together.
    """

    def __init__(
        self,
        samples: Sequence[PairwiseSample],
        reports: Mapping[str, EvaluationReport],
        *,
        n_bootstrap: int = 1000,
        seed: int = 42,
    ) -> None:
        self.judges = list(reports)
        self._n_bootstrap, self._seed = n_bootstrap, seed
        self.pairs = self._describe(samples)
        for name, report in reports.items():
            by_id = {r.sample_id: r for r in report.pairwise_results}
            verdicts = [by_id[s.sample_id] for s in samples]
            self.pairs[name] = [v.final_preference for v in verdicts]
            self.pairs[f"{name} right"] = self.pairs[name] == self.pairs["people"]
            self.pairs[f"{name} flipped"] = [v.position_consistent is False for v in verdicts]

    @staticmethod
    def _describe(samples: Sequence[PairwiseSample]) -> pd.DataFrame:
        rows = []
        for s in samples:
            longer = "A" if len(s.response_a) >= len(s.response_b) else "B"
            lengths = sorted((max(1, len(s.response_a)), max(1, len(s.response_b))))
            unanimous = max(s.votes.values()) == s.n_votes
            voters = "one vote" if s.n_votes < 2 else "all agree" if unanimous else "disagree"
            rows.append(
                {
                    "pair": s.sample_id,
                    "question": s.cluster,
                    "split": s.split,
                    "topic": s.category,
                    "turn": s.metadata.get("turn"),
                    "model_a": s.metadata.get("model_a"),
                    "model_b": s.metadata.get("model_b"),
                    "people": s.human_preference,
                    "voters": voters,
                    "n_votes": s.n_votes,
                    **{f"votes_{choice}": s.votes.get(choice, 0) for choice in CHOICES},
                    "longer": longer,
                    "length_ratio": lengths[1] / lengths[0],
                }
            )
        return pd.DataFrame(rows)

    def interval(
        self, statistic: RowStatistic, rows: pd.DataFrame | None = None
    ) -> ConfidenceInterval:
        """A statistic of the rows, with an interval that resamples whole questions."""
        table = self.pairs if rows is None else rows
        numbers = np.arange(len(table))
        return bootstrap_ci(
            numbers,
            numbers,
            lambda drawn, _: statistic(table.iloc[drawn]),
            n_bootstrap=self._n_bootstrap,
            seed=self._seed,
            groups=table["question"].tolist(),
        )

    def accuracy(self, judge: str, rows: pd.DataFrame | None = None) -> ConfidenceInterval:
        return self.interval(lambda r: float(r[f"{judge} right"].mean()), rows)

    def kappa(self, judge: str, rows: pd.DataFrame | None = None) -> ConfidenceInterval:
        return self.interval(lambda r: safe_kappa(r["people"].tolist(), r[judge].tolist()), rows)

    def gap(
        self, column: str, first: str, second: str
    ) -> tuple[ConfidenceInterval, SignificanceTestResult]:
        """Second judge minus first on a yes/no column, and a test that flips whole questions."""
        a, b = f"{first} {column}", f"{second} {column}"
        difference = self.interval(lambda r: float(r[b].mean() - r[a].mean()))
        test = paired_permutation_test(
            self.pairs[a].astype(float).tolist(),
            self.pairs[b].astype(float).tolist(),
            groups=self.pairs["question"].tolist(),
            seed=self._seed,
        )
        return difference, test

    def vote_share(self, judge: str) -> pd.Series:
        """The share of a pair's voters who made the same choice as the judge."""
        votes = self.pairs[[f"votes_{choice}" for choice in CHOICES]].to_numpy()
        column = self.pairs[judge].map(CHOICES.index).to_numpy()
        return pd.Series(votes[np.arange(len(votes)), column] / votes.sum(axis=1), self.pairs.index)

    def against_other_voters(self, min_votes: int = 3) -> pd.Series:
        """Leave one voter out: how often they, and each judge, match the other voters' choice.

        A person's own vote is part of the usual label, so comparing them with it is unfair to
        the judge. Here both are compared with the same target.
        """
        right: dict[str, list[float]] = {"One person": [], **{j: [] for j in self.judges}}
        for row in self.pairs[self.pairs["n_votes"] >= min_votes].to_dict("records"):
            votes: dict[str, int] = {choice: int(row[f"votes_{choice}"]) for choice in CHOICES}
            total = sum(votes.values())
            scores = dict.fromkeys(right, 0.0)
            for left_out, count in votes.items():
                if not count:
                    continue
                target = most_common({**votes, left_out: count - 1})
                scores["One person"] += count / total * (left_out == target)
                for judge in self.judges:
                    scores[judge] += count / total * (row[judge] == target)
            for name, score in scores.items():
                right[name].append(score)
        return pd.Series({name: float(np.mean(values)) for name, values in right.items()})

    def krippendorff_alpha(self, rows: pd.DataFrame | None = None) -> float | None:
        """Chance-corrected inter-rater reliability (nominal Krippendorff's alpha)."""
        table = self.pairs if rows is None else rows
        votes: list[dict[str, int]] = [
            {str(choice): int(row[f"votes_{choice}"]) for choice in CHOICES}
            for row in table.to_dict("records")
        ]
        return krippendorff_alpha_nominal(votes)

    def model_win_rates(self, rows: pd.DataFrame | None = None) -> pd.DataFrame:
        """Per-model win rate (win + 0.5 * tie) for people and each judge, with clustered p."""
        table = self.pairs if rows is None else rows
        models = sorted(
            {str(m) for m in pd.concat([table["model_a"], table["model_b"]]).dropna().unique()}
        )
        records = []
        for model in models:
            sub = table[(table["model_a"] == model) | (table["model_b"] == model)]
            if sub.empty:
                continue

            def _scores(col: str, frame: pd.DataFrame = sub, target: str = model) -> np.ndarray:
                wins_a = (frame["model_a"] == target) & (frame[col] == "A")
                wins_b = (frame["model_b"] == target) & (frame[col] == "B")
                return np.asarray(
                    np.where(frame[col] == "tie", 0.5, np.where(wins_a | wins_b, 1.0, 0.0)),
                    dtype=np.float64,
                )

            human_scores = _scores("people")
            entry: dict[str, object] = {
                "model": model,
                "pairs": len(sub),
                "People": float(human_scores.mean()),
            }
            groups = sub["question"].tolist()
            for judge in self.judges:
                judge_scores = _scores(judge)
                test = paired_permutation_test(
                    human_scores.tolist(),
                    judge_scores.tolist(),
                    groups=groups,
                    seed=self._seed,
                )
                entry[judge] = float(judge_scores.mean())
                entry[f"{judge} vs people"] = float(judge_scores.mean() - human_scores.mean())
                entry[f"{judge} p"] = float(test.p_value)
            records.append(entry)
        return pd.DataFrame(records).set_index("model")

    def picks_longer(self, rows: pd.DataFrame | None = None) -> pd.DataFrame:
        """How often each side chose the longer answer, when it chose a winner at all."""
        table = self.pairs if rows is None else rows
        result = {}
        for name in ("people", *self.judges):
            decided = table[table[name] != "tie"]
            result["People" if name == "people" else name] = {
                "decided": len(decided),
                "picks longer": float((decided[name] == decided["longer"]).mean()),
            }
        return pd.DataFrame(result).T

    def policies(self, main: str, other: str, rows: pd.DataFrame | None = None) -> pd.DataFrame:
        """Which verdicts to accept without a person, and how good the accepted ones are."""
        table = self.pairs if rows is None else rows
        steady, decided = ~table[f"{main} flipped"], table[main] != "tie"
        same = table[main] == table[other]
        rules = {
            "Accept every verdict": pd.Series(True, index=table.index),
            "Same verdict in both orders": steady,
            "Same verdict, and a clear winner": steady & decided,
            "Both judges agree": same,
            "Both judges agree on a winner": same & decided,
        }
        opposite = table[main].map({"A": "B", "B": "A"}) == table["people"]
        votes = table[[f"votes_{choice}" for choice in CHOICES]]
        several = table["n_votes"] >= 2
        voters_agree = (votes * (votes - 1)).sum(axis=1)[several] / (
            table["n_votes"] * (table["n_votes"] - 1)
        )[several]
        return pd.DataFrame(
            {
                name: {
                    "accepted": float(rule.mean()),
                    "agrees with people": float(table.loc[rule, f"{main} right"].mean()),
                    "opposite winner": float(opposite[rule].mean()),
                    "two people agree": float(voters_agree[rule[several]].mean()),
                }
                for name, rule in rules.items()
            }
        ).T


class DropPlanner:
    """How small a drop in accuracy a paired comparison can find, given the number of questions.

    Uses a two-sided normal approximation over per-question accuracy differences. For small
    question counts (e.g., 10 questions per topic), treat the required count as a rough lower
    bound because both t-quantiles and the sample variance add extra uncertainty.
    """

    def __init__(
        self,
        pairs: pd.DataFrame,
        before: str,
        after: str,
        *,
        alpha: float = 0.05,
        power: float = 0.8,
    ) -> None:
        change = pairs[f"{after} right"].astype(float) - pairs[f"{before} right"].astype(float)
        per_question = change.groupby(pairs["question"]).mean()
        self.spread = float(per_question.std(ddof=1))
        self._z = float(norm.ppf(1 - alpha / 2) + norm.ppf(power))

    def smallest_drop(self, questions: int) -> float:
        return self._z * self.spread / math.sqrt(questions)

    def questions_needed(self, drop: float) -> int:
        return math.ceil((self._z * self.spread / drop) ** 2)
