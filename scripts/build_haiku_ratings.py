"""Rate single answers from Haiku's saved verdicts on pairs: the share of comparisons each one won.

Usage: make data (it runs after the MT-Bench files are built). Nothing is sent to a model.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from llm_judge_eval.datasets import load_pairwise_dataset, load_pointwise_dataset

DATA = Path(__file__).resolve().parents[1] / "datasets" / "mt_bench"
POINTS = {"A": (1.0, 0.0), "B": (0.0, 1.0), "tie": (0.5, 0.5)}


def main() -> None:
    lines = (DATA / "verdicts/haiku_pairwise.jsonl").read_text(encoding="utf-8").splitlines()
    winners = {row["sample_id"]: row["reply"]["winner"] for row in map(json.loads, lines)}
    won: dict[str, list[float]] = defaultdict(list)
    for pair in load_pairwise_dataset(DATA / "pairwise.jsonl"):
        question_turn = f"q{pair.metadata['question_id']}-t{pair.metadata['turn']}"
        for model, points in zip(
            (pair.metadata["model_a"], pair.metadata["model_b"]),
            POINTS[winners[pair.sample_id]],
            strict=True,
        ):
            won[f"{question_turn}-{model}"].append(points)
    with (DATA / "verdicts/haiku_pointwise.jsonl").open("w", encoding="utf-8") as file:
        for answer in load_pointwise_dataset(DATA / "pointwise.jsonl"):
            share = sum(won[answer.sample_id]) / len(won[answer.sample_id])
            row = {
                "sample_id": answer.sample_id,
                "content_hash": answer.content_hash(),
                "reply": {"score": round(1 + 4 * share, 2), "pass_probability": round(share, 4)},
            }
            file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
