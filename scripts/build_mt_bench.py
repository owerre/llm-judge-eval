"""Build `datasets/mt_bench/` from the public MT-Bench human judgments (CC BY 4.0).

Usage: make data

Every question, answer, vote, and GPT-4 verdict comes from the source. This script only
- joins the votes on the same pair of answers into one label,
- shuffles which model is A and which is B,
- splits the questions into `dev` and `eval`, and
- rates single answers by the share of comparisons they win.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from llm_judge_eval.schemas import PairwiseSample, PointwiseSample

REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
SOURCE = f"https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/{REVISION}/data"
HUMAN_FILE = "human-00000-of-00001-25f4910818759289.parquet"
GPT4_FILE = "gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet"
OUT = Path(__file__).resolve().parents[1] / "datasets" / "mt_bench"

# Questions 81 to 160, ten per category in this order.
CATEGORIES = (
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
)
KEY = ["question_id", "model_a", "model_b", "turn"]
DEV_QUESTIONS_PER_CATEGORY = 3
MIN_VOTES_PER_ANSWER = 3
# Points for A and B. A tie, or a verdict that changed with the order, is half a win each.
POINTS = {"A": (1.0, 0.0), "B": (0.0, 1.0)}


def stable_number(key: str, salt: str) -> float:
    """A number in [0, 1) that depends only on the key, so every build gives the same files."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16**12


def dev_questions() -> set[int]:
    chosen: set[int] = set()
    for c in range(len(CATEGORIES)):
        order = sorted((stable_number(f"{c}:{i}", "mt"), i) for i in range(10))
        chosen.update(81 + c * 10 + i for _, i in order[:DEV_QUESTIONS_PER_CATEGORY])
    return chosen


def download(name: str) -> pd.DataFrame:
    response = httpx.get(f"{SOURCE}/{name}", follow_redirects=True, timeout=120)
    response.raise_for_status()
    return with_stable_order(pd.read_parquet(io.BytesIO(response.content)))


def with_stable_order(df: pd.DataFrame) -> pd.DataFrame:
    """Give each pair of models one A/B order per question, and flip the winner to match."""
    rows = []
    for row in df.to_dict("records"):
        low, high = sorted((row["model_a"], row["model_b"]))
        reverse = stable_number(f"{row['question_id']}:{low}:{high}", "order") < 0.5
        swapped = row["model_a"] != (high if reverse else low)
        vote = {"model_a": "A", "model_b": "B"}.get(row["winner"], row["winner"])
        if swapped:
            vote = {"A": "B", "B": "A"}.get(vote, vote)
            for field in ("model", "conversation"):
                a, b = f"{field}_a", f"{field}_b"
                row[a], row[b] = row[b], row[a]
        rows.append({**row, "vote": vote})
    return pd.DataFrame(rows)


def render(conversation: Iterable[dict[str, str]], turn: int) -> tuple[str, str]:
    """Return (what the user asked, what the model answered). Turn 2 keeps both rounds."""
    text = [message["content"].strip() for message in conversation]
    if turn == 1:
        return text[0], text[1]
    return (
        f"{text[0]}\n\n[Follow-up question]\n{text[2]}",
        f"{text[1]}\n\n[Answer to the follow-up question]\n{text[3]}",
    )


def majority(votes: Counter[str]) -> str:
    ranked = votes.most_common(2)
    return "tie" if len(ranked) == 2 and ranked[0][1] == ranked[1][1] else ranked[0][0]


def write(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    path.write_text("".join(lines), encoding="utf-8")
    print(f"{path.relative_to(OUT.parents[1])}: {len(lines):,} rows")


def shared_fields(question: int, turn: int, dev: set[int]) -> dict[str, Any]:
    return {
        "group_id": f"q{question}",
        "split": "dev" if question in dev else "eval",
        "category": CATEGORIES[(question - 81) // 10],
        "metadata": {"question_id": question, "turn": turn},
    }


def build_pairwise(human: pd.DataFrame, verdicts: dict[Any, str], dev: set[int]) -> None:
    samples, gpt4, longer = [], [], []
    for (question, model_a, model_b, turn), group in human.groupby(KEY, sort=True):
        row, votes = group.iloc[0], Counter(group.vote)
        prompt, response_a = render(row.conversation_a, turn)
        _, response_b = render(row.conversation_b, turn)
        fields = shared_fields(question, turn, dev)
        fields["metadata"] |= {"model_a": model_a, "model_b": model_b}
        sample = PairwiseSample(
            sample_id=f"q{question}-t{turn}-{model_a}-vs-{model_b}",
            prompt=prompt,
            response_a=response_a,
            response_b=response_b,
            human_preference=majority(votes),
            votes={label: votes[label] for label in ("A", "B", "tie")},
            **fields,
        )
        samples.append(sample.model_dump(exclude={"context"}))
        key = {"sample_id": sample.sample_id, "content_hash": sample.content_hash()}
        verdict = verdicts[question, model_a, model_b, turn]
        reply = {
            "winner": verdict if verdict in POINTS else "tie",
            "position_consistent": verdict != "tie (inconsistent)",
        }
        gpt4.append({**key, "reply": reply})
        winner = "A" if len(response_a) >= len(response_b) else "B"
        longer.append({**key, "reply": {"winner": winner, "position_consistent": True}})
    write(OUT / "pairwise.jsonl", samples)
    write(OUT / "verdicts" / "gpt4_pairwise.jsonl", gpt4)
    write(OUT / "verdicts" / "longer_answer_pairwise.jsonl", longer)


def build_pointwise(human: pd.DataFrame, gpt4: pd.DataFrame, dev: set[int]) -> None:
    def points(df: pd.DataFrame) -> dict[tuple[int, int, str], list[float]]:
        won = defaultdict(list)
        for r in df.itertuples():
            for_a, for_b = POINTS.get(r.vote, (0.5, 0.5))
            won[r.question_id, r.turn, r.model_a].append(for_a)
            won[r.question_id, r.turn, r.model_b].append(for_b)
        return won

    text = {}
    for r in human.itertuples():
        text[r.question_id, r.turn, r.model_a] = render(r.conversation_a, r.turn)
        text[r.question_id, r.turn, r.model_b] = render(r.conversation_b, r.turn)
    people, judge = points(human), points(gpt4)
    samples, verdicts = [], []
    for question, turn, model in sorted(people):
        votes = people[question, turn, model]
        if len(votes) < MIN_VOTES_PER_ANSWER:
            continue
        prompt, response = text[question, turn, model]
        share = sum(votes) / len(votes)
        fields = shared_fields(question, turn, dev)
        fields["metadata"] |= {"model": model, "n_votes": len(votes), "win_share": round(share, 4)}
        sample = PointwiseSample(
            sample_id=f"q{question}-t{turn}-{model}",
            prompt=prompt,
            response=response,
            human_score=round(1 + 4 * share),
            human_pass=share >= 0.5,
            **fields,
        )
        samples.append(sample.model_dump(exclude={"context"}))
        verdict = judge[question, turn, model]
        rating = sum(verdict) / len(verdict)
        verdicts.append(
            {
                "sample_id": sample.sample_id,
                "content_hash": sample.content_hash(),
                "reply": {
                    "score": round(1 + 4 * rating, 2),
                    "pass_probability": round(rating, 4),
                },
            }
        )
    write(OUT / "pointwise.jsonl", samples)
    write(OUT / "verdicts" / "gpt4_pointwise.jsonl", verdicts)


def main() -> None:
    human, gpt4, dev = download(HUMAN_FILE), download(GPT4_FILE), dev_questions()
    build_pairwise(human, gpt4.set_index(KEY).vote.to_dict(), dev)
    build_pointwise(human, gpt4, dev)


if __name__ == "__main__":
    main()
