"""The offline judge must not know the answers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_mock_judge_ignores_labels_and_contains_no_dataset_phrases() -> None:
    """No run of four words from any response may be written into the mock judge."""
    source = (REPO_ROOT / "src/llm_judge_eval/providers/mock.py").read_text(encoding="utf-8")
    words = re.findall(r"[a-z0-9]+", source.lower())
    in_source = {tuple(words[i : i + 4]) for i in range(len(words) - 3)}
    for line in (
        (REPO_ROOT / "datasets/pointwise_qa_human_labels.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        response = re.findall(r"[a-z0-9]+", json.loads(line)["response"].lower())
        assert in_source.isdisjoint(tuple(response[i : i + 4]) for i in range(len(response) - 3))
    assert "human_" not in source
