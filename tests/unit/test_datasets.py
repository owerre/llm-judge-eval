"""Dataset errors name the line that must be fixed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_judge_eval.datasets import load_pointwise_dataset

_SAMPLE = {
    "sample_id": "a",
    "prompt": "q",
    "response": "one\u2028two",
    "human_score": 5,
    "human_pass": True,
}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("second_line", "message"),
    [
        ("{broken", "Invalid sample at line 2"),
        (json.dumps({**_SAMPLE, "human_score": 9}), "Invalid sample at line 2"),
        (json.dumps(_SAMPLE), "Duplicate sample_id 'a' at line 2"),
    ],
)
def test_bad_line_is_reported_with_its_number(
    tmp_path: Path, second_line: str, message: str
) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(_SAMPLE) + "\n" + second_line, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_pointwise_dataset(path)


@pytest.mark.unit
def test_unusual_line_separators_inside_text_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(_SAMPLE, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_pointwise_dataset(path)[0].response == "one\u2028two"
