"""Judges retry unusable replies and parse scores exactly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_judge_eval.judge import PointwiseJudge
from llm_judge_eval.judge.parsing import parse_numeric_score
from llm_judge_eval.providers.base import JudgeCompletion, MalformedJudgeOutputError
from llm_judge_eval.rubrics import load_rubric
from llm_judge_eval.schemas import (
    PointwiseSample,
    UsageStats,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_judge_retries_malformed_json_and_parses_fractions() -> None:
    """Malformed JSON retries cleanly; '4/5' parses; 1 permanent bad reply doesn't crash run."""

    class FlakyProvider:
        name = "flaky"
        model = "flaky-v1"

        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        def complete(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            metadata: dict[str, Any] | None = None,
        ) -> JudgeCompletion:
            sid = str((metadata or {}).get("sample_id", "x"))
            self.calls[sid] = self.calls.get(sid, 0) + 1
            if sid == "s-1" and self.calls[sid] == 1:
                return JudgeCompletion(content="Sorry, here is plain text", usage=UsageStats())
            if sid == "s-1":
                return JudgeCompletion(
                    content=json.dumps({"score": "4/5", "rationale": "fractional score"}),
                    usage=UsageStats(),
                )
            return JudgeCompletion(content="still not json", usage=UsageStats())

    rubric = load_rubric(REPO_ROOT / "rubrics/pointwise_chat_quality_v1.yaml")
    judge = PointwiseJudge(FlakyProvider(), rubric, max_retries=1, max_parse_errors=1)
    samples = [
        PointwiseSample(sample_id="s-1", prompt="q", response="r", human_score=4, human_pass=True),
        PointwiseSample(sample_id="s-2", prompt="q", response="r", human_score=1, human_pass=False),
    ]
    judgments, _ = judge.evaluate(samples)
    assert judgments[0].parse_error is None
    assert judgments[0].raw_score == pytest.approx(4.0)  # 4 on the 5-point scale
    assert judgments[1].parse_error is not None
    assert judgments[1].scored is False
    assert judgments[1].is_correct is False  # no answer is never a correct answer


@pytest.mark.unit
def test_score_parsing_is_exact_or_rejected() -> None:
    assert parse_numeric_score("4/5", 1, 5) == 4.0
    assert parse_numeric_score("4 out of 5", 1, 5) == 4.0
    assert parse_numeric_score("80/100", 0, 1) == pytest.approx(0.8)
    for bad in ("8/10", "good", float("nan"), "inf", True, None):
        with pytest.raises(MalformedJudgeOutputError):
            parse_numeric_score(bad, 1, 5)
