"""Strict parsers for the values a judge may return."""

from __future__ import annotations

import math
import re

import numpy as np

from llm_judge_eval.providers.base import MalformedJudgeOutputError
from llm_judge_eval.schemas import PairwisePreference

_FRACTION_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*(\d+(?:\.\d+)?)\s*$", re.I)


def parse_preference(raw: object) -> PairwisePreference:
    """Parse a pairwise winner such as 'A', 'Response B', or 'tie'."""
    val = str(raw).strip().upper()
    if val in {"A", "RESPONSE A", "FIRST"}:
        return "A"
    if val in {"B", "RESPONSE B", "SECOND"}:
        return "B"
    if val in {"TIE", "DRAW", "EQUAL"}:
        return "tie"
    raise MalformedJudgeOutputError(f"Unrecognized pairwise winner value: {raw!r}")


def parse_numeric_score(raw: object, scale_min: int, scale_max: int) -> float:
    """Parse judge scores such as 4, '4.5', '4/5', or '4 out of 5'.

    '4/5' on a 1-5 scale means 4. A different denominator is only unambiguous when the scale
    starts at zero ('80/100' as a probability); otherwise the reply is rejected and retried.
    """
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if not math.isfinite(raw):
            raise MalformedJudgeOutputError(f"Non-finite score value: {raw!r}")
        return float(np.clip(float(raw), scale_min, scale_max))
    if not isinstance(raw, str):
        raise MalformedJudgeOutputError(f"Unsupported score value type: {raw!r}")

    fraction = _FRACTION_RE.match(raw)
    if fraction is None:
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise MalformedJudgeOutputError(f"Non-numeric score value: {raw!r}") from exc
        return parse_numeric_score(value, scale_min, scale_max)

    numerator, denominator = float(fraction.group(1)), float(fraction.group(2))
    if denominator <= 0:
        raise MalformedJudgeOutputError(f"Invalid score denominator in {raw!r}")
    if denominator == scale_max:
        return float(np.clip(numerator, scale_min, scale_max))
    if scale_min == 0:
        return float(np.clip(numerator / denominator * scale_max, scale_min, scale_max))
    raise MalformedJudgeOutputError(f"Score {raw!r} is not on the {scale_max}-point scale")
