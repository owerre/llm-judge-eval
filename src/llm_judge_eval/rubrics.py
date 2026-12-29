"""Version-controlled rubric loader and prompt renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from llm_judge_eval.schemas import PairwiseSample, PointwiseSample, Rubric


def load_rubric(path: str | Path) -> Rubric:
    """Load and validate a versioned evaluation rubric YAML file."""
    rubric_path = Path(path)
    if not rubric_path.exists():
        raise FileNotFoundError(f"Rubric file not found: {rubric_path}")
    raw: dict[str, Any] = yaml.safe_load(rubric_path.read_text(encoding="utf-8")) or {}
    return Rubric.model_validate(raw)


def _format_criteria(rubric: Rubric) -> str:
    if not rubric.criteria:
        return "Evaluate overall quality strictly on the specified scale."
    lines = [f"- {c.name} (weight={c.weight:.2f}): {c.description}" for c in rubric.criteria]
    return "\n".join(lines)


def render_pointwise_prompt(rubric: Rubric, sample: PointwiseSample) -> tuple[str, str]:
    """Render (system_prompt, user_prompt) for a pointwise evaluation sample."""
    user_prompt = rubric.user_prompt_template.format(
        criteria=_format_criteria(rubric),
        scale_min=rubric.scale_min,
        scale_max=rubric.scale_max,
        prompt=sample.prompt,
        context=sample.context or "(none)",
        response=sample.response,
    )
    return rubric.system_prompt, user_prompt


def render_pairwise_prompt(
    rubric: Rubric,
    sample: PairwiseSample,
    swap: bool = False,
) -> tuple[str, str]:
    """Render (system_prompt, user_prompt) for a pairwise sample, optionally swapping A and B."""
    first = sample.response_b if swap else sample.response_a
    second = sample.response_a if swap else sample.response_b
    user_prompt = rubric.user_prompt_template.format(
        criteria=_format_criteria(rubric),
        prompt=sample.prompt,
        context=sample.context or "(none)",
        response_a=first,
        response_b=second,
    )
    return rubric.system_prompt, user_prompt
