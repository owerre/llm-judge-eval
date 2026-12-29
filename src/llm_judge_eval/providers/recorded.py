"""Replays verdicts that a real judge gave earlier, so its results reproduce without an API key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from llm_judge_eval.config import ProviderConfig
from llm_judge_eval.providers.base import JudgeCompletion, ProviderError
from llm_judge_eval.schemas import UsageStats


class RecordedVerdict(BaseModel):
    """One saved reply, and a hash of the text it was given for."""

    sample_id: str
    content_hash: str
    reply: dict[str, Any]


class RecordedJudgeProvider:
    """Looks up the saved reply for a sample. It sends nothing and costs nothing.

    A sample without a verdict, or whose text changed since, is an error: an old verdict says
    nothing about new text. The rubric is not used either, so the gate treats this judge like the
    offline one and refuses to approve a changed rubric.
    """

    def __init__(self, config: ProviderConfig, root: Path) -> None:
        self._model = config.model
        self._verdicts = self._load(root / config.verdicts_path)

    @property
    def name(self) -> str:
        return "recorded"

    @property
    def model(self) -> str:
        return self._model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> JudgeCompletion:
        meta = metadata or {}
        sample_id = str(meta.get("sample_id"))
        verdict = self._verdicts.get(sample_id)
        if verdict is None:
            raise ProviderError(f"No recorded verdict for sample '{sample_id}'")
        if verdict.content_hash != meta.get("content_hash"):
            raise ProviderError(
                f"The text of sample '{sample_id}' changed after its verdict was recorded"
            )
        return JudgeCompletion(content=json.dumps(verdict.reply), usage=UsageStats())

    @staticmethod
    def _load(path: Path) -> dict[str, RecordedVerdict]:
        if not path.is_file():
            raise FileNotFoundError(f"Recorded verdicts not found: {path}")
        verdicts: dict[str, RecordedVerdict] = {}
        with path.open(encoding="utf-8") as lines:
            for line_no, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    verdict = RecordedVerdict.model_validate_json(line)
                except ValidationError as exc:
                    raise ValueError(f"Invalid verdict at line {line_no} in {path}: {exc}") from exc
                if verdict.sample_id in verdicts:
                    raise ValueError(
                        f"Duplicate verdict for '{verdict.sample_id}' at line {line_no} in {path}"
                    )
                verdicts[verdict.sample_id] = verdict
        return verdicts
