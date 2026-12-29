"""Saved verdicts are replayed exactly, and refused when they no longer apply."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from llm_judge_eval.config import EvalConfig, ProviderConfig
from llm_judge_eval.providers import ProviderError, build_provider

pytestmark = pytest.mark.unit

ROW = {"sample_id": "s1", "content_hash": "abc", "reply": {"winner": "A"}}


def _provider(root: Path, *rows: dict[str, Any]) -> Any:
    (root / "v.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    config = ProviderConfig(type="recorded", model="gpt-4", verdicts_path="v.jsonl")
    return build_provider(config, root)


def test_replays_the_saved_reply_at_no_cost(tmp_path: Path) -> None:
    provider = _provider(tmp_path, ROW)
    reply = provider.complete("", "", metadata={"sample_id": "s1", "content_hash": "abc"})
    assert json.loads(reply.content) == {"winner": "A"}
    assert reply.usage.total_tokens == 0
    assert (provider.name, provider.model) == ("recorded", "gpt-4")


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"sample_id": "other", "content_hash": "abc"}, "No recorded verdict"),
        ({"sample_id": "s1", "content_hash": "new"}, "changed after its verdict"),
    ],
)
def test_missing_or_outdated_verdict_is_an_error(
    tmp_path: Path, metadata: dict[str, str], message: str
) -> None:
    with pytest.raises(ProviderError, match=message) as error:
        _provider(tmp_path, ROW).complete("", "", metadata=metadata)
    assert error.value.retryable is False


def test_bad_verdict_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate verdict for 's1' at line 2"):
        _provider(tmp_path, ROW, ROW)
    with pytest.raises(ValueError, match="Invalid verdict at line 1"):
        _provider(tmp_path, {"sample_id": "s1"})
    with pytest.raises(FileNotFoundError):
        build_provider(ProviderConfig(type="recorded", verdicts_path="none.jsonl"), tmp_path)


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "pairwise", "check_position_swap": True},
        {"mode": "pointwise", "consistency_trials": 2},
    ],
)
def test_one_saved_verdict_cannot_pose_as_two(settings: dict[str, Any]) -> None:
    provider = {"type": "recorded", "verdicts_path": "v.jsonl"}
    with pytest.raises(ValidationError, match="with recorded verdicts"):
        EvalConfig.model_validate({**settings, "provider": provider})
