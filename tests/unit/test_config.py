"""Config files use capitals for settings; letter case must never change or hide a value."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from llm_judge_eval.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "path", sorted((REPO_ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem
)
def test_shipped_configs_use_capitals_and_match_their_lowercase_form(
    path: Path, tmp_path: Path
) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in raw.items():
        assert key == (key.lower() if isinstance(value, dict) else key.upper())
        if isinstance(value, dict):
            assert all(setting == setting.upper() for setting in value)

    lowered = {
        k.lower(): {n.lower(): v for n, v in value.items()} if isinstance(value, dict) else value
        for k, value in raw.items()
    }
    lower_path = tmp_path / "lower.yaml"
    lower_path.write_text(yaml.safe_dump(lowered), encoding="utf-8")
    assert load_config(lower_path) == load_config(path)


def test_same_setting_in_two_cases_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "twice.yaml"
    path.write_text("gates:\n  MIN_ACCURACY: 0.9\n  min_accuracy: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"gates\.min_accuracy"):
        load_config(path)


def test_misspelled_capital_setting_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "typo.yaml"
    path.write_text("gates:\n  MIN_ACURACY: 0.9\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)
