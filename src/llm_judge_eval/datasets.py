"""Strict JSONL dataset loaders for human-annotated pointwise and pairwise ground truth."""

from __future__ import annotations

import json
from pathlib import Path

from llm_judge_eval.schemas import PairwiseSample, PointwiseSample


def load_pointwise_dataset(path: str | Path) -> list[PointwiseSample]:
    """Load and validate a pointwise JSONL dataset."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Pointwise dataset not found: {dataset_path}")
    samples: list[PointwiseSample] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        sample = PointwiseSample.model_validate(payload)
        if sample.sample_id in seen:
            raise ValueError(
                f"Duplicate sample_id '{sample.sample_id}' at line {line_no} in {dataset_path}"
            )
        seen.add(sample.sample_id)
        samples.append(sample)
    if not samples:
        raise ValueError(f"Dataset {dataset_path} is empty")
    return samples


def load_pairwise_dataset(path: str | Path) -> list[PairwiseSample]:
    """Load and validate a pairwise JSONL dataset."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Pairwise dataset not found: {dataset_path}")
    samples: list[PairwiseSample] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        sample = PairwiseSample.model_validate(payload)
        if sample.sample_id in seen:
            raise ValueError(
                f"Duplicate sample_id '{sample.sample_id}' at line {line_no} in {dataset_path}"
            )
        seen.add(sample.sample_id)
        samples.append(sample)
    if not samples:
        raise ValueError(f"Dataset {dataset_path} is empty")
    return samples
