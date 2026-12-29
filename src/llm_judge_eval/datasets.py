"""Strict JSONL dataset loaders for human-annotated pointwise and pairwise ground truth."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from llm_judge_eval.schemas import PairwiseSample, PointwiseSample


def _load_jsonl[SampleT: (PointwiseSample, PairwiseSample)](
    path: str | Path, sample_type: type[SampleT], split: str | None
) -> list[SampleT]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    samples: dict[str, SampleT] = {}
    # Iterating the file splits on newlines only; str.splitlines() would also split inside text.
    with dataset_path.open(encoding="utf-8") as lines:
        for line_no, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                sample = sample_type.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid sample at line {line_no} in {dataset_path}: {exc}"
                ) from exc
            if sample.sample_id in samples:
                raise ValueError(
                    f"Duplicate sample_id '{sample.sample_id}' at line {line_no} in {dataset_path}"
                )
            samples[sample.sample_id] = sample
    if not samples:
        raise ValueError(f"Dataset {dataset_path} is empty")
    chosen = [s for s in samples.values() if split is None or s.split == split]
    if not chosen:
        raise ValueError(f"Dataset {dataset_path} has no samples in split '{split}'")
    return chosen


def load_pointwise_dataset(path: str | Path, split: str | None = None) -> list[PointwiseSample]:
    """Load and validate a pointwise JSONL dataset, or one split of it."""
    return _load_jsonl(path, PointwiseSample, split)


def load_pairwise_dataset(path: str | Path, split: str | None = None) -> list[PairwiseSample]:
    """Load and validate a pairwise JSONL dataset, or one split of it."""
    return _load_jsonl(path, PairwiseSample, split)
