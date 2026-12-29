"""Strict JSONL dataset loaders for human-annotated pointwise and pairwise ground truth."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from llm_judge_eval.schemas import PairwiseSample, PointwiseSample


def _load_jsonl[SampleT: (PointwiseSample, PairwiseSample)](
    path: str | Path, sample_type: type[SampleT]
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
    return list(samples.values())


def load_pointwise_dataset(path: str | Path) -> list[PointwiseSample]:
    """Load and validate a pointwise JSONL dataset."""
    return _load_jsonl(path, PointwiseSample)


def load_pairwise_dataset(path: str | Path) -> list[PairwiseSample]:
    """Load and validate a pairwise JSONL dataset."""
    return _load_jsonl(path, PairwiseSample)
