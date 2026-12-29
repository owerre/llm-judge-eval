"""Saves finished judgments during a run, so an interrupted run does not pay for them again."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from llm_judge_eval.schemas import (
    PairwiseJudgment,
    PairwiseSample,
    PointwiseJudgment,
    PointwiseSample,
)


class UnfinishedRunError(RuntimeError):
    """Raised when an earlier run left judgments that a new run would overwrite."""


class ProgressFile[
    SampleT: PointwiseSample | PairwiseSample,
    JudgmentT: PointwiseJudgment | PairwiseJudgment,
]:
    """An append-only file with one line per judged sample.

    Each line is stored under a hash of the judge settings and the whole sample, labels included.
    A judgment is therefore never reused after the model, rubric, text, or label changed.
    """

    def __init__(
        self, path: Path, judgment_type: type[JudgmentT], *, settings: str, resume: bool
    ) -> None:
        self._path = path
        self._settings = settings
        self._saved: dict[str, JudgmentT] = {}
        if path.exists():
            if not resume:
                raise UnfinishedRunError(
                    f"An unfinished run was found in {path}. Add --resume to continue it, "
                    "or delete the file to start again."
                )
            self._saved = self._load(judgment_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Starting on a new line keeps a line that was cut off by a crash from spoiling the next.
        self._file = path.open("a", encoding="utf-8")
        self._file.write("\n")

    def get(self, sample: SampleT) -> JudgmentT | None:
        """Return the saved judgment for a sample, if there is one."""
        return self._saved.get(self._key(sample))

    def save(self, sample: SampleT, judgment: JudgmentT) -> None:
        """Write one judgment to disk now."""
        row = {"key": self._key(sample), "judgment": judgment.model_dump(mode="json")}
        self._file.write(json.dumps(row) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Keep the file, so that the run can be resumed."""
        self._file.close()

    def finish(self) -> None:
        """Remove the file once the report is complete."""
        self._file.close()
        self._path.unlink(missing_ok=True)

    def _key(self, sample: SampleT) -> str:
        text = f"{self._settings}\n{sample.model_dump_json()}"
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _load(self, judgment_type: type[JudgmentT]) -> dict[str, JudgmentT]:
        saved: dict[str, JudgmentT] = {}
        with self._path.open(encoding="utf-8") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                    saved[row["key"]] = cast(
                        JudgmentT, judgment_type.model_validate(row["judgment"])
                    )
                except (ValueError, KeyError, TypeError, ValidationError):
                    continue  # a line cut off by a crash: that sample is judged again
        return saved
