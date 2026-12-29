"""Live runs judge several samples at once and can be continued after an interruption."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from llm_judge_eval.config import EvalConfig, load_config
from llm_judge_eval.pipeline import run_evaluation
from llm_judge_eval.progress import UnfinishedRunError
from llm_judge_eval.providers import JudgeCompletion, MockJudgeProvider, ProviderError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

pytestmark = pytest.mark.integration


class CountingJudge:
    """The offline judge, counting calls and optionally breaking after some of them."""

    name = "counting"
    model = "m"

    def __init__(self, cfg: EvalConfig, *, break_after: int | None = None, delay: float = 0.0):
        self._judge = MockJudgeProvider(cfg.provider)
        self._break_after = break_after
        self._delay = delay
        self._lock = threading.Lock()
        self.calls = self.running = self.most_running = 0

    def complete(
        self, system_prompt: str, user_prompt: str, *, metadata: dict[str, Any] | None = None
    ) -> JudgeCompletion:
        with self._lock:
            self.calls += 1
            broken = self._break_after is not None and self.calls > self._break_after
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        time.sleep(self._delay)
        with self._lock:
            self.running -= 1
        if broken:
            raise ProviderError("connection lost")
        return self._judge.complete(system_prompt, user_prompt, metadata=metadata)


def _config() -> EvalConfig:
    cfg = load_config(FIXTURES / "configs/pairwise.yaml")
    cfg.max_parse_errors = 0
    return cfg


def _comparable(report: Any) -> dict[str, Any]:
    dumped: dict[str, Any] = report.model_dump(exclude={"generated_at"})
    return dumped


def test_parallel_run_gives_the_same_report_in_the_same_order() -> None:
    cfg = _config()
    one_by_one = run_evaluation(cfg, provider=CountingJudge(cfg), base_dir=FIXTURES)
    cfg.provider.max_concurrency = 8
    judge = CountingJudge(cfg, delay=0.005)
    parallel = run_evaluation(cfg, provider=judge, base_dir=FIXTURES)
    assert 2 <= judge.most_running <= 8
    assert _comparable(parallel) == _comparable(one_by_one)


@pytest.mark.parametrize("workers", [1, 4])
def test_interrupted_run_continues_without_paying_twice(tmp_path: Path, workers: int) -> None:
    cfg = _config()
    cfg.provider.max_concurrency = workers
    path = tmp_path / "progress.jsonl"
    broken = CountingJudge(cfg, break_after=40, delay=0.001)
    with pytest.raises(ProviderError, match="connection lost"):
        run_evaluation(cfg, provider=broken, base_dir=FIXTURES, progress_path=path)
    assert broken.calls < 80  # waiting samples were cancelled; 80 would be the whole dataset
    saved = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)
    assert saved >= 20 - workers

    with pytest.raises(UnfinishedRunError, match="--resume"):
        run_evaluation(cfg, provider=CountingJudge(cfg), base_dir=FIXTURES, progress_path=path)

    with path.open("a", encoding="utf-8") as file:
        file.write('{"key": "cut off by a cra')
    rest = CountingJudge(cfg)
    report = run_evaluation(cfg, provider=rest, base_dir=FIXTURES, progress_path=path, resume=True)
    assert rest.calls == 2 * (40 - saved)  # two orders for every sample still missing
    whole = run_evaluation(cfg, provider=CountingJudge(cfg), base_dir=FIXTURES)
    assert _comparable(report) == _comparable(whole)
    assert not path.exists()


def test_saved_judgments_are_not_reused_after_a_change(tmp_path: Path) -> None:
    cfg = _config()
    path = tmp_path / "progress.jsonl"
    with pytest.raises(ProviderError):
        run_evaluation(
            cfg,
            provider=CountingJudge(cfg, break_after=40),
            base_dir=FIXTURES,
            progress_path=path,
        )
    cfg.provider.model = "another-model"
    judge = CountingJudge(cfg)
    run_evaluation(cfg, provider=judge, base_dir=FIXTURES, progress_path=path, resume=True)
    assert judge.calls == 80
