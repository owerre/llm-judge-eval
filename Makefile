.PHONY: install lint format typecheck test test-cov eval-demo ci-gate update-baselines check clean

VENV := .venv/bin

install:
	uv sync --locked --extra dev

lint:
	$(VENV)/ruff check src tests

format:
	$(VENV)/ruff format src tests

typecheck:
	$(VENV)/mypy src

test:
	$(VENV)/pytest

test-cov:
	$(VENV)/pytest --cov=llm_judge_eval --cov-report=term-missing

eval-demo:
	$(VENV)/llm-judge-eval evaluate --config configs/default_eval.yaml --output-dir artifacts/demo

ci-gate:
	$(VENV)/llm-judge-eval ci-gate --config configs/ci_gate.yaml --baseline baselines/baseline_report.json --output-dir artifacts/ci
	$(VENV)/llm-judge-eval ci-gate --config configs/pairwise_eval.yaml --baseline baselines/pairwise_baseline_report.json --output-dir artifacts/ci-pairwise

# Only after reviewing a deliberate change to the data, rubric, or judge.
update-baselines:
	$(VENV)/llm-judge-eval evaluate --config configs/ci_gate.yaml --output-dir artifacts/baseline
	$(VENV)/llm-judge-eval evaluate --config configs/pairwise_eval.yaml --output-dir artifacts/baseline-pairwise
	cp artifacts/baseline/report.json baselines/baseline_report.json
	cp artifacts/baseline-pairwise/report.json baselines/pairwise_baseline_report.json

check: lint typecheck test

clean:
	rm -rf artifacts .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info
