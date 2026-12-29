.PHONY: install lint format typecheck test test-cov eval-demo ci-gate clean

VENV := .venv/bin

install:
	uv venv .venv
	uv pip install --python $(VENV)/python -e ".[dev]"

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

check: lint typecheck test

clean:
	rm -rf artifacts .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info
