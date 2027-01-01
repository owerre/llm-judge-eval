.PHONY: install lint format typecheck test test-cov eval-demo compare-judges ci-gate blocked-demo update-baselines data notebook check clean

VENV := .venv/bin

install:
	uv sync --locked --extra dev

lint:
	$(VENV)/ruff check src tests scripts notebooks

format:
	$(VENV)/ruff format src tests scripts notebooks

typecheck:
	$(VENV)/mypy

test:
	$(VENV)/pytest

test-cov:
	$(VENV)/pytest --cov=llm_judge_eval --cov-report=term-missing

eval-demo:
	$(VENV)/llm-judge-eval evaluate --config configs/pairwise_gpt4.yaml --output-dir artifacts/pairwise
	$(VENV)/llm-judge-eval evaluate --config configs/pointwise_gpt4.yaml --output-dir artifacts/pointwise

# Puts GPT-4 and Claude Haiku 5.5 side by side, from their saved verdicts.
compare-judges:
	$(VENV)/llm-judge-eval compare-judges -c configs/pairwise_gpt4.yaml -c configs/pairwise_haiku_recorded.yaml
	$(VENV)/llm-judge-eval compare-judges -c configs/pointwise_gpt4.yaml -c configs/pointwise_haiku_recorded.yaml

ci-gate:
	$(VENV)/llm-judge-eval ci-gate --config configs/pairwise_gpt4.yaml --baseline baselines/pairwise_gpt4.json --output-dir artifacts/ci-pairwise
	$(VENV)/llm-judge-eval ci-gate --config configs/pointwise_gpt4.yaml --baseline baselines/pointwise_gpt4.json --output-dir artifacts/ci-pointwise

# Replaces GPT-4 with the rule "the longer answer wins". The gate is expected to block it.
blocked-demo:
	! $(VENV)/llm-judge-eval ci-gate --config configs/pairwise_longer_answer.yaml --baseline baselines/pairwise_gpt4.json --output-dir artifacts/blocked
	@echo "Blocked, as expected: this judge is worse than GPT-4."

# Only after reviewing a deliberate change to the data, rubric, or judge.
update-baselines: eval-demo
	cp artifacts/pairwise/report.json baselines/pairwise_gpt4.json
	cp artifacts/pointwise/report.json baselines/pointwise_gpt4.json

# Downloads MT-Bench from Hugging Face and rebuilds datasets/mt_bench/.
data:
	uv run --locked --with pandas --with pyarrow python scripts/build_mt_bench.py
	$(VENV)/python scripts/build_haiku_ratings.py

# Runs the notebook from top to bottom, and redraws docs/plots/. Needs no API key.
notebook:
	$(VENV)/jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb

check: lint typecheck test

clean:
	rm -rf artifacts .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info
