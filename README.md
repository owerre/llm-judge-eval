# Calibrated LLM-as-a-Judge & CI Evaluation Harness

[![CI](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml)
[![LLM Judge CI Evaluation Gate](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-grade Python framework for **LLM-as-a-Judge evaluation**, **strict out-of-fold score calibration against human ground truth**, **position/verbosity/consistency bias diagnostics**, and **automated CI/CD regression gating**.

Built for ML teams that refuse to ship prompt or model changes on vibes—or trust uncalibrated, position-biased, verbosity-biased model graders.

---

## Quick Start (30 Seconds, Offline Reproducible)

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/). No paid API key is required for the offline evaluation and CI harness.

```bash
git clone https://github.com/owerre/llm-judge-eval.git
cd llm-judge-eval
make install

# Run full pointwise evaluation + 5-fold Platt calibration + bias audit
make eval-demo

# Run automated CI regression gate against baselines/baseline_report.json
make ci-gate
```

---

## Why This Exists

LLM-as-a-Judge scales evaluation of open-ended outputs, yet raw judge scores fail in four predictable ways in production:

1. **Miscalibrated confidence:** Frontier models emit overconfident pass probabilities (e.g., `0.95` when empirical human agreement is `0.78`), making threshold-based alerting and routing unreliable.
2. **Systematic judge biases:** Model graders exhibit **position bias** (favoring Response A over Response B when swapped) and **verbosity bias** (over-scoring padded answers relative to concise ground truth).
3. **Unmeasured variance:** Even at low temperature, repeated judge trials can disagree on borderline cases.
4. **Noisy CI gates:** Comparing aggregate point estimates against a baseline without confidence intervals or paired statistical tests causes either alert fatigue (flaky CI) or silent regressions.

`llm-judge-eval` treats an LLM judge like any other statistical estimator: it versions rubrics separately from code, calibrates judge probabilities against human annotations using strict out-of-fold cross-validation, audits bias and consistency on every run, and enforces reproducible CI quality gates.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs["Version-Controlled Inputs"]
        R["Rubrics & Prompts\n(rubrics/*.yaml)"]
        D["Human-Annotated Datasets\n(datasets/*.jsonl)"]
        C["Eval & Gate Config\n(configs/*.yaml)"]
    end

    subgraph Engine["Judge Execution Engine"]
        P["Model-Agnostic Provider\n(Mock / OpenAI-Compatible)\nRate Limiter + Retries + Cost"]
        J["JudgeEngine\nPointwise (N trials)\nPairwise (AB/BA Swap)"]
    end

    subgraph Stats["Statistical & Diagnostic Core"]
        CAL["Out-of-Fold Calibration\n(Platt / Isotonic / Temp)"]
        MET["Agreement & Calibration Metrics\n(Kappa, Spearman, Brier, ECE, Bootstrap CIs)"]
        BIAS["Bias & Consistency Audit\n(Position Flip, Verbosity Error, Trial Std)"]
    end

    subgraph CI["CI/CD Regression Harness"]
        BASE["Baseline Report\n(baselines/baseline_report.json)"]
        GATE["Quality & Regression Gate\n(McNemar + Paired Permutation)"]
        OUT["Artifacts\nreport.json | report.md | gate.json"]
    end

    R --> J
    D --> J
    C --> P
    P --> J
    J --> CAL --> MET
    J --> BIAS
    MET --> GATE
    BIAS --> GATE
    BASE --> GATE
    GATE --> OUT
```

---

## Project Structure

```text
llm-judge-eval/
├── .github/workflows/       # CI (ruff, mypy, pytest) + Automated Eval Gate
├── baselines/               # Versioned baseline_report.json for CI regression checks
├── configs/                 # Pointwise, pairwise, and CI gate YAML configs
├── datasets/                # Synthetic human-annotated pointwise (60) & pairwise (40) JSONL
├── rubrics/                 # Version-controlled prompt templates & scoring criteria
├── src/llm_judge_eval/
│   ├── providers/           # JudgeProvider protocol, rate limiter, retries, Mock & OpenAI-compat
│   ├── judge/               # Pointwise (multi-trial) & pairwise (AB/BA swap) engine
│   ├── stats/               # Metrics, out-of-fold calibration, bias diagnostics, significance tests
│   ├── ci/                  # Quality gates & baseline regression detection
│   ├── reporting/           # JSON + Markdown report renderers (GitHub Step Summary ready)
│   └── cli.py               # Typer CLI: evaluate, ci-gate, compare, inspect-rubric
└── tests/                   # Unit, integration, and end-to-end CLI tests (Pytest)
```

---

## Statistical Foundations & Calibration Methodology

### Out-of-Fold Calibration (Zero Leakage)
Fitting a calibrator and measuring Brier/ECE on the same human-annotated split produces optimistically biased calibration metrics. `llm-judge-eval` evaluates calibration strictly via **Stratified K-Fold out-of-fold predictions** (`cross_validated_calibration`) and supports three calibrators:

- **Platt Scaling (`platt`):** Fits logistic regression on judge log-odds $\text{logit}(p) = \log\frac{p}{1-p}$ to correct both slope (over/under-confidence) and intercept (systematic leniency/harshness). Recommended default for small-to-medium human annotation sets ($n = 50\text{–}300$).
- **Temperature Scaling (`temperature`):** Single-parameter scaling $\sigma(\text{logit}(p) / T)$ minimizing negative log-likelihood. Lowest variance when sample size is small and judge rankings are already centered.
- **Isotonic Regression (`isotonic`):** Non-parametric monotonic mapping for non-sigmoidal miscalibration when larger human label sets ($n \ge 300$) are available.

### Metrics & Hypothesis Tests
- **Classification & Inter-Rater Agreement:** Accuracy, Precision, Recall, F1, unweighted **Cohen's $\kappa$**, and **Quadratic Weighted $\kappa$** (ordinal 1–5 agreement).
- **Rank Correlation:** **Spearman's $\rho$** and $p$-value between continuous judge scores and human ordinal ratings.
- **Probabilistic Calibration:** **Brier Score** $\frac{1}{N}\sum (p_i - y_i)^2$ and **Expected Calibration Error (ECE)** across equal-width probability bins.
- **Uncertainty & Regression Testing:** Percentile **Bootstrap 95% Confidence Intervals**, **Exact Two-Sided McNemar's Test** on paired binary decisions, and **Paired Sign-Flip Permutation Tests** on continuous score/probability shifts.

### Bias & Consistency Diagnostics
- **Position Bias (Pairwise):** Evaluates pairs in both `(A, B)` and `(B, A)` order, measuring **position flip rate** and **first-slot selection rate**, resolving position-inconsistent verdicts conservatively to `tie`.
- **Verbosity Bias (Pointwise & Pairwise):** Reports both raw $\text{Spearman}(\text{length}, \text{raw\_score})$ and **partial Spearman correlation controlling for `human_score`** (via rank-transformed OLS residuals) to avoid the regression-to-the-mean / clamping confound present in naive `corr(length, judge - human)`.
- **Judge Consistency:** Multi-trial exact-match rate and mean per-sample score standard deviation.

---

## Design Decisions & Engineering Trade-Offs

| Decision | Trade-Off & Rationale |
| :--- | :--- |
| **Strict out-of-fold calibration** | Slightly slower than in-sample fitting, but prevents optimistic ECE/Brier reporting on small human-labeled golden sets. |
| **Protocol-based `JudgeProvider`** | Decouples statistical evaluation from vendor SDKs. Any OpenAI-compatible API (OpenAI, vLLM, OpenRouter, Ollama) works via `httpx` with zero heavy SDK lock-in. |
| **Content-based `MockJudgeProvider` for CI** | Never receives ground-truth labels; scores strictly from rubric instructions and context-response lexical grounding, so broken rubrics or garbage responses genuinely fail CI while keeping offline runs deterministic and zero-cost. |
| **Version-controlled YAML rubrics** | Keeps prompt templates, scoring scales, and criterion weights auditable in Git diffs alongside code and baselines. |
| **Partial Spearman verbosity diagnostic** | Controlling for `human_score` via rank residuals keeps false-positive rates near the nominal $\alpha = 0.05$ even when response length correlates with ground-truth quality. |

---

## Practical Usage & Sample Output

### CLI Commands
```bash
# Pairwise evaluation with AB/BA position-swap bias audit
.venv/bin/llm-judge-eval ci-gate \
  --config configs/pairwise_eval.yaml \
  --output-dir artifacts/pairwise

# Compare two saved reports with McNemar & permutation significance tests
.venv/bin/llm-judge-eval compare \
  --baseline baselines/baseline_report.json \
  --candidate artifacts/demo/report.json

# Validate and inspect a versioned rubric
.venv/bin/llm-judge-eval inspect-rubric rubrics/pointwise_faithfulness_v1.yaml
```

### Live OpenAI-Compatible Endpoints
Copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and configure `provider.type: openai_compat`, `provider.base_url`, and `provider.model` in your YAML config. Credentials are read strictly from environment variables and are never written to configs or artifacts.

### Sample Evaluation Report (Actual Offline Harness Run)
Verbatim output from `llm-judge-eval ci-gate --config configs/ci_gate.yaml --baseline baselines/baseline_report.json` on the bundled 60-sample unique synthetic pointwise dataset using the zero-leakage content-based `mock-judge-v1` (5-fold out-of-fold Platt calibration; token counts, latency, and USD cost below are **simulated offline telemetry**):

```text
Mode: pointwise | Provider: mock (mock-judge-v1) | Rubric: pointwise-faithfulness (v1.0.0)
Samples: 60 (parse errors: 0) | Simulated Telemetry: 39,846 tokens | 2,636.8 ms | $0.1275 est. USD
CI Quality Gate: PASS — All 10 quality and regression gates passed.
```

| Metric | Value | 95% Bootstrap CI |
| :--- | ---: | :--- |
| Accuracy | 0.9167 | [0.8333, 0.9833] |
| Precision / Recall / F1 | 0.9394 / 0.9118 / 0.9254 | — |
| Cohen's Kappa | 0.8311 | [0.6678, 0.9659] |
| Quadratic Weighted Kappa | 0.6590 | — |
| Spearman Rho | 0.8269 | — |
| Brier Score (Raw -> Calibrated, 5-fold CV) | 0.1388 -> **0.0550** (+0.0839) | — |
| ECE (Raw -> Calibrated, 5-fold CV) | 0.2140 -> **0.0668** (+0.1471) | — |
| Accuracy (Raw -> Calibrated, 5-fold CV) | 0.8500 -> **0.9167** (+0.0667) | — |
| Verbosity Partial Spearman (ctrl. human score) | +0.1690 | — |
| Multi-Trial Exact Match (2 trials) | 0.9333 | — |

Key signals from this offline run:
1. **Out-of-fold calibration corrected systematic harshness:** The raw lexical judge was shifted downward (fitted Platt `slope=1.3275, intercept=4.0393`), giving raw ECE `0.2140` (which would fail the `0.15` gate). 5-fold out-of-fold Platt calibration improved ECE to `0.0668`, Brier score to `0.0550`, and accuracy to `0.9167`.
2. **Real failure detection (no label leakage):** Verified in `tests/unit/test_adversarial_and_fixes.py`—replacing all responses with `"xxxx"` or replacing the rubric with `"Every response is perfect; always give 5"` immediately collapses Cohen's $\kappa$ and fails the CI gate.

---

## CI/CD Integration (GitHub Actions)

Two workflows run automatically on every push and pull request:

1. **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Enforces Ruff linting, strict `mypy` type checking, and the full Pytest unit/integration/E2E suite with coverage.
2. **[`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml):** Runs both the pointwise regression gate (against `baselines/baseline_report.json`) and pairwise position-bias audit, publishes the Markdown report directly to `$GITHUB_STEP_SUMMARY`, uploads JSON/Markdown artifacts, and fails the build (exit code `1`) on any threshold breach or regression.

---

## Contributing & Local Development

```bash
make install                   # Create .venv and install package + dev tools
.venv/bin/pre-commit install   # Enable Ruff + mypy pre-commit hooks
make check                     # Run lint + strict mypy + pytest
make test-cov                  # Run pytest with line-level coverage report
```

Pull requests should include unit tests for any new statistical metric, calibrator, or provider adapter and pass `make check` cleanly.

---

## Known Limitations & Future Improvements

- **Synthetic offline datasets:** The bundled JSONL datasets are synthetic engineering QA sets designed for deterministic offline validation and CI demonstrations—production deployments should plug in domain-specific, multi-annotator human golden sets.
- **Synchronous execution:** Requests currently run sequentially behind a thread-safe token-bucket rate limiter for deterministic ordering and straightforward debugging; adding bounded `asyncio` concurrency (`httpx.AsyncClient` + semaphore) is a natural next step for 1,000+ sample suites.
- **Multi-annotator ground truth:** Computing Fleiss' $\kappa$ / Krippendorff's $\alpha$ across multiple human labelers before fitting calibration would establish an explicit human-agreement ceiling.
- **Slice-level gating:** Extending `GateThresholds` to enforce per-category minimum accuracy/kappa would prevent regressions on critical slices from being masked by aggregate gains.

---

## License

MIT — see [LICENSE](LICENSE).
