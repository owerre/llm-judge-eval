# Calibrated LLM-as-a-Judge & CI Evaluation Harness

[![CI](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml)
[![LLM Judge CI Evaluation Gate](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Python framework for **LLM-as-a-Judge evaluation**, **strict out-of-fold score calibration against human ground truth**, **position/verbosity/consistency bias diagnostics**, and **automated CI/CD regression gating**.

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

# Run the pointwise and pairwise CI gates against the committed baselines
make ci-gate
```

---

## Why This Exists

LLM-as-a-Judge scales evaluation of open-ended outputs, yet raw judge scores can fail in four ways:

1. **Miscalibrated confidence:** A judge can report a pass probability of `0.95` on answers that humans pass far less often, making threshold-based alerting and routing unreliable.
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
        BASE["Baseline Reports\n(baselines/*.json)"]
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
├── baselines/               # Versioned pointwise & pairwise baseline reports for CI
├── configs/                 # Pointwise, pairwise, and CI gate YAML configs
├── datasets/                # Synthetic labelled pointwise (60) & pairwise (40) JSONL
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

- **Platt Scaling (`platt`):** Fits logistic regression on judge log-odds $\text{logit}(p) = \log\frac{p}{1-p}$ with scikit-learn's default L2 regularization to correct both slope (over/under-confidence) and intercept (systematic leniency/harshness). Recommended default for small-to-medium human annotation sets ($n = 50\text{–}300$).
- **Temperature Scaling (`temperature`):** Single-parameter scaling $\sigma(\text{logit}(p) / T)$ minimizing negative log-likelihood. Lowest variance when sample size is small and judge rankings are already centered.
- **Isotonic Regression (`isotonic`):** Non-parametric monotonic mapping for non-sigmoidal miscalibration when larger human label sets ($n \ge 300$) are available.

### Metrics & Hypothesis Tests
- **Classification & Inter-Rater Agreement:** Accuracy, Precision, Recall, F1, unweighted **Cohen's $\kappa$**, and **Quadratic Weighted $\kappa$** (ordinal 1–5 agreement).
- **Rank Correlation:** **Spearman's $\rho$** and $p$-value between continuous judge scores and human ordinal ratings.
- **Probabilistic Calibration:** **Brier Score** $\frac{1}{N}\sum (p_i - y_i)^2$ and **Expected Calibration Error (ECE)** across equal-width probability bins.
- **Uncertainty & Regression Testing:** Percentile **Bootstrap 95% Confidence Intervals**, **Exact Two-Sided McNemar's Test** on paired binary decisions, and **Paired Sign-Flip Permutation Tests** on Brier errors.
- **What blocks a merge:** An accuracy or kappa drop beyond its limit fails when McNemar's test confirms a significant change for the worse; an ECE rise uses the permutation test. If the matching test cannot run, the drop fails. The absolute limits (`MIN_ACCURACY`, `MAX_ECE`, ...) always apply.
- **Comparable runs only:** The gate compares a hash of the full dataset (text and labels) with the baseline and refuses to compare different data.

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
| **Lexical `MockJudgeProvider` for CI** | Scores word overlap between the context and the response, never sees the labels, and costs nothing. It is not a language model and cannot follow a rubric, so the offline gate refuses any rubric change instead of guessing its effect. Test a new rubric with a live judge, then run `make update-baselines`. |
| **Version-controlled YAML rubrics** | Keeps prompt templates, scoring scales, and criterion weights auditable in Git diffs alongside code and baselines. |
| **Partial Spearman verbosity diagnostic** | Controlling for `human_score` via rank residuals keeps the false-positive rate near the nominal $\alpha = 0.05$ even when response length correlates with ground-truth quality. |

---

## Practical Usage & Sample Output

### CLI Commands
```bash
# Pairwise evaluation with AB/BA position-swap bias audit
.venv/bin/llm-judge-eval ci-gate \
  --config configs/pairwise_eval.yaml \
  --baseline baselines/pairwise_baseline_report.json \
  --output-dir artifacts/pairwise

# Compare two saved reports with McNemar & permutation significance tests
.venv/bin/llm-judge-eval compare \
  --baseline baselines/baseline_report.json \
  --candidate artifacts/demo/report.json

# Validate and inspect a versioned rubric
.venv/bin/llm-judge-eval inspect-rubric rubrics/pointwise_faithfulness_v1.yaml
```

### Live OpenAI-Compatible Endpoints
Copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and point the `provider` section of your config at the endpoint:

```yaml
provider:
  TYPE: openai_compat
  BASE_URL: https://api.openai.com/v1
  MODEL: your-model-name
```

Settings are written in capitals under lowercase section names; lowercase settings also work, and unknown or repeated settings are rejected. Create a separate baseline for each judge model. Credentials are read strictly from environment variables and are never written to configs or artifacts.

### Sample Evaluation Report (Actual Offline Harness Run)
Results of `make ci-gate` on the bundled 60-sample synthetic pointwise dataset with the offline `mock-judge-v1` and 5-fold out-of-fold Platt calibration. Token counts, latency, and cost are **simulated**. These numbers show that the harness works; they say nothing about the quality of a real LLM judge.

```text
Mode: pointwise | Provider: mock (mock-judge-v1) | Rubric: pointwise-faithfulness (v1.0.0)
Samples: 60 (parse errors: 0) | Simulated Telemetry: 39,846 tokens | 2,636.8 ms | $0.1275 est. USD
CI Quality Gate: PASS — All 11 quality and regression gates passed.
```

| Metric | Value | 95% Bootstrap CI |
| :--- | ---: | :--- |
| Accuracy | 0.9000 | [0.8167, 0.9667] |
| Precision / Recall / F1 | 0.9375 / 0.8824 / 0.9091 | — |
| Cohen's Kappa | 0.7982 | [0.6373, 0.9330] |
| Quadratic Weighted Kappa | 0.5967 | — |
| Spearman Rho | 0.7365 | — |
| Brier Score (Raw -> Calibrated, 5-fold CV) | 0.1395 -> **0.0773** | — |
| ECE (Raw -> Calibrated, 5-fold CV) | 0.2067 -> **0.0515** | — |
| Accuracy (Raw -> Calibrated, 5-fold CV) | 0.8500 -> **0.9000** | — |
| Verbosity Partial Spearman (ctrl. human score) | +0.4268 (p=0.0007) | — |
| Multi-Trial Exact Match (2 trials) | 0.9167 | — |

What this run shows:
1. **Calibration corrected a harsh judge:** The raw judge passed too few answers (fitted Platt `slope=1.2646, intercept=3.0071`). Its raw ECE of `0.2067` would fail the `0.15` limit; the out-of-fold calibrated ECE is `0.0515`.
2. **The audit found a real length bias:** At the same human score, this judge gives longer answers higher scores. Part of that is configured (`MOCK_VERBOSITY_BIAS`), and part comes from rewarding word overlap, which longer answers reach more easily.
3. **Failures are caught:** `tests/unit/test_adversarial_and_fixes.py` replaces every response with `"xxxx"` and rewrites both rubrics in several ways. The gate rejects every case.

---

## CI/CD Integration (GitHub Actions)

Two workflows run automatically on every push and pull request:

1. **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Enforces Ruff linting, strict `mypy` type checking, and the full Pytest unit/integration/E2E suite with coverage.
2. **[`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml):** Runs both the pointwise regression gate and the pairwise position-bias gate against their committed baselines, publishes the Markdown report directly to `$GITHUB_STEP_SUMMARY`, uploads JSON/Markdown artifacts, and fails the build (exit code `1`) on any threshold breach or regression.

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

- **No live-model results yet:** Everything reported here uses the offline judge. A run with a real model on a public human-labelled dataset is the most useful next step.
- **Small samples hide small regressions:** McNemar's test needs at least six changed verdicts, all in the same direction, to reach `p < 0.05`. With 60 samples, that is a 10-point accuracy drop; smaller drops pass unless they cross an absolute limit. Set `REQUIRE_SIGNIFICANT_REGRESSION: false` to block on any drop beyond the limit.
- **Easy pairwise set:** The offline judge gets all 40 synthetic pairs right with no position flips, so that set checks the plumbing rather than judge quality.
- **Synthetic offline datasets:** The bundled JSONL datasets (including their labels) are synthetic engineering QA sets designed for deterministic offline validation and CI demonstrations—production deployments should plug in domain-specific, multi-annotator human golden sets.
- **Synchronous execution:** Requests currently run sequentially behind a thread-safe token-bucket rate limiter for deterministic ordering and straightforward debugging; adding bounded `asyncio` concurrency (`httpx.AsyncClient` + semaphore) is a natural next step for 1,000+ sample suites.
- **Multi-annotator ground truth:** Computing Fleiss' $\kappa$ / Krippendorff's $\alpha$ across multiple human labelers before fitting calibration would establish an explicit human-agreement ceiling.
- **Slice-level gating:** Extending `GateThresholds` to enforce per-category minimum accuracy/kappa would prevent regressions on critical slices from being masked by aggregate gains.

---

## License

MIT — see [LICENSE](LICENSE).
