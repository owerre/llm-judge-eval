# Calibrated LLM-as-a-Judge & CI Evaluation Harness

A production-grade, statistically rigorous Python framework for **LLM-as-a-Judge evaluation**, **out-of-fold score calibration against human ground truth**, **judge bias diagnostics**, and **automated CI/CD regression gating**.

Built for ML teams that refuse to ship prompt or model changes on vibes—or trust uncalibrated, position-biased, verbosity-biased model graders.

---

## 1. Problem Statement & Motivation

LLM-as-a-Judge is widely used to scale evaluation of open-ended LLM outputs, yet raw judge scores fail in predictable, measurable ways in production:

1. **Miscalibrated confidence:** Frontier models routinely emit overconfident pass probabilities (e.g., `0.95` when empirical human agreement is `0.78`), making threshold-based alerting and routing unreliable.
2. **Systematic judge biases:** Model graders exhibit **position bias** (favoring Response A over Response B when swapped) and **verbosity bias** (over-scoring padded, lengthy answers relative to concise ground truth).
3. **Unmeasured variance:** Even at low temperature, repeated judge trials can disagree on borderline cases.
4. **Noisy CI gates:** Comparing aggregate point estimates against a baseline without confidence intervals or paired statistical tests causes either alert fatigue (flaky CI) or silent regressions.

`llm-judge-eval` treats an LLM judge like any other statistical estimator: it versions rubrics separately from code, calibrates judge probabilities against human annotations using strict out-of-fold cross-validation, audits bias and consistency on every run, and enforces reproducible CI quality gates.

---

## 2. System Architecture & Evaluation Workflow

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

## 3. Statistical Foundations & Calibration Methodology

### Out-of-Fold Calibration (Zero Leakage)
Fitting a calibrator and measuring Brier/ECE on the same human-annotated split produces optimistically biased calibration metrics. `llm-judge-eval` evaluates calibration strictly via **Stratified K-Fold out-of-fold predictions** (`cross_validated_calibration`) and supports three calibrators:

- **Platt Scaling (`platt`):** Fits logistic regression on judge log-odds $\text{logit}(p) = \log\frac{p}{1-p}$ to correct both slope (over/under-confidence) and intercept (systematic leniency/harshness). Best default for small-to-medium human annotation sets ($n = 50\text{–}300$).
- **Temperature Scaling (`temperature`):** Single-parameter scaling $\sigma(\text{logit}(p) / T)$ minimizing negative log-likelihood. Lowest variance when sample size is small and judge rankings are already well-centered.
- **Isotonic Regression (`isotonic`):** Non-parametric monotonic mapping. Expressive for non-sigmoidal miscalibration when larger human label sets ($n \ge 300$) are available.

### Metrics Implemented
- **Classification & Inter-Rater Agreement:** Accuracy, Precision, Recall, F1, unweighted **Cohen's $\kappa$** (chance-adjusted binary/categorical agreement), and **Quadratic Weighted $\kappa$** (ordinal 1–5 agreement).
- **Rank Correlation:** **Spearman's $\rho$** and $p$-value between continuous judge scores and human ordinal ratings.
- **Probabilistic Calibration:** **Brier Score** $\frac{1}{N}\sum (p_i - y_i)^2$ and **Expected Calibration Error (ECE)** across equal-width probability bins.
- **Uncertainty & Regression Testing:** Percentile **Bootstrap 95% Confidence Intervals**, **Exact Two-Sided McNemar's Test** on paired binary decisions, and **Paired Sign-Flip Permutation Tests** on continuous score/probability shifts.

### Bias & Consistency Diagnostics
- **Position Bias (Pairwise):** Every pair is optionally evaluated in both `(A, B)` and `(B, A)` order. We measure the **position flip rate** and **first-slot selection rate**, and conservatively resolve position-inconsistent verdicts to `tie`.
- **Verbosity Bias (Pointwise):** Crucially, we report **both** $\text{Spearman}(\text{length}, \text{raw\_score})$ and **$\text{Spearman}(\text{length}, \text{judge\_score} - \text{human\_score})$**. Correlating length against *signed judge error* isolates true verbosity bias even when concise answers happen to be more accurate in a dataset.
- **Judge Consistency:** Multi-trial exact-match rate and mean per-sample score standard deviation across repeated runs.

---

## 4. Design Decisions & Engineering Trade-Offs

| Decision | Trade-Off & Rationale |
| :--- | :--- |
| **Strict out-of-fold calibration** | Slightly slower than in-sample fitting, but prevents optimistic ECE/Brier reporting on small human-labeled golden sets. |
| **Protocol-based `JudgeProvider`** | Decouples statistical evaluation from vendor SDKs. Any OpenAI-compatible API (OpenAI, vLLM, OpenRouter, Ollama) works via `httpx` with zero heavy SDK lock-in. |
| **Deterministic `MockJudgeProvider` for CI** | Enables 100% reproducible, zero-cost offline CI testing of calibration, bias detection, and regression gates while preserving identical pipeline code paths. |
| **Version-controlled YAML rubrics** | Keeps prompt templates, scoring scales, and criterion weights auditable in Git diffs alongside code and baselines. |
| **Signed-error verbosity diagnostic** | Naive `corr(length, score)` confounds verbosity bias with legitimately detailed answers; `corr(length, judge - human)` cleanly isolates judge bias. |

---

## 5. Installation & Quick Start

Requires **Python 3.12+**.

```bash
git clone https://github.com/owerre/llm-judge-eval.git
cd llm-judge-eval

# Create virtual environment and install with dev tools (using uv)
make install
```

### Run Local Evaluation & Calibration Demo (Offline, No API Key Required)
```bash
make eval-demo
```

### Run Automated CI Regression Gate Against Baseline
```bash
make ci-gate
```

### Run Pairwise Evaluation with AB/BA Position-Swap Audit
```bash
.venv/bin/llm-judge-eval ci-gate \
  --config configs/pairwise_eval.yaml \
  --output-dir artifacts/pairwise
```

### Inspect a Versioned Rubric
```bash
.venv/bin/llm-judge-eval inspect-rubric rubrics/pointwise_faithfulness_v1.yaml
```

### Running Against a Live OpenAI-Compatible Endpoint
Copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and set `provider.type: openai_compat`, `provider.base_url`, and `provider.model` in your YAML config. Credentials are read strictly from environment variables and are never stored in configs or reports.

---

## 6. Sample Evaluation Report (Actual Offline Harness Run)

The table below is verbatim output from running `llm-judge-eval ci-gate --config configs/ci_gate.yaml --baseline baselines/baseline_report.json` on the included 60-sample synthetic pointwise dataset (`mock-judge-v1`, 5-fold Platt calibration):

```text
Mode: pointwise | Provider: mock (mock-judge-v1) | Rubric: pointwise-faithfulness (v1.0.0)
Samples: 60 | Tokens: 40,502 | Latency: 2,636.8 ms | Est. Cost: $0.1301 USD
CI Quality Gate: PASS — All 8 quality and regression gates passed.
```

| Metric | Value | 95% Bootstrap CI |
| :--- | ---: | :--- |
| Accuracy | 0.8833 | [0.8000, 0.9500] |
| Precision / Recall / F1 | 0.9118 / 0.8857 / 0.8986 | — |
| Cohen's Kappa | 0.7614 | [0.5685, 0.9296] |
| Quadratic Weighted Kappa | 0.9954 | — |
| Spearman Rho | 0.9720 | — |
| Brier Score (Calibrated) | 0.0650 | — |
| ECE (Raw -> Calibrated, 5-fold CV) | 0.1312 -> **0.0916** (+0.0396) | — |
| Verbosity vs Signed Error (Judge - Human) | +0.4869 | *(exposes length bias)* |
| Multi-Trial Exact Match (2 trials) | 0.8667 | — |

Notice two concrete signals caught immediately by the harness:
1. **Calibration mattered for CI:** The raw judge's ECE (`0.1312`) exceeded the `0.12` gate, whereas 5-fold out-of-fold Platt calibration reduced ECE to `0.0916`.
2. **Signed-error verbosity bias:** Because the synthetic dataset intentionally includes verbose incorrect answers, raw `corr(length, score)` was `-0.7236`, while `corr(length, judge - human)` was `+0.4869`—correctly surfacing the simulated judge's upward verbosity bias.

---

## 7. CI/CD Integration Guide (GitHub Actions)

Two workflows are included in `.github/workflows/`:

1. **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Runs Ruff linting, strict `mypy` type checking, and the full Pytest unit/integration/E2E suite on every push and pull request.
2. **[`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml):** Runs both the pointwise regression gate (comparing against `baselines/baseline_report.json`) and the pairwise position-bias audit, publishes the formatted Markdown report directly to `$GITHUB_STEP_SUMMARY`, uploads JSON/Markdown artifacts, and **fails the build (exit code 1)** if any absolute quality threshold or regression limit is breached.

---

## 8. Quality Assurance & Development Commands

```bash
make lint        # Ruff lint checks
make typecheck   # Strict mypy across src/
make test-cov    # Unit, integration, and E2E tests with coverage
make check       # Full local quality gate (lint + typecheck + test)
```

---

## 9. Known Limitations & Future Improvements

- **Synthetic offline datasets:** The bundled JSONL datasets are synthetic engineering QA sets designed for deterministic offline validation and CI demonstrations—real production deployments should plug in domain-specific, multi-annotator human golden sets.
- **Synchronous execution:** The current engine executes requests sequentially behind a thread-safe token-bucket rate limiter for predictable ordering and simple debugging; adding `asyncio` bounded concurrency (`httpx.AsyncClient` + semaphore) is a clean next step for 1,000+ sample suites.
- **Multi-annotator ground truth:** Adding Fleiss' $\kappa$ / Krippendorff's $\alpha$ across multiple human labelers before fitting calibration would establish an explicit human-agreement ceiling.
- **Slice-level gating:** Extending `GateThresholds` to enforce per-category minimum accuracy/kappa (e.g., preventing a regression in `rag` from being masked by gains in `classical_ml`).

---

## License

MIT — see [LICENSE](LICENSE).
