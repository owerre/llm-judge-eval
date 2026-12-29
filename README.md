# llm-judge-eval

[![CI](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml)
[![LLM Judge CI Evaluation Gate](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Check an LLM judge against human labels, correct its confidence, and block pull requests that make it worse.

## The problem

Suppose you run a support assistant and want to change its prompt. Did the answers get better or worse? People can read and grade a few dozen answers, but not thousands after every change. So teams ask a second model to do the grading. That second model is called an **LLM judge**.

Now every release depends on the judge, and the judge can be wrong too:

| What goes wrong | Example | What it costs you |
| :--- | :--- | :--- |
| Its confidence is off | It gives a 34% chance of passing to an answer that people accept | Good answers are rejected, or bad ones ship |
| It prefers a position | It picks whichever answer it reads first | An A/B test measures the order, not the quality |
| It prefers long answers | Extra words raise the score | You reward padding |
| It is inconsistent | The same answer gets a 3, then a 4 | Results move when nothing changed |
| Small samples are noisy | Accuracy drops by two answers out of 60 | Builds fail at random, or people learn to ignore them |

**This project answers two questions:** how far can you trust the judge, and did this change really make things worse?

## How it works

The dataset, rubric, config, and baseline all live in Git, so every change to them is reviewed.

```mermaid
flowchart TB
    dataset["Dataset<br/>answers with human labels"] --> judge
    rubric["Rubric<br/>prompt and criteria"] --> judge
    config["Config<br/>model and limits"] --> judge
    judge["Judge<br/>scores one answer or compares two"]
    judge <-->|"prompt, JSON reply"| provider["Provider<br/>offline judge or OpenAI-compatible API"]
    judge --> calibration["Calibration<br/>corrects pass probabilities"]
    judge --> bias["Bias audit<br/>position, length, consistency"]
    calibration --> report["Report<br/>JSON and Markdown"]
    bias --> report
    report --> gate{"Quality gate"}
    baseline["Baseline report<br/>last accepted run"] --> gate
    gate -->|"pass"| merge["Build passes"]
    gate -->|"fail"| block["Build fails"]
```

1. **Judge.** The judge sees the question, the reference context, and the answer. It never sees the human label. In *pointwise* mode it scores one answer, several times if you ask. In *pairwise* mode it compares two answers in both orders; if the verdict changes with the order, the result is a tie.
2. **Calibrate** (pointwise only). A small model learns how the judge's probabilities relate to human decisions. Each answer is corrected by a model that was not trained on it, so the reported improvement is not inflated.
3. **Audit.** The report shows how often the verdict flips with the order, whether length raises the score at the same human rating, and how often repeated trials agree.
4. **Gate.** The run is compared with fixed limits and with the last accepted run. A drop fails the build when it is larger than the allowed amount and a paired statistical test confirms it.

## Quick start

You need Python 3.12+, `make`, and [`uv`](https://docs.astral.sh/uv/). The default judge runs offline, so there is no API key and no cost.

```bash
git clone https://github.com/owerre/llm-judge-eval.git
cd llm-judge-eval
make install
make eval-demo   # evaluate, calibrate, and audit; writes artifacts/demo/report.md
make ci-gate     # compare with the committed baselines, as CI does
```

## Example results

These come from `make ci-gate` on the 60 bundled pointwise examples. **The data is synthetic and the judge is a simple offline program that counts shared words, not an LLM.** The numbers show that the tool works. They say nothing about how good a real LLM judge is.

| Metric | Raw judge | After calibration |
| :--- | ---: | ---: |
| Accuracy against human labels | 0.8500 | **0.9000** |
| Brier score (lower is better) | 0.1395 | **0.0773** |
| Expected calibration error (lower is better) | 0.2067 | **0.0515** |

| Other measurements | Value |
| :--- | ---: |
| Accuracy, 95% interval | 0.8167 to 0.9667 |
| Cohen's kappa, 95% interval | 0.7982 (0.6373 to 0.9330) |
| Precision / recall / F1 | 0.9375 / 0.8824 / 0.9091 |
| Spearman correlation with human scores | 0.7365 |
| Length effect at the same human score | +0.4268 (p = 0.0007) |
| Two trials agree after rounding | 0.9167 |

What the tool found:

- **The judge was too strict.** Answer `pw-024` was accepted by the human label, but the raw judge gave it a 34% chance of passing. After calibration it gets 91%.
- **The judge prefers long answers.** Part of this is set in the config to test the audit (`MOCK_VERBOSITY_BIAS`). The rest comes from counting shared words, because longer answers contain more of them.
- **Bad inputs are rejected.** The tests replace every answer with `"xxxx"` and rewrite the rubrics in several ways. The gate fails each time.

## Use your own data and model

**1. Add labelled answers.** One JSON object per line. See [`datasets/`](datasets) for the pairwise format.

```json
{"sample_id": "a-001", "prompt": "Can I get a refund?", "context": "Refunds are allowed within 30 days.", "response": "Yes, within 30 days.", "human_score": 5, "human_pass": true}
```

**2. Write a config.** Start from [`configs/ci_gate.yaml`](configs/ci_gate.yaml) and point it at your dataset, rubric, and model. Settings are in capitals under lowercase section names. Unknown settings are rejected, so a typo cannot silently disable a check.

```yaml
RUBRIC_PATH: rubrics/pointwise_faithfulness_v1.yaml
DATASET_PATH: datasets/my_answers.jsonl
provider:
  TYPE: openai_compat
  BASE_URL: https://api.openai.com/v1
  MODEL: your-model-name
gates:
  MIN_ACCURACY: 0.80
  MAX_ACCURACY_REGRESSION: 0.03
```

**3. Set the key.** Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`. Keys are read from the environment and are never written to reports.

**4. Create a baseline, then gate against it.** Keep one baseline per judge model.

```bash
.venv/bin/llm-judge-eval evaluate --config configs/my_eval.yaml --output-dir artifacts/my-eval
cp artifacts/my-eval/report.json baselines/my_baseline.json

.venv/bin/llm-judge-eval ci-gate --config configs/my_eval.yaml --baseline baselines/my_baseline.json
```

`ci-gate` exits with code 1 when a check fails. `compare` runs the same checks on two saved reports, and `inspect-rubric` validates a rubric file.

## Methods

| Question | Method |
| :--- | :--- |
| Does the judge agree with people? | Accuracy, precision, recall, F1, Cohen's kappa (plain and quadratic weighted), Spearman correlation |
| Can its probabilities be trusted? | Brier score and expected calibration error (ECE) |
| How are probabilities corrected? | Platt scaling by default, with scikit-learn's L2 regularization. Temperature scaling and isotonic regression are also available. All use stratified k-fold, out-of-fold predictions |
| How certain are the results? | Bootstrap confidence intervals |
| Did the verdicts get worse? | Exact McNemar test on which answers were judged correctly |
| Did the probabilities get worse? | Paired sign-flip permutation test on Brier errors |
| Does length raise the score? | Partial Spearman correlation, holding the human score constant |

## Design choices

| Choice | Reason |
| :--- | :--- |
| The offline judge never approves a rubric change | It cannot read a rubric, so its score proves nothing about one. Test the new rubric with a real model first, then run `make update-baselines` |
| The gate refuses to compare different data | The report stores a hash of all text and labels. An edited dataset needs a new baseline |
| A drop fails if its test cannot run | Missing evidence is not treated as good news |
| Unanswered samples are left out of the metrics but still reported | They count toward `MAX_PARSE_ERROR_RATE`, and count as wrong when compared with the baseline |
| Any OpenAI-compatible API works | The provider is a small interface over HTTP, so there is no vendor SDK to install |

## Project structure

```text
llm-judge-eval/
├── src/llm_judge_eval/
│   ├── cli.py            # Commands: evaluate, ci-gate, compare, inspect-rubric
│   ├── pipeline.py       # EvaluationPipeline: pointwise and pairwise
│   ├── config.py         # Validated settings
│   ├── schemas.py        # Data models for samples, judgments, and reports
│   ├── datasets.py       # JSONL loading
│   ├── rubrics.py        # Rubric loading and prompt rendering
│   ├── providers/        # Offline judge and OpenAI-compatible API
│   ├── judge/            # PointwiseJudge, PairwiseJudge, reply parsing
│   ├── stats/            # Metrics, calibrators, bias checks, significance tests
│   ├── ci/               # QualityGate and the comparison with the baseline
│   └── reporting/        # JSON and Markdown reports
├── configs/              # Evaluation settings and limits
├── datasets/             # 60 pointwise and 40 pairwise synthetic examples
├── rubrics/              # Judge prompts and scoring criteria
├── baselines/            # Last accepted reports
└── tests/                # Unit, integration, and end-to-end tests
```

To add a calibration method, subclass `ScoreCalibrator`. To add a model API, implement `JudgeProvider`.

## Limitations

- **No real-model results yet.** Everything above uses the offline judge. The next step is a run with a real LLM on a public dataset labelled by people.
- **The bundled labels are synthetic.** They were written with the examples, not collected from annotators.
- **Small datasets hide small drops.** McNemar's test needs at least six changed verdicts, all in the same direction, to reach p < 0.05. With 60 examples that is a 10-point drop; smaller ones pass unless they cross a fixed limit. Set `REQUIRE_SIGNIFICANT_REGRESSION: false` to block every drop beyond the allowed amount.
- **The pairwise examples are easy.** The offline judge gets all 40 right, so they test the code rather than the judge.
- **Requests run one at a time.** Large datasets on a real API will be slow.

## Development

```bash
make check                     # Ruff, strict mypy, and pytest
make test-cov                  # tests with coverage
.venv/bin/pre-commit install   # run the checks before each commit
```

GitHub Actions runs the same checks and both gates on every pull request, and adds the evaluation report to the run summary.

## License

MIT. See [LICENSE](LICENSE).
