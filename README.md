# llm-judge-eval

[![CI](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/ci.yml)
[![LLM Judge CI Evaluation Gate](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/owerre/llm-judge-eval/actions/workflows/eval-gate.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Check an LLM judge against human votes, correct its confidence, and block pull requests that make it worse.

Tested on 1,814 pairs of chat answers that real people voted on, with GPT-4 as the judge. **GPT-4 agreed with a person 67% of the time. Two people agreed with each other just as often.** Claude Haiku 5.5, a small model, came close for $1.42.

## The problem

Suppose you run a support assistant and want to change its prompt. Did the answers get better or worse? People can read and grade a few dozen answers, but not thousands after every change. So teams ask a second model to do the grading. That second model is called an **LLM judge**.

Now every release depends on the judge, and the judge can be wrong too:

| What goes wrong | Example | What it costs you |
| :--- | :--- | :--- |
| Its confidence is off | It is sure about answers that people are split on | Good answers are rejected, or bad ones ship |
| It depends on the order | It picks a different winner when the two answers swap places | An A/B test measures the order, not the quality |
| It prefers long answers | Extra words raise the score | You reward padding |
| It is weak on some topics | It is fine on science questions and poor on code | One overall score hides the weak spot |
| People disagree too | Three voters, three opinions | A perfect score is impossible, so you need to know the real ceiling |

**This project answers two questions:** how far can you trust the judge, and did this change really make it worse?

**What it does not do:** it does not find the correct answer or change the judge's choices. People's votes are the reference, so "right" here means "what most voters preferred".

## How it works

The dataset, rubric, config, and baseline all live in Git, so every change to them is reviewed.

```mermaid
flowchart TB
    dataset["Dataset<br/>answers with human votes"] --> judge
    rubric["Rubric<br/>prompt and criteria"] --> judge
    config["Config<br/>model and limits"] --> judge
    judge["Judge<br/>scores one answer or compares two"]
    judge <-->|"prompt, JSON reply"| provider["Provider<br/>recorded verdicts or a live API"]
    judge --> calibration["Calibration<br/>corrects pass probabilities"]
    judge --> bias["Audit<br/>order, length, topic, human ceiling"]
    calibration --> report["Report<br/>JSON and Markdown"]
    bias --> report
    report --> gate{"Quality gate"}
    baseline["Baseline report<br/>last accepted run"] --> gate
    gate -->|"pass"| merge["Build passes"]
    gate -->|"fail"| block["Build fails"]
```

1. **Judge.** The judge sees the question and the answers. It never sees the votes or which model wrote what. In *pairwise* mode it compares two answers in both orders; if the verdict changes with the order, the result is a tie. In *pointwise* mode it rates one answer.
2. **Calibrate** (pointwise only). A small model learns how the judge's probabilities relate to human decisions. Each answer is corrected by a model that never saw that question, so the reported improvement is not inflated.
3. **Audit.** The report shows how often the verdict flips with the order, whether length sways the judge, how it does on each topic, and how often people agree with each other.
4. **Gate.** The run is compared with fixed limits and with the last accepted run. A drop fails the build when it is larger than the allowed amount and a paired statistical test confirms it.

## Quick start

You need Python 3.12+, `make`, and [`uv`](https://docs.astral.sh/uv/). The repository replays GPT-4's saved verdicts, so you need no API key and pay nothing.

```bash
git clone https://github.com/owerre/llm-judge-eval.git
cd llm-judge-eval
make install
make eval-demo      # evaluate GPT-4 against people; writes artifacts/*/report.md
make ci-gate        # compare with the committed baselines, as CI does
make blocked-demo   # swap in a worse judge and watch the gate block it
```

## Results

The data is [MT-Bench](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments): 80 questions with follow-ups, answers from six chat models, votes from 65 people, and GPT-4's verdicts on the same pairs. See [`datasets/mt_bench/`](datasets/mt_bench) for what was changed.

### Can GPT-4 replace the voters?

On average, yes. It agrees with a person as often as another person does.

| Agreement on the 961 pairs with two or more votes | |
| :--- | ---: |
| Two people with each other | 67.2% |
| GPT-4 with one person | 67.0% |

**Why not over 80%, as in the MT-Bench paper?** Here a tie counts as an answer. Over all votes with ties left out, GPT-4 agrees with a person 86% of the time and two people agree 83% of the time.

Compared with the most common vote on all 1,814 pairs:

| Judge | Accuracy | Cohen's kappa |
| :--- | ---: | ---: |
| GPT-4 | **67.2%** (64.1 to 70.0) | **0.505** (0.462 to 0.545) |
| Rule: the longer answer wins | 47.9% | 0.200 |

**Cohen's kappa** is agreement with the lucky matches removed: 0 is no better than chance and 1 is perfect. Chance alone would match about 34% of these votes, so GPT-4's 67% is about halfway from chance to perfect.

### Where can it not?

- **When people are split.** GPT-4 matches the vote on 82% of pairs where every voter agreed, and on 47% where they did not. Send close calls to a person.
- **On code and writing.** Kappa is about 0.40 there, compared with 0.55 on science questions.
- **When the order matters.** GPT-4 changed its verdict on 16% of pairs when the two answers swapped places. Judging one order only would hide this.
- **When one answer is longer.** At the same human vote, GPT-4 still leans toward the longer answer (partial correlation 0.28).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/plots/topics-dark.svg">
  <img src="docs/plots/topics-light.svg" alt="Cohen's kappa by topic with 95% intervals. GPT-4 ranges from 0.40 on coding and writing to 0.55 on STEM. The longer-answer rule is lower on every topic." width="620">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/plots/confusion-dark.svg">
  <img src="docs/plots/confusion-light.svg" alt="What people chose against what GPT-4 chose. Most disagreements involve a tie, not opposite winners." width="620">
</picture>

When GPT-4 and people disagree, one of them called it a tie in 79% of cases. They picked opposite winners on only 7% of all pairs.

### Can a small, cheap model do the job?

Nearly. Claude Haiku 5.5 judged the same 1,814 pairs for **$1.42**, each in both orders.

| All 1,814 pairs | GPT-4 | Haiku 5.5 |
| :--- | ---: | ---: |
| Accuracy | **67.2%** (64.1 to 70.0) | 65.6% (62.6 to 68.5) |
| Cohen's kappa | **0.505** (0.462 to 0.545) | 0.477 (0.437 to 0.514) |
| Agreement with one person (961 pairs) | 67.0% | **67.5%** |
| Verdict changes when the answers swap | 16.0% | **9.7%** |
| Lean toward the longer answer (partial correlation) | 0.28 | **0.16** |
| Calls a tie (people: 30%) | **25%** | 13% |

- **Accuracy is too close to call.** The gap is 1.6 points, but the data fits anything from Haiku 4 points worse to 1 point better.
- **Haiku is steadier.** It changes its verdict with the order less often, and this difference is larger than chance.
- **Haiku avoids ties.** On pairs where voters disagreed it matches the vote on 37%, and GPT-4 on 47%. Where every voter agreed, both match on about 82%.

The two used different prompts: GPT-4 had MT-Bench's own, and Haiku had [the rubric in this repository](rubrics/pairwise_chat_quality_v1.yaml). So this compares two setups, not only two models. Haiku's verdicts are saved too, so you can check them without a key:

```bash
.venv/bin/llm-judge-eval evaluate --config configs/pairwise_haiku_recorded.yaml
```

### Can its confidence be trusted?

Not as it is. Calibration makes the judge's confidence honest: when it says 70%, people should prefer the answer about 70% of the time.

Think of a weather app that says "50% chance of rain", but on those days it rains 70% of the time. Calibration learns to read its 50% as 70%. GPT-4 needs the same correction. Here its score is the share of comparisons an answer wins:

| GPT-4's score | People preferred the answer | After calibration |
| :--- | ---: | ---: |
| about 20% | 12% | 12% |
| about 50% | 70% | 70% |
| about 60% | 84% | 83% |
| about 100% | 88% | 91% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/plots/calibration-dark.svg">
  <img src="docs/plots/calibration-light.svg" alt="Reliability plot. Raw GPT-4 scores bend away from the diagonal, and calibrated scores follow it." width="620">
</picture>

It was too harsh on middling answers and too sure about the best ones. This matters when a team accepts every answer above a set score. "Preferred" means the answer won at least half of its human comparisons.

Calibration changes the confidence, not how many answers GPT-4 gets right:

| 941 answers | Raw GPT-4 | After calibration |
| :--- | ---: | ---: |
| Expected calibration error (lower is better) | 0.102 | **0.025** |
| Brier score (lower is better) | 0.141 | **0.128** |
| Accuracy | 82.7% | 82.7% |

**Expected calibration error** is the average gap between how sure the judge is and how often people preferred the answer. **Brier score** is the average squared gap between its score and what people decided, so confident mistakes cost the most. For both, 0 is perfect. Giving every answer the same average score would get a Brier score of 0.248.

### Does the gate block a worse judge?

Yes. `make blocked-demo` replaces GPT-4 with the rule "the longer answer wins". Accuracy falls by 19 points, the test confirms the drop, and the build fails.

## Use your own data and model

**1. Add labelled answers.** One JSON object per line. Give samples about the same question the same `group_id`.

```json
{"sample_id": "a-001", "group_id": "refunds", "prompt": "Can I get a refund?", "response_a": "Yes, within 30 days.", "response_b": "Please contact support.", "human_preference": "A", "votes": {"A": 3, "B": 0, "tie": 0}}
```

`votes` is optional and lets the report show how often people agree. To rate single answers instead, use `response`, `human_score` (1 to 5), and `human_pass`. Add `context` if the judge should check answers against a source; the rubric can include it with `{context}`.

**2. Write a config.** Start from [`configs/pairwise_live.yaml`](configs/pairwise_live.yaml), which runs any model on the 24 `dev` questions of MT-Bench. [`configs/pairwise_haiku.yaml`](configs/pairwise_haiku.yaml) is the same run set up for Claude Haiku 5.5. Settings are in capitals under lowercase section names. Unknown settings are rejected, so a typo cannot silently disable a check.

```yaml
RUBRIC_PATH: rubrics/pairwise_chat_quality_v1.yaml
DATASET_PATH: datasets/my_answers.jsonl
provider:
  TYPE: openai_compat
  BASE_URL: https://api.openai.com/v1
  MODEL: your-model-name
gates:
  MIN_COHENS_KAPPA: 0.45
  MAX_ACCURACY_REGRESSION: 0.02
```

**3. Set the key.** Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` for the Haiku config. Keys are read from the environment and are never written to reports.

**4. Create a baseline, then gate against it.** Keep one baseline per judge model.

```bash
.venv/bin/llm-judge-eval evaluate --config configs/my_eval.yaml --output-dir artifacts/my-eval
cp artifacts/my-eval/report.json baselines/my_baseline.json

.venv/bin/llm-judge-eval ci-gate --config configs/my_eval.yaml --baseline baselines/my_baseline.json
```

Live runs judge several samples at once (`MAX_CONCURRENCY`) and stay under `RATE_LIMIT_RPS`. Finished judgments are saved as they arrive, so if a run is interrupted, repeat the command with `--resume` and only the missing samples are sent.

`ci-gate` exits with code 1 when a check fails. `compare` runs the same checks on two saved reports, and `inspect-rubric` validates a rubric file.

## Methods

| Question | Method |
| :--- | :--- |
| Does the judge agree with people? | Accuracy, precision, recall, F1, Cohen's kappa (plain and quadratic weighted), Spearman correlation |
| How well could any judge do? | Agreement between two random voters on the same pair |
| Can its probabilities be trusted? | Brier score and expected calibration error (ECE) |
| How are probabilities corrected? | Isotonic regression, Platt scaling, or temperature scaling, always on questions the correction has not seen |
| How certain are the results? | Bootstrap intervals that resample whole questions |
| Did the verdicts get worse? | Permutation test that flips whole questions, or the exact McNemar test when samples are independent |
| Did the probabilities get worse? | The same permutation test on Brier errors |
| Does length sway the judge? | Partial Spearman correlation, holding the human label constant |

## Design choices

| Choice | Reason |
| :--- | :--- |
| Statistics work on questions, not samples | 1,814 pairs come from only 80 questions. Treating them as independent makes the intervals too narrow and turns noise into failures |
| Recorded verdicts are tied to the text | Each one stores a hash of the question and answers. If the text changes, the verdict is refused |
| Recorded verdicts cannot approve a new rubric | GPT-4 gave them for MT-Bench's own prompt, not for the rubrics here. Test a new rubric with a live model |
| No reply counts as more certain than 99% | GPT-4 rates 18% of the answers at exactly 0% or 100%. Taken literally, those answers decided the whole fit and made Platt scaling worse than no correction |
| The gate refuses to compare different data | The report stores a hash of all text and labels. An edited dataset needs a new baseline |
| A drop fails if its test cannot run | Missing evidence is not treated as good news |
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
│   ├── progress.py       # Saves judgments so interrupted runs can resume
│   ├── providers/        # Recorded verdicts, OpenAI-compatible API, offline test judge
│   ├── judge/            # PointwiseJudge, PairwiseJudge, reply parsing
│   ├── stats/            # Metrics, human ceiling, calibration, bias, significance
│   ├── ci/               # QualityGate and the comparison with the baseline
│   └── reporting/        # JSON and Markdown reports
├── configs/              # Evaluation settings and limits
├── datasets/mt_bench/    # Human votes and recorded verdicts
├── rubrics/              # Judge prompts and scoring criteria
├── baselines/            # Last accepted reports
├── scripts/              # Rebuilds the dataset and redraws the plots
├── docs/plots/           # Plots drawn from the baselines
└── tests/                # Unit, integration, and end-to-end tests
```

To add a calibration method, subclass `ScoreCalibrator`. To add a model API, implement `JudgeProvider`.

## Related work

| Paper | How it relates |
| :--- | :--- |
| [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023) | The source of the data. Studies agreement with people, and order and length bias |
| [Large Language Models are not Fair Evaluators](https://arxiv.org/abs/2305.17926) (2023) | Shows that swapping two answers can change the verdict |
| [Calibrating LLM-Based Evaluator](https://arxiv.org/abs/2309.13308) (2023) | Calibrates in another sense: brings the judge's scores closer to human preferences |
| [Overconfidence in LLM-as-a-Judge](https://arxiv.org/abs/2508.06225) (2025) | Measures judges that are surer than they should be |
| [Judging with Confidence](https://arxiv.org/abs/2510.00263) (2025) | Trains judges to predict how people's preferences are split |

## Limitations

- **The answers are from 2023.** So are GPT-4's verdicts. Answers from newer models are closer in quality and may be harder to judge, so measure on your own.
- **Haiku was run once.** A second run would change some verdicts. The questions are also public, so a newer model may have seen them in training.
- **CI replays saved verdicts.** It catches changes to the data, code, limits, and rubrics. It does not notice when a live model changes; schedule a live run for that.
- **Ratings of single answers are derived.** People compared answers and did not score them. An answer passes when it won at least half of its comparisons, so a pass means "better than these other models", not "correct".
- **Which position GPT-4 prefers is unknown.** The source records that the verdict changed with the order, but not which answer won each time. Live runs report it.
- **Topic results are rough.** Each topic has only ten questions.
- **P-values for length treat pairs as independent.** Read the size of the correlation, not its p-value.
- **A full live run is large.** Judging all 1,814 pairs in both orders makes 3,628 calls. That cost $1.42 with Haiku 5.5, and larger models cost far more. Start with the 24 `dev` questions.

## Development

```bash
make check                     # Ruff, strict mypy, and pytest
make test-cov                  # tests with coverage
.venv/bin/pre-commit install   # run the checks before each commit
```

GitHub Actions runs the same checks and both gates on every pull request, and adds the evaluation report to the run summary.

## License

The code is MIT; see [LICENSE](LICENSE). The files in [`datasets/mt_bench/`](datasets/mt_bench) are adapted from MT-Bench by Zheng et al. and stay under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
