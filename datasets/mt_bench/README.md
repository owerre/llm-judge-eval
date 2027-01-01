# MT-Bench human votes and GPT-4 verdicts

Source: [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) by Zheng et al., released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in this folder are an adapted version and keep that license. The rest of the repository is MIT.

Six chat models answered 80 questions, each with a follow-up. 65 people compared pairs of answers, and GPT-4 judged the same pairs in both orders.

| File | Rows | Content |
| :--- | ---: | :--- |
| `pairwise.jsonl` | 1,814 | Two answers to the same question, the votes, and the most common vote |
| `pointwise.jsonl` | 941 | One answer, and the share of human comparisons it won |
| `verdicts/gpt4_pairwise.jsonl` | 1,814 | GPT-4's verdict on each pair, and whether it changed when the answers swapped places |
| `verdicts/gpt4_pointwise.jsonl` | 941 | The share of GPT-4's comparisons each answer won |
| `verdicts/haiku_pairwise.jsonl` | 1,814 | Claude Haiku 5.5's verdict on each pair, in the same form. We ran it in December 2026; it is not part of MT-Bench |
| `verdicts/haiku_orders.jsonl` | 1,814 | Haiku's verdict with each answer shown first, and what the two calls cost. `A` always means answer A |
| `verdicts/haiku_pointwise.jsonl` | 941 | The share of Haiku's comparisons each answer won, on the 1,814 pairs people voted on |
| `verdicts/longer_answer_pairwise.jsonl` | 1,814 | A rule that uses no model: the longer answer wins |

## What we changed

- **Votes are combined.** `human_preference` is the most common vote, or `tie` when no choice leads. `votes` keeps every vote.
- **The A and B order is mixed**, so no model is always A.
- **Questions are split** into `dev` (24) and `eval` (56). All pairs from one question stay in one split.
- **Single answers get a rating.** People compared answers and did not score them, so `human_score` and `human_pass` are derived. An answer passes when it won at least half of its human comparisons, with a tie counted as half a win. Answers with fewer than three votes are left out.

Voter IDs are not included. Run `make data` to rebuild every file except Haiku's verdicts on pairs from the source.

## Citation

```bibtex
@misc{zheng2023judging,
  title         = {Judging LLM-as-a-judge with MT-Bench and Chatbot Arena},
  author        = {Lianmin Zheng and Wei-Lin Chiang and Ying Sheng and Siyuan Zhuang and Zhanghao Wu and Yonghao Zhuang and Zi Lin and Zhuohan Li and Dacheng Li and Eric P. Xing and Hao Zhang and Joseph E. Gonzalez and Ion Stoica},
  year          = {2023},
  eprint        = {2306.05685},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
