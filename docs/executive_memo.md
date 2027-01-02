# Executive Memo: Calibrated LLM-as-a-Judge & Weekly Release Gate

**To:** Applied AI Engineering & Release Leadership  
**Subject:** Can an LLM judge replace human review for weekly prompt and model releases?  
**Dataset:** 1,814 human-voted response pairs across 80 MT-Bench questions (`dev`: 530 pairs / 24 questions; `eval`: 1,284 pairs / 56 questions; 0 question overlap), plus saved pairwise and pointwise verdicts for **GPT-4** and **Claude Haiku 5.5**.  
**Full reproducible study:** [`notebooks/analysis.ipynb`](../notebooks/analysis.ipynb)

---

## 1. Executive Decision

**Recommendation: Deploy LLM judges as a selective first-pass filter, not a full replacement for human review.**

On the held-out `eval` split (56 questions, 1,284 pairs), routing verdicts where **both judges agree** automates **74.8%** of release comparisons while raising agreement with the human majority vote from **65.9%** (Haiku 5.5 alone) to **75.0%**, and cutting opposite-winner errors from **7.6%** to **5.9%**. The remaining **25.2%** of pairs — where the judges disagree — are escalated to human reviewers, cutting manual review volume by roughly three-quarters without sacrificing release quality.

| Policy on held-out `eval` (56 questions, 1,284 pairs) | Automated share | Match human majority (95% CI) | Cohen's κ (95% CI) | Opposite-winner rate |
| :--- | ---: | ---: | ---: | ---: |
| GPT-4 alone | 100.0% | 67.9% (64.3 to 71.0) | 0.515 (0.461 to 0.562) | — |
| Haiku 5.5 alone (both orders) | 100.0% | 65.9% (63.0 to 68.9) | 0.478 (0.436 to 0.521) | 7.6% |
| Haiku 5.5 — only order-consistent pairs | 91.0% | 67.3% | — | 7.0% |
| Both judges, split counted as tie (no humans) | 100.0% | 67.5% (64.1 to 70.6) | 0.491 (0.443 to 0.538) | — |
| **Recommended: Accept when both judges agree** | **74.8%** | **75.0% (72.0 to 77.7)** | **0.587 (0.535 to 0.635)** | **5.9%** |
| Same + route all `coding` and `writing` to humans | 56.5% | 76.7% (73.4 to 79.8) | 0.607 (0.550 to 0.659) | — |

---

## 2. Verified Findings (All Core & Bonus Questions)

All confidence intervals and significance tests resample or sign-flip **whole questions** (`n = 80` overall, `n = 56` on `eval`), never individual pairs, because 16–30 pairs share each question.

### Q1. Human Agreement Ceiling vs. Judge Performance
- **Raw human-human agreement:** Across the 961 pairs with 2–5 votes, two random human voters agree **67.2%** of the time (**82.7%** when ties are excluded).
- **Chance-corrected human ceiling:** Nominal **Krippendorff's α = 0.485** across the 961 multi-vote pairs.
- **Judge parity with humans:** On those same 961 pairs, GPT-4 agrees with a random voter **67.0%** of the time (85.6% ex-ties) and Haiku 5.5 **67.5%** (85.3% ex-ties). On full-dataset Cohen's κ against the majority label, GPT-4 reaches **0.505** (95% CI: 0.462–0.545) and Haiku 5.5 reaches **0.477** (95% CI: 0.437–0.514) — both sitting right at the human inter-rater reliability ceiling (`α = 0.485`).
- **Leave-one-voter-out check** (400 pairs with ≥3 votes, removing self-vote leakage): Another human matches the remaining voters **64.0%** of the time vs. **62.6%** for GPT-4 and **62.4%** for Haiku 5.5.
- **Unanimous vs. split pairs:** Both judges match the majority vote on **82–83%** of unanimous pairs, but drop sharply on split-voter pairs (**47%** for GPT-4, **37%** for Haiku 5.5, largely because Haiku calls fewer ties: 13.3% vs. 24.8% for GPT-4 and 30.4% for humans).

### Q2. Weakest Categories & Failure Modes
- **Coding** (GPT-4 κ = 0.40, Haiku κ = 0.40) and **writing** (GPT-4 κ = 0.36, Haiku κ = 0.37) are the weakest topics for both judges, though each topic has only 10 questions so category CIs overlap widely.
- **Different root causes:** On `writing`, humans themselves are unanimous on only **50.5%** of multi-vote pairs (high subjective taste). On `coding`, humans are unanimous on **62.1%** of pairs — comparable to stronger topics — yet judge κ remains 0.40 because neither judge executes code.
- **Agreement does not fully rescue weak topics:** Even when both judges agree, accuracy is **66.9%** on `coding` and **69.5%** on `writing` versus **74–81%** on the other six topics.
- **Most disagreements involve a tie:** Opposite-winner errors occur on only **7%** (GPT-4) and **8%** (Haiku 5.5) of all pairs.

### Q3. Length, Verbosity & Model-Family (Self-Preference) Bias
- **Length baseline:** A blind "longer answer wins" rule achieves **47.9%** accuracy and **κ = 0.200** (95% CI: 0.158–0.247) — far below GPT-4 (0.505) and Haiku 5.5 (0.477). Both judges evaluate far more than length.
- **Residual verbosity bias:** Humans themselves pick the longer answer on **68.8%** of decided pairs. Controlling for the human label, partial Spearman correlation with length difference is **0.28** for GPT-4 vs. **0.16** for Haiku 5.5. When humans called a **tie** but the judge picked a winner, GPT-4 picked the longer answer **74.5%** of the time and Haiku **62.3%**.
- **Self-preference vs. shared strong-model inflation:** GPT-4 awards `gpt-4` answers an **85.2%** win rate vs. **72.5%** from humans (+12.7 pp, question-clustered permutation `p = 0.0002`). However, **Haiku 5.5 (an Anthropic model) inflates `gpt-4` by almost the exact same amount** (**83.5%**, +11.0 pp, `p = 0.0002`). On head-to-head `gpt-4` vs. `claude-v1` pairs (n = 117 pairs, 59 questions), humans give `gpt-4` **56.0%**, GPT-4 gives **65.4%**, and Haiku 5.5 gives **67.5%** (Haiku minus GPT-4 `p = 0.73`). This demonstrates **shared strong-model/polish inflation** across both LLM judges rather than isolated GPT-4 self-preference.

### Q4 & Q5. GPT-4 vs. Haiku 5.5 Significance, Prompt Confounding & Target Choice
- **Accuracy and κ gap is not statistically significant:** Haiku minus GPT-4 is **−1.6 pp** on accuracy (95% CI: −4.4 to +1.2 pp; clustered permutation `p = 0.2747`) and **−0.028** on κ (95% CI: −0.070 to +0.014).
- **Position stability gap is statistically significant:** Haiku flips on **9.7%** of all 1,814 pairs (**9.0%** on `eval`, beating the `< 10%` target) vs. **16.0%** for GPT-4 (**16.4%** on `eval`), a **−6.3 pp** reduction (95% CI: −8.6 to −3.9 pp; `p = 0.0002`).
- **Prompt confounding (what we cannot claim):** GPT-4 used MT-Bench's original prompt while Haiku 5.5 used [`rubrics/pairwise_chat_quality_v1.yaml`](../rubrics/pairwise_chat_quality_v1.yaml). Comparisons reflect two end-to-end judge setups, not purely model capability.
- **Majority vote vs. full vote distribution:** Against the majority label, GPT-4 leads by 1.6 pp (67.2% vs. 65.6%). Under vote-share scoring (every voter weighted equally), the ranking reverses slightly: Haiku leads by **+0.4 pp** (67.2% vs. 66.8%; 95% CI: −1.9 to +2.9 pp). Neither difference is statistically significant. **Recommendation:** Optimize and track **vote-share** on multi-vote sets (preserving human uncertainty) while continuing to report majority-label accuracy/κ for comparability.

### Pointwise Confidence Calibration (941 Derived Single-Answer Ratings)
- Using strict **5-fold question-grouped out-of-fold** isotonic calibration:
  - **GPT-4:** ECE drops from **0.102 → 0.025**, Brier drops **0.141 → 0.128**, accuracy unchanged at **82.7%**. (Restricted to the exact same 1,814 voted pairs as Haiku, GPT-4 raw ECE is **0.089**, Brier **0.143**.)
  - **Haiku 5.5:** ECE drops from **0.064 → 0.044**, Brier drops **0.133 → 0.130**, at a −2.1 pp accuracy trade-off (**81.9% → 79.8%**) from borderline answers crossing the 0.50 threshold.

### Bonus Questions (Cost, Position Swapping & Power Planning)
1. **Strong judge vs. panel of two small judges (Bonus Q1):** With two judges (GPT-4 + Haiku 5.5), a no-human tie-on-split panel gives **67.5%** accuracy on `eval` (no better than GPT-4 alone). The value of a second judge comes from **selective routing** (75.0% accuracy on the 74.8% agreement subset). Testing a panel of *two small models* requires a second small model's verdicts and recorded GPT-4 API costs, which are not present in this dataset.
2. **Is judging both orders worth 2× cost? (Bonus Q2):** **Yes for cheap judges.** For Haiku 5.5, running both orders raises accuracy by **+2.0 pp** (63.6% → 65.6%; 95% CI: +1.0 to +3.1 pp) while doubling cost from **\$0.39 to \$0.78 per 1,000 pairs** (\$1.42 total for all 1,814 pairs). On full reversals, Haiku exhibits a significant primacy bias (**79** first-position wins vs. **40** second-position wins, exact binomial `p = 0.0004`). Flips concentrate on human ties (**17.2%**) and similar-length pairs, which are hard to predict reliably without labels — so at \$0.78/1,000 pairs, run both orders on all pairs.
3. **Release gate & minimum detectable effect (Bonus Q3):**
   - The CI gate blocks any run failing absolute thresholds (`accuracy >= 0.60`, `kappa >= 0.45`, `flip_rate <= 0.20`) or showing a regression exceeding `max_accuracy_regression = 0.02` / `max_kappa_regression = 0.03` confirmed by a question-clustered paired permutation test (`α = 0.05`). It correctly passes Haiku 5.5 and blocks the longer-answer baseline (−19.4 pp accuracy, −0.305 κ).
   - **Power limitation:** Using a normal approximation over per-question accuracy differences (GPT-4 vs. Haiku), **80 questions** provide 80% power to detect drops of **~4.0 pp**, not 2.0 pp. Reliably detecting a **2.0 pp** overall drop requires **~326 questions**.
   - **Per-category 5-point drop sizing (currently 10 questions/topic):** Rough lower-bound estimates range from **13–15 questions** (`stem`, `extraction`, `humanities`) up to **68–123 questions** (`coding`: 68, `writing`: 76, `math`: 123). Because each topic's variance is estimated from only 10 questions (`df = 9`, where t-quantiles widen 10-question MDE from 11.4 pp to 12.8 pp), treat per-topic counts as directional lower bounds.

---

## 3. Assumptions, Data Hygiene & Limitations

- **Verified data hygiene:** 1,814 pairwise rows, 0 duplicate IDs, 0 `dev`/`eval` question overlap. Minor source anomalies documented: 4 empty responses (3 A, 1 B), 13 identical A/B pairs, and 30 equal-length pairs. Almost half (47.0%) of pairs have only 1 human vote.
- **Vintage & contamination risk:** MT-Bench answers and GPT-4 verdicts are from 2023 and are public; newer frontier models are closer in quality and may have seen these prompts during training. Re-calibrate on internal production prompts before rollout.
- **Single-run variance:** Haiku 5.5 was run once; repeated runs would introduce small sampling variance.
- **Offline CI scope:** Committed CI gates replay saved verdicts to validate code, thresholds, and dataset integrity; schedule periodic **live** judge runs to detect silent upstream API model drift.

---

## 4. Rollout Action Plan

1. **Ship selective automation:** Run Haiku 5.5 in both orders (\$0.78/1,000 pairs) paired with a second strong judge; auto-accept agreements (~75% of pairs) and route disagreements (~25%) to humans.
2. **Add domain safeguards:** Add unit-test/execution checks for `coding` and spot-check `writing` slices rather than relying solely on LLM preference.
3. **Report human ceiling alongside judge metrics:** Always display human-human agreement (67.2%, Krippendorff's α = 0.485) next to judge scores so stakeholders interpret 67% accurately.
4. **Expand the eval bank before tightening CI:** Grow from 80 to ~325+ questions (prioritizing `math`, `writing`, and `coding`) if leadership needs 80% power to catch 2-point regressions.
