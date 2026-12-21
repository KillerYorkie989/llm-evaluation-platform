# Project 1 research report: LLM accuracy comparison and judge reliability

**Status:** final analysis of the completed live experiment `ac655020-19b3-409e-9429-2585f129d76d`, with the human review round complete.
**Scope:** one small, project-authored held-out set (26 cases), two models, one human reviewer (12 responses). These are exploratory results.

---

## 1. Executive summary

- **Accuracy.** On the 26 held-out cases, `gpt-6-luna` scored 22 correct (84.6%, Wilson 95% interval 66.5% to 93.8%). `claude-haiku-5-5` scored 17 correct (65.4%, interval 46.2% to 80.6%). The observed gap is −19.2 points in favour of `gpt-6-luna`, which exceeds the pre-stated 5-point margin.
- **Primary inference.** The pre-specified McNemar exact test gives p = 0.0625 (5 discordant pairs in one direction, 0 in the other). At α = 0.05 this is **not significant**. The result does not establish equivalence and does not establish superiority.
- **Secondary inference.** A paired bootstrap interval (5,000 resamples, seed 0) excludes zero: [−0.284, −0.019]. This disagrees with the primary test. It is not used as the primary result, because with only 5 discordant pairs it is unreliable.
- **Scoring artifacts.** Most of the factual-category gap is an artifact of normalized exact match. Correct full-sentence answers containing the right entity are scored as failures, and one subscript reference fails for both models. The factual-category gap should not be read as a capability difference.
- **Judges.** The rubric judge is at its ceiling: 59 of 60 criterion scores are 5 (one exception, a score of 3). Judge scores therefore cannot rank quality. Pairwise order consistency is 5 of 6 comparisons (0.833), with 5 of 6 verdicts being ties.
- **Human evaluation.** One reviewer scored 12 responses (6 per model) on five criteria. Human and judge scores agree exactly on 54 of 60 criterion pairs (90.0%), agree within one point on 55 (91.7%), and have a mean absolute difference of 0.22. Five pairs differ by two or more points, and four of those five come from a single response. Chance-corrected agreement is undefined or near zero, so the judge does not reliably reproduce human judgment on this sample.
- **Conclusion.** The benchmark gives a preliminary, non-significant signal in favour of `gpt-6-luna` on this small held-out set. It is not enough to rank the models. The judge provides little discriminating power in this configuration.

---

## 2. Research question and hypotheses

**Primary question.** Do `gpt-6-luna` (OpenAI) and `claude-haiku-5-5` (Anthropic) differ in accuracy on the 26 held-out cases, under identical prompts and deterministic scoring?

**Secondary question.** Do two LLM rubric judges agree with the deterministic scores and with a human reviewer?

**Hypotheses (pre-stated in `docs/live-benchmark-plan.md`).**
- H0 (primary): the paired accuracy difference between the two providers is zero.
- H1: it is not zero.
- Two-sided α = 0.05. Practical margin: 5 percentage points. A non-significant result is reported as "does not show equivalence", never as "the same".

The plan states that with 26 items, power is low and a large difference is needed to reach significance.

---

## 3. Dataset provenance and experimental design

- **Dataset.** `original-heldout` v1.0.0, 26 cases, authored for this project. **It is not a standardized benchmark.** Dataset hash: `e418dfcdcb194efbe73406e85bb5b1e4ae181a04d5eb80014bed63aa097f7fe5`.
- **Categories.** Factual QA (5), grounded QA (3), instruction following (3), logical reasoning (5), mathematical reasoning (5), structured JSON (5).
- **Known duplicate.** `math-024` (held-out) and `math-006` (development) are identical prompts ("What is the average of 42, 42, 42, and 42?"). See `docs/dataset-audit.md`. The duplicate was left in place, because the original benchmark is not corrected retroactively.
- **Design.** Each model received the same prompts. Generation was run once per case per model with no retries and no substitution. Automated scoring used normalized exact match (primary) and token F1. An LLM rubric judge scored each response on five criteria. A pairwise judge compared the two models in both presentation orders. A single human reviewer scored a seeded sample of 12 responses (6 per model).
- **Experiment.** One live experiment, status completed. Live mode was enabled only for the benchmark process and was disabled afterwards.
- **Budget.** Limits were 78 requests and USD 1.00 total, with USD 0.50 per provider. Usage was 78 requests with 0 failed and 0 refused.

---

## 4. Model configurations and evaluation methodology

| Item | `gpt-6-luna` (OpenAI) | `claude-haiku-5-5` (Anthropic) |
|---|---|---|
| Model identifier returned by API | `gpt-6-luna` | `claude-haiku-5-5` |
| Generation requests (26 cases + smoke test) | 27 | 27 |
| Price assumption (configured) | $0.10 input / $0.50 output per million tokens | same |

**Accuracy.** Conservative accuracy counts failures and missing outputs as incorrect. Scored-only accuracy counts only scored items. Both were identical, because every model response was scored (26 of 26 each).

**Judges.** Each response was judged by the **other** model family's judge: `claude-haiku-5-5` responses by the OpenAI-family judge, and `gpt-6-luna` responses by the Anthropic-family judge. The judges emit one score per criterion (1 to 5) with an explanation and evidence.

**Pairwise.** Six pairwise comparisons were judged in both presentation orders by the same judge.

---

## 5. Deterministic benchmark results

| Metric | `gpt-6-luna` | `claude-haiku-5-5` |
|---|---|---|
| Accuracy, conservative | **0.846** (22 / 26) | **0.654** (17 / 26) |
| Wilson 95% interval | [0.665, 0.938] | [0.462, 0.806] |
| Scored-only accuracy | 0.846 (26 scored) | 0.654 (26 scored) |

**By category (conservative).**

| Category | `gpt-6-luna` | `claude-haiku-5-5` |
|---|---|---|
| Factual QA (5) | 0.80 | 0.20 |
| Grounded QA (3) | 1.00 | 0.67 |
| Instruction following (3) | 1.00 | 0.67 |
| Logical reasoning (5) | 0.40 | 0.40 |
| Mathematical reasoning (5) | 1.00 | 1.00 |
| Structured JSON (5) | 1.00 | 1.00 |

Category counts are small (3 to 5 items), so category-level differences are descriptive only.

---

## 6. Latency, token usage and estimated costs

| Metric | `gpt-6-luna` | `claude-haiku-5-5` |
|---|---|---|
| Median latency | 1,120 ms | 551 ms |
| Mean latency | 1,238 ms | 587 ms |
| Mean input tokens | 60.8 | 83.8 |
| Mean output tokens | 18.8 | 30.4 |
| Reasoning tokens (generation, 26 items) | 202 | **not reported by this API** |
| Generation cost (USD) | 0.000403 | 0.000613 |
| Cost per response (USD) | 0.0000155 | 0.0000236 |
| Cost per correct response (USD) | 0.0000183 | 0.0000361 |

**Total estimated spend:** USD 0.0037088 (USD 0.0013823 OpenAI; USD 0.0023265 Anthropic). Costs are **estimates** from reported tokens and configured prices. They are not billing data. Judge and pairwise costs are included in these totals, but **reasoning tokens for judge requests were not recorded**, so judge costs reflect reported totals only.

---

## 7. Statistical findings

**Paired comparison (a = `claude-haiku-5-5` minus b = `gpt-6-luna`, n = 26).**

| Statistic | Value |
|---|---|
| Observed accuracy difference | −0.192 |
| Discordant pairs (only a correct / only b correct) | 0 / 5 |
| McNemar exact p (two-sided, primary) | **0.0625** |
| Holm-adjusted p (one primary pair) | 0.0625 |
| Paired bootstrap 95% interval (5,000 resamples, seed 0) | [−0.284, −0.019] |
| Cohen's h | −0.452 (medium) |
| Paired Cohen's d | −0.399 |

**Interpretation.**
- The difference exceeds the 5-point practical margin in favour of `gpt-6-luna`.
- Under the pre-specified exact test, it is **not statistically significant** at α = 0.05.
- The bootstrap interval excludes zero. The two methods disagree, and this is disclosed rather than resolved. With 5 discordant pairs, the bootstrap is unreliable, so the exact test is the reported result.
- The result does not establish equivalence and does not establish superiority.

**Exploratory post-hoc sensitivity analysis (not pre-specified).** Excluding the factual category (n = 21): the difference is −0.095, discordant pairs 0 vs 2, McNemar p = 0.50, bootstrap interval [−0.238, 0.000]. Most of the headline gap sits in the factual category, which is affected by the scoring artifact in section 12.

---

## 8. LLM judge results

**Rubric judge (12 of 12 items valid; 0 invalid, 0 failed).**
- Scores were 5 for 59 of 60 criterion scores. The only exception was an instruction-adherence score of 3, from one response.
- Judge mean across criteria: 4.97. This is a ceiling effect. The judge cannot discriminate quality within this set.

**Pairwise judge (12 of 12 verdicts valid; 0 refused).** Presentation-order verdicts: 5 ties and 1 win for `gpt-6-luna`.

**Self-preference.** Each response was judged by the other family's judge, so self-preference was **not testable** with this design. Its presence or absence is not established.

---

## 9. Pairwise order consistency

- Six comparisons, each judged in both presentation orders by the same judge.
- Position-consistency rate: **0.833** (5 of 6 comparisons gave the same verdict in both orders).
- One comparison gave a different verdict when the order was reversed.
- With six comparisons, this rate has very wide uncertainty. It is reported as descriptive only.

---

## 10. Human evaluation results

**Completion.** 12 of 12 blinded reviews are saved. The reviewed set equals the queued set and the rubric-judged set exactly (6 responses per model). There is one reviewer.

**Human scores by criterion (scale 1 to 5).**

| Criterion | Human mean | Judge mean | Mean absolute difference | Exact agreement | Within one point |
|---|---|---|---|---|---|
| Correctness | 4.75 | 5.00 | 0.25 | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| Relevance | 4.83 | 5.00 | 0.17 | 11 / 12 (91.7%) | 11 / 12 (91.7%) |
| Completeness | 4.83 | 5.00 | 0.17 | 11 / 12 (91.7%) | 11 / 12 (91.7%) |
| Groundedness | 4.67 | 5.00 | 0.33 | 11 / 12 (91.7%) | 11 / 12 (91.7%) |
| Instruction adherence | 5.00 | 4.83 | 0.17 | 11 / 12 (91.7%) | 11 / 12 (91.7%) |
| **All criteria (60 pairs)** | **4.82** | **4.97** | **0.22** | **54 / 60 (90.0%)** | **55 / 60 (91.7%)** |

**Human label.** The human label was "pass" for all 12 responses. The rubric judge emits no pass/fail label, so label agreement cannot be computed.

**Interpretation note.** The criterion table treats the 60 pairs as if they were independent. They are not: they come from 12 responses. Bootstrap intervals clustered by response are reported in section 11.

---

## 11. Human–judge agreement

**Statistics on the 60 criterion pairs (summaries, not independent tests).**

| Statistic | Value | Note |
|---|---|---|
| Mean absolute difference | 0.217 | Bootstrap 95% interval, response-clustered: [0.000, 0.567] |
| Exact agreement | 0.900 | Bootstrap 95% interval, response-clustered: [0.750, 1.000] |
| Within one point | 0.917 | |
| Quadratic-weighted kappa (pooled) | −0.023 | Valid (both raters vary). Indicates no agreement beyond chance. |
| Linear-weighted kappa (pooled) | −0.024 | Valid. Same conclusion. |
| Weighted kappa, per criterion | **undefined** | Judge gives 5 to every response in four of five criteria, so one rater has zero variance. Instruction adherence: human has zero variance. |
| Cohen's kappa, pass/fail label | **undefined / not applicable** | No judge label; human label has zero variance. |

**Distributions.** Human: 1 (×1), 3 (×3), 4 (×1), 5 (×55). Judge: 3 (×1), 5 (×59). The judge is at the ceiling; the human is not.

**Agreement by candidate model.**

| Model (responses judged by the other family's judge) | n | Human mean | Judge mean | Mean absolute difference | Exact | Within one point |
|---|---|---|---|---|---|---|
| `claude-haiku-5-5` (judged by OpenAI-family judge) | 30 | 4.67 | 4.93 | 0.40 | 83.3% | 83.3% |
| `gpt-6-luna` (judged by Anthropic-family judge) | 30 | 4.97 | 5.00 | 0.03 | 96.7% | 100.0% |

**Disagreement examples (two or more points; case identifiers only).**
- One response for `claude-haiku-5-5` (case `logic-008`) received human scores of 3, 3, 3 and 1 on four criteria, against judge scores of 5. This accounts for four of the five large disagreements.
- One response for `claude-haiku-5-5` (case `json-008`) received a human instruction-adherence score of 5, against a judge score of 3.

The human reviewer marked the `logic-008` response as "pass" despite the low criterion scores. This label-to-score inconsistency is recorded and not resolved.

**Leniency and ceiling.** The judge is more lenient than the human overall (+0.15 mean difference; 98.3% of judge scores at the maximum, against 91.7% of human scores). Because the judge scores nearly everything 5, it cannot detect the differences the human reviewer found, and it cannot measure quality differences between models.

**Judge assignment confound.** Judge-versus-human differences by model are confounded with which judge scored that model. The `claude-haiku-5-5` responses were scored by the OpenAI-family judge, and the `gpt-6-luna` responses by the Anthropic-family judge. The per-model gap cannot be attributed to the model alone.

---

## 12. Disclosures and limitations

- **Small held-out sample.** 26 cases. Intervals are wide and the test has little power.
- **Known duplicate across splits.** `math-024` (held-out) duplicates `math-006` (development). Left in place, because the original benchmark is not corrected retroactively.
- **Exact-match scoring artifacts.** Normalized exact match requires the whole response to equal the reference, so correct verbose answers fail. This is the main reason for the factual-category gap. **Several correct factual answers from `claude-haiku-5-5` were scored as failures under the stated rules (1 of 5 factual items passed for that model). Those scores were not changed**, because the brief forbids tuning on held-out results. The reading of these answers as correct was done by the author, not as a human review under the study rules.
- **Unicode normalization.** Normalization does not map subscript characters, so the reference `H2O` fails for both models. This is a scoring defect, not a model error.
- **McNemar and bootstrap differences.** The pre-specified exact test is non-significant (p = 0.0625); the secondary bootstrap interval excludes zero. The two disagree at this sample size, and the exact test is reported as the result.
- **Exploratory post-hoc analysis.** The factual-category exclusion and the category tables were not pre-specified.
- **Judge ceiling effect.** Judge scores are almost all 5, so judge data cannot rank models or measure quality differences.
- **Potential self-preference and position bias.** Self-preference is not testable under the cross-family design. Position bias was seen in 1 of 6 pairwise comparisons; with six comparisons this is not estimable.
- **Single human reviewer, 12 reviewed responses.** Reviewer identity is withheld. One reviewer cannot establish inter-rater reliability.
- **Missing reasoning-token measurements for judge requests.** Reasoning tokens were recorded for generation only (202 for `gpt-6-luna`; not reported for `claude-haiku-5-5`). Judge costs use reported totals and are not decomposed.
- **Cost is an estimate.** It uses configured prices and reported tokens, not invoices.
- **Model identifiers.** `claude-haiku-5-5` is not visible on the official pricing page, but the API returned it.
- **Review-queue state.** All 12 queue rows still read `pending` in the database, although all 12 reviews are saved. The queue state was not changed in this release.
- **Stale status in the historical results document.** `docs/live-benchmark-results.md` reports human reviews as 0 and was written before the reviews were entered. It is preserved as a historical record. This report supersedes its human-review section.

---

## 13. Conclusions

1. On this small, project-authored held-out set, `gpt-6-luna` answered more items correctly (84.6% vs 65.4%). The difference exceeds the pre-stated 5-point margin.
2. The pre-specified exact test does not reach significance (p = 0.0625). The result is therefore **exploratory** and does not establish a ranking.
3. A large part of the factual-category gap is a scoring artifact, not a capability difference.
4. The rubric judge is at its ceiling and cannot measure quality in this configuration. It agrees with the human reviewer on exact criterion scores 90% of the time, but the chance-corrected agreement is not positive, and the disagreements are concentrated in a few responses.
5. The results should be reported as preliminary and exploratory.

---

## 14. Future research recommendations (proposed for version 1.1; not implemented)

**Scoring**
- Add Unicode normalization (NFKC and subscript mapping) before exact-match comparison, and re-score both models under the new rule as a separately labelled v1.1 analysis.
- Add an answer-extraction step so that a correct entity inside a full-sentence answer is credited, and report both extracted and whole-response scores.
- Anchor the judge with worked examples at each score level, and use harder items so that ceiling effects are less likely.

**Dataset**
- Remove the cross-split duplicate and re-audit near-duplicates.
- Expand the held-out set to at least 100 items with pre-registered per-category sizes.
- Pre-register the v1.1 analysis plan before any new model calls.

**Judging**
- Use judges from at least three model families so that each response has a judge outside its own family, and test self-preference directly.
- Randomize presentation order per item and report order-consistency with a sample size that supports inference.
- Record reasoning tokens for every judge request.

**Human evaluation**
- Use at least two reviewers on an overlapping subset, and report inter-rater reliability.
- Require a label rule consistent with the criterion scores, and report label–score coherence.
- Blind reviewers to model family, as the current design does.

**Cost**
- Reconcile estimated costs with provider invoices after each run.
