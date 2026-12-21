> **Note (added after human review):** the human review round is complete, 12 of 12 responses. Its results, the human-judge agreement analysis and the research conclusions are in [docs/research-report.md](research-report.md). The section 8 status below (0 reviews) and the judge-human agreement figures in this document are the pre-review snapshot and are preserved unchanged.

# Project 1 live benchmark: results

**Experiment:** `ac655020-19b3-409e-9429-2585f129d76d` (status: completed)
**Config:** `config/live-benchmark.openai-anthropic.json` · **Session:** <owner-session, withheld> · **Budget group:** `p1-openai-anthropic-2026-12`
**Dataset:** `original-heldout` v1.0.0, 26 cases, project-authored (not a standardized benchmark)

Raw responses are in `results/private/` (git-ignored) with the individual-results CSV and full JSON report.
The aggregate, non-sensitive summary is `results/benchmark-summary.json`. Live mode was disabled immediately after execution.

## 1. Main experiment ID
`ac655020-19b3-409e-9429-2585f129d76d`

## 2. Requests
| Phase | Dispatched | Successful | Failed / invalid / refused |
|---|---|---|---|
| Smoke test, OpenAI (earlier) | 1 | 1 | 0 |
| Smoke test, Anthropic (earlier) | 1 | 1 | 0 |
| Generation, gpt-6-luna | 26 | 26 | 0 |
| Generation, claude-haiku-5-5 | 26 | 26 | 0 |
| Rubric judge | 12 | 12 | 0 invalid, 0 failed |
| Pairwise judge, original order | 6 | 6 | 0 invalid |
| Pairwise judge, reversed order | 6 | 6 | 0 invalid |
| **Total** | **78** | **78** | **0 failed; 0 refused** |

No request was retried. No model was substituted. No additional paid request was made.

## 3. Cumulative budget usage
| Kind | OpenAI | Anthropic |
|---|---|---|
| Generation (incl. smoke) | 27 req, $0.0004219 | 27 req, $0.0006442 |
| Judge (rubric) | 6 req, $0.0007341 | 6 req, $0.0013553 |
| Pairwise | 6 req, $0.0002263 | 6 req, $0.0003270 |
| **Provider total** | **$0.0013823** | **$0.0023265** |

- **Combined estimated spend: $0.0037088** (limit $1.00). Per-provider limit $0.50 each; neither reached.
- Estimates use the configured prices ($0.10 input / $0.50 output per million tokens for both models).
- Cost is an estimate from reported token usage, not billing data. Check the provider dashboards for the bill.

## 4. Model comparison (26 held-out cases)

| Metric | gpt-6-luna | claude-haiku-5-5 |
|---|---|---|
| Model returned (API) | gpt-6-luna | claude-haiku-5-5 |
| Conservative accuracy (failures = incorrect) | 0.846 (22/26), Wilson 95% [0.665, 0.938] | 0.654 (17/26), Wilson 95% [0.462, 0.806] |
| Scored-only accuracy | 0.846 (26 scored) | 0.654 (26 scored) |
| Median / mean latency | 1120 ms / 1238 ms | 551 ms / 587 ms |
| Mean input / output tokens | 60.8 / 18.8 | 83.8 / 30.4 |
| Reasoning tokens (total, 26 items) | 202 | Not reported by this API |
| Generation cost, cost per response | $0.000403, $0.0000155 | $0.000613, $0.0000236 |
| Cost per correct response | $0.0000183 | $0.0000361 |

**Accuracy by category (conservative):**

| Category | gpt-6-luna | claude-haiku-5-5 |
|---|---|---|
| Factual QA (5 items) | 0.80 | 0.20 |
| Grounded QA (3) | 1.00 | 0.67 |
| Instruction following (3) | 1.00 | 0.67 |
| Logical reasoning (5) | 0.40 | 0.40 |
| Mathematical reasoning (5) | 1.00 | 1.00 |
| Structured JSON (5) | 1.00 | 1.00 |

## 5. Statistical findings

**Paired comparison (a = claude-haiku-5-5 minus b = gpt-6-luna), n = 26:**
- Observed accuracy difference: **−0.192** (claude-haiku-5-5 lower by 19.2 points).
- Discordant pairs: 0 where only claude-haiku-5-5 was correct, 5 where only gpt-6-luna was correct.
- **McNemar exact p = 0.0625** (Holm-adjusted 0.0625; one primary pair).
- **Paired bootstrap 95% CI (5,000 resamples, seed 0): [−0.284, −0.019].**
- Cohen's h = −0.452 (medium); paired Cohen's d = −0.399.

**Interpretation:**
- The observed difference is in favour of gpt-6-luna and exceeds the pre-stated 5-point practical margin.
- By the pre-specified exact test, the difference is **not statistically significant** at α = 0.05 (p = 0.0625).
- The bootstrap interval excludes zero. This is not a reliable substitute for the exact test at 26 items with only 5 discordant pairs, so do not treat it as the primary result.
- The result does not establish equivalence. It also does not establish superiority.

**Post-hoc sensitivity analysis (exploratory, not pre-specified):** excluding the factual category (n = 21), the difference is −0.095, with 0 vs 2 discordant pairs, McNemar p = 0.50, and a bootstrap CI of [−0.238, 0.000].

**Scoring artifact in the factual category.** Several correct claude-haiku-5-5 answers in the factual category were scored as failures. The cause is the scorer, not the answer: the factual items use normalized exact match, which requires the whole response to equal the reference, so full-sentence answers containing the correct entity fail. Separately, the reference `H2O` fails for both models because subscript characters are not normalized. I reviewed the factual responses by reading them, and in my reading they are correct. This is not a human review. Under the stated rules, these scores stand. They were not changed, because the brief forbids tuning on held-out results.

## 6. Live judge validation
- **First rubric output** (validated before the batch continued): valid, parsed to the full five-criterion schema.
- **First pairwise output** (validated before the batch continued): valid, strict verdict schema.
- **Rubric judge:** 12 of 12 items valid. 0 invalid, 0 failed.
- **Rubric score distribution:** almost every score is 5. The exceptions are one instruction-adherence score of 3 from the gpt-6-luna judge. Scores cluster at the ceiling, so the rubric judge has little discriminating power on this set.
- **Pairwise judge:** 12 verdicts, all valid. 0 invalid, 0 refused.
- **Self-preference bias:** not detectable. Both judges gave ceiling scores to both candidates, so these data cannot show whether a judge favours its own family.

## 7. Pairwise order consistency
- 6 comparisons, each judged in both presentation orders by the same judge.
- Verdicts in the random-order presentation: 5 ties and 1 win for gpt-6-luna. For one comparison the verdict in the reversed order differed from the random-order verdict.
- **Position-consistency rate: 0.833 (5 of 6 comparisons gave the same verdict in both orders).**
- Position-dependent verdicts: 1 of 6. With 6 comparisons, this rate has very wide uncertainty.

## 8. Human review queue status
- **12 responses queued** (6 per candidate model), seed 20261221.
- Queue matches the responses evaluated by the rubric judge exactly (verified).
- **Human reviews completed: 0.** No human scores have been generated or entered, as instructed.
- Judge-human agreement: not computable until reviews are entered (n = 0).

**Dashboard launch command:**
```bash
uv run streamlit run src/llm_evaluation_platform/dashboard/app.py
```
Set the sidebar **Session ID** to your owner session label, then open **Human Review**. Items appear as "Item n of 12", without provider names or automated scores.

## 9. Remaining limitations
- **Small sample.** 26 held-out items. The intervals are wide, and the test has little power.
- **Scoring artifacts.** Exact-match scoring penalizes correct verbose answers and unnormalized subscripts (section 5). The category gap in factual QA is largely a scoring effect.
- **Judge ceiling.** Rubric scores almost all sit at 5, so the judge data cannot measure quality differences or self-preference.
- **Reasoning tokens.** Recorded for generation only. Reasoning tokens for judge calls were not stored, so judge costs use reported totals only.
- **Judge sample.** The judge and pairwise analysis covers 6 of 26 cases.
- **Cost is an estimate.** It uses configured prices and reported tokens, not invoices.
- **Dataset.** The held-out set has a known duplicate across splits (`math-024` / `math-006`, see `docs/dataset-audit.md`).
- **Model identifiers.** `claude-haiku-5-5` is not visible on the official pricing page, but the API returned it. Account availability is confirmed by these calls.
- **Human review** is pending. Judge-human agreement is not yet available.

## 10. Verdict
Execution completed as authorized, with no failures, refusals, or retries, and cumulative usage stayed within every limit. The observed accuracy difference favours gpt-6-luna, but it is not statistically significant by the pre-specified test, and the factual-category scoring is confounded. These results should be reported as exploratory. They do not establish a ranking of the two models.

## 11. Live mode
Disabled. The live-mode switch was set only for the benchmark process, and it is unset in the shell.
