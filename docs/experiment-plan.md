# Experiment plan: multi-provider benchmark (not yet executed)

**Status:** planned. **No live calls have been made.** Running this plan requires explicit approval
for each provider, a budget, and current pricing. Numbers marked *assumption* are placeholders to
be replaced before execution. Nothing here is a finding.

## 1. Question

Do the selected models differ in accuracy on grounded numeric reasoning, under identical prompts
and deterministic scoring, on a held-out sample drawn from a licensed public benchmark?

## 2. Hypothesis

- **H0:** For each pair of models A and B, the paired accuracy difference on the held-out sample is
  zero.
- **H1:** The paired accuracy difference is non-zero.
- Two-sided tests. Holm correction across the k model pairs. α = 0.05.
- Practical margin: 5 percentage points. A difference is "practically meaningful" only if it also
  exceeds this margin.

## 3. Primary metric

Conservative accuracy under numeric matching: the share of held-out items where the extracted final
number matches the reference, with missing or failed responses counted as incorrect.

Secondary metrics: median latency, input and output tokens, estimated cost per correct answer,
missing-response rate.

## 4. Dataset

- **Source:** GSM8K test split (Cobbe et al., 2021, MIT license). The original data is a public
  benchmark, so the platform labels it as a standardized benchmark subset.
- **Sample:** a fixed random sample of N items, drawn with a recorded seed. Hold it out from all
  prompt development. The original seed set is too small for this purpose (115 items).
- **Import:** `llm-eval import-gsm8k <local file> --split heldout --out data/datasets/gsm8k-heldout.json`
  records the file's SHA-256 for traceability.
- **Limitation:** public benchmarks may be in model training data. Report contamination risk.

## 5. Comparison method

- Each model receives the same N items, the same system prompt and the same user prompt.
- Paired McNemar test on the binary correct/incorrect outcomes, exact binomial test.
- Paired percentile bootstrap (10,000 resamples) for the accuracy difference.
- Holm correction across pairs.
- Report: accuracy and Wilson CI per model, pairwise differences with CIs, p-values, practical
  significance, and missing-response counts.

## 6. Sample size

Target: detect a 10-point accuracy difference (assumption: p₁ = 0.80, p₂ = 0.70) with two-sided
α = 0.05 and power 0.80, using the independent-samples approximation:

n ≈ (z₁₋α/₂ · √(2p̄(1−p̄)) + z₁₋β · √(p₁(1−p₁) + p₂(1−p₂)))² / (p₁ − p₂)²

With p̄ = 0.75, z₁₋α/₂ = 1.960 and z₁₋β = 0.842:

n ≈ (1.960 · 0.612 + 0.842 · 0.608)² / 0.01 ≈ 293 per model.

Round up to **N = 300 items**. A paired design with positively correlated errors needs fewer items,
so this estimate is conservative. The estimate assumes that the accuracies in the assumption are
realistic. Smaller true differences need far more items.

## 7. Expected API request count

Per model: N × (1 + r), where r is the expected retry fraction (assumption: r = 0.05).

For M models: **requests ≈ M × N × 1.05**. With M = 3 and N = 300: ≈ 945 requests, with no judge
calls because the numeric metric is deterministic.

Optional judge run (not in the primary analysis): one judge request per successful response, so about
M × N additional requests, plus the judge's own cost.

Set `max_requests` to 1.2 × the expected count (about 1,134 for the example), and include the retry
allowance.

## 8. Estimated cost

For model m, with input tokens per item t_in and output tokens per item t_out:

cost_m = N × (1 + r) × (t_in × P_in,m + t_out × P_out,m) / 1,000,000

Total = Σ_m cost_m.

Assumptions for the example: t_in = 250, t_out = 300. Prices P_in and P_out must come from each
provider's current pricing page on the day of the run. They are **not** filled in here, because
any number written now would be stale. Once the prices are known, set `max_estimated_cost_usd` to
about 1.5 × the total estimate, and set a provider-side spending limit as well. The platform's
estimate cannot guarantee the bill.

## 9. Execution checklist (requires approval)

1. Approve the providers, model identifiers and budget in writing.
2. Verify the current prices and fill them into the model entries.
3. Run a 5-item smoke test per model, with `max_requests` = 5 × M.
4. Run the full held-out sample with checkpointing on. Resume on failure.
5. Export the report and the responses. Record the config hash and dataset hash.
6. Do not tune prompts after seeing the held-out results. Any later change is a new experiment.
