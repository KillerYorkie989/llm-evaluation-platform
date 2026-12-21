# Evaluation methodology

This document explains how the platform produces results that can be checked, and where they
stop being defensible.

## 1. Principles

1. **Same inputs for every model.** Every model in an experiment receives the same case IDs,
   prompts and system prompt. Paired analysis depends on this.
2. **Deterministic scoring first.** Where a metric can be computed from the expected answer, it is.
   Judges are a secondary signal with their own storage.
3. **Missingness is data.** Failed, timed-out, budget-skipped and not-run responses are stored as
   rows with a status. They are never dropped silently.
4. **Reproducibility.** An experiment stores its full config JSON, a SHA-256 of that config and the
   dataset content hash. A resume is rejected if either changed.
5. **Mock and live are never mixed silently.** Each response row carries its mode. Reports warn on
   mock experiments.

## 2. Dataset construction

- Items carry an ID, category, prompt, optional system prompt, expected answer, reference context,
  evaluation method, rubric, difficulty, split and provenance.
- Original items are generated (math, logic, structured JSON, where answers are computed) or
  hand-written (factual, instruction, grounded). Provenance is `original` and never
  `standardized`.
- The dev and held-out sets are separate datasets with separate IDs. Every fourth item per category
  is held out. Use dev for iteration. Look at held-out results sparingly, and record each look.
- Public benchmark subsets are imported from a local copy. The import records the license,
  attribution and file hash. Import does not fetch data.

## 3. Deterministic metrics

| Method | Definition | Pass rule |
|---|---|---|
| exact_match | string equality after trimming | score = 1 or 0 |
| normalized_exact_match | lowercase, strip punctuation and articles, squeeze spaces | score = 1 or 0 |
| token_f1 | token multiset F1 after normalization | pass if F1 ≥ 0.5 |
| numeric | last number in the response vs reference, tolerance 1e-6 relative | score = 1 or 0 |
| json_schema | code-fence stripped, parsed, validated with jsonschema | score = 1 or 0 |
| instruction_constraints | fraction of constraints satisfied (word/sentence/line counts, include/exclude terms, casing, punctuation, prefix/suffix) | pass if all satisfied |

Numeric extraction uses the last number in the response. This favours final answers over
intermediate working, but it can be wrong when a response ends with an unrelated number. Check
failures in the individual results table.

## 4. Execution

- Requests run concurrently up to `concurrency`. Each request has `timeout_s`. Errors and timeouts
  retry up to `max_retries` with exponential backoff.
- Every attempt counts against `max_requests`. Before each new pair starts, the budget guard checks
  request and estimated-cost limits. If a limit is reached, the pair is stored as `skipped_budget`.
- Each response is written to SQLite as soon as it completes, so a crash loses at most the
  in-flight requests.
- Resume reruns every pair not stored as `ok`.

## 5. LLM judging

- The rubric covers correctness, relevance, completeness, groundedness and instruction adherence,
  each scored 1–5 with an explanation and evidence.
- Output must match the schema: all criteria present, integer scores in range, and valid JSON. A
  response that fails validation is stored as `invalid`. Nothing is guessed.
- The candidate is wrapped in delimiters. The prompt says candidate text is untrusted. The closing
  delimiter is removed from the candidate text.
- Judge scores live in their own table. Judge scores never overwrite deterministic results.

### Known judge biases

- **Position bias.** Judges favour the first or second response. Pairwise comparisons run each
  pair in both orders. A verdict that flips with order is counted as position-dependent.
- **Verbosity bias.** Judges tend to prefer longer answers. Constrained-length tasks and
  completeness criteria can reward padding. Check length against scores on a sample.
- **Self-preference.** A judge model may favour outputs from its own family. Use a judge from a
  different family than the evaluated models, or report results with and without the judge.
- **Leniency and anchoring.** Scores cluster and anchor to the rubric examples. Calibrate on
  human-labelled items before trusting absolute scores.

The mock judge is a lexical heuristic and has none of these properties. It validates plumbing only.

## 6. Human review

- The queue is built from deterministic failures, plus a deterministic hash-based sample (default
  5 %). Sampling by hash keeps the selection reproducible.
- A review requires a reviewer name, a 1–5 score for each criterion, a label (pass, fail or unsure)
  and an optional annotation. Items must be in the queue.
- Judge-human agreement is computed on items reviewed by both. Scores are binarized at ≥ 4. Kappa
  is reported with percent agreement and mean absolute difference. With few items, these
  estimates are unstable.

## 7. Statistics

See the statistical methodology section in the README for the list of methods. The key rules are:

- **Undefined stays undefined.** An SD with n < 2, or kappa when chance agreement is 1, is `null`.
- **Paired tests need aligned cases.** Models are compared only on case IDs present for both.
- **Conservative accuracy.** Missing responses count as incorrect. Scored-only accuracy is reported
  next to it, and the warnings list how many items were missing.
- **Multiple comparisons.** Holm-adjusted p-values are used across pairs.
- **Significance is not importance.** Each comparison reports statistical significance and whether
  the difference exceeds the 5-point practical margin. A non-significant difference is reported as
  "does not show equivalence".

## 8. What this does not establish

- Real model quality. Mock results are simulated.
- Generalization beyond the dataset's coverage.
- Cost or latency under production load. Latency is wall-clock from the caller, and cost is an
  estimate from configured prices.
- Robustness to prompt variations, adversarial inputs or contamination of public benchmarks.
