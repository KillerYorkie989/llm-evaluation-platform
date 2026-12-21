# Dataset audit: original-dev (89) and original-heldout (26), v1.0.0

**Scope:** lightweight, deterministic audit of the 115 project-authored items. Reproduce with
`uv run python scripts/audit_dataset.py` (or `--json`). The same logic is pinned by
`tests/test_dataset_audit.py`.

**Decision:** the frozen v1.0.0 datasets were **not changed**. The brief forbids expanding the
dataset or tuning against held-out outcomes, and the live plan depends on the 26-item held-out
set. The findings below are recorded for a future version (see *Recommended v1.1.0 changes*).

## Summary of findings

| Check | Result |
|---|---|
| Total items; per-split | 115; dev 89, held-out 26 |
| Duplicate case IDs | **None** |
| Exact duplicate prompts | **1 pair**: `math-006` (dev) and `math-024` (held-out), both "What is the average of 42, 42, 42, and 42?" |
| Normalized duplicate prompts | Same single pair |
| Near-duplicates (token Jaccard ≥ 0.6, prompt + context) | **92 pairs**, 36 of them across dev and held-out |
| Expected-answer validity (per item's own metric) | **0 problems**. Numeric answers parse, JSON answers validate against their schema, and instruction reference answers satisfy their constraints |
| Grounded answers not verbatim in context | 2: `grounded-012` (composed from "2.5" and "degrees Celsius") and `grounded-015` (negated answer). Both are supported by the context, but a verbatim test would miss them |
| Provenance | All 115 `origin=original`, `license=project-original`, attribution present, **0** marked as standardized benchmark items |
| Category counts | math 30, logic 20, factual 20, instruction 15, structured JSON 15, grounded 15 |

## Findings in detail

### 1. Exact duplicate across the split boundary (held-out leak)

`math-006` (dev) and `math-024` (held-out) are identical. The expected answer is 42 in both
cases, so they are consistent. The cause is the average-template fallback in
`datasets/seed.py`, which can produce four equal values. Effect:

- The held-out set has one item that a model could have seen during development, so it
  overstates the independence of the held-out set by one item out of 26 (about 4 %).
- The item is also trivially easy (all values equal). It inflates the mathematical category
  slightly.

### 2. Template near-duplicates

The 92 near-duplicate pairs fall into three generator families:

| Family | Near-duplicate pairs (≥ 0.6) | Cross-split |
|---|---|---|
| math (templated word problems) | 41 | 18 |
| JSON extraction (three templates × five values) | 30 | 12 |
| logic (chain puzzles and syllogisms) | 21 | 6 |

These are structural similarities from shared templates, not copied content. They still matter
for held-out claims. A model that learns the template can do well on the held-out split without
general ability. The 11 JSON pairs at Jaccard ≥ 0.8 are the strongest case.

### 3. Expected-answer consistency

- The audit confirms that each expected answer is valid under its own metric.
- It does **not** independently recompute the math answers or adjudicate factual answers. The
  math answers come from the generator's arithmetic, and the generator's logic was checked by
  unit tests only for integrality. Factual answers were written by the project author and have
  not been reviewed by a subject-matter reviewer.

### 4. Provenance

Provenance is consistent: every item has an origin, license, attribution and version. No item is
labelled as a standardized benchmark. Public-benchmark items would need `origin=public_benchmark`
and a source hash, which the GSM8K importer records. None were imported.

## Limitations of this audit

- Near-duplicate detection is token-set Jaccard on normalized text. It finds template overlap and
  near-copies, not paraphrases or semantic duplicates.
- It does not test whether a real model has seen these items. Contamination checks need model
  access or public-benchmark tooling that this project does not have.
- The held-out set has only 26 items. One duplicate is 4 % of it, and the confidence intervals in
  the reports are already wide.
- Factual correctness has not been adjudicated by independent reviewers.

## Recommended v1.1.0 changes (not made)

1. Replace `math-024` with a non-degenerate average item, and check that no held-out prompt
   matches any dev prompt.
2. Vary the JSON and logic templates (different field sets, names and sentence structures) to
   reduce template overlap across splits.
3. Have an independent reviewer check each factual and grounded answer.
4. Add a public-benchmark held-out subset (for example GSM8K, with its license and hash), if
   the live benchmark needs more than 26 items. See *Sample size* in `docs/live-benchmark-plan.md`.

Any such change alters the dataset content hash, so it must be released as a new version. Results
produced under v1.0.0 must not be compared directly with v1.1.0 results.
