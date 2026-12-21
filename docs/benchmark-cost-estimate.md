# Project 1 live benchmark: cost estimate

**Status: estimate only. No live request has been made.** Prices are the values you provided
(verified December 21, 2026, standard short-context requests). Account-specific model availability is
unverified.

## 1. Budget

| Control | Limit |
|---|---|
| Combined estimated ceiling (smoke + generation + judge, one budget group) | **$1.00** |
| Per-provider estimated ceiling (OpenAI, Anthropic) | **$0.50 each** |
| Request cap (smoke + generation + judge) | **78** |

The estimated ceilings are scheduling controls. They are not billing guarantees. Set provider-side spend
limits on both accounts as well.

## 2. Prices

| Provider | Model identifier | Input $/M tokens | Output $/M tokens |
|---|---|---|---|
| OpenAI | `gpt-6-luna` (reasoning effort `low`) | 0.10 | 0.50 |
| Anthropic | `claude-haiku-5-5` (no extended thinking) | 0.10 | 0.50 |

Both judge entries use the same identifiers and prices as their candidate models.

## 3. Planned requests

| Phase | Requests | Notes |
|---|---|---|
| Smoke test, OpenAI | 1 | One development case |
| Smoke test, Anthropic | 1 | One development case |
| Generation, OpenAI | 26 | All held-out cases |
| Generation, Anthropic | 26 | All held-out cases |
| Rubric judge | 12 | 6 sampled cases × 2 candidates; 6 assigned to each judge |
| Pairwise judge, original order | 6 | 6 sampled comparisons; judge alternates by comparison |
| Pairwise judge, reversed order | 6 | Same judge as the original order |
| **Total** | **78** | Equal to the request cap |

## 4. Worst-case estimated cost (the figure the runtime reserves)

Computed by `llm-eval run ... --dry-run` on the actual dataset prompts. Each request is reserved at:
input tokens = prompt characters ÷ 3 (deliberately high), plus the output limit (512 for generation,
1024 for rubric judging, 256 for pairwise judging). Reasoning tokens count toward the output limit
because `max_completion_tokens` bounds them.

| Provider | Generation (26 requests) | Judge calls run by this provider | Smoke (1 request) | Main + smoke worst case | Per-provider cap |
|---|---|---|---|---|---|
| OpenAI | $0.006860 | $0.005399 (judge `gpt-6-luna`, rubric + pairwise share) | $0.000264 | **$0.012523** | $0.50 |
| Anthropic | $0.006860 | $0.005396 (judge `claude-haiku-5-5`, rubric + pairwise share) | $0.000264 | **$0.012520** | $0.50 |
| **Combined** | **$0.013720** | **$0.010795** | **$0.000528** | **$0.025043** | **$1.00** |

Judge calls are assigned to the judges in a balanced way (§3), so each judge runs about half of the judge
calls. The two judge columns therefore show each judge's share, not an extra charge.

Reconciliation: the main configuration's dry-run reports `worst_case_estimated_cost_usd 0.024516` (generation
$0.013720 + judge $0.010795). Adding the two smoke tests ($0.000528) gives **$0.025043**. Each provider's
main-run total in the dry-run output is $0.012259 (OpenAI) and $0.012256 (Anthropic).

## 5. Typical-case estimate (informational, not a cap)

Input tokens use the actual held-out prompts (characters ÷ 4), with the system prompt included.
Output lengths are **assumptions, not measurements**: 150 tokens per generation, 350 per rubric judgment,
and 60 per pairwise judgment.

| Item | Typical estimate |
|---|---|
| Generation, per provider | $0.0021 |
| Judge, both judges combined | $0.0035 |
| **Combined typical** | **≈ $0.0077** |

The typical estimate is below the worst case because real outputs are shorter than their limits. The
worst case is the number that governs spending.

## 6. Unknowns that could change the estimate

- **Actual token counts.** The dry-run uses prompt characters. Tokenizers differ, and this is not an
  exact count. The reservation's ÷3 factor exists to absorb this.
- **Reasoning tokens.** Reasoning-capable models bill reasoning tokens as output. The output cap bounds
  them, so the worst case already covers this. If the cap truncates the answer, the adapter records an
  error and does not retry (`max_retries = 0`).
- **Failed-but-billed requests.** A failed call is charged at its ceiling, as a conservative assumption.
- **Price or model changes.** Prices and identifiers were supplied by you as of December 21, 2026.
  Model availability on your accounts has not been verified.
- **Cached or batched pricing.** Not modelled. The estimate assumes standard pricing.

## 7. What the budget does not do

It does not stop a request that is already in flight from being billed. It does not know your account's
remaining credit balance. It does not change the provider's own limits. Use the provider dashboards to
confirm balances before and after any run.
