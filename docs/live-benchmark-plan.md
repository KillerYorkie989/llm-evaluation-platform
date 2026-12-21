# Live benchmark plan: Project 1 (OpenAI vs Anthropic, held-out set)

**Status: PREPARED, NOT APPROVED, NOT EXECUTED.** No live request has been made. Execution needs your
explicit approval. Until then, live mode stays disabled, and the commands below are for reference.

## 1. Question and hypotheses

Do `gpt-6-luna` (OpenAI) and `claude-haiku-5-5` (Anthropic) differ in accuracy on the 26 held-out cases,
under identical prompts and deterministic scoring? A secondary question: do two LLM judges agree with
the deterministic scores and with human reviewers?

- **H0 (primary):** paired accuracy difference between the two providers is zero.
- **H1:** it is not zero.
- Two-sided α = 0.05. Practical margin: 5 percentage points. A non-significant result is reported as
  "does not show equivalence", never as "same".

With 26 items, power is low. A large difference is needed to reach significance. Results are exploratory.

## 2. Configuration files

| File | Purpose |
|---|---|
| `config/live-benchmark.openai-anthropic.json` | Main run: 26 held-out cases, both providers, judging |
| `config/live-smoke.openai.json` | Smoke test: one development case, OpenAI only |
| `config/live-smoke.anthropic.json` | Smoke test: one development case, Anthropic only |
| `config/live-benchmark.example.json` | Template with placeholders. Rejected by validation until filled |

The three runnable files share one **budget group** (`p1-openai-anthropic-2026-12`), so smoke tests,
generation and judging count toward one combined ceiling.

## 3. Models, prices and settings (as supplied)

| Setting | OpenAI | Anthropic |
|---|---|---|
| Model identifier | `gpt-6-luna` | `claude-haiku-5-5` |
| Input / output price | $0.10 / $0.50 per M tokens | $0.10 / $0.50 per M tokens |
| Reasoning | `reasoning_effort: low` | Not enabled (SDK/model default) |
| Output limit (generation) | 512 tokens (`max_completion_tokens`, covers reasoning) | 512 tokens (`max_tokens`) |
| SDK retries | Disabled (`max_retries=0`) | Disabled (`max_retries=0`) |
| Application retries | 0 | 0 |
| Temperature / seed | Not set (provider defaults) | Not set (provider defaults) |
| System instruction | Same fixed text for both (see the config) | Same fixed text |

Prices were supplied as verified on December 21, 2026, for standard short-context requests. Model
availability on your accounts is **unverified**. The smoke tests are the first check of both identifiers
and of the `reasoning_effort` parameter.

The system instruction was fixed before any run and is not tuned on held-out results.

## 4. Judges

- **Rubric judge (5 criteria, strict JSON), 12 requests:** 6 sampled cases × 2 candidate providers. Items
  are assigned to the two judges in a fixed round-robin, so each judge scores 6 items.
- **Pairwise judge (OpenAI vs Anthropic), 12 requests:** 6 sampled cases, each compared once in each
  presentation order. Each comparison uses one judge for both orders. Judges alternate across comparisons,
  so each judge handles 3 comparisons.
- Blind: the judge sees only "Response A" and "Response B".
- Judge output limits: 1024 tokens (rubric), 256 tokens (pairwise).
- Case sampling is deterministic (hash-ranked case IDs, fixed salt). Human-review selection uses seed
  `20261221`.

**Self-preference bias (recorded, not corrected):** each judge is also a candidate. Rubric items judged by
`gpt-6-luna` on OpenAI outputs, and items judged by `claude-haiku-5-5` on Anthropic outputs, may favour
their own family. Compare per-judge score distributions in the report, and treat any gap as a possible
self-preference effect.

**Position bias:** measured through the reversed-order design. The report gives the position-consistency
rate.

## 5. Request counts (maximum, `max_retries = 0`)

| Phase | Requests |
|---|---|
| Smoke test, OpenAI | 1 |
| Smoke test, Anthropic | 1 |
| Generation, OpenAI (26 cases) | 26 |
| Generation, Anthropic (26 cases) | 26 |
| Rubric judge | 12 |
| Pairwise judge, original order | 6 |
| Pairwise judge, reversed order | 6 |
| **Total** | **78** |

The group request cap is **78**, which includes the smoke tests. If a phase is interrupted, the group
counter carries over. Resume uses the same configuration file.

## 6. Spending controls

- **Combined estimated ceiling: $1.00** (`max_estimated_cost_usd`), shared across all phases in the group.
- **Per-provider estimated ceiling: $0.50 each** (`max_provider_cost_usd`).
- Reservations are made before each dispatch, including retries, judge calls and in-flight requests.
- Unknown prices or missing token usage are never zero. A failed or unpriced call is charged at its ceiling.
- Worst-case estimated total: **$0.025043** (see `docs/benchmark-cost-estimate.md`). The typical-case
  estimate is about $0.0077.

These limits are estimates and scheduling controls. They are **not** provider billing caps. Set
provider-side spend limits on both accounts before execution.

## 7. Preflight checks

Verified in this session (see `docs/final-qa-report.md` for the previous baseline):

- Unified generation and judge budget enforcement, with per-provider caps and budget groups.
- Live rubric and pairwise judges with blind, order-reversed comparisons and strict validation.
- CLI: `run` (dry-run, live gate, resume), `report`, `enqueue-review`.
- Tests: **104 passing**, including a network-free rehearsal of these exact configuration files.
- Keys: provider keys are read from the local `.env` file. The file is git-ignored. Keys are never printed.
  The live switch is never read from `.env`.

Commands to repeat these checks:

```bash
uv run pytest -q
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
```

## 8. Exact smoke test commands (run only after approval)

Set the live switch in the shell (not in any file), then run one smoke test per provider. Stop and report
if either fails.

```bash
export LLM_EVAL_ENABLE_LIVE=true
uv run llm-eval run config/live-smoke.openai.json --session <owner-session>
uv run llm-eval run config/live-smoke.anthropic.json --session <owner-session>
```

Expected: `"status": "completed"` with `response_counts` `{"ok": 1}` for each. If a smoke test reports
`error` or `skipped_budget`, do not proceed. The message names the cause, for example an unavailable model
or an unsupported parameter.

## 9. Exact benchmark execution commands (run only after approval and successful smoke tests)

```bash
export LLM_EVAL_ENABLE_LIVE=true
uv run llm-eval run config/live-benchmark.openai-anthropic.json --session <owner-session>
```

The command prints the experiment ID and the budget totals. **Record the experiment ID.** If the run is
interrupted, resume with the same file and ID:

```bash
uv run llm-eval run config/live-benchmark.openai-anthropic.json --session <owner-session> --experiment-id <ID>
```

Resume is refused if the file changed, and the budget counter carries over.

## 10. Human review (12 blinded reviews)

Set up the queue after the main run, using its experiment ID:

```bash
uv run llm-eval enqueue-review <MAIN_EXPERIMENT_ID> --per-model 6 --seed 20261221
```

This queues exactly 6 responses per provider. The selection is seeded, so it is the same on every run.

**Instructions for the reviewer:**

1. Start the dashboard: `uv run streamlit run src/llm_evaluation_platform/dashboard/app.py`.
2. In the sidebar, set **Session ID** to your owner session label.
3. Open **Human Review**. Items appear as "Item 1 of 12", "Item 2 of 12", and so on. Provider names are not
   shown. Do not try to find the provider from other sources.
4. For each item, read the response. Score each criterion from 1 to 5, choose a label (pass, fail or unsure),
   enter your name, and submit.
5. Judge scores are not displayed during review.
6. Complete all 12 items. Agreement appears under the form after each submission.

Response style can hint at the provider. The reviewer should still judge the content, not the style.

## 11. Report export commands

```bash
uv run llm-eval report <MAIN_EXPERIMENT_ID> --format json --out ~/secure/p1-report.json
uv run llm-eval report <MAIN_EXPERIMENT_ID> --format csv  --out ~/secure/p1-rows.csv
```

The JSON report includes: accuracy with Wilson intervals (conservative and scored-only), the paired
McNemar test with Holm adjustment, the bootstrap CI for the difference, per-category accuracy, latency,
token counts, estimated cost by provider and by kind, judge score summaries, pairwise verdicts with the
position-consistency rate, and judge-human agreement. Write exports outside the repository.

## 12. Stop conditions

- Any smoke test fails: stop and report the error.
- An error or timeout rate above 20 % for either provider: stop and review.
- The group budget refuses requests: do not raise the cap mid-run. The cap was set with approval.
- Any unexpected spending on either provider dashboard: stop, and disable live mode (unset
  `LLM_EVAL_ENABLE_LIVE`).

## 13. Remaining blockers before execution

1. **Your explicit approval** to execute paid requests.
2. **Account-level confirmation** that `gpt-6-luna` and `claude-haiku-5-5` are available to your keys. This
   is verified only by the smoke tests.
3. **Provider-side spend limits** on both accounts (recommended: below your funded balances).
4. **Prices** are as you supplied. I have not verified them against provider pages.
5. **The live adapters have never run** against real APIs. The smoke tests are the first real calls.
   Expect possible surprises in parameter names or response shapes.
6. **The reasoning parameter for `gpt-6-luna`** (`reasoning_effort: low`) is unverified. A rejection would
   appear in the first smoke test.

## 14. Limitations to state with any result

- 26 items: wide intervals. A non-significant result does not show equivalence.
- Judge results are exploratory. The pairwise comparison covers 6 items.
- Self-preference bias is present by design (each judge is a candidate).
- The held-out set has a known duplicate across splits (see `docs/dataset-audit.md`).
- Costs are estimates from the prices you supplied.
