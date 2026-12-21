# Final QA report

**Scope:** corrective pass following `docs/codex-review.md`. No live API requests were made. Nothing
was published, pushed or deployed. All numbers below come from commands run on the final code in
this session.

## 1. Defects and findings addressed

| Review finding | Status | What changed | Evidence |
|---|---|---|---|
| **High:** configurable judge calls bypass the experiment budget | **Fixed** | All generation, rubric, pairwise and retry requests now reserve one request and a worst-case cost ceiling on one shared `BudgetLedger` before dispatch (`orchestration/budget.py`) | `tests/test_live_judges.py` (4 regression tests: request cap, cost cap, retries, concurrent reservations) |
| **High:** live pairwise judge missing | **Implemented** | `LLMPairwiseJudge`: blind (`Response A`/`Response B`, no model names), order-randomized with reversed-order comparison, strict JSON `{winner, justification}` validation (unknown keys and bad winners rejected) | `test_pairwise_live_judge_is_blind_reversed_and_strict`, `test_invalid_pairwise_output_is_recorded_as_invalid` |
| **High:** live execution interface unverified | **Fixed and verified** | `llm-eval run CONFIG [--dry-run] [--experiment-id]`, `llm-eval report`, `llm-eval enqueue-review`; live gate; schema-validated config | `tests/test_cli.py` (7 tests), commands in §4 |
| **High:** browser verification not done | **Done** | Chromium drives the Streamlit app through the full mock workflow; five screenshots captured | §3 |
| **Medium:** pricing missing silently becomes zero cost | **Fixed** | Live models must declare both prices; config is rejected otherwise. Mock models may omit prices, and their cost stays unknown (never zero) | `test_live_model_without_prices_is_rejected_at_config_time`, `test_missing_prices_produce_unknown_cost_not_zero` |
| **Medium:** dataset audit not performed | **Done** | Deterministic audit module and script; findings in `docs/dataset-audit.md`. One held-out leak found and documented, not changed (frozen dataset) | `tests/test_dataset_audit.py` |
| **Medium:** blind review not truly blind | **Fixed** | The review selector showed the model key. It now shows only item position and queue reason | `dashboard/app.py`; reflected in screenshot `human-review.png` |
| **Medium:** judge-human agreement lacked label comparison | **Added** | Pass/fail label agreement (judge correctness ≥ 4 vs human label) with kappa, alongside criterion agreement | `reporting.judge_human_agreement` |
| **Low:** position consistency not reported as a rate | **Added** | `position_consistency_rate`, plus counts of refused and invalid pairwise judgments | `reporting.pairwise_summary` |
| Low: MMLU and TruthfulQA importers absent | Not addressed (out of scope) | Only GSM8K has an importer | — |
| Low: Docker build, hosted CI | **Not verified** | Docker is not installed on this machine. CI was not run on GitHub | §5 |
| Medium: cost limits are estimates | Documented | Limits are scheduling controls over estimates, not billing guarantees | README, `docs/live-benchmark-plan.md` §6 |
| Medium: sessions are not authentication; SQLite is single-writer | Unchanged | Documented | README limitations |

## 2. Test and lint results

| Check | Command | Result |
|---|---|---|
| Full test suite | `uv run pytest -q` | **94 passed** (was 77 in the review; 73 before that) |
| Lint | `uv run ruff check src tests scripts` | **All checks passed** |
| Format | `uv run ruff format --check src tests scripts` | **47 files already formatted** |
| Compilation | `uv run python -m compileall -q src/llm_evaluation_platform scripts tests` | **Passed** |
| Dataset audit | `uv run python scripts/audit_dataset.py` | 115 items, 0 duplicate IDs, 1 exact duplicate prompt pair (documented), 0 expected-answer problems |

No test makes a network request. The live judge tests use a fake provider.

## 3. Mock benchmark and browser verification

### 3a. CLI mock benchmark

| Split | Command | Status | Responses | Requests |
|---|---|---|---|---|
| held-out (26 cases) | `uv run llm-eval demo --split heldout` | completed_with_failures | 71 ok, 7 simulated errors | 92 |
| dev (89 cases) | `uv run llm-eval demo --split dev` | completed_with_failures | 245 ok, 22 simulated errors | 311 |

The simulated errors come from configured mock failure rates. They are recorded as missing
outcomes, not dropped. Mock results are simulated and are not model performance.

### 3b. FastAPI

Started with `uvicorn llm_evaluation_platform.api.app:create_app --factory --port 8010`:

| Request | Status |
|---|---|
| `GET /health` | 200 |
| `GET /datasets` | 200 |
| `GET /datasets/original-heldout` | 200 |
| `GET /experiments` | 200 |
| `POST /demo/run` (held-out) | 201 |

### 3c. Streamlit in Chromium (Playwright, headless)

`uv run python scripts/capture_screenshots.py` starts its own Streamlit server with a temporary
database and drives the workflow:

1. Overview: runs the mock demonstration (dev split) through the UI. The page shows the result and a
   **MOCK RESULTS** warning.
2. Model Comparison: confirms the accuracy table, confidence intervals and pairwise section, each
   under a **MOCK RESULTS** banner.
3. Individual test results and failed test cases: captured.
4. Human Review: enters a reviewer name, submits a review, and waits for the agreement output to
   update (`n = 1`).
5. Statistical Analysis: Holm-adjusted results captured.
6. Reports and Exports: downloads the JSON report, parses it, and checks that its mode is `mock`.
   Result: `ok: 3 models, status=completed_with_failures`.

Dataset selection and experiment configuration were exercised by the test suite and the API. They
were not separately scripted in the browser. The Evaluation Execution page was not clicked through
in the browser.

**Screenshots (all show mock results, labelled):**

- `docs/screenshots/dashboard.png`
- `docs/screenshots/model-comparison.png`
- `docs/screenshots/evaluation-results.png`
- `docs/screenshots/human-review.png`
- `docs/screenshots/statistical-analysis.png`

## 4. Verified CLI commands

All of these were run in this session:

```bash
uv run llm-eval seed
uv run llm-eval validate data/datasets/original-heldout.json
uv run llm-eval demo --split heldout
uv run llm-eval run config/live-benchmark.example.json --dry-run   # exit 2: placeholders rejected
```

With a filled copy of the template, containing test-only model IDs and placeholder prices (not
real), and kept outside the repository:

```bash
uv run llm-eval run <filled-copy>.json --dry-run      # exit 0; no requests sent
#   generation_requests_max 78, judge_requests_max 40, total 118
#   worst_case_estimated_cost_usd 0.208236 at $1/$2 per million tokens (test-only prices)
env -u LLM_EVAL_ENABLE_LIVE uv run llm-eval run <filled-copy>.json   # exit 3; nothing sent
```

Covered by tests (`tests/test_cli.py`) with mock models only: a full run, resume with
`--experiment-id` (completed items are not repeated and budget totals carry over), a refused resume
when the configuration changed (exit 1), `report` as JSON and CSV, `enqueue-review`, and the
unknown-experiment error (exit 2).

## 5. Checks not executed

- **Docker build:** Docker is not installed on this machine, so the image was not built. The
  `Dockerfile` is unverified.
- **GitHub Actions:** the workflow file exists but has not been run on GitHub.
- **Live provider calls:** not made. The OpenAI, Anthropic and Gemini adapters have not been run
  against real APIs. SDK compatibility is unverified.
- **Interactive dashboard sections:** the Evaluation Execution and Dataset Management pages were not
  exercised in the browser.

## 6. Request and cost estimates for the live plan (not executed)

From `docs/live-benchmark-plan.md`, with `max_retries = 0`:

| Track | Requests (maximum) |
|---|---|
| Generation: 26 cases × 3 providers | 78 |
| Rubric judge: 8 sampled cases × 3 providers | 24 |
| Pairwise judge: 8 cases × 2 orders (one pair) | 16 |
| **Total** | **118** |

Cost is `Σ ceiling(model, prompt chars, max_output_tokens)` over these requests. The estimate must
use current prices from the provider's pricing page, and no prices are filled in here. Set
`max_estimated_cost_usd` to at least the dry-run worst case, because the ledger refuses requests
whose ceiling would exceed the cap.

## 7. Remaining limitations

- Live adapters are unverified against real APIs, and live calls were not made.
- The mock judge and mock pairwise judge are lexical heuristics. They validate plumbing only.
- Cost limits are scheduling controls over estimates. They cannot enforce a provider billing cap.
  A failed request is charged at its worst-case ceiling, because it may still be billed.
- The dataset has 26 held-out items. One item is duplicated from dev (`math-024`), and 36 near-
  duplicate pairs cross the split boundary (`docs/dataset-audit.md`). The frozen v1.0.0 set was not
  changed.
- Judge bias: the Gemini judge is also a candidate, so its rubric scores carry self-preference risk.
- Session isolation is not authentication. SQLite is single-writer.
- MMLU and TruthfulQA importers are not implemented.
- Budget state persists per experiment. Raising a limit on resume changes the configuration hash,
  so resume is rejected. Start a new experiment instead.

## 8. Readiness

**Controlled live evaluation: not ready.** The code path is implemented and guarded, but the live
adapters have never run against real APIs. Before approval, the following should be confirmed in a
small, approved smoke test: one request per provider, with the cost measured. Approval, keys and
current prices are also required. The live plan is ready to review, but it is not approved.

**Portfolio deployment: ready for a local demonstration, not for hosted deployment.** The mock
workflow, API, dashboard, tests and screenshots are verified locally. Hosted deployment depends on
the unverified Docker image and CI workflow, and it is out of scope for this pass.
