# LLM Evaluation & Benchmarking Platform

A deterministic-first platform for evaluating and comparing LLM outputs. It covers versioned datasets,
multi-provider execution with request and cost controls, deterministic and LLM-judge scoring, blind
human review, and statistical comparison. A FastAPI service and a Streamlit dashboard sit on a SQLite store.

**Project 1 is complete.** One live experiment compared two models on a 26-case held-out set and a
12-response human review. The results are exploratory. See [the research report](docs/research-report.md).

**Status:** 122 tests and lint pass. A live benchmark was executed once (78 requests, USD 0.0037 estimated
spend, 0 failures). Live mode is now disabled. The public dashboard runs without keys and makes no live calls.
Verification and release status: [docs/release-readiness.md](docs/release-readiness.md).

## Project 1 results at a glance

| | `gpt-6-luna` | `claude-haiku-5-5` |
|---|---|---|
| Conservative accuracy (26 held-out cases) | **0.846** (22/26), Wilson 95% [0.665, 0.938] | **0.654** (17/26), Wilson 95% [0.462, 0.806] |
| Median latency | 1,120 ms | 551 ms |
| Generation cost per response | USD 0.0000155 | USD 0.0000236 |

- **Primary test (McNemar exact, pre-specified):** p = 0.0625, not significant at α = 0.05. The 5-point
  practical margin is exceeded in favour of `gpt-6-luna`, but the result does not establish superiority or equivalence.
- **Secondary test (paired bootstrap):** 95% interval [−0.284, −0.019]. It disagrees with the primary test, so it is not the reported result.
- **Scoring artifacts:** most of the factual-category gap comes from normalized exact match and a subscript
  normalization defect. It is not a capability difference.
- **Human review (one reviewer, 12 responses):** human and judge scores match exactly on 54 of 60 criterion
  pairs (90.0%) and within one point on 55 (91.7%). Chance-corrected agreement is undefined or not positive.
- **Judge ceiling:** 59 of 60 rubric scores are 5, so the judge cannot rank quality in this configuration.

Read the disclosures in section 12 of the research report before quoting any of these numbers.

## Screenshots

Captured from the public, read-only dashboard (`docs/screenshots/public/`). Each is a full-page capture of one section.

| Section | Screenshot |
|---|---|
| Dashboard overview | ![Overview](docs/screenshots/public/overview.png) |
| Model comparison and evaluation results (historical) | ![Historical benchmark](docs/screenshots/public/historical.png) |
| Human–judge agreement | ![Human-judge agreement](docs/screenshots/public/human_agreement.png) |
| Mock demonstration (labelled simulated) | ![Mock demonstration](docs/screenshots/public/mock_demo.png) |
| Method and limitations | ![Method and limitations](docs/screenshots/public/method.png) |

The statistical analysis appears in the historical view (McNemar, bootstrap, and sensitivity results).

## Live public dashboard

The public deployment is a separate entry point, `src/llm_evaluation_platform/dashboard/public_app.py`.
It reads only sanitized aggregate files and never opens the owner database, reads `.env`, or builds a live provider.
It needs no API keys. Deployment instructions are in [docs/release-readiness.md](docs/release-readiness.md#10-publication-and-deployment-instructions).

## Local installation

```bash
uv sync                      # Python 3.13, locked dependencies
uv run pytest -q            # test suite, no network calls
uv run ruff check src scripts tests && uv run ruff format --check src scripts tests
```

## Reproducing the analysis

The human-judge analysis reads the local SQLite store and writes two outputs: a private file that may
contain reviewer identity and judge text, and a sanitized public aggregate.

```bash
uv run python scripts/analyze_human_agreement.py   # reads data/evals.db (local only); makes no API calls
```

The historical benchmark is not re-run. Re-running it would make new paid requests, which this project does not do without explicit approval.

## Architecture and technical stack

- **Language and tooling:** Python 3.13, uv, pytest, ruff, Playwright (screenshots and browser checks), Chromium.
- **Interfaces:** FastAPI service (`/docs`), Streamlit dashboard (local, full), Streamlit public dashboard (read-only).
- **Storage:** SQLite (stdlib). Automated scores, judge scores, human reviews, and budget data are stored in separate tables.
- **Statistics:** Wilson intervals, McNemar exact test, Holm correction, paired bootstrap, Cohen's h and d, and
  weighted and unweighted kappa (undefined values are reported as undefined, never as 0).

## Quick start (no API keys)

```bash
uv sync                                  # Python 3.13, locked dependencies
uv run llm-eval seed                     # writes data/datasets/*.json|csv and stores them
uv run llm-eval demo --split dev         # deterministic mock experiment; prints a JSON summary
uv run pytest -q                         # 122 tests, no network calls
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
```

Start the API (interactive docs at http://localhost:8000/docs):

```bash
uv run uvicorn llm_evaluation_platform.api.app:create_app --factory --port 8000
```

Start the dashboard (http://localhost:8501):

```bash
uv run streamlit run src/llm_evaluation_platform/dashboard/app.py
```

Click **Run mock demonstration** on the Overview page, then explore the other sections. Every mock
result is labelled as simulated.

Regenerate the public-dashboard screenshots and browser verification (Chromium via Playwright, a development dependency).
This runs with no API credentials and blocks all non-local network requests:

```bash
uv run playwright install chromium       # once
uv run python scripts/verify_public_app.py
```

The older mock-workflow capture (`scripts/capture_screenshots.py`) drives the local app and is kept for development only.

## Running an experiment from a configuration file

`llm-eval run` validates a JSON experiment configuration and executes it. Nothing is sent until you
ask it to.

```bash
uv run llm-eval run config/live-benchmark.example.json --dry-run   # validate and estimate
uv run llm-eval run <config.json>                                  # execute (mock or live)
uv run llm-eval run <config.json> --experiment-id <id>             # resume
uv run llm-eval enqueue-review <id> --sample-rate 0.15             # queue for human review
uv run llm-eval report <id> --format json --out report.json        # export
uv run llm-eval report <id> --format csv --out rows.csv
```

The example file is a **template**. Its model IDs and prices are placeholders, so a dry-run rejects
it until you fill them in. It contains no credentials. Keys come from environment variables only.

## Architecture

```
src/llm_evaluation_platform/
  datasets/        Versioned schema (provenance, splits), CSV/JSON I/O, seed generator,
                   GSM8K importer (local file), audit
  providers/       ModelProvider interface, normalized response, shared call path with retries,
                   timeouts and budget reservation; mock provider; live adapters; live gate
  orchestration/   ExperimentConfig (incl. JudgeConfig), BudgetLedger, batch runner, resume,
                   dry-run estimator
  scoring/         Deterministic metrics and instruction-constraint checks
  judging/         Rubric schema, mock judge, live rubric and pairwise judges, blind
                   order-reversed pairwise comparison, judge runner
  review/          Human review queue and validated submissions
  stats/           Wilson CIs, paired bootstrap, McNemar, effect sizes, kappa, Holm
  persistence/     SQLite (stdlib); automated, judge, human and budget data stored separately
  reporting.py     Reports, judge-human agreement, pairwise consistency, CSV/JSON export
  cli.py           seed, demo, validate, import-gsm8k, run, report, enqueue-review
  api/             FastAPI endpoints
  dashboard/       Streamlit app with the eight required sections
scripts/           capture_screenshots.py (Playwright), audit_dataset.py
config/            live-benchmark.example.json (template)
```

## Request and cost controls

Generation, rubric-judge and pairwise-judge requests, and every retry, draw from **one**
`BudgetLedger` per experiment:

- **Reserve before dispatch.** Each attempt reserves one request and a worst-case cost ceiling under
  a lock. Concurrent in-flight requests therefore cannot jointly exceed the limits.
- **Ceiling.** Input is estimated from characters (÷ 3, deliberately high), and output is
  `max_output_tokens`.
- **Settle.** On success, the reservation is charged with the actual estimate. On failure or timeout,
  it is charged at the ceiling, because a failed call may still be billed.
- **Refused.** A refused request is not sent. It is stored as `skipped_budget`, never silently
  dropped.
- **Recorded per kind.** Generation, judge and pairwise usage are reported separately and persisted,
  and a resumed experiment continues from its recorded totals.
- **Live pricing required.** A live model without `input_price_per_mtok` and
  `output_price_per_mtok` is rejected at configuration time.

**Estimated limits are not guaranteed provider billing limits.** Estimates come from the prices you
configure. Cached tokens, pricing tiers, batch discounts and provider accounting can all differ. Set
a provider-side spending limit as well. Requests already in flight when a limit is reached can still
complete, although each one was reserved before it was sent.

## Mock vs live

| | Mock | Live |
|---|---|---|
| Providers | `mock` (seeded simulation) | `openai`, `anthropic`, `gemini` |
| Enabled by | default | `LLM_EVAL_ENABLE_LIVE=true` plus the provider key |
| Judges | lexical mock judge (default; no requests) | live rubric and pairwise judges, budget-reserved |
| Labelled | `mode=mock` in every table, report and screen | `mode=live` |
| Network | none | yes, paid |

Mock results demonstrate the pipeline. They are not measurements of any model.

## Live judging

A live judge is configured in the experiment file (`judge.judge_kind = "llm"`). It needs a live model
entry with prices. The rubric judge scores each sampled response on five criteria, and its output
must match the schema exactly, or the item is recorded as `invalid`. The pairwise judge is blind: it
sees only "Response A" and "Response B", and each pair is judged in both orders. A verdict that
depends on position is counted as inconsistent. The candidate text is always treated as untrusted
data.

## Evaluation methodology

Summary (details in [docs/evaluation-methodology.md](docs/evaluation-methodology.md)):

- Identical cases go to every model, with a configurable system prompt.
- Deterministic metrics come first. Judges are a separate, secondary signal.
- Missing and failed responses are stored explicitly. Accuracy is reported two ways: over scored
  items, and conservatively, where a missing response counts as incorrect.

## Statistical methodology

- Proportions: Wilson score intervals (α = 0.05).
- Model differences: paired tests only, on aligned case IDs. McNemar (exact below 25 discordant
  pairs) and a paired percentile bootstrap.
- Effect sizes: Cohen's h for proportions, paired Cohen's d for scores.
- Multiple comparisons: Holm correction across pairs.
- Significance and a 5-percentage-point practical margin are reported separately. A non-significant
  result is never reported as equivalence.
- Judge-human agreement: percent agreement and kappa, on criterion scores binarized at ≥ 4, and on
  pass/fail labels against judge correctness. Kappa is `null` when chance agreement is 1.

## Data handling

- All data lives in a local SQLite file (`LLM_EVAL_DB`, default `data/evals.db`, git-ignored).
- Dashboard and API sessions are separated by the `X-Session-ID` header. This is **isolation, not
  authentication**.
- Original items are project-authored (`origin: original`). Public benchmark items keep source,
  license, attribution and the SHA-256 of the local source file.
- Prompts and responses are stored in plaintext. Do not evaluate data you may not send to a provider.
- Provider exception text is reduced to the exception type before it is stored, so keys echoed in
  error messages are not persisted.

## Dataset audit

`uv run python scripts/audit_dataset.py` checks duplicate IDs, exact and normalized duplicate
prompts, near-duplicates across splits, expected-answer validity and provenance. The findings,
including one held-out leak (`math-024` duplicates `math-006`), are in
[docs/dataset-audit.md](docs/dataset-audit.md). The frozen v1.0.0 dataset was not changed.

## Known limitations

- The live benchmark was executed once, on 26 cases per model. Live calls still require explicit approval for any new run.
- The mock judges are lexical heuristics. They validate plumbing and are not quality measures.
- Mock accuracies are configuration values, not results.
- Only GSM8K has a public-benchmark importer. MMLU and TruthfulQA are not implemented.
- The original held-out set has 26 items, so intervals are wide. It also contains one cross-split duplicate.
- One human reviewer scored 12 responses. The judge is near its ceiling and cannot rank quality.
- Estimated cost limits cannot enforce a billing cap.
- SQLite is single-writer. Session isolation is not authentication.
- Docker has been written but not built here, because Docker is not installed on this machine. CI
  has not been run on GitHub.

See [docs/implementation-report.md](docs/implementation-report.md),
[docs/final-qa-report.md](docs/final-qa-report.md) and [docs/live-benchmark-plan.md](docs/live-benchmark-plan.md).
