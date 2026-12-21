# Implementation report: milestones 1.1–1.7 (mock mode), updated after the corrective pass

Status after the corrective pass. The current, authoritative QA results are in
[final-qa-report.md](final-qa-report.md). This file keeps the milestone view and the changes since the
first implementation.

## 1. Implemented features

| Milestone | Status | Notes |
|---|---|---|
| 1.1 Project initialization | Done | Python 3.13, uv, modular package, CLAUDE.md, AGENTS.md, README.md, .env.example, .gitignore. Ruff and pytest configured. |
| 1.2 Multi-provider integration | Done (mock verified) | Provider interface, normalized response schema, timeouts, bounded retries, concurrency bound, request and cost limits, explicit live gate. Live adapters for OpenAI, Anthropic and Gemini are written but **not run**. |
| 1.3 Benchmark datasets | Done | Versioned schema with provenance and splits. 115 original items (dev 89, held-out 26). CSV and JSON import and export. GSM8K importer from a local file. |
| 1.4 Evaluation pipeline | Done | Batch orchestration, SQLite persistence of responses and results, checkpoint and resume, failure recovery, explicit missing states, six deterministic metrics, CSV and JSON export. |
| 1.5 LLM judge and human review | Done (mock judge) | Rubric with five criteria, strict structured-output validation, untrusted-input delimiters, mock judge, blind order-randomized pairwise comparisons with reversed order, review queue, validated human scoring, judge-human agreement. |
| 1.6 Statistics | Done | Descriptive stats, Wilson CIs, paired bootstrap, McNemar (exact or chi-square), Cohen's h and d, Cohen's kappa, Holm correction, latency and cost summaries, missing-response reporting, significance vs practical interpretation. |
| 1.7 Dashboard and API | Done | Streamlit app with all eight sections and the required displays. FastAPI endpoints for health, datasets, experiments, results, report, CSV export, resume, judge and the mock demo. Session isolation by header. |

Additional: deterministic demonstration (`llm-eval demo`), Dockerfile, GitHub Actions CI,
`requirements.txt` exported from the lockfile, and the methodology and experiment-plan documents.

## 2. Files created

- Project: `pyproject.toml`, `uv.lock`, `requirements.txt`, `.python-version`, `README.md`,
  `CLAUDE.md`, `AGENTS.md`, `.env.example`, `.gitignore`, `.dockerignore`, `Dockerfile`,
  `.github/workflows/ci.yml`
- Package `src/llm_evaluation_platform/`: `__init__.py`, `config.py`, `cli.py`, `demo.py`,
  `reporting.py`
  - `datasets/`: `schema.py`, `loaders.py`, `importers.py`, `seed.py`
  - `providers/`: `base.py`, `mock.py`, `live.py`, `registry.py`
  - `orchestration/runner.py`
  - `scoring/`: `metrics.py`, `constraints.py`
  - `judging/`: `rubric.py`, `judges.py`
  - `review/queue.py`
  - `stats/analysis.py`
  - `persistence/db.py`
  - `api/app.py`
  - `dashboard/app.py`
- Data: `data/datasets/original-dev.{json,csv}`, `data/datasets/original-heldout.{json,csv}`
- Tests: `tests/conftest.py`, `test_datasets.py`, `test_metrics.py`, `test_stats.py`,
  `test_providers.py`, `test_pipeline.py`, `test_api.py`, `test_agreement_and_stats_report.py`
- Docs: `docs/evaluation-methodology.md`, `docs/experiment-plan.md`, `docs/implementation-report.md`

## 3. Test results

```
uv run pytest -q
94 passed (see section 9 for the corrective pass)
```

Covers dataset validation and split separation, seed determinism, constraint and schema reference
checks, CSV/JSON round trips, GSM8K importer attribution, metric known values, statistics against
known values (Wilson 8/10, exact McNemar, Holm, Cohen's kappa), mock-based provider tests, retry
and timeout behaviour, live-mode refusal, resume after failure, budget stop, config-change
rejection, blind pairwise ordering, judge validation, review persistence and validation, the API
(including session isolation and the live gate), and an end-to-end mock run. No test makes a
network call.

## 4. Lint results

```
uv run ruff check src tests      -> All checks passed!
uv run ruff format --check src tests -> files already formatted
```

Config: `select = [E, F, I, B, UP, W]`, E501 ignored because prompt text is long.

## 5. Mock evaluation results

Simulated models (seeded). These show the pipeline working, not model performance. Accuracy is
conservative: missing counts as incorrect. Wilson 95% CI in brackets.

**Dev split (89 cases):**

| Model (simulated) | Accuracy | Scored | Missing |
|---|---|---|---|
| mock-strong | 0.933 [0.861, 0.969] | 86 | 3 |
| mock-mid | 0.730 [0.630, 0.812] | 80 | 9 |
| mock-small | 0.517 [0.415, 0.618] | 79 | 10 |

Holm-adjusted McNemar p-values: mid vs small 0.007, mid vs strong 0.004, small vs strong < 0.001.
Pairwise judge (blind, both orders): 77 of 77 consistent verdicts, 0 position-dependent.

**Held-out split (26 cases):**

| Model (simulated) | Accuracy | Scored | Missing |
|---|---|---|---|
| mock-strong | 0.962 [0.811, 0.993] | 26 | 0 |
| mock-mid | 0.577 [0.389, 0.745] | 25 | 1 |
| mock-small | 0.308 [0.165, 0.500] | 20 | 6 |

Holm-adjusted p-values: mid vs small 0.039, mid vs strong 0.013, small vs strong 0.0002.

Failures come from the simulated failure rates (2 %, 5 %, 10 %). They are recorded as `error` rows
and counted as missing. The held-out numbers are small (n = 26) and the intervals are wide.

Estimated mock cost is about $0.01 per split, using illustrative prices. These are not provider prices.

## 6. Commands

```bash
# Setup and checks
uv sync
uv run llm-eval seed
uv run pytest -q
uv run ruff check src tests && uv run ruff format --check src tests

# Mock demonstration from the CLI
uv run llm-eval demo --split dev

# API (http://localhost:8000/docs)
uv run uvicorn llm_evaluation_platform.api.app:create_app --factory --port 8000

# Dashboard (http://localhost:8501)
uv run streamlit run src/llm_evaluation_platform/dashboard/app.py
```

## 7. Known limitations

See the README's *Known limitations*. The main ones:

- Live adapters are not run against real APIs (no live calls have been made).
- The mock judge and mock pairwise judge are lexical heuristics, not quality measures.
- Mock accuracies are configuration values, not results.
- Only GSM8K has an importer. The original set is small (115 items).
- Session isolation is not authentication. SQLite is single-writer.
- Cost limits are estimates and cannot enforce a billing cap.

## 8. Unfinished requirements

- **Live execution** has not been run. It needs approval, a budget and current prices.
- **MMLU and TruthfulQA importers** are not implemented.
- **LLM pairwise judge** is not implemented. The pairwise interface accepts one.
- **Docker image** is written but not built: Docker is not installed on this machine.
- **GitHub Actions** is written but not run. It has not been pushed.
- **Dashboard:** verified in Chromium for the mock workflow (section 9). Evaluation Execution and
  Dataset Management were not clicked through in the browser.
- **Publishing and deployment** are deliberately not done, per the brief.

## Independent Codex review update (2026-12-21)

See `docs/codex-review.md` for source-based findings and exact verification results. Regression fixes cover concurrent attempt accounting, unknown pricing, sanitized provider errors and duplicate-key judge JSON rejection. Final checks: 77 pytest tests passed; Ruff lint and formatting passed; held-out mock demo completed with explicitly simulated errors. Browser verification was completed later in the corrective pass (section 9). Docker, hosted CI and live-provider execution remain unverified. Live benchmark plan: `docs/live-benchmark-plan.md`.


## 9. Corrective pass (this update)

- **Shared budget:** generation, rubric-judge, pairwise-judge and retry requests reserve capacity on
  one `BudgetLedger` before dispatch. Regression tests show judge requests cannot exceed the request
  or cost limits.
- **Live pairwise judge:** implemented (blind, order-reversed, strict verdict schema, position
  consistency reported). It has been tested only with a fake provider, and no live call has been
  made.
- **CLI execution:** `llm-eval run` (dry-run, live gate, resume), `llm-eval report` (JSON/CSV) and
  `llm-eval enqueue-review`. Verified commands are in the final QA report.
- **Live config template:** `config/live-benchmark.example.json`, with placeholders and no
  credentials. It is rejected until prices and model IDs are filled in.
- **Dataset audit:** `docs/dataset-audit.md`. One held-out leak is documented and was not changed.
- **Browser verification:** Chromium drives the Streamlit mock workflow.
  `scripts/capture_screenshots.py` regenerates five labelled screenshots in `docs/screenshots/`.
- **Blind review:** the review selector no longer displays the model key.

**Test count:** 94 passing (`uv run pytest -q`). Lint and formatting are clean.

**Still not verified:** live provider calls, the Docker image build, the GitHub Actions run, and
interactive use of the Evaluation Execution and Dataset Management pages in the browser.
