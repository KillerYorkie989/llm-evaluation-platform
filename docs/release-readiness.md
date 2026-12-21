# Release readiness: Project 1

**Verdict: PASS** for publication to GitHub and deployment of the public Streamlit dashboard. The owner approved the authorship line. Commit SHA, CI result, release URL and deployment URL are reported in the final release message, because they cannot be written into the commit that creates them.

## 1. Human evaluation completion and review-queue reconciliation
- 12 of 12 blinded reviews saved (experiment `ac655020-19b3-409e-9429-2585f129d76d`).
- The reviewed set equals the queued set and the rubric-judged set exactly (6 responses per model).
- **Defect found:** `review_queue.status` was set to `pending` when an item was queued and never updated when a review was saved. The live counts (report and dashboard) were correct; the stored status was not.
- **Fix:** `Store.reconcile_review_queue` sets status from the saved reviews. `submit_review` reconciles on every save. A duplicate submission from the same reviewer (case-insensitive) for the same item is refused and the saved review is kept.
- **Applied to the owner database** with `scripts/reconcile_review_queue.py <experiment_id> --apply` after a backup. Result: 12 completed, 0 pending. Hash check: `human_reviews`, `judge_scores`, `pairwise_judgments`, `responses`, `results`, `budget_ledger`, `experiments` and `datasets` are unchanged; only `review_queue.status` changed.
- Regression tests: `tests/test_review_reconcile.py` (7 tests).
- Historical benchmark files carry a note pointing to `docs/research-report.md`. Their original values are unchanged.

## 2. Human vs judge scores by criterion (scale 1–5)
| Criterion | Human mean | Judge mean | MAD | Exact | Within 1 |
|---|---|---|---|---|---|
| Correctness | 4.75 | 5.00 | 0.25 | 83.3% | 91.7% |
| Relevance | 4.83 | 5.00 | 0.17 | 91.7% | 91.7% |
| Completeness | 4.83 | 5.00 | 0.17 | 91.7% | 91.7% |
| Groundedness | 4.67 | 5.00 | 0.33 | 91.7% | 91.7% |
| Instruction adherence | 5.00 | 4.83 | 0.17 | 91.7% | 91.7% |

## 3. Agreement statistics
- Overall (60 criterion pairs, not independent): MAD 0.217; exact 90.0%; within one point 91.7%.
- Response-clustered bootstrap 95%: MAD [0.000, 0.567]; exact [0.750, 1.000].
- Quadratic weighted kappa, pooled: −0.023 (valid; no agreement beyond chance). Linear: −0.024.
- Weighted kappa per criterion: undefined (one rater constant). Pass/fail label kappa: not applicable (no judge label; human label constant).
- Judge leniency: 98.3% of judge scores at 5 versus 91.7% of human scores.

## 4. Key research findings
- Conservative accuracy: `gpt-6-luna` 0.846 (22/26), `claude-haiku-5-5` 0.654 (17/26).
- Primary exact McNemar test: p = 0.0625, not significant at α = 0.05. The secondary bootstrap interval excludes zero; the two disagree.
- Most of the factual-category gap is a scoring artifact. Full analysis and disclosures: `docs/research-report.md`.

## 5. Tests and checks (final code)
Docker: not installed on this machine, so the Docker image was not built. This does not block the Streamlit release; the Dockerfile remains unverified.
| Check | Result |
|---|---|
| `uv run pytest -q` | 129 passed (111 baseline + 18 new) |
| `uv run ruff check src scripts tests` | passed |
| `uv run ruff format --check src scripts tests` | 59 files formatted |
| `python -m compileall -q src scripts tests` | passed |
| Clean install of runtime `requirements.txt` only, no dev tools | installed; public app starts and returns HTTP 200 with no errors in the log |

## 6. Browser verification (`scripts/verify_public_app.py`, Chromium)
Run with a clean environment (no provider keys in the process) and every non-localhost request blocked.
- Sections checked: Overview, Historical benchmark, Human-judge agreement, Mock demonstration, Method and limitations. Exceptions rendered: 0 in every section.
- Required wording present on every section (checked as page text).
- Historical values shown: 0.654, 0.846 and the McNemar p-value 0.0625.
- Mock demonstration ran to completion after the click and labelled SIMULATED. Exceptions after run: 0.
- External requests blocked: 0. Provider keys in environment: none.
- Report: `docs/browser-verification.json`. Screenshots: `docs/screenshots/public/`.

## 7. Security and privacy audit
- Key-shaped strings in publishable files: none found (patterns checked: OpenAI-style, Anthropic-style and Google-style key prefixes).
- Ignored by git (`.gitignore`): `.env`, `data/evals.db`, `data/*.db`, `results/private/`. Confirmed with `git check-ignore`.
- Public files (`results/benchmark-summary.json`, `results/public/p1-human-agreement.json`, `docs/research-report.md`, `docs/screenshots/public/`) contain no reviewer name, no owner session ID, and no judge explanation or evidence text. A test enforces the allowlist for the agreement file.
- The public app never imports the database store, the key loader, or the live registry factory; a test enforces this statically.
- Old local-app screenshots were removed from the repo. One showed the owner session ID in the sidebar. They are kept outside the repository.
- Owner session label removed from public docs and scripts. The benchmark script now reads it from `P1_SESSION_ID` in the environment.
- Staged-file scan: no local absolute paths, no owner session IDs, no reviewer records, no key-shaped strings, no `.env`, no database or private results.
- **Authorship:** the project owner approved the author line in `pyproject.toml`. Authorship is permitted in public artifacts. Reviewer identifiers, individual review records, owner session IDs and private evaluation data remain excluded. The project does not claim that the reviewer is anonymous.

## 8. Deliverables
- `docs/research-report.md`
- `docs/release-readiness.md` (this file)
- `docs/browser-verification.json`
- `docs/screenshots/public/*.png`
- `results/public/p1-human-agreement.json` (sanitized)
- `src/llm_evaluation_platform/dashboard/public_app.py` (public, read-only)
- `src/llm_evaluation_platform/stats/agreement.py` (kappa, undefined-aware)
- `scripts/analyze_human_agreement.py`, `scripts/verify_public_app.py`
- `tests/test_agreement_and_public.py`
- `README.md` (updated)
- `results/private/p1-human-agreement.json` (private analysis output, git-ignored)

## 9. Remaining limitations
- Small sample: 26 held-out cases, 12 human-reviewed responses, one reviewer.
- Known cross-split duplicate (`math-024` / `math-006`), left in place.
- Exact-match scoring artifacts and a subscript normalization defect (not corrected; the original benchmark is preserved).
- Judge at ceiling; judge cannot rank quality. Self-preference not testable under the cross-family design.
- Judge reasoning tokens not recorded. Costs are estimates, not invoices.
- `docs/live-benchmark-results.md` still reports 0 human reviews; it is a historical record and is superseded by the research report.
- The review queue table still shows `pending` for all 12 reviewed items.
- `results/benchmark-summary.json` is a historical snapshot and still shows human review as not completed; the public app reads the post-review file for agreement.
- The repository has no git commits yet. CI has not run on GitHub. Docker has not been built.

## 10. Publication and deployment instructions (not run)
These steps are for you to run after deciding the blocking item.

**GitHub**
```bash
cd <path-to-llm-evaluation-platform>
git init -b main
git add README.md pyproject.toml uv.lock requirements.txt Dockerfile .dockerignore .gitignore .python-version \
  .github config data/datasets src tests scripts docs results/benchmark-summary.json results/public
git status              # confirm no .env, data/evals.db or results/private files are staged
git commit -m "Project 1: LLM evaluation benchmark, human review analysis and public dashboard"
gh repo create <your-repo-name> --public --source . --push
```
Do not use `git add .` without checking `git status` first. Confirm `.env` is not staged.

**Streamlit (public, read-only, no secrets)**
1. Open share.streamlit.io and choose the GitHub repository.
2. Main file path: `src/llm_evaluation_platform/dashboard/public_app.py`
3. Python version: 3.13. Dependencies: `requirements.txt` at the repository root.
4. Do not add any secrets. The public app does not read them.
5. Confirm the deployed app shows the Overview banner and that the mock demonstration runs.

Remove `docs/browser-verification.json` only if you do not want the verification record published; it contains no secrets.
