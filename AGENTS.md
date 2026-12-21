# AGENTS.md

Guidance for AI agents working in this repository.

## Layout
`src/llm_evaluation_platform/`: `datasets` (schema, loaders, seed, importers), `providers`
(interface, mock, live, registry), `orchestration` (runner, budget), `scoring` (metrics,
constraints), `judging` (rubric, judges, pairwise), `review`, `stats`, `persistence` (SQLite),
`reporting.py`, `demo.py`, `api`, `dashboard`. Tests live in `tests/`.

## Constraints
- No paid API calls. Live mode requires `LLM_EVAL_ENABLE_LIVE=true` and the user's approval.
- Tests must not touch the network.
- Do not change original dataset items without regenerating the seed and bumping the version.
- Do not fabricate benchmark results or label custom items as standardized benchmarks.
- `docs/implementation-report.md` records verified status. Update it when status changes.
