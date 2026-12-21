"""Network-free rehearsal of the Project 1 configuration files.

Fake providers stand in for OpenAI and Anthropic. The test runs the real config files through the
same phases as the approved execution: two smoke tests, the 26-case generation, judging and report.
It proves the shared budget group totals exactly 78 requests, and that one more request is refused.
"""

import asyncio
import json
from pathlib import Path

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.datasets.seed import build_datasets
from llm_evaluation_platform.judging.judges import run_judging
from llm_evaluation_platform.orchestration.budget import BudgetLedger
from llm_evaluation_platform.orchestration.runner import ExperimentConfig, run_experiment
from llm_evaluation_platform.providers.base import ModelProvider, ProviderOutput
from llm_evaluation_platform.providers.registry import ProviderRegistry
from llm_evaluation_platform.reporting import build_report

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ExperimentConfig:
    return ExperimentConfig.model_validate(json.loads((ROOT / "config" / name).read_text()))


class FakeProvider(ModelProvider):
    def __init__(self, name: str):
        self.name = name
        self.calls = 0

    async def generate(self, request, model):
        self.calls += 1
        p = request.prompt
        if "<response_a>" in p:
            text = '{"winner": "A", "justification": "rehearsal"}'
        elif '"scores"' in p:
            crit = [
                "correctness",
                "relevance",
                "completeness",
                "groundedness",
                "instruction_adherence",
            ]
            body = {c: {"score": 4, "explanation": "rehearsal", "evidence": ""} for c in crit}
            text = json.dumps({"scores": body})
        else:
            text = "42"
        return ProviderOutput(text=text, input_tokens=120, output_tokens=8)


def test_p1_configuration_runs_to_exactly_78_requests_then_refuses(store):
    settings = Settings(database_path=":memory:", data_dir=ROOT, live_enabled=True)
    providers = {"openai": FakeProvider("openai"), "anthropic": FakeProvider("anthropic")}
    registry = ProviderRegistry(
        settings, live_factories={k: (lambda v=v: v) for k, v in providers.items()}
    )
    dev, held = build_datasets()
    group = _load("live-benchmark.openai-anthropic.json").budget_group

    async def phases():
        # Phase 1 and 2: smoke tests (one development case each), separate experiments, one group
        for name in ("live-smoke.openai.json", "live-smoke.anthropic.json"):
            cfg = _load(name)
            ledger = BudgetLedger(
                cfg.max_requests, cfg.max_estimated_cost_usd, cfg.max_provider_cost_usd
            )
            await run_experiment(
                store, registry, dev, cfg, session_id="p1", backoff_s=0, ledger=ledger
            )
        # Phase 3: main benchmark, same group, judging with both judges, then the report
        main = _load("live-benchmark.openai-anthropic.json")
        ledger = BudgetLedger(
            main.max_requests, main.max_estimated_cost_usd, main.max_provider_cost_usd
        )
        summary = await run_experiment(
            store, registry, held, main, session_id="p1", backoff_s=0, ledger=ledger
        )
        judged = await run_judging(
            store,
            registry,
            held,
            summary["experiment_id"],
            main.judge,
            ledger,
            timeout_s=main.timeout_s,
            max_retries=main.max_retries,
            concurrency=main.concurrency,
            max_output_tokens=main.max_output_tokens,
            case_ids=[c.case_id for c in held.cases],
        )
        return summary, judged, ledger, main

    summary, judged, ledger, main = asyncio.run(phases())
    assert summary["status"] == "completed"
    assert summary["response_counts"] == {"ok": 52}
    assert judged["judged_cases"] == 6
    assert judged["rubric"] == {"ok": 12}
    assert judged["pairwise:openai|anthropic"] == {"ok": 12}
    # Every request in the group is accounted for: 2 smoke + 52 generation + 24 judge = 78
    rows = store.get_budget_usage(group)
    assert sum(r["requests"] for r in rows) == 78
    assert ledger.refusals == 0
    # The next request is refused by the shared group cap
    again = asyncio.run(ledger.reserve("generation", "openai", 0.0))
    assert again is None
    # Rubric judgments are balanced across the two judges
    judge_ids = {r["judge_id"] for r in store.get_judge_scores(summary["experiment_id"])}
    assert judge_ids == {"llm-rubric:judge-openai", "llm-rubric:judge-anthropic"}
    report = build_report(store, summary["experiment_id"])
    assert report["budget"]["group"] == group
    assert set(report["budget"]["by_kind"]) == {"generation", "judge", "pairwise"}
