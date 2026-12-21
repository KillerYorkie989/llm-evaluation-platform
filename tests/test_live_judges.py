"""Judge budget regressions and live-judge behaviour, using a fake live provider (no network)."""

import asyncio

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.datasets.seed import build_datasets
from llm_evaluation_platform.judging.judges import judge_experiment, run_judging
from llm_evaluation_platform.judging.rubric import CRITERIA
from llm_evaluation_platform.orchestration.budget import BudgetLedger
from llm_evaluation_platform.orchestration.runner import (
    ExperimentConfig,
    JudgeConfig,
    PairSpec,
    estimate_run,
    run_experiment,
)
from llm_evaluation_platform.providers.base import ModelConfig, ModelProvider, ProviderOutput
from llm_evaluation_platform.providers.registry import ProviderRegistry


class FakeLive(ModelProvider):
    """Stands in for a live provider. Records prompts; never touches the network."""

    name = "openai"

    def __init__(self, reply):
        self.reply = reply
        self.prompts: list[str] = []

    async def generate(self, request, model):
        self.prompts.append(request.prompt)
        return ProviderOutput(text=self.reply(request.prompt), input_tokens=50, output_tokens=20)


def _rubric_json(score=4):
    import json

    return json.dumps(
        {"scores": {c: {"score": score, "explanation": "ok", "evidence": ""} for c in CRITERIA}}
    )


def _live_registry(fake):
    settings = Settings(database_path=":memory:", data_dir=".", live_enabled=True)
    return ProviderRegistry(settings, live_factories={"openai": lambda: fake})


def _judge_model(price=1.0):
    return ModelConfig(
        provider="openai",
        model="judge-model-placeholder",
        mode="live",
        label="judge",
        input_price_per_mtok=price,
        output_price_per_mtok=price,
    )


def _gen_experiment(store, dataset, n_cases=4, judge=None, **kw):
    mock = ModelConfig(
        provider="mock",
        model="sim",
        mode="mock",
        label="sim-a",
        mock_accuracy=1.0,
        mock_latency_ms=0,
    )
    cfg = ExperimentConfig(
        name="judge budget",
        dataset_id="original-dev",
        case_limit=n_cases,
        models=[mock],
        max_retries=0,
        timeout_s=2,
        judge=judge,
        **kw,
    )
    ledger = BudgetLedger(cfg.max_requests, cfg.max_estimated_cost_usd)
    summary = asyncio.run(
        run_experiment(
            store,
            ProviderRegistry(Settings(":memory:", ".", False)),
            dataset,
            cfg,
            session_id="s",
            backoff_s=0,
            ledger=ledger,
        )
    )
    return summary, ledger, cfg


def test_rubric_judge_cannot_exceed_experiment_request_budget(store):
    dev = build_datasets()[0]
    judge = JudgeConfig(judge_kind="llm", judge_models=[_judge_model()], rubric=True)
    # 4 generation requests + room for only 3 judge requests
    summary, ledger, cfg = _gen_experiment(store, dev, n_cases=4, judge=judge, max_requests=7)
    fake = FakeLive(lambda p: _rubric_json())
    result = asyncio.run(
        run_judging(
            store,
            _live_registry(fake),
            dev,
            summary["experiment_id"],
            judge,
            ledger,
            timeout_s=2,
            max_retries=0,
            concurrency=4,
        )
    )
    assert len(fake.prompts) == 3, "judge dispatched beyond the request budget"
    assert ledger.settled_requests == 7
    assert result["rubric"]["skipped_budget"] == 1
    assert result["budget"]["by_kind"]["judge"]["openai"]["requests"] == 3
    assert result["budget"]["by_kind"]["generation"]["mock"]["requests"] == 4


def test_rubric_judge_cannot_exceed_estimated_cost_budget(store):
    dev = build_datasets()[0]
    judge = JudgeConfig(
        judge_kind="llm", judge_models=[_judge_model(price=1_000_000.0)], rubric=True
    )
    # generation is free (mock, no price); a huge judge price makes every judge ceiling exceed the cap
    summary, ledger, _ = _gen_experiment(
        store, dev, n_cases=3, judge=judge, max_estimated_cost_usd=0.5
    )
    fake = FakeLive(lambda p: _rubric_json())
    result = asyncio.run(
        run_judging(
            store,
            _live_registry(fake),
            dev,
            summary["experiment_id"],
            judge,
            ledger,
            timeout_s=2,
            max_retries=0,
            concurrency=4,
        )
    )
    assert fake.prompts == [], "judge request dispatched despite cost ceiling"
    assert result["rubric"] == {"skipped_budget": 3}
    assert all(
        r["status"] == "skipped_budget" for r in store.get_judge_scores(summary["experiment_id"])
    )


def test_retries_of_judge_calls_consume_the_same_budget(store):
    dev = build_datasets()[0]

    class Failing(FakeLive):
        async def generate(self, request, model):
            self.prompts.append(request.prompt)
            raise RuntimeError("upstream error")

    judge = JudgeConfig(judge_kind="llm", judge_models=[_judge_model()], rubric=True)
    summary, ledger, _ = _gen_experiment(store, dev, n_cases=1, judge=judge, max_requests=10)
    fake = Failing(lambda p: "")
    asyncio.run(
        run_judging(
            store,
            _live_registry(fake),
            dev,
            summary["experiment_id"],
            judge,
            ledger,
            timeout_s=2,
            max_retries=2,
            concurrency=1,
        )
    )
    assert len(fake.prompts) == 3  # 1 attempt + 2 retries, each reserved and counted
    assert ledger.summary()["by_kind"]["judge"]["openai"]["requests"] == 3


def test_concurrent_reservations_never_exceed_the_request_cap():
    async def scenario():
        ledger = BudgetLedger(max_requests=5, max_cost_usd=100.0)
        results = await asyncio.gather(*(ledger.reserve("judge", "openai", 0.0) for _ in range(20)))
        return sum(r is not None for r in results), ledger

    accepted, ledger = asyncio.run(scenario())
    assert accepted == 5 and ledger.refusals == 15


def test_estimate_run_reports_judge_requests_and_warns_on_limits():
    dev = build_datasets()[0]
    judge = JudgeConfig(
        judge_kind="llm",
        judge_models=[_judge_model()],
        rubric=True,
        pairwise=[PairSpec(a="sim-a", b="sim-b")],
    )
    mock = ModelConfig(provider="mock", model="s", mode="mock", label="sim-a")
    mock_b = ModelConfig(provider="mock", model="s", mode="mock", label="sim-b")
    cfg = ExperimentConfig(
        name="e",
        dataset_id="original-dev",
        case_limit=5,
        models=[mock, mock_b],
        max_retries=0,
        judge=judge,
        max_requests=10,
    )
    est = estimate_run(dev, cfg)
    assert est["generation_requests_max"] == 10
    assert est["judge_requests_max"] == 10 + 10  # rubric per pair-case + two orders per case
    assert any("max_requests" in w for w in est["warnings"])


def test_pairwise_live_judge_is_blind_reversed_and_strict(store):
    dev = build_datasets()[0]
    judge = JudgeConfig(
        judge_kind="llm",
        judge_models=[_judge_model()],
        rubric=False,
        pairwise=[PairSpec(a="sim-a", b="sim-b")],
    )
    mock_a = ModelConfig(
        provider="mock", model="x", mode="mock", label="sim-a", mock_accuracy=1.0, mock_latency_ms=0
    )
    mock_b = ModelConfig(
        provider="mock", model="y", mode="mock", label="sim-b", mock_accuracy=1.0, mock_latency_ms=0
    )
    cfg = ExperimentConfig(
        name="pw",
        dataset_id="original-dev",
        case_limit=3,
        models=[mock_a, mock_b],
        max_retries=0,
        judge=judge,
    )
    ledger = BudgetLedger(cfg.max_requests, cfg.max_estimated_cost_usd)
    summary = asyncio.run(
        run_experiment(
            store,
            ProviderRegistry(Settings(":memory:", ".", False)),
            dev,
            cfg,
            session_id="s",
            backoff_s=0,
            ledger=ledger,
        )
    )
    # Judge always prefers whichever response is shown as "A": a pure position bias.
    fake = FakeLive(lambda p: '{"winner": "A", "justification": "first one"}')
    result = asyncio.run(
        run_judging(
            store,
            _live_registry(fake),
            dev,
            summary["experiment_id"],
            judge,
            ledger,
            timeout_s=2,
            max_retries=0,
            concurrency=2,
        )
    )
    prompts = fake.prompts
    assert prompts and all("sim-a" not in p and "sim-b" not in p for p in prompts), "not blind"
    assert all("<response_a>" in p and "<response_b>" in p for p in prompts)
    pair = result["pairwise:sim-a|sim-b"]
    assert pair["ok"] == 6  # 3 cases x 2 orders
    rows = store.get_pairwise(summary["experiment_id"])
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case_id"], {})[r["order_name"]] = r["winner"]
    # position bias flips the winner between orders: both orders cannot agree
    assert all(v["random"] != v["reversed"] for v in by_case.values())


def test_invalid_pairwise_output_is_recorded_as_invalid(store):
    dev = build_datasets()[0]
    judge = JudgeConfig(
        judge_kind="llm",
        judge_models=[_judge_model()],
        rubric=False,
        pairwise=[PairSpec(a="sim-a", b="sim-b")],
    )
    mock = ModelConfig(
        provider="mock", model="x", mode="mock", label="sim-a", mock_accuracy=1.0, mock_latency_ms=0
    )
    mock_b = ModelConfig(
        provider="mock", model="y", mode="mock", label="sim-b", mock_accuracy=1.0, mock_latency_ms=0
    )
    cfg = ExperimentConfig(
        name="pw",
        dataset_id="original-dev",
        case_limit=2,
        models=[mock, mock_b],
        max_retries=0,
        judge=judge,
    )
    ledger = BudgetLedger(cfg.max_requests, cfg.max_estimated_cost_usd)
    summary = asyncio.run(
        run_experiment(
            store,
            ProviderRegistry(Settings(":memory:", ".", False)),
            dev,
            cfg,
            session_id="s",
            backoff_s=0,
            ledger=ledger,
        )
    )
    fake = FakeLive(lambda p: '{"winner": "C", "justification": "x", "extra": 1}')
    result = asyncio.run(
        run_judging(
            store,
            _live_registry(fake),
            dev,
            summary["experiment_id"],
            judge,
            ledger,
            timeout_s=2,
            max_retries=0,
            concurrency=2,
        )
    )
    assert result["pairwise:sim-a|sim-b"] == {"invalid": 4}
    assert {r["winner"] for r in store.get_pairwise(summary["experiment_id"])} == {"invalid"}


def test_mock_judge_default_makes_no_provider_requests(store):
    dev = build_datasets()[0]
    summary, ledger, _ = _gen_experiment(store, dev, n_cases=2)
    result = asyncio.run(
        run_judging(
            store,
            ProviderRegistry(Settings(":memory:", ".", False)),
            dev,
            summary["experiment_id"],
            None,
            ledger,
            timeout_s=2,
            max_retries=0,
            concurrency=2,
        )
    )
    assert result == {}
    counts = asyncio.run(
        judge_experiment(
            store,
            dev,
            summary["experiment_id"],
            __import__(
                "llm_evaluation_platform.judging.judges", fromlist=["MockJudge"]
            ).MockJudge(),
        )
    )
    assert counts == {"ok": 2}
