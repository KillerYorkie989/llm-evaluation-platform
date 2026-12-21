"""Guarantees required for the live benchmark configuration. No network access."""

import asyncio
import os

import pytest
from pydantic import ValidationError

from llm_evaluation_platform.config import load_provider_keys
from llm_evaluation_platform.judging.judges import sample_case_ids
from llm_evaluation_platform.orchestration.budget import BudgetLedger
from llm_evaluation_platform.orchestration.runner import judge_assignments
from llm_evaluation_platform.providers.base import ModelConfig


def test_provider_cap_refuses_even_when_combined_cap_has_room():
    async def scenario():
        ledger = BudgetLedger(max_requests=100, max_cost_usd=10.0, max_provider_cost_usd=0.5)
        a = await ledger.reserve("generation", "openai", 0.4)
        assert a is not None
        # Openai would reach 0.9 > 0.5: refused. Anthropic still has its own room.
        assert await ledger.reserve("generation", "openai", 0.4) is None
        assert await ledger.reserve("generation", "anthropic", 0.4) is not None
        return ledger

    ledger = asyncio.run(scenario())
    assert ledger.refusals == 1


def test_smoke_and_main_phases_share_one_group_budget(store):
    ledger_a = BudgetLedger(max_requests=78, max_cost_usd=1.0, max_provider_cost_usd=0.5)
    ledger_a.bind(store, "p1-group")

    async def spend(ledger, n):
        for _ in range(n):
            r = await ledger.reserve("generation", "openai", 0.001)
            await ledger.settle(r, 0.001)

    asyncio.run(spend(ledger_a, 2))  # smoke phase
    ledger_b = BudgetLedger(max_requests=78, max_cost_usd=1.0, max_provider_cost_usd=0.5)
    ledger_b.bind(store, "p1-group")  # main phase starts from recorded usage
    assert ledger_b.settled_requests == 2
    asyncio.run(spend(ledger_b, 3))
    assert ledger_b.settled_requests == 5
    # Persisted per group, kind and provider
    rows = store.get_budget_usage("p1-group")
    assert rows == [
        {
            "kind": "generation",
            "provider": "openai",
            "requests": 5,
            "cost_usd": pytest.approx(0.005),
        }
    ]


def test_unknown_cost_is_charged_at_the_ceiling_not_zero():
    async def scenario():
        ledger = BudgetLedger(max_requests=10, max_cost_usd=1.0)
        r = await ledger.reserve("judge", "anthropic", 0.02)
        await ledger.settle(r, None)  # missing usage
        return ledger.settled_cost_usd

    assert asyncio.run(scenario()) == pytest.approx(0.02)


def test_judge_assignment_is_balanced_and_deterministic():
    items = [(f"c{i:02d}", m) for i in range(6) for m in ("openai", "anthropic")]
    a = judge_assignments(items, 2)
    assert sorted(a.values()).count(0) == 6 and sorted(a.values()).count(1) == 6
    assert judge_assignments(items, 2) == a


def test_sampling_is_fixed_and_independent_of_input_order():
    ids = [f"heldout-{i:03d}" for i in range(26)]
    first = sample_case_ids(ids, 6)
    assert first == sample_case_ids(list(reversed(ids)), 6)
    assert len(first) == 6


def test_openai_and_anthropic_clients_disable_sdk_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder-not-a-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-placeholder-not-a-key")
    from llm_evaluation_platform.providers.live import AnthropicProvider, OpenAIProvider

    assert OpenAIProvider()._client.max_retries == 0
    assert AnthropicProvider()._client.max_retries == 0


def test_reasoning_effort_is_openai_only():
    ModelConfig(
        provider="openai",
        model="m",
        mode="live",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.5,
        reasoning_effort="low",
    )
    with pytest.raises(ValidationError):
        ModelConfig(
            provider="anthropic",
            model="m",
            mode="live",
            input_price_per_mtok=0.1,
            output_price_per_mtok=0.5,
            reasoning_effort="low",
        )


def test_dotenv_loader_reads_provider_keys_only_and_never_the_live_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_EVAL_ENABLE_LIVE", raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "OPENAI_API_KEY=test-value-1\nLLM_EVAL_ENABLE_LIVE=true\n"
        'ANTHROPIC_API_KEY="test-value-2"\n',
        encoding="utf-8",
    )
    loaded = load_provider_keys(env)
    try:
        assert loaded == ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
        assert os.environ.get("LLM_EVAL_ENABLE_LIVE") is None  # live switch ignored
    finally:
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(name, raising=False)


def test_exact_review_selection_is_seeded_and_balanced(store):
    from llm_evaluation_platform.review.queue import enqueue_exact

    store.create_experiment(
        experiment_id="e1",
        session_id="s",
        name="n",
        dataset=__import__(
            "llm_evaluation_platform.datasets.seed", fromlist=["x"]
        ).build_datasets()[1],
        config_json="{}",
        config_hash="h",
        mode="live",
    )
    for mk in ("openai", "anthropic"):
        for i in range(13):
            store.upsert_result(
                "e1",
                mk,
                f"c{i:02d}",
                category="factual_qa",
                split="heldout",
                method="token_f1",
                response_status="ok",
                score=1.0,
                passed=True,
                details={},
            )
    assert enqueue_exact(store, "e1", per_model=6, seed=20261221) == 12
    picked = [(q["model_key"], q["case_id"]) for q in store.review_queue("e1")]
    assert sum(1 for m, _ in picked if m == "openai") == 6
    assert sum(1 for m, _ in picked if m == "anthropic") == 6
    assert enqueue_exact(store, "e1", per_model=6, seed=20261221) == 12  # idempotent re-run
    assert len(store.review_queue("e1")) == 12
