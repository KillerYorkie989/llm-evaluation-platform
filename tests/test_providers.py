import asyncio

import pytest
from pydantic import ValidationError

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.providers.base import (
    LiveModeError,
    ModelConfig,
    ModelProvider,
    ProviderOutput,
    ProviderRequest,
    call_model,
    estimate_cost,
)
from llm_evaluation_platform.providers.mock import WRONG_ANSWER, MockProvider
from llm_evaluation_platform.providers.registry import ProviderRegistry


def _req(case_id="c1", ref="42"):
    return ProviderRequest(
        case_id=case_id, prompt="What is 6 times 7?", system_prompt=None, reference_answer=ref
    )


def _mock_model(**kw):
    base = {"provider": "mock", "model": "sim", "mode": "mock", "mock_latency_ms": 0}
    base.update(kw)
    return ModelConfig(**base)


def test_missing_prices_produce_unknown_cost_not_zero():
    model = _mock_model()  # mock entries may omit prices; cost then stays unknown
    assert estimate_cost(model, 1000, 1000) is None


def test_live_model_without_prices_is_rejected_at_config_time():
    with pytest.raises(ValidationError, match="prices"):
        ModelConfig(provider="openai", model="x", mode="live")


def test_provider_error_message_does_not_expose_exception_text():
    class SecretProvider(ModelProvider):
        name = "mock"

        async def generate(self, request, model):
            raise RuntimeError("secret-key-value")

    result = asyncio.run(
        call_model(SecretProvider(), _req(), _mock_model(), timeout_s=1, max_retries=0)
    )
    assert result.status == "error"
    assert "secret-key-value" not in result.error


def test_mock_provider_is_deterministic():
    model = _mock_model(mock_accuracy=0.5)
    outs = [asyncio.run(MockProvider().generate(_req(f"c{i}"), model)).text for i in range(3)]
    again = [asyncio.run(MockProvider().generate(_req(f"c{i}"), model)).text for i in range(3)]
    assert outs == again


def test_mock_accuracy_extremes():
    right = asyncio.run(MockProvider().generate(_req(), _mock_model(mock_accuracy=1.0)))
    wrong = asyncio.run(MockProvider().generate(_req(), _mock_model(mock_accuracy=0.0)))
    assert right.text == "42" and wrong.text == WRONG_ANSWER


def test_model_config_rejects_mode_provider_mismatch():
    with pytest.raises(ValidationError):
        ModelConfig(provider="mock", model="x", mode="live")
    with pytest.raises(ValidationError):
        ModelConfig(provider="openai", model="x", mode="mock")


def test_live_provider_refused_without_explicit_activation(settings):
    reg = ProviderRegistry(settings)
    live = ModelConfig(
        provider="openai",
        model="model-id-from-config",
        mode="live",
        input_price_per_mtok=1.0,
        output_price_per_mtok=2.0,
    )
    with pytest.raises(LiveModeError):
        reg.get(live)


def test_live_provider_refused_when_enabled_but_no_adapter(tmp_path):
    s = Settings(database_path=tmp_path / "x.db", data_dir=tmp_path, live_enabled=True)
    reg = ProviderRegistry(s, live_factories={})
    with pytest.raises(LiveModeError):
        reg.get(
            ModelConfig(
                provider="openai",
                model="m",
                mode="live",
                input_price_per_mtok=1.0,
                output_price_per_mtok=2.0,
            )
        )


class FlakyProvider(ModelProvider):
    name = "flaky"

    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls = 0

    async def generate(self, request, model):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("boom")
        return ProviderOutput(text="ok", input_tokens=3, output_tokens=1)


class SlowProvider(ModelProvider):
    name = "slow"

    async def generate(self, request, model):
        await asyncio.sleep(1)
        return ProviderOutput(text="late", input_tokens=1, output_tokens=1)


def test_call_model_retries_then_succeeds_and_counts_attempts():
    provider = FlakyProvider(fail_times=2)
    from llm_evaluation_platform.orchestration.budget import BudgetLedger

    ledger = BudgetLedger(max_requests=10, max_cost_usd=1.0)
    resp = asyncio.run(
        call_model(
            provider,
            _req(),
            _mock_model(),
            timeout_s=1,
            max_retries=2,
            backoff_s=0,
            budget=ledger,
        )
    )
    assert resp.status == "ok" and resp.attempts == 3
    assert ledger.settled_requests == 3  # every retry was reserved and counted


def test_call_model_records_error_after_retries_exhausted():
    resp = asyncio.run(
        call_model(
            FlakyProvider(fail_times=99),
            _req(),
            _mock_model(),
            timeout_s=1,
            max_retries=1,
            backoff_s=0,
        )
    )
    assert resp.status == "error" and resp.text is None
    assert "RuntimeError" in resp.error and resp.attempts == 2


def test_call_model_timeout_is_recorded():
    resp = asyncio.run(
        call_model(
            SlowProvider(), _req(), _mock_model(), timeout_s=0.05, max_retries=0, backoff_s=0
        )
    )
    assert resp.status == "timeout" and "timed out" in resp.error


def test_estimated_cost_uses_configured_prices():
    model = _mock_model(input_price_per_mtok=2.0, output_price_per_mtok=10.0)
    resp = asyncio.run(call_model(FlakyProvider(0), _req(), model, timeout_s=1, max_retries=0))
    # 3 input tokens * $2/M + 1 output token * $10/M
    assert resp.estimated_cost_usd == pytest.approx((3 * 2 + 1 * 10) / 1_000_000)
