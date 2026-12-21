"""Common provider interface, normalized response schema and the shared request path.

Cost figures are ESTIMATES from prices configured on each model entry. They are not provider
billing data and cannot guarantee a provider billing cap.
"""

from __future__ import annotations

import asyncio
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from llm_evaluation_platform.orchestration.budget import BudgetLedger

CHARS_PER_TOKEN_CONSERVATIVE = 3  # deliberately below the usual ~4 so input estimates overshoot


class LiveModeError(RuntimeError):
    """Raised when a live provider is used without explicit live-mode activation."""


class ModelConfig(BaseModel):
    """One model entry. Model identifiers are always user-supplied; live entries need prices."""

    provider: Literal["mock", "openai", "anthropic", "gemini"]
    model: str = Field(min_length=1)
    mode: Literal["mock", "live"]
    label: str | None = None
    # Current prices in USD per million tokens. Required for live models.
    input_price_per_mtok: float | None = Field(default=None, ge=0)
    output_price_per_mtok: float | None = Field(default=None, ge=0)
    # Mock-only simulation knobs (ignored by live providers).
    mock_accuracy: float = Field(default=0.7, ge=0, le=1)
    mock_failure_rate: float = Field(default=0.0, ge=0, le=1)
    mock_latency_ms: float = Field(default=20.0, ge=0)
    # Reasoning effort for models that support it (OpenAI). None means the provider default.
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def _validate(self) -> ModelConfig:
        if self.reasoning_effort is not None and self.provider != "openai":
            raise ValueError("reasoning_effort is only configurable for the openai provider here")
        if (self.provider == "mock") != (self.mode == "mock"):
            raise ValueError("provider 'mock' must use mode 'mock', and live providers use 'live'")
        if self.mode == "live" and (
            self.input_price_per_mtok is None or self.output_price_per_mtok is None
        ):
            raise ValueError(
                f"live model '{self.model}' needs input_price_per_mtok and output_price_per_mtok "
                "(current provider prices); live execution is refused without them"
            )
        return self

    @property
    def key(self) -> str:
        return self.label or f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class ProviderRequest:
    case_id: str
    prompt: str
    system_prompt: str | None
    # Only the mock provider reads reference_answer, to simulate correct and incorrect answers.
    reference_answer: str | None = None
    # Set by call_model from the caller's limit; adapters must pass it to the provider.
    max_output_tokens: int | None = None


@dataclass(frozen=True)
class ProviderOutput:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    model_returned: str | None = None
    reasoning_tokens: int | None = None


class ProviderResponse(BaseModel):
    """Normalized response schema shared by all providers."""

    provider: str
    model: str
    mode: Literal["mock", "live"]
    status: Literal["ok", "error", "timeout", "skipped_budget"]
    text: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    model_returned: str | None = None
    latency_ms: float
    estimated_cost_usd: float | None = None
    error: str | None = None
    attempts: int = 1


class ModelProvider(ABC):
    name: str
    is_mock: bool = False

    @abstractmethod
    async def generate(self, request: ProviderRequest, model: ModelConfig) -> ProviderOutput:
        """Return raw output or raise. Retries, timeouts and normalization live in call_model."""


def estimate_cost(
    model: ModelConfig, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    """Actual-usage cost estimate. None when prices or token counts are unknown."""
    if (
        input_tokens is None
        or output_tokens is None
        or model.input_price_per_mtok is None
        or model.output_price_per_mtok is None
    ):
        return None
    return (
        input_tokens * model.input_price_per_mtok + output_tokens * model.output_price_per_mtok
    ) / 1_000_000


def worst_case_cost(model: ModelConfig, prompt_chars: int, max_output_tokens: int) -> float:
    """Pre-dispatch cost ceiling used for reservations. Input is over-estimated from characters."""
    input_tokens = math.ceil(prompt_chars / CHARS_PER_TOKEN_CONSERVATIVE)
    return (
        input_tokens * (model.input_price_per_mtok or 0.0)
        + max_output_tokens * (model.output_price_per_mtok or 0.0)
    ) / 1_000_000


def _sanitize_error(exc: BaseException) -> str:
    """Only the exception type is persisted. Provider messages may echo request data or keys."""
    return f"{type(exc).__name__}: provider request failed"


async def call_model(
    provider: ModelProvider,
    request: ProviderRequest,
    model: ModelConfig,
    *,
    timeout_s: float,
    max_retries: int,
    backoff_s: float = 0.5,
    budget: BudgetLedger | None = None,
    kind: str = "generation",
    max_output_tokens: int = 1024,
) -> ProviderResponse:
    """Call a provider with timeout and bounded retries. Never raises for provider failures.

    Every attempt, including retries, first reserves one request and its worst-case cost on the
    shared `budget`. If the reservation is refused, the attempt is not dispatched and the
    response has status "skipped_budget".
    """
    ceiling = worst_case_cost(
        model,
        len(request.prompt) + len(request.system_prompt or ""),
        max_output_tokens,
    )
    request = replace(request, max_output_tokens=max_output_tokens)
    attempts = 0
    last_error: str | None = None
    last_status: Literal["error", "timeout"] = "error"
    start = time.perf_counter()
    for attempt in range(max_retries + 1):
        reservation = None
        if budget is not None:
            reservation = await budget.reserve(kind, model.provider, ceiling)
            if reservation is None:
                return ProviderResponse(
                    provider=provider.name,
                    model=model.model,
                    mode=model.mode,
                    status="skipped_budget",
                    latency_ms=round((time.perf_counter() - start) * 1000, 3),
                    error="experiment request or cost limit reached",
                    attempts=attempts,
                )
        attempts += 1
        try:
            out = await asyncio.wait_for(provider.generate(request, model), timeout=timeout_s)
        except TimeoutError:
            if budget is not None:
                await budget.settle(reservation, None)
            last_status, last_error = "timeout", f"timed out after {timeout_s}s"
        except LiveModeError:
            if budget is not None:
                await budget.release(reservation)
            raise
        except Exception as exc:  # provider errors are recorded, not propagated
            if budget is not None:
                await budget.settle(reservation, None)
            last_status, last_error = "error", _sanitize_error(exc)
        else:
            cost = estimate_cost(model, out.input_tokens, out.output_tokens)
            if budget is not None:
                await budget.settle(reservation, cost)
            return ProviderResponse(
                provider=provider.name,
                model=model.model,
                mode=model.mode,
                status="ok",
                text=out.text,
                input_tokens=out.input_tokens,
                output_tokens=out.output_tokens,
                reasoning_tokens=out.reasoning_tokens,
                model_returned=out.model_returned,
                latency_ms=round((time.perf_counter() - start) * 1000, 3),
                estimated_cost_usd=cost,
                attempts=attempts,
            )
        if attempt < max_retries:
            await asyncio.sleep(backoff_s * (2**attempt))
    return ProviderResponse(
        provider=provider.name,
        model=model.model,
        mode=model.mode,
        status=last_status,
        latency_ms=round((time.perf_counter() - start) * 1000, 3),
        error=last_error,
        attempts=attempts,
    )
