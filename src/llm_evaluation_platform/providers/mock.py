"""Deterministic mock provider. It SIMULATES model behaviour for demos and tests.

Outputs are not model evaluations. Whether a simulated answer is correct is a seeded draw
keyed on (model, case, prompt), so repeated runs are identical. Results from this provider
are labelled mode="mock" everywhere in the platform.
"""

from __future__ import annotations

import asyncio
import hashlib

from llm_evaluation_platform.providers.base import (
    ModelConfig,
    ModelProvider,
    ProviderOutput,
    ProviderRequest,
)

WRONG_ANSWER = "I am not certain of the answer to this question."


def _draw(*parts: str) -> float:
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class MockProvider(ModelProvider):
    name = "mock"
    is_mock = True

    async def generate(self, request: ProviderRequest, model: ModelConfig) -> ProviderOutput:
        if model.mock_latency_ms:
            await asyncio.sleep(model.mock_latency_ms / 1000)
        if _draw(model.key, request.case_id, "fail") < model.mock_failure_rate:
            raise RuntimeError("simulated transient provider failure")
        if request.reference_answer is not None and (
            _draw(model.key, request.case_id, "correct") < model.mock_accuracy
        ):
            text = request.reference_answer
        else:
            text = WRONG_ANSWER
        input_tokens = len(request.prompt.split()) + len((request.system_prompt or "").split())
        return ProviderOutput(text=text, input_tokens=input_tokens, output_tokens=len(text.split()))
