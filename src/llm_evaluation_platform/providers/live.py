"""Live provider adapters: OpenAI, Anthropic and Google Gen AI.

Adapters are only constructed when LLM_EVAL_ENABLE_LIVE=true and the matching key is present.
SDK-level automatic retries are disabled (max_retries=0) so the platform's own request counter
is the only source of retries. Output limits come from the request. Nothing in the tests or the
mock demo calls these adapters.

NOT VERIFIED against the real APIs in this repository. Model availability on an account is
unverified until a smoke test is run with explicit approval.
"""

from __future__ import annotations

import os

from llm_evaluation_platform.providers.base import (
    LiveModeError,
    ModelConfig,
    ModelProvider,
    ProviderOutput,
    ProviderRequest,
)


def _require_key(env_var: str) -> str:
    key = os.environ.get(env_var)
    if not key:
        raise LiveModeError(f"{env_var} is not set")
    return key


class OpenAIProvider(ModelProvider):
    name = "openai"

    def __init__(self) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=_require_key("OPENAI_API_KEY"), max_retries=0)

    async def generate(self, request: ProviderRequest, model: ModelConfig) -> ProviderOutput:
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        kwargs: dict = {"model": model.model, "messages": messages}
        if request.max_output_tokens is not None:
            # max_completion_tokens bounds reasoning tokens as well as visible output.
            kwargs["max_completion_tokens"] = request.max_output_tokens
        if model.reasoning_effort is not None:
            kwargs["reasoning_effort"] = model.reasoning_effort
        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text.strip() and choice.finish_reason == "length":
            raise RuntimeError("empty output: token limit reached (reasoning may use the budget)")
        usage = resp.usage
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        return ProviderOutput(
            text=text,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            model_returned=resp.model,
            reasoning_tokens=getattr(details, "reasoning_tokens", None) if details else None,
        )


class AnthropicProvider(ModelProvider):
    name = "anthropic"

    def __init__(self) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=_require_key("ANTHROPIC_API_KEY"), max_retries=0)

    async def generate(self, request: ProviderRequest, model: ModelConfig) -> ProviderOutput:
        from anthropic import NOT_GIVEN

        # Extended thinking is not enabled by this adapter (SDK/model default).
        resp = await self._client.messages.create(
            model=model.model,
            max_tokens=request.max_output_tokens or 512,
            system=request.system_prompt or NOT_GIVEN,
            messages=[{"role": "user", "content": request.prompt}],
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        if not text.strip() and resp.stop_reason == "max_tokens":
            raise RuntimeError("empty output: token limit reached")
        return ProviderOutput(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            model_returned=resp.model,
        )


class GeminiProvider(ModelProvider):
    name = "gemini"

    def __init__(self) -> None:
        from google import genai

        self._client = genai.Client(api_key=_require_key("GEMINI_API_KEY"))

    async def generate(self, request: ProviderRequest, model: ModelConfig) -> ProviderOutput:
        config: dict = {}
        if request.system_prompt:
            config["system_instruction"] = request.system_prompt
        if request.max_output_tokens is not None:
            config["max_output_tokens"] = request.max_output_tokens
        resp = await self._client.aio.models.generate_content(
            model=model.model, contents=request.prompt, config=config or None
        )
        usage = resp.usage_metadata
        return ProviderOutput(
            text=resp.text or "",
            input_tokens=usage.prompt_token_count if usage else None,
            output_tokens=usage.candidates_token_count if usage else None,
        )
