"""Provider registry with the live-mode gate."""

from __future__ import annotations

from collections.abc import Callable

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.providers.base import LiveModeError, ModelConfig, ModelProvider
from llm_evaluation_platform.providers.mock import MockProvider


class ProviderRegistry:
    def __init__(
        self,
        settings: Settings,
        live_factories: dict[str, Callable[[], ModelProvider]] | None = None,
        mock_provider: ModelProvider | None = None,
    ) -> None:
        self._settings = settings
        self._instances: dict[str, ModelProvider] = {"mock": mock_provider or MockProvider()}
        self._live_factories = live_factories or {}

    def get(self, model: ModelConfig) -> ModelProvider:
        """Return the provider for a model. Live providers require explicit activation."""
        if model.mode == "mock":
            return self._instances["mock"]
        if not self._settings.live_enabled:
            raise LiveModeError(
                "Live model calls are disabled. Set LLM_EVAL_ENABLE_LIVE=true to enable them."
            )
        if model.provider not in self._instances:
            factory = self._live_factories.get(model.provider)
            if factory is None:
                raise LiveModeError(f"no live adapter registered for {model.provider}")
            self._instances[model.provider] = factory()
        return self._instances[model.provider]


def default_live_factories() -> dict[str, Callable[[], ModelProvider]]:
    from llm_evaluation_platform.providers.live import (
        AnthropicProvider,
        GeminiProvider,
        OpenAIProvider,
    )

    return {"openai": OpenAIProvider, "anthropic": AnthropicProvider, "gemini": GeminiProvider}


def build_registry(settings: Settings) -> ProviderRegistry:
    return ProviderRegistry(settings, live_factories=default_live_factories())
