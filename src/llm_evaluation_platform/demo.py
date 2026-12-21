"""Deterministic mock demonstration. Requires no API keys and makes no network calls."""

from __future__ import annotations

from typing import Any

from llm_evaluation_platform.datasets.schema import Dataset, Split
from llm_evaluation_platform.datasets.seed import build_datasets
from llm_evaluation_platform.judging.judges import MockJudge, judge_experiment, pairwise_compare
from llm_evaluation_platform.orchestration.runner import ExperimentConfig, run_experiment
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.base import ModelConfig
from llm_evaluation_platform.providers.registry import ProviderRegistry
from llm_evaluation_platform.review.queue import enqueue_failures, enqueue_sample

DEMO_MODELS = [
    ModelConfig(
        provider="mock",
        model="simulated-strong",
        mode="mock",
        label="mock-strong",
        mock_accuracy=0.9,
        mock_failure_rate=0.02,
        mock_latency_ms=5,
        input_price_per_mtok=3.0,
        output_price_per_mtok=15.0,
    ),
    ModelConfig(
        provider="mock",
        model="simulated-mid",
        mode="mock",
        label="mock-mid",
        mock_accuracy=0.75,
        mock_failure_rate=0.05,
        mock_latency_ms=5,
        input_price_per_mtok=0.8,
        output_price_per_mtok=4.0,
    ),
    ModelConfig(
        provider="mock",
        model="simulated-small",
        mode="mock",
        label="mock-small",
        mock_accuracy=0.5,
        mock_failure_rate=0.1,
        mock_latency_ms=5,
        input_price_per_mtok=0.25,
        output_price_per_mtok=1.25,
    ),
]


def ensure_seed_datasets(store: Store) -> tuple[Dataset, Dataset]:
    """Persist the original dev and held-out datasets (idempotent)."""
    dev, held = build_datasets()
    store.save_dataset(dev)
    store.save_dataset(held)
    return dev, held


def demo_config(
    dataset: Dataset, name: str = "Mock demo: three simulated models"
) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        models=DEMO_MODELS,
        concurrency=8,
        timeout_s=5.0,
        max_retries=2,
        max_requests=10_000,
        max_estimated_cost_usd=5.0,
    )


async def run_demo(
    store: Store,
    registry: ProviderRegistry,
    *,
    session_id: str,
    split: Split = Split.DEV,
    name: str | None = None,
    backoff_s: float = 0.0,
) -> dict[str, Any]:
    dev, held = ensure_seed_datasets(store)
    dataset = dev if split == Split.DEV else held
    config = demo_config(dataset, name or f"Mock demo ({split.value})")
    config = config.model_copy(update={"split": split})
    summary = await run_experiment(
        store, registry, dataset, config, session_id=session_id, backoff_s=backoff_s
    )
    exp_id = summary["experiment_id"]
    judge_counts = await judge_experiment(store, dataset, exp_id, MockJudge())
    pair_counts = await pairwise_compare(store, dataset, exp_id, "mock-strong", "mock-mid")
    enqueue_failures(store, exp_id)
    enqueue_sample(store, exp_id, rate=0.05)
    summary["judge"] = judge_counts
    summary["pairwise"] = pair_counts
    return summary
