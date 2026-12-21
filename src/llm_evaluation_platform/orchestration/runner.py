"""Evaluation orchestrator: batch generation, budgets, checkpoints and resume.

Every (model, case) pair gets exactly one response row. Failed, timed-out, budget-refused and
not-run pairs are stored explicitly so reports never drop them silently. Generation, judge and
pairwise requests all draw from one BudgetLedger per experiment.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from llm_evaluation_platform.datasets.schema import Dataset, EvaluationMethod, Split, TestCase
from llm_evaluation_platform.orchestration.budget import BudgetLedger
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.base import (
    LiveModeError,
    ModelConfig,
    ProviderRequest,
    call_model,
    worst_case_cost,
)
from llm_evaluation_platform.providers.registry import ProviderRegistry
from llm_evaluation_platform.scoring.metrics import score_response


class PairSpec(BaseModel):
    a: str = Field(min_length=1)
    b: str = Field(min_length=1)


class JudgeConfig(BaseModel):
    """Judge settings. The default is the deterministic mock judge.

    Live judging uses one or more judge model entries. Assignment is deterministic and balanced:
    rubric items are assigned round-robin in sorted order, and each pairwise comparison uses one
    judge for both presentation orders.
    """

    judge_kind: Literal["mock", "llm"] = "mock"
    judge_models: list[ModelConfig] = Field(default_factory=list)
    rubric: bool = True
    pairwise: list[PairSpec] = Field(default_factory=list)
    # Judge a deterministic subset of cases (hash-ranked) to keep live judging small.
    sample_cases: int | None = Field(default=None, ge=1)
    rubric_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    pairwise_max_output_tokens: int = Field(default=256, ge=16, le=4096)

    @model_validator(mode="after")
    def _validate(self) -> JudgeConfig:
        if self.judge_kind == "llm":
            if not self.judge_models or any(m.mode != "live" for m in self.judge_models):
                raise ValueError("an llm judge needs one or more live judge model entries")
        elif self.judge_models:
            raise ValueError("the mock judge takes no judge model entries")
        return self


class ExperimentConfig(BaseModel):
    """Reproducible experiment definition. Its hash identifies the configuration."""

    name: str = Field(min_length=1)
    dataset_id: str
    dataset_version: str | None = None
    split: Split | None = None
    case_limit: int | None = Field(default=None, ge=1)
    models: list[ModelConfig] = Field(min_length=1)
    system_prompt: str | None = None
    concurrency: int = Field(default=4, ge=1, le=64)
    timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_output_tokens: int = Field(default=1024, ge=1, le=32768)
    max_requests: int = Field(default=1000, ge=1)
    max_estimated_cost_usd: float = Field(default=1.0, ge=0)
    # Optional per-provider estimated cap, applied to each provider separately.
    max_provider_cost_usd: float | None = Field(default=None, ge=0)
    # Experiments with the same group share one combined budget (for example smoke + main).
    budget_group: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+$")
    judge: JudgeConfig | None = None

    @model_validator(mode="after")
    def _validate(self) -> ExperimentConfig:
        keys = [m.key for m in self.models]
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        if dupes:
            raise ValueError(f"duplicate model keys (set distinct labels): {dupes}")
        if self.judge is not None:
            for spec in self.judge.pairwise:
                missing = {spec.a, spec.b} - set(keys)
                if missing:
                    raise ValueError(
                        f"pairwise judge refers to unknown model keys: {sorted(missing)}"
                    )
                if spec.a == spec.b:
                    raise ValueError("a pairwise comparison needs two different models")
        return self

    @property
    def mode(self) -> str:
        modes = {m.mode for m in self.models}
        return modes.pop() if len(modes) == 1 else "mixed"

    def config_hash(self, dataset_hash: str) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(f"{canonical}|{dataset_hash}".encode()).hexdigest()


def build_prompt(case: TestCase) -> str:
    if case.reference_context:
        return f"Context:\n{case.reference_context}\n\nQuestion: {case.input_prompt}"
    return case.input_prompt


def select_cases(dataset: Dataset, config: ExperimentConfig) -> list[TestCase]:
    cases = [c for c in dataset.cases if config.split is None or c.split == config.split]
    if config.case_limit is not None:
        cases = cases[: config.case_limit]
    if not cases:
        raise ValueError("no test cases selected for this experiment")
    return cases


def judge_assignments(
    case_model_pairs: list[tuple[str, str]], n_judges: int
) -> dict[tuple[str, str], int]:
    """Deterministic balanced assignment: sorted (case_id, model_key) items, round-robin."""
    return {pair: i % n_judges for i, pair in enumerate(sorted(case_model_pairs))}


def estimate_run(dataset: Dataset, config: ExperimentConfig) -> dict[str, Any]:
    """Worst-case requests and cost ceilings using the actual prompts. No network calls.

    Ceilings match what the runtime reserves: input from characters (conservative), output at the
    configured limit. Judge prompts are built with the real judge templates and a candidate of the
    worst-case length (generation limit in characters).
    """
    from llm_evaluation_platform.judging.rubric import build_judge_prompt, build_pairwise_prompt

    cases = select_cases(dataset, config)
    attempts = config.max_retries + 1
    per_provider: dict[str, dict[str, float]] = {}

    def add(provider: str, requests: int, cost: float, kind: str) -> None:
        row = per_provider.setdefault(provider, {"generation": 0, "judge": 0, "cost_usd": 0.0})
        row[kind] += requests
        row["cost_usd"] += cost

    gen_requests = gen_cost = 0.0
    system_for = lambda case: config.system_prompt or case.system_prompt or ""  # noqa: E731
    for model in config.models:
        for case in cases:
            chars = len(build_prompt(case)) + len(system_for(case))
            c = attempts * worst_case_cost(model, chars, config.max_output_tokens)
            add(model.provider, attempts, c, "generation")
            gen_requests += attempts
            gen_cost += c

    judge_requests = judge_cost = 0.0
    judge = config.judge
    if judge is not None and judge.judge_kind == "llm":
        cand_chars = 4 * config.max_output_tokens
        from llm_evaluation_platform.judging.judges import sample_case_ids

        chosen = sample_case_ids([c.case_id for c in cases], judge.sample_cases)
        judged = [c for c in cases if c.case_id in chosen]
        judged_ids = {c.case_id for c in judged}
        n_j = len(judge.judge_models)
        if judge.rubric:
            items = [(c.case_id, m.key) for m in config.models for c in judged]
            assign = judge_assignments(items, n_j)
            by_id = {c.case_id: c for c in judged}
            for (cid, _mk), j in assign.items():
                jm = judge.judge_models[j]
                prompt = build_judge_prompt(by_id[cid], "x" * cand_chars)
                c = attempts * worst_case_cost(jm, len(prompt), judge.rubric_max_output_tokens)
                add(jm.provider, attempts, c, "judge")
                judge_requests += attempts
                judge_cost += c
        for spec in judge.pairwise:
            ids = sorted(judged_ids)
            assign = judge_assignments([(cid, spec.a) for cid in ids], n_j)
            by_id = {c.case_id: c for c in judged}
            for cid in ids:
                jm = judge.judge_models[assign[(cid, spec.a)]]
                for _order in range(2):  # both presentation orders, same judge
                    prompt = build_pairwise_prompt(by_id[cid], "x" * cand_chars, "x" * cand_chars)
                    c = attempts * worst_case_cost(
                        jm, len(prompt), judge.pairwise_max_output_tokens
                    )
                    add(jm.provider, attempts, c, "judge")
                    judge_requests += attempts
                    judge_cost += c

    total_requests = gen_requests + judge_requests
    total_cost = gen_cost + judge_cost
    warnings = []
    if total_requests > config.max_requests:
        warnings.append("worst-case requests exceed max_requests; later calls will be refused")
    if total_cost > config.max_estimated_cost_usd:
        warnings.append(
            "worst-case cost exceeds max_estimated_cost_usd; later calls will be refused"
        )
    if config.max_provider_cost_usd is not None:
        for prov, row in per_provider.items():
            if row["cost_usd"] > config.max_provider_cost_usd:
                warnings.append(f"worst-case cost for {prov} exceeds max_provider_cost_usd")
    if judge is None or judge.judge_kind == "mock":
        warnings.append("judging uses the deterministic mock judge: no judge requests are made")
    return {
        "cases": len(cases),
        "models": len(config.models),
        "generation_requests_max": int(gen_requests),
        "judge_requests_max": int(judge_requests),
        "total_requests_max": int(total_requests),
        "request_limit": config.max_requests,
        "worst_case_estimated_cost_usd": round(total_cost, 6),
        "generation_cost_usd": round(gen_cost, 6),
        "judge_cost_usd": round(judge_cost, 6),
        "cost_limit_usd": config.max_estimated_cost_usd,
        "per_provider": {
            p: {
                "generation_requests": int(r["generation"]),
                "judge_requests": int(r["judge"]),
                "worst_case_cost_usd": round(r["cost_usd"], 6),
                "provider_cost_limit_usd": config.max_provider_cost_usd,
            }
            for p, r in sorted(per_provider.items())
        },
        "warnings": warnings,
        "note": "Worst-case ceilings from configured prices. Not a provider billing guarantee.",
    }


def _score_row(case: TestCase, status: str, text: str | None) -> dict[str, Any]:
    base = {
        "category": case.category.value,
        "split": case.split.value,
        "method": case.evaluation_method.value,
        "response_status": status,
    }
    if status != "ok" or text is None:
        return {**base, "score": None, "passed": None, "details": {"reason": status}}
    if case.evaluation_method == EvaluationMethod.LLM_JUDGE:
        return {**base, "score": None, "passed": None, "details": {"reason": "judged separately"}}
    try:
        sr = score_response(case, text)
        return {**base, "score": sr.score, "passed": sr.passed, "details": sr.details}
    except Exception as exc:  # malformed dataset/answer must not abort the batch
        return {
            **base,
            "score": None,
            "passed": None,
            "details": {"reason": "scoring_error", "error": str(exc)},
        }


async def run_experiment(
    store: Store,
    registry: ProviderRegistry,
    dataset: Dataset,
    config: ExperimentConfig,
    *,
    session_id: str,
    experiment_id: str | None = None,
    backoff_s: float = 0.5,
    ledger: BudgetLedger | None = None,
) -> dict[str, Any]:
    """Run (or resume) generation for an experiment and return a status summary.

    Pairs whose stored response is already "ok" are skipped on resume. Every other pair is
    attempted again. Budget usage already recorded for the experiment counts toward its limits.
    """
    cases = select_cases(dataset, config)
    for m in config.models:  # fail fast if live mode is requested but not enabled
        if m.mode == "live":
            registry.get(m)

    dataset_hash = dataset.content_hash()
    config_hash = config.config_hash(dataset_hash)
    if experiment_id is None:
        experiment_id = str(uuid.uuid4())
        store.create_experiment(
            experiment_id=experiment_id,
            session_id=session_id,
            name=config.name,
            dataset=dataset,
            config_json=config.model_dump_json(),
            config_hash=config_hash,
            mode=config.mode,
        )
    else:
        existing = store.get_experiment(experiment_id, session_id)
        if existing is None:
            raise KeyError(f"experiment {experiment_id} not found for this session")
        if existing["config_hash"] != config_hash:
            raise ValueError("configuration or dataset changed since this experiment was created")
        store.set_experiment_status(experiment_id, "running")

    if ledger is None:
        ledger = BudgetLedger(
            config.max_requests, config.max_estimated_cost_usd, config.max_provider_cost_usd
        )
    ledger.bind(store, config.budget_group or experiment_id)

    done = store.response_status_map(experiment_id)
    pending = [(m, c) for m in config.models for c in cases if done.get((m.key, c.case_id)) != "ok"]
    sem = asyncio.Semaphore(config.concurrency)

    async def run_pair(model: ModelConfig, case: TestCase) -> None:
        async with sem:
            try:
                provider = registry.get(model)
                request = ProviderRequest(
                    case_id=case.case_id,
                    prompt=build_prompt(case),
                    system_prompt=config.system_prompt or case.system_prompt,
                    reference_answer=case.expected_answer,
                )
                resp = await call_model(
                    provider,
                    request,
                    model,
                    timeout_s=config.timeout_s,
                    max_retries=config.max_retries,
                    backoff_s=backoff_s,
                    budget=ledger,
                    kind="generation",
                    max_output_tokens=config.max_output_tokens,
                )
                payload = resp.model_dump()
            except LiveModeError as exc:
                payload = {
                    "provider": model.provider,
                    "model": model.model,
                    "status": "error",
                    "error": f"live mode: {exc}",
                    "attempts": 0,
                }
            except Exception as exc:  # internal failure: record it and keep the batch going
                payload = {
                    "provider": model.provider,
                    "model": model.model,
                    "status": "error",
                    "error": f"internal: {type(exc).__name__}",
                    "attempts": 0,
                }
            store.upsert_response(experiment_id, model.key, case.case_id, payload, model.mode)
            row = _score_row(case, payload["status"], payload.get("text"))
            store.upsert_result(experiment_id, model.key, case.case_id, **row)

    await asyncio.gather(*(run_pair(m, c) for m, c in pending))

    counts = store.count_responses(experiment_id)
    if ledger.stopped:
        status = "stopped_budget"
    elif any(k != "ok" for k in counts):
        status = "completed_with_failures"
    else:
        status = "completed"
    store.set_experiment_status(experiment_id, status, finished=True)
    return {
        "experiment_id": experiment_id,
        "status": status,
        "mode": config.mode,
        "response_counts": counts,
        "requests_attempted": ledger.settled_requests,
        "budget": ledger.summary(),
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "cases": len(cases),
        "pending_at_start": len(pending),
    }
