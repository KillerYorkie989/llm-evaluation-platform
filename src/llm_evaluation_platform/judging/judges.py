"""Judges, judge runner and blind pairwise comparisons.

Judges and generation share one BudgetLedger. Mock judges make no requests. Live judges
(LLMJudge, LLMPairwiseJudge) reserve budget before each request. When the budget refuses a
request, the item is stored as "skipped_budget" and never silently dropped. Judge scores live in
judge_scores and pairwise verdicts in pairwise_judgments, separate from automated results.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from llm_evaluation_platform.datasets.schema import Dataset, TestCase
from llm_evaluation_platform.judging.rubric import (
    CRITERIA,
    JudgeOutputError,
    build_judge_prompt,
    build_pairwise_prompt,
    parse_judge_output,
    parse_pairwise_output,
)
from llm_evaluation_platform.orchestration.budget import BudgetExhausted, BudgetLedger
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.base import ModelConfig, ProviderRequest, call_model
from llm_evaluation_platform.providers.registry import ProviderRegistry
from llm_evaluation_platform.scoring.constraints import check_constraints
from llm_evaluation_platform.scoring.metrics import normalize_text, token_f1


class Judge(Protocol):
    judge_id: str

    async def judge(self, case: TestCase, candidate: str) -> str:
        """Return raw judge text (expected to be JSON matching rubric.JudgeVerdict)."""


def _to_score(fraction: float) -> int:
    return 1 + round(4 * max(0.0, min(1.0, fraction)))


def _overlap(a: str, b: str) -> float:
    ta, tb = set(normalize_text(a).split()), set(normalize_text(b).split())
    return len(ta & tb) / len(tb) if tb else 0.0


class MockJudge:
    """Deterministic lexical proxy. Not a measure of response quality; makes no requests."""

    judge_id = "mock-lexical-judge-v1"

    async def judge(self, case: TestCase, candidate: str) -> str:
        evidence = candidate[:120]
        if case.expected_answer:
            correctness = _to_score(token_f1(candidate, case.expected_answer))
            completeness = _to_score(_overlap(candidate, case.expected_answer))
        else:
            correctness = completeness = 3
        relevance = _to_score(min(1.0, 2 * _overlap(candidate, case.input_prompt)))
        if case.reference_context:
            grounded = _to_score(_overlap(case.reference_context, candidate))
            grounded_note = "share of response tokens found in the reference context"
        else:
            grounded, grounded_note = 3, "no reference context; neutral score"
        if case.constraints:
            results = check_constraints(candidate, case.constraints)
            adherence = _to_score(sum(r["satisfied"] for r in results) / len(results))
        else:
            adherence = 3
        scores = {
            "correctness": (correctness, "token F1 against the reference answer"),
            "relevance": (relevance, "prompt token overlap with the response"),
            "completeness": (completeness, "reference token recall in the response"),
            "groundedness": (grounded, grounded_note),
            "instruction_adherence": (adherence, "fraction of constraints satisfied"),
        }
        payload = {
            "scores": {
                k: {"score": v, "explanation": f"Heuristic: {note}.", "evidence": evidence}
                for k, (v, note) in scores.items()
            }
        }
        assert set(payload["scores"]) == set(CRITERIA)
        return json.dumps(payload)


async def _judge_call(
    registry: ProviderRegistry,
    model: ModelConfig,
    request: ProviderRequest,
    budget: BudgetLedger,
    kind: str,
    timeout_s: float,
    retries: int,
    max_out: int,
) -> str:
    """One budget-reserved judge request. Raises BudgetExhausted when refused."""
    resp = await call_model(
        registry.get(model),
        request,
        model,
        timeout_s=timeout_s,
        max_retries=retries,
        backoff_s=0.5,
        budget=budget,
        kind=kind,
        max_output_tokens=max_out,
    )
    if resp.status == "skipped_budget":
        raise BudgetExhausted(resp.error or "budget exhausted")
    if resp.status != "ok" or resp.text is None:
        raise RuntimeError(f"judge request {resp.status}")
    return resp.text


class LLMJudge:
    """Rubric judge backed by a live provider model. Every request is budget-reserved."""

    def __init__(
        self,
        judge_id: str,
        registry: ProviderRegistry,
        model: ModelConfig,
        budget: BudgetLedger,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 1,
        max_output_tokens: int = 1024,
    ) -> None:
        self.judge_id = judge_id
        self._registry = registry
        self._model = model
        self._budget = budget
        self._timeout = timeout_s
        self._retries = max_retries
        self._max_out = max_output_tokens

    async def judge(self, case: TestCase, candidate: str) -> str:
        return await _judge_call(
            self._registry,
            self._model,
            ProviderRequest(
                case_id=case.case_id,
                prompt=build_judge_prompt(case, candidate),
                system_prompt="You are a strict, impartial evaluator.",
            ),
            self._budget,
            "judge",
            self._timeout,
            self._retries,
            self._max_out,
        )


def sample_case_ids(case_ids: list[str], n: int | None) -> set[str]:
    """Deterministic subset: the n case IDs with the lowest hash. Same input, same subset."""
    if n is None or n >= len(case_ids):
        return set(case_ids)
    ranked = sorted(
        case_ids, key=lambda c: hashlib.sha256(f"judge-sample-v1|{c}".encode()).hexdigest()
    )
    return set(ranked[:n])


async def judge_experiment(
    store: Store,
    dataset: Dataset,
    experiment_id: str,
    judge: Judge | list[Judge],
    *,
    concurrency: int = 4,
    case_ids: set[str] | None = None,
) -> dict[str, int]:
    """Score every successful response with the rubric judge. Invalid output is recorded."""
    by_id = dataset.by_id()
    judges = judge if isinstance(judge, list) else [judge]
    sem = asyncio.Semaphore(concurrency)
    responses = [
        r
        for r in store.get_responses(experiment_id)
        if r["status"] == "ok" and r["text"] and (case_ids is None or r["case_id"] in case_ids)
    ]

    # Balanced, deterministic assignment: sorted (case, model) items, round-robin over judges.
    order = sorted(responses, key=lambda r: (r["case_id"], r["model_key"]))
    assigned = [(r, judges[i % len(judges)]) for i, r in enumerate(order)]

    async def one(resp: dict[str, Any], jdg: Judge) -> str:
        case = by_id[resp["case_id"]]
        async with sem:
            try:
                verdict = parse_judge_output(await jdg.judge(case, resp["text"]))
            except JudgeOutputError as exc:
                status, msg = "invalid", str(exc)
            except BudgetExhausted as exc:
                status, msg = "skipped_budget", str(exc)
            except Exception as exc:  # judge outage is recorded, not raised
                status, msg = "failed", type(exc).__name__
            else:
                for criterion, item in verdict.scores.items():
                    store.upsert_judge_score(
                        experiment_id,
                        resp["model_key"],
                        resp["case_id"],
                        jdg.judge_id,
                        criterion,
                        item.score,
                        item.explanation,
                        item.evidence,
                        "ok",
                    )
                return "ok"
        store.upsert_judge_score(
            experiment_id,
            resp["model_key"],
            resp["case_id"],
            jdg.judge_id,
            "_all",
            None,
            msg,
            "",
            status,
        )
        return status

    statuses = await asyncio.gather(*(one(r, j) for r, j in assigned))
    return dict(Counter(statuses))


# Pairwise comparisons --------------------------------------------------------

PairJudge = Callable[[TestCase, str, str], Awaitable[str]]
"""Given the case and two responses shown as 'first' and 'second', returns first|second|tie.
May raise BudgetExhausted. Blind: implementations must not see model identities."""


async def mock_pair_judge(case: TestCase, first: str, second: str) -> str:
    if not case.expected_answer:
        return "tie"
    f1 = token_f1(first, case.expected_answer)
    f2 = token_f1(second, case.expected_answer)
    return "tie" if f1 == f2 else ("first" if f1 > f2 else "second")


class LLMPairwiseJudge:
    """Blind live pairwise judge. Output must be the strict PairwiseVerdict JSON."""

    def __init__(
        self,
        registry: ProviderRegistry,
        model: ModelConfig,
        budget: BudgetLedger,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 1,
        max_output_tokens: int = 512,
    ) -> None:
        self._registry = registry
        self._model = model
        self._budget = budget
        self._timeout = timeout_s
        self._retries = max_retries
        self._max_out = max_output_tokens

    async def __call__(self, case: TestCase, first: str, second: str) -> str:
        raw = await _judge_call(
            self._registry,
            self._model,
            ProviderRequest(
                case_id=case.case_id,
                prompt=build_pairwise_prompt(case, first, second),
                system_prompt="You are a strict, impartial evaluator.",
            ),
            self._budget,
            "pairwise",
            self._timeout,
            self._retries,
            self._max_out,
        )
        verdict = parse_pairwise_output(raw)
        return {"A": "first", "B": "second", "tie": "tie"}[verdict.winner]


async def pairwise_compare(
    store: Store,
    dataset: Dataset,
    experiment_id: str,
    model_a: str,
    model_b: str,
    pair_judge: PairJudge = mock_pair_judge,
    judge_id: str = "mock-pairwise-v1",
    seed: int = 7,
    case_ids: set[str] | None = None,
    judges: list[tuple[PairJudge, str]] | None = None,
) -> dict[str, int]:
    """Blind, order-randomized pairwise comparison, run in both orders to expose position bias.

    A seeded RNG picks the first presentation order per case. The reversed order always runs.
    Refused, invalid and failed judgments are stored with their own winner label.
    """
    responses = {(r["model_key"], r["case_id"]): r for r in store.get_responses(experiment_id)}
    by_id = dataset.by_id()
    shared = sorted(
        {cid for (mk, cid) in responses if mk == model_a}
        & {cid for (mk, cid) in responses if mk == model_b}
    )
    if case_ids is not None:
        shared = [c for c in shared if c in case_ids]
    counts: Counter[str] = Counter()
    pool = judges or [(pair_judge, judge_id)]
    for i, cid in enumerate(shared):
        # One judge per comparison, used for both presentation orders (balanced round-robin).
        active_judge, active_id = pool[i % len(pool)]
        ra, rb = responses[(model_a, cid)], responses[(model_b, cid)]
        if ra["status"] != "ok" or rb["status"] != "ok":
            counts["skipped_missing"] += 1
            continue
        case = by_id[cid]
        rng = random.Random(f"{seed}|{experiment_id}|{cid}|{model_a}|{model_b}")
        forward_is_a = rng.random() < 0.5
        for order_name, a_first in (("random", forward_is_a), ("reversed", not forward_is_a)):
            first, second = (ra, rb) if a_first else (rb, ra)
            try:
                verdict = await active_judge(case, first["text"], second["text"])
            except BudgetExhausted:
                winner, status = "skipped_budget", "skipped_budget"
            except (JudgeOutputError, RuntimeError):
                winner, status = "invalid", "invalid"
            else:
                status = "ok"
                if verdict == "tie":
                    winner = "tie"
                elif (verdict == "first") == a_first:
                    winner = model_a
                else:
                    winner = model_b
            counts[status] += 1
            store.save_pairwise(experiment_id, cid, model_a, model_b, order_name, winner, active_id)
    return dict(counts)


async def run_judging(
    store: Store,
    registry: ProviderRegistry,
    dataset: Dataset,
    experiment_id: str,
    judge_config: Any,
    budget: BudgetLedger,
    *,
    timeout_s: float,
    max_retries: int,
    concurrency: int,
    max_output_tokens: int = 1024,
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run the judge configured for an experiment. All requests draw from the shared budget.

    Live judges: each rubric item and each pairwise comparison is assigned to one of the configured
    judge models by a fixed, balanced rule. A pairwise comparison uses the same judge for both orders.
    """
    if judge_config is None:
        return {}
    from llm_evaluation_platform.judging.judges import sample_case_ids as _sample  # noqa: F811

    if judge_config.judge_kind == "mock":
        rubric_judges: list[Judge] = [MockJudge()]
        pair_pool: list[tuple[PairJudge, str]] = [(mock_pair_judge, "mock-pairwise-v1")]
    else:
        rubric_judges = [
            LLMJudge(
                f"llm-rubric:{m.key}",
                registry,
                m,
                budget,
                timeout_s=timeout_s,
                max_retries=max_retries,
                max_output_tokens=judge_config.rubric_max_output_tokens,
            )
            for m in judge_config.judge_models
        ]
        pair_pool = [
            (
                LLMPairwiseJudge(
                    registry,
                    m,
                    budget,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                    max_output_tokens=judge_config.pairwise_max_output_tokens,
                ),
                f"llm-pairwise:{m.key}",
            )
            for m in judge_config.judge_models
        ]
    out: dict[str, Any] = {}
    sampled = _sample(case_ids or list(dataset.by_id()), judge_config.sample_cases)
    out["judged_cases"] = len(sampled)
    if judge_config.rubric:
        out["rubric"] = await judge_experiment(
            store, dataset, experiment_id, rubric_judges, concurrency=concurrency, case_ids=sampled
        )
    for spec in judge_config.pairwise:
        out[f"pairwise:{spec.a}|{spec.b}"] = await pairwise_compare(
            store,
            dataset,
            experiment_id,
            spec.a,
            spec.b,
            judges=pair_pool,
            case_ids=sampled,
        )
    out["budget"] = budget.summary()
    return out
