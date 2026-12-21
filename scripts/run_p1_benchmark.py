"""Execute the Project 1 live benchmark in controlled phases.

Run only with live mode enabled for this process (LLM_EVAL_ENABLE_LIVE=true) after explicit approval.
Phases: generation, rubric judging (first output validated before the batch continues), pairwise
judging (first comparison validated before the batch continues), human review queue.
Any systemic failure stops the run. Nothing is retried automatically.

Raw outputs go to results/private/ (git-ignored). The aggregate summary has no raw response text.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter, defaultdict

from llm_evaluation_platform.config import PROJECT_ROOT, Settings
from llm_evaluation_platform.demo import ensure_seed_datasets
from llm_evaluation_platform.judging.judges import (
    LLMJudge,
    LLMPairwiseJudge,
    pairwise_compare,
    sample_case_ids,
)
from llm_evaluation_platform.judging.rubric import JudgeOutputError, parse_judge_output
from llm_evaluation_platform.orchestration.budget import BudgetExhausted, BudgetLedger
from llm_evaluation_platform.orchestration.runner import (
    ExperimentConfig,
    judge_assignments,
    run_experiment,
    select_cases,
)
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.registry import build_registry
from llm_evaluation_platform.reporting import build_report, export_rows_csv
from llm_evaluation_platform.review.queue import enqueue_exact

CONFIG = PROJECT_ROOT / "config" / "live-benchmark.openai-anthropic.json"
SESSION = os.environ["P1_SESSION_ID"]  # owner session label; set in your shell, never committed
REVIEW_SEED = 20261221
PRIVATE = PROJECT_ROOT / "results" / "private"
SUMMARY = PROJECT_ROOT / "results" / "benchmark-summary.json"


def stop(reason: str, exp_id: str | None = None) -> None:
    print(f"STOP: {reason}" + (f" (experiment {exp_id})" if exp_id else ""))
    sys.exit(1)


async def main() -> None:
    settings = Settings.from_env()
    if not settings.live_enabled:
        stop("live mode is not enabled for this process (LLM_EVAL_ENABLE_LIVE is not true)")
    store = Store(settings.database_path)
    ensure_seed_datasets(store)
    held = store.get_dataset("original-heldout", "1.0.0")
    cfg = ExperimentConfig.model_validate(json.loads(CONFIG.read_text(encoding="utf-8")))
    registry = build_registry(settings)
    ledger = BudgetLedger(cfg.max_requests, cfg.max_estimated_cost_usd, cfg.max_provider_cost_usd)

    # Phase 1: generation (no judge inside this call)
    gen = await run_experiment(store, registry, held, cfg, session_id=SESSION, ledger=ledger)
    exp = gen["experiment_id"]
    print(f"PHASE 1 generation: status={gen['status']} counts={gen['response_counts']}")
    by_provider = defaultdict(Counter)
    for r in store.get_responses(exp):
        by_provider[r["provider"]][r["status"]] += 1
    for prov, counts in by_provider.items():
        if counts.get("ok", 0) == 0:
            stop(f"no successful generation for {prov}: {dict(counts)}", exp)
    print("  per provider:", {p: dict(c) for p, c in by_provider.items()})
    if ledger.refusals:
        stop("budget refused generation requests", exp)

    responses = {(r["model_key"], r["case_id"]): r for r in store.get_responses(exp)}
    case_ids = [c.case_id for c in select_cases(held, cfg)]
    sampled = sample_case_ids(case_ids, cfg.judge.sample_cases)
    by_case = held.by_id()

    # Phase 2: rubric judging, one item at a time, first output validated before continuing
    judges = [
        LLMJudge(
            f"llm-rubric:{m.key}",
            registry,
            m,
            ledger,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
            max_output_tokens=cfg.judge.rubric_max_output_tokens,
        )
        for m in cfg.judge.judge_models
    ]
    items = sorted(
        (cid, mk)
        for cid in sampled
        for mk in {m.key for m in cfg.models}
        if responses[(mk, cid)]["status"] == "ok"
    )
    assign = judge_assignments(items, len(judges))
    rubric_rows = []
    for idx, (cid, mk) in enumerate(items):
        judge = judges[assign[(cid, mk)]]
        text = responses[(mk, cid)]["text"]
        status, msg = "ok", ""
        try:
            verdict = parse_judge_output(await judge.judge(by_case[cid], text))
            for criterion, item in verdict.scores.items():
                store.upsert_judge_score(
                    exp,
                    mk,
                    cid,
                    judge.judge_id,
                    criterion,
                    item.score,
                    item.explanation,
                    item.evidence,
                    "ok",
                )
        except JudgeOutputError as exc:
            status, msg = "invalid", str(exc)
        except BudgetExhausted as exc:
            status, msg = "skipped_budget", str(exc)
        except Exception as exc:  # recorded, not retried
            status, msg = "failed", type(exc).__name__
        if status != "ok":
            store.upsert_judge_score(exp, mk, cid, judge.judge_id, "_all", None, msg, "", status)
        rubric_rows.append(
            {"model_key": mk, "case_id": cid, "judge": judge.judge_id, "status": status}
        )
        if idx == 0:
            if status != "ok":
                stop(f"first rubric judge output is {status}: {msg}", exp)
            print(f"  first rubric output valid: judge={judge.judge_id} item={cid}/{mk}")
        if status == "skipped_budget":
            stop("budget refused a rubric judge request", exp)
    print(f"PHASE 2 rubric: {Counter(r['status'] for r in rubric_rows)}")

    # Phase 3: pairwise judging, comparison by comparison, both orders, same judge per comparison
    pair_judges = [
        (
            LLMPairwiseJudge(
                registry,
                m,
                ledger,
                timeout_s=cfg.timeout_s,
                max_retries=cfg.max_retries,
                max_output_tokens=cfg.judge.pairwise_max_output_tokens,
            ),
            f"llm-pairwise:{m.key}",
        )
        for m in cfg.judge.judge_models
    ]
    shared = [
        cid
        for cid in sorted(sampled)
        if responses[("openai", cid)]["status"] == "ok"
        and responses[("anthropic", cid)]["status"] == "ok"
    ]
    for spec in cfg.judge.pairwise:
        for i, cid in enumerate(shared):
            pj, pid = pair_judges[i % len(pair_judges)]
            await pairwise_compare(
                store, held, exp, spec.a, spec.b, judges=[(pj, pid)], case_ids={cid}
            )
            winners = [r["winner"] for r in store.get_pairwise(exp) if r["case_id"] == cid]
            if i == 0 and any(w in ("invalid", "skipped_budget") for w in winners):
                stop(f"first pairwise verdict invalid: {winners}", exp)
            if "skipped_budget" in winners:
                stop("budget refused a pairwise judge request", exp)
    pw_rows = store.get_pairwise(exp)
    print(f"PHASE 3 pairwise: {Counter(r['winner'] for r in pw_rows)}")
    print("  first pairwise output valid")

    # Phase 4: human review queue = the exact responses the rubric judge evaluated
    judged_cases = set(sampled)
    queued = enqueue_exact(store, exp, per_model=6, seed=REVIEW_SEED, case_ids=judged_cases)
    judged_keys = {(r["model_key"], r["case_id"]) for r in rubric_rows if r["status"] == "ok"}
    queue_keys = {(q["model_key"], q["case_id"]) for q in store.review_queue(exp)}
    print(
        f"PHASE 4 review queue: queued={queued} matches_rubric_judged={queue_keys == judged_keys}"
    )

    # Outputs
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "p1-individual-results.csv").write_text(
        export_rows_csv(store, exp), encoding="utf-8"
    )
    report = build_report(store, exp)
    (PRIVATE / "p1-report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    write_summary(store, exp, gen, ledger, report, judged_keys, queue_keys)
    print(f"DONE experiment={exp}")


def write_summary(store, exp, gen, ledger, report, judged_keys, queue_keys) -> None:
    responses = store.get_responses(exp)
    cost_by_model = defaultdict(float)
    for r in responses:
        cost_by_model[r["model_key"]] += r["estimated_cost_usd"] or 0.0
    models = {}
    for mk, m in report["models"].items():
        acc = m["accuracy"]
        correct = round((acc["accuracy_conservative"] or 0) * acc["total"])
        models[mk] = {
            "model_identifier": next(r["model"] for r in responses if r["model_key"] == mk),
            "returned_identifier": sorted(
                {
                    r["model_returned"]
                    for r in responses
                    if r["model_key"] == mk and r["model_returned"]
                }
            ),
            "cases": acc["total"],
            "ok": m["response_status_counts"].get("ok", 0),
            "failed_or_missing": acc["missing"],
            "accuracy_conservative": acc["accuracy_conservative"],
            "ci_conservative": acc["ci_conservative"],
            "accuracy_scored_only": acc["accuracy_scored"],
            "ci_scored_only": acc["ci_scored"],
            "correct_conservative": correct,
            "by_category": m["by_category"],
            "latency_ms": m["latency_ms"],
            "input_tokens": m["input_tokens"],
            "output_tokens": m["output_tokens"],
            "generation_cost_usd": round(cost_by_model[mk], 8),
            "cost_per_response_usd": round(cost_by_model[mk] / max(1, acc["total"]), 8),
            "cost_per_correct_usd": round(cost_by_model[mk] / correct, 8) if correct else None,
        }
    judge_dist = defaultdict(Counter)
    judge_status = Counter()
    for j in store.get_judge_scores(exp):
        if j["criterion"] == "_all":
            judge_status[(j["judge_id"], j["status"])] += 1
        elif j["score"] is not None:
            judge_dist[(j["judge_id"], j["criterion"])][j["score"]] += 1
    pairwise = report["pairwise"]
    summary = {
        "experiment_id": exp,
        "status": report["experiment"]["status"],
        "budget_group": "p1-openai-anthropic-2026-12",
        "budget": ledger.summary(),
        "models": models,
        "comparisons": [
            {
                "pair": [c["model_a"], c["model_b"]],
                "n_paired": c["n_paired"],
                "accuracy_difference_a_minus_b": c["accuracy_diff"],
                "mcnemar_p": c["mcnemar"]["p_value"],
                "mcnemar_discordant": [c["mcnemar"]["a_only"], c["mcnemar"]["b_only"]],
                "p_holm": c["p_value_holm"],
                "bootstrap_ci_95": [c["bootstrap"]["ci_low"], c["bootstrap"]["ci_high"]],
                "cohen_h": c["cohen_h"],
                "cohen_d_paired": c["cohen_d"],
                "conclusion": c["conclusion"],
            }
            for c in report["comparisons"]
        ],
        "judge": {
            "rubric_items_expected": len(judged_keys),
            "rubric_items_scored": len(
                {
                    (j["model_key"], j["case_id"])
                    for j in store.get_judge_scores(exp)
                    if j["criterion"] != "_all" and j["status"] == "ok"
                }
            ),
            "status_counts": {f"{j}:{s}": n for (j, s), n in judge_status.items()},
            "score_distributions": {
                f"{j}:{c}": dict(sorted(d.items())) for (j, c), d in judge_dist.items()
            },
            "judge_human_agreement": report["judge_agreement"],
        },
        "pairwise": {
            "verdicts": pairwise["verdicts"],
            "position_consistency_rate": pairwise["position_consistency_rate"],
            "order_consistent": pairwise["order_consistent"],
            "order_inconsistent": pairwise["order_inconsistent_position_dependent"],
            "refused_or_invalid": pairwise["refused_or_invalid"],
        },
        "human_review": {
            "queued": len(queue_keys),
            "queue_matches_rubric_judged": queue_keys == judged_keys,
            "completed": 0,
        },
        "warnings": report["warnings"],
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
