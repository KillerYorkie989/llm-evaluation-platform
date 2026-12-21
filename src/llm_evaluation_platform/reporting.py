"""Experiment reports: aggregation, model comparisons, agreement, and CSV/JSON exports."""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from itertools import combinations
from typing import Any

from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.stats.analysis import (
    accuracy_summary,
    cohen_d_paired,
    cohen_h,
    cohens_kappa,
    describe,
    holm_adjust,
    interpret,
    mcnemar_test,
    paired_bootstrap_diff,
)

ALPHA = 0.05
PRACTICAL_MARGIN = 0.05  # 5 percentage points of accuracy, stated as an analysis choice


def _model_rows(store: Store, experiment_id: str) -> dict[str, dict[str, dict[str, Any]]]:
    """model_key -> case_id -> result row (automated, with response status)."""
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in store.get_results(experiment_id):
        out[r["model_key"]][r["case_id"]] = r
    return out


def _responses(store: Store, experiment_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    return {(r["model_key"], r["case_id"]): r for r in store.get_responses(experiment_id)}


def build_report(store: Store, experiment_id: str) -> dict[str, Any]:
    exp = store.get_experiment(experiment_id)
    if exp is None:
        raise KeyError(experiment_id)
    results = _model_rows(store, experiment_id)
    responses = _responses(store, experiment_id)
    model_keys = sorted(results)
    case_ids = sorted({cid for m in results.values() for cid in m})

    per_model: dict[str, Any] = {}
    for mk in model_keys:
        rows = [results[mk].get(cid) for cid in case_ids]
        passed = [None if r is None or r["passed"] is None else r["passed"] for r in rows]
        resp_rows = [responses.get((mk, cid)) for cid in case_ids]
        ok = [r for r in resp_rows if r and r["status"] == "ok"]
        by_cat: dict[str, list[bool | None]] = defaultdict(list)
        for r in rows:
            if r:
                by_cat[r["category"]].append(r["passed"])
        per_model[mk] = {
            "mode": responses[(mk, case_ids[0])]["mode"] if case_ids else None,
            "accuracy": accuracy_summary(passed, ALPHA),
            "by_category": {
                c: accuracy_summary(v, ALPHA)["accuracy_conservative"]
                for c, v in sorted(by_cat.items())
            },
            "response_status_counts": _counts([r["status"] for r in resp_rows if r]),
            "latency_ms": describe([r["latency_ms"] for r in ok if r["latency_ms"] is not None]),
            "input_tokens": describe(
                [r["input_tokens"] for r in ok if r["input_tokens"] is not None]
            ),
            "output_tokens": describe(
                [r["output_tokens"] for r in ok if r["output_tokens"] is not None]
            ),
            "estimated_cost_usd_total": round(
                sum(r["estimated_cost_usd"] or 0 for r in resp_rows if r), 8
            ),
            "score_mean": describe([r["score"] for r in rows if r and r["score"] is not None])[
                "mean"
            ],
        }

    comparisons = _pairwise_comparisons(results, responses, model_keys, case_ids)
    return {
        "experiment": {
            k: exp[k]
            for k in (
                "experiment_id",
                "name",
                "status",
                "mode",
                "dataset_id",
                "dataset_version",
                "dataset_hash",
                "config_hash",
                "created_at",
                "finished_at",
            )
        },
        "cases": len(case_ids),
        "models": per_model,
        "comparisons": comparisons,
        "judge_agreement": judge_human_agreement(store, experiment_id),
        "review_queue": {
            "pending": sum(1 for q in store.review_queue(experiment_id) if q["n_reviews"] == 0),
            "total": len(store.review_queue(experiment_id)),
        },
        "pairwise": pairwise_summary(store, experiment_id),
        "budget": _budget_report(store, experiment_id, exp),
        "warnings": _warnings(per_model, comparisons),
    }


def _budget_report(store: Store, experiment_id: str, exp: dict[str, Any]) -> dict[str, Any]:
    """Usage of the budget group this experiment belongs to, split by kind and provider."""
    cfg = json.loads(exp["config_json"])
    group = cfg.get("budget_group") or experiment_id
    by_kind: dict[str, dict[str, Any]] = {}
    for r in store.get_budget_usage(group):
        by_kind.setdefault(r["kind"], {})[r["provider"]] = {
            "requests": r["requests"],
            "estimated_cost_usd": r["cost_usd"],
        }
    return {"group": group, "by_kind": by_kind}


def _counts(values: list[str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[v] += 1
    return dict(out)


def _pairwise_comparisons(results, responses, model_keys, case_ids) -> list[dict[str, Any]]:
    pairs = list(combinations(model_keys, 2))
    raw = []
    for a, b in pairs:
        shared = [cid for cid in case_ids if cid in results[a] and cid in results[b]]
        # Conservative: a missing or failed response counts as a failure (0) for both models.
        pa = [
            bool(results[a][c]["passed"]) if results[a][c]["passed"] is not None else False
            for c in shared
        ]
        pb = [
            bool(results[b][c]["passed"]) if results[b][c]["passed"] is not None else False
            for c in shared
        ]
        sa = [
            results[a][c]["score"] or 0.0 if results[a][c]["passed"] is not None else 0.0
            for c in shared
        ]
        sb = [
            results[b][c]["score"] or 0.0 if results[b][c]["passed"] is not None else 0.0
            for c in shared
        ]
        mc = mcnemar_test(pa, pb)
        raw.append(
            {
                "model_a": a,
                "model_b": b,
                "n_paired": len(shared),
                "n_missing_either": sum(
                    1
                    for c in shared
                    if results[a][c]["passed"] is None or results[b][c]["passed"] is None
                ),
                "acc_a": (sum(pa) / len(pa)) if pa else None,
                "acc_b": (sum(pb) / len(pb)) if pb else None,
                "mcnemar": mc,
                "bootstrap": paired_bootstrap_diff(sa, sb, n_boot=5000),
                "cohen_d": cohen_d_paired(sa, sb),
                "cohen_h": cohen_h(sum(pa) / len(pa), sum(pb) / len(pb)) if pa else None,
            }
        )
    adj = holm_adjust([c["mcnemar"]["p_value"] for c in raw]) if raw else []
    for c, p_adj in zip(raw, adj, strict=True):
        c["p_value_holm"] = p_adj
        diff = None if c["acc_a"] is None else c["acc_a"] - c["acc_b"]
        c["accuracy_diff"] = diff
        c["conclusion"] = interpret(
            diff,
            p_adj,
            (c["bootstrap"]["ci_low"], c["bootstrap"]["ci_high"]),
            ALPHA,
            PRACTICAL_MARGIN,
        )
    return raw


def _warnings(per_model, comparisons) -> list[str]:
    warnings = []
    for mk, m in per_model.items():
        if m["accuracy"]["missing"]:
            warnings.append(
                f"{mk}: {m['accuracy']['missing']} case(s) missing or failed; "
                "conservative accuracy counts them as incorrect."
            )
        if m["accuracy"]["scored"] and m["accuracy"]["scored"] < 30:
            warnings.append(f"{mk}: small sample (n={m['accuracy']['scored']}); CIs are wide.")
        if m["mode"] == "mock":
            warnings.append(f"{mk}: MOCK results are simulated and are not model performance.")
    if len(comparisons) > 1:
        warnings.append(f"{len(comparisons)} pairwise tests were run; p-values are Holm-adjusted.")
    return warnings


def judge_human_agreement(store: Store, experiment_id: str, threshold: int = 4) -> dict[str, Any]:
    """Agreement between automated judge and human scores, binarized at `threshold` (>= pass)."""
    judge_rows = [
        r
        for r in store.get_judge_scores(experiment_id)
        if r["status"] == "ok" and r["criterion"] != "_all"
    ]
    reviews = store.get_human_reviews(experiment_id)
    by_key: dict[tuple, dict[str, int]] = defaultdict(dict)
    for r in judge_rows:
        by_key[(r["model_key"], r["case_id"], r["judge_id"])][r["criterion"]] = r["score"]
    out: dict[str, Any] = {}
    criteria = sorted({r["criterion"] for r in judge_rows})
    for crit in criteria:
        j_scores, h_scores = [], []
        for rv in reviews:
            for (mk, cid, _judge_id), scores in by_key.items():
                if (
                    mk == rv["model_key"]
                    and cid == rv["case_id"]
                    and crit in scores
                    and crit in rv["scores"]
                ):
                    j_scores.append(scores[crit])
                    h_scores.append(rv["scores"][crit])
        n = len(j_scores)
        if n == 0:
            out[crit] = {"n": 0, "percent_agreement": None, "kappa": None, "mean_abs_diff": None}
            continue
        jb = [s >= threshold for s in j_scores]
        hb = [s >= threshold for s in h_scores]
        out[crit] = {
            "n": n,
            "percent_agreement": sum(x == y for x, y in zip(jb, hb, strict=True)) / n,
            "kappa": cohens_kappa(jb, hb),
            "mean_abs_diff": sum(abs(x - y) for x, y in zip(j_scores, h_scores, strict=True)) / n,
        }
    # Pass/fail label agreement: judge correctness >= threshold vs human pass/fail label.
    judge_corr = {
        (mk, cid): sc["correctness"] for (mk, cid, _j), sc in by_key.items() if "correctness" in sc
    }
    lab_j: list[bool] = []
    lab_h: list[bool] = []
    for rv in reviews:
        key = (rv["model_key"], rv["case_id"])
        if key in judge_corr and rv["label"] in ("pass", "fail"):
            lab_j.append(judge_corr[key] >= threshold)
            lab_h.append(rv["label"] == "pass")
    n_lab = len(lab_j)
    out["_label_correctness"] = {
        "n": n_lab,
        "percent_agreement": (sum(a == b for a, b in zip(lab_j, lab_h, strict=True)) / n_lab)
        if n_lab
        else None,
        "kappa": cohens_kappa(lab_j, lab_h) if n_lab else None,
    }
    out["_threshold"] = threshold
    return out


def pairwise_summary(store: Store, experiment_id: str) -> dict[str, Any]:
    """Pairwise verdicts, with position-dependent verdicts (order flips) reported explicitly."""
    rows = store.get_pairwise(experiment_id)
    by_case: dict[tuple, dict[str, str]] = defaultdict(dict)
    for r in rows:
        by_case[(r["case_id"], r["model_a"], r["model_b"])][r["order_name"]] = r["winner"]
    consistent = inconsistent = 0
    for orders in by_case.values():
        if len(orders) == 2:
            if orders["random"] == orders["reversed"]:
                consistent += 1
            else:
                inconsistent += 1
    tallies = _counts([r["winner"] for r in rows if r["order_name"] == "random"])
    comparable = consistent + inconsistent
    return {
        "verdicts": tallies,
        "order_consistent": consistent,
        "order_inconsistent_position_dependent": inconsistent,
        "position_consistency_rate": (consistent / comparable) if comparable else None,
        "refused_or_invalid": sum(r["winner"] in ("skipped_budget", "invalid") for r in rows),
    }


def export_rows_csv(store: Store, experiment_id: str) -> str:
    rows = store.get_results(experiment_id)
    responses = _responses(store, experiment_id)
    buf = io.StringIO()
    fields = [
        "experiment_id",
        "model_key",
        "case_id",
        "category",
        "split",
        "method",
        "response_status",
        "score",
        "passed",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "text",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in rows:
        resp = responses[(r["model_key"], r["case_id"])]
        writer.writerow(
            {
                "experiment_id": experiment_id,
                "model_key": r["model_key"],
                "case_id": r["case_id"],
                "category": r["category"],
                "split": r["split"],
                "method": r["method"],
                "response_status": r["response_status"],
                "score": r["score"],
                "passed": "" if r["passed"] is None else int(r["passed"]),
                "latency_ms": resp["latency_ms"],
                "input_tokens": resp["input_tokens"],
                "output_tokens": resp["output_tokens"],
                "estimated_cost_usd": resp["estimated_cost_usd"],
                "text": resp["text"] or "",
            }
        )
    return buf.getvalue()


def export_report_json(store: Store, experiment_id: str) -> str:
    return json.dumps(build_report(store, experiment_id), indent=2, default=str)
