"""Lightweight, deterministic audit of dataset items.

Checks duplicate IDs and prompts (exact, normalized and near-duplicate across splits),
expected-answer validity against each item's own metric, grounded-answer presence in context,
and provenance. It does not adjudicate factual correctness; that needs human subject review.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

from llm_evaluation_platform.datasets.schema import Dataset, EvaluationMethod, TestCase
from llm_evaluation_platform.scoring.constraints import check_constraints
from llm_evaluation_platform.scoring.metrics import (
    json_schema_valid,
    normalize_text,
    numeric_match,
)

NEAR_DUPLICATE_JACCARD = 0.6


def _tokens(case: TestCase) -> set[str]:
    return set(normalize_text(f"{case.input_prompt} {case.reference_context or ''}").split())


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _answer_check(case: TestCase) -> tuple[bool, str]:
    """Validate the expected answer against the item's own deterministic metric."""
    m = case.evaluation_method
    if m == EvaluationMethod.NUMERIC:
        try:
            float(case.expected_answer.replace(",", ""))
        except ValueError:
            return False, "numeric expected answer is not a number"
        score, _ = numeric_match(case.expected_answer, case.expected_answer)
        return score == 1.0, "numeric self-check"
    if m == EvaluationMethod.JSON_SCHEMA:
        score, err = json_schema_valid(case.expected_answer or "", case.json_schema or {})
        return score == 1.0, err or "schema valid"
    if m == EvaluationMethod.INSTRUCTION_CONSTRAINTS:
        results = check_constraints(case.expected_answer or "", case.constraints or [])
        bad = [r["type"] for r in results if not r["satisfied"]]
        return not bad, f"unsatisfied: {bad}" if bad else "all constraints satisfied"
    return True, "text answer; not machine-checkable"


def audit(dataset_list: list[Dataset]) -> dict[str, Any]:
    cases = [(ds.dataset_id, c) for ds in dataset_list for c in ds.cases]
    ids = Counter(c.case_id for _, c in cases)
    findings: dict[str, Any] = {
        "total_items": len(cases),
        "datasets": {ds.dataset_id: len(ds.cases) for ds in dataset_list},
        "duplicate_case_ids": sorted(k for k, v in ids.items() if v > 1),
    }

    exact = defaultdict(list)
    normalized = defaultdict(list)
    for _ds_id, c in cases:
        exact[c.input_prompt].append(c.case_id)
        normalized[normalize_text(c.input_prompt)].append(c.case_id)
    findings["exact_duplicate_prompts"] = [v for v in exact.values() if len(v) > 1]
    findings["normalized_duplicate_prompts"] = [v for v in normalized.values() if len(v) > 1]

    near = []
    toks = [(ds_id, c, _tokens(c)) for ds_id, c in cases]
    for (_da, ca, ta), (_db, cb, tb) in combinations(toks, 2):
        if ca.case_id == cb.case_id:
            continue
        sim = _jaccard(ta, tb)
        if sim >= NEAR_DUPLICATE_JACCARD:
            near.append(
                {
                    "a": ca.case_id,
                    "b": cb.case_id,
                    "split_a": ca.split.value,
                    "split_b": cb.split.value,
                    "jaccard": round(sim, 3),
                }
            )
    near.sort(key=lambda x: -x["jaccard"])
    findings["near_duplicates_jaccard_ge_0_6"] = near
    findings["cross_split_near_duplicates"] = [n for n in near if n["split_a"] != n["split_b"]]

    answer_problems = []
    for _, c in cases:
        ok, note = _answer_check(c)
        if not ok:
            answer_problems.append({"case_id": c.case_id, "note": note})
    findings["expected_answer_problems"] = answer_problems

    grounded = [c for _, c in cases if c.reference_context]
    not_in_context = [
        c.case_id
        for c in grounded
        if c.expected_answer
        and not c.expected_answer.lower().startswith("the context does not")
        and normalize_text(c.expected_answer) not in normalize_text(c.reference_context)
    ]
    findings["grounded_answers_not_verbatim_in_context"] = not_in_context

    findings["provenance"] = {
        "origins": dict(Counter(c.provenance.origin for _, c in cases)),
        "licenses": dict(Counter(c.provenance.license for _, c in cases)),
        "standardized_benchmark_items": sum(c.provenance.standardized_benchmark for _, c in cases),
        "items_missing_attribution": sum(not c.provenance.attribution for _, c in cases),
    }
    findings["category_counts"] = dict(Counter(c.category.value for _, c in cases))
    findings["method_counts"] = dict(Counter(c.evaluation_method.value for _, c in cases))
    return findings
