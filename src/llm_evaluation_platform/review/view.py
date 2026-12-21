"""Blinded human-review view: everything a reviewer needs, and nothing that reveals the provider.

The view is built from the stored experiment, its dataset and the queued response. The question and
reference answer come from the same test case ID as the response, which is checked explicitly.
Never included: provider or model identifiers, automated scores, judge scores and explanations,
latency, token usage and cost. Items are displayed in a seeded order that is not grouped by provider.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from llm_evaluation_platform.judging.rubric import CRITERIA, CRITERIA_DESCRIPTIONS, CRITERION_SCALE
from llm_evaluation_platform.persistence.db import Store

DISPLAY_SALT = "review-display-v1"


def display_order(queue_rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Seeded, provider-independent display order. The same seed always gives the same order."""
    return sorted(
        queue_rows,
        key=lambda q: hashlib.sha256(
            f"{seed}|{DISPLAY_SALT}|{q['model_key']}|{q['case_id']}".encode()
        ).hexdigest(),
    )


def build_review_view(
    store: Store, experiment_id: str, model_key: str, case_id: str, position: int, total: int
) -> dict[str, Any]:
    exp = store.get_experiment(experiment_id)
    if exp is None:
        raise KeyError("experiment not found")
    config = json.loads(exp["config_json"])
    dataset = store.get_dataset(exp["dataset_id"], exp["dataset_version"])
    case = dataset.by_id().get(case_id)
    if case is None or case.case_id != case_id:
        raise KeyError(f"test case {case_id} not in dataset {exp['dataset_id']}")
    response = next(
        (
            r
            for r in store.get_responses(experiment_id)
            if r["model_key"] == model_key and r["case_id"] == case_id
        ),
        None,
    )
    if response is None or response["status"] != "ok" or not response["text"]:
        raise ValueError("queued item has no successful response to review")
    return {
        "progress": {"position": position, "total": total, "label": f"Item {position} of {total}"},
        "test_case_id": case.case_id,
        "question": case.input_prompt,
        "system_instructions": config.get("system_prompt") or case.system_prompt,
        "task_constraints": list(case.constraints or []),
        "reference_context": case.reference_context,
        "reference_answer": case.expected_answer,
        "candidate_response": response["text"],
        "rubric": [
            {
                "criterion": c,
                "question": CRITERIA_DESCRIPTIONS[c],
                "scale": {str(k): v for k, v in CRITERION_SCALE[c].items()},
            }
            for c in CRITERIA
        ],
    }


# Keys that must never appear anywhere in a reviewer view (blinding and automated information).
FORBIDDEN_KEYS = {
    "provider",
    "model",
    "model_key",
    "model_returned",
    "passed",
    "score",
    "scores",
    "judge",
    "judge_id",
    "explanation",
    "evidence",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "estimated_cost_usd",
    "cost",
    "reason",
    "details",
}


def forbidden_keys_in(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                found.add(k)
            found |= forbidden_keys_in(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= forbidden_keys_in(v)
    return found


DISPLAY_SEED = 20261221  # same seed used to select the queued items for the P1 benchmark
