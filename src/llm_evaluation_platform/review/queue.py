"""Human review queue and scoring (milestone 1.5). Human judgments never overwrite automated scores."""

from __future__ import annotations

import hashlib

from llm_evaluation_platform.judging.rubric import CRITERIA
from llm_evaluation_platform.persistence.db import Store

LABELS = ("pass", "fail", "unsure")


def enqueue_failures(store: Store, experiment_id: str) -> int:
    """Queue every successful response that failed its deterministic metric."""
    queued = 0
    for r in store.get_results(experiment_id):
        if r["response_status"] == "ok" and r["passed"] is False:
            store.enqueue_review(experiment_id, r["model_key"], r["case_id"], "deterministic_fail")
            queued += 1
    return queued


def enqueue_sample(store: Store, experiment_id: str, rate: float, salt: str = "review-v1") -> int:
    """Queue a deterministic pseudo-random sample of successful responses (hash-based)."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be between 0 and 1")
    queued = 0
    for r in store.get_results(experiment_id):
        if r["response_status"] != "ok":
            continue
        digest = hashlib.sha256(f"{salt}|{r['model_key']}|{r['case_id']}".encode()).digest()
        if int.from_bytes(digest[:8], "big") / 2**64 < rate:
            store.enqueue_review(experiment_id, r["model_key"], r["case_id"], "sample")
            queued += 1
    return queued


def submit_review(
    store: Store,
    experiment_id: str,
    model_key: str,
    case_id: str,
    reviewer: str,
    scores: dict[str, int],
    label: str,
    annotation: str = "",
) -> str:
    if not reviewer.strip():
        raise ValueError("reviewer is required")
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if set(scores) != set(CRITERIA):
        raise ValueError(f"scores must cover exactly {list(CRITERIA)}")
    if any(not isinstance(v, int) or not 1 <= v <= 5 for v in scores.values()):
        raise ValueError("each score must be an integer from 1 to 5")
    queue_items = {(q["model_key"], q["case_id"]) for q in store.review_queue(experiment_id)}
    if (model_key, case_id) not in queue_items:
        raise ValueError("item is not in the review queue for this experiment")
    name = reviewer.strip().casefold()
    for existing in store.find_reviews_for_item(experiment_id, model_key, case_id):
        if existing["reviewer"].strip().casefold() == name:
            raise DuplicateReviewError(
                "this reviewer has already submitted a review for this item; the saved review is kept"
            )
    review_id = store.save_human_review(
        experiment_id, model_key, case_id, reviewer.strip(), scores, label, annotation
    )
    store.reconcile_review_queue(experiment_id)
    return review_id


class DuplicateReviewError(ValueError):
    """The same reviewer (case-insensitive) already reviewed this item."""


def enqueue_exact(
    store: Store,
    experiment_id: str,
    per_model: int,
    seed: int,
    case_ids: set[str] | None = None,
) -> int:
    """Queue exactly `per_model` successful responses for each model, chosen by a seeded hash.

    Fixed seed and fixed inputs give the same selection every time, so the review set can be
    specified before the run. Models with fewer successful responses queue all they have.
    """
    if per_model < 1:
        raise ValueError("per_model must be at least 1")
    by_model: dict[str, list[dict]] = {}
    for r in store.get_results(experiment_id):
        if r["response_status"] == "ok" and (case_ids is None or r["case_id"] in case_ids):
            by_model.setdefault(r["model_key"], []).append(r)
    queued = 0
    for model_key in sorted(by_model):
        ranked = sorted(
            by_model[model_key],
            key=lambda r: hashlib.sha256(
                f"{seed}|{r['model_key']}|{r['case_id']}".encode()
            ).hexdigest(),
        )
        for r in ranked[:per_model]:
            store.enqueue_review(experiment_id, r["model_key"], r["case_id"], "seeded_sample")
            queued += 1
    return queued
