"""Regression tests: review-queue status must follow saved human reviews, and duplicates are refused.

Uses a temporary database. No network, no keys, no owner data.
"""

from __future__ import annotations

import json

import pytest

from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.review.queue import DuplicateReviewError, submit_review

EXP = "exp-regression"
SCORES = {
    "correctness": 4,
    "relevance": 5,
    "completeness": 4,
    "groundedness": 5,
    "instruction_adherence": 5,
}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.sqlite3")
    s.enqueue_review(EXP, "a", "case-1", "seeded_sample")
    s.enqueue_review(EXP, "a", "case-2", "seeded_sample")
    yield s
    s.close()


def stored_status(store, case_id):
    return next(q["status"] for q in store.review_queue(EXP) if q["case_id"] == case_id)


def test_submit_marks_item_completed_in_stored_status(store):
    assert stored_status(store, "case-1") == "pending"
    submit_review(store, EXP, "a", "case-1", "Reviewer One", SCORES, "pass")
    assert stored_status(store, "case-1") == "completed"
    assert stored_status(store, "case-2") == "pending"


def test_reconcile_reports_completed_and_pending_counts(store):
    submit_review(store, EXP, "a", "case-1", "Reviewer One", SCORES, "pass")
    counts = store.reconcile_review_queue(EXP, apply=False)
    assert counts == {"total": 2, "completed": 1, "pending": 1}


def test_reconcile_fixes_stale_status_without_touching_scores(store):
    submit_review(store, EXP, "a", "case-1", "Reviewer One", SCORES, "pass")
    # Simulate the original defect: a review exists but the stored status was never updated.
    with store.tx() as c:
        c.execute("UPDATE review_queue SET status = 'pending' WHERE experiment_id = ?", (EXP,))
    before_reviews = [dict(r) for r in store.get_human_reviews(EXP)]
    store.reconcile_review_queue(EXP, apply=True)
    assert stored_status(store, "case-1") == "completed"
    assert stored_status(store, "case-2") == "pending"
    after_reviews = [dict(r) for r in store.get_human_reviews(EXP)]
    assert after_reviews == before_reviews


def test_reconcile_is_idempotent(store):
    submit_review(store, EXP, "a", "case-1", "Reviewer One", SCORES, "pass")
    first = store.reconcile_review_queue(EXP, apply=True)
    second = store.reconcile_review_queue(EXP, apply=True)
    assert first == second
    assert stored_status(store, "case-1") == "completed"


def test_same_reviewer_cannot_submit_twice_for_same_item(store):
    submit_review(store, EXP, "a", "case-1", "Reviewer One", SCORES, "pass")
    with pytest.raises(DuplicateReviewError):
        submit_review(store, EXP, "a", "case-1", "reviewer one", {**SCORES, "relevance": 1}, "fail")
    reviews = store.find_reviews_for_item(EXP, "a", "case-1")
    assert len(reviews) == 1
    assert json.loads(reviews[0]["scores"]) == SCORES  # original scores preserved
    assert reviews[0]["label"] == "pass"


def test_different_reviewers_may_both_review_the_same_item(store):
    submit_review(store, EXP, "a", "case-1", "Reviewer One", SCORES, "pass")
    submit_review(store, EXP, "a", "case-1", "Reviewer Two", SCORES, "pass")
    assert len(store.find_reviews_for_item(EXP, "a", "case-1")) == 2


def test_reviews_outside_the_queue_are_still_refused(store):
    with pytest.raises(ValueError):
        submit_review(store, EXP, "a", "not-queued", "Reviewer One", SCORES, "pass")
