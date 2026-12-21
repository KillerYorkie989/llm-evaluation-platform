"""Regression tests for the blinded human-review view. No network access."""

import asyncio
import json

import pytest

from llm_evaluation_platform.datasets.seed import build_datasets
from llm_evaluation_platform.judging.judges import MockJudge, judge_experiment
from llm_evaluation_platform.judging.rubric import CRITERIA, CRITERION_SCALE
from llm_evaluation_platform.orchestration.runner import ExperimentConfig, run_experiment
from llm_evaluation_platform.providers.base import ModelConfig
from llm_evaluation_platform.review.queue import enqueue_exact, submit_review
from llm_evaluation_platform.review.view import (
    DISPLAY_SEED,
    build_review_view,
    display_order,
    forbidden_keys_in,
)

VIEW_ORDER = [
    "progress",
    "test_case_id",
    "question",
    "system_instructions",
    "task_constraints",
    "reference_context",
    "reference_answer",
    "candidate_response",
    "rubric",
]


@pytest.fixture
def review_experiment(store, registry):
    dev = build_datasets()[0]
    store.save_dataset(dev)  # the app seeds datasets at startup; tests must do the same
    models = [
        ModelConfig(
            provider="mock",
            model="sim-a",
            mode="mock",
            label="model-alpha",
            mock_accuracy=1.0,
            mock_latency_ms=0,
            input_price_per_mtok=1.0,
            output_price_per_mtok=2.0,
        ),
        ModelConfig(
            provider="mock",
            model="sim-b",
            mode="mock",
            label="model-beta",
            mock_accuracy=0.5,
            mock_latency_ms=0,
        ),
    ]
    cfg = ExperimentConfig(
        name="review view",
        dataset_id="original-dev",
        case_limit=6,
        models=models,
        max_retries=0,
        timeout_s=2,
        system_prompt=None,
    )
    summary = asyncio.run(run_experiment(store, registry, dev, cfg, session_id="s", backoff_s=0))
    exp = summary["experiment_id"]
    asyncio.run(judge_experiment(store, dev, exp, MockJudge()))  # judge data must stay hidden
    enqueue_exact(store, exp, per_model=3, seed=DISPLAY_SEED)
    return store, exp, dev


def test_fields_appear_in_the_required_order(review_experiment):
    store, exp, _ = review_experiment
    item = store.review_queue(exp)[0]
    view = build_review_view(store, exp, item["model_key"], item["case_id"], 1, 6)
    assert list(view) == VIEW_ORDER


def test_question_and_reference_belong_to_the_exact_queued_case(review_experiment):
    store, exp, dev = review_experiment
    by_id = dev.by_id()
    responses = {(r["model_key"], r["case_id"]): r for r in store.get_responses(exp)}
    for pos, item in enumerate(display_order(store.review_queue(exp), DISPLAY_SEED), start=1):
        view = build_review_view(store, exp, item["model_key"], item["case_id"], pos, 6)
        case = by_id[item["case_id"]]
        assert view["test_case_id"] == item["case_id"] == case.case_id
        assert view["question"] == case.input_prompt
        assert view["reference_answer"] == case.expected_answer
        assert view["candidate_response"] == responses[(item["model_key"], item["case_id"])]["text"]


def test_view_hides_provider_model_scores_latency_and_cost(review_experiment):
    store, exp, _ = review_experiment
    for item in store.review_queue(exp):
        view = build_review_view(store, exp, item["model_key"], item["case_id"], 1, 6)
        assert forbidden_keys_in(view) == set()
        text = json.dumps(view)
        for label in ("model-alpha", "model-beta", "sim-a", "sim-b", "mock-lexical", "judge"):
            assert label not in text


def test_rubric_lists_every_criterion_with_scale_anchors(review_experiment):
    store, exp, _ = review_experiment
    item = store.review_queue(exp)[0]
    view = build_review_view(store, exp, item["model_key"], item["case_id"], 1, 6)
    assert [r["criterion"] for r in view["rubric"]] == list(CRITERIA)
    for row in view["rubric"]:
        assert set(row["scale"]) == {"1", "3", "5"}
        assert row["scale"]["1"] == CRITERION_SCALE[row["criterion"]][1]


def test_display_order_is_seeded_and_not_grouped_by_provider(review_experiment):
    store, exp, _ = review_experiment
    queue = store.review_queue(exp)
    first = [q["model_key"] for q in display_order(queue, DISPLAY_SEED)]
    again = [q["model_key"] for q in display_order(list(reversed(queue)), DISPLAY_SEED)]
    assert first == again  # same seed, same order, regardless of input order
    assert first != sorted(first)  # not grouped by provider


def test_completed_reviews_and_selection_are_preserved(review_experiment):
    store, exp, _ = review_experiment
    before = [
        (q["model_key"], q["case_id"]) for q in display_order(store.review_queue(exp), DISPLAY_SEED)
    ]
    item = store.review_queue(exp)[0]
    scores = {c: 4 for c in CRITERIA}
    submit_review(store, exp, item["model_key"], item["case_id"], "reviewer-x", scores, "pass")
    after = [
        (q["model_key"], q["case_id"]) for q in display_order(store.review_queue(exp), DISPLAY_SEED)
    ]
    assert before == after
    assert store.get_human_reviews(exp)[0]["scores"] == scores
    # the completed item is still viewable and unchanged
    view = build_review_view(store, exp, item["model_key"], item["case_id"], 1, 6)
    assert view["test_case_id"] == item["case_id"]


def test_unsuccessful_response_cannot_be_presented_for_review(review_experiment):
    store, exp, _ = review_experiment
    store.upsert_response(
        exp,
        "model-alpha",
        "math-001",
        {"provider": "mock", "model": "sim-a", "status": "error", "error": "x", "attempts": 1},
        "mock",
    )
    with pytest.raises(ValueError):
        build_review_view(store, exp, "model-alpha", "math-001", 1, 6)
