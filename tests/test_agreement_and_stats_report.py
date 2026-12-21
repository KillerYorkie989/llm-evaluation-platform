import asyncio

from llm_evaluation_platform.datasets.seed import build_datasets
from llm_evaluation_platform.judging.judges import MockJudge, judge_experiment
from llm_evaluation_platform.judging.rubric import CRITERIA
from llm_evaluation_platform.orchestration.runner import ExperimentConfig, run_experiment
from llm_evaluation_platform.providers.base import ModelConfig
from llm_evaluation_platform.reporting import build_report, judge_human_agreement
from llm_evaluation_platform.review.queue import enqueue_failures, submit_review


def test_judge_human_agreement_on_reviewed_items(store, registry):
    dev = build_datasets()[0]
    model = ModelConfig(
        provider="mock", model="a", mode="mock", label="a", mock_accuracy=0.0, mock_latency_ms=0
    )
    cfg = ExperimentConfig(
        name="agree",
        dataset_id="original-dev",
        case_limit=6,
        models=[model],
        max_retries=0,
        timeout_s=2,
    )
    exp = asyncio.run(run_experiment(store, registry, dev, cfg, session_id="s", backoff_s=0))
    exp_id = exp["experiment_id"]
    asyncio.run(judge_experiment(store, dev, exp_id, MockJudge()))
    enqueue_failures(store, exp_id)  # accuracy 0 -> every successful response is queued
    judged = {(r["case_id"], r["criterion"]): r["score"] for r in store.get_judge_scores(exp_id)}
    for item in store.review_queue(exp_id):
        cid = item["case_id"]
        human = {c: judged[(cid, c)] for c in CRITERIA}  # human agrees exactly with judge
        submit_review(store, exp_id, item["model_key"], cid, "rev", human, "pass")
    agreement = judge_human_agreement(store, exp_id)
    assert agreement["correctness"]["n"] == len(store.review_queue(exp_id))
    assert agreement["correctness"]["percent_agreement"] == 1.0
    assert agreement["correctness"]["mean_abs_diff"] == 0.0
    # Human scores never overwrite automated results or judge scores
    assert all(r["status"] == "ok" for r in store.get_judge_scores(exp_id))
    report = build_report(store, exp_id)
    assert report["judge_agreement"]["correctness"]["n"] > 0
