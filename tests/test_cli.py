"""CLI execution tests. Uses a temporary database and mock models only. No network."""

import json

import pytest

from llm_evaluation_platform.cli import main

MOCK_CONFIG = {
    "name": "cli mock run",
    "dataset_id": "original-heldout",
    "dataset_version": "1.0.0",
    "split": "heldout",
    "case_limit": 6,
    "models": [
        {
            "provider": "mock",
            "model": "sim-a",
            "mode": "mock",
            "label": "sim-a",
            "mock_accuracy": 1.0,
            "mock_latency_ms": 0,
            "input_price_per_mtok": 1.0,
            "output_price_per_mtok": 2.0,
        },
        {
            "provider": "mock",
            "model": "sim-b",
            "mode": "mock",
            "label": "sim-b",
            "mock_accuracy": 0.5,
            "mock_latency_ms": 0,
        },
    ],
    "concurrency": 2,
    "timeout_s": 2,
    "max_retries": 0,
    "max_requests": 50,
    "max_estimated_cost_usd": 1.0,
    "judge": {
        "judge_kind": "mock",
        "rubric": True,
        "pairwise": [{"a": "sim-a", "b": "sim-b"}],
        "sample_cases": 3,
    },
}

TEMPLATE = "config/live-benchmark.example.json"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_EVAL_DB", str(tmp_path / "cli.db"))
    monkeypatch.setenv("LLM_EVAL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LLM_EVAL_ENABLE_LIVE", raising=False)
    return tmp_path


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_template_is_refused_until_prices_and_models_are_filled(env, capsys):
    assert main(["run", TEMPLATE, "--dry-run"]) == 2
    assert "input_price_per_mtok" in capsys.readouterr().err


def test_dry_run_estimates_without_sending_requests(env, capsys):
    cfg = _write(env / "cfg.json", MOCK_CONFIG)
    assert main(["run", cfg, "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    est = out["estimate"]
    assert est["cases"] == 6
    assert est["generation_requests_max"] == 12
    assert est["judge_requests_max"] == 0  # mock judge makes no requests
    assert out["live_requested"] is False


def test_live_run_refused_without_explicit_activation(env, capsys):
    live = json.loads(json.dumps(MOCK_CONFIG))
    live["models"][0] = {
        "provider": "openai",
        "model": "placeholder-id",
        "mode": "live",
        "label": "live-a",
        "input_price_per_mtok": 1.0,
        "output_price_per_mtok": 2.0,
    }
    live["judge"]["pairwise"] = []  # sim-a was replaced, so drop its pairwise reference
    assert main(["run", _write(env / "live.json", live)]) == 3
    assert "LLM_EVAL_ENABLE_LIVE" in capsys.readouterr().err


def test_mock_run_then_resume_then_export(env, capsys):
    cfg = _write(env / "cfg.json", MOCK_CONFIG)
    assert main(["run", cfg]) == 0
    first = json.loads(capsys.readouterr().out)
    exp_id = first["experiment_id"]
    assert first["status"] in {"completed", "completed_with_failures"}
    assert first["budget"]["by_kind"]["generation"]["mock"]["requests"] == 12
    assert first["judging"]["judged_cases"] == 3
    assert first["judging"]["rubric"]["ok"] == 6  # 3 sampled cases x 2 models
    assert first["judging"]["pairwise:sim-a|sim-b"]["ok"] == 6  # 3 cases x 2 orders

    # Resume the same experiment: completed items are not redone; budget totals carry over.
    assert main(["run", cfg, "--experiment-id", exp_id]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["experiment_id"] == exp_id
    assert resumed["budget"]["by_kind"]["generation"]["mock"]["requests"] == 12

    json_out = env / "report.json"
    assert main(["report", exp_id, "--format", "json", "--out", str(json_out)]) == 0
    report = json.loads(json_out.read_text())
    assert report["experiment"]["experiment_id"] == exp_id
    assert "budget" in report

    csv_out = env / "rows.csv"
    assert main(["report", exp_id, "--format", "csv", "--out", str(csv_out)]) == 0
    lines = csv_out.read_text().strip().splitlines()
    assert len(lines) == 1 + 12


def test_resume_with_changed_configuration_is_rejected(env, capsys):
    cfg_path = _write(env / "cfg.json", MOCK_CONFIG)
    assert main(["run", cfg_path]) == 0
    exp_id = json.loads(capsys.readouterr().out)["experiment_id"]
    changed = dict(MOCK_CONFIG, max_requests=60)
    assert main(["run", _write(env / "changed.json", changed), "--experiment-id", exp_id]) == 1
    assert "changed" in capsys.readouterr().err


def test_report_for_unknown_experiment_fails_cleanly(env, capsys):
    assert main(["report", "does-not-exist"]) == 2
    assert "not found" in capsys.readouterr().err


def test_enqueue_review_queues_failures_and_sample(env, capsys):
    cfg = _write(env / "cfg.json", MOCK_CONFIG)
    assert main(["run", cfg]) == 0
    exp_id = json.loads(capsys.readouterr().out)["experiment_id"]
    assert main(["enqueue-review", exp_id, "--sample-rate", "0.5"]) == 0
    out = json.loads(capsys.readouterr().out)
    # a failure can also be drawn into the sample; the queue deduplicates, so total <= sum
    assert 0 < out["queue_total"] <= out["queued_failures"] + out["queued_sample"]
    assert main(["enqueue-review", exp_id, "--sample-rate", "2"]) == 2
