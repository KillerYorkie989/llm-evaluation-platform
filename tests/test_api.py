import pytest
from fastapi.testclient import TestClient

from llm_evaluation_platform.api.app import create_app
from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.registry import ProviderRegistry


@pytest.fixture
def client(tmp_path):
    settings = Settings(database_path=tmp_path / "api.db", data_dir=tmp_path, live_enabled=False)
    store = Store(":memory:")
    app = create_app(settings, store=store, registry=ProviderRegistry(settings))
    return TestClient(app)


DEMO_CONFIG = {
    "name": "api test",
    "dataset_id": "original-dev",
    "case_limit": 5,
    "concurrency": 2,
    "timeout_s": 2,
    "max_retries": 0,
    "models": [
        {
            "provider": "mock",
            "model": "sim",
            "mode": "mock",
            "label": "sim-a",
            "mock_accuracy": 1.0,
            "mock_latency_ms": 0,
        }
    ],
}


def test_health_reports_live_mode_disabled(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["live_mode_enabled"] is False


def test_lists_datasets_and_rejects_unknown(client):
    ids = {d["dataset_id"] for d in client.get("/datasets").json()}
    assert {"original-dev", "original-heldout"} <= ids
    assert client.get("/datasets/original-dev").json()["case_count"] == 89
    assert client.get("/datasets/nope").status_code == 404


def test_create_experiment_and_fetch_results(client):
    r = client.post("/experiments", json=DEMO_CONFIG)
    assert r.status_code == 201, r.text
    exp_id = r.json()["experiment_id"]
    assert client.get(f"/experiments/{exp_id}").json()["mode"] == "mock"
    results = client.get(f"/experiments/{exp_id}/results").json()
    assert len(results) == 5
    report = client.get(f"/experiments/{exp_id}/report").json()
    assert report["models"]["sim-a"]["mode"] == "mock"
    csv_text = client.get(f"/experiments/{exp_id}/export.csv").text
    assert csv_text.startswith("experiment_id,")


def test_sessions_isolate_experiments(client):
    exp_id = client.post(
        "/experiments", json=DEMO_CONFIG, headers={"X-Session-ID": "visitor-one"}
    ).json()["experiment_id"]
    other = client.get(f"/experiments/{exp_id}", headers={"X-Session-ID": "visitor-two"})
    assert other.status_code == 404
    assert client.get("/experiments", headers={"X-Session-ID": "visitor-two"}).json() == []
    assert len(client.get("/experiments", headers={"X-Session-ID": "visitor-one"}).json()) == 1


def test_invalid_session_header_rejected(client):
    assert client.get("/experiments", headers={"X-Session-ID": "bad id!"}).status_code == 400


def test_live_model_rejected_by_api_without_activation(client):
    config = {
        **DEMO_CONFIG,
        "models": [
            {
                "provider": "openai",
                "model": "m",
                "mode": "live",
                "input_price_per_mtok": 1.0,
                "output_price_per_mtok": 2.0,
            }
        ],
    }
    r = client.post("/experiments", json=config)
    assert r.status_code == 403
    assert "disabled" in r.text


def test_demo_endpoint_runs_mock_pipeline(client):
    r = client.post("/demo/run", json={"split": "heldout"})
    assert r.status_code == 201
    assert r.json()["cases"] == 26


def test_resume_endpoint_is_session_scoped(client):
    exp_id = client.post("/experiments", json=DEMO_CONFIG).json()["experiment_id"]
    r = client.post(f"/experiments/{exp_id}/resume", headers={"X-Session-ID": "intruder"})
    assert r.status_code == 404
