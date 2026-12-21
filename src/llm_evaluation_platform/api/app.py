"""FastAPI application: health, datasets, experiments and results.

Sessions: every experiment belongs to the session given in the X-Session-ID header (default
"public-demo"). Reads and resumes only return experiments from the caller's session. This
isolates demo visitors from each other. It is NOT authentication.
"""

import asyncio
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from llm_evaluation_platform import __version__
from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.demo import ensure_seed_datasets, run_demo
from llm_evaluation_platform.judging.judges import MockJudge, judge_experiment
from llm_evaluation_platform.orchestration.runner import ExperimentConfig, run_experiment
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.base import LiveModeError
from llm_evaluation_platform.providers.registry import ProviderRegistry, build_registry
from llm_evaluation_platform.reporting import build_report, export_rows_csv

DEFAULT_SESSION = "public-demo"


def get_session(x_session_id: Annotated[str | None, Header()] = None) -> str:
    if x_session_id is None:
        return DEFAULT_SESSION
    if not (1 <= len(x_session_id) <= 64) or not x_session_id.replace("-", "").isalnum():
        raise HTTPException(400, "invalid X-Session-ID")
    return x_session_id


Session = Annotated[str, Depends(get_session)]


class DemoRequest(BaseModel):
    split: str = "dev"


def create_app(
    settings: Settings | None = None,
    *,
    store: Store | None = None,
    registry: ProviderRegistry | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or Store(settings.database_path)
    registry = registry or build_registry(settings)
    ensure_seed_datasets(store)

    app = FastAPI(title="LLM Evaluation Platform", version=__version__)
    app.state.store = store
    app.state.registry = registry

    def _exp_or_404(experiment_id: str, session: str) -> dict[str, Any]:
        exp = store.get_experiment(experiment_id, session)
        if exp is None:
            raise HTTPException(404, "experiment not found")
        return exp

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "live_mode_enabled": settings.live_enabled,
            "database": "sqlite",
        }

    @app.get("/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        return store.list_datasets()

    @app.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict[str, Any]:
        ds = store.get_dataset(dataset_id)
        if ds is None:
            raise HTTPException(404, "dataset not found")
        return {
            "dataset_id": ds.dataset_id,
            "version": ds.version,
            "split": ds.split,
            "content_hash": ds.content_hash(),
            "description": ds.description,
            "case_count": len(ds.cases),
            "cases": [c.model_dump(mode="json") for c in ds.cases],
        }

    @app.post("/experiments", status_code=201)
    def create_experiment(config: ExperimentConfig, session: Session) -> dict[str, Any]:
        ds = store.get_dataset(config.dataset_id, config.dataset_version)
        if ds is None:
            raise HTTPException(404, "dataset not found")
        try:
            return asyncio.run(run_experiment(store, registry, ds, config, session_id=session))
        except LiveModeError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/demo/run", status_code=201)
    def run_mock_demo(body: DemoRequest, session: Session) -> dict[str, Any]:
        from llm_evaluation_platform.datasets.schema import Split

        try:
            split = Split(body.split)
        except ValueError as exc:
            raise HTTPException(422, "split must be dev or heldout") from exc
        return asyncio.run(run_demo(store, registry, session_id=session, split=split))

    @app.get("/experiments")
    def list_experiments(session: Session) -> list[dict[str, Any]]:
        return store.list_experiments(session)

    @app.get("/experiments/{experiment_id}")
    def get_experiment(experiment_id: str, session: Session) -> dict[str, Any]:
        exp = _exp_or_404(experiment_id, session)
        return {**exp, "response_counts": store.count_responses(experiment_id)}

    @app.get("/experiments/{experiment_id}/report")
    def experiment_report(experiment_id: str, session: Session) -> dict[str, Any]:
        _exp_or_404(experiment_id, session)
        return build_report(store, experiment_id)

    @app.get("/experiments/{experiment_id}/results")
    def experiment_results(experiment_id: str, session: Session) -> list[dict[str, Any]]:
        _exp_or_404(experiment_id, session)
        return store.get_results(experiment_id)

    @app.get("/experiments/{experiment_id}/export.csv", response_class=PlainTextResponse)
    def export_csv(experiment_id: str, session: Session) -> str:
        _exp_or_404(experiment_id, session)
        return export_rows_csv(store, experiment_id)

    @app.post("/experiments/{experiment_id}/resume")
    def resume_experiment(experiment_id: str, session: Session, request: Request) -> dict[str, Any]:
        exp = _exp_or_404(experiment_id, session)
        ds = store.get_dataset(exp["dataset_id"], exp["dataset_version"])
        if ds is None:
            raise HTTPException(404, "dataset not found")
        config = ExperimentConfig.model_validate_json(exp["config_json"])
        try:
            return asyncio.run(
                run_experiment(
                    store, registry, ds, config, session_id=session, experiment_id=experiment_id
                )
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/experiments/{experiment_id}/judge")
    def judge_mock(experiment_id: str, session: Session) -> dict[str, int]:
        exp = _exp_or_404(experiment_id, session)
        ds = store.get_dataset(exp["dataset_id"], exp["dataset_version"])
        return asyncio.run(judge_experiment(store, ds, experiment_id, MockJudge()))

    return app
