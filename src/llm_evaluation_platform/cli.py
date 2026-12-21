"""Command-line entry points.

seed, demo, validate, import-gsm8k    dataset and mock workflows
run CONFIG.json                       validated experiment execution (dry-run, live gate, resume)
report EXPERIMENT_ID                  JSON or CSV export of a stored experiment
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from llm_evaluation_platform.config import PROJECT_ROOT, Settings
from llm_evaluation_platform.datasets.importers import import_gsm8k_jsonl
from llm_evaluation_platform.datasets.loaders import (
    load_dataset_csv,
    load_dataset_json,
    save_dataset_json,
)
from llm_evaluation_platform.datasets.schema import Split
from llm_evaluation_platform.datasets.seed import write_seed_files
from llm_evaluation_platform.demo import ensure_seed_datasets, run_demo
from llm_evaluation_platform.judging.judges import run_judging
from llm_evaluation_platform.orchestration.budget import BudgetLedger
from llm_evaluation_platform.orchestration.runner import (
    ExperimentConfig,
    estimate_run,
    run_experiment,
    select_cases,
)
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.registry import build_registry
from llm_evaluation_platform.reporting import build_report, export_rows_csv
from llm_evaluation_platform.review.queue import enqueue_exact, enqueue_failures, enqueue_sample

EXIT_OK, EXIT_INVALID, EXIT_LIVE_DISABLED = 0, 2, 3


def _live_requested(config: ExperimentConfig) -> bool:
    if any(m.mode == "live" for m in config.models):
        return True
    return bool(config.judge and config.judge.judge_kind == "llm")


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    try:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config = ExperimentConfig.model_validate(raw)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read configuration: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except ValidationError as exc:
        print("error: invalid experiment configuration:", file=sys.stderr)
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"])
            print(f"  - {loc}: {err['msg']}", file=sys.stderr)
        return EXIT_INVALID

    store = Store(settings.database_path)
    ensure_seed_datasets(store)
    dataset = store.get_dataset(config.dataset_id, config.dataset_version)
    if dataset is None:
        print(f"error: dataset {config.dataset_id!r} not found", file=sys.stderr)
        return EXIT_INVALID
    try:
        estimate = estimate_run(dataset, config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "live_requested": _live_requested(config),
                    "live_enabled": settings.live_enabled,
                    "estimate": estimate,
                },
                indent=2,
            )
        )
        return EXIT_OK

    if _live_requested(config) and not settings.live_enabled:
        print(
            "error: live requests are requested but LLM_EVAL_ENABLE_LIVE is not true. "
            "Refusing to run.",
            file=sys.stderr,
        )
        return EXIT_LIVE_DISABLED

    registry = build_registry(settings)
    ledger = BudgetLedger(
        config.max_requests, config.max_estimated_cost_usd, config.max_provider_cost_usd
    )
    try:
        summary = asyncio.run(
            run_experiment(
                store,
                registry,
                dataset,
                config,
                session_id=args.session,
                experiment_id=args.experiment_id,
                ledger=ledger,
            )
        )
    except (ValueError, KeyError) as exc:  # e.g. changed configuration on resume
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID if isinstance(exc, KeyError) else 1
    exp_id = summary["experiment_id"]
    judging = asyncio.run(
        run_judging(
            store,
            registry,
            dataset,
            exp_id,
            config.judge,
            ledger,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries,
            concurrency=config.concurrency,
            max_output_tokens=config.max_output_tokens,
            case_ids=[c.case_id for c in select_cases(dataset, config)],
        )
    )
    print(
        json.dumps(
            {
                "experiment_id": exp_id,
                "status": summary["status"],
                "mode": summary["mode"],
                "response_counts": summary["response_counts"],
                "judging": judging,
                "budget": ledger.summary(),
                "estimate": estimate,
            },
            indent=2,
            default=str,
        )
    )
    return EXIT_OK


def cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    store = Store(settings.database_path)
    if store.get_experiment(args.experiment_id) is None:
        print(f"error: experiment {args.experiment_id} not found", file=sys.stderr)
        return EXIT_INVALID
    if args.format == "csv":
        text = export_rows_csv(store, args.experiment_id)
    else:
        text = json.dumps(build_report(store, args.experiment_id), indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("seed", help="Write original datasets to data/datasets and the database")

    demo = sub.add_parser("demo", help="Run the deterministic mock demonstration (no API keys)")
    demo.add_argument("--split", choices=["dev", "heldout"], default="dev")

    val = sub.add_parser("validate", help="Validate a dataset JSON or CSV file")
    val.add_argument("path")
    val.add_argument("--dataset-id", default="custom")
    val.add_argument("--version", default="1.0.0")
    val.add_argument("--split", choices=["dev", "heldout"], default="dev")

    gsm = sub.add_parser("import-gsm8k", help="Import a LOCAL GSM8K JSONL file (MIT license)")
    gsm.add_argument("path")
    gsm.add_argument("--split", choices=["dev", "heldout"], default="heldout")
    gsm.add_argument("--out", required=True)
    gsm.add_argument("--limit", type=int, default=None)

    run = sub.add_parser("run", help="Validate and execute an experiment configuration JSON")
    run.add_argument("config")
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and estimate requests and cost. Sends nothing.",
    )
    run.add_argument(
        "--session",
        default="cli",
        help="Dashboard session that owns the run; enter the same ID in the dashboard",
    )
    run.add_argument(
        "--experiment-id",
        default=None,
        help="Resume a previous experiment with the same configuration",
    )

    enq = sub.add_parser(
        "enqueue-review", help="Queue failed and sampled responses for human review"
    )
    enq.add_argument("experiment_id")
    enq.add_argument("--sample-rate", type=float, default=0.1)
    enq.add_argument(
        "--per-model",
        type=int,
        default=None,
        help="Queue exactly N successful responses per model (seeded)",
    )
    enq.add_argument("--seed", type=int, default=20261221)

    rep = sub.add_parser("report", help="Export a stored experiment as JSON or CSV")
    rep.add_argument("experiment_id")
    rep.add_argument("--format", choices=["json", "csv"], default="json")
    rep.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.cmd == "seed":
        for p in write_seed_files(settings.data_dir):
            print(p.relative_to(PROJECT_ROOT) if p.is_relative_to(PROJECT_ROOT) else p)
        ensure_seed_datasets(Store(settings.database_path))
        print(f"Stored seed datasets in {settings.database_path}")
        return EXIT_OK

    if args.cmd == "demo":
        store = Store(settings.database_path)
        summary = asyncio.run(
            run_demo(
                store, build_registry(settings), session_id="cli-demo", split=Split(args.split)
            )
        )
        print(json.dumps(summary, indent=2, default=str))
        return EXIT_OK

    if args.cmd == "validate":
        path = Path(args.path)
        if path.suffix.lower() == ".csv":
            ds = load_dataset_csv(
                path,
                dataset_id=args.dataset_id,
                version=args.version,
                split=Split(args.split),
            )
        else:
            ds = load_dataset_json(path)
        print(f"OK: {len(ds.cases)} cases, hash {ds.content_hash()[:16]}")
        return EXIT_OK

    if args.cmd == "import-gsm8k":
        ds = import_gsm8k_jsonl(args.path, split=Split(args.split), limit=args.limit)
        save_dataset_json(ds, args.out)
        print(f"Imported {len(ds.cases)} GSM8K items to {args.out}")
        return EXIT_OK

    if args.cmd == "run":
        return cmd_run(args, settings)

    if args.cmd == "enqueue-review":
        store = Store(settings.database_path)
        if store.get_experiment(args.experiment_id) is None:
            print(f"error: experiment {args.experiment_id} not found", file=sys.stderr)
            return EXIT_INVALID
        if not 0 <= args.sample_rate <= 1:
            print("error: --sample-rate must be between 0 and 1", file=sys.stderr)
            return EXIT_INVALID
        if args.per_model is not None:
            sampled = enqueue_exact(store, args.experiment_id, args.per_model, args.seed)
            failed = 0
        else:
            failed = enqueue_failures(store, args.experiment_id)
            sampled = enqueue_sample(store, args.experiment_id, rate=args.sample_rate)
        print(
            json.dumps(
                {
                    "experiment_id": args.experiment_id,
                    "queued_failures": failed,
                    "queued_sample": sampled,
                    "queue_total": len(store.review_queue(args.experiment_id)),
                },
                indent=2,
            )
        )
        return EXIT_OK

    if args.cmd == "report":
        return cmd_report(args, settings)
    return EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
