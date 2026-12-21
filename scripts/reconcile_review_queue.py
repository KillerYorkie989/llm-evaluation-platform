"""Reconcile stored review-queue status with saved human reviews. Dry run unless --apply is given.

Scores in human_reviews are never modified. Only review_queue.status is updated.
A timestamped backup of the database is written first when --apply is used.

Usage:
    uv run python scripts/reconcile_review_queue.py <experiment_id>            # dry run
    uv run python scripts/reconcile_review_queue.py <experiment_id> --apply    # write
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_evaluation_platform.config import Settings  # noqa: E402
from llm_evaluation_platform.persistence.db import Store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment_id")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    db_path = Path(Settings.from_env().database_path)
    store = Store(db_path)
    try:
        before = {q["status"] for q in store.review_queue(args.experiment_id)}
        if args.apply:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup = db_path.with_name(f"{db_path.stem}.before-reconcile-{stamp}{db_path.suffix}")
            store.close()
            shutil.copy2(db_path, backup)
            store = Store(db_path)
            counts = store.reconcile_review_queue(args.experiment_id, apply=True)
            print(f"backup: {backup}")
        else:
            counts = store.reconcile_review_queue(args.experiment_id, apply=False)
        print(
            {
                "mode": "apply" if args.apply else "dry-run",
                "stored_status_before": sorted(before),
                **counts,
            }
        )
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
