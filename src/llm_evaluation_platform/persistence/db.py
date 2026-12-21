"""SQLite persistence (stdlib sqlite3). Automated and human scores are stored in separate tables."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_evaluation_platform.datasets.schema import Dataset

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT NOT NULL, version TEXT NOT NULL, split TEXT NOT NULL,
    content_hash TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (dataset_id, version)
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, name TEXT NOT NULL,
    dataset_id TEXT NOT NULL, dataset_version TEXT NOT NULL, dataset_hash TEXT NOT NULL,
    config_json TEXT NOT NULL, config_hash TEXT NOT NULL, mode TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS responses (
    experiment_id TEXT NOT NULL, model_key TEXT NOT NULL, case_id TEXT NOT NULL,
    provider TEXT NOT NULL, model TEXT NOT NULL, mode TEXT NOT NULL,
    status TEXT NOT NULL, text TEXT, input_tokens INTEGER, output_tokens INTEGER,
    latency_ms REAL, estimated_cost_usd REAL, error TEXT, attempts INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (experiment_id, model_key, case_id)
);
CREATE TABLE IF NOT EXISTS results (
    experiment_id TEXT NOT NULL, model_key TEXT NOT NULL, case_id TEXT NOT NULL,
    category TEXT NOT NULL, split TEXT NOT NULL, method TEXT NOT NULL,
    response_status TEXT NOT NULL, score REAL, passed INTEGER, details TEXT,
    PRIMARY KEY (experiment_id, model_key, case_id)
);
CREATE TABLE IF NOT EXISTS judge_scores (
    experiment_id TEXT NOT NULL, model_key TEXT NOT NULL, case_id TEXT NOT NULL,
    judge_id TEXT NOT NULL, criterion TEXT NOT NULL, score INTEGER, explanation TEXT,
    evidence TEXT, status TEXT NOT NULL,
    PRIMARY KEY (experiment_id, model_key, case_id, judge_id, criterion)
);
CREATE TABLE IF NOT EXISTS pairwise_judgments (
    experiment_id TEXT NOT NULL, case_id TEXT NOT NULL, model_a TEXT NOT NULL,
    model_b TEXT NOT NULL, order_name TEXT NOT NULL, winner TEXT NOT NULL,
    judge_id TEXT NOT NULL,
    PRIMARY KEY (experiment_id, case_id, model_a, model_b, order_name)
);
CREATE TABLE IF NOT EXISTS human_reviews (
    review_id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, model_key TEXT NOT NULL,
    case_id TEXT NOT NULL, reviewer TEXT NOT NULL, scores TEXT NOT NULL,
    label TEXT NOT NULL, annotation TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
    UNIQUE (experiment_id, model_key, case_id, reviewer)
);
CREATE TABLE IF NOT EXISTS budget_ledger (
    budget_group TEXT NOT NULL, kind TEXT NOT NULL, provider TEXT NOT NULL,
    requests INTEGER NOT NULL, cost_usd REAL NOT NULL,
    PRIMARY KEY (budget_group, kind, provider)
);
CREATE TABLE IF NOT EXISTS review_queue (
    experiment_id TEXT NOT NULL, model_key TEXT NOT NULL, case_id TEXT NOT NULL,
    reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    PRIMARY KEY (experiment_id, model_key, case_id)
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created. Existing rows are kept."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(responses)")}
        for name, ddl in (("reasoning_tokens", "INTEGER"), ("model_returned", "TEXT")):
            if name not in cols:
                self._conn.execute(f"ALTER TABLE responses ADD COLUMN {name} {ddl}")
        self._conn.commit()

    @contextmanager
    def tx(self):
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def close(self) -> None:
        self._conn.close()

    def _rows(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # datasets -------------------------------------------------------------
    def save_dataset(self, dataset: Dataset) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO datasets VALUES (?,?,?,?,?)",
                (
                    dataset.dataset_id,
                    dataset.version,
                    dataset.split.value,
                    dataset.content_hash(),
                    dataset.model_dump_json(),
                ),
            )

    def get_dataset(self, dataset_id: str, version: str | None = None) -> Dataset | None:
        sql = "SELECT payload FROM datasets WHERE dataset_id = ?"
        params: tuple = (dataset_id,)
        if version:
            sql += " AND version = ?"
            params += (version,)
        sql += " ORDER BY version DESC LIMIT 1"
        row = self._conn.execute(sql, params).fetchone()
        return Dataset.model_validate_json(row["payload"]) if row else None

    def list_datasets(self) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT dataset_id, version, split, content_hash FROM datasets "
            "ORDER BY dataset_id, version"
        )

    # experiments ------------------------------------------------------------
    def create_experiment(
        self,
        *,
        experiment_id: str,
        session_id: str,
        name: str,
        dataset: Dataset,
        config_json: str,
        config_hash: str,
        mode: str,
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL)",
                (
                    experiment_id,
                    session_id,
                    name,
                    dataset.dataset_id,
                    dataset.version,
                    dataset.content_hash(),
                    config_json,
                    config_hash,
                    mode,
                    "running",
                    _now(),
                ),
            )

    def get_experiment(self, experiment_id: str, session_id: str | None = None) -> dict | None:
        sql = "SELECT * FROM experiments WHERE experiment_id = ?"
        params: tuple = (experiment_id,)
        if session_id is not None:
            sql += " AND session_id = ?"
            params += (session_id,)
        rows = self._rows(sql, params)
        return rows[0] if rows else None

    def list_experiments(self, session_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM experiments WHERE session_id = ? ORDER BY created_at DESC", (session_id,)
        )

    def set_experiment_status(
        self, experiment_id: str, status: str, finished: bool = False
    ) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE experiments SET status = ?, finished_at = ? WHERE experiment_id = ?",
                (status, _now() if finished else None, experiment_id),
            )

    # responses --------------------------------------------------------------
    def upsert_response(
        self, experiment_id: str, model_key: str, case_id: str, resp: dict[str, Any], mode: str
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO responses (experiment_id, model_key, case_id, provider, model, "
                "mode, status, text, input_tokens, output_tokens, latency_ms, estimated_cost_usd, error, "
                "attempts, reasoning_tokens, model_returned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    experiment_id,
                    model_key,
                    case_id,
                    resp["provider"],
                    resp["model"],
                    mode,
                    resp["status"],
                    resp.get("text"),
                    resp.get("input_tokens"),
                    resp.get("output_tokens"),
                    resp.get("latency_ms"),
                    resp.get("estimated_cost_usd"),
                    resp.get("error"),
                    resp.get("attempts", 0),
                    resp.get("reasoning_tokens"),
                    resp.get("model_returned"),
                ),
            )

    def mark_not_run(
        self,
        experiment_id: str,
        model_key: str,
        case_id: str,
        provider: str,
        model: str,
        mode: str,
        status: str,
        reason: str,
    ) -> None:
        self.upsert_response(
            experiment_id,
            model_key,
            case_id,
            {
                "provider": provider,
                "model": model,
                "status": status,
                "error": reason,
                "attempts": 0,
            },
            mode,
        )

    def get_responses(self, experiment_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM responses WHERE experiment_id = ? ORDER BY model_key, case_id",
            (experiment_id,),
        )

    def response_status_map(self, experiment_id: str) -> dict[tuple[str, str], str]:
        return {
            (r["model_key"], r["case_id"]): r["status"] for r in self.get_responses(experiment_id)
        }

    # automated results --------------------------------------------------------
    def upsert_result(
        self,
        experiment_id: str,
        model_key: str,
        case_id: str,
        *,
        category: str,
        split: str,
        method: str,
        response_status: str,
        score: float | None,
        passed: bool | None,
        details: dict[str, Any],
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    experiment_id,
                    model_key,
                    case_id,
                    category,
                    split,
                    method,
                    response_status,
                    score,
                    None if passed is None else int(passed),
                    json.dumps(details, default=str),
                ),
            )

    def get_results(self, experiment_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT * FROM results WHERE experiment_id = ? ORDER BY model_key, case_id",
            (experiment_id,),
        )
        for r in rows:
            r["details"] = json.loads(r["details"]) if r["details"] else {}
            r["passed"] = None if r["passed"] is None else bool(r["passed"])
        return rows

    # judge (automated, kept separate from human) -----------------------------
    def upsert_judge_score(
        self,
        experiment_id: str,
        model_key: str,
        case_id: str,
        judge_id: str,
        criterion: str,
        score: int | None,
        explanation: str,
        evidence: str,
        status: str,
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO judge_scores VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    experiment_id,
                    model_key,
                    case_id,
                    judge_id,
                    criterion,
                    score,
                    explanation,
                    evidence,
                    status,
                ),
            )

    def get_judge_scores(self, experiment_id: str) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM judge_scores WHERE experiment_id = ?", (experiment_id,))

    def save_pairwise(
        self,
        experiment_id: str,
        case_id: str,
        model_a: str,
        model_b: str,
        order_name: str,
        winner: str,
        judge_id: str,
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO pairwise_judgments VALUES (?,?,?,?,?,?,?)",
                (experiment_id, case_id, model_a, model_b, order_name, winner, judge_id),
            )

    def get_pairwise(self, experiment_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM pairwise_judgments WHERE experiment_id = ?", (experiment_id,)
        )

    # budget ledger (usage shared by a budget group) ----------------------------
    def upsert_budget_usage(
        self, group: str, kind: str, provider: str, requests: int, cost_usd: float
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO budget_ledger VALUES (?,?,?,?,?)",
                (group, kind, provider, requests, cost_usd),
            )

    def get_budget_usage(self, group: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT kind, provider, requests, cost_usd FROM budget_ledger WHERE budget_group = ?",
            (group,),
        )

    # human review ------------------------------------------------------------
    def enqueue_review(self, experiment_id: str, model_key: str, case_id: str, reason: str) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR IGNORE INTO review_queue VALUES (?,?,?,?,'pending')",
                (experiment_id, model_key, case_id, reason),
            )

    def reconcile_review_queue(self, experiment_id: str, apply: bool = True) -> dict[str, int]:
        """Set each queue item's stored status from the saved human reviews. Scores are never touched.

        Returns counts of items that are completed and pending after reconciliation. With apply=False
        nothing is written and the counts are what apply=True would produce.
        """
        rows = self.review_queue(experiment_id)
        completed = sum(1 for q in rows if q["n_reviews"] > 0)
        counts = {"total": len(rows), "completed": completed, "pending": len(rows) - completed}
        if apply:
            with self.tx() as c:
                c.execute(
                    "UPDATE review_queue SET status = CASE WHEN EXISTS (SELECT 1 FROM human_reviews h"
                    " WHERE h.experiment_id = review_queue.experiment_id"
                    " AND h.model_key = review_queue.model_key AND h.case_id = review_queue.case_id)"
                    " THEN 'completed' ELSE 'pending' END WHERE experiment_id = ?",
                    (experiment_id,),
                )
        return counts

    def find_reviews_for_item(
        self, experiment_id: str, model_key: str, case_id: str
    ) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM human_reviews WHERE experiment_id = ? AND model_key = ? AND case_id = ?",
            (experiment_id, model_key, case_id),
        )

    def review_queue(self, experiment_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT q.*, (SELECT COUNT(*) FROM human_reviews h WHERE h.experiment_id = q.experiment_id"
            " AND h.model_key = q.model_key AND h.case_id = q.case_id) AS n_reviews "
            "FROM review_queue q WHERE q.experiment_id = ? ORDER BY q.model_key, q.case_id",
            (experiment_id,),
        )

    def save_human_review(
        self,
        experiment_id: str,
        model_key: str,
        case_id: str,
        reviewer: str,
        scores: dict[str, int],
        label: str,
        annotation: str = "",
    ) -> str:
        review_id = str(uuid.uuid4())
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO human_reviews VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    review_id,
                    experiment_id,
                    model_key,
                    case_id,
                    reviewer,
                    json.dumps(scores),
                    label,
                    annotation,
                    _now(),
                ),
            )
        return review_id

    def get_human_reviews(self, experiment_id: str) -> list[dict[str, Any]]:
        rows = self._rows("SELECT * FROM human_reviews WHERE experiment_id = ?", (experiment_id,))
        for r in rows:
            r["scores"] = json.loads(r["scores"])
        return rows

    def count_responses(self, experiment_id: str) -> dict[str, int]:
        rows = self._rows(
            "SELECT status, COUNT(*) AS n FROM responses WHERE experiment_id = ? GROUP BY status",
            (experiment_id,),
        )
        return {r["status"]: r["n"] for r in rows}
