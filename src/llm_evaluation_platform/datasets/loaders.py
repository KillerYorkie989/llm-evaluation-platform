"""CSV and JSON dataset import/export (milestone 1.3)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from llm_evaluation_platform.datasets.schema import Dataset, Split, TestCase

CSV_COLUMNS = [
    "case_id",
    "category",
    "input_prompt",
    "system_prompt",
    "expected_answer",
    "reference_context",
    "evaluation_method",
    "scoring_rubric",
    "difficulty",
    "split",
    "source_origin",
    "source_name",
    "source_license",
    "source_attribution",
    "source_version",
    "json_schema",
    "constraints",
]


def load_dataset_json(path: str | Path) -> Dataset:
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    return Dataset.model_validate(data)


def save_dataset_json(dataset: Dataset, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dataset.model_dump(mode="json", exclude_none=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _none_if_blank(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    return value


def _case_from_csv_row(row: dict[str, str]) -> dict[str, Any]:
    def load_json_cell(name: str) -> Any:
        cell = _none_if_blank(row.get(name))
        return json.loads(cell) if cell is not None else None

    return {
        "case_id": row["case_id"],
        "category": row["category"],
        "input_prompt": row["input_prompt"],
        "system_prompt": _none_if_blank(row.get("system_prompt")),
        "expected_answer": _none_if_blank(row.get("expected_answer")),
        "reference_context": _none_if_blank(row.get("reference_context")),
        "evaluation_method": row["evaluation_method"],
        "scoring_rubric": _none_if_blank(row.get("scoring_rubric")),
        "difficulty": row["difficulty"],
        "split": row["split"],
        "provenance": {
            "origin": row["source_origin"],
            "name": row["source_name"],
            "license": row["source_license"],
            "attribution": row.get("source_attribution") or "",
            "version": row.get("source_version") or "1.0",
        },
        "json_schema": load_json_cell("json_schema"),
        "constraints": load_json_cell("constraints"),
    }


def load_dataset_csv(
    path: str | Path, *, dataset_id: str, version: str, split: Split, description: str = ""
) -> Dataset:
    """Import a CSV file; JSON-valued columns (json_schema, constraints) hold JSON text."""
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {
            "case_id",
            "category",
            "input_prompt",
            "evaluation_method",
            "difficulty",
            "split",
            "source_origin",
            "source_name",
            "source_license",
        } - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        cases = [TestCase.model_validate(_case_from_csv_row(r)) for r in reader]
    return Dataset(
        dataset_id=dataset_id, version=version, split=split, description=description, cases=cases
    )


def save_dataset_csv(dataset: Dataset, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for c in dataset.cases:
            writer.writerow(
                {
                    "case_id": c.case_id,
                    "category": c.category.value,
                    "input_prompt": c.input_prompt,
                    "system_prompt": c.system_prompt or "",
                    "expected_answer": c.expected_answer or "",
                    "reference_context": c.reference_context or "",
                    "evaluation_method": c.evaluation_method.value,
                    "scoring_rubric": c.scoring_rubric or "",
                    "difficulty": c.difficulty.value,
                    "split": c.split.value,
                    "source_origin": c.provenance.origin,
                    "source_name": c.provenance.name,
                    "source_license": c.provenance.license,
                    "source_attribution": c.provenance.attribution,
                    "source_version": c.provenance.version,
                    "json_schema": json.dumps(c.json_schema, sort_keys=True)
                    if c.json_schema
                    else "",
                    "constraints": json.dumps(c.constraints) if c.constraints else "",
                }
            )


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
