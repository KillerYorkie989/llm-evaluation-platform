"""Versioned evaluation dataset schema (milestone 1.3)."""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SEMVER = r"^\d+\.\d+\.\d+$"


class Category(StrEnum):
    MATH = "mathematical_reasoning"
    LOGIC = "logical_reasoning"
    FACTUAL = "factual_qa"
    INSTRUCTION = "instruction_following"
    JSON = "structured_json"
    GROUNDED = "grounded_qa"


class EvaluationMethod(StrEnum):
    EXACT_MATCH = "exact_match"
    NORMALIZED_EXACT_MATCH = "normalized_exact_match"
    TOKEN_F1 = "token_f1"
    NUMERIC = "numeric"
    JSON_SCHEMA = "json_schema"
    INSTRUCTION_CONSTRAINTS = "instruction_constraints"
    LLM_JUDGE = "llm_judge"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Split(StrEnum):
    DEV = "dev"
    HELDOUT = "heldout"


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin: Literal["original", "public_benchmark"]
    name: str = Field(min_length=1)
    license: str = Field(min_length=1)
    attribution: str = ""
    version: str = Field(default="1.0", min_length=1)
    source_sha256: str | None = None

    @property
    def standardized_benchmark(self) -> bool:
        """Only public-benchmark subsets may be described as standardized benchmark items."""
        return self.origin == "public_benchmark"


class TestCase(BaseModel):
    __test__ = False  # not a pytest test class
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    category: Category
    input_prompt: str = Field(min_length=1)
    system_prompt: str | None = None
    expected_answer: str | None = None
    reference_context: str | None = None
    evaluation_method: EvaluationMethod
    scoring_rubric: str | None = None
    difficulty: Difficulty
    split: Split
    provenance: Provenance
    json_schema: dict[str, Any] | None = None
    constraints: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def _method_requirements(self) -> TestCase:
        m = self.evaluation_method
        if (
            m
            in (
                EvaluationMethod.EXACT_MATCH,
                EvaluationMethod.NORMALIZED_EXACT_MATCH,
                EvaluationMethod.TOKEN_F1,
                EvaluationMethod.NUMERIC,
            )
            and self.expected_answer is None
        ):
            raise ValueError(f"{m} requires expected_answer")
        if m == EvaluationMethod.JSON_SCHEMA and self.json_schema is None:
            raise ValueError("json_schema evaluation requires json_schema")
        if m == EvaluationMethod.INSTRUCTION_CONSTRAINTS and not self.constraints:
            raise ValueError("instruction_constraints requires constraints")
        if m == EvaluationMethod.LLM_JUDGE and not (self.scoring_rubric or self.expected_answer):
            raise ValueError("llm_judge requires scoring_rubric or expected_answer")
        if self.category == Category.GROUNDED and not self.reference_context:
            raise ValueError("grounded_qa requires reference_context")
        return self


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    version: str = Field(pattern=SEMVER)
    split: Split
    description: str = ""
    cases: list[TestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_cases(self) -> Dataset:
        ids = [c.case_id for c in self.cases]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate case_id values: {sorted(dupes)}")
        bad = [c.case_id for c in self.cases if c.split != self.split]
        if bad:
            raise ValueError(f"cases with split different from dataset split: {bad[:5]}")
        return self

    def content_hash(self) -> str:
        """Stable SHA-256 over the canonical JSON payload, used for reproducibility."""
        payload = self.model_dump(mode="json")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def by_id(self) -> dict[str, TestCase]:
        return {c.case_id: c for c in self.cases}


_ID_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    return _ID_RE.sub("-", text.lower()).strip("-")
