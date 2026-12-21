"""Deterministic metrics (milestone 1.4). Every metric returns a score in [0, 1]."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from llm_evaluation_platform.datasets.schema import EvaluationMethod, TestCase
from llm_evaluation_platform.scoring.constraints import check_constraints

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
F1_PASS_THRESHOLD = 0.5


@dataclass
class ScoreResult:
    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and articles, squeeze spaces."""
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if prediction.strip() == reference.strip() else 0.0


def normalized_exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_last_number(text: str) -> float | None:
    matches = _NUMBER.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def numeric_match(prediction: str, reference: str, tol: float = 1e-6) -> tuple[float, float | None]:
    predicted = extract_last_number(prediction)
    expected = float(reference.replace(",", ""))
    if predicted is None:
        return 0.0, None
    return (1.0 if abs(predicted - expected) <= tol * max(1.0, abs(expected)) else 0.0), predicted


def json_schema_valid(prediction: str, schema: dict[str, Any]) -> tuple[float, str | None]:
    cleaned = _CODE_FENCE.sub("", prediction.strip()).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return 0.0, f"invalid JSON: {exc.msg}"
    try:
        jsonschema.validate(obj, schema)
    except jsonschema.ValidationError as exc:
        return 0.0, f"schema violation: {exc.message}"
    return 1.0, None


def score_response(case: TestCase, text: str) -> ScoreResult:
    """Dispatch to the metric named by the test case. LLM judging is handled separately."""
    m = case.evaluation_method
    if m == EvaluationMethod.EXACT_MATCH:
        s = exact_match(text, case.expected_answer or "")
        return ScoreResult(s, s == 1.0)
    if m == EvaluationMethod.NORMALIZED_EXACT_MATCH:
        s = normalized_exact_match(text, case.expected_answer or "")
        return ScoreResult(s, s == 1.0)
    if m == EvaluationMethod.TOKEN_F1:
        s = token_f1(text, case.expected_answer or "")
        return ScoreResult(s, s >= F1_PASS_THRESHOLD, {"threshold": F1_PASS_THRESHOLD})
    if m == EvaluationMethod.NUMERIC:
        s, predicted = numeric_match(text, case.expected_answer or "0")
        return ScoreResult(s, s == 1.0, {"extracted_number": predicted})
    if m == EvaluationMethod.JSON_SCHEMA:
        s, err = json_schema_valid(text, case.json_schema or {})
        return ScoreResult(s, s == 1.0, {"error": err})
    if m == EvaluationMethod.INSTRUCTION_CONSTRAINTS:
        results = check_constraints(text, case.constraints or [])
        satisfied = sum(1 for r in results if r["satisfied"])
        s = satisfied / len(results) if results else 0.0
        return ScoreResult(s, satisfied == len(results), {"constraints": results})
    raise ValueError(f"{m} is not a deterministic metric; use the LLM judge")
