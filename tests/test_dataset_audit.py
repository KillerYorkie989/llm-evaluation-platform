"""Pins the dataset audit findings so changes to the frozen v1.0.0 items are noticed."""

from llm_evaluation_platform.datasets.audit import audit
from llm_evaluation_platform.datasets.seed import build_datasets


def test_audit_finds_no_duplicate_ids_or_wrong_answers_and_documented_duplicate():
    findings = audit(list(build_datasets()))
    assert findings["total_items"] == 115
    assert findings["duplicate_case_ids"] == []
    assert findings["expected_answer_problems"] == []
    # Known, documented leak: identical prompt in dev (math-006) and held-out (math-024).
    assert ["math-006", "math-024"] in findings["exact_duplicate_prompts"]
    assert findings["provenance"]["standardized_benchmark_items"] == 0
