import pytest

from llm_evaluation_platform.datasets.schema import TestCase
from llm_evaluation_platform.scoring.metrics import (
    exact_match,
    extract_last_number,
    json_schema_valid,
    normalized_exact_match,
    numeric_match,
    score_response,
    token_f1,
)


def test_exact_match():
    assert exact_match("Paris", "Paris") == 1.0
    assert exact_match("paris", "Paris") == 0.0


def test_normalized_exact_match_ignores_case_punctuation_and_articles():
    assert normalized_exact_match("The Mercury.", "mercury") == 1.0


def test_token_f1_known_value():
    # prediction tokens [cat, sat]; reference [cat, sat, on, mat]; overlap 2
    # precision 1.0, recall 0.5, F1 = 2/3
    assert token_f1("the cat sat", "cat sat on the mat") == pytest.approx(2 / 3)


def test_token_f1_empty_handling():
    assert token_f1("", "") == 1.0
    assert token_f1("", "something") == 0.0
    assert token_f1("abc", "xyz") == 0.0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("The answer is 1,234.", 1234.0),
        ("Total: -5 apples, then 7", 7.0),
        ("no digits here", None),
        ("value .5", 0.5),
    ],
)
def test_extract_last_number(text, expected):
    assert extract_last_number(text) == expected


def test_numeric_match_tolerance_and_missing():
    assert numeric_match("= 42.0000001", "42")[0] == 1.0
    assert numeric_match("forty two", "42") == (0.0, None)


def test_json_schema_accepts_code_fenced_valid_json():
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
    assert json_schema_valid('```json\n{"n": 3}\n```', schema) == (1.0, None)


def test_json_schema_reports_invalid_json_and_violations():
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
    score, err = json_schema_valid("{not json", schema)
    assert score == 0.0 and "invalid JSON" in err
    score, err = json_schema_valid('{"n": "three"}', schema)
    assert score == 0.0 and "schema violation" in err


def test_instruction_constraints_partial_credit():
    case = TestCase.model_validate(
        {
            "case_id": "i1",
            "category": "instruction_following",
            "input_prompt": "x",
            "evaluation_method": "instruction_constraints",
            "difficulty": "easy",
            "split": "dev",
            "provenance": {"origin": "original", "name": "t", "license": "MIT"},
            "constraints": [{"type": "max_words", "value": 3}, {"type": "no_commas"}],
        }
    )
    r = score_response(case, "one, two, three, four")
    assert r.score == 0.0 and not r.passed
    r = score_response(case, "one two")
    assert r.score == 1.0 and r.passed


def test_llm_judge_method_is_not_a_deterministic_metric():
    case = TestCase.model_validate(
        {
            "case_id": "j1",
            "category": "factual_qa",
            "input_prompt": "x",
            "evaluation_method": "llm_judge",
            "scoring_rubric": "be right",
            "difficulty": "easy",
            "split": "dev",
            "provenance": {"origin": "original", "name": "t", "license": "MIT"},
        }
    )
    with pytest.raises(ValueError):
        score_response(case, "anything")
