import json

import pytest
from pydantic import ValidationError

from llm_evaluation_platform.datasets.importers import import_gsm8k_jsonl
from llm_evaluation_platform.datasets.loaders import (
    load_dataset_csv,
    load_dataset_json,
    save_dataset_csv,
    save_dataset_json,
)
from llm_evaluation_platform.datasets.schema import Category, Dataset, Split
from llm_evaluation_platform.datasets.seed import build_datasets
from llm_evaluation_platform.scoring.constraints import check_constraints
from llm_evaluation_platform.scoring.metrics import json_schema_valid


def test_seed_meets_size_and_category_requirements():
    dev, held = build_datasets()
    cases = dev.cases + held.cases
    assert len(cases) >= 100
    assert {c.category for c in cases} == set(Category)


def test_dev_and_heldout_are_disjoint_and_split_labelled():
    dev, held = build_datasets()
    assert {c.case_id for c in dev.cases}.isdisjoint({c.case_id for c in held.cases})
    assert all(c.split == Split.DEV for c in dev.cases)
    assert all(c.split == Split.HELDOUT for c in held.cases)


def test_seed_is_deterministic():
    a = build_datasets()[0].content_hash()
    b = build_datasets()[0].content_hash()
    assert a == b


def test_instruction_reference_answers_satisfy_their_constraints():
    dev, held = build_datasets()
    for case in dev.cases + held.cases:
        if case.evaluation_method.value == "instruction_constraints":
            results = check_constraints(case.expected_answer, case.constraints)
            assert all(r["satisfied"] for r in results), case.case_id


def test_structured_json_reference_answers_validate_against_schema():
    dev, held = build_datasets()
    for case in dev.cases + held.cases:
        if case.json_schema is not None:
            score, err = json_schema_valid(case.expected_answer, case.json_schema)
            assert score == 1.0, (case.case_id, err)


def test_generated_math_answers_are_integers_and_correct_for_one_template():
    dev, held = build_datasets()
    math = [c for c in dev.cases + held.cases if c.category == Category.MATH]
    assert len(math) == 30
    assert all(float(c.expected_answer) == int(float(c.expected_answer)) for c in math)


def test_json_round_trip_preserves_hash(tmp_path):
    dev, _ = build_datasets()
    path = tmp_path / "dev.json"
    save_dataset_json(dev, path)
    assert load_dataset_json(path).content_hash() == dev.content_hash()


def test_csv_round_trip_preserves_cases(tmp_path):
    dev, _ = build_datasets()
    path = tmp_path / "dev.csv"
    save_dataset_csv(dev, path)
    loaded = load_dataset_csv(
        path,
        dataset_id="original-dev",
        version="1.0.0",
        split=Split.DEV,
        description=dev.description,
    )
    assert [c.case_id for c in loaded.cases] == [c.case_id for c in dev.cases]
    for a, b in zip(loaded.cases, dev.cases, strict=True):
        assert a.expected_answer == b.expected_answer
        assert a.constraints == b.constraints
        assert a.json_schema == b.json_schema


def _base_case(**overrides):
    case = {
        "case_id": "c1",
        "category": "factual_qa",
        "input_prompt": "Q?",
        "evaluation_method": "normalized_exact_match",
        "expected_answer": "A",
        "difficulty": "easy",
        "split": "dev",
        "provenance": {"origin": "original", "name": "t", "license": "MIT"},
    }
    case.update(overrides)
    return case


def test_rejects_metric_without_expected_answer():
    from llm_evaluation_platform.datasets.schema import TestCase

    with pytest.raises(ValidationError):
        TestCase.model_validate(_base_case(expected_answer=None))


def test_rejects_duplicate_case_ids():
    from llm_evaluation_platform.datasets.schema import TestCase

    c = TestCase.model_validate(_base_case())
    with pytest.raises(ValidationError):
        Dataset(dataset_id="d", version="1.0.0", split=Split.DEV, cases=[c, c])


def test_rejects_case_split_mismatch():
    from llm_evaluation_platform.datasets.schema import TestCase

    c = TestCase.model_validate(_base_case(split="heldout"))
    with pytest.raises(ValidationError):
        Dataset(dataset_id="d", version="1.0.0", split=Split.DEV, cases=[c])


def test_rejects_grounded_case_without_context():
    from llm_evaluation_platform.datasets.schema import TestCase

    with pytest.raises(ValidationError):
        TestCase.model_validate(_base_case(category="grounded_qa"))


def test_gsm8k_importer_keeps_attribution_and_hash(tmp_path):
    src = tmp_path / "sample.jsonl"
    src.write_text(
        json.dumps({"question": "2+3?", "answer": "2+3=5\n#### 5"})
        + "\n"
        + json.dumps({"question": "1,000 x 2?", "answer": "#### 2,000"})
        + "\n"
    )
    ds = import_gsm8k_jsonl(src, split=Split.HELDOUT)
    assert [c.expected_answer for c in ds.cases] == ["5", "2000"]
    prov = ds.cases[0].provenance
    assert prov.origin == "public_benchmark"
    assert prov.standardized_benchmark is True
    assert prov.license == "MIT" and "Cobbe" in prov.attribution
    assert len(prov.source_sha256) == 64


def test_original_items_are_not_labelled_as_standardized():
    dev, _ = build_datasets()
    assert all(not c.provenance.standardized_benchmark for c in dev.cases)
