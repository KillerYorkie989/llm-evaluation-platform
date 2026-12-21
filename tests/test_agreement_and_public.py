"""Agreement statistics and public-deployment guarantees. Offline only: no network, no keys, no private files."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.providers.base import LiveModeError, ModelConfig
from llm_evaluation_platform.providers.registry import ProviderRegistry
from llm_evaluation_platform.stats.agreement import cohen_kappa, weighted_kappa

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_APP = ROOT / "src" / "llm_evaluation_platform" / "dashboard" / "public_app.py"
PUBLIC_AGREEMENT = ROOT / "results" / "public" / "p1-human-agreement.json"
PUBLIC_SUMMARY = ROOT / "results" / "benchmark-summary.json"


def test_cohen_kappa_perfect_agreement_is_one():
    value, reason = cohen_kappa(["pass", "fail", "pass"], ["pass", "fail", "pass"])
    assert value == pytest.approx(1.0)
    assert reason is None


def test_cohen_kappa_zero_variance_is_undefined_not_zero():
    value, reason = cohen_kappa(["pass"] * 4, ["pass", "pass", "pass", "pass"])
    assert value is None
    assert "zero variance" in reason


def test_cohen_kappa_known_value():
    # 4 of 6 agree; each rater marginal is 3/3 -> p_e = 0.5, kappa = (2/3 - 1/2) / (1/2) = 1/3
    a = ["x", "x", "x", "y", "y", "y"]
    b = ["x", "x", "y", "y", "y", "x"]
    value, _ = cohen_kappa(a, b)
    assert value == pytest.approx(1 / 3)


def test_weighted_kappa_perfect_agreement_is_one():
    value, reason = weighted_kappa([1, 3, 5, 4], [1, 3, 5, 4])
    assert value == pytest.approx(1.0)
    assert reason is None


def test_weighted_kappa_constant_rater_is_undefined():
    value, reason = weighted_kappa([3, 4, 5, 5], [5, 5, 5, 5])
    assert value is None
    assert "zero variance" in reason


def test_weighted_kappa_rejects_unknown_weighting():
    with pytest.raises(ValueError):
        weighted_kappa([1, 2], [2, 1], weight="cubic")


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_public_app_never_reads_settings_keys_or_owner_database():
    tree = ast.parse(PUBLIC_APP.read_text(encoding="utf-8"))
    banned_names = {"from_env", "load_provider_keys", "build_registry", "default_live_factories"}
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            seen.add(node.attr)
        elif isinstance(node, ast.Name):
            seen.add(node.id)
        elif isinstance(node, ast.ImportFrom):
            seen.update(alias.name for alias in node.names)
    assert not (banned_names & seen), banned_names & seen
    # No executable string literal points at the owner database or a private results folder.
    # The module docstring is excluded: it documents these guarantees.
    docstring_node = (
        tree.body[0].value if tree.body and isinstance(tree.body[0], ast.Expr) else None
    )
    for node in ast.walk(tree):
        if node is docstring_node:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "results/private" not in node.value
            assert "evals.db" not in node.value
            assert ".env" != node.value


def test_public_agreement_file_has_no_reviewer_identity_or_judge_text():
    data = json.loads(PUBLIC_AGREEMENT.read_text(encoding="utf-8"))
    # Allowlist of top-level keys: anything else (names, per-reviewer detail, judge text) fails.
    allowed = {
        "experiment_id",
        "reviewed_responses",
        "criterion_observations",
        "reviewer_count",
        "unit_of_analysis_note",
        "overall",
        "by_criterion",
        "by_model",
        "label_agreement",
        "leniency",
        "disagreement_count_ge2",
        "disagreement_cases",
    }
    assert set(data) <= allowed, set(data) - allowed
    text = PUBLIC_AGREEMENT.read_text(encoding="utf-8").lower()
    for forbidden in (
        "judge_explanation",
        "judge_evidence",
        "reviewers_observed_names",
        "annotation",
        "review_id",
    ):
        assert forbidden not in text
    assert data["reviewer_count"].startswith("1")
    assert data["reviewed_responses"] == 12


def test_public_summary_is_the_genuine_historical_snapshot():
    data = json.loads(PUBLIC_SUMMARY.read_text(encoding="utf-8"))
    assert data["experiment_id"] == "ac655020-19b3-409e-9429-2585f129d76d"
    assert data["models"]["openai"]["cases"] == 26
    assert data["budget"]["refused_requests"] == 0
    for model in data["models"].values():
        assert "text" not in model and "responses" not in model


def test_public_registry_cannot_build_live_provider():
    settings = Settings(
        database_path=Path("unused.sqlite3"), data_dir=Path("unused"), live_enabled=False
    )
    registry = ProviderRegistry(settings, live_factories={})
    live = ModelConfig(
        provider="openai",
        model="gpt-6-luna",
        mode="live",
        label="x",
        input_price_per_mtok=0.10,
        output_price_per_mtok=0.50,
    )
    with pytest.raises(LiveModeError):
        registry.get(live)
