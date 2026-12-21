import pytest

from llm_evaluation_platform.stats.analysis import (
    accuracy_summary,
    cohen_h,
    cohens_kappa,
    describe,
    holm_adjust,
    interpret,
    mcnemar_test,
    paired_bootstrap_diff,
    wilson_interval,
)


def test_wilson_interval_known_value():
    # Wilson 95% CI for 8 of 10 is approximately (0.4902, 0.9433)
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)


def test_wilson_interval_edges_and_undefined():
    assert wilson_interval(0, 0) is None
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0 < hi < 0.35
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_accuracy_summary_separates_missing():
    s = accuracy_summary([True, False, None, True])
    assert s["total"] == 4 and s["scored"] == 3 and s["missing"] == 1
    assert s["accuracy_scored"] == pytest.approx(2 / 3)
    assert s["accuracy_conservative"] == pytest.approx(0.5)


def test_describe_handles_small_and_empty_samples():
    assert describe([])["mean"] is None
    d = describe([1.0, 2.0, 3.0, 4.0])
    assert d["mean"] == 2.5 and d["median"] == 2.5
    assert d["sd"] == pytest.approx(1.2909944, rel=1e-6)
    assert describe([5.0])["sd"] is None


def test_mcnemar_exact_known_value():
    # 5 discordant pairs all in one direction: exact two-sided p = 2 * 0.5**5 = 0.0625
    a = [True] * 5 + [True, True, False]
    b = [False] * 5 + [True, True, False]
    res = mcnemar_test(a, b)
    assert res["a_only"] == 5 and res["b_only"] == 0
    assert res["p_value"] == pytest.approx(0.0625)
    assert res["method"] == "exact binomial"


def test_mcnemar_undefined_without_discordant_pairs():
    res = mcnemar_test([True, False], [True, False])
    assert res["defined"] is False and res["p_value"] == 1.0


def test_paired_bootstrap_constant_difference():
    res = paired_bootstrap_diff([1, 1, 1, 1], [0, 0, 0, 0], n_boot=500)
    assert res["mean_diff"] == 1.0
    assert res["ci_low"] == pytest.approx(1.0) and res["ci_high"] == pytest.approx(1.0)


def test_paired_bootstrap_requires_alignment():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 2], [1])


def test_cohens_kappa_known_value():
    # observed agreement 0.75, chance agreement 0.5 -> kappa 0.5
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)


def test_cohens_kappa_undefined_when_chance_agreement_is_one():
    assert cohens_kappa([1, 1], [1, 1]) is None


def test_holm_adjustment_known_values():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_cohen_h_sign_and_zero():
    assert cohen_h(0.5, 0.5) == 0.0
    assert cohen_h(0.8, 0.5) > 0


def test_interpretation_distinguishes_significance_and_practical_size():
    assert "does NOT show" in interpret(0.01, 0.6, (-0.02, 0.03), 0.05, 0.05)
    assert "Statistically significant and practically" in interpret(
        0.2, 0.001, (0.1, 0.3), 0.05, 0.05
    )
    assert "below the practical" in interpret(0.01, 0.001, (0.005, 0.02), 0.05, 0.05)
