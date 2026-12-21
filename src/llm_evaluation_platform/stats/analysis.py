"""Statistical analysis (milestone 1.6).

Conventions:
- Undefined quantities return None (for example SD with n < 2, kappa when chance agreement is 1).
- Paired tests require aligned sequences over the same case IDs.
- Statistical significance (p < alpha) is reported separately from practical significance
  (difference exceeds a stated margin). A non-significant result is NOT evidence of equivalence.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy import stats as sps
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

Z_CACHE: dict[float, float] = {}


def describe(values: Sequence[float]) -> dict[str, float | int | None]:
    vals = [float(v) for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "sd": None}
    return {
        "n": n,
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "sd": statistics.stdev(vals) if n >= 2 else None,
    }


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = sps.norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def accuracy_summary(passed: Sequence[bool | None], alpha: float = 0.05) -> dict:
    """Accuracy over scored items and a conservative variant where missing counts as failure.

    `passed` holds one entry per scheduled case: True/False for scored items, None for missing
    or failed responses. Both denominators are reported so missingness is never hidden.
    """
    total = len(passed)
    scored = [p for p in passed if p is not None]
    successes_scored = sum(1 for p in scored if p)
    successes_cons = sum(1 for p in passed if p)
    return {
        "total": total,
        "scored": len(scored),
        "missing": total - len(scored),
        "accuracy_scored": successes_scored / len(scored) if scored else None,
        "ci_scored": wilson_interval(successes_scored, len(scored), alpha) if scored else None,
        "accuracy_conservative": successes_cons / total if total else None,
        "ci_conservative": wilson_interval(successes_cons, total, alpha) if total else None,
    }


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for mean(a - b) over aligned pairs."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap requires aligned sequences of equal length")
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = diffs.size
    if n == 0:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None}
    mean = float(diffs.mean())
    if n < 2:
        return {"n": n, "mean_diff": mean, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return {"n": n, "mean_diff": mean, "ci_low": float(lo), "ci_high": float(hi)}


def mcnemar_test(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict:
    """McNemar's test on paired binary outcomes. Exact binomial test when discordant pairs < 25."""
    if len(a_pass) != len(b_pass):
        raise ValueError("McNemar's test requires aligned sequences of equal length")
    a_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if y and not x)
    discordant = a_only + b_only
    if discordant == 0:
        return {
            "a_only": 0,
            "b_only": 0,
            "statistic": None,
            "p_value": 1.0,
            "method": "undefined: no discordant pairs",
            "defined": False,
        }
    table = np.array([[0, a_only], [b_only, 0]])
    exact = discordant < 25
    res = sm_mcnemar(table, exact=exact, correction=True)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "method": "exact binomial" if exact else "chi-square",
        "defined": True,
    }


def cohen_h(p1: float, p2: float) -> float:
    """Effect size for two proportions (Cohen's h). |h| ~ 0.2 small, 0.5 medium, 0.8 large."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def cohen_d_paired(a: Sequence[float], b: Sequence[float]) -> float | None:
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    if len(diffs) < 2:
        return None
    sd = statistics.stdev(diffs)
    if sd == 0:
        return None
    return statistics.fmean(diffs) / sd


def cohens_kappa(r1: Sequence, r2: Sequence) -> float | None:
    """Cohen's kappa for two raters over the same items. None when undefined."""
    if len(r1) != len(r2):
        raise ValueError("kappa requires aligned ratings")
    n = len(r1)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(r1, r2, strict=True) if x == y) / n
    c1, c2 = Counter(r1), Counter(r2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in set(c1) | set(c2))
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1 - pe)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment, returned in the original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def interpret(
    mean_diff: float | None,
    p_adj: float | None,
    ci: tuple[float | None, float | None],
    alpha: float,
    practical_margin: float,
) -> str:
    if mean_diff is None or p_adj is None:
        return "Undefined: insufficient paired data."
    significant = p_adj < alpha
    practical = abs(mean_diff) >= practical_margin
    if significant and practical:
        verdict = "Statistically significant and practically meaningful difference."
    elif significant:
        verdict = "Statistically significant but below the practical-significance margin."
    elif practical:
        verdict = (
            "Not statistically significant. The observed difference exceeds the margin, "
            "but the sample is too small to rule out chance."
        )
    else:
        verdict = "Not statistically significant. This does NOT show the models are equivalent."
    if ci[0] is not None and ci[1] is not None and ci[0] <= 0 <= ci[1]:
        verdict += " The bootstrap CI includes zero."
    return verdict
