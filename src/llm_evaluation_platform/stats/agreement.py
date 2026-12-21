"""Agreement statistics for human-versus-judge comparisons.

Kappa values are returned as (value, reason). When a statistic is undefined, value is None and the
reason says why. Undefined is never replaced by 0 or 1.
"""

from __future__ import annotations

from collections import Counter

SCALE = (1, 2, 3, 4, 5)


def cohen_kappa(a: list, b: list) -> tuple[float | None, str | None]:
    """Unweighted Cohen's kappa for two categorical lists of equal length."""
    if len(a) != len(b):
        raise ValueError("lists must have equal length")
    n = len(a)
    if n == 0:
        return None, "undefined: no paired observations"
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None, "undefined: one rater has zero variance"
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum((pa[c] / n) * (pb[c] / n) for c in set(a) | set(b))
    if pe == 1.0:
        return None, "undefined: expected agreement is 1"
    return (po - pe) / (1 - pe), None


def weighted_kappa(
    a: list[int], b: list[int], weight: str = "quadratic"
) -> tuple[float | None, str | None]:
    """Weighted kappa for ordinal scores on the fixed 1-5 scale (linear or quadratic weights)."""
    if len(a) != len(b):
        raise ValueError("lists must have equal length")
    if weight not in {"linear", "quadratic"}:
        raise ValueError("weight must be 'linear' or 'quadratic'")
    n = len(a)
    if n == 0:
        return None, "undefined: no paired observations"
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None, "undefined: one rater has zero variance"
    k = len(SCALE)
    idx = {v: i for i, v in enumerate(SCALE)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        obs[idx[x]][idx[y]] += 1
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            d = abs(i - j) / (k - 1)
            w[i][j] = d * d if weight == "quadratic" else d
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k)) / n
    den = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    if den == 0:
        return None, "undefined: expected weighted disagreement is 0"
    return 1 - num / den, None
