"""Statistics used by the checks. NumPy only.

Forecast errors made close together in time are correlated: one market shock hits every round in
the same hour. Treating rounds as independent would make almost any miner look "proven". So all
uncertainty here is computed over *time blocks* (12 hours by default), never over single rounds.
"""

from __future__ import annotations

import math

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a - 1 + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1 + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = c if abs(c) > tiny else tiny
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-13:
            break
    return h


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value of Student's t."""
    if not math.isfinite(t) or df <= 0:
        return 1.0
    x = df / (df + t * t)
    if x >= 1.0:
        return 1.0
    a, b = df / 2.0, 0.5
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return min(1.0, front * _betacf(a, b, x) / a)
    return min(1.0, 1.0 - front * _betacf(b, a, 1 - x) / b)


def t_critical(df: float, alpha: float = 0.05) -> float:
    """Two-sided critical value, found by bisection."""
    lo, hi = 0.0, 1e4
    for _ in range(80):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def blocked_mean(total: np.ndarray, count: np.ndarray) -> dict[str, np.ndarray]:
    """Mean and block-jackknife standard error for each row.

    ``total[i, b]`` is the sum of the values of series ``i`` in time block ``b`` and
    ``count[i, b]`` the number of values. Blocks where a series has no value are left out of its
    own estimate.
    """
    total = np.atleast_2d(np.asarray(total, float))
    count = np.atleast_2d(np.asarray(count, float))
    s, n = total.sum(1), count.sum(1)
    used = count > 0
    g = used.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s / n
        left_out = (s[:, None] - total) / (n[:, None] - count)
        dev = np.where(used & np.isfinite(left_out), left_out - mean[:, None], 0.0)
        se = np.sqrt((g - 1) / np.maximum(g, 1) * (dev**2).sum(1))
        t = np.where(se > 0, mean / se, np.where(mean == 0, 0.0, np.sign(mean) * np.inf))
    df = np.maximum(g - 1, 0)
    # A series that never varies has zero error only because it carries no evidence about noise.
    p = np.array([t_two_sided_p(ti, d) if np.isfinite(ti) else 1.0 for ti, d in zip(t, df, strict=True)])
    return {"mean": mean, "se": se, "t": t, "df": df, "p": p, "blocks": g, "n": n}


def benjamini_hochberg(p: np.ndarray, alpha: float) -> np.ndarray:
    """Which hypotheses are rejected while keeping the false discovery rate at ``alpha``."""
    p = np.asarray(p, float)
    if p.size == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, p.size + 1) / p.size
    out = np.zeros(p.size, bool)
    if ok.any():
        out[order[: np.nonzero(ok)[0].max() + 1]] = True
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation with average ranks for ties."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 3:
        return float("nan")

    def ranks(x: np.ndarray) -> np.ndarray:
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        end = np.cumsum(cnt)
        return (end - (cnt - 1) / 2.0)[inv]

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
