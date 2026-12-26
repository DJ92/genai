"""Proportions with clustered trials, using only the standard library.

Trials in one cell (same goal, place and style) are not independent. The interval is
Clopper-Pearson with the sample size reduced by the design effect (Korn and Graubard, 1998).
"""
import math


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function, by Lentz's continued fraction."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - betainc(b, a, 1 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny, c, d, f = 1e-300, 1.0, 0.0, 1.0
    for i in range(500):
        m = i // 2
        n = 1.0 if i == 0 else (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)) if i % 2 == 0
                                else -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)))
        d = 1 / ((1 + n * d) or tiny)
        c = (1 + n / c) or tiny
        f *= c * d
        if abs(1 - c * d) < 1e-12:
            break
    return front * (f - 1)


def _invert(f, target: float, low: float, high: float) -> float:
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) < target else (low, mid)
    return (low + high) / 2


def beta_quantile(q: float, a: float, b: float) -> float:
    return _invert(lambda x: betainc(a, b, x), q, 0.0, 1.0)


def t_quantile(q: float, df: float) -> float:
    """For q above one half."""
    return _invert(lambda t: 1 - betainc(df / 2, 0.5, df / (df + t * t)) / 2, q, 0.0, 1e4)


def clopper_pearson(k: float, n: float, conf: float = 0.95) -> tuple[float, float]:
    tail = (1 - conf) / 2
    return (0.0 if k <= 0 else beta_quantile(tail, k, n - k + 1),
            1.0 if k >= n else beta_quantile(1 - tail, k + 1, n - k))


def clustered(outcomes: dict[str, list[bool]], conf: float = 0.95) -> tuple[int, int, float, float]:
    """(successes, trials, low, high) for outcomes grouped by cluster."""
    groups = [g for g in outcomes.values() if g]
    n, k, m = sum(map(len, groups)), sum(map(sum, groups)), len(groups)
    if not n:
        return 0, 0, 0.0, 1.0
    p = k / n
    if p in (0, 1) or m < 2:
        effective = m  # no variation to estimate the design effect from, so count clusters
    else:
        variance = m / (m - 1) * sum((sum(g) - p * len(g)) ** 2 for g in groups) / n ** 2
        effective = n if variance == 0 else p * (1 - p) / variance
        if n > 1:
            effective *= (t_quantile(1 - (1 - conf) / 2, n - 1) / t_quantile(1 - (1 - conf) / 2, m - 1)) ** 2
        effective = min(effective, n)
    return k, n, *clopper_pearson(p * effective, effective, conf)


def paired_difference(a: dict[str, list[bool]], b: dict[str, list[bool]], conf: float) -> tuple[float, float, float]:
    """Mean over shared clusters of rate(a) - rate(b), with a t interval."""
    d = [sum(a[c]) / len(a[c]) - sum(b[c]) / len(b[c]) for c in sorted(a.keys() & b.keys()) if a[c] and b[c]]
    if len(d) < 2:
        return 0.0, -1.0, 1.0
    mean = sum(d) / len(d)
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
    half = t_quantile(1 - (1 - conf) / 2, len(d) - 1) * se
    return mean, mean - half, mean + half
