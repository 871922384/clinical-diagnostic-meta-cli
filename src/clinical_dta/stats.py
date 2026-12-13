"""Numerical helpers and elementary statistics.

Everything here is implemented from the Python standard library so that the
package has no runtime dependencies.  The distribution functions are accurate
to roughly machine precision, which is more than sufficient for the
1e-6 parity target against R.
"""

from __future__ import annotations

import math

__all__ = [
    "clamp",
    "logit",
    "expit",
    "norm_pdf",
    "norm_cdf",
    "norm_ppf",
    "chi2_cdf",
    "chi2_ppf",
    "t_cdf",
    "t_sf",
    "t_ppf",
    "betainc",
    "gammainc",
    "wilson_ci",
    "wald_log_ci",
    "Z95",
]

Z95 = 1.959963984540054


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp ``x`` into the closed interval ``[lo, hi]``."""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def logit(p: float) -> float:
    """Log-odds of a probability."""
    return math.log(p / (1.0 - p))


def expit(x: float) -> float:
    """Inverse logit, numerically stable in both tails."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Incomplete gamma / beta
# ---------------------------------------------------------------------------


def _gamma_series(a: float, x: float) -> float:
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(1000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-16:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_cf(a: float, x: float) -> float:
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gammainc(a: float, x: float) -> float:
    """Regularised lower incomplete gamma function ``P(a, x)``."""
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        return _gamma_series(a, x)
    return 1.0 - _gamma_cf(a, x)


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


# ---------------------------------------------------------------------------
# Distribution CDFs / quantiles
# ---------------------------------------------------------------------------


def chi2_cdf(x: float, df: float) -> float:
    if x <= 0.0:
        return 0.0
    return gammainc(df / 2.0, x / 2.0)


def t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    ib = betainc(df / 2.0, 0.5, x)
    if t > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def t_sf(t: float, df: float) -> float:
    """Upper tail probability ``P(T > t)``."""
    return t_cdf(-t, df)


def _bisect_increasing(func, target: float, lo: float, hi: float, iters: int = 200) -> float:
    flo = func(lo) - target
    fhi = func(hi) - target
    if flo > 0.0:
        return lo
    if fhi < 0.0:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if func(mid) - target < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def norm_ppf(p: float) -> float:
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    return _bisect_increasing(norm_cdf, p, -40.0, 40.0)


def chi2_ppf(p: float, df: float) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return math.inf
    hi = max(1.0, df)
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
    return _bisect_increasing(lambda v: chi2_cdf(v, df), p, 0.0, hi)


def t_ppf(p: float, df: float) -> float:
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    hi = 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    return _bisect_increasing(lambda v: t_cdf(v, df), p, 0.0, hi)


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def wilson_ci(successes: float, total: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0.0:
        return (0.0, 1.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total))
    return (clamp(centre - half), clamp(centre + half))


def wald_log_ci(
    estimate: float,
    se: float,
    z: float = Z95,
    lo_bound: float = 0.0,
    hi_bound: float = math.inf,
) -> tuple[float, float]:
    """Wald interval on the log scale, back-transformed with ``exp``."""
    if se <= 0.0 or not math.isfinite(se):
        return (lo_bound, hi_bound)
    lo = math.exp(math.log(estimate) - z * se)
    hi = math.exp(math.log(estimate) + z * se)
    return (max(lo_bound, lo), min(hi_bound, hi))
