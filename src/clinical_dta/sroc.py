"""SROC curve, area under the curve and confidence/prediction regions."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from .bivariate import BivariateFit
from .stats import chi2_ppf, expit, logit

__all__ = [
    "sroc_slope",
    "sroc_intercept",
    "sroc_sens",
    "sroc_curve",
    "sroc_auc",
    "sroc_pauc",
    "ellipse_points",
    "confidence_region",
    "prediction_region",
]

_Z_LIMIT = 40.0


def sroc_slope(fit: BivariateFit) -> float:
    """Slope of the SROC line on the logit-logit scale."""
    tau1 = math.sqrt(fit.tau2[0])
    tau2 = math.sqrt(fit.tau2[1])
    if tau2 <= 0.0:
        return 0.0
    return fit.rho * tau1 / tau2


def sroc_intercept(fit: BivariateFit) -> float:
    """Intercept of ``logit(TPR) = A + b * logit(1 - FPR)``."""
    return fit.mu[0] - sroc_slope(fit) * fit.mu[1]


def sroc_sens(fpr: float, fit: BivariateFit) -> float:
    """Sensitivity on the SROC curve at a given false-positive rate."""
    if fpr <= 0.0:
        fpr = 1e-12
    elif fpr >= 1.0:
        fpr = 1.0 - 1e-12
    return expit(sroc_intercept(fit) + sroc_slope(fit) * logit(1.0 - fpr))


def sroc_curve(fit: BivariateFit, n: int = 241) -> list[tuple[float, float]]:
    """Points ``(fpr, sensitivity)`` along the SROC, ordered by increasing FPR.

    The grid is uniform on the logit specificity scale, which concentrates
    points near the clinically relevant corners of the ROC space.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    a = sroc_intercept(fit)
    b = sroc_slope(fit)
    lo, hi = -9.0, 9.0
    points: list[tuple[float, float]] = []
    for i in range(n):
        z = lo + (hi - lo) * i / (n - 1)
        spec = expit(z)
        sens = expit(a + b * z)
        points.append((1.0 - spec, sens))
    points.sort(key=lambda pair: pair[0])
    return points


def _adaptive_simpson(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-13,
    max_depth: int = 50,
) -> float:
    def simpson(left: float, right: float, f_left: float, f_mid: float, f_right: float) -> float:
        return (right - left) * (f_left + 4.0 * f_mid + f_right) / 6.0

    f_a = func(a)
    f_b = func(b)
    mid = 0.5 * (a + b)
    f_mid = func(mid)
    whole = simpson(a, b, f_a, f_mid, f_b)

    def recurse(
        left: float,
        right: float,
        f_left: float,
        f_mid: float,
        f_right: float,
        estimate: float,
        depth: int,
    ) -> float:
        m = 0.5 * (left + right)
        lm = 0.5 * (left + m)
        rm = 0.5 * (m + right)
        f_lm = func(lm)
        f_rm = func(rm)
        left_est = simpson(left, m, f_left, f_lm, f_mid)
        right_est = simpson(m, right, f_mid, f_rm, f_right)
        delta = left_est + right_est - estimate
        if depth <= 0 or abs(delta) <= 15.0 * tol:
            return left_est + right_est + delta / 15.0
        return recurse(left, m, f_left, f_lm, f_mid, left_est, depth - 1) + recurse(
            m, right, f_mid, f_rm, f_right, right_est, depth - 1
        )

    return recurse(a, b, f_a, f_mid, f_b, whole, max_depth)


def _auc_integrand(z: float, a: float, b: float) -> float:
    return expit(a + b * z) * expit(z) * expit(-z)


def sroc_auc(fit: BivariateFit) -> float:
    """Area under the SROC curve, by adaptive quadrature.

    With ``u`` the false-positive rate, ``A = mu1 - b*mu2`` and
    ``b = rho*tau1/tau2``, the curve is ``logit(TPR) = A + b*logit(1-u)``.
    Substituting ``z = logit(1-u)`` gives

        AUC = integral expit(A + b*z) * expit(z) * expit(-z) dz

    which is integrated numerically to machine precision.
    """
    a = sroc_intercept(fit)
    b = sroc_slope(fit)
    return _adaptive_simpson(lambda z: _auc_integrand(z, a, b), -_Z_LIMIT, _Z_LIMIT)


def sroc_pauc(fit: BivariateFit, fpr_max: float = 0.1) -> tuple[float, float]:
    """Partial AUC for FPR in ``[0, fpr_max]``; returns (raw, standardised)."""
    if not (0.0 < fpr_max <= 1.0):
        raise ValueError("fpr_max must lie in (0, 1]")
    a = sroc_intercept(fit)
    b = sroc_slope(fit)
    z_low = -_Z_LIMIT if fpr_max >= 1.0 else logit(1.0 - fpr_max)
    raw = _adaptive_simpson(lambda z: _auc_integrand(z, a, b), z_low, _Z_LIMIT)
    return raw, raw / fpr_max


def ellipse_points(
    mean: Sequence[float],
    cov: Sequence[Sequence[float]],
    level: float = 0.95,
    n: int = 240,
) -> list[tuple[float, float]]:
    """Boundary of a bivariate normal ellipse (Cholesky parameterisation)."""
    if n < 8:
        raise ValueError("n must be at least 8")
    c11, c12, c22 = cov[0][0], cov[0][1], cov[1][1]
    l11 = math.sqrt(max(c11, 0.0))
    if l11 > 0.0:
        l21 = c12 / l11
        l22_sq = c22 - l21 * l21
        l22 = math.sqrt(max(l22_sq, 0.0))
    else:
        l21 = 0.0
        l22 = math.sqrt(max(c22, 0.0))
    radius = math.sqrt(chi2_ppf(level, 2.0))
    points = []
    for i in range(n):
        angle = 2.0 * math.pi * i / n
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        points.append((mean[0] + l11 * x, mean[1] + l21 * x + l22 * y))
    return points


def _to_roc(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(1.0 - expit(y), expit(x)) for x, y in points]


def confidence_region(fit: BivariateFit, level: float = 0.95, n: int = 240) -> list[tuple[float, float]]:
    """95% confidence region for the pooled (sensitivity, specificity)."""
    ellipse = ellipse_points(fit.mu, fit.cov_mu, level=level, n=n)
    return _to_roc(ellipse)


def prediction_region(fit: BivariateFit, level: float = 0.95, n: int = 240) -> list[tuple[float, float]]:
    """95% prediction region for a new study's observed logits.

    Uses ``Sigma + diag(mean within-study variance)`` so that the region
    describes where a future study's *observed* sensitivity/specificity pair
    would be expected to fall.
    """
    cov = [
        [fit.sigma[0][0] + fit.mean_v[0], fit.sigma[0][1]],
        [fit.sigma[1][0], fit.sigma[1][1] + fit.mean_v[1]],
    ]
    ellipse = ellipse_points(fit.mu, cov, level=level, n=n)
    return _to_roc(ellipse)
