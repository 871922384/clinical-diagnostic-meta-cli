"""Reitsma (2005) bivariate random-effects model for diagnostic accuracy.

The model is fitted on the logit scale:

    (y1_i, y2_i) ~ N( (mu1, mu2), V_i + Sigma )
    V_i   = diag(v1_i, v2_i)              (within-study sampling variances)
    Sigma = [[tau1^2, rho*tau1*tau2],
             [rho*tau1*tau2, tau2^2]]     (between-study covariance)

with ``y1 = logit(sensitivity)`` and ``y2 = logit(specificity)``.  The pooled
means are profiled out by generalised least squares for every candidate
``Sigma``, leaving a three-parameter optimisation over
``(log tau1, log tau2, atanh rho)``.  Both maximum likelihood (ML) and
restricted maximum likelihood (REML) are supported; ML is the default because
it matches the original Reitsma formulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from .stats import expit

__all__ = ["BivariateFit", "fit_bivariate", "nelder_mead", "DEFAULT_METHOD"]

DEFAULT_METHOD = "ml"

_LOG_TAU_MIN = math.log(1e-4)
_LOG_TAU_MAX = math.log(50.0)
# Below this standard deviation the between-study variance is treated as
# numerically zero.  At the boundary the ratio tau1/tau2 (and therefore the
# SROC slope and rho) is not identified, so the fit collapses to the
# fixed-effect model rather than reporting an arbitrary boundary correlation.
_TAU_EPS = 1e-3
# The between-study correlation is constrained to |rho| <= 0.999 so that the
# covariance matrix stays invertible and the variance components remain
# identifiable; this bound is documented in the README and mirrored exactly by
# the base-R optimiser in tests/r_verify.R.
_RHO_MAX = 0.999
_Z_MAX = math.atanh(_RHO_MAX)
_BIG = 1e300


def _invert2(a11: float, a12: float, a22: float) -> tuple[float, float, float, float]:
    det = a11 * a22 - a12 * a12
    return (a22 / det, -a12 / det, -a12 / det, a11 / det)


def _sigma(tau1: float, tau2: float, rho: float) -> tuple[float, float, float]:
    return (tau1 * tau1, rho * tau1 * tau2, tau2 * tau2)


@dataclass(frozen=True)
class BivariateFit:
    mu: tuple[float, float]
    tau2: tuple[float, float]
    rho: float
    sigma: tuple[tuple[float, float], tuple[float, float]]
    cov_mu: tuple[tuple[float, float], tuple[float, float]]
    loglik: float
    method: str
    converged: bool
    n_starts: int
    k: int
    mean_v: tuple[float, float]
    i2: tuple[float, float] = (0.0, 0.0)

    @property
    def tau(self) -> tuple[float, float]:
        return (math.sqrt(self.tau2[0]), math.sqrt(self.tau2[1]))

    @property
    def aic(self) -> float:
        # mu1, mu2, tau1, tau2, rho
        return -2.0 * self.loglik + 2.0 * 5.0

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + 5.0 * math.log(2.0 * self.k)

    def pooled_sens(self) -> float:
        return expit(self.mu[0])

    def pooled_spec(self) -> float:
        return expit(self.mu[1])


def _evaluate(
    theta: Sequence[float],
    y1: Sequence[float],
    y2: Sequence[float],
    v1: Sequence[float],
    v2: Sequence[float],
    method: str,
) -> tuple[float, tuple[float, float], tuple[float, float, float, float], float, float]:
    """Return (neg loglik, mu, inv(A), sum log det, quadratic form)."""
    a, b, z = theta
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(z)):
        return _BIG, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
    if a < _LOG_TAU_MIN or a > _LOG_TAU_MAX or b < _LOG_TAU_MIN or b > _LOG_TAU_MAX:
        return _BIG, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
    if z < -_Z_MAX or z > _Z_MAX:
        return _BIG, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0

    tau1 = math.exp(a)
    tau2 = math.exp(b)
    rho = math.tanh(z)
    s11, s12, s22 = _sigma(tau1, tau2, rho)

    a11 = a12 = a22 = 0.0
    b1 = b2 = 0.0
    sum_logdet = 0.0
    quad = 0.0

    for i in range(len(y1)):
        d11 = v1[i] + s11
        d22 = v2[i] + s22
        d12 = s12
        det = d11 * d22 - d12 * d12
        if det <= 0.0 or not math.isfinite(det):
            return _BIG, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
        w11 = d22 / det
        w12 = -d12 / det
        w22 = d11 / det
        sum_logdet += math.log(det)
        a11 += w11
        a12 += w12
        a22 += w22
        b1 += w11 * y1[i] + w12 * y2[i]
        b2 += w12 * y1[i] + w22 * y2[i]

    det_a = a11 * a22 - a12 * a12
    if det_a <= 0.0 or not math.isfinite(det_a):
        return _BIG, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
    ia11 = a22 / det_a
    ia12 = -a12 / det_a
    ia22 = a11 / det_a
    mu1 = ia11 * b1 + ia12 * b2
    mu2 = ia12 * b1 + ia22 * b2

    for i in range(len(y1)):
        d11 = v1[i] + s11
        d22 = v2[i] + s22
        d12 = s12
        det = d11 * d22 - d12 * d12
        w11 = d22 / det
        w12 = -d12 / det
        w22 = d11 / det
        r1 = y1[i] - mu1
        r2 = y2[i] - mu2
        quad += w11 * r1 * r1 + 2.0 * w12 * r1 * r2 + w22 * r2 * r2

    n = len(y1)
    if method == "reml":
        value = 0.5 * (sum_logdet + math.log(det_a) + quad + (2.0 * n - 2.0) * math.log(2.0 * math.pi))
    else:
        value = 0.5 * (sum_logdet + quad) + n * math.log(2.0 * math.pi)
    return value, (mu1, mu2), (ia11, ia12, ia12, ia22), sum_logdet, quad


def _evaluate_fixed(
    y1: Sequence[float],
    y2: Sequence[float],
    v1: Sequence[float],
    v2: Sequence[float],
    method: str,
) -> tuple[float, tuple[float, float], tuple[float, float, float, float]]:
    """Exact ML/REML evaluation of the fixed-effect (tau = 0) limit.

    Equal to ``_evaluate`` with ``Sigma = 0`` and returns
    ``(neg loglik, mu, (c11, c12, c12, c22))``.
    """
    n = len(y1)
    w1 = [1.0 / v for v in v1]
    w2 = [1.0 / v for v in v2]
    a11 = sum(w1)
    a22 = sum(w2)
    b1 = sum(w * y for w, y in zip(w1, y1))
    b2 = sum(w * y for w, y in zip(w2, y2))
    mu1 = b1 / a11
    mu2 = b2 / a22
    quad = sum(w * (y - mu1) ** 2 for w, y in zip(w1, y1)) + sum(
        w * (y - mu2) ** 2 for w, y in zip(w2, y2)
    )
    sum_logdet = sum(math.log(v1[i] * v2[i]) for i in range(n))
    if method == "reml":
        value = 0.5 * (
            sum_logdet
            + math.log(a11 * a22)
            + quad
            + (2.0 * n - 2.0) * math.log(2.0 * math.pi)
        )
    else:
        value = 0.5 * (sum_logdet + quad) + n * math.log(2.0 * math.pi)
    return value, (mu1, mu2), (1.0 / a11, 0.0, 0.0, 1.0 / a22)


def nelder_mead(
    func: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    steps: Sequence[float],
    tol: float = 1e-11,
    max_iter: int = 4000,
) -> tuple[list[float], float, bool]:
    """Deterministic Nelder-Mead minimiser with a function-spread criterion."""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        point = list(x0)
        point[i] += steps[i]
        simplex.append(point)
    values = [func(point) for point in simplex]

    converged = False
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda idx: values[idx])
        simplex = [simplex[idx] for idx in order]
        values = [values[idx] for idx in order]
        spread = values[-1] - values[0]
        scale = abs(values[0]) + abs(values[-1]) + 1e-12
        if spread <= tol * scale:
            # Equal function values alone can occur away from the optimum (e.g.
            # symmetric starts), so also require the simplex itself to have
            # collapsed before declaring convergence.
            extents = [max(p[j] for p in simplex) - min(p[j] for p in simplex) for j in range(n)]
            x_scale = 1.0 + max(abs(v) for p in simplex for v in p)
            if max(extents) <= 1e-7 * x_scale:
                converged = True
                break

        centroid = [
            sum(simplex[i][j] for i in range(n)) / n for j in range(n)
        ]
        worst = simplex[-1]
        reflected = [centroid[j] + (centroid[j] - worst[j]) for j in range(n)]
        f_reflected = func(reflected)

        if f_reflected < values[0]:
            expanded = [centroid[j] + 2.0 * (centroid[j] - worst[j]) for j in range(n)]
            f_expanded = func(expanded)
            if f_expanded < f_reflected:
                simplex[-1], values[-1] = expanded, f_expanded
            else:
                simplex[-1], values[-1] = reflected, f_reflected
        elif f_reflected < values[-2]:
            simplex[-1], values[-1] = reflected, f_reflected
        else:
            if f_reflected < values[-1]:
                contracted = [
                    centroid[j] + 0.5 * (reflected[j] - centroid[j]) for j in range(n)
                ]
                f_contracted = func(contracted)
            else:
                contracted = [
                    centroid[j] + 0.5 * (worst[j] - centroid[j]) for j in range(n)
                ]
                f_contracted = func(contracted)
            if f_contracted < min(values[-1], f_reflected):
                simplex[-1], values[-1] = contracted, f_contracted
            else:
                best = simplex[0]
                for i in range(1, n + 1):
                    simplex[i] = [
                        best[j] + 0.5 * (simplex[i][j] - best[j]) for j in range(n)
                    ]
                    values[i] = func(simplex[i])

    best_idx = min(range(n + 1), key=lambda idx: values[idx])
    return simplex[best_idx], values[best_idx], converged


def fit_bivariate(
    y1: Sequence[float],
    y2: Sequence[float],
    v1: Sequence[float],
    v2: Sequence[float],
    method: str = DEFAULT_METHOD,
) -> BivariateFit:
    """Fit the bivariate model by ML or REML."""
    method = method.lower()
    if method not in ("ml", "reml"):
        raise ValueError("method must be 'ml' or 'reml'")
    n = len(y1)
    if n != len(y2) or n != len(v1) or n != len(v2):
        raise ValueError("y1, y2, v1 and v2 must have the same length")
    if n < 3:
        raise ValueError("the bivariate model requires at least 3 studies")
    for series in (y1, y2, v1, v2):
        for value in series:
            if not math.isfinite(value):
                raise ValueError("model inputs must be finite")

    def objective(theta: Sequence[float]) -> float:
        return _evaluate(theta, y1, y2, v1, v2, method)[0]

    best_theta: list[float] | None = None
    best_value = math.inf
    n_starts = 0
    any_converged = False

    for t1 in (0.1, 0.5, 1.0):
        for t2 in (0.1, 0.5, 1.0):
            for rho0 in (-0.3, 0.0, 0.3):
                start = [math.log(t1), math.log(t2), math.atanh(rho0)]
                theta, value, ok = nelder_mead(objective, start, [0.5, 0.5, 0.5])
                n_starts += 1
                if value < best_value:
                    best_value = value
                    best_theta = list(theta)
                    any_converged = ok

    assert best_theta is not None
    # Deterministic polish: repeatedly restart a smaller simplex from the best
    # point.  This drives the estimates well past the 1e-6 parity target.
    step = 0.05
    for _ in range(10):
        theta, value, ok = nelder_mead(
            objective, best_theta, [step, step, step], tol=1e-14
        )
        if value <= best_value:
            best_value = value
            best_theta = list(theta)
        any_converged = any_converged or ok
        step *= 0.2

    tau1 = math.exp(best_theta[0])
    tau2 = math.exp(best_theta[1])
    rho = math.tanh(best_theta[2])
    if tau1 <= _TAU_EPS and tau2 <= _TAU_EPS:
        # Between-study variance is numerically zero in both dimensions: the
        # ratio tau1/tau2 (hence rho and the SROC slope) is not identified, so
        # report the fixed-effect limit instead of a boundary correlation.
        best_value, mu, (c11, c12, c12, c22) = _evaluate_fixed(
            y1, y2, v1, v2, method
        )
        tau1 = tau2 = 0.0
        rho = 0.0
    else:
        if tau1 <= _TAU_EPS or tau2 <= _TAU_EPS:
            rho = 0.0
        _, mu, (c11, c12, c12, c22), _, _ = _evaluate(
            best_theta, y1, y2, v1, v2, method
        )
    loglik = -best_value

    mean_v1 = sum(v1) / n
    mean_v2 = sum(v2) / n
    tau2_1 = tau1 * tau1
    tau2_2 = tau2 * tau2
    i2_1 = tau2_1 / (tau2_1 + mean_v1) if tau2_1 + mean_v1 > 0.0 else 0.0
    i2_2 = tau2_2 / (tau2_2 + mean_v2) if tau2_2 + mean_v2 > 0.0 else 0.0

    return BivariateFit(
        mu=(mu[0], mu[1]),
        tau2=(tau2_1, tau2_2),
        rho=rho,
        sigma=((tau2_1, rho * tau1 * tau2), (rho * tau1 * tau2, tau2_2)),
        cov_mu=((c11, c12), (c12, c22)),
        loglik=loglik,
        method=method,
        converged=any_converged,
        n_starts=n_starts,
        k=n,
        mean_v=(mean_v1, mean_v2),
        i2=(i2_1, i2_2),
    )
