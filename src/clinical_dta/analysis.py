"""End-to-end analysis orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .bivariate import BivariateFit, fit_bivariate
from .data import Study
from .deeks import DeeksResult, deeks_test
from .sroc import sroc_auc, sroc_intercept, sroc_pauc, sroc_slope
from .stats import expit, norm_ppf
from .studies import DEFAULT_CC, StudyResult, compute_studies

__all__ = ["PooledEstimate", "Analysis", "analyze"]


@dataclass(frozen=True)
class PooledEstimate:
    estimate: float
    lower: float
    upper: float

    def as_dict(self) -> dict[str, float]:
        return {"estimate": self.estimate, "lower": self.lower, "upper": self.upper}


@dataclass(frozen=True)
class Analysis:
    studies: tuple[StudyResult, ...]
    fit: BivariateFit
    pooled: dict[str, PooledEstimate]
    auc: float
    pauc: float
    pauc_standardised: float
    pauc_fpr: float
    deeks: DeeksResult
    method: str
    cc: float
    alpha: float
    z: float

    @property
    def k(self) -> int:
        return len(self.studies)

    @property
    def sroc_slope(self) -> float:
        return sroc_slope(self.fit)

    @property
    def sroc_intercept(self) -> float:
        return sroc_intercept(self.fit)

    def to_dict(self) -> dict[str, object]:
        fit = self.fit
        return {
            "n_studies": self.k,
            "method": self.method,
            "continuity_correction": self.cc,
            "alpha": self.alpha,
            "pooled": {name: est.as_dict() for name, est in self.pooled.items()},
            "heterogeneity": {
                "tau2_sens": fit.tau2[0],
                "tau2_spec": fit.tau2[1],
                "tau_sens": fit.tau[0],
                "tau_spec": fit.tau[1],
                "rho": fit.rho,
                "i2_sens": fit.i2[0],
                "i2_spec": fit.i2[1],
            },
            "model": {
                "mu_logit_sens": fit.mu[0],
                "mu_logit_spec": fit.mu[1],
                "se_mu_logit_sens": math.sqrt(fit.cov_mu[0][0]),
                "se_mu_logit_spec": math.sqrt(fit.cov_mu[1][1]),
                "cov_mu": [list(row) for row in fit.cov_mu],
                "sigma": [list(row) for row in fit.sigma],
                "loglik": fit.loglik,
                "aic": fit.aic,
                "bic": fit.bic,
                "converged": fit.converged,
            },
            "sroc": {
                "slope": self.sroc_slope,
                "intercept": self.sroc_intercept,
                "auc": self.auc,
                "pauc": self.pauc,
                "pauc_standardised": self.pauc_standardised,
                "pauc_fpr": self.pauc_fpr,
            },
            "deeks": {
                "slope": self.deeks.slope,
                "intercept": self.deeks.intercept,
                "se_slope": self.deeks.se_slope,
                "t": self.deeks.t,
                "df": self.deeks.df,
                "p": self.deeks.p,
                "r_squared": self.deeks.r_squared,
            },
            "studies": [
                {
                    "studlab": s.studlab,
                    "tp": s.tp,
                    "fp": s.fp,
                    "fn": s.fn,
                    "tn": s.tn,
                    "sens": s.sens,
                    "sens_lo": s.sens_lo,
                    "sens_hi": s.sens_hi,
                    "spec": s.spec,
                    "spec_lo": s.spec_lo,
                    "spec_hi": s.spec_hi,
                    "dor": s.dor,
                    "dor_lo": s.dor_lo,
                    "dor_hi": s.dor_hi,
                    "lr_pos": s.lr_pos,
                    "lr_pos_lo": s.lr_pos_lo,
                    "lr_pos_hi": s.lr_pos_hi,
                    "lr_neg": s.lr_neg,
                    "lr_neg_lo": s.lr_neg_lo,
                    "lr_neg_hi": s.lr_neg_hi,
                    "ess": s.ess,
                    "correction_applied": s.correction_applied,
                }
                for s in self.studies
            ],
        }


def analyze(
    studies: Sequence[Study],
    method: str = "ml",
    cc: float = DEFAULT_CC,
    alpha: float = 0.05,
    pauc_fpr: float = 0.1,
) -> Analysis:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if not (0.0 < pauc_fpr <= 1.0):
        raise ValueError("pauc_fpr must lie in (0, 1]")
    if len(studies) < 3:
        raise ValueError("at least 3 studies are required")

    z = norm_ppf(1.0 - alpha / 2.0)
    results = compute_studies(studies, cc=cc, z=z)
    fit = fit_bivariate(
        [s.y1 for s in results],
        [s.y2 for s in results],
        [s.v1 for s in results],
        [s.v2 for s in results],
        method=method,
    )

    c11, c12, c22 = fit.cov_mu[0][0], fit.cov_mu[0][1], fit.cov_mu[1][1]
    var1 = max(c11, 0.0)
    var2 = max(c22, 0.0)

    def logistic_ci(point: float, variance: float) -> PooledEstimate:
        se = math.sqrt(max(variance, 0.0))
        return PooledEstimate(expit(point), expit(point - z * se), expit(point + z * se))

    sens_est = logistic_ci(fit.mu[0], var1)
    spec_est = logistic_ci(fit.mu[1], var2)

    log_dor = fit.mu[0] + fit.mu[1]
    se_dor = math.sqrt(max(c11 + c22 + 2.0 * c12, 0.0))
    dor_est = PooledEstimate(
        math.exp(log_dor),
        math.exp(log_dor - z * se_dor),
        math.exp(log_dor + z * se_dor),
    )

    # At the summary point LR+ = sens/(1-spec) and LR- = (1-sens)/spec.
    # Working on the log scale with the delta method keeps the intervals
    # symmetric and strictly positive.
    m1, m2 = fit.mu
    s1 = expit(m1)
    s2 = expit(m2)

    log_lr_pos = m1 - math.log1p(math.exp(m1)) + math.log1p(math.exp(m2))
    g1 = 1.0 - s1
    g2 = s2
    var_lr_pos = max(g1 * g1 * c11 + g2 * g2 * c22 + 2.0 * g1 * g2 * c12, 0.0)
    se_lr_pos = math.sqrt(var_lr_pos)
    lr_pos_est = PooledEstimate(
        math.exp(log_lr_pos),
        math.exp(log_lr_pos - z * se_lr_pos),
        math.exp(log_lr_pos + z * se_lr_pos),
    )

    log_lr_neg = -m2 - math.log1p(math.exp(m1)) + math.log1p(math.exp(m2))
    h1 = -s1
    h2 = -(1.0 - s2)
    var_lr_neg = max(h1 * h1 * c11 + h2 * h2 * c22 + 2.0 * h1 * h2 * c12, 0.0)
    se_lr_neg = math.sqrt(var_lr_neg)
    lr_neg_est = PooledEstimate(
        math.exp(log_lr_neg),
        math.exp(log_lr_neg - z * se_lr_neg),
        math.exp(log_lr_neg + z * se_lr_neg),
    )

    auc = sroc_auc(fit)
    pauc, pauc_std = sroc_pauc(fit, fpr_max=pauc_fpr)
    deeks = deeks_test(
        [s.ess for s in results],
        [math.log(s.dor) for s in results],
    )

    return Analysis(
        studies=tuple(results),
        fit=fit,
        pooled={
            "sensitivity": sens_est,
            "specificity": spec_est,
            "dor": dor_est,
            "lr_pos": lr_pos_est,
            "lr_neg": lr_neg_est,
        },
        auc=auc,
        pauc=pauc,
        pauc_standardised=pauc_std,
        pauc_fpr=pauc_fpr,
        deeks=deeks,
        method=method.lower(),
        cc=cc,
        alpha=alpha,
        z=z,
    )
