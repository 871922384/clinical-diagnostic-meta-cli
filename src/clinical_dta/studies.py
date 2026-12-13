"""Per-study diagnostic accuracy statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .data import Study
from .stats import Z95, logit, wald_log_ci, wilson_ci

__all__ = ["StudyResult", "compute_study", "compute_studies", "DEFAULT_CC"]


DEFAULT_CC = 0.5


@dataclass(frozen=True)
class StudyResult:
    studlab: str
    tp: float
    fp: float
    fn: float
    tn: float
    sens: float
    sens_lo: float
    sens_hi: float
    spec: float
    spec_lo: float
    spec_hi: float
    dor: float
    dor_lo: float
    dor_hi: float
    lr_pos: float
    lr_pos_lo: float
    lr_pos_hi: float
    lr_neg: float
    lr_neg_lo: float
    lr_neg_hi: float
    y1: float
    y2: float
    v1: float
    v2: float
    ess: float
    correction_applied: bool

    @property
    def fpr(self) -> float:
        return 1.0 - self.spec


def _safe_div(num: float, den: float) -> float:
    if den <= 0.0:
        return math.nan
    return num / den


def compute_study(
    study: Study,
    cc: float = DEFAULT_CC,
    z: float = Z95,
) -> StudyResult:
    """Compute all per-study quantities for one 2x2 table.

    The continuity correction is applied to all four cells when any cell is
    zero.  Sensitivity and specificity point estimates and their Wilson
    intervals use the raw counts; DOR, likelihood ratios and the logit-scale
    model inputs use the corrected counts when a correction is needed.
    """
    if cc < 0.0 or not math.isfinite(cc):
        raise ValueError("continuity correction must be a finite non-negative number")

    tp, fp, fn, tn = study.tp, study.fp, study.fn, study.tn
    correction = study.has_zero_cell
    if correction:
        tp_c, fp_c, fn_c, tn_c = tp + cc, fp + cc, fn + cc, tn + cc
    else:
        tp_c, fp_c, fn_c, tn_c = tp, fp, fn, tn

    sens = _safe_div(study.tp, study.diseased)
    spec = _safe_div(study.tn, study.healthy)
    sens_lo, sens_hi = wilson_ci(study.tp, study.diseased, z)
    spec_lo, spec_hi = wilson_ci(study.tn, study.healthy, z)

    dor = (tp_c * tn_c) / (fp_c * fn_c)
    dor_se = math.sqrt(1.0 / tp_c + 1.0 / fp_c + 1.0 / fn_c + 1.0 / tn_c)
    dor_lo, dor_hi = wald_log_ci(dor, dor_se, z)

    # Likelihood ratios from corrected proportions (identical to raw when no
    # correction was needed).
    sens_c = tp_c / (tp_c + fn_c)
    spec_c = tn_c / (tn_c + fp_c)
    lr_pos = sens_c / (1.0 - spec_c) if spec_c < 1.0 else math.inf
    lr_neg = (1.0 - sens_c) / spec_c if spec_c > 0.0 else math.inf

    lr_pos_var = (
        1.0 / tp_c - 1.0 / (tp_c + fn_c) + 1.0 / fp_c - 1.0 / (fp_c + tn_c)
    )
    lr_neg_var = (
        1.0 / fn_c - 1.0 / (tp_c + fn_c) + 1.0 / tn_c - 1.0 / (fp_c + tn_c)
    )
    lr_pos_lo, lr_pos_hi = wald_log_ci(lr_pos, math.sqrt(max(lr_pos_var, 0.0)), z)
    lr_neg_lo, lr_neg_hi = wald_log_ci(lr_neg, math.sqrt(max(lr_neg_var, 0.0)), z)

    y1 = logit(sens_c)
    y2 = logit(spec_c)
    v1 = 1.0 / tp_c + 1.0 / fn_c
    v2 = 1.0 / tn_c + 1.0 / fp_c

    n1 = study.diseased
    n2 = study.healthy
    ess = 4.0 * n1 * n2 / (n1 + n2)

    return StudyResult(
        studlab=study.studlab,
        tp=study.tp,
        fp=study.fp,
        fn=study.fn,
        tn=study.tn,
        sens=sens,
        sens_lo=sens_lo,
        sens_hi=sens_hi,
        spec=spec,
        spec_lo=spec_lo,
        spec_hi=spec_hi,
        dor=dor,
        dor_lo=dor_lo,
        dor_hi=dor_hi,
        lr_pos=lr_pos,
        lr_pos_lo=lr_pos_lo,
        lr_pos_hi=lr_pos_hi,
        lr_neg=lr_neg,
        lr_neg_lo=lr_neg_lo,
        lr_neg_hi=lr_neg_hi,
        y1=y1,
        y2=y2,
        v1=v1,
        v2=v2,
        ess=ess,
        correction_applied=correction,
    )


def compute_studies(
    studies: Sequence[Study],
    cc: float = DEFAULT_CC,
    z: float = Z95,
) -> list[StudyResult]:
    return [compute_study(study, cc=cc, z=z) for study in studies]
