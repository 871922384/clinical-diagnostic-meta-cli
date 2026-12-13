"""Deeks' funnel plot asymmetry test for diagnostic accuracy meta-analysis.

For each study the effective sample size is

    ESS = 4 * n1 * n2 / (n1 + n2),  n1 = tp + fn, n2 = fp + tn,

and ``ln(DOR)`` is regressed on ``1/sqrt(ESS)`` by weighted least squares with
weights ``ESS``.  A non-zero slope indicates funnel-plot asymmetry, which is
consistent with small-study effects / publication bias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .stats import t_sf

__all__ = ["DeeksResult", "deeks_test"]


@dataclass(frozen=True)
class DeeksResult:
    slope: float
    intercept: float
    se_slope: float
    t: float
    df: float
    p: float
    k: int
    r_squared: float

    @property
    def significant(self) -> bool:
        return self.p < 0.05


def deeks_test(
    ess: Sequence[float],
    ln_dor: Sequence[float],
) -> DeeksResult:
    """Run Deeks' test on effective sample sizes and log diagnostic odds ratios."""
    k = len(ess)
    if k != len(ln_dor):
        raise ValueError("ess and ln_dor must have the same length")
    if k < 3:
        raise ValueError("Deeks' test requires at least 3 studies")

    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    for e, y in zip(ess, ln_dor):
        if not (math.isfinite(e) and math.isfinite(y)) or e <= 0.0:
            raise ValueError("effective sample sizes must be positive and finite")
        xs.append(1.0 / math.sqrt(e))
        ys.append(y)
        ws.append(e)

    s0 = sum(ws)
    s1 = sum(w * x for w, x in zip(ws, xs))
    s2 = sum(w * x * x for w, x in zip(ws, xs))
    t0 = sum(w * y for w, y in zip(ws, ys))
    t1 = sum(w * x * y for w, x, y in zip(ws, xs, ys))

    denom = s0 * s2 - s1 * s1
    if denom <= 0.0 or not math.isfinite(denom):
        return DeeksResult(math.nan, math.nan, math.nan, math.nan, float(k - 2), math.nan, k, math.nan)

    slope = (s0 * t1 - s1 * t0) / denom
    intercept = (s2 * t0 - s1 * t1) / denom

    sse = 0.0
    ss_tot = 0.0
    y_bar = t0 / s0
    for w, x, y in zip(ws, xs, ys):
        resid = y - (intercept + slope * x)
        sse += w * resid * resid
        ss_tot += w * (y - y_bar) * (y - y_bar)

    df = float(k - 2)
    s2_resid = sse / df
    se_slope = math.sqrt(max(s2_resid * s0 / denom, 0.0))
    if se_slope > 0.0:
        t_stat = slope / se_slope
        p_value = 2.0 * t_sf(abs(t_stat), df)
    else:
        t_stat = math.nan
        p_value = math.nan

    r_squared = 1.0 - sse / ss_tot if ss_tot > 0.0 else math.nan

    return DeeksResult(
        slope=slope,
        intercept=intercept,
        se_slope=se_slope,
        t=t_stat,
        df=df,
        p=p_value,
        k=k,
        r_squared=r_squared,
    )
