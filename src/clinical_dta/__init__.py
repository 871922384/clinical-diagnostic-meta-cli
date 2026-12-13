"""Diagnostic test accuracy bivariate meta-analysis (pure standard library).

Public API
----------
``load_studies`` / ``parse_studies``
    Read 2x2 study tables.
``analyze``
    Fit the Reitsma bivariate model, compute SROC AUC, partial AUC and
    Deeks' funnel plot asymmetry test.
``fit_bivariate``
    Lower-level access to the ML/REML bivariate fit.
"""

from __future__ import annotations

from .analysis import Analysis, PooledEstimate, analyze
from .bivariate import BivariateFit, fit_bivariate
from .data import DataError, Study, load_studies, parse_studies
from .deeks import DeeksResult, deeks_test
from .studies import StudyResult, compute_studies, compute_study
from .sroc import sroc_auc, sroc_curve, sroc_pauc, sroc_sens

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "Analysis",
    "PooledEstimate",
    "analyze",
    "BivariateFit",
    "fit_bivariate",
    "DataError",
    "Study",
    "load_studies",
    "parse_studies",
    "DeeksResult",
    "deeks_test",
    "StudyResult",
    "compute_studies",
    "compute_study",
    "sroc_auc",
    "sroc_curve",
    "sroc_pauc",
    "sroc_sens",
]
