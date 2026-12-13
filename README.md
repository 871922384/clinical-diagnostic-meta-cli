# clinical-dta

**Diagnostic Test Accuracy (DTA) bivariate meta-analysis, SROC curves, Deeks' test and deterministic SVG figures — in pure Python, no runtime dependencies.**

[![CI](https://github.com/871922384/clinical-diagnostic-meta-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-diagnostic-meta-cli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

`clinical-dta` fits the Reitsma (2005) bivariate random-effects model to 2×2
diagnostic accuracy tables, reports pooled sensitivity, specificity, diagnostic
odds ratio and likelihood ratios, draws summary ROC curves with confidence and
prediction regions, and runs Deeks' funnel-plot asymmetry test. It is a
single-purpose, standard-library-only implementation designed for reproducible
evidence synthesis and for clean-room comparison with R.

> Research and education software. It is **not** a medical device and does not
> provide medical advice or individual-patient diagnosis.

---

## Features

- **Reitsma bivariate model** on `(logit(sensitivity), logit(specificity))` with
  maximum likelihood or restricted maximum likelihood (REML), between-study
  variances `tau1^2`, `tau2^2`, correlation `rho`, and a full variance–covariance
  matrix `Sigma`.
- **Pooled estimates** with 95% confidence intervals for sensitivity,
  specificity, diagnostic odds ratio, LR+ and LR−.
- **Per-study statistics**: sensitivity, specificity, DOR, LR+, LR− with Wilson
  (proportions) and Wald-on-the-log-scale (ratios) intervals.
- **Continuity correction** of `0.5` applied to all four cells of any study with
  a zero cell (configurable with `--cc`).
- **Summary ROC** curve, **AUC**, and **partial AUC** up to a chosen false-positive
  rate.
- **Deeks' funnel-plot asymmetry test** (`1/sqrt(ESS)` vs `ln DOR`, weighted by
  ESS, t-test with `k - 2` degrees of freedom).
- **Deterministic SVG**: SROC plot with 95% confidence and prediction ellipses,
  paired sensitivity/specificity forest plot, all coordinates snapped to six
  decimal places so identical inputs produce byte-identical output.
- **Copy-ready PRISMA-DTA methods/results paragraph** and a complete **JSON**
  export.
- **R cross-verification**: `tests/r_verify.R` re-implements the likelihood with
  a base-R optimiser and checks every estimate to `<= 1e-6`.

## Installation

Requires **Python 3.10+**. There are no runtime dependencies.

```bash
git clone https://github.com/871922384/clinical-diagnostic-meta-cli.git
cd clinical-diagnostic-meta-cli
pip install .
```

For development (adds pytest):

```bash
pip install -e ".[dev]"
```

## Quick start

Input is a CSV or TSV table with the columns `studlab, tp, fp, fn, tn`:

```csv
studlab,tp,fp,fn,tn
Study01,86,14,16,111
Study02,86,13,24,67
Study03,71,27,4,113
```

Run the analysis:

```bash
clinical-dta analyze examples/lymph_node_ct.csv
```

```text
Diagnostic Test Accuracy Bivariate Meta-Analysis
================================================
Studies: 14    Model: ML    Continuity correction: 0.5    Alpha: 0.05
...
Pooled estimates (Reitsma bivariate random-effects model)
----------------------------------------------------------
Sensitivity                   0.855 (0.825-0.881)
Specificity                   0.824 (0.784-0.859)
Diagnostic odds ratio         27.718 (21.420-35.866)
Positive likelihood ratio     4.871 (3.990-5.946)
Negative likelihood ratio     0.176 (0.147-0.210)
...
```

Write all artifacts at once:

```bash
clinical-dta analyze examples/lymph_node_ct.csv --outdir results
# results/sroc.svg, results/forest.svg, results/prisma_dta.txt, results/results.json
```

Machine-readable output:

```bash
clinical-dta analyze examples/lymph_node_ct.csv --format json
clinical-dta analyze examples/lymph_node_ct.csv --json results.json --quiet
```

The module is runnable too:

```bash
python -m clinical_dta analyze examples/lymph_node_ct.csv
```

## Python API

```python
from clinical_dta import load_studies, analyze

studies = load_studies("examples/lymph_node_ct.csv")
result = analyze(studies, method="ml", cc=0.5, alpha=0.05, pauc_fpr=0.1)

print(result.pooled["sensitivity"].estimate)
print(result.auc, result.pauc)
print(result.fit.rho, result.fit.tau2)
print(result.deeks.p)

payload = result.to_dict()          # plain dict, JSON-serialisable
```

Individual pieces are available as well:

```python
from clinical_dta import compute_study, fit_bivariate, deeks_test, sroc_auc
```

## Methods

### Bivariate model

For study *i* with within-study sampling variances `v1_i`, `v2_i`:

```
y1_i = mu1 + u1_i,   y1_i = logit(sensitivity_i),  u1_i ~ N(0, tau1^2)
y2_i = mu2 + u2_i,   y2_i = logit(specificity_i),  u2_i ~ N(0, tau2^2)
cov(u1_i, u2_i) = rho * tau1 * tau2
```

so that the marginal covariance of `(y1_i, y2_i)` is `diag(v1_i, v2_i) + Sigma`
with

```
Sigma = [[tau1^2, rho*tau1*tau2],
         [rho*tau1*tau2, tau2^2]]
```

For every candidate `Sigma`, `(mu1, mu2)` is profiled out by generalised least
squares. The remaining three parameters `(log tau1, log tau2, atanh rho)` are
optimised by deterministic multi-start Nelder–Mead followed by a shrinking-step
polish. Bounds are `tau in [1e-4, 50]` and `|rho| <= 0.999`. ML and REML use the
standard normal-theory likelihoods; the REML objective includes the
`log|sum W|` and `(2k - 2) log(2*pi)` terms.

If both variance components reach the lower bound, the ratio `tau1/tau2` — and
therefore `rho` and the SROC slope — is not identified. In that case the fit
collapses to the fixed-effect limit (`tau1 = tau2 = 0`, `rho = 0`) and the exact
fixed-effect likelihood is reported, instead of an arbitrary boundary
correlation.

### Per-study statistics

- `sens = tp / (tp + fn)`, `spec = tn / (tn + fp)`; 95% **Wilson** score intervals.
- `DOR = (tp*tn) / (fp*fn)` with a Wald interval on `ln DOR`.
- `LR+ = sens / (1 - spec)`, `LR- = (1 - sens) / spec`, Wald intervals on the log
  scale using the standard log-likelihood-ratio variances.
- When any cell is zero, `0.5` is added to all four cells before DOR, LR and
  logit calculations; point estimates of sensitivity and specificity and their
  Wilson intervals keep using the raw counts.

### SROC and AUC

The summary ROC is the model-implied line on the logit scale

```
logit(TPR) = A + b * logit(specificity),   b = rho * tau1 / tau2,
A = mu1 - b * mu2
```

The AUC is evaluated by adaptive Simpson quadrature over the corresponding
logistic integral, and the partial AUC integrates the same curve up to
`FPR = pauc_fpr`. The 95% confidence region is the ellipse of the pooled
`(logit sensitivity, logit specificity)` covariance; the 95% prediction region
adds the average within-study variance to `Sigma`.

### Deeks' test

With `ESS = 4*n1*n2/(n1+n2)` and `n1 = tp+fn`, `n2 = fp+tn`, `ln DOR` is
regressed on `1/sqrt(ESS)` by weighted least squares with weights `ESS`. The
slope is tested with a t statistic on `k - 2` degrees of freedom. A significant
non-zero slope is consistent with funnel-plot asymmetry / small-study effects.

## CLI reference

```
clinical-dta analyze INPUT [options]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--method {ml,reml}` | `ml` | Estimator for the bivariate model |
| `--cc FLOAT` | `0.5` | Continuity correction for zero cells |
| `--alpha FLOAT` | `0.05` | Two-sided significance level |
| `--pauc-fpr FLOAT` | `0.1` | Upper FPR for the partial AUC |
| `--delimiter CHAR` | auto | Field delimiter (`,` `;` or tab) |
| `--format {text,json}` | `text` | Stdout report format |
| `--outdir DIR` | – | Write `sroc.svg`, `forest.svg`, `prisma_dta.txt`, `results.json` |
| `--sroc PATH` | – | Explicit SROC SVG path |
| `--forest PATH` | – | Explicit forest SVG path |
| `--prisma PATH` | – | Explicit PRISMA-DTA text path |
| `--json PATH` | – | Explicit JSON result path |
| `--quiet` | off | Suppress `wrote …` messages on stderr |

Exit codes: `0` success, `1` invalid input or data error, `2` usage error.

## Reference results

Bundled lymph-node CT example, ML fit (14 studies):

| Quantity | Estimate (95% CI) |
| --- | --- |
| Sensitivity | 0.855 (0.825–0.881) |
| Specificity | 0.824 (0.784–0.859) |
| Diagnostic odds ratio | 27.718 (21.420–35.866) |
| Positive likelihood ratio | 4.871 (3.990–5.946) |
| Negative likelihood ratio | 0.176 (0.147–0.210) |
| `tau1^2` (sensitivity) | 0.0624 |
| `tau2^2` (specificity) | 0.1604 |
| `rho` | −0.9117 |
| AUC | 0.9061 |
| Partial AUC (FPR ≤ 0.1) | 0.0684 (standardised 0.6837) |
| Deeks slope (p) | −6.836 (p = 0.677) |

## R cross-verification

`tests/r_verify.R` is an independent base-R implementation of the same
likelihood, optimised with R's own L-BFGS-B plus a bounded `nlminb` polish, and
of Deeks' weighted regression. It compares pooled sensitivity and specificity,
their intervals, `mu`, the variance components, `rho`, the mean logit variances,
and Deeks' slope/SE/t/p against the Python package.

```bash
Rscript tests/r_verify.R tests/data/lymph_node_ct.csv ml
Rscript tests/r_verify.R tests/data/lymph_node_ct.csv reml
```

Every quantity must agree to `<= 1e-6`; the script prints a comparison table and
exits non-zero on failure. The Python fits were additionally spot-checked
against `metafor::rma.mv(..., struct = "UN")`, which reproduces `mu`, `tau^2` and
`rho` to at least eight decimal places.

> Note: R's `metafor`/`mada` require a continuity correction only for zero-cell
> studies and a `rho` constraint comparable to the one used here; applying a
> correction to every study changes the likelihood and is not comparable.

## Testing

```bash
pip install -e ".[dev]"
pytest -q
```

The suite contains **462 tests** covering the numerical helpers, parsing and
validation, per-study statistics, ML/REML fits, SROC/AUC, Deeks' test, SVG
determinism and XML validity, reports/JSON, the CLI, and pinned reference
values. Tests that need R are skipped automatically when `Rscript` is not on
`PATH`; the CI R job runs them explicitly.

## Determinism

All figures snap every coordinate to six decimal places and use a fixed
drawing order, so the same input and options always produce byte-identical SVG.
Fits are deterministic: no random seeds, fixed starting grid, fixed polish
schedule.

## Project layout

```
src/clinical_dta/
  data.py        parsing and validation of 2x2 tables
  stats.py       stdlib distribution functions and confidence intervals
  studies.py     per-study sensitivity/specificity/DOR/LR
  bivariate.py   ML/REML bivariate random-effects fit
  sroc.py        SROC curve, AUC, pAUC, confidence/prediction regions
  deeks.py       Deeks' funnel-plot asymmetry test
  analysis.py    end-to-end orchestration and result container
  report.py      text report, PRISMA-DTA paragraph, JSON export
  svg.py         deterministic SVG rendering
  cli.py         command line interface
tests/
  r_verify.R     independent base-R cross-verification
```

## Limitations

- The bivariate model assumes normal random effects on the logit scale and
  estimates a single summary point; it does not adjust for covariates,
  threshold differences beyond the SROC, or study quality.
- Deeks' test has low power with few studies and should be interpreted with the
  funnel plot, not as a definitive publication-bias test.
- The SROC/AUC follow the model-implied curve; when heterogeneity is negligible
  the curve is flat at the pooled sensitivity.

## Citation

If you use this software, please cite it using [`CITATION.cff`](CITATION.cff).
Key references:

- Reitsma JB, Glas AS, Rutjes AWS, Scholten RJPM, Bossuyt PM, Zwinderman AH.
  Bivariate analysis of sensitivity and specificity produces informative summary
  measures in diagnostic reviews. *J Clin Epidemiol.* 2005;58(10):982–990.
- Deeks JJ, Macaskill P, Irwig L. The performance of tests of publication bias
  and other sample size effects in systematic reviews of diagnostic test
  accuracy was assessed. *J Clin Epidemiol.* 2005;58(9):882–893.

## License

MIT — see [LICENSE](LICENSE).

---

## 中文简介

`clinical-dta` 是一个**纯 Python 标准库**实现的诊断试验准确性（DTA）双变量
Meta 分析命令行工具，无需任何运行时依赖，支持 Python 3.10+。

主要功能：

- 拟合 Reitsma (2005) 双变量随机效应模型（ML / REML），输出合并灵敏度、
  特异度、诊断比值比（DOR）、阳性/阴性似然比及 95% 置信区间；
- 逐研究计算灵敏度、特异度、DOR、LR+、LR−，比例使用 Wilson 区间，
  比值使用对数尺度 Wald 区间；
- 对存在零格子的研究自动做 0.5 连续性校正（可用 `--cc` 调整）；
- 绘制 SROC 曲线、计算 AUC 与部分 AUC，并给出 95% 置信区域与预测区域；
- 进行 Deeks 漏斗图不对称检验；
- 输出确定性 SVG（坐标固定 6 位小数，重复运行字节一致）、PRISMA-DTA
  方法学段落和完整 JSON 结果。

安装与使用：

```bash
pip install .
clinical-dta analyze examples/lymph_node_ct.csv --outdir results
```

使用 R 进行独立交叉验证（要求本机安装 R）：

```bash
Rscript tests/r_verify.R tests/data/lymph_node_ct.csv ml
```

所有合并估计、方差分量、相关系数与 Deeks 检验结果均需满足 `<= 1e-6` 的
一致性；脚本通过时输出 `RESULT: PASS`。

本软件仅供科研与教学使用，不构成医学建议，也不用于个体患者诊断。
