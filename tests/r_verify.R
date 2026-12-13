#!/usr/bin/env Rscript
# Independent base-R cross-verification for the clinical-dta bivariate model.
#
# The Python package is fitted separately; this script re-implements the
# Reitsma maximum-likelihood / REML likelihood from first principles, optimises
# it with R's own L-BFGS-B routine, runs Deeks' test with weighted least
# squares, and compares the two sets of estimates to within 1e-6.
#
# Usage:
#   Rscript tests/r_verify.R [study_table.csv] [ml|reml]
#
# The default table is the bundled lymph-node CT dataset.  The script exits
# with status 0 when every comparison passes and 1 otherwise.

args <- commandArgs(trailingOnly = TRUE)

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
root <- if (length(script_arg) > 0) {
  normalizePath(file.path(dirname(sub("^--file=", "", script_arg[1])), ".."))
} else {
  getwd()
}

csv <- if (length(args) >= 1) args[1] else file.path(root, "tests", "data", "lymph_node_ct.csv")
method <- if (length(args) >= 2) tolower(args[2]) else "ml"
if (!method %in% c("ml", "reml")) stop("method must be 'ml' or 'reml'")
if (!file.exists(csv)) stop("cannot read ", csv)

tol <- 1e-6

# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
d <- read.csv(csv, stringsAsFactors = FALSE, check.names = FALSE)
required <- c("studlab", "tp", "fp", "fn", "tn")
missing <- setdiff(required, names(d))
if (length(missing) > 0) stop("missing columns: ", paste(missing, collapse = ", "))

raw <- d
zero <- apply(raw[, c("tp", "fp", "fn", "tn")], 1, function(row) any(row <= 0))
corrected <- raw
for (col in c("tp", "fp", "fn", "tn")) {
  corrected[[col]][zero] <- corrected[[col]][zero] + 0.5
}

y1 <- log(corrected$tp / corrected$fn)
y2 <- log(corrected$tn / corrected$fp)
v1 <- 1 / corrected$tp + 1 / corrected$fn
v2 <- 1 / corrected$tn + 1 / corrected$fp
n <- nrow(corrected)

zmax <- atanh(0.999)
lower <- c(log(1e-4), log(1e-4), -zmax)
upper <- c(log(50), log(50), zmax)

# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
terms_at <- function(par) {
  tau1 <- exp(par[1]); tau2 <- exp(par[2]); rho <- tanh(par[3])
  s11 <- tau1^2; s12 <- rho * tau1 * tau2; s22 <- tau2^2
  d11 <- v1 + s11; d22 <- v2 + s22
  det <- d11 * d22 - s12^2
  w11 <- d22 / det; w12 <- -s12 / det; w22 <- d11 / det
  A11 <- sum(w11); A12 <- sum(w12); A22 <- sum(w22)
  b1 <- sum(w11 * y1 + w12 * y2)
  b2 <- sum(w12 * y1 + w22 * y2)
  detA <- A11 * A22 - A12^2
  ia11 <- A22 / detA; ia12 <- -A12 / detA; ia22 <- A11 / detA
  mu1 <- ia11 * b1 + ia12 * b2
  mu2 <- ia12 * b1 + ia22 * b2
  r1 <- y1 - mu1; r2 <- y2 - mu2
  quad <- sum(w11 * r1^2 + 2 * w12 * r1 * r2 + w22 * r2^2)
  list(
    tau1 = tau1, tau2 = tau2, rho = rho,
    mu = c(mu1, mu2),
    cov = matrix(c(ia11, ia12, ia12, ia22), 2, 2),
    sum_logdet = sum(log(det)),
    log_det_a = log(detA),
    quad = quad
  )
}

negll <- function(par) {
  if (any(!is.finite(par))) return(1e300)
  if (par[1] < lower[1] || par[1] > upper[1] ||
      par[2] < lower[2] || par[2] > upper[2] ||
      abs(par[3]) > zmax) {
    return(1e300)
  }
  t <- tryCatch(terms_at(par), error = function(e) NULL)
  if (is.null(t) || !is.finite(t$sum_logdet) || !is.finite(t$quad)) return(1e300)
  if (method == "reml") {
    0.5 * (t$sum_logdet + t$log_det_a + t$quad + (2 * n - 2) * log(2 * pi))
  } else {
    0.5 * (t$sum_logdet + t$quad) + n * log(2 * pi)
  }
}

fixed_effect <- function() {
  w1 <- 1 / v1; w2 <- 1 / v2
  mu1 <- sum(w1 * y1) / sum(w1)
  mu2 <- sum(w2 * y2) / sum(w2)
  quad <- sum(w1 * (y1 - mu1)^2) + sum(w2 * (y2 - mu2)^2)
  sum_logdet <- sum(log(v1 * v2))
  cov <- matrix(c(1 / sum(w1), 0, 0, 1 / sum(w2)), 2, 2)
  if (method == "reml") {
    value <- 0.5 * (sum_logdet + log(sum(w1) * sum(w2)) + quad + (2 * n - 2) * log(2 * pi))
  } else {
    value <- 0.5 * (sum_logdet + quad) + n * log(2 * pi)
  }
  list(tau1 = 0, tau2 = 0, rho = 0, mu = c(mu1, mu2), cov = cov, negll = value)
}

# Multi-start L-BFGS-B over a deterministic grid.
best <- NULL
for (t1 in c(0.1, 0.5, 1.0, 2.0)) {
  for (t2 in c(0.1, 0.5, 1.0, 2.0)) {
    for (r0 in c(-0.9, -0.3, 0.0, 0.3, 0.9)) {
      start <- c(log(t1), log(t2), atanh(r0))
      opt <- optim(start, negll, method = "L-BFGS-B",
                   lower = lower, upper = upper,
                   control = list(factr = 1e-14, maxit = 5000))
      if (is.null(best) || opt$value < best$value) best <- opt
    }
  }
}

fit <- terms_at(best$par)
fit$negll <- best$value

# Deterministic polish from the L-BFGS-B solution (mirrors the tighter
# tolerance of the Python optimiser and removes residual optimiser drift).
polished <- tryCatch(
  nlminb(best$par, negll, lower = lower, upper = upper,
         control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000)),
  error = function(e) NULL
)
if (!is.null(polished) && is.finite(polished$objective) && polished$objective <= fit$negll) {
  fit <- terms_at(polished$par)
  fit$negll <- polished$objective
}

# Numerically zero between-study variance: the SROC slope and rho are not
# identified, so report the fixed-effect limit (mirrors the Python package).
if (fit$tau1 <= 1e-3 && fit$tau2 <= 1e-3) {
  fit <- fixed_effect()
}

r_sens <- 1 / (1 + exp(-fit$mu[1]))
r_spec <- 1 / (1 + exp(-fit$mu[2]))
z <- qnorm(0.975)
se1 <- sqrt(fit$cov[1, 1])
se2 <- sqrt(fit$cov[2, 2])
r_sens_lo <- 1 / (1 + exp(-(fit$mu[1] - z * se1)))
r_sens_hi <- 1 / (1 + exp(-(fit$mu[1] + z * se1)))
r_spec_lo <- 1 / (1 + exp(-(fit$mu[2] - z * se2)))
r_spec_hi <- 1 / (1 + exp(-(fit$mu[2] + z * se2)))

# ---------------------------------------------------------------------------
# Deeks' test (weighted least squares of ln DOR on 1/sqrt(ESS))
# ---------------------------------------------------------------------------
n1 <- raw$tp + raw$fn
n2 <- raw$fp + raw$tn
ess <- 4 * n1 * n2 / (n1 + n2)
dor <- (corrected$tp * corrected$tn) / (corrected$fp * corrected$fn)
x <- 1 / sqrt(ess)
y <- log(dor)
w <- ess

sw <- sum(w); swx <- sum(w * x); swy <- sum(w * y)
swxx <- sum(w * x * x); swxy <- sum(w * x * y)
denom <- sw * swxx - swx * swx
b_slope <- (sw * swxy - swx * swy) / denom
b_intercept <- (swxx * swy - swx * swxy) / denom

resid <- y - (b_intercept + b_slope * x)
sse <- sum(w * resid^2)
df <- n - 2
s2 <- sse / df
se_slope <- sqrt(s2 * sw / denom)
t_stat <- b_slope / se_slope
p_val <- 2 * pt(-abs(t_stat), df)

# ---------------------------------------------------------------------------
# Compare with Python
# ---------------------------------------------------------------------------
python <- Sys.getenv("PYTHON", unset = "python3")
helper <- file.path(root, "tests", "_py_estimates.py")
py_out <- system2(
  python,
  args = c(shQuote(helper), shQuote(normalizePath(csv)), method),
  stdout = TRUE,
  stderr = TRUE,
  env = paste0("PYTHONPATH=", shQuote(file.path(root, "src")))
)
status <- attr(py_out, "status")
if (!is.null(status) && status != 0) {
  cat(paste(py_out, collapse = "\n"), "\n")
  stop("python helper failed with status ", status)
}

parse_block <- function(lines) {
  lines <- grep("^[A-Za-z0-9_]+=", lines, value = TRUE)
  keys <- sub("=.*$", "", lines)
  vals <- as.numeric(sub("^[^=]*=", "", lines))
  setNames(vals, keys)
}
py <- parse_block(py_out)
if (length(py) == 0) stop("could not parse Python output")

r_values <- c(
  n = n,
  sens = r_sens, sens_lo = r_sens_lo, sens_hi = r_sens_hi,
  spec = r_spec, spec_lo = r_spec_lo, spec_hi = r_spec_hi,
  mu1 = fit$mu[1], mu2 = fit$mu[2],
  tau2_1 = fit$tau1^2, tau2_2 = fit$tau2^2,
  rho = fit$rho,
  mean_v1 = mean(v1), mean_v2 = mean(v2),
  deeks_slope = b_slope, deeks_se = se_slope,
  deeks_t = t_stat, deeks_p = p_val
)

cat(sprintf("clinical-dta R cross-verification (%s, %s)\n", basename(csv), toupper(method)))
cat(sprintf("%-12s %18s %18s %12s\n", "quantity", "R", "Python", "abs.diff"))
ok <- TRUE
max_diff <- 0
for (key in names(r_values)) {
  if (!key %in% names(py)) {
    cat(sprintf("%-12s %18.8f %18s %12s\n", key, r_values[[key]], "MISSING", "NA"))
    ok <- FALSE
    next
  }
  diff <- abs(r_values[[key]] - py[[key]])
  max_diff <- max(max_diff, diff)
  flagged <- diff > tol
  cat(sprintf("%-12s %18.8f %18.8f %12.2e%s\n",
              key, r_values[[key]], py[[key]], diff, if (flagged) "  FAIL" else ""))
  if (flagged) ok <- FALSE
}

cat(sprintf("maximum absolute difference = %.3e (tolerance %.0e)\n", max_diff, tol))
if (ok) {
  cat("RESULT: PASS\n")
  quit(status = 0)
} else {
  cat("RESULT: FAIL\n")
  quit(status = 1)
}
