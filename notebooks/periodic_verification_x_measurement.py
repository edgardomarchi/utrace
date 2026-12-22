# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#       display_name: Python 3
#       language: python
#       name: python3
# ---

# %% [markdown]

# # Periodic Verification under measurment degradation in $X$ ($\tilde{X}_t = h_t(X)$)
#
# In real-world deployments (such as IoT sensing, radar, or automated diagnostic), a machine
# learning model $g(\tilde{X}_t)$ is commissioned and calibrated under clean baseline conditions.
# Over time, however, physical sensors degrade due to environmental wear, electrical noise, 
# or low-resolution quantization. 
#
# Even though the true underlying data-generating process $(X, Y)$ remains completely stationary,
# the corrupted covariates $\tilde{X}_t = h_t(X)$ fed into the deployed model cause prediction errors
# and loss of valid uncertainty coverage. **Periodic verification** allows us to monitor these changes 
# and detect when deployed uncertainty bounds are violated, often using unlabelled of partially labelled 
# incoming streams.
#

# As sensor degradation severity ($\sigma_x$ for additive noise or $\Delta_x$ for quantization) increases:
#
# 1. **Point-Error Inflation:** model's predictions $\hat{y}_t = g(\tilde{X}_t)$ deviate from the true
#       relationship due to non-linear propagation of input error.
#
# 2. **Covarage Collapse:** empirical coverage of frozen prediction intervals falls below the nominal 
#       target level $1-\alpha_0$ and below commissioned performace.
#
# 3. **Early-Warnings Alarms:** Label-free checks and formal tests detect degradation, while U-TraCE 
#       certifies a finite sample $(1-\delta)$ risk upper bound $U_{\delta}$ aand decomposes structural vs. 
#       statistical margins.
# 
# 
# 
# %% [markdown]

# ## Parameters and Imports

# %%

import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import beta, binomtest, fisher_exact, mannwhitneyu

import utrace
from utrace import UncertaintyQuantifier

# `regression_data` lives in scripts/ (example data generation, not part of the installed package).
_cwd = Path.cwd().resolve()
sys.path.insert(0, str(next(q for q in [_cwd, *_cwd.parents] if (q / "scripts" / "regression_data").is_dir()) / "scripts"))
from regression_data import (  # noqa: E402
    regression_function,
    regression_model,
)

FloatArray = NDArray[np.floating]

T_START = time.time()

# UTRACE_REG_QUICK = 1 (default) -> fast run (L=3); UTRACE_REG_QUICK = 0 -> full Monte Carlo run (L = 30)
QUICK = os.environ.get("UTRACE_REG_QUICK", "1") != "0"
MODE = "quick" if QUICK else "full"
SEED = 20261118

N_CAL = 1000            # commissioning calibration size
N_TUNE = 1000           # commissioning tuning size
N_EVAL = 2000           # labelled evaluation size at commissioning and each level
N_UNLABELED = 5000      # unlabelled batch per level for label-free diagnostics
N_VAL = 20000           # large validation set standing in for population reference (MAE_E, RMSE_E)

L = 3 if QUICK else 30
N_NULL = 200 if QUICK else 1000

DELTA = 0.05
TARGET_RATIO = 1.0
EPS_FACTOR = 0.3
X_MIN, X_MAX = -3.0, 3.0
N_PLOT = 500

DEGRADATION = "x_noise"
REF_DEGRADATION = "x_quantization"
LEVELS = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]       # input noise std sigma_x; 0.0 = clean sensor
REF_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0, 1.5]    # quantization step Delta_x; 0.0 = continuous

PARAMS = {
    "QUICK": QUICK, "MODE": MODE, "SEED": SEED, "N_CAL": N_CAL, "N_TUNE": N_TUNE, 
    "N_EVAL": N_EVAL, "N_UNLABELED": N_UNLABELED, "N_VAL": N_VAL, "L": L, "N_NULL": N_NULL,
    "DELTA": DELTA, "TARGET_RATIO": TARGET_RATIO, "EPS_FACTOR": EPS_FACTOR, "DEGRADATION": DEGRADATION, 
    "REF_DEGRADATION": REF_DEGRADATION, "LEVELS": LEVELS, "REF_LEVELS": REF_LEVELS,
}
print(PARAMS)

# %% [markdown]
# ## Output path, reproducibility & plotting style

# %%

def _find_repo_root() -> Path:
    p = Path.cwd().resolve()
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "src" / "utrace").exists():
            return q
    return p

REPO = _find_repo_root()
BUILD = REPO  / "notebooks" / "_build" if (REPO / "notebooks").exists() else REPO / "_build"
FIG = BUILD / "figures" / f"periodic_verification_regression_{MODE}"
RESULTS_PATH = BUILD / f"periodic_verification_regression_results_{MODE}.json"
for d_ in (FIG,):
    d_.mkdir(parents=True, exist_ok=True)

def _git(*args) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()
    except Exception:
        return ""

COMMIT = _git("rev-parse", "HEAD")
DIRTY = bool(_git("status", "--porcelain", "--", "src"))
print(
    "commit", COMMIT or "n/a", "(src dirty)" if DIRTY else "",
    "| python", sys.version.split()[0],
    "| numpy", np.__version__,
    "| utrace", getattr(utrace, "__version__", "unknown"), 
)


plt.rcParams.update({
    "figure.figsize": (12.8, 7.2),
    "figure.dpi": 80,
    "font.size": 15,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2.5,
    "lines.markersize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COL = {
    "U": "#2a78d6",
    "U_delta": "#eb6834",
    "U_emp": "#e34948",
    "U_E": "#222222",
    "binom": "#1baf7a",
    "recal": "#e87ba4",
    "struct": "#eda100",
    "stat": "#eb6834",
    "ref": "#7f7f7f",
    "alarm1": "#eda100",
    "alarm2": "#008300",
}

def save(fig, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.show()


def cp_upper(k: int, n: int, d: float = DELTA) -> float:
    """One-sided (1-d) Clopper-Pearson upper bound on a binomial proportion."""
    return float(beta.ppf(1 - d, k + 1, n - k)) if k < n else 1.0


def cp_lower(k: int, n: int, d: float = DELTA) -> float:
    """One-sided (1-d) Clopper-Pearson lower bound on a binomial proportion."""
    return float(beta.ppf(d, k, n - k + 1)) if k > 0 else 0.0


def band(x):
    """Mean and 5th-95th percentile over repetitions."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(arr)), float(np.percentile(arr, 5)), float(np.percentile(arr, 95))

# %% [markdown]
# ## 1. Data-generation process and degradations

# Let the true latent state be $X\sim\mathcal{U}(-3, 3)$ with non-linear regression function:
# $$ Y = f(X) + w_0, \quad f(X) = \sin(X) + 0.5X^2 - 0.1X,\quad w_0\sim \mathcal{N}(0, \sigma_w^2)$$
#
# Sensor degradation aps the clean latent covariate $X$ to an observed covariate $\tilde{X}_t:$
# - **Additive Sensor Noise (`x_noise`):**
#   $$\tilde{X}_t = X + \sigma_x\eta, \quad \sim \mathcal{N}(0, 1).$$
# - **Sensor Quantization (`x_quantization`):**
#   $$\tilde{X}_t = \Delta_x \cdot \text{round}\left(\frac{X}{\Delta_x}\right).$$
# %%
def make_seed(*keys):
    seed_sequence = np.random.SeedSequence([SEED, *map(int, keys)])
    return seed_sequence

def corrupt_covariates(X_clean: FloatArray, rng: np.random.Generator, deg_type: str, level: float) -> FloatArray:
    """Apply sensor degradation X_tilde = h_t(X) while leaving true Y unchanged."""
    if np.isclose(level, 0.0):
        return X_clean.copy()
    if deg_type == "x_noise":
        return X_clean + float(level) * rng.standard_normal(X_clean.shape)
    if deg_type == "x_quantization":
        step = float(level)
        return step * np.round(X_clean / step)
    raise ValueError(f"Unknown X degradation type '{deg_type}'.")


def make_sample(n: int, seed, deg_type: str = DEGRADATION, level: float = 0.0) -> dict:
    """Generate clean latent (X, Y), observe corrupted X_tilde, and predict y_hat = g(X_tilde)."""
    rng = np.random.default_rng(seed)
    X_clean = rng.uniform(X_MIN, X_MAX, size=(n, 1))
    y_true = np.asarray(regression_function(X_clean)).reshape(-1)
    noise_std = 0.2 + 0.3 * np.abs(X_clean[:, 0])
    y_noise = y_true + noise_std * rng.standard_normal(n)

    X_obs = corrupt_covariates(X_clean, rng, deg_type=deg_type, level=level)
    y_hat = np.asarray(regression_model(X_obs)).reshape(-1)
    return {
        "x": np.asarray(X_obs[:, 0]).reshape(-1),
        "x_clean": np.asarray(X_clean[:, 0]).reshape(-1),
        "y": np.asarray(y_noise).reshape(-1),
        "y_true": y_true,
        "y_hat": y_hat,
    }

# %% [markdown]
# ## 2. Metrics, Interval Extraction and Exact Decomposition
#
# Classical ML verification relies on:
#
# - **Point prediction metrics:** `MAE`, and `RMSE` (both on the `N_EVAL` check set and on the
#           `N_VAL` validation reference `MAE_E`, `RMSE_E`).
# - **Interval metrics:** empirical `miscoverage` (1-\hat{p}), mean prediction interval width `MPIW`, and 
#       `Interval Score` (Gneiting-Raftery: Strictly proper Scoring rules, prediction, and estimation.)
# 
# Each has limitations under sensor degradation and exchangeability breakdown:
# - **Frozen `MPIW`** stays constant at its commissioning width and cannot see coverage collapse.
# - ** `MAE` / `RMSE` / `IntervalScore`** measure error or score-penalty magnitude in data/score units,
#       not a confidence-certified probability of risk in $[0, 1]$.
# - ** Noive miscoverage ($1-\hat{p}$)** is a point estimate on finite samples without explicit $(1-\delta)$
#       finite-sample uncertainty protection.
#
#
# For a given error tolerance $\tau >0$ and failutre confidence $\delta\in(0,1)$, U-TraCE evaluates
# reliability via finite sample bounds. For any evaluation sample we compute:
#  
# - **Miscoverage and Clopper-Pearson bounds:** empirical miscoverage `err_eval = 1 -coverage` and
#           its one-side `(1-delta)` Cloper-Pearson upper/lower bounds (`miscov_binom_upper`,
#           `miscov_binom_lower`).
# - **Exact decomposition of $U_{\delta} - \text{miscov}_{\text{eval}}$** isolates structural shift
#       from statistical estimation noise:
#
#      $$U_delta - \text{miscov}_{\text{eval}} = \underbrace{(U_{\text{empirical}} - \text{miscov}_{\text{eval}})}_{\text{Structural Mismatch}} + \underbrace{(U_delta - U_{\text{empirical}})}_{\text{Statistical Margin}}$$
#
#   where the statistical margin itself splits into a precise Clooper-Pearson binomial coverage bounds 
#   and error-rate components:
#
#   $$\text{Statistical Margin} = \text{EC} \cdot (\text{coverage} - \text{coverage}_{\text{lower}}) + \text{coverage}_{\text{lower}} \cdot (\text{EC} - \text{EC}_{\text{lower}})$$


# %%


def regression_metrics(y_hat: np.ndarray, y: np.ndarray) -> dict:
    """Calculate point prediction MAE and RMSE."""
    residuals = np.asarray(y_hat).reshape(-1) - np.asarray(y).reshape(-1)
    return {
        "MAE": float(np.mean(np.abs(residuals))),
        "RMSE": float(np.sqrt(np.mean(residuals ** 2))),
    }


def interval_metrics(lower: np.ndarray, upper: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    """Evaluate prediction interval coverage, width (MPIW), and proper IntervalScore."""
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if not (lower.shape == upper.shape == y.shape):
            raise ValueError("lower, upper, and y must have the same shape.")
    
    width = upper - lower
    covered = (y >= lower) & (y <= upper)
    score = (
        width
        + (2.0 / alpha) * (lower - y) * (y < lower)
        + (2.0 / alpha) * (y - upper) * (y > upper)
    )
    return {
        "Coverage": float(np.mean(covered)),
        "MPIW": float(np.mean(width)),
        "IntervalScore": float(np.mean(score)),
        "N": int(len(y)),
        "N_covered": int(np.sum(covered)),
    }


def extract_interval(prediction):
    """Convert U-TraCE prediction output into 1D lower and upper bound arrays."""

    if isinstance(prediction, tuple) and len(prediction) == 2:
        lower, upper = prediction
        return np.asarray(lower).reshape(-1), np.asarray(upper).reshape(-1)
    pred = np.asarray(prediction)
    if pred.ndim == 2:
        if pred.shape[1] == 2:
            return pred[:, 0], pred[:, 1]
        if pred.shape[0] == 2:
            return pred[0], pred[1]
    raise ValueError(f"Unable to interpret prediction intervals; received shape={pred.shape}.")


def decompose_regression(res: dict) -> dict:
    """Exact split of U_delta - miscov_Eval into structural and statistical margins."""
    cov = res["coverage"]
    cov_lo = res["coverage_lower"]
    ec = res["EC"]
    ec_lo = res["EC_lower"]
    u_emp = res["U_empirical"]
    u_del = res["U_delta"]
    miscov = 1.0 - cov
    structural = float(u_emp - miscov)
    cov_term = float(ec * (cov - cov_lo))
    ec_term = float(cov_lo * (ec - ec_lo))
    stat_res = float((u_del - u_emp) - (cov_term + ec_term))
    assert abs(stat_res) < 1e-12, f"Decomposition residual too large: {stat_res}"
    return {
        "miscov_eval": float(miscov), "dec_structural": structural, "dec_coverage": cov_term,
        "dec_EC": ec_term, "res_statistical": stat_res,
    }


def evaluate_uq(uq: UncertaintyQuantifier, data: dict, alpha: float, eps: float, delta: float = DELTA) -> dict:
    """Evaluate point predictions, intervals, U-TraCE bounds and exact decomposition."""
    y_hat, y = data["y_hat"], data["y"]

    point = regression_metrics(y_hat, y)
    lower, upper = extract_interval(uq.predict(y_hat))
    interval = interval_metrics(lower, upper, y, alpha)
    
    evaluation = uq.uncertainty_at(y_hat, y, alpha, tol=eps, delta=delta)
    results = {**point, **interval}

    # Extract available attributes.
    attribute_names = [
        "U", "U_empirical", "U_delta", "EC", "coverage",
        "coverage_lower", "EC_lower", "n_covered", "n_valid", "n_succ",
    ]
    for name in attribute_names:
        if hasattr(evaluation, name):
            value = getattr(evaluation, name)
            if value is not None:
                try:
                    results[name] = float(value)
                except (TypeError, ValueError):
                    results[name] = value
    results.update(decompose_regression(results))
    return results


def label_free_diagnostics(uq: UncertaintyQuantifier, data: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    """Compute label-free diagnostic on an unlabelled batch (intervals+prediction/covariate stats). """
    lower, upper = extract_interval(uq.predict(data["y_hat"]))
    widths = upper - lower
    x_obs = np.asarray(data["x"]).reshape(-1)
    y_hat = np.asarray(data["y_hat"]).reshape(-1)
    return {
        "n": int(len(widths)), "mpiw_unlab": float(np.mean(widths)),
        "yhat_std_unlab": float(np.std(y_hat)),
        "x_mean_unlab": float(np.mean(x_obs)),
        "x_std_unlab": float(np.std(x_obs)),
        "width_q90_unlab": float(np.quantile(widths, 0.90))
    }, x_obs, y_hat

# %% [markdown]

## 3. Commissioning, periodic frozen verification and recaibration benchmark.
#
#   At **comissioning** ($t=0$), the sensor is clean ($\tilde{X}_0=X$), and we calibrate a split conformal
#       prediction interval with `UncertaintyQuantifier(N = N_CAL, score = "abs_error")`,
#
#           $$C_{\alpha_0}(\tilde{x}) = \big[g(\tilde{x})-q_{1-\alpha_0},\; g(\tilde{x})+q_{1-\alpha_0}\big], \qquad \text{MPIW} = 2q_{1-\alpha_0}.$$
#
#       where $\alpha_0$ is tuned on an independent tuning set with tolerance $\tau$.
#
#   During **periodic verification** ($t>0$), the latent relationship $(X, Y)$ does **not**change, but the
#   sensor degradation corrupts the observed covariate $\tilde{X}_t = h_t(X)$ fed into $g(\cdot)$.
#   
#   1. **Additive input sensor noise (`DEGRADATION` = "x_noise"):**
#
#           $$\tilde{X}_t = X + \sigma_x\eta, \qquad \sim\mathcal{N}(0, 1), \quad\eta\perp(X,\tau)$$
#
#        Expanding $g(X+\sigma_x\eta)$ around $X$ via a second-order Taylor series reveals how input noise
#        propagates into the prediction residual $R_t = Y-g(\tilde{X}_t)$,
#
#        $$ R_t = \underbrace{Y - g(X)}_{R_0 \text{(baseline residual)}} - \underbrace{g'(X)\sigma_x\eta}_{\text{first-order variance inflation}} 
#           - \underbrace{\frac{1}{2}g''(X)\sigma_x^2\eta^2}_{\text{nonlinear attenuation bias}} + \mathcal{O}(\sigma_x^3).$$
#
#       Because $f(x) = \sin(X) + 0.5x^2 -0.1x$ is nonlinear with steep slope at $|x|\approx 3$,
#       input noise induces attenuation/curvature error $g(\tilde{X}_t) - f(X)$ proportional to
#       $g'(X)\sigma_x\eta + \frac{1}{2}g''(X)\sigma_x^2\eta^2$, while simultaneously inflating the
#       observed spread $\text{std}(\tilde{X}_t) = \sqrt{\text{Var}(X) + \sigma_x^2}$.

#       Because $f'(x) = \cos(x) + x - 0.1$ reaches $|f'(\pm 3)|\approx 4.0$, even moderate sensor noise $\sigma_x$ is
#       amplified up to $4\times$ in response space, inflating conditional residual variance to 
#       $\text{Var}(R_t\mid X)\approx \sigma_y(X)^2 + [g'(X)]^2\sigma_X^2$
#       and shifting the conditional mean by $-\frac{1}{2}g''(X)\sigma_x^2$.

#
#   2. **Sensor quantization / ADC resolution loss (`REF_DEGRADATION = "x_quantification"`):**
#
#       $$\tilde{X}_t = \Delta_x\cdot \text{round}(X/\Delta_x).$$
#
#       Rounding with step size $Delta_x$ induces bounded input error $e_q = \tilde{X}_t - X \in [-\Delta_x/2, \Delta_x/2]$
#       (variance $\Delta_x^2/12$ on smooth regions), producing deterministic stair-step prediction errors $\approx -g'(X)e_q$
#       and collapsing the continuous support of $\tilde{X}_t$ onto a finite grid.

#       
#
#   **Labelled coverage and miscoverage test:** Let
#
#       $$ K_t = \sum_{i=1}^{n_{eval}}\mathbf{1}\{Y_{y,i}\in[\hat{L}_{t,i}, \hat{U}_{t,i}]\}$$
#       be covered observations and 
#       $$ M_t = n_{eval}-K_t$$
#       be misses on a verification batch of size $n_{\text{eval}}$, with $(K_0, N_0-K_0)$ as the commissioning evaluation
#       counts on size $N_0$.
#
#       **One-sided binomial test vs nominal $1-\alpha_0$ (`L1`):** Tests
#           $$ H_1:p_t\ge 1-\alpha_0,\; H_1: p_t<1-\alpha_0. $$
#
#           with $K_t\sim\mathcal{B}(n_{eval}, p_t)$, rejecting at $p_{L1}<0.05$.
#
#       **One-sided Fisher exact test vs commissioning (`L1b`):** Evaluates the 2\times 2 table of covered vs uncovered counts
#           for the current batch (K_t, M_t) against the commissioning evaluation battch $(K_0, N_0-K_0)$ under the
#           hypergeometric null, flagging significant coverage drop relative to actual commissioned behavior when
#           $p_{L1b}<0.05$.
#
#       **Clopper-Pearson (1-\delta) bounds (`L2` and `L2_formal`):** The exact one-sided (1-\delta) Clopper-Pearson upper and lower bounds on
#               miscoverage $\pi_t = 1-p_t$ use beta quantiles:
#               $$\pi_t^{upper} = F^{-1}_{Beta(M_t+1, n_eval-M_t)}(1-\delta), \qquad \pi_t^{lower} = F^{-1}_{Beta(M_t, n_Eval-M_t-M_t+1)}(\delta).$$
# 
#           $L2$ flags $\pi_t^{upper} > \pi_0^{upper}$, while $L2\_formal$ requieres $\pi_t^{lower}>\pi_0^{upper}$ so an alarm only
#             fires when even the lower confidence bound of corrent miscoverage exceeds the commissioned upper bound.  
#       
#   ** Unlabelled prediction/sensor shift checks (on $\hat{Y}_t = g(\tilde{X}_t)$):
#       * Mann-Whitney U test (`A1`) on $|\hat{Y}_t|$ ($A1$): Two-sided rank test comparing $|\hat{Y}_t|$ against commissioning $\hat{Y}_0$
#           at $\alpha = 0.05$ to detect shifts in prediction magnitude withput labels.
#
#       * Relative spread shift (`A2`) triggers when $\vert{}\text{std}(\hat{Y}_t) - \text{std}(\hat{Y}_0)\vert{} / \max(\text{std}(\hat{Y}_0), 10^{-8}) > 0.10$.
#       
#       * Direct sensor quantification check (`A3_x_quant`) flags when the unique value ratio of $\tilde{X}_t$ falls below $0.5$,
#           catching ADC discretization directly on the observed covariates.
#
#

# %%

def commission(rep: int, deg_type: str = DEGRADATION) -> dict:
    """Commission the regression uncertainty quantifier on clean caseline data."""

    cal_data = make_sample(N_CAL, make_seed(rep, 1), deg_type = deg_type, level = 0.0)
    tune_data = make_sample(N_TUNE, make_seed(rep, 2), deg_type = deg_type, level = 0.0)
    eval_data = make_sample(N_EVAL, make_seed(rep, 3), deg_type = deg_type, level = 0.0)
    unl_data = make_sample(N_UNLABELED, make_seed(rep, 4), deg_type=deg_type, level = 0.0)
    val_data = make_sample(N_VAL, make_seed(rep, 5), deg_type = deg_type, level = 0.0)

    eps = float(EPS_FACTOR * np.std(cal_data["y"]))
    uq = UncertaintyQuantifier(N=N_CAL, score="abs_error")
    uq.calibrate(cal_data["y_hat"], cal_data["y"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alpha0 = float(uq.tune_alpha(tune_data["y_hat"], tune_data["y"], eps=eps, 
                                     target_ratio = TARGET_RATIO, max_iters = 100))

    uq.alpha = alpha0
    ev_res = evaluate_uq(uq, eval_data, alpha = alpha0, eps = eps, delta = DELTA)
    val_pt = regression_metrics(val_data["y_hat"], val_data["y"])
    lf_res, x_obs, y_hat = label_free_diagnostics(uq, unl_data)
    
    n_miss = int(ev_res["N"] - ev_res["N_covered"])
    status = getattr(getattr(uq, "search_status_", None), "value", "ok")

    return {
        "rep": rep, "uq": uq, "alpha0": alpha0, "eps": eps,
        "status": status, "n_warnings": len(caught), "eval": ev_res, 
        "MAE_E": val_pt["MAE"], "RMSE_E": val_pt["RMSE"],
        "miscov_binom_upper": cp_upper(n_miss, ev_res["N"]),
        "miscov_binom_lower": cp_lower(n_miss, ev_res["N"]),
        "label_free": lf_res, "_x_unlab": x_obs, "_yhat_unlab": y_hat,
        "_abs_yhat": np.abs(y_hat)
    }


def verify_frozen(comm: dict, deg_type: str, deg_id: int, level_idx: int, level: float) -> dict:
    """Evaluate the frozen commissioning instrument at a given noise multiplier."""
    uq, alpha0, eps = comm["uq"], comm["alpha0"], comm["eps"]
    
    eval_data = make_sample(N_EVAL, make_seed(comm["rep"], 10 + deg_id, level_idx, 1), deg_type, level)
    unl_data = make_sample(N_UNLABELED, make_seed(comm["rep"], 10 + deg_id, level_idx, 2), deg_type, level)
    val_data = make_sample(N_VAL, make_seed(comm["rep"], 10 + deg_id, level_idx, 3), deg_type, level)

    ev_res = evaluate_uq(uq, eval_data, alpha=alpha0, eps=eps, delta=DELTA)
    val_pt = regression_metrics(val_data["y_hat"], val_data["y"])
    lf_res, x_obs, y_hat = label_free_diagnostics(uq, unl_data)

    n_cov, n_tot = int(ev_res["N_covered"]), int(ev_res["N"])
    n_miss = n_tot - n_cov
    c_cov, c_tot = int(comm["eval"]["N_covered"]), int(comm["eval"]["N"])

    p_L1 = float(binomtest(n_cov, n_tot, 1.0 - alpha0, alternative="less").pvalue)
    p_L1b = float(fisher_exact([[n_cov, n_miss], [c_cov, c_tot - c_cov]], alternative="less").pvalue)
    miscov_bu = cp_upper(n_miss, n_tot)
    miscov_bl = cp_lower(n_miss, n_tot)

    
    
    # Label-free checks on observed X_tilde:
    # A1: >5% relative shift in observed X_tilde std (detects additive input noise inflation)
    rel_x_std = abs(lf_res["x_std_unlab"] - comm["label_free"]["x_std_unlab"]) / max(comm["label_free"]["x_std_unlab"], 1e-8)
    # A2: drop in unique value ratio (detects sensor quantization / discretization)
    unique_x_ratio = len(np.unique(np.round(x_obs, 6))) / len(x_obs)
    
    abs_yhat = np.abs(y_hat)
    # Label-free shift diagnoistic (detecting covariate/prediction shift without labels):
    # A1: two-sided Mann-Whitney U test on |y_hat| distribution vs commissioning unlabelled batch
    p_A1 = float(mannwhitneyu(abs_yhat, comm["_abs_yhat"], alternative="two-sided").pvalue)
    # A2: >10% relative shift in unlabelled prediction std compared with commissioning
    rel_yhat_shift = abs(lf_res["yhat_std_unlab"] - comm["label_free"]["yhat_std_unlab"]) / max(
        comm["label_free"]["yhat_std_unlab"], 1e-8
    )
    alarms = {
        "A1": p_A1 < 0.05, #rel_x_std > 0.05,
        "A2": rel_yhat_shift > 0.10, 
        "A3_x_quant": unique_x_ratio < 0.50,
        "L1": p_L1 < 0.05,
        "L1b": p_L1b < 0.05,
        "L2": miscov_bu > comm["miscov_binom_upper"],
        "L2_formal": miscov_bl > comm["miscov_binom_upper"],
    }

    return {
        "level": float(level), "deg_type": deg_type, "alpha0": alpha0, "eps": eps,
        **ev_res, "MAE_E": val_pt["MAE"], "RMSE_E": val_pt["RMSE"],
        "miscov_binom_upper": miscov_bu, "miscov_binom_lower": miscov_bl,
        "p_L1": p_L1, "p_L1b": p_L1b, #"rel_x_std": float(rel_x_std), 
        "unique_x_ratio": float(unique_x_ratio),
        "p_A1": p_A1,
        "rel_yhat_shift": float(rel_yhat_shift),
        "label_free": lf_res, "alarm": alarms,
    }


def verify_recalibrated(rep: int, deg_type: str, deg_id: int, level_idx: int, level: float) -> dict:
    """Recalibrate and retune under shifted noise level as an adaptation benchmark."""
    cal_data = make_sample(N_CAL, make_seed(rep, 30 + deg_id, level_idx, 1), deg_type, level)
    tune_data = make_sample(N_TUNE, make_seed(rep, 30 + deg_id, level_idx, 2), deg_type, level)
    eval_data = make_sample(N_EVAL, make_seed(rep, 30 + deg_id, level_idx, 3), deg_type, level)

    eps = float(EPS_FACTOR * np.std(cal_data["y"]))
    uq = UncertaintyQuantifier(N=N_CAL, score="abs_error")
    uq.calibrate(cal_data["y_hat"], cal_data["y"])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        alpha_star = float(uq.tune_alpha(tune_data["y_hat"], tune_data["y"], eps=eps, target_ratio=TARGET_RATIO, max_iters=100))

    uq.alpha = alpha_star
    ev_res = evaluate_uq(uq, eval_data, alpha=alpha_star, eps=eps, delta=DELTA)
    return {"level": float(level), "deg_type": deg_type, "alpha": alpha_star, "eps": eps, **ev_res}


## %% [markdown]
# ## 4. Run Monte Carlo experiments and Null False-Alarm Calibration.

t0 = time.time()
COMM = {
    DEGRADATION: [commission(r, DEGRADATION) for r in range(L)],
    REF_DEGRADATION: [commission(r, REF_DEGRADATION) for r in range(L)],
}
FROZEN = {
    DEGRADATION: [[verify_frozen(c, DEGRADATION, 0, li, lv) for li, lv in enumerate(LEVELS)] for c in COMM[DEGRADATION]],
    REF_DEGRADATION: [[verify_frozen(c, REF_DEGRADATION, 1, li, lv) for li, lv in enumerate(REF_LEVELS)] for c in COMM[REF_DEGRADATION]],
}

T_FROZEN = time.time() - t0

t0 = time.time()

RECAL = {
    DEGRADATION: [[verify_recalibrated(r, DEGRADATION, 0, li, lv) for li, lv in enumerate(LEVELS)] for r in range(L)],
    REF_DEGRADATION: [[verify_recalibrated(r, REF_DEGRADATION, 1, li, lv) for li, lv in enumerate(REF_LEVELS)] for r in range(L)],
}

T_RECAL = time.time() - t0

DEGRADATION = "x_noise"
REF_DEGRADATION = "x_quantization"

print(f"Completed {L} repetitions in {T_FROZEN + T_RECAL:.1f}s (frozen: {T_FROZEN:.1f}s, recalibrated: {T_RECAL:.1f}s)")
print("x noise commissioned alpha0:", np.round([c["alpha0"] for c in COMM[DEGRADATION]], 4))
print("x quantization commissioned alpha0:  ", np.round([c["alpha0"] for c in COMM[REF_DEGRADATION]], 4))

# Null false-alarm calibratioin across N_NULL clean draws (level s = 1.0)

t0 = time.time()
NULL_ALARMS = []
for rep in range(N_NULL):
    c_null = COMM[DEGRADATION][rep] if rep < L else commission(rep, DEGRADATION)
    rec_null = verify_frozen(c_null, DEGRADATION, 0, 0, LEVELS[0])
    if rep < L:
        assert rec_null["alarm"] == FROZEN[DEGRADATION][rep][0]["alarm"]

    NULL_ALARMS.append(rec_null["alarm"])

    #NULL_ALARMS.append(verify_frozen(c_null, DEGRADATION, 0, 0, LEVELS[0])["alarm"])
T_NULL = time.time() - t0
NULL_CHECK = {"n_draws":N_NULL, "nominal_level": 0.05, "rules":{}}
for k in NULL_ALARMS[0]:
    n_rej = int(sum(a[k] for a in NULL_ALARMS))
    ci = binomtest(n_rej, N_NULL).proportion_ci(confidence_level = 0.95, method = "exact" )
    NULL_CHECK["rules"][k] = {
        "rejections": n_rej,
        "rate": n_rej/N_NULL,
        "cp95": [float(ci.low), float(ci.high)],
    }

#NULL_CHECK = {k: {"rate": float(np.mean([a[k] for a in NULL_ALARMS]))} for k in NULL_ALARMS[0]}
print(f"Null false-alarm check ({N_NULL} clean draws in {T_NULL:.1f}s):")
print(pd.DataFrame(NULL_CHECK["rules"]).T.round(4).to_string())


# %% [markdown]
#
# Traditional machine learning pipelines rely on standard point-prediction metrics (like RMSE and MAE)
# or standard heuristic conformal prediction. U-TraCE provides distinct theoretical and operational advantages:
#
# - **Immunity to Exchangeability Breakdown:** Standard conformal prediction assumes calibration and test data are 
#       drawn from identical distributions. When sensors degrade, exchangeability breaksdown. U-TraCE constructs robust 
#       bounding mechanism that explicitly bound miscoverage under distribution drift.
#
# - **Separation of Structural vs. Statistical Error:** By decomposition $U_{\delta}-\text{miscov}$, practioners can
#       instantly distinguish whether a drop in performance is caused by *real ohysical sensor degradation* (structural)
#       versus *finite sample variance* (statistical).
#
# - ** Label-Free Monitoring:** U-trace combines labelled verification with powerful label-free covarate and prediction
#       spread diagnostics, enbling system operated to detect sensor anomalies *before* acquiring expensive ground-truth 
#       labels $Y$. 
#
#
# 5. Summary tables and alarm rates

# %%
def col(recs, key, sub=None):
    """
    Extract (L, n_levels) array for one metric across repetitions and levels"""
    return np.array([[(r[sub][key] if sub else r[key]) for r in row] for row in recs], dtype=float)

def summary_table(recs, recal_recs, levels):
    rows = []
    for li, lv in enumerate(levels):
        rows.append({
            "sigma": lv,
            "MAE_E": col(recs, "MAE_E")[:, li].mean(),
            "RMSE_E": col(recs, "RMSE_E")[:, li].mean(),
            "Coverage": col(recs, "coverage")[:, li].mean(),
            "MPIW": col(recs, "MPIW")[:, li].mean(),
            "IntervalScore": col(recs, "IntervalScore")[:, li].mean(),
            "U": col(recs, "U")[:, li].mean(),
            "U_empirical": col(recs, "U_empirical")[:, li].mean(),
            "U_delta": col(recs, "U_delta")[:, li].mean(),
            "U_delta (recal)": col(recal_recs, "U_delta")[:, li].mean(),
            "MPIW (recal)": col(recal_recs, "MPIW")[:, li].mean(),
            "L1b rej": (col(recs, "p_L1b")[:, li] < 0.05).mean(),
        })
    return pd.DataFrame(rows).set_index("sigma")

RULES = {
    "A1": "A1  |y_hat| shift (unlabelled)",
    "A2": "A2  std(y_hat) > 10% shift (unlabelled)",
    "A3_x_quant": "A3_x_quant X_tilde unique ratio < 0.5 (sensor)",
    "L1": "L1  coverage vs nominal (labelled)",
    "L1b": "L1b coverage vs commissioning (labelled)",
    "L2": "L2  miscoverage bound up (labelled)",
    "L2_formal": "L2_formal miscoverage bound (labelled)",
}


def alarm_summary(recs, levels):
    out = {}
    for k in RULES:
        a = np.array([[r["alarm"][k] for r in row] for row in recs], dtype=float)
        rate = a.mean(0)
        first_50 = next((levels[j] for j in range(1, len(levels)) if rate[j] >= 0.5), None)
        first_90 = next((levels[j] for j in range(1, len(levels)) if rate[j] >= 0.9), None)
        n_fa = int(a[:, 0].sum())
        out[k] = {
            "rate": rate.tolist(),
            "false_alarm": float(rate[0]),
            "false_alarm_upper95": cp_upper(n_fa, len(recs)),
            "first_50": first_50,
            "first_90": first_90,
        }
    return out


ALARMS = {
    DEGRADATION: alarm_summary(FROZEN[DEGRADATION], LEVELS),
    REF_DEGRADATION: alarm_summary(FROZEN[REF_DEGRADATION], REF_LEVELS),
}

print("=== X noise Noise Shift Summary ===")
print(summary_table(FROZEN[DEGRADATION], RECAL[DEGRADATION], LEVELS).round(4).to_string())

print("=== X quantization Reference Shift Summary ===")
print(summary_table(FROZEN[REF_DEGRADATION], RECAL[REF_DEGRADATION], REF_LEVELS).round(4).to_string())

print("=== Alarm Rates (X noise) ===")
print(
    pd.DataFrame({
        RULES[k]: {
            "FA (s=1.0)": v["false_alarm"],
            "first >= 50%": v["first_50"],
            "first >= 90%": v["first_90"],
            **{f"s={lv:g}": v["rate"][j] for j, lv in enumerate(LEVELS)},
        }
        for k, v in ALARMS[DEGRADATION].items()
    }).T.round(3).to_string()
)

# %% [markdown]

# ## 6. Visualizatin (Frozen vs Recalibrated, Decomposition, Coverage Drift and alarms)

# %%

def line_band(ax, x, Y_, label, color, ls="-", marker="o", lw=2.5, fill=True):
    m, lo, hi = (np.array(v) for v in zip(*[band(Y_[:, j]) for j in range(Y_.shape[1])], strict=True))
    ax.plot(x, m, ls, color=color, marker=marker, lw=lw, label=label)
    if fill:
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)

# %% [markdown]
# ### Figure 1: Frozen vs Recalibrated U_delta  and Miscoverage across both noise regimes.
#
#   * Under additive sensor noise ($\sigma_x\in[0.0, 1.0]$), frozen `miscov_eval` and `U_delta` rise
#       sharply from baseline ($\approx \alpha_0$) toward $>0.45$ as $g'(X)\sigma_x\eta$ overwhelms the
#       frozen interval half-width $q_{1-\alpha_0}$.
#
#   * Under quantization ($\Delta_x\in[0, 1.5]$), degradation is initially mild for small $\Delta_x$ 
#       (since $\Delta_x^2/12$ is small) before accelarating shrply once $\Delta_x\ge0.75$.
#   
#   * In both figures, $U_\delta$ strictly upper-bounds empirical miscoverage across all severety levels, 
#       while the recalibrated benchmark restores nominal risk control at the cost of wider intervals.

# %%

fig, axs = plt.subplots(1, 2, sharey=True)
for ax, (name, levels, xlabel, title) in zip(
    axs,
    [
        (DEGRADATION, LEVELS, r"Input noise std $\sigma_x$", "Additive sensor noise in X"),
        (REF_DEGRADATION, REF_LEVELS, r"Quantization step $\Delta_x$", "Sensor quantization in X"),
    ],
    strict=True,
):
    line_band(ax, levels, col(FROZEN[name], "miscov_eval"), "empirical miscoverage (1-coverage)", COL["U_E"], marker="s")
    line_band(ax, levels, col(FROZEN[name], "U_empirical"), r"$U_{empirical}$ (frozen)", COL["U_emp"], marker = "o")
    line_band(ax, levels, col(FROZEN[name], "U_delta"), r"$U_\delta$ (frozen)", COL["U_delta"], marker="D")
    line_band(ax, levels, col(FROZEN[name], "miscov_binom_upper"), "Clopper-Pearson miscoverage bound", COL["binom"], ls = "--", marker = "^")
    line_band(ax, levels, col(RECAL[name], "U_delta"), r"$U_\delta$ (recalibrated benchmark)", COL["recal"], ls=":", marker="x")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
axs[0].set_ylabel("Miscoverage / U-TraCE bound")
axs[0].legend(loc="upper left", frameon=False)
fig.tight_layout()
save(fig, "x_measurement_bounds")

# %%[markdown]
# ### Figure 2: Coverage drift and L1b detection markers
#
# Frozen coverage drops below nominal $1-\alpha_0$ and commissioned coverage as degradation worsens;
# circles mark levels where `L1b` rejects in $\ge 50\%$ of repetitions.

# %%
fig, axs = plt.subplots(1, 2, sharey = True)
for ax, (name, levels, xlabels, title) in zip(
    axs,
    [
        (DEGRADATION, LEVELS, r"Input noise std $\sigma_x$","Additive sensor noise in X"),
        (REF_DEGRADATION, REF_LEVELS, r"Quantization step $\Delta_x$" ,"Sensor quantization in X"), 
    ],
    strict = True, 
):
    cov = col(FROZEN[name], "coverage")
    cov_lo = col(FROZEN[name], "coverage_lower")
    recal_cov = col(RECAL[name], "coverage")
    nom = np.mean([1.0 - c["alpha0"] for c in COMM[name]])
    comm_cov = np.mean([c["eval"]["coverage"] for c in COMM[name]])

    line_band(ax, levels, cov, "measured coverage (frozen)", COL["U_delta"], marker = "D")
    line_band(ax, levels, cov_lo, r"coverage lower bound ($\delta/2$)", COL["U_delta"], ls = "--", marker="")
    line_band(ax, levels, recal_cov, "measured coverage (recalibrated)", COL["recal"], ls = ":", marker = "x")
    ax.axhline(nom, color = COL["U"], lw = 2.0, label = r"nominal $1-\alpha_0$")
    ax.axhline(comm_cov, color = COL["ref"], lw = 2.0, ls = "-.", label = "commissioning coverage")

    rej_rate = (col(FROZEN[name], "p_L1b")<0.05).mean(0)
    for x_val, y_val, r_val in zip(levels, cov.mean(0), rej_rate, strict = True):
        if r_val >= 0.5:
            ax.plot(x_val, y_val, "o", ms = 18, mfc = "none", mec = COL["U_E"], mew = 2)
    ax.plot([], [], "o", ms = 18, mfc = "none", mec=COL["U_E"], mew=2, label = "L1b rejects >= 50% reps")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
axs[0].set_ylabel("Empirical coverage")
axs[0].legend(loc = "lower left", frameon = False)
fig.tight_layout()
save(fig, "coverage_drift")

# %% [markdown]
#
# ### Figure 3: Interval Sharpness (MPIW) & Proper intervalscore (Frozen vs Recalibrated)
#
# **Scale-free risk certification vs. uncalibrated metrics:** Contrast frozen `MPIW` (flat/blind to degradation)
#   and normalized `RMSE/RMSE_0` against `U_delta` and naive miscoverage $1-\hat{p}$, showing how `U_delta` provides
#   a bounded $[0, 1]$ risk certificate with an explicit finite-sample safty buffer above $1-\hat{p}$.
#
# ** Finite-sample safety gurantee / conservatism gap $U_{\delta}-(1-\hat{p})$:** shows the positive statistical safety 
#       margin mantained across all $\sigma_x$ and $\Delta_x$, ensuring zero optimistic underestimation of risk on finite 
#       verification batches.


# %%
fig, axs = plt.subplots(1, 2)

# Relative sensitivity and scale-free certification under additive X noise.
rmse_mat = col(FROZEN[DEGRADATION], "RMSE_E")
rmse_rel = rmse_mat/np.maximum(rmse_mat[:, [0]], 1e-8)
mpiw_mat = col(FROZEN[DEGRADATION], "MPIW")
mpiw_rel = mpiw_mat/np.maximum(mpiw_mat[:, [0]], 1e-8)

line_band(axs[0], LEVELS, col(FROZEN[DEGRADATION], "U_delta"), r"utrace $U_{\delta}$ certified risk $\in[0,1]$",
          COL["U_delta"], marker = "D")
line_band(axs[0], LEVELS, col(FROZEN[DEGRADATION], "miscov_eval"), r"naive miscoverage $1-\hat{p}$ (unprotected)",
          COL["U_E"], ls = "--", marker = "s")
line_band(axs[0], LEVELS, mpiw_rel-1.0, "relative MPIW change (blind = 0)", COL["ref"], ls = ":", marker = "^")
line_band(axs[0], LEVELS, rmse_rel - 1.0, r"relative $\mathrm{RMSE}_E$ inflation (no risk scale)", COL["U"], ls = "-.",
          marker = "o")
axs[0].set_xlabel(r"Input noise std $\sigma_x$")
axs[0].set_ylabel("Risk probability / relative metric change")
axs[0].set_title("Scale-free risk certification vs standard matrics")
axs[0].legend(loc = "upper left", frameon = False)

# Finite sample safty margin U_delta - (1-p_hat) across both degradations
gap_noise = col(FROZEN[DEGRADATION], "U_delta") - col(FROZEN[DEGRADATION], "miscov_eval")
gap_quant = col(FROZEN[REF_DEGRADATION], "U_delta") - col(FROZEN[REF_DEGRADATION], "miscov_eval") 
x_idx = np.arange(len(LEVELS))

line_band(axs[1], x_idx, gap_noise, r"additive X noise: $U_\delta - (1-\hat{p})$", COL["U_delta"], marker = "D")
line_band(axs[1], x_idx, gap_quant, r"X quantification: $U_\delta - (1-\hat{p})$", COL["binom"], ls = "--",
          marker = "o")
axs[1].axhline(0.0, color = COL["U_E"], lw = 1.5, ls = ":")
axs[1].set_xticks(x_idx)
axs[1].set_xticklabels([f"L{ii}" for ii in range(len(LEVELS))])
axs[1].set_xlabel(r"DEgradation severity index (L0 = clean $\rightarrow$ L5 = severe)")
axs[1].set_ylabel(r"Finite-sample safty buffer $U_{\delta}- (1-\hat{p})$")
axs[1].set_title(r"Guaranteed positive safety buffer (level $1-\delta = 0.95$)")
axs[1].legend(frameon = False)
fig.tight_layout()
save(fig, "utrace_vs_standard_metrics")

# %% [markdown]
# IntervalScore and Width trade off. Under frozen intervals, `IntervalScore` grwos with the overshoot penalty 
# $(IS - MPIW)_+$ while `MPIW` stays fixed; recalibration increases `MPIW` to curb misses.

# %%

fig, axs = plt.subplots(1, 2)
for ax, (name, levels, xlabel, title) in zip(
    axs,
    [
        (DEGRADATION, LEVELS, r"Input noise std $\sigma_x$", "IntervalScore: Additive X noise"),
        (REF_DEGRADATION, REF_LEVELS, r"Quantization step $\Delta_x$", "IntervalScore X quantization"),
    ],
    strict = True):
    is_frozen = col(FROZEN[name], "IntervalScore")
    is_recal = col(RECAL[name], "IntervalScore")
    mpiw_frozen = col(FROZEN[name], "MPIW")
    penalty_frozen = np.maximum(is_frozen - mpiw_frozen, 0.0)

    line_band(ax, levels, is_frozen, "Interval Score (frozen)", COL["U_delta"], marker = "D")
    line_band(ax, levels, penalty_frozen, "Overshoot penalty (Is-MPIW)", COL["U_emp"], ls = "--", marker = "s")
    line_band(ax, levels, is_recal, "Interval Score(recalibrate)", COL["recal"], ls = ":", marker = "x")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
axs[0].set_ylabel("Score /penalty value (lower is better)")
axs[0].legend(frameon = False)
fig.tight_layout()
save(fig, "interval_score_penalty")
 
fig, axs = plt.subplots(1,2)
for ax, metric, ylabel in zip(
    axs,
    ["MPIW", "IntervalScore"],
    ["Mean prediction interval width (MPIW)", "Mean IntervalScore (lower is better)"],
    strict = True,
):
    line_band(ax, LEVELS, col(FROZEN[DEGRADATION], metric), f"{metric} (frozen)", COL["U_delta"], marker = "D")
    line_band(ax, LEVELS, col(RECAL[DEGRADATION], metric), f"{metric} (recalibrated)", COL["recal"], ls = "--", marker = "o")
    ax.set_xlabel(r"Input noise std $\sigma_x$")
    ax.set_ylabel(ylabel)
    ax.legend(loc = "upper left", frameon = False)
fig.tight_layout()
save(fig, "interval_efficiency_and_score")

## %%[markdown]
# Figure 4: Exact Decomposition of U_delta - miscov_eval
# Shows how structural margin and statistical coverage /EC terms combine into the total bound gap
# $U_\delta-\text{miscov}_{\text{eval}}$.
# %%
fig, axs = plt.subplots(1, 2, sharey = True)
for ax, (name, levels, x_label, title) in zip(
    axs, 
    [(DEGRADATION, LEVELS, r"Input noise std $\sigma_x$","Additive sensor noise in X"),
        (REF_DEGRADATION, REF_LEVELS, r"Quantization step $\Delta_x$" ,"Sensor quantization in X"), 
    ],
    strict = True, 
):
    botton = np.zeros(len(levels))
    layers = [
        ("dec_structural", "structural part (U_emp - miscov)", COL["struct"]),
        ("dec_coverage", "statistical coverage term", COL["stat"]),
        ("dec_EC", "statistical EC term", COL["U"]),
    ]
    for key, label, color in layers:
        top = botton + col(FROZEN[name], key).mean(0)
        ax.fill_between(levels, botton, top, color = color, alpha = 0.65, 
                        label = label if ax is axs[0] else None)
        botton = top
    ax.plot(levels, botton, "-", color = COL["U_E"], lw = 1.8, label = r"total $U_\delta - miscov_{eval}$" if ax is axs[0] else None)
    ax.set_xlabel("xlabel")
    ax.set_title(title)
axs[0].set_ylabel(r"$U_{\delta} - miscov_{eval}$")
axs[0].legend(loc = "upper left", frameon = False)
fig.tight_layout()
save(fig, "bound_decomposition")

# %% [markdown]
# ### Figure 5: Alarm rates across Noise Multiplier.
#
# **Unlabelled allarms (`A1`, `A2`):** unlike pure $Y$-noise shift or concept drift, sensor degradation in $X$
#       leaves an immediate signature in $\tilde{X}_t$. `A1` ($>5\%$ inflation in $\text{std}(\tilde{X}_t)$)
#       detects additive sensor noise without labels once $\sigma_x \ge 0.50$, while `A2` (unique-value ratio $<0.5$)
#       triggers with $100\%$ power on quantized inputs even for tiny step size $\Delta_x = 0.25$ **before** coverage noticeably degrades.
#
# **Labelled alarms (`L1`, `L1b`, `L2_formal`):** Rapidly reach $100\%$ detection as soon as induced prediction errors
#       erode interval coverage.

# %%

fig, axs = plt.subplots(1, 2, sharey=True)
ALARM_STYLE = {
    "A1": (COL["alarm1"], "-", "s"),
    "A2": (COL["alarm2"], "-", "o"),
    "A3_x_quant": (COL["U"], "-", "^"),
    "L1": (COL["U_delta"], "--", "D"),
    "L1b": (COL["U_delta"], ":", "P"),
    "L2_formal": (COL["binom"], ":", "x"),
}
for ax, (name, levels, xlabel, title) in zip(
    axs,
    [
        (DEGRADATION, LEVELS, r"Input noise std $\sigma_x$", "Alarms: Additive X noise"),
        (REF_DEGRADATION, REF_LEVELS, r"Quantization step $\Delta_x$", "Alarms: X quantization"),
    ],
    strict=True,
):
    for k, (color, ls, mk) in ALARM_STYLE.items():
        ax.plot(levels, ALARMS[name][k]["rate"], ls, color=color, marker=mk, label=RULES[k] if ax is axs[0] else None)
    ax.axhline(0.05, color=COL["ref"], lw=1.8, ls="-.", label="5% level" if ax is axs[0] else None)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title)
axs[0].set_ylabel(f"Alarm rate over {L} repetitions")
axs[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
save(fig, "x_measurement_alarms")


# %% [markdown]

# ## 7. Persist structured results and provenance

# %%
def clean_for_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items() if not str(k).startswith("_") and k != "uq"}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, float) and np.isnan(obj):
        return "nan"
    return obj

def summarise_regime(recs, recal_recs, levels):
    keys = [
        "MAE", "RMSE", "MAE_E", "RMSE_E", "coverage", "MPIW", "IntervalScore",
        "U", "U_empirical", "U_delta", "EC", "coverage_lower", "EC_lower",
        "miscov_binom_upper", "dec_structural", "dec_coverage", "dec_EC",
    ]
    out = {}
    for j, lv in enumerate(levels):
        entry = {k: band(col(recs, k)[:, j]) for k in keys}
        entry["L1_reject_rate"] = float((col(recs, "p_L1")[:, j] < 0.05).mean())
        entry["L1b_reject_rate"] = float((col(recs, "p_L1b")[:, j] < 0.05).mean())
        entry["U_delta_recal"] = band(col(recal_recs, "U_delta")[:, j])
        entry["MPIW_recal"] = band(col(recal_recs, "MPIW")[:, j])
        entry["IntervalScore_recal"] = band(col(recal_recs, "IntervalScore")[:, j])
        entry["alpha_recal"] = band(col(recal_recs, "alpha")[:, j])
        out[f"{lv:g}"] = entry
    return out


SUMMARY = {
    "commissioning": {
        name: {
            "alpha0": band([c["alpha0"] for c in COMM[name]]),
            "eps": band([c["eps"] for c in COMM[name]]),
            "U_delta": band([c["eval"]["U_delta"] for c in COMM[name]]),
            "Coverage": band([c["eval"]["coverage"] for c in COMM[name]]),
            "MPIW": band([c["eval"]["MPIW"] for c in COMM[name]]),
        }
        for name in (DEGRADATION, REF_DEGRADATION)
    },
    DEGRADATION: summarise_regime(FROZEN[DEGRADATION], RECAL[DEGRADATION], LEVELS),
    REF_DEGRADATION: summarise_regime(FROZEN[REF_DEGRADATION], RECAL[REF_DEGRADATION], REF_LEVELS),
    "alarms": ALARMS,
    "null_check": NULL_CHECK,
}


RESULTS = clean_for_json({
    "meta": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "params": PARAMS, 
        "utrace": getattr(utrace, "__version__", "unknown")
        },
    "commissioning": COMM,
    "frozen": FROZEN, 
    "recalibrated": RECAL,
    "summary": SUMMARY,
})

RESULTS["volatile"] = {
    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), 
    "utrace_commit": COMMIT, 
    "src_dirty": DIRTY, 
    "seconds": {
        "total": time.time() - T_START,
        "frozen": T_FROZEN,
        "recalibrated": T_RECAL,
        "null_check": T_NULL,
    }
}
RESULTS_PATH.write_text(json.dumps(RESULTS, sort_keys=True, indent=1))
NONVOLATILE_SHA256 = hashlib.sha256(
    json.dumps({k: v for k, v in RESULTS.items() if k != "volatile"}, sort_keys=True).encode()
).hexdigest()

print("Saved results:", RESULTS_PATH)
print("Non-volatile SHA-256:", NONVOLATILE_SHA256)
print("Saved figures:", *[str(p) for p in sorted(FIG.iterdir())], sep="\n  ")
