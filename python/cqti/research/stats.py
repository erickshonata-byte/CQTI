"""Descriptive statistics and significance testing for return series.

Sharpe ratios here are *per period* unless the name says annualized. Kurtosis passed to the
PSR/DSR formulas is raw (non-excess) kurtosis, as in Bailey & López de Prado (2012, 2014).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

EULER_GAMMA = 0.5772156649015329


def describe(r: pd.Series, ppy: int) -> dict[str, float]:
    x = r.dropna().to_numpy()
    n = len(x)
    if n < 3:
        return {"n": n}
    jb = st.jarque_bera(x)
    sd = x.std(ddof=1)
    return {"n": n, "mean": x.mean(), "std": sd, "ann_mean": x.mean() * ppy,
            "ann_vol": sd * np.sqrt(ppy), "skew": float(st.skew(x, bias=False)),
            "excess_kurtosis": float(st.kurtosis(x, fisher=True, bias=False)),
            "min": x.min(), "max": x.max(), "jarque_bera": float(jb.statistic),
            "jarque_bera_p": float(jb.pvalue)}


def sharpe_ratio(r: pd.Series, ppy: int | None = None, rf_per_period: float = 0.0) -> float:
    x = r.dropna().to_numpy() - rf_per_period
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    return float(sr * np.sqrt(ppy)) if ppy else float(sr)


@dataclass
class MeanTest:
    mean: float
    t_stat: float
    p_value: float
    lags: int
    n: int


# ---- HAC (Newey–West) inference: the single project-wide implementation ---------------------
#
# POLICY (CQTI econometrics Phase 1, 2026-12-08). Every HAC standard error in CQTI is produced by
# `hac_ols` below, with:
#   * kernel: Bartlett (Newey–West 1987), weights w_j = 1 - j/(L+1), j = 1..L;
#   * default lag L = floor(4 * (n/100)^(2/9))  (Newey–West 1994 rule of thumb), n = number of
#     complete observations used in the regression;
#   * no small-sample degrees-of-freedom scaling (statsmodels `use_correction=False`, its
#     default for cov_type="HAC"; this is what every existing CQTI HAC result used);
#   * inference from the normal distribution (statsmodels default for cov_type="HAC").
# An explicit `lags` overrides the rule, e.g. lags >= h-1 for overlapping h-period returns.
# This is the behaviour `hac_mean_test` and `backtesting.diagnostics.hac_alpha` already had;
# `factor_regression` previously defaulted to a fixed L=5 and now follows the rule.

HAC_LAG_RULE = "newey_west_1994: floor(4 * (n/100)^(2/9)), Bartlett kernel"


def hac_lags(n: int, lags: int | None = None) -> int:
    """HAC truncation lag under the CQTI policy: `lags` if given, else floor(4 (n/100)^(2/9))."""
    if lags is not None:
        if int(lags) != lags or lags < 0:
            raise ValueError(f"HAC lags must be a non-negative integer, got {lags!r}")
        return int(lags)
    if n < 1:
        raise ValueError("HAC lag rule needs n >= 1 observations")
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def hac_ols(y, X, lags: int | None = None):
    """OLS with Newey–West (HAC) covariance under the CQTI policy. `X` must already contain a
    constant if one is wanted. Returns (statsmodels results, lag used)."""
    n = len(y)
    L = hac_lags(n, lags)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "kernel": "bartlett",
                                                    "use_correction": False})
    return res, L


def hac_mean_test(r: pd.Series, lags: int | None = None) -> MeanTest:
    """t-test of H0: E[r]=0 with Newey–West (HAC) standard errors (CQTI HAC policy above).
    NaNs are excluded, not filled."""
    x = r.dropna().to_numpy()
    n = len(x)
    res, L = hac_ols(x, np.ones(n), lags)
    return MeanTest(float(res.params[0]), float(res.tvalues[0]), float(res.pvalues[0]), L, n)


def probabilistic_sharpe_ratio(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true per-period SR > sr_benchmark), adjusting for skew and kurtosis."""
    x = r.dropna().to_numpy()
    n = len(x)
    if n < 3:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    g3 = st.skew(x, bias=False)
    g4 = st.kurtosis(x, fisher=False, bias=False)
    denom = np.sqrt(max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2, 1e-12))
    return float(st.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr_trials: float) -> float:
    """Expected maximum per-period SR among n_trials unskilled strategies (False Strategy Thm)."""
    if n_trials <= 1:
        return 0.0
    return float(np.sqrt(var_sr_trials) * ((1 - EULER_GAMMA) * st.norm.ppf(1 - 1.0 / n_trials)
                                           + EULER_GAMMA * st.norm.ppf(1 - 1.0 / (n_trials * np.e))))


def deflated_sharpe_ratio(r: pd.Series, n_trials: int, var_sr_trials: float) -> float:
    """DSR = PSR evaluated at the expected max SR of n_trials (per-period SR variance across trials)."""
    return probabilistic_sharpe_ratio(r, expected_max_sharpe(n_trials, var_sr_trials))


def stationary_bootstrap_ci(r: pd.Series, stat_fn, n_boot: int = 2000, mean_block: float = 20.0,
                            alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Politis–Romano stationary bootstrap percentile CI. Returns (estimate, lo, hi)."""
    x = r.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    est = float(stat_fn(x))
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = rng.integers(n)
        new_block = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for t in range(1, n):
            idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
        out[b] = stat_fn(x[idx])
    lo, hi = np.nanquantile(out, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def benjamini_hochberg(pvalues, q: float = 0.10) -> np.ndarray:
    """Boolean mask of discoveries controlling FDR at level q."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    thresh = q * (np.arange(1, m + 1) / m)
    passed = p[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    mask = np.zeros(m, dtype=bool)
    mask[order[:k]] = True
    return mask
