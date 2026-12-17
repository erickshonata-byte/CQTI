"""Time-series diagnostics: stationarity, autocorrelation, ARCH effects, variance ratios,
mean-reversion half-life, and Engle–Granger cointegration."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, coint, kpss


def adf_test(x: pd.Series, regression: str = "c") -> dict[str, float]:
    """Augmented Dickey–Fuller, H0: unit root. AIC lag selection."""
    s = x.dropna()
    stat, p, lags, n, crit, _ = adfuller(s, regression=regression, autolag="AIC")
    return {"stat": float(stat), "p_value": float(p), "lags": int(lags), "n": int(n),
            "crit_5pct": float(crit["5%"])}


def kpss_test(x: pd.Series, regression: str = "c") -> dict[str, float]:
    """KPSS, H0: stationarity. p-values are truncated to [0.01, 0.10] by statsmodels."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, lags, crit = kpss(x.dropna(), regression=regression, nlags="auto")
    return {"stat": float(stat), "p_value": float(p), "lags": int(lags)}


def ljung_box(x: pd.Series, lags: int = 10) -> dict[str, float]:
    out = acorr_ljungbox(x.dropna(), lags=[lags], return_df=True)
    return {"stat": float(out["lb_stat"].iloc[0]), "p_value": float(out["lb_pvalue"].iloc[0]),
            "lags": lags}


def arch_lm(x: pd.Series, lags: int = 5) -> dict[str, float]:
    lm, lm_p, _, _ = het_arch(x.dropna(), nlags=lags)
    return {"stat": float(lm), "p_value": float(lm_p), "lags": lags}


def variance_ratio(r: pd.Series, q: int) -> dict[str, float]:
    """Lo–MacKinlay (1988) variance ratio on per-period (log) returns with the
    heteroskedasticity-robust z* statistic. VR<1 suggests mean reversion, VR>1 persistence."""
    x = r.dropna().to_numpy()
    T = len(x)
    mu = x.mean()
    d = x - mu
    var1 = np.sum(d ** 2) / (T - 1)
    rq = np.convolve(x, np.ones(q), mode="valid")
    m = q * (T - q + 1) * (1 - q / T)
    varq = np.sum((rq - q * mu) ** 2) / m
    vr = varq / var1
    denom = np.sum(d ** 2) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = T * np.sum(d[j:] ** 2 * d[:-j] ** 2) / denom
        theta += (2.0 * (q - j) / q) ** 2 * delta
    # Lo–MacKinlay z*(q) = sqrt(T) (VR - 1) / sqrt(theta). Fixed 2026-12-08: the sqrt(T) factor
    # was missing, which shrank z* by ~sqrt(T) so the test could essentially never reject
    # (found by the Phase 1 synthetic size/power tests; no strategy or report used it).
    z = np.sqrt(T) * (vr - 1.0) / np.sqrt(theta)
    return {"vr": float(vr), "z_robust": float(z), "p_value": float(2 * st.norm.sf(abs(z))),
            "q": q, "n": T}


def half_life(x: pd.Series) -> float:
    """OU half-life from Δx_t = a + b x_{t-1} + e: HL = -ln 2 / ln(1+b). inf if b >= 0."""
    s = x.dropna()
    dx = s.diff().dropna()
    lag = s.shift(1).loc[dx.index]
    b = float(sm.OLS(dx.to_numpy(), sm.add_constant(lag.to_numpy())).fit().params[1])
    if b >= 0 or b <= -1:
        return float("inf") if b >= 0 else float("nan")
    return float(-np.log(2.0) / np.log(1.0 + b))


def engle_granger(y: pd.Series, x: pd.Series) -> dict[str, float]:
    """Engle–Granger cointegration (MacKinnon critical values) + OLS hedge ratio y ~ a + b x."""
    d = pd.concat([y, x], axis=1).dropna()
    stat, p, crit = coint(d.iloc[:, 0], d.iloc[:, 1], trend="c")
    beta = float(sm.OLS(d.iloc[:, 0], sm.add_constant(d.iloc[:, 1])).fit().params.iloc[1])
    return {"stat": float(stat), "p_value": float(p), "crit_5pct": float(crit[1]),
            "hedge_ratio": beta, "n": len(d)}
