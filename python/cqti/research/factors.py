"""Factor analysis: time-series factor regressions (HAC) and statistical (PCA) factors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class FactorRegression:
    alpha: float
    alpha_t: float
    alpha_p: float
    betas: dict[str, float]
    beta_t: dict[str, float]
    r2: float
    n: int
    lags: int


def factor_regression(y: pd.Series, X: pd.DataFrame, lags: int = 5) -> FactorRegression:
    """OLS of y on factors X with Newey–West SEs. Rows with any NaN are excluded (not filled)."""
    d = pd.concat([y.rename("_y"), X], axis=1).dropna()
    res = sm.OLS(d["_y"], sm.add_constant(d[X.columns])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return FactorRegression(float(res.params["const"]), float(res.tvalues["const"]),
                            float(res.pvalues["const"]),
                            {c: float(res.params[c]) for c in X.columns},
                            {c: float(res.tvalues[c]) for c in X.columns},
                            float(res.rsquared), int(res.nobs), lags)


def pca_factors(r: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """PCA on standardized complete-case returns.

    Returns (factor_returns T x k, loadings N x k, explained_variance_ratio k)."""
    x = r.dropna(how="any")
    z = (x - x.mean()) / x.std(ddof=1)
    u, s, vt = np.linalg.svd(z.to_numpy(), full_matrices=False)
    k = min(k, len(s))
    evr = (s ** 2) / np.sum(s ** 2)
    load = pd.DataFrame(vt[:k].T, index=r.columns, columns=[f"PC{i+1}" for i in range(k)])
    fac = pd.DataFrame(z.to_numpy() @ vt[:k].T, index=x.index, columns=load.columns)
    return fac, load, evr[:k]


def rolling_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    """Trailing OLS beta cov(y,x)/var(x)."""
    return y.rolling(window).cov(x) / x.rolling(window).var()
