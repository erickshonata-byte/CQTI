"""Correlation and covariance estimation (per-period units; multiply by ppy to annualize)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def _complete(r: pd.DataFrame) -> pd.DataFrame:
    """Rows where every asset has a return (no filling)."""
    return r.dropna(how="any")


def sample_cov(r: pd.DataFrame) -> pd.DataFrame:
    return _complete(r).cov(ddof=1)


def ledoit_wolf_cov(r: pd.DataFrame) -> pd.DataFrame:
    """Ledoit–Wolf shrinkage toward scaled identity (sklearn)."""
    x = _complete(r)
    lw = LedoitWolf().fit(x.to_numpy())
    return pd.DataFrame(lw.covariance_, index=r.columns, columns=r.columns)


def ewma_cov(r: pd.DataFrame, lam: float = 0.94) -> pd.DataFrame:
    """Zero-mean EWMA covariance at the last date of r (weights lam^k, normalized)."""
    x = _complete(r).to_numpy()
    n = len(x)
    w = lam ** np.arange(n - 1, -1, -1)
    w /= w.sum()
    c = (x * w[:, None]).T @ x
    return pd.DataFrame(c, index=r.columns, columns=r.columns)


def cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
    d = np.sqrt(np.diag(cov.to_numpy()))
    c = cov.to_numpy() / np.outer(d, d)
    return pd.DataFrame(c, index=cov.index, columns=cov.columns)


def rolling_correlation(a: pd.Series, b: pd.Series, window: int) -> pd.Series:
    return a.rolling(window).corr(b)


def nearest_psd(cov: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clip negative eigenvalues (for numerically indefinite estimates)."""
    v, q = np.linalg.eigh((cov + cov.T) / 2)
    return (q * np.maximum(v, eps)) @ q.T
