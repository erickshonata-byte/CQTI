"""Return and volatility measurement.

Conventions: simple returns r_t = P_t/P_{t-1} - 1; log returns l_t = ln(P_t/P_{t-1}).
Annualization factor `ppy` = periods per year (252 for exchange-traded daily bars, 365 for crypto).
Volatility estimators are *trailing*: the value at t uses data up to and including t only.
Missing prices are never filled; returns spanning a gap are NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simple_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return prices / prices.shift(1) - 1.0


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return np.log(prices / prices.shift(1))


def cumulative_return(r: pd.Series) -> float:
    """Total compounded simple return over the sample (NaNs ignored)."""
    r = r.dropna()
    return float(np.prod(1.0 + r.to_numpy()) - 1.0) if len(r) else float("nan")


def annualized_return(r: pd.Series, ppy: int) -> float:
    """Geometric (CAGR-style) annualized return from simple per-period returns."""
    r = r.dropna()
    if len(r) == 0:
        return float("nan")
    growth = float(np.prod(1.0 + r.to_numpy()))
    if growth <= 0:
        return -1.0
    return growth ** (ppy / len(r)) - 1.0


def annualized_volatility(r: pd.Series, ppy: int) -> float:
    r = r.dropna()
    return float(r.std(ddof=1) * np.sqrt(ppy)) if len(r) > 1 else float("nan")


def rolling_volatility(r: pd.DataFrame | pd.Series, window: int, ppy: int,
                       min_periods: int | None = None):
    """Trailing close-to-close volatility, annualized."""
    return r.rolling(window, min_periods=min_periods or window).std(ddof=1) * np.sqrt(ppy)


def ewma_volatility(r: pd.DataFrame | pd.Series, lam: float, ppy: int, min_periods: int = 20):
    """RiskMetrics-style EWMA vol: sigma2_t = lam*sigma2_{t-1} + (1-lam)*r_t^2 (zero mean)."""
    var = (r ** 2).ewm(alpha=1.0 - lam, adjust=False, min_periods=min_periods).mean()
    return np.sqrt(var * ppy)


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int, ppy: int) -> pd.Series:
    """Range-based estimator: sigma^2 = mean(ln(H/L)^2) / (4 ln 2)."""
    x = np.log(high / low) ** 2
    return np.sqrt(x.rolling(window).mean() / (4.0 * np.log(2.0)) * ppy)


def garman_klass_volatility(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series,
                            window: int, ppy: int) -> pd.Series:
    """Garman–Klass: 0.5 ln(H/L)^2 - (2 ln2 - 1) ln(C/O)^2, averaged and annualized."""
    x = 0.5 * np.log(h / l) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(c / o) ** 2
    return np.sqrt(x.rolling(window).mean() * ppy)


def drawdown(equity: pd.Series) -> pd.Series:
    """Drawdown series (<= 0) from an equity/wealth curve."""
    peak = equity.cummax()
    return equity / peak - 1.0
