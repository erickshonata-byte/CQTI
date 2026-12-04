"""Regime detection using only real-time (filtered) information."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .returns import rolling_volatility


def trailing_percentile(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Percentile rank of x_t within the trailing window ending at t (inclusive)."""
    return x.rolling(window, min_periods=min_periods).apply(
        lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)


def volatility_regime(r: pd.Series, vol_window: int, rank_window: int, ppy: int,
                      low: float = 0.2, high: float = 0.8) -> pd.Series:
    """Labels 'low' / 'normal' / 'high' from the trailing percentile of trailing vol.
    NaN (unknown -> NO TRADE downstream) during warm-up."""
    vol = rolling_volatility(r, vol_window, ppy)
    pct = trailing_percentile(vol, rank_window, min_periods=max(rank_window // 2, 2))
    lab = pd.Series(np.where(pct >= high, "high", np.where(pct <= low, "low", "normal")),
                    index=r.index, dtype="object")
    return lab.where(pct.notna())


def trend_regime(prices: pd.Series, window: int) -> pd.Series:
    """+1 above the trailing SMA, -1 below, NaN during warm-up."""
    sma = prices.rolling(window).mean()
    return np.sign(prices - sma).where(sma.notna())


def fit_markov_switching(r: pd.Series, train_end, k_regimes: int = 2) -> dict:
    """Fit a mean/variance-switching Markov model on data up to `train_end` only.
    Deterministic: EM-based start values, no random start search."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    train = r.dropna().loc[:train_end]
    m = MarkovRegression(train.to_numpy(), k_regimes=k_regimes, switching_variance=True)
    fit = m.fit(disp=False, search_reps=0)
    names = list(m.param_names)
    sig = np.array([fit.params[names.index(f"sigma2[{i}]")] for i in range(k_regimes)])
    return {"params": np.asarray(fit.params), "k_regimes": k_regimes,
            "order": np.argsort(sig).tolist(), "sigma2_sorted": np.sort(sig).tolist(),
            "llf_train": float(fit.llf), "n_train": len(train), "train_end": str(train.index[-1])}


def filter_markov_switching(r: pd.Series, fitted: dict) -> pd.DataFrame:
    """Hamilton *filter* (not smoother) with fixed parameters: p_t uses data <= t only.
    Columns ordered so p_regime0 is the lowest-variance regime."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    s = r.dropna()
    m = MarkovRegression(s.to_numpy(), k_regimes=fitted["k_regimes"], switching_variance=True)
    filt = m.filter(fitted["params"])
    probs = pd.DataFrame(filt.filtered_marginal_probabilities, index=s.index)
    probs = probs.iloc[:, fitted["order"]]
    probs.columns = [f"p_regime{i}" for i in range(fitted["k_regimes"])]
    return probs


def markov_switching_filtered(r: pd.Series, train_end, k_regimes: int = 2
                              ) -> tuple[pd.DataFrame, dict]:
    """Convenience: fit on data <= train_end, then filter the full sample."""
    fitted = fit_markov_switching(r, train_end, k_regimes)
    return filter_markov_switching(r, fitted), fitted
