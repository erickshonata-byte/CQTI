"""Signal framework: scores -> NO TRADE filtering -> execution lag; plus research diagnostics.

A *score* at t is computed from data available at the close of t. It may only be acted on
at a later bar (lag >= 1). NaN or sub-threshold scores map to 0 = NO TRADE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_no_trade(score, threshold: float = 0.0):
    """Zero (NO TRADE) where score is NaN or |score| <= threshold."""
    s = score.where(score.abs() > threshold, 0.0)
    return s.fillna(0.0)


def lag_for_execution(signal, lag: int = 1):
    """Shift so the value at t was decided at t-lag. Warm-up rows become 0 (NO TRADE)."""
    if lag < 1:
        raise ValueError("execution lag must be >= 1 bar (no same-bar execution)")
    return signal.shift(lag).fillna(0.0)


def cross_sectional_rank(scores: pd.DataFrame) -> pd.DataFrame:
    """Per-date ranks mapped to [-1, 1]; NaNs stay NaN; dates with < 2 names are NaN."""
    rk = scores.rank(axis=1, method="average")
    n = scores.notna().sum(axis=1)
    out = (rk.sub(1).div((n - 1).where(n > 1), axis=0)) * 2 - 1
    return out


def forward_returns(prices, horizon: int):
    """RESEARCH LABEL ONLY: return from t to t+horizon. Never use as a feature."""
    return prices.shift(-horizon) / prices - 1.0


def information_coefficient(scores: pd.DataFrame, fwd: pd.DataFrame,
                            min_names: int = 3) -> pd.Series:
    """Per-date Spearman rank IC between scores and forward returns."""
    out = {}
    for t in scores.index:
        a, b = scores.loc[t], fwd.loc[t] if t in fwd.index else None
        if b is None:
            continue
        m = a.notna() & b.notna()
        if m.sum() >= min_names:
            out[t] = a[m].rank().corr(b[m].rank())
    return pd.Series(out, dtype=float)


def hit_rate(signal: pd.Series, realized: pd.Series) -> float:
    """Share of non-zero signals whose sign matches the realized return sign."""
    m = (signal != 0) & signal.notna() & realized.notna()
    return float((np.sign(signal[m]) == np.sign(realized[m])).mean()) if m.any() else float("nan")
