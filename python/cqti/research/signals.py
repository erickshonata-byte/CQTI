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
    """RESEARCH LABEL ONLY: simple return from t to t+horizon bars, (P[t+h] / P[t]) - 1.
    Never use as a feature. The last `horizon` rows are NaN (no future data)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1 bar")
    return prices.shift(-horizon) / prices - 1.0


def information_coefficient(scores: pd.DataFrame, fwd: pd.DataFrame, min_names: int = 3,
                            dates=None, skip_constant: bool = False) -> pd.Series:
    """Per-date Spearman rank IC between scores and forward returns (the project's single IC
    implementation).

    Per date t: names where both score and forward return are non-NaN; IC = Pearson
    correlation of their average ranks. Dates with fewer than `min_names` names are omitted.
    `dates` restricts evaluation to those dates (e.g. non-overlapping rebalance dates); dates
    absent from `scores` or `fwd` are omitted. With `skip_constant=True`, dates whose scores
    are all equal (IC undefined) are omitted; otherwise they appear as NaN."""
    idx = scores.index if dates is None else dates
    out = {}
    for t in idx:
        if t not in scores.index or t not in fwd.index:
            continue
        a, b = scores.loc[t], fwd.loc[t]
        m = a.notna() & b.notna()
        if m.sum() < min_names:
            continue
        if skip_constant and a[m].nunique() <= 1:
            continue
        out[t] = a[m].rank().corr(b[m].rank())
    return pd.Series(out, dtype=float)


def hit_rate(signal: pd.Series, realized: pd.Series) -> float:
    """Share of non-zero signals whose sign matches the realized return sign."""
    m = (signal != 0) & signal.notna() & realized.notna()
    return float((np.sign(signal[m]) == np.sign(realized[m])).mean()) if m.any() else float("nan")
