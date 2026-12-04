"""Feature engineering. Every feature at row t uses only data at rows <= t (trailing windows).
Callers must still lag features by >= 1 bar before trading on them (see signals.lag_for_execution).
Warm-up periods are NaN and must map to NO TRADE downstream."""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(prices, lookback: int, skip: int = 0):
    """Total return from t-lookback to t-skip: P_{t-skip}/P_{t-lookback} - 1."""
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def zscore(x, window: int, min_periods: int | None = None):
    mp = min_periods or window
    m = x.rolling(window, min_periods=mp).mean()
    s = x.rolling(window, min_periods=mp).std(ddof=1)
    return (x - m) / s


def sma_ratio(prices, window: int):
    return prices / prices.rolling(window).mean() - 1.0


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI (alpha = 1/n smoothing)."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = up / dn
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.where(dn != 0, 100.0).where(up.notna())


def donchian_position(prices, window: int):
    """Position of P_t within the channel of the *previous* `window` bars, in [-1, 1] when inside;
    > 1 / < -1 indicates a breakout above / below."""
    hi = prices.shift(1).rolling(window).max()
    lo = prices.shift(1).rolling(window).min()
    mid, half = (hi + lo) / 2.0, (hi - lo) / 2.0
    return (prices - mid) / half.replace(0, np.nan)


def vol_scaled_return(r, window: int):
    """Return divided by trailing volatility (both at t)."""
    return r / r.rolling(window).std(ddof=1)
