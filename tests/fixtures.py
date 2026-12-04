"""SYNTHETIC, seeded data generators for tests. Never real market data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.data.calendars import expected_sessions, session_close_utc
from cqti.data.providers.base import DataProvider, ProviderError, RawFetch
from cqti.data.schema import enforce_schema

TEST_CFG = {"validation": {"extreme_return_threshold": {"equity": 0.25, "etf": 0.25,
                                                        "index": 0.25, "crypto": 0.5},
                           "stale_run_length": 5, "max_missing_session_ratio": 0.01}}


def synthetic_gbm(n: int, seed: int, mu: float = 0.0003, sigma: float = 0.01,
                  start_price: float = 100.0) -> np.ndarray:
    """SYNTHETIC geometric Brownian motion close prices."""
    rng = np.random.default_rng(seed)
    return start_price * np.exp(np.cumsum(rng.normal(mu - 0.5 * sigma**2, sigma, n)))


def synthetic_yf_frame(start: str, end: str, seed: int, asset_class: str = "equity") -> pd.DataFrame:
    """SYNTHETIC frame shaped like yfinance Ticker.history(auto_adjust=False, actions=True)."""
    days = expected_sessions(asset_class, pd.Timestamp(start), pd.Timestamp(end))
    close = synthetic_gbm(len(days), seed)
    rng = np.random.default_rng(seed + 1)
    open_ = close * (1 + rng.normal(0, 0.002, len(days)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, len(days))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, len(days))))
    tz = "UTC" if asset_class == "crypto" else "America/New_York"
    idx = pd.DatetimeIndex(days.tz_convert(None)).tz_localize(tz)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Adj Close": close, "Volume": rng.integers(1e5, 1e6, len(days)).astype(float),
                         "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)


def synthetic_canonical(symbol: str, start: str, end: str, seed: int,
                        asset_class: str = "equity") -> pd.DataFrame:
    """SYNTHETIC canonical OHLCV frame (provider='synthetic')."""
    f = synthetic_yf_frame(start, end, seed, asset_class)
    df = f.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                           "Adj Close": "adj_close", "Volume": "volume",
                           "Dividends": "dividends", "Stock Splits": "splits"})
    df["ts"] = pd.DatetimeIndex(f.index.tz_localize(None).normalize()).tz_localize("UTC")
    df = df.reset_index(drop=True)
    df["available_at"] = session_close_utc(df["ts"], asset_class)
    df["symbol"], df["asset_class"], df["provider"] = symbol, asset_class, "synthetic"
    return enforce_schema(df)


class FakeProvider(DataProvider):
    """Offline provider returning SYNTHETIC yfinance-shaped frames."""
    name = "synthetic"
    license_note = "SYNTHETIC test data"

    def __init__(self, fail: set[str] | None = None, empty: set[str] | None = None) -> None:
        self.fail, self.empty = fail or set(), empty or set()

    def fetch_ohlcv(self, symbol, start, end, interval="1d"):
        if symbol in self.fail:
            raise ProviderError(f"{symbol}: simulated failure")
        if symbol in self.empty:
            raise ProviderError(f"{symbol}: provider returned no rows")
        seed = sum(map(ord, symbol))
        return RawFetch(self.name, symbol, interval, {"start": start, "end": end},
                        synthetic_yf_frame(start, end or "2021-12-31", seed))

    def normalize(self, raw, asset_class):
        from cqti.data.providers.yfinance_provider import YFinanceProvider
        out = YFinanceProvider.normalize(self, raw, asset_class)  # same mapping logic
        out["provider"] = self.name
        return out
