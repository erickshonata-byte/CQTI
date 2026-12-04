"""Yahoo Finance provider via the `yfinance` package (research-grade only; see docs/DATA_PROVIDERS.md)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ...logging_utils import get_logger
from ..calendars import session_close_utc
from ..schema import enforce_schema
from .base import DataProvider, ProviderError, RawFetch

log = get_logger(__name__)

_RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
           "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividends",
           "Stock Splits": "splits"}


class YFinanceProvider(DataProvider):
    name = "yfinance"
    license_note = ("Yahoo Finance data via the unofficial yfinance library. Personal/research use "
                    "under Yahoo's terms of service; not licensed for redistribution or commercial use.")
    limitations = (
        "Unofficial API scraping Yahoo endpoints; may break, throttle or change without notice.",
        "Current-constituent tickers only: delisted securities are generally unavailable "
        "(survivorship bias).",
        "History may be revised retroactively (adjustments, corrections); no point-in-time vintages.",
        "Adjusted close methodology is Yahoo's and not documented in detail.",
        "Daily bars for US instruments are keyed by exchange-local session date.",
    )

    def __init__(self, retries: int = 3, backoff_s: float = 2.0) -> None:
        self.retries = retries
        self.backoff_s = backoff_s

    def fetch_ohlcv(self, symbol: str, start: str, end: str | None,
                    interval: str = "1d") -> RawFetch:
        import yfinance as yf  # imported lazily so tests never touch the network
        request = {"symbol": symbol, "start": start, "end": end, "interval": interval,
                   "auto_adjust": False, "actions": True}
        last_err: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                df = yf.Ticker(symbol).history(start=start, end=end, interval=interval,
                                               auto_adjust=False, actions=True)
                if df is None or df.empty:
                    raise ProviderError(f"{symbol}: provider returned no rows")
                return RawFetch(self.name, symbol, interval, request, df)
            except ProviderError as e:
                last_err = e
            except Exception as e:  # network / parsing errors from the unofficial API
                last_err = e
            log.warning("yfinance %s attempt %d/%d failed: %s", symbol, attempt, self.retries,
                        last_err)
            if attempt < self.retries:
                time.sleep(self.backoff_s * attempt)
        raise ProviderError(f"{symbol}: fetch failed after {self.retries} attempts: {last_err}")

    def normalize(self, raw: RawFetch, asset_class: str) -> pd.DataFrame:
        df = raw.frame.copy()
        idx = pd.DatetimeIndex(df.index)
        # Session date in exchange-local time, keyed at 00:00 UTC.
        local = idx.tz_localize(None) if idx.tz is not None else idx
        df.index = pd.RangeIndex(len(df))
        df = df.rename(columns=_RENAME)
        for col in _RENAME.values():
            if col not in df.columns:
                # Never fabricate: absent fields stay NaN and are flagged by validation.
                df[col] = np.nan
        df["ts"] = pd.DatetimeIndex(local.normalize()).tz_localize("UTC")
        df["available_at"] = session_close_utc(df["ts"], asset_class)
        df["symbol"] = raw.symbol
        df["asset_class"] = asset_class
        df["provider"] = self.name
        return enforce_schema(df)
