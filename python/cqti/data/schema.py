"""Canonical OHLCV schema shared by every provider and every language (via Parquet)."""
from __future__ import annotations

import pandas as pd

ASSET_CLASSES = ("equity", "etf", "index", "crypto")

# Column -> pandas dtype. `ts` is the bar's session date at 00:00 UTC (daily bars are keyed by
# session date). `available_at` is the UTC time the bar's final values became knowable
# (session close for exchange-traded instruments, next 00:00 UTC for crypto).
CANONICAL_COLUMNS: dict[str, str] = {
    "symbol": "string",
    "asset_class": "string",
    "ts": "datetime64[ns, UTC]",
    "available_at": "datetime64[ns, UTC]",
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "adj_close": "float64",
    "volume": "float64",
    "dividends": "float64",
    "splits": "float64",
    "provider": "string",
}
PRICE_COLUMNS = ("open", "high", "low", "close")
KEY_COLUMNS = ("symbol", "ts")


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in CANONICAL_COLUMNS.items()})


def enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with exactly the canonical columns and dtypes. Raises on missing columns.

    Numeric coercion is strict: values that cannot be parsed become NaN and are then caught by
    validation (they are never filled).
    """
    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing canonical columns: {missing}")
    out = df[list(CANONICAL_COLUMNS)].copy()
    for col, dtype in CANONICAL_COLUMNS.items():
        if dtype == "float64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif dtype.startswith("datetime64"):
            out[col] = pd.to_datetime(out[col], utc=True).astype("datetime64[ns, UTC]")
        else:
            out[col] = out[col].astype("string")
    return out.reset_index(drop=True)
