"""Annual financial statements: provider interface, immutable raw storage, as-of reads.

AVAILABILITY. yfinance supplies no filing dates, so `available_at` = fiscal period end +
`fundamentals.reporting_lag_days` (an ASSUMPTION, marked `assumed_lag`). Values are the latest
restated figures, not original vintages: as-of reads avoid using periods too early, but do not
make the numbers point-in-time. Missing items stay NaN and are never filled."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cqti.data.providers.base import ProviderError
from cqti.data.storage import safe_name
from cqti.manifest import build_manifest, sha256_file, write_json

STATEMENTS = ("income", "balance", "cashflow")

# canonical item -> (statement, provider line items in order of preference)
ITEMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "revenue": ("income", ("Total Revenue", "Operating Revenue")),
    "gross_profit": ("income", ("Gross Profit",)),
    "operating_income": ("income", ("Operating Income", "Total Operating Income As Reported")),
    "ebit": ("income", ("EBIT",)),
    "interest_expense": ("income", ("Interest Expense",)),
    "pretax_income": ("income", ("Pretax Income",)),
    "tax": ("income", ("Tax Provision",)),
    "net_income": ("income", ("Net Income Common Stockholders", "Net Income")),
    "total_assets": ("balance", ("Total Assets",)),
    "current_assets": ("balance", ("Current Assets",)),
    "current_liabilities": ("balance", ("Current Liabilities",)),
    "total_liabilities": ("balance", ("Total Liabilities Net Minority Interest",)),
    "equity": ("balance", ("Common Stock Equity", "Stockholders Equity")),
    "total_equity_incl_minority": ("balance", ("Total Equity Gross Minority Interest",)),
    "stockholders_equity": ("balance", ("Stockholders Equity",)),
    "retained_earnings": ("balance", ("Retained Earnings",)),
    "long_term_debt": ("balance", ("Long Term Debt",)),
    "total_debt": ("balance", ("Total Debt",)),
    "cash": ("balance", ("Cash Cash Equivalents And Short Term Investments",
                         "Cash And Cash Equivalents")),
    "shares": ("balance", ("Ordinary Shares Number",)),
    "cfo": ("cashflow", ("Operating Cash Flow",)),
    "capex": ("cashflow", ("Capital Expenditure",)),            # negative = outflow
    "depreciation": ("cashflow", ("Depreciation And Amortization",
                                  "Depreciation Amortization Depletion")),
    "dividends": ("cashflow", ("Common Stock Dividend Paid", "Cash Dividends Paid")),  # negative
}


@dataclass
class RawStatements:
    provider: str
    symbol: str
    frames: dict[str, pd.DataFrame]      # statement -> line items x period end, as returned
    retrieved_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))


class FundamentalsProvider(ABC):
    name = "abstract"
    license_note = ""
    limitations: tuple[str, ...] = ()

    @abstractmethod
    def fetch_annual(self, symbol: str) -> RawStatements:
        """Raise ProviderError when statements are unavailable."""


class YFinanceFundamentals(FundamentalsProvider):
    name = "yfinance"
    license_note = ("Yahoo Finance via the unofficial yfinance library; personal/research use, "
                    "not licensed for redistribution.")
    limitations = ("No filing dates: availability is an assumed lag.",
                   "Latest restated values, not original vintages.",
                   "About 4-5 annual periods only; fiscal year ends are rounded to month end.",
                   "Vendor-standardized line items; not reconciled to filings.")

    def fetch_annual(self, symbol: str) -> RawStatements:
        import yfinance as yf
        t = yf.Ticker(symbol)
        out = {}
        for st, attr in zip(STATEMENTS, ("income_stmt", "balance_sheet", "cashflow")):
            try:
                df = getattr(t, attr)
            except Exception as e:  # unofficial API: network / parsing errors
                raise ProviderError(f"{symbol}: {attr} failed: {e}") from e
            if df is None or df.empty:
                raise ProviderError(f"{symbol}: no annual {attr}")
            out[st] = df
        return RawStatements(self.name, symbol, out)


class FundamentalsStore:
    """raw/fundamentals/<provider>/<symbol>/<retrieved>_<statement>.parquet, write-once."""

    def __init__(self, data_root: str | Path) -> None:
        self.root = Path(data_root) / "raw" / "fundamentals"

    def write(self, raw: RawStatements, provider: FundamentalsProvider) -> None:
        d = self.root / raw.provider / safe_name(raw.symbol)
        d.mkdir(parents=True, exist_ok=True)
        paths = {s: d / f"{raw.retrieved_utc}_{s}.parquet" for s in raw.frames}
        if any(p.exists() for p in paths.values()):
            raise FileExistsError(f"raw statements already stored for {raw.retrieved_utc}")
        for s, p in paths.items():
            f = raw.frames[s].copy()
            f.columns = [str(pd.Timestamp(c).date()) for c in f.columns]
            f.apply(pd.to_numeric, errors="coerce").to_parquet(p)
        write_json(d / f"{raw.retrieved_utc}.json", build_manifest(
            "raw_fundamentals", provider=raw.provider, symbol=raw.symbol,
            retrieved_utc=raw.retrieved_utc,
            sha256={s: sha256_file(p) for s, p in paths.items()},
            license_note=provider.license_note, limitations=list(provider.limitations)))

    def read(self, symbol: str, reporting_lag_days: int, as_of=None,
             provider: str = "yfinance") -> pd.DataFrame:
        """Canonical items (rows = fiscal period end) from the latest retrieval, restricted to
        periods available by `as_of`. Empty frame if nothing is stored or available.
        attrs: retrieved_utc, symbol, sha256."""
        d = self.root / provider / safe_name(symbol)
        mans = sorted(d.glob("*.json")) if d.exists() else []
        if not mans:
            return pd.DataFrame(columns=[*ITEMS, "available_at"])
        stamp = mans[-1].stem
        frames = {s: pd.read_parquet(d / f"{stamp}_{s}.parquet") for s in STATEMENTS}
        df = canonicalize(frames, reporting_lag_days)
        if as_of is not None:
            df = df[df["available_at"] <= pd.Timestamp(as_of)]
        df.attrs = {"symbol": symbol, "retrieved_utc": stamp}
        return df


def canonicalize(frames: dict[str, pd.DataFrame], reporting_lag_days: int) -> pd.DataFrame:
    """Map provider line items to canonical columns. A period is kept only when the income
    statement AND balance sheet both report it; the first line item with a value is used."""
    cols = {}
    for item, (st, names) in ITEMS.items():
        f = frames[st]
        s = pd.Series(float("nan"), index=pd.to_datetime(list(f.columns)), dtype=float)
        for n in names:
            if n in f.index:
                s = s.fillna(pd.Series(pd.to_numeric(f.loc[n]).to_numpy(float), index=s.index))
        cols[item] = s
    df = pd.DataFrame(cols).sort_index()
    df = df[df["net_income"].notna() & df["total_assets"].notna()]
    df.index.name = "period_end"
    df["available_at"] = df.index + pd.Timedelta(days=reporting_lag_days)
    return df
