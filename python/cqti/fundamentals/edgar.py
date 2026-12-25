"""Annual statements from the SEC's free company facts, with the date each figure was filed.

A read "as of" a day uses only figures filed before that day, in the version then on file, so later restatements
stay out. A filing counts from the day after it was filed, because many arrive after the close. Items that a company
does not tag stay NaN. No key is needed. The mapping covers US filers of form 10-K."""
from __future__ import annotations

import gzip
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.data.providers.base import ProviderError
from cqti.data.storage import safe_name
from cqti.manifest import build_manifest, sha256_file, write_json

URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
LICENSE = "US government data, free to use. The SEC asks for at most ten requests a second."
LIMITS = ("Only what a company tags in its filing; custom tags are missed.", "Machine-readable filings start around 2009.",
          "Total debt is the sum of the tagged parts and leaves out operating leases.")
# canonical item -> tags in order of preference
FLOW = {"revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
        "gross_profit": ("GrossProfit",), "operating_income": ("OperatingIncomeLoss",),
        "interest_expense": ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"),
        "pretax_income": ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
        "tax": ("IncomeTaxExpenseBenefit",), "net_income": ("NetIncomeLossAvailableToCommonStockholdersBasic", "NetIncomeLoss"),
        "cfo": ("NetCashProvidedByUsedInOperatingActivities",), "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
        "depreciation": ("DepreciationDepletionAndAmortization", "DepreciationAndAmortization"),
        "dividends": ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends")}
STOCK = {"total_assets": ("Assets",), "current_assets": ("AssetsCurrent",), "current_liabilities": ("LiabilitiesCurrent",), "total_liabilities": ("Liabilities",),
         "stockholders_equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
         "total_equity_incl_minority": ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity"),
         "preferred": ("PreferredStockValue", "PreferredStockValueOutstanding", "PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount", "PreferredStockIncludingAdditionalPaidInCapital"),
         "retained_earnings": ("RetainedEarningsAccumulatedDeficit",), "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"),
         "debt_current": ("DebtCurrent",), "ltd_current": ("LongTermDebtCurrent",), "short_debt": ("ShortTermBorrowings", "CommercialPaper"),
         "cash_all": ("CashCashEquivalentsAndShortTermInvestments",), "cash_only": ("CashAndCashEquivalentsAtCarryingValue",),
         "securities": ("MarketableSecuritiesCurrent", "ShortTermInvestments"), "shares": ("CommonStockSharesOutstanding",)}
OUTFLOW = ("capex", "dividends")                                  # tagged as positive payments, stored as negative cash flows


def parse(facts: dict[str, Any]) -> pd.DataFrame:
    """Every annual figure in 10-K filings: item, rank of its tag, period_end, value, filed."""
    tags, rows = facts.get("facts", {}).get("us-gaap", {}), []
    for flow, group in ((True, FLOW), (False, STOCK)):
        for item, names in group.items():
            for rank, tag in enumerate(names):
                for unit, xs in tags.get(tag, {}).get("units", {}).items():
                    if unit != ("shares" if item == "shares" else "USD"):
                        continue
                    for x in xs:
                        if not x["form"].startswith("10-K") or ("start" in x) != flow:
                            continue
                        if flow and not 340 <= (pd.Timestamp(x["end"]) - pd.Timestamp(x["start"])).days <= 390:
                            continue
                        rows.append((item, rank, x["end"], float(x["val"]), x["filed"]))
    d = pd.DataFrame(rows, columns=["item", "rank", "period_end", "value", "filed"])
    d["period_end"], d["filed"] = pd.to_datetime(d["period_end"]), pd.to_datetime(d["filed"])
    return d


def annual(d: pd.DataFrame, as_of: Any = None) -> pd.DataFrame:
    """Canonical items, rows = fiscal year ends, as on file at `as_of`. `available_at` is when the year was first usable.
    `shares` keeps its first filed value: a later split restates it, and the caller adjusts for splits itself."""
    from .data import ITEMS
    if as_of is not None:
        d = d[d["filed"] < pd.Timestamp(as_of)]
    if d.empty:
        return pd.DataFrame(columns=[*ITEMS, "available_at"])
    d = d.sort_values("filed", kind="stable")
    keep = pd.concat([d[d["item"] != "shares"].groupby(["item", "rank", "period_end"]).tail(1), d[d["item"] == "shares"].groupby(["item", "rank", "period_end"]).head(1)])
    w = keep.sort_values("rank").groupby(["period_end", "item"])["value"].first().unstack("item").reindex(columns=[*FLOW, *STOCK])
    w = w[w["net_income"].notna() & w["total_assets"].notna()].sort_index()
    first = d.groupby(["period_end", "item"])["filed"].min().unstack("item")
    if w.empty:
        return pd.DataFrame(columns=[*ITEMS, "available_at"])
    w["available_at"] = first.loc[w.index, ["net_income", "total_assets"]].max(axis=1) + pd.Timedelta(days=1)
    w["equity"] = w["stockholders_equity"] - w["preferred"].fillna(0)
    w["ebit"] = w["pretax_income"] + w["interest_expense"]
    parts = w["ltd_current"].fillna(0) + w["short_debt"].fillna(0)
    w["total_debt"] = w["long_term_debt"] + w["debt_current"].fillna(parts)       # no long-term debt tag: stays unknown
    w["cash"] = w["cash_all"].fillna(w["cash_only"] + w["securities"].fillna(0))
    for c in OUTFLOW:
        w[c] = -w[c].abs()
    w.index.name, w.columns.name = "period_end", None
    return w[[*ITEMS, "available_at"]]


def fill(sec: pd.DataFrame, other: pd.DataFrame, days: int = 10) -> tuple[pd.DataFrame, list[str]]:
    """Take from `other` only what `sec` lacks for the same fiscal year. Returns the table and the names of the items taken."""
    out, used = sec.copy(), set()
    for t in out.index:
        near = [k for k in other.index if abs((k - t).days) <= days]
        for c in out.columns.drop("available_at") if near else []:
            if pd.isna(out.at[t, c]) and np.isfinite(v := float(other.at[near[0], c])):
                out.at[t, c] = v
                used.add(c)
    return out, sorted(used)


class EdgarStore:
    """raw/fundamentals/sec_edgar/<symbol>/<retrieved>.json.gz, write-once, with a manifest."""

    def __init__(self, data_root: str | Path) -> None:
        self.root = Path(data_root) / "raw" / "fundamentals" / "sec_edgar"

    def fetch(self, symbol: str, cik: int) -> Path:
        """Download and store one company. Raises ProviderError when the SEC does not answer with usable facts."""
        url = URL.format(cik)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"}), timeout=45) as r:
                body = r.read()
            time.sleep(.2)
            if parse(json.loads(body)).empty:
                raise ValueError("no annual figures")
        except (OSError, ValueError, KeyError) as e:
            raise ProviderError(f"{symbol}: SEC: {type(e).__name__}: {e}") from e
        return self.write(symbol, body, url, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    def write(self, symbol: str, body: bytes, url: str, stamp: str) -> Path:
        p = self.root / safe_name(symbol) / f"{stamp}.json.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise FileExistsError(p)
        p.write_bytes(gzip.compress(body, mtime=0))
        write_json(p.with_name(f"{stamp}.manifest.json"), build_manifest("raw_fundamentals", provider="sec_edgar", symbol=symbol, url=url, retrieved_utc=stamp,
                                                                         sha256=sha256_file(p), license_note=LICENSE, limitations=list(LIMITS)))
        return p

    def read(self, symbol: str, as_of: Any = None) -> pd.DataFrame:
        """The newest stored copy as known at `as_of`; empty when nothing is stored."""
        ps = sorted((self.root / safe_name(symbol)).glob("*.json.gz"))
        if not ps:
            return annual(pd.DataFrame(columns=["item", "rank", "period_end", "value", "filed"]))
        f = annual(parse(json.loads(gzip.decompress(ps[-1].read_bytes()))), as_of)
        f.attrs = {"symbol": symbol, "retrieved_utc": ps[-1].name.split(".")[0], "source": "SEC filings", "filled": []}
        return f


def read_best(data_root: str | Path, symbol: str, cfg: dict[str, Any], as_of: Any = None) -> pd.DataFrame:
    """SEC figures with their filing dates, gaps filled from Yahoo; Yahoo alone (assumed dates) when the SEC has nothing.
    Keeps the newest `history_years` fiscal years. attrs: source, filled, retrieved_utc, symbol."""
    from .data import FundamentalsStore
    y = FundamentalsStore(data_root).read(symbol, cfg["reporting_lag_days"], as_of, "yfinance")
    y.attrs |= {"source": "Yahoo", "filled": []}
    if cfg["provider"] != "sec_edgar":
        return y
    s = EdgarStore(data_root).read(symbol, as_of)
    if s.empty:
        return y
    a = s.attrs
    s = s.iloc[-cfg["history_years"]:]
    s, used = fill(s, y)
    s.attrs = a | {"filled": used}
    return s
