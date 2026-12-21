"""Index valuation in history, and what today's price assumes about growth."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

Row = dict[str, Any]


def solve(f: Any, lo: float, hi: float) -> float | None:
    """Root of an increasing or decreasing function by bisection. None if it does not change sign."""
    a, b = f(lo), f(hi)
    if a * b > 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) * a > 0 else (lo, mid)
    return (lo + hi) / 2


def value(eps: float, growth: float, years: int, long_run: float, required: float, payout: float) -> float:
    """Present value of the cash paid out: `years` of profit growth at `growth`, then `long_run` for ever."""
    t = np.arange(1, years + 1)
    e = eps * (1 + growth) ** t
    last = payout * e[-1] * (1 + long_run)
    return float((payout * e / (1 + required) ** t).sum() + last / (required - long_run) / (1 + required) ** years)


def implied_growth(price: float, eps: float, years: int, long_run: float, required: float, payout: float) -> float | None:
    """Yearly profit growth over `years` that makes `value` equal the price. None if no rate between -20% and 60% does."""
    return None if required <= long_run else solve(lambda g: value(eps, g, years, long_run, required, payout) - price, -.20, .60)




def shiller(num: dict[int, dict[int, float]]) -> pd.DataFrame:
    """Monthly series from Robert Shiller's file: price, trailing earnings, CAPE, excess CAPE yield, real total-return price."""
    rows = {}
    for r in num.values():
        d = r.get(0)
        if d and 1871 <= d < 2100 and 1 in r:
            y, m = int(d), round((d - int(d)) * 100)
            if 1 <= m <= 12:
                rows[pd.Timestamp(y, m, 1)] = {"price": r[1], "eps": r.get(3), "cape": r.get(12), "ecy": r.get(16), "real_tr": r.get(9)}
    d = pd.DataFrame(rows).T.sort_index().astype(float)
    d["pe"] = d["price"] / d["eps"].ffill(limit=4)
    return d


def history(d: pd.DataFrame, since: str) -> Row:
    """Where today's CAPE and trailing price-to-earnings ratio stand, and what followed similar starting points."""
    out: Row = {"date": str(d.index[-1].date())}
    for k in ("cape", "pe", "ecy"):
        s = d[k].dropna()
        if k == "pe":
            s = s[s < 60]                                  # 2009: profits near zero make the ratio meaningless
        t = s.loc[since:]
        out[k] = {"now": float(s.iloc[-1]), "median": float(t.median()), "long_median": float(s.median()), "rank": float((t < t.iloc[-1]).mean()), "long_rank": float((s < s.iloc[-1]).mean()), "q": [float(t.quantile(q)) for q in (.1, .25, .75, .9)], "series": t}
    f = (d["real_tr"].shift(-120) / d["real_tr"]) ** .1 - 1
    z = pd.concat([d["cape"], f], axis=1, keys=["cape", "next10"]).dropna()
    edges = [0, 10, 15, 20, 25, 30, np.inf]
    out["buckets"] = [{"low": lo, "high": None if hi == np.inf else hi, "n": len(g), "median": float(g["next10"].median()), "p10": float(g["next10"].quantile(.1)), "p90": float(g["next10"].quantile(.9))}
                      for lo, hi in zip(edges, edges[1:]) if len(g := z[(z["cape"] >= lo) & (z["cape"] < hi)]) >= 12]
    x = np.log(z["cape"])
    b = np.polyfit(x, z["next10"], 1)
    out["fit"] = {"r2": float(np.corrcoef(x, z["next10"])[0, 1] ** 2), "n": len(z), "separate": len(z) / 120, "last": str(z.index[-1].date()), "resid": float((z["next10"] - np.polyval(b, x)).std())}
    return out


def aggregate(I: pd.DataFrame) -> Row:
    """Group ratios as total value over total profit, sales or operating earnings. Loss makers are left out of a profit ratio, which flatters it."""
    g = lambda c: I[c] if c in I else pd.Series(np.nan, index=I.index)  # noqa: E731

    def total(size: str, ratio: str) -> float | None:
        v, r = g(size), g(ratio)
        ok = v.notna() & (r > 0) & np.isfinite(r)
        return float(v[ok].sum() / (v[ok] / r[ok]).sum()) if ok.sum() >= 5 else None
    f = g("forwardPE")
    return {"pe": total("marketCap", "forwardPE"), "trailing": total("marketCap", "trailingPE"), "ps": total("marketCap", "priceToSalesTrailing12Months"), "ev": total("enterpriseValue", "enterpriseToEbitda"),
            "growth": float(g("revenueGrowth").median()), "eps_growth": float(g("earningsGrowth").median()), "margin": float(g("operatingMargins").median()), "n": int(g("marketCap").notna().sum()),
            "spread": [float(v) for v in f[(f > 0) & (f < 120)].quantile([.1, .25, .5, .75, .9])]}
