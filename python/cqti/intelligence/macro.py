"""Market-implied macro regime from traded prices.

These are PROXIES, not official statistics: no GDP, CPI or policy data is used, and prices mix
expectations with risk and liquidity premia. Every label uses trailing data only. A missing or
stale input gives 'unknown', never a filled value."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cqti.research.regime import trailing_percentile

# name: (description, unit, (numerator, denominator or None), combination)
INDICATORS = {
    "curve_slope": ("10-year minus 13-week Treasury yield", "pp", ("^TNX", "^IRX"), "diff"),
    "credit": ("High-yield vs 7-10y Treasury ETF, total return (HYG/IEF)", "ratio",
               ("HYG", "IEF"), "ratio"),
    "inflation": ("Inflation-linked vs nominal Treasury ETF, total return (TIP/IEF)", "ratio",
                  ("TIP", "IEF"), "ratio"),
    "dollar": ("US dollar index ETF (UUP)", "price", ("UUP", None), "level"),
    "volatility": ("VIX index", "index", ("^VIX", None), "level"),
}


def indicator_series(px: pd.DataFrame) -> pd.DataFrame:
    """One column per indicator; only dates where every input of that indicator exists."""
    out = {}
    for k, (_, _, (a, b), how) in INDICATORS.items():
        if a not in px or (b and b not in px):
            out[k] = pd.Series(np.nan, index=px.index)
        else:
            out[k] = px[a] - px[b] if how == "diff" else px[a] / px[b] if how == "ratio" else px[a]
    return pd.DataFrame(out)


def macro_regime(px: pd.DataFrame, mc: dict[str, Any]) -> dict[str, Any]:
    """Latest reading, change and trailing percentile per indicator, plus rule-based labels.

    growth/risk appetite: sign of the `trend_window` change in HYG/IEF; inflation: the same for
    TIP/IEF; curve: inverted if slope < 0; volatility: VIX trailing percentile vs vol_bands."""
    end, rows, raw = px.index[-1], {}, indicator_series(px)
    for k, (desc, unit, _, how) in INDICATORS.items():
        s = raw[k].dropna()
        row: dict[str, Any] = {"description": desc, "unit": unit, "value": float("nan"),
                               "date": None, "change": float("nan"), "percentile": float("nan"),
                               "usable": False}
        if len(s):
            n = int(mc["trend_window"])
            row |= {"value": float(s.iloc[-1]), "date": str(s.index[-1].date())}
            if len(s) > n:
                row["change"] = float(s.iloc[-1] - s.iloc[-1 - n] if how == "diff"
                                      else s.iloc[-1] / s.iloc[-1 - n] - 1)
            w = s.tail(int(mc["percentile_window"]))
            row["percentile"] = float(trailing_percentile(
                w, len(w), min(len(w), n)).iloc[-1]) if len(w) > 1 else float("nan")
            row["usable"] = bool((end - s.index[-1]).days <= mc["max_stale_days"] and len(s) > n)
        rows[k] = row

    def lab(k: str, f) -> str:
        return f(rows[k]) if rows[k]["usable"] else "unknown"
    lo, hi = mc["vol_bands"]
    g = lab("credit", lambda r: "rising" if r["change"] > 0 else "falling")
    i = lab("inflation", lambda r: "rising" if r["change"] > 0 else "falling")
    quad = {("rising", "falling"): "expansion-like", ("rising", "rising"): "reflation-like",
            ("falling", "rising"): "stagflation-like", ("falling", "falling"): "slowdown-like"}
    return {"indicators": rows, "labels": {
        "growth_proxy": g, "inflation_proxy": i,
        "curve": lab("curve_slope", lambda r: "inverted" if r["value"] < 0 else "upward-sloping"),
        "volatility": lab("volatility", lambda r: "high" if r["percentile"] >= hi else
                          "low" if r["percentile"] <= lo else "normal"),
        "dollar": lab("dollar", lambda r: "strengthening" if r["change"] > 0 else "weakening")},
        "regime": quad.get((g, i), "unknown"), "as_of": str(end.date())}
