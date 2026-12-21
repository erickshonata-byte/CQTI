"""Cross-asset analysis: performance, trend, momentum, volatility, levels, positioning, correlation.

Everything uses completed daily closes up to the report date. Levels are actual prices (recent highs
and lows) or moving averages, each labelled with what it is."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def rsi(s: pd.Series, n: int = 14) -> float:
    """Wilder's RSI of the last value."""
    d = s.dropna().diff().dropna()
    if len(d) < n * 5:
        return float("nan")
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    return 100.0 if dn == 0 else float(100 - 100 / (1 + up / dn))


def candidates(s: pd.Series) -> dict[str, float]:
    """Structural levels known at the last close."""
    out = {f"{n}-day average": float(s.tail(n).mean()) for n in (20, 50, 200) if len(s) >= n}
    for n, name in ((20, "1-month"), (63, "3-month"), (252, "1-year")):
        if len(s) >= n:
            out |= {f"{name} high": float(s.tail(n).max()), f"{name} low": float(s.tail(n).min())}
    return out


def candidate_table(s: pd.Series) -> pd.DataFrame:
    """`candidates` for every date at once; each row uses data up to that date only."""
    out = {f"{n}-day average": s.rolling(n).mean() for n in (20, 50, 200)}
    for n, name in ((20, "1-month"), (63, "3-month"), (252, "1-year")):
        out |= {f"{name} high": s.rolling(n).max(), f"{name} low": s.rolling(n).min()}
    return pd.DataFrame(out)


def nearest(s: pd.Series) -> dict[str, tuple[float, str] | None]:
    """Nearest level above and below the last close (ignoring anything within 0.1%)."""
    p, c = float(s.iloc[-1]), candidates(s)
    eps = abs(p) * 1e-3
    hi = sorted((v, k) for k, v in c.items() if v > p + eps)
    lo = sorted(((v, k) for k, v in c.items() if v < p - eps), reverse=True)
    return {"resistance": hi[0] if hi else None, "support": lo[0] if lo else None}


def trend(s: pd.Series) -> str:
    """Up: above both the 50- and 200-day averages. Down: below both. Otherwise mixed."""
    if len(s) < 200:
        return "n/a"
    p, a, b = s.iloc[-1], s.tail(50).mean(), s.tail(200).mean()
    return "Up" if p > a and p > b else "Down" if p < a and p < b else "Mixed"


def asset_row(sym: str, meta: dict[str, Any], s: pd.Series, ppy: int,
              cot: pd.DataFrame | None = None) -> dict[str, Any]:
    """One asset on its own observations. Yields use basis-point changes; prices use percent."""
    s = s.dropna()
    is_yield = meta.get("unit") == "yield"
    week, month = (7, 30) if ppy == 365 else (5, 21)

    def chg(n: int) -> float:
        if len(s) <= n:
            return float("nan")
        return float((s.iloc[-1] - s.iloc[-1 - n]) * 100 if is_yield else (s.iloc[-1] / s.iloc[-1 - n] - 1) * 100)
    r = s.diff() * 100 if is_yield else np.log(s).diff() * 100
    vol = r.rolling(21).std() * np.sqrt(ppy)
    last_year = s[s.index.year < s.index[-1].year]
    row = {"symbol": sym, "name": meta["name"], "dec": meta["dec"], "unit": "bp" if is_yield else "%",
           "date": str(s.index[-1].date()), "last": float(s.iloc[-1]), "d1": chg(1), "w1": chg(week),
           "m1": chg(month), "ytd": chg(len(s) - len(last_year)) if len(last_year) else float("nan"),
           "trend": trend(s), "rsi": rsi(s), "vol": float(vol.iloc[-1]),
           "vol_pct": float((vol.dropna().tail(ppy * 5) <= vol.iloc[-1]).mean() * 100),
           "from_high": chg_from_high(s, is_yield, ppy), "z_w1": float("nan"), **nearest(s)}
    weekly = (s.diff(week) if is_yield else np.log(s).diff(week)).dropna().tail(ppy * 3)
    if len(weekly) > 100:
        row["z_w1"] = float(weekly.iloc[-1] / weekly.std())
    if cot is not None and len(cot) >= 52:
        x = cot["net_pct"]
        row |= {"cot_net": float(x.iloc[-1]), "cot_pct": float((x <= x.iloc[-1]).mean() * 100),
                "cot_date": str(x.index[-1].date())}
    return row


def chg_from_high(s: pd.Series, is_yield: bool, ppy: int) -> float:
    h = s.tail(ppy).max()
    return float((s.iloc[-1] - h) * 100 if is_yield else (s.iloc[-1] / h - 1) * 100)


def correlations(px: pd.DataFrame, yields: pd.Series | None, names: dict[str, str],
                 n: int = 60) -> pd.DataFrame:
    """Correlation of daily changes over the last n dates on which every market traded."""
    d = {}
    for s in names:
        if s == "US10Y":
            if yields is not None:
                d[s] = yields.rename(s)
        elif s in px:
            d[s] = np.log(px[s])
    x = pd.concat(d, axis=1).dropna().diff().dropna().tail(n)
    return x.corr().rename(index=names, columns=names) if len(x) >= n else pd.DataFrame()


def relative(px: pd.DataFrame, names: dict[str, str], bench: str = "SPY") -> list[dict[str, Any]]:
    """Total return minus the benchmark over one week, one month and three months, in points."""
    rows = []
    for s, n in names.items():
        if s not in px or px[s].last_valid_index() != px[bench].last_valid_index():
            continue                                  # an older last close would mix two weeks
        j = px[[s, bench]].dropna()
        if len(j) <= 63:
            continue
        rel = {k: float(((j[s].iloc[-1] / j[s].iloc[-1 - w]) - (j[bench].iloc[-1] / j[bench].iloc[-1 - w])) * 100)
               for k, w in (("w1", 5), ("m1", 21), ("m3", 63))}
        rows.append({"symbol": s, "name": n, "abs_w1": float((j[s].iloc[-1] / j[s].iloc[-6] - 1) * 100), **rel})
    return sorted(rows, key=lambda r: -r["w1"])
