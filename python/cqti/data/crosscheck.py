"""Compare stored Yahoo closes with a second source. The checks report differences and repair nothing.

One exception, applied at ingest and logged: the VIX. Cboe publishes that index, so where Yahoo's close differs, Cboe's own bar is used."""
from __future__ import annotations

import io
import json
import urllib.request
from typing import Any, Callable

import pandas as pd

from .providers.base import RawFetch

CBOE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
COINBASE = "https://api.exchange.coinbase.com/products/{}/candles?granularity=86400&start={:%Y-%m-%d}&end={:%Y-%m-%d}"
# symbol: (source, kind, tolerance). "%" is a relative gap in percent, "pt" a gap in points.
SECOND = {"^GSPC": ("Cboe", "%", 0.1), "^VIX": ("Cboe", "pt", 0.1), "^TNX": ("US Treasury", "pt", 0.05), "BTC-USD": ("Coinbase", "%", 1.0), "ETH-USD": ("Coinbase", "%", 1.0),
          "SPY": ("State Street", "%", 0.5), "XLE": ("State Street", "%", 0.5), "XLK": ("State Street", "%", 0.5)}


def parse_cboe(body: str) -> pd.Series:
    d = pd.read_csv(io.StringIO(body))
    s = pd.Series(pd.to_numeric(d.iloc[:, -1], errors="coerce").to_numpy(), index=pd.to_datetime(d.iloc[:, 0], format="%m/%d/%Y"))
    return s.dropna().sort_index()


def cboe_vix() -> RawFetch:
    """Cboe's own daily VIX bars, exactly as published."""
    url = CBOE.format("VIX")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        return RawFetch("cboe", "^VIX", "1d", {"url": url}, pd.read_csv(io.StringIO(r.read().decode("utf-8-sig"))))


OFFICIAL: dict[str, Callable[[], RawFetch]] = {"^VIX": cboe_vix}


def official_bars(canon: pd.DataFrame, raw: pd.DataFrame, tol: float = 0.005) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Replace the bar on every shared day whose close differs from the index owner's by more than `tol`. Adds and removes no day."""
    o = raw.rename(columns=str.lower)
    o.index = pd.to_datetime(o["date"], format="%m/%d/%Y").dt.tz_localize("UTC")
    o, out, log = o[["open", "high", "low", "close"]].astype(float).dropna(), canon.copy(), []
    theirs = out["ts"].map(o["close"])
    for i in out.index[(out["close"] - theirs).abs() > tol]:
        b = o.loc[out.at[i, "ts"]]
        log.append({"date": str(out.at[i, "ts"].date()), "was": float(out.at[i, "close"]), "now": float(b["close"])})
        out.loc[i, ["open", "high", "low", "close", "adj_close"]] = [*b, b["close"]]
    return out, log


def split_adjust(nav: pd.Series, splits: pd.Series) -> pd.Series:
    """Put unadjusted fund values on today's share basis, as Yahoo's closes are."""
    out = nav.copy()
    for t, k in splits[splits > 0].items():
        out[out.index < t] /= k
    return out


def coinbase(get: Callable[[str], str], symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Daily UTC closes. The exchange returns at most 300 days a call."""
    out: dict[pd.Timestamp, float] = {}
    a = start
    while a <= end:
        b = min(a + pd.Timedelta(days=290), end)
        out |= {pd.Timestamp(r[0], unit="s"): float(r[4]) for r in json.loads(get(COINBASE.format(symbol, a, b)))}
        a = b + pd.Timedelta(days=1)
    return pd.Series(out, dtype=float).sort_index()


def compare(ours: pd.Series, other: pd.Series, kind: str, tol: float) -> dict[str, Any] | None:
    """Gap = ours minus other on shared days. None without shared days."""
    d = pd.concat([ours, other], axis=1, keys=["a", "b"], join="inner").dropna()
    if d.empty:
        return None
    g = 100 * (d["a"] / d["b"] - 1) if kind == "%" else d["a"] - d["b"]
    w = g.abs()
    return {"days": len(d), "from": str(d.index[0].date()), "last": str(d.index[-1].date()), "last_gap": float(g.iloc[-1]), "typical": float(w.median()), "worst": float(w.max()),
            "worst_day": str(w.idxmax().date()), "over": int((w > tol).sum()), "kind": kind, "tol": tol}


def run(get: Callable[[str], str], closes: dict[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp,
        extra: dict[str, pd.Series] | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Check every symbol in SECOND that is in `closes`, from `start` to `end`. `extra`: series already downloaded (Treasury yield, fund values).
    Returns rows and the reasons for symbols that could not be checked."""
    rows, errors, extra = [], {}, extra or {}
    for s, (src, kind, tol) in SECOND.items():
        if s not in closes:
            continue
        try:
            if src == "Cboe":
                o = parse_cboe(get(CBOE.format({"^GSPC": "SPX", "^VIX": "VIX"}[s])))
            elif src == "Coinbase":
                o = coinbase(get, s, start, end)
            elif extra.get(s) is None:
                raise ValueError("not downloaded")
            else:
                o = extra[s]
            c = closes[s].dropna()
            c.index, o.index = (pd.DatetimeIndex(i).tz_localize(None).normalize() for i in (c.index, o.index))
            r = compare(c[start:end], o, kind, tol)
            if r is None:
                raise ValueError("no shared days")
            rows.append({"symbol": s, "source": src, **r})
        except Exception as e:                                     # one silent source must not hide the others
            errors[s] = f"{src}: {type(e).__name__}: {e}"[:120]
    return rows, errors
