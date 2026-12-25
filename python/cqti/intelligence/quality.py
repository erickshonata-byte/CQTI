"""Data checks shown on the dashboard. Each one is computed from the numbers on the page.

A check never repairs anything. Status: OK, CHECK (usable with care), GAP (missing or not verifiable)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

Row = dict[str, Any]
# Two sources for the same market: the series shown and a traded fund. Daily moves should be close.
PAIRS = (("^GSPC", "SPY", "S&P 500"), ("^NDX", "QQQ", "Nasdaq 100"), ("GC=F", "GLD", "gold"), ("CL=F", "USO", "crude oil"), ("DX-Y.NYB", "UUP", "the dollar"))
US_HOURS = {(8, 15), (8, 30), (9, 15), (9, 45), (10, 0), (11, 0), (11, 30), (13, 0), (14, 0), (14, 30), (16, 0)}   # New York release times
NAMES = {"core pce yoy": "core PCE inflation", "pce yoy": "PCE inflation", "core cpi yoy": "core CPI inflation", "cpi yoy": "CPI inflation", "new homes": "new home sales",
         "sentiment": "consumer sentiment", "payrolls": "payrolls"}
SLOW = {"gdp", "gdpnow", "ea_gdp"}                          # quarterly series may be older


def checks(m: Row, r: Row, d: Row, fx: Row | None = None, move_gap: float = 1.0, yield_gap: float = 0.05, old_days: int = 75) -> list[dict[str, str]]:
    """`m`: market_report.assemble, `r`: saved research, `d`: signal study. Gaps are percentage points."""
    out: list[dict[str, str]] = []

    def add(name: str, bad: bool, detail: str, gap: bool = False) -> None:
        out.append({"name": name, "status": ("GAP" if gap else "CHECK") if bad else "OK", "detail": detail})

    rows, F, px = m["rows"], m["macro"]["facts"], m["close"]
    ref = rows["^GSPC"]["date"]
    late = [f"{x['name']} ({x['date']})" for x in rows.values() if x["date"] != ref]
    add("Latest closes", bool(late), f"Different date from the S&P 500 ({ref}): {', '.join(late)}." if late else f"Every market on this page has its close of {ref}.")
    gone = {**m["macro"].get("missing", {}), **m["errors"]}
    add("Missing series", bool(gone), "; ".join(f"{k}: {v}" for k, v in gone.items()) + "." if gone else "Every automatic series arrived.", True)
    old = sorted({k.split("_")[0] if k not in F else k for k, v in (m["macro"].get("asof") or {}).items()
                  if not k.endswith(("_prev", "_chg7", "_chg28", "_chg91", "_ytd", "_m1", "_w1", "_d1", "_mom", "_ann3")) and k not in SLOW
                  and (m["now"] - pd.Timestamp(v)).days > old_days})
    add("Old economic figures", bool(old), f"The latest value describes a period that began more than {old_days} days ago: {', '.join(NAMES.get(y := x.replace('_', ' '), y) for x in old)}."
        if old else "Every monthly figure is recent.")
    far, seen = [], 0
    for a, b, name in PAIRS:
        if a in px and b in px:
            x = px[[a, b]].dropna().iloc[-2:]
            if len(x) == 2:
                seen += 1
                g = 100 * (x.iloc[1] / x.iloc[0] - 1)
                if abs(g[a] - g[b]) > move_gap:
                    far.append(f"{name} {g[a]:+.1f}% against {g[b]:+.1f}% for {b}")
    add("Two sources, same market", bool(far), (f"Last daily move differs by more than {move_gap:g} point: {'; '.join(far)}. Funds close at a different hour and hold other contracts."
                                              if far else f"The last daily moves of {seen} markets agree with a fund within {move_gap:g} point."), not seen)
    pc = (fx or {}).get("price_checks")
    if pc:
        off = [f"{x['symbol']} {x['last_gap']:+.2f}{x['kind'].replace('pt', ' points')} against {x['source']} on {x['last']}" for x in pc["rows"] if abs(x["last_gap"]) > x["tol"]]
        miss = f" Not checked today: {', '.join(pc['errors'])}." if pc["errors"] else ""
        ok = ", ".join(f"{x['symbol']} ({x['source']})" for x in pc["rows"])
        add("Prices, independent source", bool(off or pc["errors"]), (f"Too far apart: {'; '.join(off)}." if off else f"The latest closes match a second source: {ok}." if ok else "No second source answered.") + miss, not pc["rows"])
    if "^TNX" in px and "US10Y" in m["prices"]:
        a, b = px["^TNX"].dropna(), m["prices"]["US10Y"]
        t = a.index.intersection(b.index)
        if len(t):
            g = float(a[t[-1]] - b[t[-1]])
            add("10-year yield, two sources", abs(g) > yield_gap, f"Yahoo and the US Treasury differ by {abs(100 * g):.0f} basis points on {t[-1]:%d %B}.")
    bad = [k for k, lo, hi in (("y10", 0, 20), ("y2", 0, 20), ("core_pce_yoy", -5, 25), ("fear_greed", 0, 100)) if k in F and not lo <= F[k] <= hi]
    bad += [x["name"] for x in rows.values() if not np.isfinite(x["last"]) or x["last"] <= 0]
    add("Units", bool(bad), f"Outside the plausible range: {', '.join(bad)}." if bad else "Prices are positive. Yields, inflation and index levels are in their expected units.")
    ev = m["ahead"]
    odd = [e["name"] for e in ev if e["time"].tzinfo is None or e["time"] <= m["generated"]]
    odd += [e["name"] for e in ev if e["country"] == "US" and (t := e["time"].tz_convert("America/New_York")) and (t.hour, t.minute) not in US_HOURS]
    add("Dates and time zones", bool(odd), f"Unusual time: {', '.join(dict.fromkeys(odd))}." if odd else
        "All events carry a time zone and lie ahead. US releases fall on usual New York hours, then are shown in WIB.")
    non = [e["name"] for e in ev if e["consensus"] is None and e["time"] <= m["generated"] + pd.Timedelta(days=14)]
    add("Consensus figures", bool(non), f"No verified consensus for {len(non)} of the next {sum(e['time'] <= m['generated'] + pd.Timedelta(days=14) for e in ev)} main events. They show n/a.", True)
    loose = [e["name"] for e in m["near"] if e["status"] != "confirmed"]
    add("Event dates", bool(loose), f"From a secondary calendar, not the publisher: {', '.join(loose)}." if loose else "All dates come from the publisher.")
    for x in m["analyst"].get("conflicts") or []:
        add("Sources disagree", True, x)
    if m["reused"]:
        add("Saved copies", True, f"{len(m['reused'])} official downloads are saved copies from earlier today or before. Run the dashboard without --no-ingest to refresh them.")
    f = r.get("fundamentals")
    if f:
        C = [c for c in f["rows"] if c.get("price") is not None]
        new = max((c["price_date"] or "" for c in C), default="")
        st = [f"{c['symbol']} ({c['price_date']})" for c in C if c["price_date"] != new]
        add("Company prices", bool(st) or new < ref, (f"Older than {max(new, ref)}: {', '.join(st) or 'all companies'}." if st or new < ref else f"All from {new}."))
        fl = [c["symbol"] for c in C if c["a"] and c["a"]["flags"]]
        add("Company valuations", bool(fl), f"The model needs extra caution for {', '.join(fl)}. Reasons are listed with each company." if fl else "No valuation raised a flag.")
    ok = sum(v["var_test"]["kupiec_p"] > .05 and v["var_test"]["independence_p"] > .05 for v in d["assets"])
    add("Daily loss estimates", ok < len(d["assets"]), f"{ok} of {len(d['assets'])} assets pass both tests since 2021.")
    if not r.get("limits"):
        add("Risk limits", True, "No approved limits exist. Every proposed position is blocked.", True)
    return out
