"""Run the market intelligence report end to end: data, analysis, forecasts, composition."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ..config import REPO_ROOT
from . import cross_asset, events, insights, macro_research, official, report, scenarios
from .macro import macro_regime

EXTRA = {"^VIX": {"name": "VIX", "dec": 1}, "JPY=X": {"name": "USD/JPY", "dec": 1}}


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or REPO_ROOT / "config" / "market_report.yaml").read_text(encoding="utf-8"))


def load_analyst(day: date, root: Path | None = None) -> dict[str, Any]:
    """Reviewed text for one issue. There is no default: old commentary must not meet new data."""
    p = (root or REPO_ROOT / "research" / "market_reports") / str(day) / "analyst.yaml"
    if not p.exists():
        raise SystemExit(f"no analyst notes for {day}. Write {p} first (start from the latest one).")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def ten_year(fred: pd.Series | None, curve: pd.Series | None, yahoo: pd.Series | None) -> pd.Series | None:
    """Daily 10-year yield in percent, UTC dates. FRED first, then the Treasury for the days FRED has not published yet.
    Without FRED: Yahoo's history, with the Treasury's figures wherever they exist, so the latest value keeps its source."""
    c = curve.dropna() if curve is not None else None
    if fred is not None:
        y = fred.dropna()
        y = y if c is None else pd.concat([y, c[c.index > y.index[-1]]])
    elif yahoo is not None and yahoo.notna().sum() > 252:
        y = yahoo.dropna()
        y.index = pd.DatetimeIndex(y.index).tz_localize(None)
        y = y if c is None or not len(c) else pd.concat([y[y.index < c.index[0]], c])
    else:
        return None
    return y.tz_localize("UTC")


def assemble(cfg: dict[str, Any], mr: dict[str, Any], analyst: dict[str, Any], close: pd.DataFrame, adj: pd.DataFrame,
             data: dict[str, Any], f: official.Fetcher, now: pd.Timestamp, ledger: Path, write: bool) -> dict[str, Any]:
    """Compute every block. `close`/`adj` are date x symbol frames; `data` comes from official.collect."""
    naive, notes = now.tz_localize(None), []
    M = macro_research.build(data, naive)
    F, px, filled = M["facts"], close.copy(), {}
    for s in ("BTC-USD", "ETH-USD"):
        got = f.attempt(f"Binance {s}", lambda s=s: official.fill_crypto(f, s, close[s], now))
        if got and got[1]:
            px = px.reindex(px.index.union(got[0].index))
            px[s] = got[0]
            filled[mr["assets"][s]["name"]] = [f"{pd.Timestamp(x):%d %B}" for x in got[1]]
    if filled:
        days = sorted({x for v in filled.values() for x in v})
        notes.append(f"{' and '.join(filled)}: Yahoo had no close for {', '.join(days)}. We use Binance (USDT pairs).")
    meta = {**mr["assets"], **EXTRA}
    prices = {s: px[s].dropna() for s in meta if s in px}
    y = ten_year(data.get("DGS10"), M["series"]["curve"]["10 YR"] if "curve" in M["series"] else None, px.get("^TNX"))
    if y is not None:
        prices["US10Y"] = y
        if data.get("DGS10") is None:
            notes.append("FRED did not answer. The 10-year yield uses Yahoo's history" + (" and the US Treasury's own figures for the last two years." if "curve" in M["series"] else "."))
    rows = {s: cross_asset.asset_row(s, m, prices[s], 365 if s.endswith("-USD") else 252, M["series"].get(f"cot {s}"))
            for s, m in meta.items() if s in prices and len(prices[s]) > 252}
    stale = [r["name"] for r in rows.values() if r["date"] != rows["^GSPC"]["date"]]
    if stale:
        notes.append(f"Latest close is not from {rows['^GSPC']['date']} for: {', '.join(stale)}.")
    corr = cross_asset.correlations(px, prices.get("US10Y"), {k: v["name"] for k, v in mr["assets"].items()})
    sectors = {**mr["sectors"], "RSP": "Equal-weight S&P 500"}
    rel = cross_asset.relative(adj, sectors)
    reg = macro_regime(adj, cfg["macro"])
    cal = events.build(f, now, F, analyst.get("events") or [], analyst.get("consensus") or {})
    C, fc, tests = mr["scenarios"], [], []
    for s in C["assets"]:
        if s not in prices:
            continue
        ac = "crypto" if s.endswith("-USD") else "index"
        one, bt = scenarios.forecast(s, mr["assets"][s]["name"], prices[s], C["horizon"].get(ac, C["horizon"]["default"]),
                                     C, s == "US10Y", ac)
        fc.append(one)
        tests.append(bt)
    if write:
        scenarios.record(ledger, fc)
    values = report.names(F, rows, rel, corr)
    text = report.walk({k: v for k, v in analyst.items() if k != "sources"}, values) | {"sources": analyst["sources"]}
    sig = insights.signals(rows, F, rel)
    first = next((e for e in cal["near"] if e["importance"] == 3), None)
    nxt = f"{first['name']}, {first['time'].tz_convert(events.WIB):%d %b}" if first else "Next policy or inflation release"
    if f.reused:
        first = min(pd.Timestamp(x) for x in f.reused.values()).tz_convert(events.WIB)
        notes.append(f"{len(f.reused)} official downloads are saved copies from {first:%d %B, %H.%M} WIB or later.")
    return {"analyst": text, "macro": M, "rows": rows, "corr": corr, "relative": rel, "close": px, "assets": mr["assets"],
            "prices": prices, "sector_missing": [v for s, v in sectors.items() if s not in {r["symbol"] for r in rel}],
            "signals": sig, "stance": insights.stance(sig), "regime": reg["regime"], "labels": reg["labels"],
            "insights": insights.build(rows, F, [r for r in rel if r["symbol"] != "RSP"], corr, nxt),
            "risks": insights.risks(rows, F, rel, corr, cal["near"], mr["risk_impact"], text.get("judged_risks") or {}),
            "near": cal["near"], "later": cal["later"], "ahead": cal["ahead"], "results": events.results(cal["feed"], F, now),
            "forecasts": fc, "reliability": scenarios.reliability([b for b in tests if len(b)]),
            "reused": dict(f.reused), "ledger": scenarios.score_ledger(scenarios.read_ledger(ledger), prices), "errors": dict(f.errors),
            "notes": notes, "now": naive, "generated": now, "live_charts": mr.get("live_charts")}


def snapshot(d: dict[str, Any]) -> dict[str, Any]:
    """JSON-ready copy of every computed number, for audit."""
    M = d["macro"]
    return {"generated_utc": str(d["generated"]), "facts": M["facts"], "facts_asof": M["asof"], "missing": M["missing"],
            "errors": d["errors"], "cross_asset": d["rows"], "relative": d["relative"], "correlation": d["corr"].to_dict(),
            "signals": d["signals"], "stance": d["stance"], "insights": d["insights"], "risks": d["risks"],
            "calendar": [{**e, "time": str(e["time"])} for e in d["near"] + d["later"]],
            "results": [{**r, "time": str(r["time"])} for r in d["results"]], "forecasts": d["forecasts"],
            "reliability": d["reliability"], "ledger": d["ledger"], "notes": d["notes"], "reused": d["reused"]}
