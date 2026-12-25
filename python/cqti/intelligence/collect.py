"""Gather dashboard inputs from the market layer and the latest saved reports. Read-only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def latest(root: Path, pattern: str) -> Path | None:
    """Newest match by name; report folders start with an ISO date."""
    hits = sorted(root.glob(pattern), key=lambda p: p.parent.name)
    return hits[-1] if hits else None


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def comparison(reports: Path) -> dict[str, Any] | None:
    p = latest(reports, "strategy_comparison/[0-9]*/results.json")
    if p is None:
        return None
    rows = [{"strategy": r["strategy"], "universe": r["label"], "status": r["classification"],
             "symbols": sorted(r["symbols"]),
             "bench_sharpe": (r["metrics"]["out_of_sample"].get("primary_benchmark") or {})
             .get("sharpe"),
             **{k: r["metrics"]["out_of_sample"].get(k) for k in
                ("sharpe", "stress_sharpe", "max_drawdown", "cagr")}} for r in _load(p)["results"]]
    return {"path": p.parent.relative_to(reports).as_posix(), "rows": rows}


def portfolio(reports: Path) -> dict[str, Any] | None:
    p = latest(reports, "[0-9]*_portfolio/results.json")
    if p is None:
        return None
    d = _load(p)
    nav = pd.read_csv(p.parent / "nav.csv", index_col=0, parse_dates=True)
    nav = nav[[d["primary"], "buy_and_hold"]] / nav[[d["primary"], "buy_and_hold"]].iloc[0]
    d["nav"] = nav.rename(columns={d["primary"]: "Portfolio", "buy_and_hold": "Buy-and-hold"})
    return d | {"path": p.parent.name}


def paper(reports: Path) -> list[dict[str, Any]]:
    out = []
    for p in sorted(reports.glob("paper/*/latest.json")):
        led = _load(p).get("ledger")
        if led:
            chk = led["reconciliation"]
            out.append({"name": p.parent.name, "last_bar": led["last_bar"], "nav": led["nav"],
                        "drawdown": led["drawdown"], "positions": len(led["positions"]),
                        "late": led["late_orders"],
                        "check": chk if isinstance(chk, str) else "; ".join(chk)})
    return out


def fundamentals(reports: Path) -> dict[str, Any] | None:
    p = latest(reports, "[0-9]*_fundamentals/results.json")
    if p is None:
        return None
    d, rows = _load(p), []
    for s, c in d["companies"].items():
        v = (c.get("valuation") or {}).get("per_share") or {}
        f = c.get("piotroski")
        rows.append({"symbol": s, **{k: c.get(k) for k in ("price", "price_date", "sector", "beta", "beta_raw", "raw_beta_base", "valuation_model",
                                                          "altman_z", "periods", "error", "revenue_cagr", "source", "filled", "filed")},
                     **{k: v.get(k) for k in ("bear", "base", "bull")},
                     "rules": (c.get("screen") or {}).get("rules", []), "a": c.get("assessment"), "model": c.get("valuation") or {},
                     "f_score": f"{f['score']} of {f['n_available']}" if f else "n/a"})
    return {"as_of": str(d["as_of"])[:10], "path": p.parent.name, "rows": rows, "risk_free": d.get("risk_free"), "risk_free_source": d.get("risk_free_source")}
