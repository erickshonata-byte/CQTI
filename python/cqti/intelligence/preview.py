"""Optional preview of another look for the dashboard: a range board (front page) and a workbench (one market in detail).

It reads the `data.json` that `run_cqti.py dashboard` saved and computes nothing new: no forecast, no decision, no
download. The normal dashboard is not touched. The page makes no outside requests. A missing value is shown as n/a, and a
range whose level was not published by the forecast rules is withheld here too."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .fmt import esc
from .trade_plan import GATES

Row = dict[str, Any]
ASSETS = Path(__file__).parent / "assets"
LEVEL = "0.8"
SPANS = ("1 day", "1 week", "2 weeks", "1 month")
TRADES = ("BUY", "SELL")
FIGURES = (("cpi_yoy", "US inflation over a year; the Fed aims for about 2%", "{:.1f}%", "month"),
           ("hy_spread", "extra yield on risky company debt, in points", "{:.2f}", "day"),
           ("gdpnow", "running estimate of US growth, annual rate", "{:.1f}%", "quarter"))


def ok(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def newest(folder: Path) -> Path | None:
    """The newest dated dashboard folder that has a data file."""
    days = sorted(folder.glob("20??-??-??/data.json"))
    return days[-1].parent if days else None


def period(date: Any, step: str) -> str:
    """The period a figure describes, in words; empty when the data give no date."""
    t = pd.to_datetime(str(date or ""), errors="coerce")
    return "" if pd.isna(t) else f"quarter {t.quarter} of {t.year}" if step == "quarter" else f"{t:%B %Y}" if step == "month" else f"{t.day} {t:%B}"


def rel(level: Any, spot: Any, unit: str) -> float | None:
    """Distance from today's price: percent for prices, percentage points for yields."""
    if not (ok(level) and ok(spot)) or (unit != "yield" and spot == 0):
        return None
    return level - spot if unit == "yield" else 100 * (level / spot - 1)


def horizon(v: Row, h: int, span: str) -> Row:
    """One forecast horizon of a market. The range is left out when the forecast rules did not publish its level."""
    f = v["forecast"][str(h)]
    lo, hi = f["interval"].get(LEVEL) or (None, None) if LEVEL in f.get("publish", []) else (None, None)
    held = ((v.get("scores") or {}).get(str(h)) or {}).get("coverage", {}).get(LEVEL)
    r = lambda x: rel(x, v["spot"], v["unit"])  # noqa: E731
    return {"days": h, "span": span, "target": f["target"], "lo": lo, "hi": hi, "mid": f["median"], "rlo": r(lo), "rhi": r(hi), "rmid": r(f["median"]),
            "up": f["p_up"], "held": held}


def market(v: Row, plan: Row, facts: Row, moves: Row) -> Row:
    """Everything the two views need for one market, taken from the saved forecast, plan and market facts."""
    y, fan, trade = v["history"]["y"], v["fan"], v["meta"]["trade"]
    return {"id": v["symbol"], "name": v["name"], "dec": v["dec"], "yield": v["unit"] == "yield", "spot": v["spot"], "date": v["date"], "trade": trade,
            "day": rel(y[-1], y[-2], v["unit"]) if len(y) > 1 else None, "trend": v["regime"]["trend"], "vol": v["regime"]["vol"], "stop": v.get("stop_pct"),
            "call": plan["call"], "why": plan["why"], "existing": plan["existing"], "gates": plan["gates"], "fix": plan["fix"], "cost": plan["cost"],
            "cases": plan["cases"], "main": v["horizons"].index(v["main"]), "h": [horizon(v, h, s) for h, s in zip(v["horizons"], SPANS)],
            "history": v["history"], "fan": {"dates": fan["dates"], "mid": fan["mid"], "lo": fan[f"lo{LEVEL}"], "hi": fan[f"hi{LEVEL}"]},
            "support": facts.get("support"), "resistance": facts.get("resistance"), "moves": moves.get(trade, [])}


def headline(M: list[Row]) -> str:
    """The front page's finding, with fixed wording: never a call that the saved decisions did not make."""
    live = [m for m in M if m["call"] in TRADES]
    if live:
        return f"{len(live)} of {len(M)} markets passed every check: " + ", ".join(f"{m['name']} ({m['call'].lower()})" for m in live) + "."
    if not any(m["gates"][1] for m in M):
        return "Wait. No model has a tested edge, so size for the range."
    return "Wait. No market passes every check."


def payload(d: Row, day: str) -> Row:
    """The page's data, from one day's `data.json`."""
    f, m = d["forecasts"], d["market"]
    plans = {p["symbol"]: p for p in f["plans"]}
    moves: Row = {}
    for x in (f.get("alpha") or {}).get("volatility") or []:
        moves.setdefault(x["symbol"], []).append({"horizon": x["horizon"], "move": x["move"], "r2": x["r2"], "passed": x["passed"]})
    M = [market(v, plans[v["symbol"]], (m.get("cross_asset") or {}).get(v["symbol"]) or {}, moves) for v in f["views"]]
    held = [x for x in (a["h"][1]["held"] for a in M) if ok(x)]
    facts, asof = m.get("facts") or {}, m.get("facts_asof") or {}
    figures = [{"value": f"{100 * sum(held) / len(held):.0f}%", "text": f"of past one-week ranges held, average of {len(held)} markets; 80% intended"}] if held else []
    figures += [{"value": form.format(facts[k]).replace("-", "−"), "text": text, "asof": period(asof.get(k), step)} for k, text, form, step in FIGURES if ok(facts.get(k))]
    events = [{"time": str(pd.Timestamp(e["time"]).tz_convert("Asia/Jakarta").strftime("%d %b, %H.%M WIB")), "name": e["name"], "status": e.get("status", "")}
              for e in sorted(m.get("calendar") or [], key=lambda e: e["time"])[:6]]
    alpha = [{k: r.get(k) for k in ("name", "alpha", "low", "high", "recent", "grade")} for r in ((f.get("alpha") or {}).get("alpha") or {}).get("rows") or []]
    return {"day": day, "closes": max(a["date"] for a in M), "headline": headline(M), "conclusion": f["takeaways"]["conclusion"], "takeaways": f["takeaways"]["items"],
            "figures": figures, "events": events, "markets": M, "alpha": sorted(alpha, key=lambda r: -(r["alpha"] if ok(r["alpha"]) else -9)), "gates": list(GATES),
            "full": f"../dashboard/{day}/index.html"}


def render(d: Row, day: str) -> str:
    """The self-contained preview page."""
    P = payload(d, day)
    data = json.dumps(P, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    face = "".join(f'@font-face{{font-family:Inter;font-weight:{w};font-display:swap;src:url(data:font/woff;base64,{base64.b64encode((ASSETS / "fonts" / f"inter-{w}.woff").read_bytes()).decode()}) format("woff")}}' for w in (400, 600))
    css, js = ((ASSETS / f"preview.{x}").read_text(encoding="utf-8") for x in ("css", "js"))
    return ('<!DOCTYPE html><html lang="en" data-view="board"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'; font-src data:">'
            f'<title>CQTI preview</title><style>{face}{css}</style></head><body><header><b>CQTI</b><nav aria-label="Main"><a href="#board" data-to="board">Range board</a><a href="#workbench" data-to="workbench">Workbench</a>'
            f'<a href="{esc(P["full"])}">Full dashboard</a></nav><span class="asof">Closes of {pd.Timestamp(P["closes"]):%d %B %Y}</span></header><main id="app"><noscript><h1>{esc(P["headline"])}</h1><p>{esc(P["conclusion"])}</p></noscript></main>'
            '<footer>Preview of another layout. Research and paper simulation only: no orders are sent, and nothing here is investment advice. Prices are daily closes, not live.</footer>'
            f'<script type="application/json" id="data">{data}</script><script>{js}</script></body></html>')
