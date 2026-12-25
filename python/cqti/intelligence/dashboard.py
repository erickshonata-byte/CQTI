"""The CQTI dashboard: one self-contained page for markets, economy, signals, strategies and risk.

It joins four inputs: the weekly market analysis (`market_report`), the signal study
(`quant_insights`), saved strategy and company reports (`collect`), and the analyst's text.
The page makes no outside requests. A missing input is shown as missing."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import load_config
from ..data.calendars import NYSEApproxCalendar
from ..research.signal_lab import SIGNALS
from . import brief, overview, quality
from . import alpha_view as av
from . import desk_view as dv
from . import forecast_view as fv
from . import implied_view as mv
from . import intel_view as iv
from . import plan_view as pv
from . import premia_view as prv
from . import lab_view as lv
from . import report as rp
from .fmt import esc, num
from .insights import sgn
from .quant_insights import NAMES, pct
from .scenarios import rounded

ASSETS = Path(__file__).parent / "assets"
LINK = {"SPY": "^GSPC", "QQQ": "^NDX", "IEF": "US10Y", "GLD": "GC=F", "UUP": "DX-Y.NYB", "BTC-USD": "BTC-USD",
        "ETH-USD": "ETH-USD"}                          # traded asset -> market in the weekly outlook
NAV = (("Overview", (("summary", "Overview"),)),
       ("Macro Intelligence", (("economy", "Global macro"), ("week", "Calendar"), ("geopolitics", "Geopolitics"), ("liquidity", "Liquidity and credit"))),
       ("Market Intelligence", (("markets", "Markets"), ("breadth", "Breadth"), ("sectors", "Sectors"), ("factors", "Styles"), ("volatility", "Volatility"), ("regimes", "Regimes"), ("flows", "Flows and positions"))),
       ("Cross-Asset", (("relations", "Links between markets"), ("contagion", "Contagion"))),
       ("Quantitative Forecasts", (("forecast", "Forecast overview"), ("implied", "Market-implied outlook"), ("explorer", "Forecast explorer"), ("regression", "Forecast against actual"), ("modellab", "Model laboratory"), ("simulations", "Scenarios and simulations"), ("validation", "Forecast validation"))),
       ("Fundamental Research", (("valuation", "Valuation"), ("earnings", "Earnings"), ("companies", "Company research"))),
       ("Strategy Laboratory", (("lab", "Strategy comparison"), ("premia", "Risk premia and coins"), ("alpha", "Alpha analysis"), ("evidence", "Signals and all tests"))),
       ("Investment Opportunities", (("theses", "Investment theses"), ("catalysts", "Catalysts"), ("decision", "Decision matrix"), ("plans", "Quant trade plans"))),
       ("Portfolio Intelligence", (("allocation", "Asset allocation"), ("attribution", "Attribution"))),
       ("Risk Monitor", (("risk", "Risk engine and losses"), ("stress", "Stress tests"))),
       ("Forecast Ledger", (("record", "Track record"),)),
       ("Methodology", (("method", "Method and sources"), ("quality", "Data checks"))))
MERGED = {"changes": "theses", "concentration": "risk", "insights": "decision"}   # shown inside another chapter; the old addresses still work
ABOUT = {"Macro Intelligence": "Growth, inflation, policy and money: the forces behind every price.", "Market Intelligence": "What prices, participation and positions say today.",
         "Cross-Asset": "What moves together, and what happens in a sell-off.", "Quantitative Forecasts": "Ranges and chances from tested models, with their errors in view.",
         "Fundamental Research": "What companies earn, and what the market pays for it.", "Strategy Laboratory": "Every rule, tested the same way, after costs.",
         "Investment Opportunities": "Ideas with evidence for and against. None is a signal until it passes its tests.", "Portfolio Intelligence": "Where money, risk and results come from.",
         "Risk Monitor": "How much can be lost, and what the risk engine allows.", "Forecast Ledger": "Forecasts recorded before the outcome and never changed.", "Methodology": "How the numbers are made, and where they can fail."}
ICON = {"Overview": "M2 8.5 8 3l6 5.5M4 7.5V13h8V7.5", "Macro Intelligence": "M8 2a6 6 0 1 0 0 12A6 6 0 0 0 8 2ZM2 8h12M8 2c2.2 2 2.2 10 0 12M8 2c-2.2 2-2.2 10 0 12", "Market Intelligence": "M2 12l4-5 3 3 5-7M10.5 3H14v3.5",
        "Cross-Asset": "M4 6a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM12 14a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM12 6a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM6 4h4M5.4 5.4l5.2 5.2M12 6v4", "Quantitative Forecasts": "M2 9h4l8-5M6 9l8 0M6 9l8 5M6 3v11",
        "Fundamental Research": "M3 2h7l3 3v9H3ZM10 2v3h3M5.5 8h5M5.5 11h5", "Strategy Laboratory": "M6 2v4L2.5 13a.8.8 0 0 0 .7 1h9.6a.8.8 0 0 0 .7-1L10 6V2M5 2h6M4.5 10h7", "Investment Opportunities": "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12ZM8 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6ZM8 8h.01",
        "Portfolio Intelligence": "M8 2v6h6A6 6 0 1 1 8 2ZM10.5 2.5a6 6 0 0 1 3 3h-3Z", "Risk Monitor": "M8 2l5 2v4c0 3-2 5-5 6-3-1-5-3-5-6V4ZM8 5.5v3M8 11h.01", "Forecast Ledger": "M3 2h10v12H3ZM5.5 5.5l1 1 2-2M5.5 10l1 1 2-2M10.5 6h.01M10.5 10.5h.01", "Methodology": "M3 3c2-1 4-.6 5 .5C9 2.400 11 2 13 3v10c-2-1-4-.6-5 .5-1-1.100-3-1.500-5-.5ZM8 3.500v10"}
SKILLS = [  # skill, CFA area, what it does on this page
    ("technical-analysis", "Quantitative Methods", "Trend and breakout rules, 200-day average, 55-day levels, average range for stops"),
    ("momentum-strategies", "Equity and Alternative Investments", "12-month momentum without the latest month, and the relative strength ranking"),
    ("mean-reversion", "Quantitative Methods", "The stretch signal: two standard deviations from the 20-day mean, with a time stop"),
    ("volatility-modelling", "Quantitative Methods, Derivatives", "EWMA, 21-day and GARCH forecasts. The model with the lowest error before 2021 is used"),
    ("market-regime-analysis", "Economics, Portfolio Management", "Bull, bear, sideways or transition label, and the two-state turbulence model"),
    ("quantitative-risk-management", "Portfolio Management", "Daily loss estimates with breach tests, correlation, position size, risk engine veto"),
    ("fundamental and equity skills", "Financial Statement Analysis, Equity", "Quality and health rules, cash-flow value, margin of safety"),
    ("quantitative-backtesting", "Quantitative Methods, Ethics", "Rules fixed first, next-open trades, costs at 1x and 2x, corrections for many tests, overfitting checks"),
    ("economics", "Economics", "Macro drivers, publication delays and the macro forecast model"),
]


def clean(x: Any) -> Any:
    """JSON-ready: non-finite numbers become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    return (round(x, 6) if math.isfinite(x) else None) if isinstance(x, float) else x


def day(x: Any) -> str:
    t = pd.Timestamp(x)
    return f"{t.day} {t:%B %Y}"


# ------------------------------------------------------------------ data for the script
def series(v: dict[str, Any], years: int = 3) -> dict[str, Any]:
    s, n = v["_series"], years * v["ppy"]
    i = s["c"].index[-n:]
    out = {"dates": [f"{t:%Y-%m-%d}" for t in i]}
    for k in ("c", "ma", "hi", "lo", "vol", "turb", "z"):
        out[k] = None if s[k] is None else [float(f"{x:.5g}") if math.isfinite(x) else None for x in s[k].reindex(i)]
    return out


def weekly(w: pd.DataFrame, last: Any) -> dict[str, Any]:
    w = w.resample("W-FRI").last().dropna()
    end = pd.Timestamp(last).tz_localize(None)
    i = w.index.tz_localize(None)
    return {"dates": [f"{min(t, end):%Y-%m-%d}" for t in i], **{c: w[c].round(4).tolist() for c in w}}


def outlook(m: dict[str, Any] | None, sym: str) -> dict[str, Any] | None:
    """This week's probabilities and the analyst's lean for the market behind a traded asset."""
    f = next((x for x in (m or {}).get("forecasts", []) if x["symbol"] == LINK.get(sym)), None)
    if f is None or "prob" not in f:
        return None
    a = m["analyst"]
    lean = (a.get("lean") or {}).get(f["symbol"])
    return {"name": f["name"], "fund": sym != f["symbol"], "target": f["target"], "prob": rounded(f["prob"]), "lower": f["lower"], "upper": f["upper"],
            "dec": m["assets"][f["symbol"]]["dec"], "unit": "%" if f["unit"] == "yield" else "",
            "view": lean and lean["view"], "why": lean and rp.rich(lean["why"], a["sources"])}


def payload(d: dict[str, Any], q: dict[str, Any], m: dict[str, Any] | None, r: dict[str, Any], fx: dict[str, Any] | None = None) -> dict[str, Any]:
    assets = [{k: x for k, x in v.items() if k != "_series"}
              | {"series": series(v), "nav": weekly(pd.DataFrame(d["nav"][v["symbol"]]), v["date"]), "outlook": outlook(m, v["symbol"])}
              for v in d["assets"]]
    p = r["portfolio"]
    return clean({"assets": assets, "signals": list(SIGNALS), "names": NAMES, "tests": d["tests"], "pooled": d["pooled"],
                  "corr": d["corr"], "start": assets[0]["symbol"], "target_vol": q["sizing"]["target_vol"],
                  "stop_atr": q["sizing"]["stop_atr"], "portfolio": p and weekly(p["nav"], p["nav"].index[-1]),
                  "fx": fv.payload(fx, m) if fx and m else None})


# ------------------------------------------------------------------ html pieces
def sec(sid: str, title: str, sub: str, body: str) -> str:
    return f'<section id="{sid}"><div class="sec"><h2>{title}</h2><p class="mut">{sub}</p></div>{body}</section>'


def rep(body: str) -> str:
    """Blocks shared with the report keep their own table and figure styles."""
    return f'<div class="rp scroll">{body}</div>'


def more(title: str, body: str) -> str:
    return f"<details><summary>{title}</summary>{body}</details>"


def missing(what: str, cmd: str) -> str:
    return f'<p class="mut">No {esc(what)} yet. Create it with <code>python run_cqti.py {esc(cmd)}</code>.</p>'


def kpis(items: list[tuple[str, str, str]]) -> str:
    return '<div class="kpis">' + "".join(f"<div><span>{a}</span><b>{b}</b><em>{c}</em></div>" for a, b, c in items) + "</div>"


def summary(d: dict[str, Any], q: dict[str, Any], m: dict[str, Any] | None, r: dict[str, Any], T: Any, fx: dict[str, Any] | None = None, R: dict[str, Any] | None = None) -> str:
    """The executive brief. Without a forecast study it shows the signal result and the market state only."""
    if fx and m:
        return overview.page(fx, d, m, r, T, R)
    V, n, good = d["assets"], len(d["assets"]), sum(t["grade"] == "Supported" for t in d["tests"])
    act = [f"{v['name']}: {v['decision']['call'].lower()}" for v in V if v["decision"]["call"] not in ("WAIT", "NO TRADE")]
    why = [f"{good} of {len(d['tests'])} signal tests passed." if good else "No signal has shown that it predicts direction."]
    if all(v["risk_action"] == "VETO" for v in V):
        why.append("The risk engine also blocks every position: " + V[0]["risk_reason"])
    top = [("Risk stance", esc(m["stance"][0]), f"of {len(m['signals'])} market signals"), ("Market regime", esc(m["regime"][:1].upper() + m["regime"][1:]), "read from market prices")] if m else []
    k = kpis([*top, ("Signal tests passed", f"{good} of {len(d['tests'])}", "since 2021, after costs"), ("Approved positions", str(brief.approved(r)), "by the risk engine")])
    words = f'<div class="pans">{brief.panel("The week in short", "<p>" + T(m["analyst"]["summary"]) + "</p>", "Judgement")}</div>' if m and m["analyst"].get("summary") else ""
    return f'<section id="summary"><div class="call"><strong>{esc(", ".join(act) or f"Wait on all {n} assets")}</strong><p>{esc(" ".join(why))}</p></div>{k}{words}</section>'


def insight_grid(d: dict[str, Any], m: dict[str, Any] | None) -> str:
    out = '<h3 class="grp">From the signal tests</h3><div class="finds">' + "".join(
        f'<div><h3>{esc(f["title"])}</h3><p>{esc(f["text"])}</p><p class="use">{esc(f["use"])}</p></div>' for f in d["findings"]) + "</div>"
    if m and m["insights"]:
        out += '<h3 class="grp">From this week\'s markets</h3><div class="finds">' + "".join(
            f'<div><h3>{esc(i["title"])}</h3><p>{esc(i["observation"])} {esc(i["evidence"])}</p><p class="use">{esc(i["implication"])}</p>'
            f'<p class="mut">Catalyst: {esc(i["catalyst"])}<br>Wrong if: {esc(i["invalidation"])}</p></div>' for i in m["insights"][:6]) + "</div>"
    return sec("insights", "Trading insights", "Bold text: how to use it", out)


def markets(m: dict[str, Any] | None) -> str:
    out = '<div class="scroll"><table id="board"></table></div>'
    if m:
        cot = next((r["cot_date"] for r in m["rows"].values() if "cot_date" in r), "n/a")
        out += more("Indices, yields, oil and support levels", rep(rp._asset_table(m["rows"], m["assets"]))
                    + '<p class="mut">Trend: up above both the 50-day and 200-day averages, down below both. Volatility: 21-day, yearly, with '
                    f"its five-year percentile. Fund position: net futures in % of open interest, with its three-year percentile, CFTC, {cot}.</p>")
    return sec("markets", "Markets", "Choose a row to open its charts", out + '<div class="cbox" id="mcompare" style="margin-top:20px"></div>') + """
<section id="detail"><div class="row" id="tabs"></div><div class="detail"><div id="read"></div><div>
<div class="chead"><h3 id="ptitle"></h3><div class="tools" id="range"><button data-y="0.5">6M</button><button data-y="1">1Y</button><button data-y="3">3Y</button></div></div>
<div id="pkey"></div><div class="ch" id="price"></div>
<div class="duo"><div><div class="chead"><h3>Volatility, yearly</h3><div id="vkey"></div></div><div class="ch" id="vol"></div></div>
<div><div class="chead"><h3>Stretch: distance from 20-day mean</h3><span class="mut">standard deviations</span></div><div class="ch" id="z"></div></div></div>
<div style="margin-top:18px"><div class="chead"><h3>Would following a signal have helped? Growth of 1 since 2021</h3><div id="nkey"></div></div><div class="row" id="sigs"></div><div class="ch" id="nav"></div><p class="mut" id="nstat" style="margin-top:6px"></p></div>
</div></div></section>"""


def week(m: dict[str, Any], T: Any) -> str:
    a = m["analyst"]
    return sec("week", "Economic calendar", "Jakarta time (WIB)", brief.timeline(m["near"]) + '<h3 class="grp">What each event usually does</h3>'
               + rep(rp.calendar(m["near"], m["later"], a.get("forecasts") or {}, T)) + '<h3 class="grp">Released this week</h3>' + rep(brief.released(m)))


def economy(m: dict[str, Any], T: Any, board: str = "") -> str:
    cards = "".join(brief.transmission(x, T) for x in m["analyst"].get("macro") or [])
    figs = "".join([*rp.macro_charts(m), rp.sector_fig(m)])
    note = '<p class="mut">Arrows show the usual effect on each channel. Interpretation is our judgement. Small numbers refer to the source list.</p>' if cards else ""
    cards = f'<h3 class="grp">From event to market</h3><div class="tms">{cards}</div>' if cards else ""
    return sec("economy", "Global macro", "What drives every other market", f'{board}{cards}{note}<div class="rp three figs">{figs}</div>' + more("All US indicators", rep(rp._macro_table(m["macro"]))))


def evidence(d: dict[str, Any], r: dict[str, Any], models: bool = False, every: dict[str, Any] | None = None) -> str:
    n = len(d["tests"])
    out = ("<p>The forecast models have their own tests in <a href='#modellab'>Model laboratory</a>.</p>" if models else "") + prv.together(every) + f"""<h3 class="grp">Signals: t-statistic since 2021</h3><div class="two"><div class="scroll"><table id="heat" class="heat"></table></div><div>
<p>Green means prices later moved the way the signal pointed. Red means they moved the other way. Strong, consistent skill would fill a column with dark green. Above about 2 would suggest real skill. \u25CB weak, \u2605 supported.</p>
<p style="margin-top:8px">A signal is supported only if it worked before and after 2021, survives the correction for {n} tests, and beats holding the asset after double costs. These rules were written down before the first run.</p>
<p style="margin-top:8px">The test removes each asset's own average return, so a signal gets no credit because the asset rose.</p></div></div>"""
    out += more(f"All {n} test results", '<div class="scroll"><table id="tests"></table></div>')
    out += '<h3 class="grp">Full strategies: out of sample, after costs</h3>'
    c, p = r["comparison"], r["portfolio"]
    tag = lambda s: f'<span class="tag {"w" if s.upper().startswith("REJECT") else ""}">{esc(s.capitalize())}</span>'
    left = rep(rp.table(["Strategy", "Traded on", "Result", "Sharpe", "Sharpe, 2x costs", "Buy and hold", "Deepest fall", "Return a year"],
                        [[esc(x["strategy"]), esc(x["universe"]), tag(x["status"]), num(x["sharpe"]), num(x["stress_sharpe"]), num(x["bench_sharpe"]),
                          num(x["max_drawdown"], "%"), num(x["cagr"], "%")] for x in c["rows"]], (0, 1, 2)))         if c else missing("strategy comparison", "compare")
    if p:
        a, b, v = p["metrics"][p["primary"]]["out_of_sample"], p["benchmark"]["out_of_sample"], p["sharpe_diff_ci"][p["primary"]]
        right = ('<div class="chead"><h3>All strategies in one portfolio: growth of 1</h3><div id="pfkey"></div></div><div class="ch" id="pf"></div>'
                 f'<p class="mut">{esc(p["conclusion"].capitalize())}. Out-of-sample Sharpe ratio {num(a["sharpe"])} against {num(b["sharpe"])} for buy and hold. '
                 f'Difference {num(v[0])}, 95% interval {num(v[1])} to {num(v[2])}. Deepest fall {num(a["max_drawdown"], "%")} against {num(b["max_drawdown"], "%")}.</p>')
    else:
        right = missing("portfolio run", "portfolio")
    out += f'<div class="two"><div>{left}</div><div>{right}</div></div>'
    out += more("What each strategy would hold today", rep(rp.table(
        ["Strategy", "Date", "Research result", "Proposed weights", "After the risk engine"],
        [[esc(s[k]) for k in ("strategy", "date", "status", "proposed", "decision")] for s in r["signals"]], (0, 1, 2, 3, 4))))
    if p:
        out += more("Where the portfolio result came from", rep(
            rp.table(["Asset", "Contribution"], [[esc(k.replace("_", " ")), num(x, "%")] for k, x in sorted(p["contribution_oos"].items(), key=lambda t: -t[1])])
            + rp.table(["Group, against buy and hold", "Allocation", "Selection", "Interaction", "Trading", "Costs"],
                       [[esc(g), *[num(x[k], "%") for k in ("allocation", "selection", "interaction", "trading", "costs")]] for g, x in p["brinson_oos"].items()])))
    if r["paper"]:
        out += more("Paper accounts (simulated)", rep(rp.table(
            ["Account", "Last bar", "Value", "Drawdown", "Open positions", "Late orders", "Ledger check"],
            [[esc(x["name"]), esc(x["last_bar"]), num(x["nav"]), num(x["drawdown"], "%"), esc(x["positions"]), esc(x["late"]), esc(x["check"])] for x in r["paper"]])))
    return sec("evidence", "Do the rules work?", "Tests of every signal and strategy in CQTI", out)


def risk(d: dict[str, Any], q: dict[str, Any], m: dict[str, Any] | None, r: dict[str, Any], T: Any, fx: dict[str, Any] | None = None) -> str:
    models = [[esc(v["name"]), esc(v["vol_model"]), num(v["vol_dm"]), num(v["vol_bias"])] for v in d["assets"]]
    out = f"""<h3 class="grp">From signal to position</h3>{brief.ladder(d, r, fx)}
<div class="two" style="margin-top:22px"><div><div class="chead"><h3>Estimated loss on a bad day</h3><div class="key"><span><i class="box" style="background:var(--hot)"></i>Average of the worst 1 in 40</span><span><i class="box" style="background:var(--s1)"></i>Exceeded 1 day in 20</span></div></div><div class="ch" id="var"></div></div>
<div><div class="chead"><h3>Correlation, last {q["correlation_bars"]} trading days</h3></div><div class="scroll"><table id="corr" class="heat corr"></table></div>
<p class="mut">Average {num(d["corr"]["avg"])}, against {num(d["corr"]["avg_old"])} in the period before. The {len(d["assets"])} assets behave like about {d["corr"]["bets"]:.1f} separate bets.</p></div></div>"""
    out += brief.loss_test(d) + brief.stress(r)
    out += more("Which volatility model is used?", rep(rp.table(["Asset", "Model used", "t against 21-day average", "Actual / forecast volatility"], models, (0, 1)))
                + '<p class="mut">Since 2021. A ratio near 1 is good.</p>')
    if m:
        out += ('<h3 class="grp">What could go wrong, ranked</h3>' + rep(rp.risk_table(m, T))
                + '<p class="mut">Warning (0 to 3) is measured from the data on this page, except * which is our judgement. Impact (1 to 3) is a fixed assumption. '
                "Score is impact times warning, not a probability.</p>"
                + more(f"Why the stance is {esc(m['stance'][0].lower())}", rep(rp.signal_table(m))
                       + f'<p class="mut">Risk-on or risk-off needs a net three votes of {len(m["signals"])}. The cut-offs are assumptions.</p>'))
    return sec("risk", "Risk", "The risk engine has the last word", out)


def companies(r: dict[str, Any]) -> str:
    f = r["fundamentals"]
    return sec("companies", "Companies", f"As of {day(f['as_of'])}" if f else "", brief.companies(f, load_config()["fundamentals"]) if f else missing("company research", "fundamentals --ingest"))


def sources(d: dict[str, Any], m: dict[str, Any] | None, T: Any) -> str:
    out = '<h3 class="grp">Skills applied</h3>' + rep(rp.table(["Skill", "CFA area", "Used for"], [list(x) for x in SKILLS], (0, 1, 2)))
    notes = [esc(x) for x in d["notes"]]
    if m:
        gaps = "; ".join(f"{k}: {v}" for k, v in {**m["macro"]["missing"], **m["errors"]}.items())
        notes += [T(x) for x in [*m["notes"], *(m["analyst"].get("notes") or [])]]
        notes += [esc(f"Unavailable or too old: {gaps}.")] if gaps else []
        out += f'<h3 class="grp">Weekly probabilities</h3><div class="rp">{rp.method(m)}</div>'
    notes += ["Prices are Yahoo daily bars, checked against Cboe, Coinbase, the US Treasury and State Street where they publish the same market. Wrong VIX bars are replaced by Cboe's own. Funds stand in for indices, gold, bonds and the dollar where a rule must be tradable.",
              "The assets were chosen today, and several are known winners. Earlier CQTI work already used 2021 onwards, so the test period is not untouched.",
              "Results are historical simulations, not forecasts of return and not investment advice. No signal or strategy here is validated. No orders are sent.",
              "Prepared with the help of AI for personal research."]
    out += '<h3 class="grp">Limits</h3><ul class="mut">' + "".join(f"<li>{x}</li>" for x in notes) + "</ul>"
    if m:
        out += f'<h3 class="grp">Sources</h3><div class="rp">{rp.source_list(m["analyst"]["sources"])}</div>'
    return sec("method", "Method and sources", "", out)


def look() -> tuple[str, str]:
    """Styles with the embedded typeface, and the script. Both are kept in small files and joined here."""
    face = "".join(f'@font-face{{font-family:Inter;font-weight:{w};font-display:swap;src:url(data:font/woff;base64,{base64.b64encode((ASSETS / "fonts" / f"inter-{w}.woff").read_bytes()).decode()}) format("woff")}}' for w in (400, 600))
    read = lambda *names: "\n".join((ASSETS / n).read_text(encoding="utf-8") for n in names)  # noqa: E731
    return face + read("tokens.css", "components.css", "shell.css"), read("core.js", "views.js", "live.js", "app.js")


def calendar_days(now: pd.Timestamp) -> dict[str, list[str]]:
    """Full closures and early closes of the New York exchange around today, for the market clock."""
    a, b = now.tz_convert(None).normalize() - pd.Timedelta(days=7), now.tz_convert(None).normalize() + pd.Timedelta(days=120)
    hol = [t for t in NYSEApproxCalendar().holidays(a, b) if not (t.month == 12 and t.day == 31)]
    early = [t for y in {a.year, b.year} for t in (pd.Timestamp(y, 12, 24), pd.Timestamp(y, 7, 3), pd.Timestamp(y, 11, 1) + pd.offsets.WeekOfMonth(week=3, weekday=3) + pd.Timedelta(days=1)) if a <= t <= b and t.dayofweek < 5 and t not in hol]
    return {"holidays": [f"{t:%Y-%m-%d}" for t in hol], "early": sorted(f"{t:%Y-%m-%d}" for t in early)}


def search_index(have: dict[str, str], fx: dict[str, Any] | None, R: dict[str, Any] | None, r: dict[str, Any]) -> list[list[str]]:
    """What the search box can find: assets, chapters, companies and theses. Each entry: title, kind, target, extra words."""
    out = [[v["name"], "Asset", f"asset-{overview.slug(v['name'])}", v["symbol"]] for v in (fx or {}).get("views", [])] if fx and "forecast" in have else []
    out += [[t, g, i, ""] for g, xs in NAV for i, t in xs if have.get(i)]
    out += [[t, "Section", i, ""] for i, t in (("changes", "Thesis changes"), ("concentration", "Concentration and tails"), ("insights", "Trading insights")) if f'id="{i}"' in have.get(MERGED[i], "")]
    N = (R or {}).get("notes") or {}
    out += [[t["name"], "Thesis", "theses", ""] for t in N.get("theses") or [] if have.get("theses")]
    out += [[c["symbol"], "Company research", "companies", c.get("sector") or ""] for c in ((r["fundamentals"] or {}).get("rows") or [])]
    e = ((R or {}).get("earnings") or {}).get("table")
    return out + ([[str(x["name"]), "Earnings", "earnings", str(s)] for s, x in e.iterrows()] if e is not None and have.get("earnings") else [])


SETTINGS = ('<div id="prefs" role="dialog" aria-label="Settings"><h3>Theme</h3><div class="row"><button data-set="theme:dark">Dark</button><button data-set="theme:light">Light</button></div>'
            '<h3>Table density</h3><div class="row"><button data-set="density:comfortable">Comfortable</button><button data-set="density:compact">Compact</button></div>'
            '<h3>Live prices</h3><div class="row"><button data-set="live:on">On</button><button data-set="live:off">Off</button></div><p class="mut">On: this page connects to TradingView and Binance, and they see your internet address.</p>'
            '<h3>Print</h3><div class="row"><button id="all">Print all chapters</button></div>'
            '<h3>Keys</h3><p class="mut"><kbd>/</kbd> or <kbd>Ctrl K</kbd> search. <kbd>Esc</kbd> closes. Arrow keys read a selected chart.</p></div>')


def start_page(folder: Path, root: Path, front: Path | None = None) -> Path | None:
    """Write `root`/index.html, which opens the page in folder `front`, or else the newest dated dashboard in `folder`.
    The website's short address needs it."""
    days = sorted(p.parent.name for p in folder.glob("20??-??-??/index.html"))
    if not days or not folder.resolve().is_relative_to(root.resolve()):
        return None
    to = f"{front.resolve().relative_to(root.resolve()).as_posix()}/" if front else f"{folder.resolve().relative_to(root.resolve()).as_posix()}/{days[-1]}/"
    out = root / "index.html"
    out.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>CQTI</title><meta http-equiv="refresh" content="0; url={to}"></head>'
                   f'<body style="font:16px system-ui;margin:3rem;background:#101820;color:#F3F4F6"><a style="color:#D5B36A" href="{to}index.html">Open the CQTI dashboard of {days[-1]}</a></body></html>\n', encoding="utf-8")
    return out


def render(d: dict[str, Any], q: dict[str, Any], m: dict[str, Any] | None, r: dict[str, Any], now: pd.Timestamp,
           fx: dict[str, Any] | None = None, R: dict[str, Any] | None = None) -> str:
    """One page. `d`: quant_insights.build; `m`: market_report.assemble or None; `r`: saved research; `fx`: forecasts and decisions."""
    a = (m or {}).get("analyst", {})

    def T(x: str) -> str:
        return rp.rich(x, a.get("sources") or {})
    dates = sorted({v["date"] for v in d["assets"]})
    closes = day(dates[-1]) if len(dates) == 1 else f"{pd.Timestamp(dates[0]).day} to {day(dates[-1])}" if dates[0][:7] == dates[-1][:7] else f"{day(dates[0])} to {day(dates[-1])}"
    both = fx and m
    intel = bool(both and fx.get("intel"))
    charts: dict[str, Any] = {}
    N, L = (R or {}).get("notes") or {}, (R or {}).get("lab") or {}

    def desk(sid: str, title: str, sub: str, fn: Any) -> tuple[str, str]:
        """A research chapter. It is left out only when the research data were not collected at all."""
        return sid, sec(sid, title, sub, fn()) if R and m else ""
    parts = [("summary", summary(d, q, m, r, T, fx, R)),
             desk("theses", "Investment theses", "The case for, the case against", lambda: dv.theses(N, fx or {"views": []}, d, T)),
             desk("geopolitics", "Geopolitics", "From event to market", lambda: dv.geopolitics(N, T)),
             desk("breadth", "Market breadth", "How many stocks take part", lambda: dv.breadth(R, charts)),
             desk("relations", "Cross-asset links", "What moves together", lambda: dv.relations(R, m, charts)),
             desk("flows", "Flows and positions", "Where large investors move", lambda: dv.flow_view(R, N, T, charts)),
             desk("volatility", "Volatility and options", "How far, not which way", lambda: dv.volatility(R, N, T, charts)),
             desk("sectors", "Sector rotation", "Eleven US sectors", lambda: dv.sectors(R, N, T)),
             desk("factors", "Investment styles", "Value, momentum, quality and others", lambda: dv.factors(R, charts)),
             desk("earnings", "Earnings", "Results, estimates and price", lambda: dv.earnings(R, N, T) + lv.depth(L)),
             desk("regimes", "Market regimes", "Which market are we in?", lambda: dv.regimes(R, m)),
             desk("simulations", "Scenarios and simulations", "Targets, stops, events and simulated paths", lambda: iv.scenarios(fx, m, dv.simulations(R)) if intel else dv.simulations(R)),
             desk("stress", "Stress tests", "What if?", lambda: dv.stress(R)),
             desk("liquidity", "Liquidity and credit", "Is money getting easier or tighter?", lambda: lv.liquidity(L, R, charts)),
             desk("contagion", "Contagion", "How a shock travels", lambda: lv.contagion(L, R, charts)),
             desk("modellab", "Model laboratory", "Every model, its skill and what it relies on",
                  lambda: iv.lab(fx, lv.disagreement(L, R)) if intel else f'{fv.evidence(fx) if fx else ""}<section id="disagreement">{lv.disagreement(L, R)}</section>'),
             desk("valuation", "Valuation and market expectations", "What is already in the price", lambda: lv.valuation(L, R, charts)),
             desk("lab", "Strategy research laboratory", "Same data, same costs, same tests", lambda: lv.lab(L, charts, R)),
             ("premia", sec("premia", "Risk premia and coin rankings", "Who gets paid for carrying a risk?", prv.chapter(fx["premia"]["study"], fx["premia"]["forward"], charts)) if both and fx.get("premia") else ""),
             ("alpha", sec("alpha", "Alpha analysis", "What is left when the market's part is removed?", av.alpha(fx["alpha"], charts)) if both and fx.get("alpha") else ""),
             ("regression", sec("regression", "Forecast against actual", "A linear regression, tested on data it had not seen", av.regression(fx["alpha"], charts)) if both and fx.get("alpha") else ""),
             desk("changes", "Thesis change detector", "Previous thesis, new evidence, verdict", lambda: lv.changes(L, R, T)),
             desk("catalysts", "Catalyst intelligence", "Dated events and what they can move", lambda: lv.catalysts(L, R, T)),
             desk("allocation", "Asset allocation", "Strategic, risk-based and tactical mixes", lambda: lv.allocation(L, R, charts)),
             desk("concentration", "Risk concentration and tail risk", "Where the danger gathers", lambda: lv.concentration(L, R, charts)),
             desk("attribution", "Performance attribution", "Where results came from", lambda: dv.attribution(R, r)),
             ("decision", sec("decision", "Decision matrix", "One week ahead", brief.matrix(fx, m, T) + more("Scenario levels for the week", rep(fv.decision_table(fx, m, T, lean=False)))) if both else ""),
             ("plans", sec("plans", "Quant trade plans", "Six gates, levels and size for every market", pv.chapter(fx["plans"])) if both and fx.get("plans") else ""),
             ("forecast", sec("forecast", "Forecast overview", "Every market, and how far to trust the number", iv.overview(fx, m) if intel else brief.matrix(fx, m, T)) if both else ""),
             ("implied", sec("implied", "Market-implied outlook", "What option and event prices expect, next to CQTI", mv.chapter(fx)) if both and fx.get("implied") else ""),
             ("explorer", sec("explorer", "Forecast explorer", "Choose a market", fv.forecast(fx, m, T, iv.explore if intel else None)) if both else ""),
             ("validation", sec("validation", "Forecast validation", "Were past forecasts right, and how sure are we?", iv.validation(fx, charts)) if intel else ""), ("risk", risk(d, q, m, r, T, fx)),
             ("economy", economy(m, T, av.guide(m["macro"]["facts"], m["close"].get("^VIX")) + (dv.macro_board(R, m, N, T, charts) if R else "") + prv.macro((fx or {}).get("macro_study"))) if m else ""), ("week", week(m, T) if m else ""), ("markets", markets(m)), ("insights", insight_grid(d, m)), ("companies", companies(r)),
             ("evidence", evidence(d, r, bool(both and R), (fx or {}).get("every"))), ("record", sec("record", "Forecast track record", "Recorded before the outcome, never changed", (dv.accuracy(R) if R else "") + brief.record(fx)) if both else ""),
             ("quality", sec("quality", "Data checks", "Computed at every build", brief.quality_table(quality.checks(m, r, d, fx))) if m else ""), ("method", sources(d, m, T))]
    have = {k: x for k, x in parts if x}
    for a_, b_ in MERGED.items():
        if a_ in have:
            have[b_] = have.get(b_, f'<div id="{b_}"></div>') + have.pop(a_)      # the menu link needs its address even when the host chapter is empty
    group = {i: g for g, xs in NAV for i, _ in xs}
    title = {i: t for _, xs in NAV for i, t in xs}
    order = [i for _, xs in NAV for i, _ in xs if i in have]
    icon = lambda g: f'<svg viewBox="0 0 16 16" aria-hidden="true"><path d="{ICON[g]}"/></svg>'  # noqa: E731
    first = {}
    for i in order:
        first.setdefault(group[i], i)
    nav = "".join(f'<a href="#{i}" data-g="{g}">{icon(g)}{g}</a>' for g, i in first.items())

    def top(i: str) -> str:
        """Heading of a group, with its chapters as tabs."""
        g = group[i]
        sib = [k for k in order if group[k] == g]
        tabs = f'<div class="tabs">{"".join(f"""<a href="#{k}"{' aria-current="page"' if k == i else ''}>{title[k]}</a>""" for k in sib)}</div>' if len(sib) > 1 else ""
        return f'<header class="gh"><h1>{g}</h1><p>{ABOUT[g]}</p>{tabs}</header>'
    wib = now.tz_convert("Asia/Jakarta")
    stamp = f"Closes of {closes}. Built {day(wib)}, {wib:%H.%M} WIB."
    body = ""
    for k, i in enumerate(order):
        head = "" if group[i] == "Overview" and both else top(i) if group[i] != "Overview" else f'<header class="gh"><h1>{esc(a.get("headline") or "CQTI dashboard")}</h1><p>{stamp}</p></header>'
        nxt = f'<a class="nx" href="#{order[k + 1]}"><span>Next</span><b>{title[order[k + 1]]}</b></a>' if k + 1 < len(order) else ""
        body += f'<div class="cp" id="c-{i}" data-g="{group[i]}" data-t="{title[i]}">{head}{have[i]}{nxt}</div>'
    extra = {"day": f"{wib:%Y-%m-%d}", "built": now.isoformat(), "slug": {}, "index": search_index(have, fx if both else None, R, r), **calendar_days(now)}
    if both:
        long, px = overview.closes(m, fx), overview.comparable((R or {}).get("px"))
        extra |= {"long": long, "px": px, "slug": {v["symbol"]: overview.slug(v["name"]) for v in fx["views"]}}
        for v in fx["views"]:
            c = overview.PAGE_FUND.get(v["symbol"])
            body += f'<div class="cp" id="c-asset-{overview.slug(v["name"])}" data-g="{overview.GROUP}" data-t="{esc(v["name"])}" data-a="{esc(v["symbol"])}">{overview.asset(v, fx, m, R or {}, T, True, c if px and c in px["s"] else None)}</div>'
    data = json.dumps(payload(d, q, m, r, fx) | {"charts": clean(charts)} | clean(extra), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    css, js = look()
    tick = brief.ticker(fx) if both else ""
    tape = '<div id="tape"></div>' if both and (m.get("live_charts") or {}).get("strip") else ""
    mark = '<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true"><rect width="30" height="30" rx="6" fill="var(--soft)"/><path d="M22 9.500a8.500 8.500 0 1 0 0 11" fill="none" stroke="var(--accent)" stroke-width="2.400" stroke-linecap="round"/><path d="M11 17l3.500-3.500 2.500 2 5-5" fill="none" stroke="var(--ink)" stroke-width="1.800" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    bar = (f'<div class="top"><button id="menu" aria-label="Menu">Menu</button><div class="fact opt"><span>Research date</span>{day(wib)}</div><div class="fact"><span>US market</span><span id="session" style="color:inherit;font-size:inherit"></span></div>'
           f'<div class="fact keep" title="{esc(stamp)}"><span>Closes of {closes}</span><span id="fresh" style="color:inherit;font-size:inherit"></span></div><button id="find" aria-label="Search">Search assets and topics<kbd>/</kbd></button><button id="gear" aria-expanded="false">Settings</button></div>')
    html = (f'<!DOCTYPE html><html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>CQTI</title><style>{css}</style></head><body><nav aria-label="Main"><a class="brand" href="#summary">{mark}<div><b>CQTI</b><span>Quantitative research</span></div></a><div class="links">{nav}</div>'
            f'<div class="wl"><h4>Watchlist</h4><div id="watch"></div></div><p class="side"><a href="../../preview/index.html">Range board</a></p><p class="side">Research only. No orders are sent.</p></nav><div class="page">{bar}{tape}{tick}<main>'
            f'{body}</main></div>{SETTINGS}<div class="ov" role="dialog" aria-label="Search"><div><input id="q" type="search" placeholder="Search assets, companies and topics" autocomplete="off" aria-label="Search"><ul id="hits"></ul></div></div>'
            f'<div id="tip" role="status"></div><script type="application/json" id="data">{data}</script><script>{js}</script></body></html>')
    return html.replace("\u2011", "-")          # the wide non-breaking hyphen of the typeface reads as a gap
