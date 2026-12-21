"""The five forecast areas of the dashboard: overview, explorer, model laboratory, scenarios and simulations, validation.

Numbers come from `forecasts` and `forecast_intel`. This file arranges and explains them. Rules: research/forecasting/VALIDATION_PLAN.md."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from models.forecasting import CANDIDATES, TRENDS

from . import brief
from . import forecast_view as fv
from . import report as rp
from .desk_view import A, B, cell, chart, dp, grp, heat, lead, more, note, ok, p, shade, tile, two
from .fmt import esc
from .forecasts import LABEL
from .scenarios import rounded

Row = dict[str, Any]
SPAN = ("1 day", "1 week", "2 weeks", "1 month")
SOURCE = {"history": "Published method", "selected": "Models chosen before 2021"}
WORDS = {"better": ("PASS", "Better"), "worse": ("FAIL", "Worse"), "unclear": ("", "No clear difference")}
FEATURE = {"mom": "12-month momentum", "ma_dist": "Distance to the 200-day average", "ma_cross": "50-day against 200-day average", "channel": "Place in the 55-day range", "persist": "3-month move",
           "z": "20-day stretch", "band": "Outside the Bollinger band", "rsi": "RSI", "rev": "5-day move", "vol_ratio": "Volatility against its yearly level", "m_rates_expected": "2-year yield above the policy rate",
           "m_rates_expected_chg": "Change in expected rates", "m_curve": "Yield curve", "m_yield_chg": "10-year yield change", "m_breakeven_chg": "Expected inflation change", "m_dollar": "Dollar, 60 days", "m_vix": "VIX",
           "m_vix_chg": "VIX, 5-day change", "m_credit": "Credit against Treasuries", "m_inflation": "Core inflation momentum", "m_unemployment": "Unemployment change", "m_claims": "Jobless claims", "m_liquidity": "Fed liquidity, 13 weeks"}


# ------------------------------------------------------------------ small pieces
def switch(items: list[tuple[str, str]], first: int = 0, label: str = "Choose") -> str:
    """Buttons that show one block at a time."""
    if len(items) < 2:
        return "".join(b for _, b in items)
    btn = "".join(f'<button aria-pressed="{"true" if i == first else "false"}">{esc(n)}</button>' for i, (n, _) in enumerate(items))
    return f'<div class="swbox"><div class="row sw" role="group" aria-label="{esc(label)}">{btn}</div>' + "".join(f'<div class="swp"{"" if i == first else " hidden"}>{b}</div>' for i, (_, b) in enumerate(items)) + "</div>"


def line(a: str, b: str) -> str:
    return f"<div><span>{a}</span><span>{b}</span></div>"


def nw(x: str) -> str:
    return f"<span class='nw'>{x}</span>"


def interval(c: list[float] | None, mult: float = 100, d: int = 1, unit: str = "%") -> str:
    return f"<span class='nw'>{rp.n(mult * c[0], d)} to {rp.n(mult * c[1], d, unit)}</span>" if c and ok(c[0]) else rp.NA


def verdict(s: Row) -> str:
    return brief.tag(*WORDS[s["verdict"]]) if s.get("verdict") else '<span class="tag">Too few</span>'


def forest(rows: list[tuple[str, Row]], unit: str = "%", mult: float = 100, d: int = 1, w: int = 560, left: int = 150, val: str = "bss", ci: str = "bss_ci", names: tuple[str, str] = ("worse", "better")) -> str:
    """Estimates with their 95% intervals around zero."""
    use = [(n, s) for n, s in rows if val in s]
    if not use:
        return note("Too few forecasts to score.")
    top = max(abs(mult * x) for _, s in use for x in (*s[ci], s[val])) * 1.05
    R, y0 = w - 64, 26
    X = lambda v: left + (v + top) / (2 * top) * (R - left)  # noqa: E731
    out = [f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="16" y2="{y0 + 22 * len(use) - 8}" stroke="var(--axis)"/>', rp._t(X(0) - 8, 10, f"← {names[0]}", anchor="end"), rp._t(X(0) + 8, 10, f"{names[1]} →")]
    for i, (n, s) in enumerate(use):
        y, c = y0 + 22 * i, {"better": "var(--up)", "worse": "var(--down)"}.get(s["verdict"] if "verdict" in s else "", "var(--ink2)")
        tip = f"<b>{esc(n)}</b>" + line("Estimate", rp.sgn(mult * s[val], d, unit)) + line("95% interval", f"{rp.n(mult * s[ci][0], d)} to {rp.n(mult * s[ci][1], d, unit)}") + line("Forecasts", f"{s['n']:,}") + (line("Independent", f"about {s['n_eff']:,.0f}") if "n_eff" in s else "")
        out.append(f'<g tabindex="0" data-tip="{esc(tip)}"><rect x="0" y="{y - 11}" width="{w}" height="22" fill="transparent"/>{rp._t(0, y + 4, n, "k")}<line x1="{X(mult * s[ci][0]):.1f}" x2="{X(mult * s[ci][1]):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="2"/>'
                   f'<circle cx="{X(mult * s[val]):.1f}" cy="{y}" r="4.500" fill="{c}" stroke="var(--surf)" stroke-width="1.500"/>{rp._t(w, y + 4, rp.sgn(mult * s[val], d, unit), "k", "end")}</g>')
    return f'<div class="ch">{rp._svg(w, y0 + 22 * len(use), out, "Estimates with 95% intervals")}</div>'


def reliability(s: Row, title: str, w: int = 250, h: int = 220) -> str:
    """Forecast chance against how often prices rose, by five equal groups, with 95% intervals."""
    if "bins" not in s:
        return f'<div><h4>{title}</h4>{note("Too few forecasts.")}</div>'
    x0, y0, a, b = 32, h - 30, .2, .8
    X, Y = (lambda v: x0 + (min(max(v, a), b) - a) / (b - a) * (w - x0 - 10)), (lambda v: y0 - (min(max(v, a), b) - a) / (b - a) * (y0 - 10))
    out = [f'<line x1="{x0}" x2="{w - 10}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="var(--line)"/>{rp._t(x0 - 5, Y(g) + 4, f"{g:.0%}", anchor="end")}{rp._t(X(g), y0 + 14, f"{g:.0%}", anchor="middle")}' for g in (.2, .4, .6, .8)]
    out.append(f'<line x1="{X(a)}" y1="{Y(a)}" x2="{X(b):.1f}" y2="{Y(b):.1f}" stroke="var(--axis)" stroke-dasharray="4 3"/>')
    for g in s["bins"]:
        tip = f"<b>{title}</b>" + line("Forecast", p(g["forecast"], 1)) + line("Happened", p(g["observed"], 1)) + line("95% interval", f"{p(g['ci'][0])} to {p(g['ci'][1])}") + line("Forecasts", f"{g['n']:,}")
        out.append(f'<g tabindex="0" data-tip="{esc(tip)}"><line x1="{X(g["forecast"]):.1f}" x2="{X(g["forecast"]):.1f}" y1="{Y(g["ci"][0]):.1f}" y2="{Y(g["ci"][1]):.1f}" stroke="var(--s1)" stroke-width="2" opacity=".55"/>'
                   f'<circle cx="{X(g["forecast"]):.1f}" cy="{Y(g["observed"]):.1f}" r="4.500" fill="var(--s1)" stroke="var(--surf)" stroke-width="1.500"/></g>')
    return f'<div><h4>{title}</h4><div class="ch">{rp._svg(w, h, out, f"{title}: forecast chance of a rise against observed frequency")}</div></div>'


def confidence(t: Row) -> str:
    return (f'<span class="nw">{brief.tag("PASS" if t["direction"] == "Supported" else "", "Direction: " + t["direction"].lower())}</span><br>'
            f'<span class="nw">{brief.tag("PASS" if t["range"] == "Held" else "FAIL", "Range: " + t["range"].lower())}</span>')


def fresh(I: Row, v: Row) -> str:
    n = I["age"][v["symbol"]]
    return f"<span class='nw'>{pd.Timestamp(v['date']):%d %b}</span><br><span class='na nw'>" + ("newest close" if n <= 0 else f"{n} session{'s' if n > 1 else ''} old") + "</span>"


def above(v: Row, h: int) -> tuple[int, int]:
    M = v["models"].get(h) or {}
    xs = [M["now"][k] for k in CANDIDATES if ok((M.get("now") or {}).get(k))]
    return sum(x > M["base"] for x in xs), len(xs)


def width_warning(fx: Row) -> str:
    """Ranges that are right on average can still be too narrow in calm markets and too wide in turbulent ones."""
    R, V = fx["intel"]["calibration"]["range_vol"], fx["views"]
    out = []
    for k, word in (("low", "too narrow in calm markets"), ("high", "too wide in turbulent ones")):
        r = R.get(k, {}).get("0.8", {})
        if "ci" in r and not r["ci"][0] <= .8 <= r["ci"][1] and (r["mean"] < .8) == (k == "low"):
            now = [v["name"] for v in V if v["regime"]["vol"] == k]
            out.append(f"{word}: the 80% range held {p(r['mean'])}" + (f" (now: {esc(', '.join(now))})" if now else ""))
    return f"<p class='warnline'><b>Right on average, not in every state.</b> One-week ranges are {'; and '.join(out)}.</p>" if out else ""


# ------------------------------------------------------------------ 1. overview
def overview(fx: Row, m: Row) -> str:
    I, V, C = fx["intel"], fx["views"], fx["conclusion"]
    H = I["calibration"]["horizon"]["history"]
    main = fx["cfg"]["main"]
    one, r80 = H[main], I["calibration"]["ranges"][main].get("0.8", {})
    held = sum(I["trust"][v["symbol"]][main]["range"] == "Held" for v in V)
    out = lead(f"Direction is {'supported for some markets' if C['supported'] else 'not predictable with these models'}. Price ranges are {'useful' if held >= len(V) - 1 else 'useful in part'}.",
               f"{C['supported'] or 'None'} of {C['tests']} direction tests passed, so a chance of a rise only describes past drift. The 80% range for one week held {p(r80.get('mean'), 1)} of the time since 2021. Use ranges to judge risk, not to pick a side.")
    out += tile([("Direction", "Supported" if C["supported"] else "Descriptive only", f"{C['supported']} of {C['tests']} tests passed"),
                 ("Skill against the base rate", rp.sgn(100 * one["bss"], 1, "%"), f"one week, 95% interval {rp.n(100 * one['bss_ci'][0], 1)} to {rp.n(100 * one['bss_ci'][1], 1, '%')}"),
                 ("80% range held", p(r80.get("mean"), 1), f"one week, 95% interval {interval(r80.get('ci'))}"),
                 ("Independent forecasts", f"about {one['n_eff']:,.0f}", f"out of {one['n']:,} that overlap and move together"),
                 ("Open positions advised", "None" if not (C["calls"]["BUY"] or C["calls"]["SELL"]) else str(len(C["calls"]["BUY"] + C["calls"]["SELL"])), "WAIT and NO TRADE are valid answers")])
    out += width_warning(fx)
    blocks = []
    for i, name in enumerate(SPAN[:min(len(v["horizons"]) for v in V)]):
        rows = []
        for v in V:
            h = v["horizons"][i]
            f, t, a = v["forecast"].get(h), I["trust"][v["symbol"]][i], I["assets"][v["symbol"]]
            if not f:
                continue
            up, n = above(v, h)
            vol = rp.n(100 * f["volatility"], 0, " bp") if v["unit"] == "yield" else rp.n(100 * f["volatility"], 1, "%")
            rows.append([f"<a href='#explorer' data-mk='{esc(v['symbol'])}'><b class='nw'>{esc(v['name'])}</b></a><br><span class='na nw'>{esc(v['regime']['trend'])}, {esc(v['regime']['vol'])} vol.</span>", fv.call(v["decision"]["call"]), confidence(t),
                         p(f["p_up"]), fv.move(v, f), fv.fmt(v, f["median"]), *(fv.span(v, h, k) for k in ("0.5", "0.8", "0.95")), vol, f"{up} of {n}" if n else rp.NA,
                         p(t["coverage"], 0), f"{rp.sgn(100 * t['bss'], 1, '%')}<br><span class='na nw'>{rp.n(100 * t['bss_ci'][0], 0)} to {rp.n(100 * t['bss_ci'][1], 0, '%')}</span>" if ok(t["bss"]) else rp.NA,
                         f"{t['n_eff']:,.0f}<br><span class='na nw'>of {t['n']:,}</span>" if t.get("n_eff") else rp.NA, fresh(I, v)])
        blocks.append((name, '<div class="rp scroll wide">' + rp.table(["Market, regime", "Stance", "Evidence", "Chance of a rise", "Average move", "Middle", "50% range", "80% range", "95% range", "Volatility", "Models above base rate", "80% range held", "Skill (95% interval)",
                                                                       "Independent samples", "Last close"], rows, (0, 1, 2, 14)) + "</div>"))
    out += grp("All markets") + switch(blocks, main, "Horizon")
    out += note("Descriptive: past prices scaled to today's volatility, not a view on direction. Skill: how much better the chance was than the past share of rises, since 2021. Below zero is worse. "
                "Range held: how often the 80% range contained the close. Volatility: the usual size of a move over the period.")
    return out + grp("How to read these numbers") + glossary(fx)


def glossary(fx: Row) -> str:
    """The seven ideas that are most often misread, with today's numbers where they help."""
    I, v = fx["intel"], fx["views"][0]
    main = v["main"]
    f, a, one = v["forecast"][main], I["assets"][v["symbol"]], I["calibration"]["horizon"]["history"][fx["cfg"]["main"]]
    H, name = a["history"], esc(v["name"])
    drift = "The past average move is not clearly different from zero" if H["mean_z_ci"][0] <= 0 <= H["mean_z_ci"][1] else "The past average move is above zero" if H["mean_z"] > 0 else "The past average move is below zero"
    ind = f" Today {a['views']['n']} basic models for {name} act like about {a['views']['independent']:.1f} independent opinions." if a.get("views") else ""
    items = [("Chance of a rise is not a scenario", f"The chance of a rise asks one thing: will the close be higher? {name}: {p(f['p_up'])}. Scenarios ask whether the price will leave a zone set by chart levels, so their shares differ. Neither is wrong."),
             ("Drift is not a forecast", f"{name} rose in {p(H['p_up'])} of past weeks. Without its past average gain that is {p(.5 + H['shape'])}. {drift}. It says what happened, not what comes next."),
             ("Trend and volatility are two separate states", f"Trend is where the price went in three months. Volatility is how much it swings against five years. {name} is now in a {esc(v['regime']['trend'].lower())} with {esc(v['regime']['vol'])} volatility. A calm market can fall."),
             ("Simulations assume no drift", "The Monte Carlo paths give the market no average gain, because no test supports one. The forecast fan keeps the past average. So the middle of the two differs a little, and the width is close."),
             ("Agreement can be an echo", f"Many models read the same prices. If they agree, that is not 18 votes.{ind}"),
             ("An 80% range should fail 1 time in 5", "A range that never fails is too wide to be useful. We check that it holds about as often as it says, and hide it if it does not."),
             ("Many forecasts, few independent ones", f"One-week forecasts made every day overlap, and markets move together. The {one['n']:,} forecasts since 2021 carry about as much information as {one['n_eff']:,.0f} separate ones. Our intervals allow for that.")]
    return '<dl class="gloss">' + "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in items) + "</dl>"


# ------------------------------------------------------------------ 2. explorer: additions to each market panel
def path_svg(v: Row, t: Row, w: int = 560, h: int = 270) -> str:
    """Closes since before the first forecast, and every recorded forecast path. The newest one is highlighted with its 80% range."""
    P, H = t["paths"], v["history"]
    first = max(0, next((i for i, d in enumerate(H["dates"]) if d >= P[0]["made_on"]), len(H["dates"]) - 1) - 15)
    ds, ys = H["dates"][first:], H["y"][first:]
    end = max(q["target"] for x in P for q in x["points"])
    day = lambda s: pd.Timestamp(s).toordinal()  # noqa: E731
    x0, x1, R, bot = day(ds[0]), day(end), w - 62, h - 24
    vals = ys + [z for x in P for q in x["points"] for z in (q["median"],)] + [z for q in P[-1]["points"] for z in (q["lo"], q["hi"])]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * .05 or 1
    X, Y = (lambda s: 4 + (day(s) - x0) / max(x1 - x0, 1) * (R - 4)), (lambda z: 10 + (hi + pad - z) / (hi - lo + 2 * pad) * (bot - 10))
    out = []
    st = rp._step(hi - lo, 4)
    g = np.ceil(lo / st) * st
    while g <= hi:
        out.append(f'<line x1="4" x2="{R}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="var(--line)"/>{rp._t(R + 6, Y(g) + 4, fv.fmt(v, g))}')
        g += st
    L = P[-1]
    up = [(L["made_on"], L["spot"])] + [(q["target"], q["hi"]) for q in L["points"]]
    dn = [(L["made_on"], L["spot"])] + [(q["target"], q["lo"]) for q in L["points"]]
    out.append('<path d="M' + "L".join(f"{X(a):.1f} {Y(b):.1f}" for a, b in [*up, *dn[::-1]]) + 'Z" fill="var(--s1)" opacity=".14"/>')
    out.append('<path d="M' + "L".join(f"{X(a):.1f} {Y(b):.1f}" for a, b in zip(ds, ys)) + '" fill="none" stroke="var(--ink)" stroke-width="2"/>')
    for k, x in enumerate(P):
        new, c = x is L, "var(--s1)" if x is L else "var(--s2)"
        pts = [(x["made_on"], x["spot"])] + [(q["target"], q["median"]) for q in x["points"]]
        out.append('<path d="M' + "L".join(f"{X(a):.1f} {Y(b):.1f}" for a, b in pts) + f'" fill="none" stroke="{c}" stroke-width="{2 if new else 1.5}" stroke-dasharray="5 4" opacity="{1 if new else .8}"/>')
        for q in x["points"]:
            tip = f"<b>Made on {pd.Timestamp(x['made_on']):%d %b}, for {pd.Timestamp(q['target']):%d %b}</b>" + line("Middle", fv.fmt(v, q["median"])) + line("80% range", f"{fv.fmt(v, q['lo'])} to {fv.fmt(v, q['hi'])}") + line("Chance of a rise", p(q["p_up"])) + line("Outcome", fv.fmt(v, q["actual"]) if q["actual"] is not None else "open")
            out.append(f'<circle cx="{X(q["target"]):.1f}" cy="{Y(q["median"]):.1f}" r="4" fill="{c}" stroke="var(--surf)" stroke-width="1.500" tabindex="0" data-tip="{esc(tip)}"/>')
            if q["actual"] is not None:
                bad = not q["lo"] <= q["actual"] <= q["hi"]
                out.append(f'<circle cx="{X(q["target"]):.1f}" cy="{Y(q["actual"]):.1f}" r="4" fill="{"var(--hot)" if bad else "var(--ink)"}" stroke="var(--surf)" stroke-width="1.500"/>')
    out += [rp._t(4, h - 6, f"{pd.Timestamp(ds[0]):%d %b}"), rp._t(R, h - 6, f"{pd.Timestamp(end):%d %b}", anchor="end")]
    return rp._svg(w, h, out, f"{v['name']}: recorded forecasts and closes")


def paths(v: Row, fx: Row) -> str:
    t = fx["intel"]["tracks"]["assets"].get(v["symbol"])
    if not t or not t["paths"]:
        return note("No forecast is recorded yet.")
    key = '<div class="key"><span><i style="border-color:var(--ink)"></i>Closes</span><span><i style="border-color:var(--s2);border-top-style:dashed"></i>Earlier forecasts</span><span><i style="border-color:var(--s1);border-top-style:dashed"></i>Newest forecast</span><span><i class="box" style="background:color-mix(in srgb,var(--s1) 20%,transparent)"></i>Its 80% range</span></div>'
    rows = [[f"{pd.Timestamp(x['made_on']):%d %b}", esc(x["version"]), fv.fmt(v, x["spot"]), *(fv.fmt(v, q["median"]) for q in x["points"]), str(sum(q["actual"] is not None for q in x["points"]))] for x in t["paths"]]
    n = max(len(x["points"]) for x in t["paths"])
    rows = [r[:3] + r[3:-1] + [rp.NA] * (n - len(r[3:-1])) + r[-1:] for r in rows]
    return key + f'<div class="ch cap wide2">{path_svg(v, t)}</div>' + '<div class="rp scroll">' + rp.table(["Made on", "Version", "Close then", *(f"Middle, {s}" for s in SPAN[:n]), "Outcomes"], rows, (0, 1)) + "</div>" + note("Each row was written before its outcome and is never changed. A new forecast is a new row. Dots in the colour of the closes are outcomes; an outcome outside the 80% range is orange.")


def attribution(v: Row, fx: Row) -> str:
    """What the published number and the four multi-input models are made of."""
    a = fx["intel"]["assets"][v["symbol"]]
    H, E, name = a["history"], a["explain"], esc(v["name"])
    drift = "includes zero, so the drift is not proven" if H["mean_z_ci"][0] <= 0 <= H["mean_z_ci"][1] else "does not include zero"
    out = f"<p><b>The published {p(H['p_up'])}</b> starts at 50%. The shape of past moves adds {rp.sgn(100 * H['shape'], 1, '')} points and past drift adds {rp.sgn(100 * H['drift'], 1, '')}. No model changes it. "
    out += f"Its 95% interval is {interval(H['ci'], d=0)}, from about {H['n_eff']:,.0f} independent weeks. The interval of the average past move {drift}.</p>"
    blocks = []
    for k, x in E.items():
        top = sorted(x["inputs"], key=lambda i: -abs(i["contribution"]))[:7]
        rest = sum(i["contribution"] for i in x["inputs"]) - sum(i["contribution"] for i in top)
        items = [(FEATURE.get(i["key"], i["key"]), 100 * i["contribution"]) for i in top] + ([("All other inputs", 100 * rest)] if len(x["inputs"]) > len(top) else [])
        rows = [[esc(FEATURE.get(i["key"], i["key"])), rp.sgn(100 * i["contribution"], 1, ""), rp.sgn(100 * i["effect"], 1, ""), p(i["stable"]), f"{rp.sgn(100 * i['down'], 1, '')} / {rp.sgn(100 * i['up'], 1, '')}", rp.sgn(1000 * i["importance"], 1, "")] for i in top]
        body = (f"<p>Starts at {p(x['start'], 1)}, the average over past days. The inputs move it to <b>{p(x['now'], 1)}</b>.</p><div class='rp cap'>{rp.bars(items, 'Points added to the chance of a rise', '', 420, 22, 190)}</div>"
                '<div class="scroll rp">' + rp.table(["Input", "Points today", "High against low value", "Same direction in refits", "If it were lower / higher", "Importance"], rows) + "</div>")
        blocks.append((LABEL[k], body))
    out += switch(blocks, 0, "Model") if blocks else note("Too little data to explain a model.")
    return out + note("Points today: Shapley values, a fair split of the model's answer over its inputs. Lower / higher: the change if this input moved by one standard deviation. Importance: added error, per thousand, when the input is shifted in time, since 2021. Zero or less means the model did not need it. "
                      "This explains the model, not the market. A link is not a cause, and none of these models passed its test.")


def market_events(v: Row, fx: Row) -> str:
    """Known events in each window, and the range if event days are given their usual extra volatility."""
    I = fx["intel"]
    K = I["cfg"]["events"]["kinds"]
    rows = []
    for x in (x for x in I["outlook"] if x["symbol"] == v["symbol"]):
        ev = ", ".join(K[k]["name"] for k in x["events"]) or "None with a tested history"
        rng = lambda r: f"<span class='nw'>{rp.n(r[0], v['dec'])} to {fv.fmt(v, r[1])}</span>"  # noqa: E731
        rows.append([SPAN[v["horizons"].index(x["horizon"])], esc(ev), rp.n(x["factor"], 2, "x"), rng(x["published"]), rng(x["range"])])
    re_ = [r for r in I["reactions"] if r["symbol"] == v["symbol"]]
    own = [[esc(K[r["event"]]["name"]), str(r["n"]), f"{rp.n(r['ratio'], 2)}x", f"{rp.n(r['ratio_ci'][0], 2)} to {rp.n(r['ratio_ci'][1], 2)}", p(r["up"]),
            *(f"{rp.sgn(c['move'], 2, '')}<br><span class='na'>{c['n']} days</span>" if "move" in (c := r["cases"][k]) else rp.NA for k in ("dovish", "small", "hawkish"))] for r in re_]
    return ('<div class="rp scroll">' + rp.table(["Window", "Events inside", "Volatility factor", "Published 80% range", "Range with event days"], rows, (0, 1)) + "</div>"
            + '<div class="rp scroll">' + rp.table(["Past days with", "Days", "Size of moves against other days", "95% interval", "Rose", "2-year yield fell", "Little change", "2-year yield rose"], own) + "</div>"
            + note("Last three columns: average move in normal daily moves, by what the US 2-year yield did that day. That is the market's own reading of the surprise, known only afterwards. We have no history of economist forecasts, so we show none."))


def explore(v: Row, fx: Row) -> str:
    return (grp("What is this chance made of?") + attribution(v, fx) + grp("Economic events and the range") + market_events(v, fx) + grp("Recorded forecasts against prices") + paths(v, fx))


# ------------------------------------------------------------------ 3. model laboratory
def lab(fx: Row, disagreement: str) -> str:
    I, V, C = fx["intel"], fx["views"], fx["conclusion"]
    M = I["calibration"]["models"]
    good = [(k, i) for i, x in M.items() for k, s in x.items() if s.get("verdict") == "better"]
    bad = sum(s.get("verdict") == "worse" for x in M.values() for s in x.values())
    n = sum(len(x) for x in M.values())
    ind = [a["views"]["independent"] for a in I["assets"].values() if a.get("views")]
    out = lead(f"{'No model' if not good else str(len(good)) + ' of ' + str(n) + ' model and horizon pairs'} beat{'s' if not good else ''} the base rate with confidence.",
               f"{bad} of {n} pairs are clearly worse than simply using the past share of rises. " + (f"The {len(LABEL) - 6} basic models hold only about {np.mean(ind):.1f} independent opinions a market, so agreement between them says little." if ind else ""))
    rows = []
    for k in (*CANDIDATES, "history"):
        cs = []
        for i in M:
            s = M[i][k]
            if "bss" not in s:
                cs.append("<td>n/a</td>")
                continue
            tip = f"<b>{LABEL[k]}, {SPAN[i]}</b>" + line("Skill", rp.sgn(100 * s["bss"], 2, "%")) + line("95% interval", f"{rp.n(100 * s['bss_ci'][0], 1)} to {rp.n(100 * s['bss_ci'][1], 1, '%')}") + line("Log loss, model / base", f"{rp.n(s['log_loss'], 4)} / {rp.n(s['log_loss_base'], 4)}") + line("Independent forecasts", f"about {s['n_eff']:,.0f}")
            mark = {"better": " ▲", "worse": " ▼"}.get(s["verdict"], "")
            cs.append(cell(s["bss"], .04, 1, tip=tip, unit="%" + mark))
        rows.append((f"{LABEL[k]} <em>{fv.GROUP[k]}</em>", cs))
    out += grp("Skill of every model, all markets together") + heat([SPAN[i] for i in M], rows, "")
    out += note(f"Brier skill score since 2021: improvement over the base rate known at the time. ▲ or ▼: the whole 95% interval is above or below zero. With {n} pairs, about {n * .025:.0f} would look better by luck alone.")
    out += fv.evidence(fx, importance(fx))
    return out + f'<section id="disagreement">{grp("Do different kinds of model agree today?")}{disagreement}</section>'


def importance(fx: Row) -> str:
    """Average importance and stability of each input over markets, for the four models with several inputs."""
    E = [a["explain"] for a in fx["intel"]["assets"].values() if a["explain"]]
    names = [k for k in ("logistic", "ridge", "boosting", "macro") if any(k in e for e in E)]
    if not names:
        return note("Too little data to explain a model.")
    keys = dict.fromkeys(i["key"] for e in E for k in names for i in e[k]["inputs"])
    tab = {}
    for f in keys:
        for k in names:
            xs = [i for e in E for i in e[k]["inputs"] if i["key"] == f and ok(i["importance"])]
            if xs:
                tab[f, k] = (float(np.mean([i["importance"] for i in xs])), float(np.mean([i["stable"] for i in xs])), sum(i["importance"] > 0 for i in xs), len(xs))
    order = sorted(keys, key=lambda f: -np.mean([tab[f, k][0] for k in names if (f, k) in tab] or [0]))[:12]
    rows = [(esc(FEATURE.get(f, f)), [cell(t[0], .004, 1, 1000, tip=f"<b>{LABEL[k]}: {FEATURE.get(f, f)}</b>" + line("Same direction in refits", p(t[1])) + line("Markets where it helped", f"{t[2]} of {t[3]}")) if (t := tab.get((f, k))) else '<td><span class="n">–</span></td>' for k in names]) for f in order]
    st = float(np.mean([t[1] for t in tab.values()]))
    return grp("Which inputs do the models rely on?") + heat([LABEL[k] for k in names], rows) + note(f"Extra error, per thousand, when an input is shifted in time, since 2021. Green: the model needed it. Red: it did better without it. Averages over {len(E)} markets. "
                                                                                                    f"On average an input keeps its direction in {p(st)} of refits; 50% would be a coin flip. Reliance on an input does not show that it moves prices.")


# ------------------------------------------------------------------ 4. scenarios and simulations
def days_svg(b: Row, w: int = 560, h: int = 220) -> str:
    """Shares of simulated paths by day: target reached first, still open, stop reached first."""
    T, S = [0.0, *b["target_by_day"]], [0.0, *b["stop_by_day"]]
    n, R, bot = len(T) - 1, w - 74, h - 22
    X, Y = (lambda k: 28 + k / n * (R - 28)), (lambda s: 8 + (1 - s) * (bot - 8))
    path = lambda a, c: "M" + "L".join(f"{X(k):.1f} {Y(x):.1f}" for k, x in enumerate(a)) + "L" + "L".join(f"{X(k):.1f} {Y(x):.1f}" for k, x in reversed(list(enumerate(c)))) + "Z"  # noqa: E731
    top = [1 - x for x in S]
    out = [f'<path d="{path(T, [0] * (n + 1))}" fill="var(--up)" opacity=".75"/>', f'<path d="{path(top, T)}" fill="var(--soft)"/>', f'<path d="{path([1] * (n + 1), top)}" fill="var(--down)" opacity=".75"/>']
    out += [rp._t(22, Y(g) + 4, f"{g:.0%}", anchor="end") for g in (0, .5, 1)]
    out += [rp._t(R + 6, Y(T[-1] / 2) + 4, "Target", "k"), rp._t(R + 6, Y((T[-1] + top[-1]) / 2) + 4, "Neither", "k"), rp._t(R + 6, Y((1 + top[-1]) / 2) + 4, "Stop", "k")]
    for k in range(1, n + 1):
        tip = f"<b>By session {k}</b>" + line("Target first", p(T[k], 1)) + line("Neither yet", p(1 - T[k] - S[k], 1)) + line("Stop first", p(S[k], 1))
        out.append(f'<rect x="{X(k - .5):.1f}" y="8" width="{(R - 28) / n:.1f}" height="{bot - 8}" fill="transparent" tabindex="{0 if k in (1, 5, 10, n) else -1}" data-tip="{esc(tip)}"/>')
    out += [rp._t(X(k), h - 6, f"{k}", anchor="middle") for k in sorted({1, 5, 10, 15, 20, n}) if k <= n and (k == n or n - k > 2)]
    return rp._svg(w, h, out, "Target or stop first, by session")


def barrier(v: Row, fx: Row) -> str:
    b, i = fx["intel"]["assets"][v["symbol"]]["barrier"], fx["cfg"]["main"]
    if not b:
        return note("Too little daily data to simulate this market.")
    rows = []
    for k, h in enumerate(v["horizons"]):
        x, q = b["by"][h], v["barrier"].get(h) or {}
        loss = (1 - x["win_share"]) * x["avg_loss"]
        old = f"{p(q['target_first'])} / {p(q['stop_first'])} / {p(q['neither'])}" if q else rp.NA
        rows.append([SPAN[k], f"<b>{p(x['target_first'], 1)}</b>", f"<b>{p(x['stop_first'], 1)}</b>", f"<b>{p(1 - round(x['target_first'], 3) - round(x['stop_first'], 3), 1)}</b>", rp.n(x["days_target"], 1), rp.n(x["days_stop"], 1),
                     f"{dp(x['gross'], 2)} / {dp(x['payoff'], 2)}", rp.n(x["win_share"] * x["avg_gain"] / loss if loss else None, 2), old])
    m_ = v["horizons"][i]
    st, rw = sorted({g["stop_atr"] for g in b["grid"]}), sorted({g["reward"] for g in b["grid"]})
    G = {(g["stop_atr"], g["reward"]): g for g in b["grid"]}
    grid = heat([f"Target {r:g}x stop" for r in rw], [(f"Stop {100 * G[s, rw[0]]['stop']:.1f}%", [
        f"<td><span style='{shade(g['payoff'], .01)}' tabindex='0' data-tip=\"{esc(f'<b>Stop {100 * g['stop']:.1f}%, target {100 * g['target']:.1f}%</b>' + line('Target first', p(g['target_first'], 1)) + line('Stop first', p(g['stop_first'], 1)) + line('Neither', p(g['neither'], 1)) + line('Average result, net', rp.sgn(100 * g['payoff'], 2, '%')))}\">{p(g['target_first'])} · {rp.sgn(100 * g['payoff'], 2, '%')}</span></td>"
        for r in rw if (g := G.get((s, r)))]) for s in st])
    worst = max((abs(g["gross"]) for g in b["grid"]), default=0)
    return (f"<p>Buying {esc(v['meta']['trade'])} at the last close: target {rp.n(100 * b['target'], 1, '%')} above, stop {rp.n(100 * b['stop'], 1, '%')} below. If every trade ran until one was hit, it would need {p(b['break_even'], 1)} winners to break even after double costs of {rp.n(100 * b['cost'], 2, '%')}.</p>"
            + two(grp("Which comes first, day by day?") + f'<div class="ch">{days_svg(b)}</div>' + note("Sessions from today."), grp(f"Other levels, {SPAN[i]}") + grid + note(f"Chance of reaching the target first · average result after costs. Before costs the average result is close to zero for every pair (at most {rp.n(100 * worst, 2, '%')}). Levels change the pattern of wins and losses. They do not create an edge, so the best cell is not advice."))
            + '<div class="rp scroll">' + rp.table(["Within", "Target first", "Stop first", "Neither", "Sessions to target", "Sessions to stop", "Average result, before / after costs", "Reward to risk", "Second method: target / stop / neither"], rows) + "</div>"
            + note(f"{b['paths']:,} simulated paths from {b['days']:,} real past days, with highs, lows and gaps, today's volatility and no expected gain from holding. A stop can still lose a little before costs, because some past dips recovered after a stop would have sold. If a day touches both levels, the stop counts first. Sessions: the average when that level is reached. "
                   "Reward to risk: total simulated gains divided by total losses after costs; below 1 loses money. The second method uses past closes only and keeps past drift, so it finds fewer hits."))


def three_questions(fx: Row, m: Row) -> str:
    W = {f["symbol"]: f for f in m["forecasts"]}
    rows = []
    for v in fx["views"]:
        f, w, a = v["forecast"].get(v["main"]), W.get(v["symbol"]), fx["intel"]["assets"][v["symbol"]]
        if not f:
            continue
        d, b = f["direction"], a["barrier"]["by"][v["main"]] if a["barrier"] else None
        rows.append([f"<b class='nw'>{esc(v['name'])}</b>", p(f["p_up"]), p(.5 + a["history"]["shape"]), fv.bar({"bear": d["down"], "base": d["flat"], "bull": d["up"]}),
                     fv.bar(w["prob"]) + f"<span class='na nw'>{fv.fmt(v, w['lower'])} and {fv.fmt(v, w['upper'])}</span>" if w and "prob" in w else rp.NA, f"{p(b['target_first'])} / {p(b['stop_first'])}" if b else rp.NA])
    return ('<div class="rp scroll">' + rp.table(["Market", "Ends the week higher", "Same, without past drift", "Fall, flat, rise", "Below, between, above chart levels", "Target / stop first"], rows, (0, 3, 4)) + "</div>"
            + note("Flat: a move smaller than a quarter of a normal week. Chart levels: the bearish and bullish lines of the weekly scenarios. Target and stop use highs and lows inside the week, the others only the close at the end. "
                   "Each column answers a different question, so never compare or average them."))


def event_view(fx: Row) -> str:
    I = fx["intel"]
    K, Z = I["cfg"]["events"]["kinds"], I["reactions"]
    if not Z:
        return note("No official event dates could be read, so no event figures are shown.")
    names = {v["symbol"]: v["name"] for v in fx["views"]}
    R = {(r["symbol"], r["event"]): r for r in Z}
    big = [r for r in Z if r["ratio_ci"][0] > 1]
    size = lambda r: cell(r["ratio"] - 1, .8, 0, tip=f"<b>{esc(names[r['symbol']])}: {K[r['event']]['name']}</b>" + line("Moves against other days", f"{rp.n(r['ratio'], 2)}x") + line("95% interval", f"{rp.n(r['ratio_ci'][0], 2)} to {rp.n(r['ratio_ci'][1], 2)}") + line("Days", str(r["n"])) + line("Rose", p(r["up"])), unit="%" + (" *" if r["ratio_ci"][0] > 1 or r["ratio_ci"][1] < 1 else ""))  # noqa: E731
    left = grp("How much larger are moves on event days?") + heat([K[k]["name"] for k in K], [(esc(n), [size(R[s, k]) if (s, k) in R else "<td>n/a</td>" for k in K]) for s, n in names.items()]) + note(
        f"Extra size of a daily move against days without these events, since {I['cfg']['events']['since']}. * the 95% interval excludes zero. {len(big)} of {len(Z)} pairs show larger moves with confidence. Gold closes before Fed news, so its next session is used.")

    def sens(r: Row, k: str) -> str:
        s = r[k]
        if "beta" not in s:
            return "<td>n/a</td>"
        u = " bp" if next(v["unit"] for v in fx["views"] if v["symbol"] == r["symbol"]) == "yield" else "%"
        return cell(10 * s["beta"] * (1 if u == "%" else .1), 1.2, 2 if u == "%" else 1, 1 if u == "%" else 10, tip=f"<b>{esc(names[r['symbol']])}</b>" + line("t-statistic", rp.n(s["t"], 1)) + line("Days", str(s["n"])), unit=u + (" *" if abs(s["t"]) >= 2 else ""))
    k0 = next(iter(K))
    right = grp(f"What does a rate surprise of +10 bp do? ({K[k0]['name']} days)") + heat([K[k0]["name"] + " days", "All other days"], [(esc(n), [sens(R[s, k0], "slope"), sens(R[s, k0], "slope_other")]) for s, n in names.items() if (s, k0) in R]) + note(
        "Average move of the same day when the US 2-year yield rises 10 bp. * |t| of 2 or more. The yield is our stand-in for the surprise: it shows what the market learned, not what economists expected, and it is known only afterwards.")
    cs = []
    for s, n in names.items():
        r = R.get((s, k0))
        if r:
            c = r["cases"]
            cs.append([esc(n), *(f"{rp.sgn(c[k]['move'], 2, '')}<br><span class='na nw'>rose in {p(c[k]['up'])}</span>" if "move" in c[k] else rp.NA for k in ("dovish", "small", "hawkish"))])
    c0 = next((R[s, k0]["cases"] for s in names if (s, k0) in R), None)
    share = [f"{n} ({p(c0[k]['share'])} of days)" for k, n in (("dovish", "Yield falls: bull case for bonds"), ("small", "Little change: base case"), ("hawkish", "Yield rises: bear case for bonds"))] if c0 else ["", "", ""]
    T = I["calibration"]["events"]
    test = "; ".join(f"{SPAN[i]}: {rp.sgn(100 * s['skill'], 2, '%')} ({rp.n(100 * s['ci'][0], 2)} to {rp.n(100 * s['ci'][1], 2, '%')})" for i, s in T.items() if "skill" in s)
    yes = bool(T) and all(s.get("verdict") == "better" for s in T.values())
    return (two(left, right) + grp(f"Three cases for a {K[k0]['name']}, from past days") + '<div class="rp scroll">' + rp.table(["Market", *share], cs) + "</div>"
            + note(f"Average move that day, in normal daily moves. A case means that the 2-year yield moved at least {I['cfg']['events']['cut_bp']:g} bp. The shares are past frequencies, not a forecast of the next decision.")
            + f"<p><b>Do event-aware ranges work better?</b> {'Yes, in both tests.' if yes else 'Not proven.'} Change in range error since 2021, with 95% intervals: {test or 'too little data'}. {'The published ranges still stay as recorded.' if yes else 'So the published ranges stay as they are.'}</p>")


def scenarios(fx: Row, m: Row, mc: str) -> str:
    V = fx["views"]
    B1 = [(v, fx["intel"]["assets"][v["symbol"]]["barrier"]) for v in V]
    B1 = [(v, b["by"][v["main"]]) for v, b in B1 if b]
    pos = [v["name"] for v, x in B1 if x["payoff"] - 2 * x["se"] > 0]
    nei = float(np.mean([x["neither"] for _, x in B1])) if B1 else None
    out = lead("A stop and a target shape the trade. They do not make it profitable.", (f"After double costs, {'no market has' if not pos else esc(', '.join(pos)) + ' has'} a positive average result over one week. " if B1 else "")
               + (f"In {p(nei)} of simulated weeks neither level is reached." if ok(nei) else ""))
    q = [s for s in fx["intel"]["calibration"]["barrier"].values() if "verdict" in s]
    test = ("" if not q else f"<p><b>How good are these chances?</b> Since 2021 they beat plain past frequencies at {sum(s['verdict'] == 'better' for s in q)} of {len(q)} horizons and were clearly worse at {sum(s['verdict'] == 'worse' for s in q)}. "
            "They come out close to the actual shares on average, but do not tell good moments from bad ones. <a href='#validation'>See the test</a></p>")
    out += f'<section id="barriers">{grp("Target or stop: which comes first?")}{test}{switch([(v["name"], barrier(v, fx)) for v in V], 0, "Market")}</section>'
    out += grp("One market, several chances: which question does each answer?") + three_questions(fx, m)
    out += f'<section id="event-ranges">{grp("Ranges around economic events")}{event_view(fx)}</section>'
    return out + f'<section id="montecarlo">{grp("Monte Carlo: five ways to simulate the future")}{mc}</section>'


# ------------------------------------------------------------------ 5. validation
def validation(fx: Row, charts: Row) -> str:
    I, main = fx["intel"], fx["cfg"]["main"]
    Q, names = I["calibration"], {v["symbol"]: v["name"] for v in fx["views"]}
    H, one = Q["horizon"], Q["horizon"]["history"][main]
    ranges = Q["ranges"]
    hit = [(i, k) for i, x in ranges.items() for k, r in x.items() if "ci" in r and r["ci"][0] <= float(k) <= r["ci"][1]]
    tot = sum(len(x) for x in ranges.values())
    words = {"better": "beats", "worse": "is worse than", "unclear": "is not clearly different from"}[one["verdict"]]
    out = lead(f"The chance of a rise {words} the base rate. The ranges held close to their stated rates.", f"{len(hit)} of {tot} range checks have the promised rate inside their 95% interval. All figures use forecasts made only with data known at the time, since {fx['cfg']['walk_forward']['test_start'][:4]}.")
    rows = []
    for src in SOURCE:
        for i, s in H[src].items():
            if "bss" in s:
                rows.append([nw(SOURCE[src]), nw(SPAN[i]), nw(f"{rp.n(s['brier'], 4)} / {rp.n(s['brier_base'], 4)}"), rp.sgn(100 * s["bss"], 2, "%"), interval(s["bss_ci"]), nw(f"{rp.n(s['log_loss'], 4)} / {rp.n(s['log_loss_base'], 4)}"), f"{rp.sgn(100 * s['gap'], 1, '')} <span class='na nw'>({rp.n(100 * s['gap_ci'][0], 1)} to {rp.n(100 * s['gap_ci'][1], 1)})</span>",
                             f"{s['n']:,}", f"{s['n_eff']:,.0f}", verdict(s)])
    out += grp("1. Chance of a rise against the base rate") + '<div class="rp scroll">' + rp.table(["Source", "Horizon", "Brier, model / base", "Skill", "95% interval", "Log loss, model / base", "Forecast minus actual, points", "Forecasts", "Independent", "Verdict"], rows, (0, 1, 9)) + "</div>"
    out += note(f"Base rate: the share of past rises known when each forecast was made. Intervals come from {I['cfg']['bootstrap']['n']:,} resamples of whole blocks of dates, at least twice as long as the horizon, with all markets of a day kept together. "
                "Independent: how many separate forecasts would carry the same information.")
    out += grp("2. Did 60% mean 60%?") + switch([(SOURCE[k], '<div class="rels">' + "".join(reliability(s, SPAN[i]) for i, s in H[k].items()) + "</div>") for k in SOURCE], 0, "Source")
    out += note("Across: the forecast chance of a rise. Up: how often prices rose. On the dashed line a forecast means what it says. Bars: 95% intervals. Published chances sit close together near 50 to 60%, so they are honest but say little.")
    cells = Q["cells"]
    get = lambda src, by, i=None: [(names.get(c["key"], str(c["key"]).capitalize() + (" volatility" if by == "vol" else "")), c) for c in cells if c["source"] == src and c["by"] == by and (i is None or c["i"] == i)]  # noqa: E731
    out += grp("3. Where is it better or worse?") + switch([(SOURCE[k], two("<h4>By market, one week</h4>" + forest(get(k, "market", main)), "<h4>By trend and volatility, one week</h4>" + forest(get(k, "trend") + get(k, "vol")))) for k in SOURCE], 0, "Source")
    hm = [(esc(n), [cell(c["bss"], .06, 1, unit="%" + {"better": " ▲", "worse": " ▼"}.get(c["verdict"], ""), tip=f"<b>{esc(n)}, {SPAN[i]}</b>" + line("95% interval", f"{rp.n(100 * c['bss_ci'][0], 1)} to {rp.n(100 * c['bss_ci'][1], 1, '%')}") + line("Independent forecasts", f"about {c['n_eff']:,.0f}")) if (c := next((c for c in cells if c["source"] == "history" and c["by"] == "market" and c["key"] == s and c["i"] == i), {})).get("bss") is not None else "<td>n/a</td>" for i in H["history"]]) for s, n in names.items()]
    k = Q["by_chance"]
    out += more("Published method by market and horizon", heat([SPAN[i] for i in H["history"]], hm))
    out += note(f"Skill against the base rate, with 95% intervals. Of {Q['count']} splits, {k['better']} score{"s" if k["better"] == 1 else ""} clearly better and {k['worse']} clearly worse. About {Q['count'] * .025:.0f} would look better by luck alone, so a single good split proves nothing.")
    roll = Q["rolling"]
    if roll.get("history"):
        S = lambda src, f: pd.Series([100 * f(x) for x in roll[src]], index=pd.to_datetime([x["date"] for x in roll[src]]))  # noqa: E731
        c1 = chart(charts, "fv_skill", "Skill over the last year of forecasts, %", [("Published method", S("history", lambda x: x["bss"]), A), ("Upper 95%", S("history", lambda x: x["bss_ci"][1]), "var(--mid)"), ("Lower 95%", S("history", lambda x: x["bss_ci"][0]), "var(--mid)")], refs=[0])
        c2 = chart(charts, "fv_gap", "Forecast minus actual rises, points", [("Published method", S("history", lambda x: x["gap"]), B), ("Upper 95%", S("history", lambda x: x["gap_ci"][1]), "var(--mid)"), ("Lower 95%", S("history", lambda x: x["gap_ci"][0]), "var(--mid)")], refs=[0])
        out += grp("4. Does it hold over time?") + two(c1, c2) + note("One week ahead, one-year windows. If zero stays between the grey lines, there is no clear skill, or no clear bias, in that year.")
    rr = [[SPAN[i], *(f"{p(r['mean'], 1)}<br><span class='na nw'>{interval(r['ci'], d=1)}</span>" if "mean" in (r := x[lv]) else rp.NA for lv in ("0.5", "0.8", "0.95")), f"{rp.sgn(100 * s['skill'], 1, '%')}<br><span class='na nw'>{interval(s['ci'])}</span>" if "skill" in (s := Q["sharp"][i]) else rp.NA] for i, x in ranges.items()]
    rv = [[f"{k.capitalize()} volatility", *(f"{p(r['mean'], 1)}<br><span class='na nw'>{interval(r['ci'], d=1)}</span>" if "mean" in (r := x[lv]) else rp.NA for lv in ("0.5", "0.8", "0.95")), rp.NA] for k, x in Q["range_vol"].items()]
    sh = [s for s in Q["sharp"].values() if "skill" in s]
    out += grp("5. Did the price ranges hold?") + '<div class="rp scroll">' + rp.table(["", "50% range", "80% range", "95% range", "Better than fixed-width ranges"], rr + rv) + "</div>"
    out += note(f"Share of closes inside the range, with 95% intervals. Last column: the gain from scaling ranges to current volatility, measured by quantile error. It is clearly positive at {sum(s['verdict'] == 'better' for s in sh)} of {len(sh)} horizons. Volatility rows: one week.")
    out += width_warning(fx)
    bb = [[SPAN[i], *(f"{p(s['forecast'][k])} / {p(s['observed'][k]['mean'])}<br><span class='na nw'>{interval(s['observed'][k]['ci'], d=0)}</span>" for k in ("target_first", "stop_first", "neither")), rp.sgn(100 * s["skill"], 1, "%"), interval(s["ci"]), f"{s['n']:,}", verdict(s)] for i, s in Q["barrier"].items() if "forecast" in s]
    out += grp("6. Were the target and stop chances right?") + '<div class="rp scroll">' + rp.table(["Within", "Target first, forecast / happened", "Stop first, forecast / happened", "Neither, forecast / happened", "Skill", "95% interval", "Tests", "Verdict"], bb, (0, 7)) + "</div>" if bb else ""
    out += note("The engine was run again on past dates, every fifth session since 2021, with only the data of that date. The outcome comes from real highs and lows. Skill: against the past frequency of each outcome.") if bb else ""
    return out + f'<section id="paths">{grp("7. Recorded forecasts: first version, revisions, outcome")}{tracking(fx)}</section>'


def tracking(fx: Row) -> str:
    I, V = fx["intel"], fx["views"]
    t, by = I["tracks"], {v["symbol"]: v for v in V}
    out = f"<p><b>{t['forecasts']} forecasts recorded, {t['outcomes']} settled.</b> " + (f"{len(t['revisions'])} target days have more than one forecast. " if t["revisions"] else "No target day has two forecasts yet, so there is no revision to judge. ")
    out += (f"The later forecast was closer in {t['closer']} of {t['settled']} settled cases.</p>" if t["settled"] else "</p>")
    out += switch([(v["name"], paths(v, fx)) for v in V], 0, "Market")
    if t["revisions"]:
        rows = []
        for r in sorted(t["revisions"], key=lambda r: r["target"])[-40:]:
            v = by.get(r["symbol"])
            if v:
                rows.append([esc(v["name"]), f"{pd.Timestamp(r['target']):%d %b}", " → ".join(fv.fmt(v, x) for x in r["median"]), " → ".join(p(x) for x in r["p_up"]), " → ".join(f"{pd.Timestamp(x):%d %b}" for x in r["made"]), fv.fmt(v, r["actual"]) if r["actual"] is not None else "open"])
        out += grp("Revisions of the same target day") + '<div class="rp scroll">' + rp.table(["Market", "Target day", "Middle", "Chance of a rise", "Made on", "Outcome"], rows, (0, 1, 4)) + "</div>"
    if I["theses"]:
        rows = []
        for x in I["theses"]:
            v = by[x["symbol"]]
            mv = rp.delta(100 * (x["now"] - x["start"]), 0, " bp", False) if v["unit"] == "yield" else rp.delta(100 * (x["now"] / x["start"] - 1), 1, "%", False)
            rows.append([f"<b>{esc(x['name'])}</b><br><span class='na nw'>{pd.Timestamp(x['day']):%d %b}</span>", esc(x["thesis"]), esc(x["invalid"]), f"{fv.fmt(v, x['start'])} → {fv.fmt(v, x['now'])}", mv, "Rewritten" if x["changed"] else "Unchanged"])
        n = max(x["sessions"] for x in I["theses"])
        out += grp("First thesis against what happened") + '<div class="rp scroll">' + rp.table(["Thesis", "What we wrote", "What would prove it wrong", "Price then and now", "Move", "Since then"], rows, (0, 1, 2, 5)) + "</div>"
        out += note(f"The thesis is judgement, shown as first written. {'Only ' + str(n) + ' session' + ('s have' if n != 1 else ' has') + ' passed, so it is far too early to judge.' if n < 21 else 'Compare it with the move.'}")
    return out + '<p>All scores of the live record are in <a href="#record">Track record</a>.</p>'
