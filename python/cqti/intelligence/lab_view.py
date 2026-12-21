"""Chapters of the research lab: liquidity, contagion, model disagreement, valuation, strategy laboratory, thesis changes,
catalysts, allocation and concentration. Also the evidence frame that every main conclusion uses.

Numbers come from `lab_build`. This file arranges and explains them, and says who is speaking: data, model or judgement."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from . import brief
from . import report as rp
from .desk_view import A, B, G, cell, chart, dp, gauge, gone, grp, heat, lead, more, note, ok, p, shade, tile, two
from .fmt import esc

Row = dict[str, Any]
HOT, GREY = "var(--hot)", "var(--neutral)"
GROUP = {"Stocks": A, "Treasuries": B, "Credit": G, "Gold": GREY, "Crypto": HOT, "Cash": "var(--line)"}
WORD = {1: ("u", "Helps"), -1: ("d", "Hurts"), 0: ("n", "No change")}


# ------------------------------------------------------------------ shared pieces
def evidence(observed: str, model: str, reading: str, implication: str, trust: list[tuple[str, str]] | None = None) -> str:
    """Four voices kept apart, then how far to trust them."""
    cols = (("Observed", observed), ("Model output", model), ("Our interpretation", reading), ("What it implies", implication))
    out = '<div class="evi">' + "".join(f"<div><h4>{a}</h4><p>{b}</p></div>" for a, b in cols) + "</div>"
    return out + ('<p class="trust">' + "".join(f"<span>{a}: <b>{b}</b></span>" for a, b in trust) + "</p>" if trust else "")


def word(k: int | None, up: str = "Up", down: str = "Down", flat: str = "Flat") -> str:
    return rp.NA if k is None else f'<span class="word {"u" if k > 0 else "d" if k < 0 else "n"}">{up if k > 0 else down if k < 0 else flat}</span>'


def ci(g: tuple[float, float, float]) -> str:
    return f"<span class='nw'>{rp.sgn(g[0], 2, '')} ({rp.n(g[1], 2)} to {rp.n(g[2], 2)})</span>"


def stack(parts: list[tuple[str, float, str]]) -> str:
    """One bar of shares. `parts`: name, share, colour."""
    tip = "".join(f"<div><span>{esc(n)}</span><span>{100 * v:.0f}%</span></div>" for n, v, _ in parts)
    return f'<div class="stack" tabindex="0" data-tip="{esc(tip)}">' + "".join(f'<i style="flex:{max(v, 0):.4f};background:{c}"></i>' for _, v, c in parts if v > .004) + "</div>"


def keys(items: list[tuple[str, str]]) -> str:
    return '<div class="key">' + "".join(f'<span><i class="box" style="background:{c}"></i>{esc(n)}</span>' for n, c in items) + "</div>"


def filters(target: str, items: list[str], label: str) -> str:
    return f'<div class="filt" data-for="{target}" role="group" aria-label="{label}"><button aria-pressed="true" data-f="">All</button>' + "".join(f'<button aria-pressed="false" data-f="{esc(x)}">{esc(x)}</button>' for x in items) + "</div>"


def plain(x: str) -> str:
    """Older text without its source numbers, because the source list has changed since."""
    return esc(re.sub(r"\s*\[\d+\]", "", x))


def day(x: Any) -> str:
    t = pd.Timestamp(x)
    return f"{t.day} {t:%b %Y}"


# ------------------------------------------------------------------ macro: liquidity and credit
def liquidity(L: Row, R: Row, C: Row) -> str:
    v = L.get("liquidity")
    if not v:
        return gone(R, "Liquidity data", "chapter liquidity")
    n = v["votes"]
    text = {"Easier": "Money is getting easier.", "Tighter": "Money is getting tighter.", "Little changed": "Money conditions have barely changed in three months."}[v["word"]]
    out = lead(text, f"{sum(x['vote'] > 0 for x in n)} of {len(n)} measures eased, {sum(x['vote'] < 0 for x in n)} tightened and {sum(x['vote'] == 0 for x in n)} stayed about the same. The price of money is a separate matter: real yields are in the global macro chapter.")
    unit = {"Fed net liquidity": ("US$ tn", 2), "Bank lending standards": ("% net", 1)}
    out += '<div class="scroll"><table class="dt"><thead><tr><th>Measure</th><th>Now</th><th>Change, 3 months</th><th class="l">Rank, 5 years</th><th class="l">Effect</th><th class="l">Data to</th></tr></thead><tbody>' + "".join(
        f'<tr><td><b>{esc(x["name"])}</b> <span class="n">{unit.get(x["name"], ("%" if "spread" in x["name"] else "", 2))[0]}</span></td><td>{rp.n(x["now"], unit.get(x["name"], ("", 2))[1])}</td><td>{rp.sgn(x["change"], unit.get(x["name"], ("", 2))[1], "")}</td><td class="l nw">{gauge(x["rank"])}</td><td class="l">{word(x["vote"], "Easier", "Tighter", "Little changed")}</td><td class="l">{day(x["date"])}</td></tr>' for x in n) + "</tbody></table></div>"
    s = lambda k, d=1300: v[k].dropna().tail(d) if v.get(k) is not None else None  # noqa: E731
    left = chart(C, "lqn", "Fed net liquidity, US$ trillion", [("Net liquidity", s("net", 320), A)], 210, "num2", src="Fed assets minus the Treasury's account and reverse repos. Federal Reserve, weekly.") if v.get("net") is not None else ""
    right = chart(C, "lqs", "Credit spreads over Treasuries, %", [(a, s(k), c) for a, k, c in (("High yield", "hy", A), ("Investment grade", "ig", B)) if v.get(k) is not None], 210, "num2", src="ICE BofA indices, via FRED.") if v.get("hy") is not None else ""
    out += two(left, right)
    bank = [[f"<b>{b['name']}</b>", dp(b["yoy"]) if ok(b["yoy"]) else "n/a", dp(b["q"]) if ok(b["q"]) else "n/a", day(b["date"]) if b["date"] else "not available today"] for b in v["banks"]]
    a = grp("Central bank balance sheets") + '<div class="rp scroll">' + rp.table(["Bank", "On the year", "3 months", "Data to"], bank, (0, 3)) + "</div>" + note("In each bank's own currency. A shrinking balance sheet drains money from markets, slowly.")
    k = v.get("stocks")
    b = ""
    if k:
        q = k["rows"]
        b = grp("Do hard-to-trade stocks pay more?") + '<div class="rp scroll">' + rp.table(["S&P 500 stocks, by ease of trading", "Traded a day, US$ m", "Cost to trade, bp", "Return a year", "After costs", "Past month"],
            [[esc(x["name"]), rp.n(x["adv"] / 1e6, 0), rp.n(1e4 * x["cost"], 0), dp(x["gross"]), dp(x["net"]), dp(x["m1"])] for x in q], (0,)) + "</div>"
        b += note(f"{'A clear' if abs(k['t']) >= 2 else 'No clear'} difference between the least and the most liquid group: {dp(k['spread'])} a year, t = {rp.n(k['t'], 1)}, over {k['months']} months. Cost is for one order of US${k['order'] / 1e6:.0f} million. Today's index members only, which flatters past returns.")
    out += two(a, b)
    return out + note("Financial conditions index: Chicago Fed, below zero means looser than average since 1971. An arrow up means easier money.")


# ------------------------------------------------------------------ cross-asset: contagion
def contagion(L: Row, R: Row, C: Row) -> str:
    t = L.get("contagion")
    if not t:
        return gone(R, "Contagion analysis", "chapter contagion")
    s, now, nm = t["avg"], float(t["index"].iloc[-1]), t["names"]
    tr = t["stress"].loc["SPY", "IEF"]
    first = t["net"][0]
    out = lead(f"In the worst weeks for stocks, markets move together {'much ' if s[1] > 1.6 * s[0] else ''}more.", f"The average link between ten markets was {rp.n(s[0], 2)} in normal times and {rp.n(s[1], 2)} in the worst tenth of weeks. Diversification is weakest when it is needed most.")
    out += evidence(f"Average correlation {rp.n(s[0], 2)} in calm weeks and {rp.n(s[1], 2)} in stress, since {t['from'][:4]}. Treasuries against stocks in stress: {rp.n(tr, 2)}.",
                    f"The spillover index is {rp.n(now, 0, '%')}, higher than on {p(t['rank'])} of past dates. The largest net sender of shocks is {esc(first['name'])}.",
                    "Stocks, credit and Bitcoin act as one group in a sell-off. " + ("Treasuries still offset part of it." if tr < -.15 else "Treasuries offer little protection."),
                    "Count stocks, high-yield bonds and Bitcoin as one risk when sizing. If a fall in all of them together is not bearable, the total is too large.",
                    [("Sample", f"{t['days']} stress days"), ("Method", "Diebold-Yilmaz spillovers, one-year window"), ("Confidence", "medium: past crises differ from each other")])
    ks = list(nm)

    def grid(M: pd.DataFrame) -> str:
        return heat([esc(nm[k].replace("Emerging mkts", "EM").replace("US stocks", "US").replace("High yield", "HY")) for k in ks], [(esc(nm[a]), ['<td><span class="n">–</span></td>' if a == b else cell(M.loc[a, b], 1, 2, 1, tip=f"<b>{esc(nm[a])} and {esc(nm[b])}</b><div><span>Calm</span><span>{t['calm'].loc[a, b]:.2f}</span></div><div><span>Stress</span><span>{t['stress'].loc[a, b]:.2f}</span></div>") for b in ks]) for a in ks], "slim corr")
    out += two(grp("Correlation in calm weeks") + grid(t["calm"]), grp("Correlation in the worst weeks") + grid(t["stress"]))
    out += note("Daily changes, ten years. Worst weeks: days inside the worst tenth of five-day periods for US stocks. Green means together, red means opposite.")
    rows = [[f"<b>{esc(x['name'])}</b>", p(x["joint"]), dp(x["mean"]), rp.n(x["calm"], 2), rp.n(x["stress"], 2), brief.tag("CHECK", "Joins the fall") if x["joint"] >= .3 else brief.tag("OK", "Offsets it") if x["mean"] > 0 else "Partly"] for x in t["tails"]]
    a = grp("When US stocks have one of their worst days") + '<div class="rp scroll">' + rp.table(["Market", "Has one too", "Average move", "Link, calm", "Link, stress", "Behaviour"], rows, (0, 5)) + "</div>" + note(f"Worst days: the worst {p(t['tail'])} for each market. If markets were unrelated, the first column would show {p(t['tail'])}.")
    b = chart(C, "spl", "Spillover index, %", [("Share of surprises that come from other markets", t["index"], A)], 220, "num0") + '<div class="rp scroll" style="margin-top:14px">' + rp.table(["Market", "Sends", "Receives", "Net"], [[esc(x["name"]), p(x["give"]), p(x["take"]), rp.sgn(100 * x["net"], 0, "%")] for x in t["net"]]) + "</div>" + note("Net senders lead, net receivers follow. This is a statistical link and does not prove a cause.")
    return out + two(a, b)


# ------------------------------------------------------------------ forecasts: model disagreement
def disagreement(L: Row, R: Row) -> str:
    q = L.get("disagreement")
    if not q:
        return gone(R, "Model comparison", "chapter disagreement")
    X, T, F = q["rows"], q["tests"], q["families"]
    split = [x["name"] for x in X if x["state"] == "Split"]
    one = [x["name"] for x in X if x["state"] == "One-sided"]
    c, z = T["combine"], T["conflict"]
    good = c["t"] >= 2
    out = lead(f"Models disagree on {len(split)} of {len(X)} markets." if split else "No market shows a deep split between models today.",
               (f"Split: {esc(', '.join(split))}. " if split else "") + (f"One-sided: {esc(', '.join(one))}. " if one else "") + "We show every view and do not average them, because averaging has not passed a test.")
    out += evidence("Six kinds of model read the same prices and economic data. Two more views, company profits and volatility, come from other data.",
                    f"Averaging five signals gave a result of {rp.sgn(c['mean'], 2, '')} normal monthly moves since {T['from'][:4]} (t = {rp.n(c['t'], 1)}). A t of 2 or more would suggest skill.",
                    f"Months that began with conflicting signals had {('moves of about the same size as other months' if abs(z['t']) < 2 else 'larger moves' if z['gap'] > 0 else 'smaller moves')} (t = {rp.n(z['t'], 1)}). " + ("Conflict tells us something about the size of moves." if abs(z["t"]) >= 2 else "So conflict is not a reliable warning either."),
                    "Where models split, treat the direction as unknown. " + ("Combining models may help and deserves a longer test." if good else "Do not trade an average of them."),
                    [("Sample", f"{c['n']:,} overlapping days, {T['hold']}-day results"), ("Signals in conflict", f"{p(z['share'])} of the time"), ("Grade", "Supported" if good else "Not supported")])

    def tilt(x: Row, k: str) -> str:
        t = x["tilt"][k]
        if t is None:
            return '<td><span class="n">n/a</span></td>'
        tip = f"<b>{esc(x['name'])}: {k.lower()} models</b><div><span>Chance of a rise in a week</span><span>{100 * (x['base'] + t):.0f}%</span></div><div><span>All past weeks</span><span>{100 * x['base']:.0f}%</span></div>"
        return f'<td><span tabindex="0" style="{shade(t, .12)}" data-tip="{esc(tip)}">{rp.sgn(100 * t, 0, "")}</span></td>'
    st = {"Split": "CHECK", "Some disagreement": "", "One-sided": "", "No clear view": "", "No data": ""}
    rows = [(f"<b>{esc(x['name'])}</b>", [*(tilt(x, k) for k in F), f"<td>{word(x['fundamental'], 'Better', 'Worse') if x['fundamental'] is not None else '<span class=n>–</span>'}</td>", f"<td>{esc(str(x['vol']).capitalize())}</td>", f"<td>{brief.tag(st[x['state']], x['state'])}</td>"]) for x in X]
    out += grp("Every view, side by side") + heat([*F, "Profits", "Volatility", "Together"], rows)
    out += note("Coloured cells: the chance of a rise in one week, in points above or below the average past week. Negative means less likely than usual. Profits: analysts raise or cut more estimates (US indices only). "
                "Split means that at least two kinds point each way. None of these models has passed its test, so no cell is a signal.")
    names = {"trend": "Trend", "breakout": "Breakout", "momentum": "Momentum", "reversion": "Stretch", "relative": "Relative strength", "strength": "Relative strength"}
    s = [[esc(names.get(k, k.replace("_", " ").capitalize())), rp.sgn(v["mean"], 3, ""), rp.n(v["t"], 1)] for k, v in sorted(T["singles"].items(), key=lambda t: -t[1]["t"])] + [["<b>Average of the five</b>", rp.sgn(c["mean"], 3, ""), rp.n(c["t"], 1)]]
    e = [[esc(x["name"]), rp.sgn(1000 * x["ensemble"]["gain"], 2, ""), rp.n(x["ensemble"]["t"], 1), f"{x['ensemble']['n']:,}"] for x in X if x["ensemble"]]
    return out + two(grp("Is the average better than its parts?") + '<div class="rp scroll">' + rp.table(["Signal", "Result a month", "t"], s) + "</div>" + note("Result in units of a normal monthly move, over the asset's own average. Seven assets, overlapping months, errors corrected for overlap."),
                     grp("Does an average of all models beat the base rate?") + '<div class="rp scroll">' + rp.table(["Market", "Gain in Brier score, x 1,000", "t", "Forecasts"], e) + "</div>" + note("One week ahead since 2021. A positive gain means better chances than the past share of rising weeks."))


# ------------------------------------------------------------------ fundamentals: valuation
def valuation(L: Row, R: Row, C: Row) -> str:
    v = L.get("valuation")
    if not v or not v.get("market"):
        return gone(R, "Valuation data", "chapter valuation")
    h, k, e = v.get("history"), v["market"], v.get("erp")
    S = [r for r in v["sectors"] if r["group"]]
    by = lambda g: ", ".join(esc(r["name"]) for r in S if r["group"] == g) or "none"  # noqa: E731
    c = h and h["cape"]
    im = [x for x in v.get("implied") or [] if x["growth"] is not None]
    out = lead(f"US stocks are {'expensive' if c and c['rank'] > .8 else 'cheap' if c and c['rank'] < .2 else 'near the middle'} against their own history." if c else f"US stocks cost {rp.n(k['pe'])} times next year's expected profit.",
               (f"The ten-year price ratio (CAPE) is {rp.n(c['now'])}, against a middle value of {rp.n(c['median'])} since 1990. " if c else "") + "A high price says little about the next year. It has mattered over ten.")
    gr = v.get("eps_growth") or {}
    out += evidence((f"CAPE {rp.n(c['now'])}, higher than in {p(c['rank'])} of months since 1990. " if c else "") + f"Price to next year's expected profit: {rp.n(k['pe'])}.",
                    (f"At this price, with a required return {p(im[len(im) // 2]['erp'])} above Treasuries, profits must grow {p(im[len(im) // 2]['growth'], 1)} a year for {v['assume']['years']} years. " if im else "") + (f"Past ten years: {p(gr[10], 1)}." if gr.get(10) else ""),
                    "The two measures differ, because CAPE uses ten years of past profits and profits grew fast. The market pays for that growth to continue, which leaves little room for a disappointment. " + ("Bonds compete: the earnings yield is only " + rp.n(100 * v["gap"], 1) + " points above the 10-year real yield." if ok(v.get("gap")) else ""),
                    "Valuation is a reason to expect lower long-run returns, not a reason to sell this month. Prefer sectors where profits improve and the price is not extreme, once a rule for doing so passes a test.",
                    [("Sample", f"{h['fit']['n']:,} months, but only about {h['fit']['separate']:.0f} separate decades" if h else "today's prices"), ("Data to", day(h["date"]) if h else "today"), ("Confidence", "high on the level, low on timing")])
    out += tile([("Price / next profit", rp.n(k["pe"]), "S&P 500, sum of all members"), ("EV / EBITDA", rp.n(k["ev"]), "price including debt"), ("Price / sales", rp.n(k["ps"], 2), "reported sales"),
                 ("Earnings yield", p(v.get("yield"), 1), f"10-year Treasury pays {rp.n(v['y10'], 2, '%')}"),
                 *([("Equity risk premium", p(e["now"], 2), f"Damodaran, {day(e['date'])}, rank {100 * e['rank']:.0f} since {e['from'][:4]}")] if e else [])])
    if h:
        q = h["cape"]["q"]
        a = chart(C, "cape", "CAPE since 1990", [("CAPE", h["cape"]["series"], A), ("Middle value", pd.Series(c["median"], index=h["cape"]["series"].index), GREY)], 240, "num0", [q[0], q[3]], f"Price divided by the ten-year average of real profits. Dashed lines: lowest and highest tenth. Source: Robert Shiller, to {day(h['date'])}.")
        rows = [[f"{b['low']:g} to {b['high']:g}" if b["high"] else f"Above {b['low']:g}", str(b["n"]), dp(b["median"]), f"{dp(b['p10'])} to {dp(b['p90'])}"] for b in h["buckets"]]
        b_ = grp("What followed similar prices") + '<div class="rp scroll">' + rp.table(["CAPE at the start", "Months", "Real return a year, next 10 years", "Eight in ten between"], rows) + "</div>" + note(f"Since 1881, after inflation, with dividends. Months overlap, so this is about {h['fit']['separate']:.0f} separate decades and not {h['fit']['n']:,} proofs. CAPE explains {p(h['fit']['r2'])} of the differences.")
        out += two(a, b_)
    if im:
        t = [[p(x["erp"]), rp.n(100 * (v["assume"]["long_run"] + x["erp"]), 1, "%"), f"<b>{p(x['growth'], 1)}</b>"] for x in im]
        a = grp("What growth does the price assume?") + '<div class="rp scroll">' + rp.table(["Extra return over Treasuries", "Required return", "Profit growth a year, 10 years"], t) + "</div>" + note(f"From expected profit, {p(v['assume']['payout'])} of it paid out, then growth equal to the 10-year yield. These are assumptions. Actual past growth: " + ", ".join(f"{p(g, 1)} over {n} years" for n, g in gr.items()) + " (reported, before inflation).")
        b_ = chart(C, "erp", "Equity risk premium, %", [("Implied premium", 100 * e["series"], A)], 220, "num1", [100 * e["median"]], "Extra yearly return that the index price implies over Treasuries. Published by Aswath Damodaran, monthly. Dashed: middle value.") if e else ""
        out += two(a, b_)
    sect = ["Dear, profits improving", "Dear, profits not improving", "Cheaper, profits improving", "Cheaper, profits not improving"]
    out += grp("Expensive is not the same as unattractive") + '<div class="defs" style="grid-template-columns:repeat(auto-fit,minmax(210px,1fr))">' + "".join(f"<p><b>{g}</b> {by(g)}</p>" for g in sect) + "</div>"
    cl = {"Dear, profits improving": "w", "Dear, profits not improving": "bad", "Cheaper, profits improving": "ok", "Cheaper, profits not improving": ""}
    rows = "".join(f'<tr data-k="{esc((r["group"] or "").split(",")[0])}"><td><b>{esc(r["name"])}</b></td><td>{rp.n(r["pe"])}</td><td>{rp.n(r["ev"])}</td><td>{rp.n(r["ps"], 2)}</td><td>{dp(r["growth"])}</td><td>{p(r["margin"])}</td><td>{r["up"]} / {r["down"]}</td><td class="l"><span class="tag {cl.get(r["group"], "")}">{esc(r["group"] or "Too few changes")}</span></td></tr>' for r in v["sectors"])
    out += filters("valsec", ["Dear", "Cheaper"], "Sector filter") + '<div class="scroll"><table class="dt" id="valsec"><thead><tr><th>Sector</th><th>Price / next profit</th><th>EV / EBITDA</th><th>Price / sales</th><th>Sales growth</th><th>Operating margin</th><th>Estimates raised / cut</th><th class="l">Group</th></tr></thead><tbody>' + rows + "</tbody></table></div>"
    out += note(f"Dear: above the whole index at {rp.n(k['pe'])}. Improving: more estimates raised than cut in 30 days, among the largest companies. Loss makers are left out of the profit ratio, which makes it look lower. Yahoo data. Sector ratios have no free history, so we compare sectors with each other and only the index with its past.")
    return out


def depth(L: Row) -> str:
    """How sure analysts are, how their estimate moved, and how often companies beat it. Shown inside the earnings chapter."""
    x = L.get("depth")
    if not x:
        return ""
    P = [[{90: "90 days ago", 60: "60 days ago", 30: "30 days ago", 7: "7 days ago", 0: "Now"}[k], dp(v, 2)] for k, v in x["path"].items()]
    S = [[f"{'Latest' if s['back'] == 0 else str(s['back']) + ' quarter' + ('s' if s['back'] > 1 else '') + ' earlier'}", dp(s["median"]), p(s["beat"]), str(s["n"])] for s in sorted(x["surprises"], key=lambda s: -s["back"])]
    wide = x["dispersion"].dropna().sort_values(ascending=False)
    li = lambda y: ", ".join(f"{s} {100 * v:.0f}%" for s, v in y.items())  # noqa: E731
    return grp("Momentum, surprises and doubt") + '<div class="three"><div><h3>Estimate for this year against 90 days ago</h3><div class="rp">' + rp.table(["", "Typical company"], P) + '</div></div><div><h3>Surprises, last four quarters</h3><div class="rp">' + rp.table(["Quarter", "Typical", "Beat", "Companies"], S) + f'</div></div><div><h3>How far analysts disagree</h3><p style="margin-top:6px">The gap between the highest and lowest estimate is {p(x["median"])} of the average for a typical company, with about {x["analysts"]:.0f} analysts each.</p><p style="margin-top:6px"><b>Most doubt</b><br>{li(wide.head(5))}</p><p style="margin-top:6px"><b>Least doubt</b><br>{li(wide.tail(5)[::-1])}</p></div></div>' + note("Companies usually beat, because estimates are cut before results. So a beat alone is not good news. Yahoo, estimates for the running year.")


# ------------------------------------------------------------------ strategy laboratory
def lab(L: Row, C: Row, R: Row) -> str:
    z = L.get("lab")
    if not z:
        return gone(R, "Strategy tests", "chapter engines")
    X, good = z["rows"], [x for x in z["rows"] if x["grade"] == "Supported"]
    top = max(X, key=lambda x: x["gap2"][0])
    safe = max(X, key=lambda x: x["max_dd"] - x["bench"]["max_dd"])
    g = z["combination"]
    out = lead(f"{len(good) if good else 'None'} of {len(X)} strategies beat{'s' if len(good) == 1 else ''} simply holding the same funds.",
               f"Best on paper at double costs: {top['name'].lower()}, with a Sharpe ratio {rp.sgn(top['gap2'][0], 2, '')} above holding, but the likely range is {rp.n(top['gap2'][1], 2)} to {rp.n(top['gap2'][2], 2)}. {safe['name']} did cut losses: its deepest fall was {p(-safe['max_dd'])}, against {p(-safe['bench']['max_dd'])} for holding. It was invested only {p(safe['exposure'])} of the time.")
    out += evidence(f"Daily prices of 12 funds since {X[0]['from'][:4]} (styles since {next((x['from'][:4] for x in X if x['name'] == 'Factor rotation'), 'n/a')}), to {day(z['to'])}.",
                    f"{len(good)} of {len(X)} pass all four checks. {z['trials']} variants were run, and every one is counted in the correction.",
                    "Several rules lose less in a crash because they hold cash. That is a real difference in risk. It is not proof of a higher return for the risk taken.",
                    "No strategy earns a position. Research may continue on trend rules as a way to limit losses, not as a source of return.",
                    [("Costs", "charged at 1, 2 and 4 times normal"), ("Trades", "one day after the signal"), ("Rules fixed", "before the first run, 21 December 2026"), ("Bias", "funds chosen today")])
    rows = [[f"<b>{esc(x['name'])}</b>", p(x["cagr"], 1), rp.n(x["gross_sharpe"], 2), rp.n(x["sharpe"], 2), rp.n(x["sharpe2"], 2), rp.n(x["bench"]["sharpe"], 2), ci(x["gap2"]), p(-x["max_dd"]), p(-x["bench"]["max_dd"]), p(x["exposure"]), rp.n(x["turnover"], 1, "x"), rp.n(x["dsr"], 2), brief.tag("OK" if x["grade"] == "Supported" else "CHECK", x["grade"])] for x in X]
    out += grp("Results after costs") + '<div class="rp scroll">' + rp.table(["Strategy", "Return a year", "Sharpe, no costs", "Sharpe, net", "Sharpe, 2x costs", "Holding", "Difference at 2x (95% range)", "Deepest fall", "Holding's fall", "Invested", "Turnover", "Deflated Sharpe", "Verdict"], rows, (0, 12)) + "</div>"
    out += note("Sharpe: yearly return for each unit of risk. Difference: rule minus holding, with a range from 2,000 resamples of 21-day blocks. If the range includes zero, luck can explain it. Deflated Sharpe needs 0.95 or more.")
    n = z["nav"]
    pick = ["Trend following", "Momentum", "Mean reversion"]
    out += two(chart(C, "labn", "Growth of 1, after costs", [*((k, n[k], c) for k, c in zip(pick, (A, B, G)) if k in n), ("Holding", n[f"{pick[0]}|hold"], GREY)], 280, "num2", [1], "Three strategies and an equal holding of the same 12 funds."),
               chart(C, "labd", "Fall from the last peak, %", [(k, 100 * (n[c0].dropna() / n[c0].dropna().cummax() - 1), c) for k, c0, c in (("Trend following", "Trend following", A), ("Holding", "Trend following|hold", GREY))], 280, "num0", [0], "Trend rules give up part of the gains and avoid part of the fall."))
    st = ["Bull", "Sideways", "Bear"]
    reg = heat([f"{s}: {w}" for s in st for w in ("rule", "hold")], [(esc(x["name"]), [cell(x["regimes"][s][w], 2, 1, 1) for s in st for w in ("rule", "hold")]) for x in X])
    wf = [[esc(x["name"]), x["walk"]["from"], rp.n(x["walk"]["sharpe"], 2), rp.n(x["walk"]["bench"], 2), p(-x["walk"]["max_dd"]), " ".join(dict.fromkeys(str(k["setting"]) for k in x["picks"]))] for x in X if x["walk"]]
    out += two(grp("Sharpe ratio in each market regime") + reg + note("Regime of US stocks the day before."), grp("Walk-forward: choose the setting on the past five years, trade the next") + '<div class="rp scroll">' + rp.table(["Strategy", "From", "Sharpe", "Holding", "Deepest fall", "Settings chosen"], wf, (0, 5)) + "</div>" + note("Settings are in trading days, except mean reversion (standard deviations) and regime (share kept in a bear market)."))
    rb = [[esc(x["name"]), "  ".join(f"<span class='nw'>{esc(k)}: <b>{rp.n(v, 2)}</b></span>" for k, v in x["grid"].items()), rp.n(x["bench"]["sharpe"], 2), p(x["share"]), f"{rp.sgn(x['halves'][0], 2, '')} / {rp.sgn(x['halves'][1], 2, '')}"] for x in X if len(x["grid"]) > 1]
    out += grp("Does it work with other settings and in both halves?") + '<div class="rp scroll">' + rp.table(["Strategy", "Sharpe by setting", "Holding", "Settings that beat holding", "Difference before / after 2017"], rb, (0, 1)) + "</div>"
    cm, names = z["corr"], list(z["corr"])
    out += two(grp("Do the strategies differ?") + heat([esc(k.split()[0]) for k in names], [(esc(a), ['<td><span class="n">–</span></td>' if a == b else cell(cm.loc[a, b], 1, 2, 1) for b in names]) for a in names], "slim corr") + note("Correlation of daily returns after costs."),
               grp("Is combining them justified?") + f"<p>Four rules in equal parts beat the best single one ({esc(g['best'].lower())}) by {rp.sgn(g['gap'][0], 3, '')} in Sharpe ratio, with a likely range of {rp.n(g['gap'][1], 2)} to {rp.n(g['gap'][2], 2)}. {'That is a reason to combine them.' if g['gap'][1] > 0 else 'That is no reason to combine them.'}</p>" + grp("What each rule does") + '<dl class="rec">' + "".join(f"<dt>{esc(x['name'])}</dt><dd>{esc(x['text'])}</dd>" for x in X) + "</dl>")
    chk = list(X[0]["checks"])
    out += more("All four checks, strategy by strategy", rp.table(["Strategy", *chk], [[esc(x["name"]), *(("Yes" if x["checks"][k] else "No") for k in chk)] for x in X], tuple(range(5))))
    ys = sorted({y for x in X for y in x["years"]}, reverse=True)
    return out + more("Year by year", rp.table(["Year", *(esc(x["name"]) for x in X), "Holding"], [[str(y), *(dp(x["years"].get(y)) for x in X), dp(X[0]["bench_years"].get(y))] for y in ys]))


# ------------------------------------------------------------------ opportunities: thesis changes and catalysts
def fig(x: Row, k: str) -> str:
    return rp.n(x[k], x["dec"], x["unit"]) if ok(x[k]) else "n/a"


STATUS = {"Strengthened": "ok", "Weakened": "bad", "Broken": "bad", "Mixed": "w", "Little changed": ""}


def status(w: str) -> str:
    return f'<span class="tag {STATUS.get(w, "")}">{esc(w)}</span>'


def changes(L: Row, R: Row, T: Any) -> str:
    t = L.get("theses")
    if not t or not t["rows"]:
        return gone(R, "The thesis monitor", "chapter theses")
    X = t["rows"]
    g = {w: [x["name"] for x in X if x["word"] == w] for w in STATUS}
    main = [f"{w}: {esc(', '.join(v))}" for w, v in g.items() if v and w != "Little changed"]
    out = lead(f"{sum(len(v) for w, v in g.items() if w != 'Little changed')} of {len(X)} theses have new evidence that counts.", (". ".join(main) + "." if main else "No monitored figure moved far enough to change a case."))
    out += note("Every thesis has a fixed list of figures and a smallest change that counts, written down before the first run. The status compares today with four weeks ago. " + (f"The last recorded report is from {day(t['previous'])}{', rebuilt from the saved dashboard' if t.get('source') else ''}." if t["previous"] else "This is the first recorded report, so there is no earlier thesis to compare with."))
    for x in X:
        since = {y["key"]: y for y in x["since"]}
        rows = []
        for y in x["month"]:
            e = y["effect"]
            s = since.get(y["key"])
            rows.append([esc(y["name"]), fig(y, "old"), fig(s, "old") if s else "n/a", f"<b>{fig(y, 'now')}</b>", rp.NA if e is None else word(e, *(WORD[1][1], WORD[-1][1], WORD[0][1]))])
        moved = [y for y in x["month"] if y["effect"]]
        hist = f'<p class="mut">Conclusion on {day(t["previous"])}</p><p>{plain(x["before"]["final"])}</p>' if x["before"] else '<p class="mut">No earlier version is on record.</p>'
        hist += f'<p class="mut">Conclusion today{" (unchanged)" if x["same"] else ""}</p><p><b>{T(x["final"])}</b></p>'
        say = ("<p>" + ". ".join(f"{esc(y['name'])} {'rose' if y['change'] > 0 else 'fell'} by {rp.n(abs(y['change']), y['dec'], ' points' if y['unit'] == '%' else y['unit'])}, which {'helps' if y['effect'] > 0 else 'hurts'}" for y in moved) + ".</p>") if moved else "<p>Nothing reached the smallest change that counts.</p>"
        inv = "".join(f'<li class="{"y" if v else ""}">{esc(n)}: <b>{"met" if v else "not met"}</b></li>' for n, v in x["checks"])
        out += (f'<article class="tc"><header><h3>{esc(x["name"])}</h3>{status(x["word"])}<span class="n">{x["plus"]} for, {x["minus"]} against</span><span class="mut">{"Since the last report: " + esc(x["short"].lower()) if x["short"] else ""}</span></header>'
                f'<div class="tcb"><div><h4>Thesis</h4>{hist}</div><div><h4>New evidence</h4><div class="rp scroll">' + rp.table(["Figure", "4 weeks ago", "Last report", "Now", "Effect"], rows, (0, 4)) + f'</div></div><div><h4>What changed</h4>{say}<h4 style="margin-top:12px">Does the implication need another look?</h4><p>{esc(x["act"])}</p>'
                + (f'<h4 style="margin-top:12px">Its own exit rule</h4><ul class="dotl">{inv}</ul>' if inv else "") + "</div></div></article>")
    return out + note("Net evidence of two or more changes the status. Figures without a stored history show n/a and are not counted. A stronger thesis is still an opinion, and no model supports a trade.")


def catalysts(L: Row, R: Row, T: Any) -> str:
    X = L.get("catalysts")
    if not X:
        return gone(R, "The catalyst list", "chapter catalysts")
    big = [x for x in X if x["level"] == 3 and x["date"] is not None][:1]
    kinds = list(dict.fromkeys(x["type"] for x in X))
    when = lambda x: esc(x.get("when") or "No date") if x["date"] is None else f'{x["date"]:%a} {x["date"].day} {x["date"]:%b}' + (f', {x["date"]:%H.%M}' if x.get("timed") else "")  # noqa: E731
    out = lead(f"Next main event: {esc(big[0]['title'])}, {when(big[0])}." if big else f"{len(X)} dated events are ahead.", "A catalyst is a date when new information can change a price. It says when to pay attention, not which way the price will go.")
    pay, X = [x for x in X if x["type"] == "Dividend"], [x for x in X if x["type"] != "Dividend"]
    kinds = [k for k in kinds if k != "Dividend"]
    rows = "".join(f'<tr data-k="{esc(x["type"])}"><td>{when(x)}</td><td>{esc(x["type"])}</td><td class="wrap"><b>{esc(x["title"])}</b>{T(x["why"]) if x.get("note") else plain(x["why"])}</td><td class="wrap">{esc(x["assets"])}</td><td>{rp.dots(x["level"])}</td></tr>' for x in X)
    return out + filters("catl", kinds, "Type of event") + '<div class="scroll"><table class="cat" id="catl"><thead><tr><th>When</th><th class="l">Type</th><th class="l">Event and why it matters</th><th class="l">Most affected</th><th class="l">Weight</th></tr></thead><tbody>' + rows + "</tbody></table></div>" + (more("Dividend dates of large companies", rp.table(["Company", "Trades without its dividend from"], [[esc(x["title"].replace(" trades without its dividend", "")), when(x)] for x in pay], (0, 1))) if pay else "") + note("Times are WIB. Results and dividends: Yahoo, and dates can move. Token releases, product events and rules come from the sources in the notes. An event without a confirmed date says so.")


# ------------------------------------------------------------------ portfolio: allocation
def allocation(L: Row, R: Row, C: Row) -> str:
    z = L.get("allocation")
    if not z:
        return gone(R, "The allocation study", "chapter engines")
    X, bench = z["rows"], next(x for x in z["rows"] if x["name"] == z["benchmark"])
    good, gp = [x["name"] for x in X if x["supported"]], z["groups"]
    share = lambda w: {g: sum(v for k, v in w.items() if gp[k] == g) for g in dict.fromkeys(gp[k] for k in z["assets"])}  # noqa: E731
    rs = share(bench["risk"])
    best = max(X, key=lambda x: x["sharpe"])
    out = lead(f"{'No mix' if not good else esc(', '.join(good))} beat{'' if not good else 's'} 60/40 with enough certainty.", f"In a 60/40 portfolio, stocks are 60% of the money and {p(rs['Stocks'])} of the risk. {esc(best['name'])} has the best record, but the difference could be luck.")
    out += evidence(f"Eight mixes of {len(z['assets'])} funds since {day(z['from'])}, after costs, to {day(z['to'])}.",
                    f"{esc(best['name'])}: Sharpe {rp.n(best['sharpe'], 2)} against {rp.n(bench['sharpe'], 2)} for 60/40. Likely range of the difference: {rp.n(best['gap2'][1], 2)} to {rp.n(best['gap2'][2], 2)}.",
                    "Spreading risk made falls smaller. It relied on a long bull market in bonds, which ended in 2022.",
                    "Compare any mix by its risk, not only its weights. These are research examples. None is a recommendation for your money, and none was approved by the risk engine.",
                    [("Regime now", esc(str(z["regime"]))), ("Sample", f"{bench['n']:,} days"), ("Confidence", "low on differences, high on risk shares")])
    bar = lambda w, cash: stack([(g, v, GROUP[g]) for g, v in share(w).items()] + ([("Cash", cash, GROUP["Cash"])] if cash > .004 else []))  # noqa: E731
    rows = [[f"<b>{esc(x['name'])}</b><br><span class='n'>{esc(x['style'])}</span>", bar(x["weights"], x["cash"]), bar(x["risk"], 0) if x["risk"] else "All in cash", bar(x["risk_stress"], 0) if x["risk_stress"] else "All in cash", p(x["vol_now"], 1), p(x["vol_stress"], 1)] for x in X]
    out += grp("Money and risk are not the same") + keys([(g, GROUP[g]) for g in dict.fromkeys(gp[k] for k in z["assets"])] + [("Cash", GROUP["Cash"])]) + '<div class="rp scroll"><style>.alo td:nth-child(n+2):nth-child(-n+4){min-width:150px}</style><div class="alo">' + rp.table(["Mix", "Weights today", "Share of risk, past year", "Share of risk, worst weeks", "Volatility", "In worst weeks"], rows, (0, 1, 2, 3)) + "</div></div>"
    out += note("Strategic mixes keep fixed weights. Risk-based mixes follow volatility. Tactical mixes react to trend. Point at a bar for the numbers.")
    rows = [[f"<b>{esc(x['name'])}</b>", p(x["cagr"], 1), p(x["vol"], 1), rp.n(x["sharpe"], 2), rp.n(x["sharpe2"], 2), "benchmark" if x is bench else ci(x["gap2"]), p(-x["max_dd"]), rp.n(x["turnover"], 1, "x"), rp.n(x["recent"]["sharpe"], 2), "–" if x is bench else brief.tag("OK" if x["supported"] else "CHECK", "Supported" if x["supported"] else "Not supported")] for x in X]
    out += grp("The record, after costs") + '<div class="rp scroll">' + rp.table(["Mix", "Return a year", "Volatility", "Sharpe", "Sharpe, 2x costs", "Difference to 60/40 (95% range)", "Deepest fall", "Turnover", "Sharpe since 2017", "Verdict"], rows, (0, 9)) + "</div>"
    n = z["nav"]
    names = [("60/40", GREY), ("All-weather style", B), ("Trend-filtered risk parity", G), ("Regime switch", A)]
    st = list(z["by_regime"])
    a = chart(C, "alo", "Growth of 1, after costs", [(k, n[k], c) for k, c in names if k in n], 280, "num2", [1])
    b = grp("Average yearly return by regime: assets") + heat([f"{s} ({z['days'][s]:,} days)" for s in st], [(esc(z["assets"][k]), [cell(z["by_regime"][s][k], .3, 0, unit="%") for s in st]) for k in z["assets"]]) + note("The regime is known one day before. It explains the past well and forecasts poorly.")
    out += two(a, b)
    out += grp("Return for each unit of risk, by regime") + heat(st, [(esc(x["name"]), [cell(x["regimes"][s]["mean"] / x["regimes"][s]["vol"] if x["regimes"][s]["vol"] else None, 2, 2, 1) for s in st]) for x in X])
    ks = list(z["assets"])
    out += more("Exact weights today", rp.table(["Mix", *(esc(z["assets"][k]) for k in ks), "Cash"], [[esc(x["name"]), *(p(x["weights"].get(k, 0)) for k in ks), p(x["cash"])] for x in X]))
    ys = sorted({y for x in X for y in x["years"]}, reverse=True)
    return out + more("Year by year", rp.table(["Year", *(esc(x["name"]) for x in X)], [[str(y), *(dp(x["years"].get(y)) for x in X)] for y in ys]))


# ------------------------------------------------------------------ risk: concentration and tail monitor
def concentration(L: Row, R: Row, C: Row) -> str:
    z, t = L.get("concentration"), L.get("tails")
    if not z:
        return gone(R, "The concentration study", "chapter concentration")
    X = sorted(z["rows"], key=lambda x: -x["risk"])
    a, b = X[0], next((x for x in X if x["symbol"] == "BTC-USD"), X[-1])
    hot = [x for x in t or [] if x["rank"] >= .9]
    out = lead(f"{esc(a['name'])} carry {p(a['risk'])} of the risk in the example portfolio.", f"{esc(b['name'])} is {p(b['weight'])} of the money and {p(b['risk'])} of the risk. The {len(X)} holdings behave like about {rp.n(z['bets'])} separate bets.")
    br = R.get("breadth")
    top = max(x["weight"] for x in X) * 1.02
    mx = max(top, max(max(x["risk"], x["stress"]) for x in X)) * 1.02
    rows = "".join(f'<tr><td><b>{esc(x["name"])}</b></td>' + "".join(f'<td class="l" style="min-width:150px"><div class="wkb"><i style="width:{100 * max(x[k], 0) / mx:.0f}%;background:{c}"></i></div>{p(x[k])}</td>' for k, c in (("weight", GREY), ("risk", A), ("stress", HOT))) + "</tr>" for x in X)
    out += '<style>.wkb{display:inline-block;width:110px;vertical-align:middle;margin-right:8px;background:var(--soft);border-radius:0 3px 3px 0}.wkb i{display:block;height:9px;border-radius:0 3px 3px 0}</style>'
    out += grp("Share of money, share of risk") + '<div class="scroll"><table class="dt"><thead><tr><th>Holding</th><th class="l">Money</th><th class="l">Risk, past year</th><th class="l">Risk, worst weeks for stocks</th></tr></thead><tbody>' + rows + "</tbody></table></div>" + note("An example portfolio from the settings, not your holdings. A negative share means that the holding offset losses.")
    left = grp("By asset class") + '<div class="rp scroll">' + rp.table(["Class", "Money", "Risk", "Risk, worst weeks"], [[esc(g["g"]), p(g["weight"]), p(g["risk"]), p(g["stress"])] for g in z["groups"]]) + "</div>"
    if z.get("factors"):
        nm = {"stocks": "US stocks", "yield": "10-year yield", "credit": "Credit spreads", "oil": "Oil", "dollar": "Dollar"}
        left += grp("What moves it") + '<div class="rp scroll">' + rp.table(["Driver", "Sensitivity"], [[esc(nm.get(k, k)), rp.n(v, 2)] for k, v in z["factors"].items()]) + "</div>" + note("Change in the portfolio, in %, when the driver rises by one unit in the stress model, with the others unchanged. Three years of weekly data.")
    right = grp("Tail-risk monitor") + (('<p>' + (f"{len(hot)} of {len(t)} gauges are in their highest tenth: {esc('; '.join(x['name'] for x in hot))}." if hot else f"None of {len(t)} gauges is in its highest tenth.") + "</p>") + '<div class="scroll"><table class="dt"><thead><tr><th>Gauge</th><th>Now</th><th class="l">Rank</th></tr></thead><tbody>' + "".join(f'<tr><td class="wrap" style="text-align:left"><b>{esc(x["name"])}</b><br><span class="n">{esc(x["why"])}</span></td><td>{x["value"]}</td><td class="l nw">{gauge(x["rank"])}</td></tr>' for x in t) + "</tbody></table></div>" if t else gone(R, "The tail monitor", "chapter tails"))
    if br:
        right += grp("Concentration of the S&amp;P 500") + f"<p>The ten largest companies are {p(br['top10_weight'])} of the index. It behaves like {br['effective']:.0f} equal holdings, not {br['members']}.</p>"
    return out + two(left, right)
