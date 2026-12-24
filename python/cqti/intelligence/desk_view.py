"""Research chapters of the dashboard: macro board, breadth, cross-asset, flows, volatility, sectors, earnings, geopolitics,
regimes, simulations, stress, factors, theses, accuracy and attribution.

Numbers come from `desk_build`; this file only arranges and explains them. Text from the analyst is always marked as judgement."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from . import brief
from . import report as rp
from .fmt import esc

Row = dict[str, Any]
A, B, G, INK, MID = "var(--s1)", "var(--s2)", "var(--s3)", "var(--ink)", "var(--mid)"
TONE = {"Bull": "rgba(var(--upbg),.20)", "Bear": "rgba(var(--downbg),.20)", "Sideways": "transparent"}
METHOD = {"normal": "Normal moves", "student": "Fat tails", "historical": "Past moves, rescaled", "block": "Past moves in blocks", "regime": "Same volatility state only"}


# ------------------------------------------------------------------ small pieces
def ok(x: Any) -> bool:
    return x is not None and not isinstance(x, str) and math.isfinite(x)


def p(x: Any, d: int = 0) -> str:
    return rp.n(100 * x, d, "%") if ok(x) else rp.NA


def dp(x: Any, d: int = 1, unit: str = "%") -> str:
    return rp.delta(100 * x, d, unit) if ok(x) else rp.NA


def usd(x: Any, sign: bool = False) -> str:
    """Dollars in billions or millions."""
    if not ok(x):
        return rp.NA
    v, u, d = (x / 1e12, " tn", 2) if abs(x) >= 1e12 else (x / 1e9, " bn", 1) if abs(x) >= 1e9 else (x / 1e6, " mn", 0)
    s = rp.n(abs(v), d, u)
    return (f'<span class="{"up" if x > 0 else "down"}">{"+" if x > 0 else "−"}{s}</span>' if sign else ("−" if x < 0 else "") + s)


def shade(v: Any, top: float) -> str:
    return "background:var(--soft)" if not ok(v) else f"background:rgba(var(--{'upbg' if v >= 0 else 'downbg'}),{min(abs(v) / top, 1) * .55:.2f})"


def cell(v: Any, top: float, d: int = 1, mult: float = 100, unit: str = "", tip: str = "") -> str:
    t = f' tabindex="0" data-tip="{esc(tip)}"' if tip else ""
    return f'<td><span style="{shade(v, top)}"{t}>{rp.n(v * mult, d, unit) if ok(v) else "n/a"}</span></td>'


def heat(head: list[str], rows: list[tuple[str, list[str]]], cls: str = "slim") -> str:
    return (f'<div class="scroll"><table class="heat {cls}"><thead><tr><th></th>' + "".join(f'<th class="c">{h}</th>' for h in head) + "</tr></thead><tbody>"
            + "".join(f"<tr><td>{a}</td>{''.join(c)}</tr>" for a, c in rows) + "</tbody></table></div>")


def gauge(x: Any, hot: tuple[float, float] = (.1, .9)) -> str:
    """Percentile on a 0 to 100 track. The marked ends are the extreme tenths."""
    if not ok(x):
        return rp.NA
    c = " x" if x <= hot[0] or x >= hot[1] else ""
    return f'<span class="gg{c}" role="img" aria-label="Percentile {100 * x:.0f}"><u style="left:{100 * x:.0f}%"></u></span> <span class="gn">{100 * x:.0f}</span>'


def lead(text: str, sub: str = "") -> str:
    return f'<div class="take"><p class="lead">{text}</p>{f"<p>{sub}</p>" if sub else ""}</div>'


def note(text: str) -> str:
    return f'<p class="mut">{text}</p>'


def tile(items: list[tuple[str, str, str]]) -> str:
    return '<div class="kpis tiles">' + "".join(f"<div><span>{a}</span><b>{b}</b><em>{c}</em></div>" for a, b, c in items) + "</div>"


def two(a: str, b: str) -> str:
    return f'<div class="two"><div>{a}</div><div>{b}</div></div>'


def more(title: str, body: str) -> str:
    return f"<details><summary>{title}</summary><div class='rp scroll'>{body}</div></details>"


def grp(t: str) -> str:
    return f'<h3 class="grp">{t}</h3>'


def gone(R: Row | None, what: str, key: str = "") -> str:
    why = ((R or {}).get("errors") or {}).get(key, "")
    return f'<p class="mut">{esc(what)} is missing today{f" ({esc(why)})" if why else ""}. Nothing is estimated in its place.</p>'


def chart(C: Row, key: str, title: str, series: list[tuple[str, pd.Series, str]], h: int = 220, fmt: str = "num", refs: list[float] | None = None, src: str = "", zero: bool = False) -> str:
    """An interactive line chart. The data go into the page payload and the script draws it when its chapter opens."""
    d = pd.concat([s.dropna() for _, s, _ in series], axis=1, keys=range(len(series))).sort_index()
    d.index = pd.DatetimeIndex(d.index).tz_localize(None)
    d = d[~d.index.duplicated(keep="last")].ffill(limit=5)   # series with different calendars share one axis
    if len(d) > 540:                                       # every other day is enough for this width; the latest day stays
        d = d.iloc[::-2].iloc[::-1]
    C[key] = {"dates": [f"{t:%Y-%m-%d}" for t in d.index], "h": h, "fmt": fmt, "refs": [{"v": x} for x in refs or []], "label": title, "zero": zero,
              "series": [{"name": n, "color": c, "y": [None if not math.isfinite(v) else float(f"{v:.5g}") for v in d[i].to_numpy(float)]} for i, (n, _, c) in enumerate(series)]}
    legend = "" if len(series) < 2 else '<div class="key">' + "".join(f'<span><i style="border-color:{c}"></i>{esc(n)}</span>' for n, _, c in series) + "</div>"
    return f'<div class="cbox"><div class="chead"><h3>{esc(title)}</h3>{legend}</div><div class="ch auto" data-c="{key}"></div>{note(src) if src else ""}</div>'


def axis(lo: float, hi: float, k: int = 4) -> list[float]:
    st = rp._step(hi - lo, k)
    return [i * st for i in range(math.ceil(lo / st - 1e-9), math.floor(hi / st + 1e-9) + 1)]


# ------------------------------------------------------------------ 1. brief: pulse, changes, nine questions
def pulse(R: Row, m: Row) -> str:
    """Six readings with a five-step meter. Each opens its chapter."""
    out = []

    def add(go: str, name: str, word: str, level: float, text: str) -> None:
        k = max(0, min(4, round(level * 4)))
        meter = "".join(f'<s class="{"on" if x == k else ""}"></s>' for x in range(5))
        out.append(f'<a class="pu" href="#{go}"><span>{name}</span><b>{esc(word)}</b><i class="m5" aria-hidden="true">{meter}</i><em>{text}</em></a>')
    if b := R.get("breadth"):
        add("breadth", "Participation", b["verdict"], b["score"] / 6, f"{p(b['above'][200])} of stocks above their 200-day average")
    if a := R.get("appetite"):
        add("flows", "Institutional money", a["word"], (a["net"] + 6) / 12, f"net {rp.sgn(a['net'], 0, '')} of 6 votes")
    if v := R.get("volatility"):
        r = next((x["rank"] for x in v["indices"] if x["symbol"] == "^VIX"), .5)
        add("volatility", "Calm", "Calm" if r < .35 else "Normal" if r < .7 else "Stressed", 1 - r, f"VIX {rp.n(v['vix'])}, {v['state'].lower()} realized volatility")
    if g := (R.get("regimes") or {}).get("^GSPC"):
        add("regimes", "Stock regime", g["rules"]["trend"], {"Bull": 1, "Sideways": .5}.get(g["rules"]["trend"], 0), f"{g['hmm_label'].lower()} state, {p(max(g['hmm'].values()))} likely")
    if q := (R.get("regimes") or {}).get("liquidity"):
        add("economy", "US liquidity", q["label"], .75 if q["change"] > 0 else .25, f"{rp.sgn(1000 * q['change'], 0, ' bn')} US$ in 13 weeks")
    if e := R.get("earnings"):
        if e["breadth"] is not None:
            add("earnings", "Profit estimates", "Rising" if e["breadth"] > .1 else "Falling" if e["breadth"] < -.1 else "Flat", (e["breadth"] + 1) / 2, f"{e['up']} raised, {e['down']} cut in 30 days")
    return f'<div class="pulse">{"".join(out)}</div>' + note("Left is weak or risk-averse, right is strong or risk-seeking. Choose one to see the evidence. These describe today. They are not signals.") if out else ""


def changed(R: Row) -> str:
    c = R.get("changes")
    if not c or not c["rows"]:
        return '<p class="mut">No new market close since the last saved dashboard.</p>'
    rows = "".join(f'<li><b>{esc(x["name"])}</b><span>{rp.n(x["old"], x["dec"])} to {rp.n(x["new"], x["dec"])}</span><em>{rp.delta(x["change"], 0 if x["unit"] == "bp" else 1, " bp" if x["unit"] == "bp" else "%" if x["unit"] == "%" else "", x["unit"] == "%")}</em></li>' for x in c["rows"])
    st = "" if c["stance"][0] == c["stance"][1] else f'<p>Risk stance moved from {esc(c["stance"][0].lower())} to <b>{esc(c["stance"][1].lower())}</b>.</p>'
    return f'{st}<ul class="rows tight">{rows}</ul>'


def questions(N: Row, T: Any) -> str:
    Q = N.get("questions") or []
    return "" if not Q else grp("Nine questions, short answers") + '<ol class="nine">' + "".join(
        f'<li><h3>{esc(x["q"])}</h3><p>{T(x["a"])}</p><a href="#{x["go"]}">{esc(x.get("link") or "See the evidence")}</a></li>' for x in Q) + "</ol>"


# ------------------------------------------------------------------ 2. macro
def sahm(u: pd.Series) -> float | None:
    """Rise of the three-month average unemployment rate from its low of the previous 12 months, in points."""
    a = u.dropna().rolling(3).mean()
    return float(a.iloc[-1] - a.iloc[-13:-1].min()) if len(a.dropna()) >= 13 else None


def curve_recession(spread: float) -> float:
    """New York Fed style probit: chance of a US recession 12 months ahead from the 10-year minus 3-month gap (percentage points)."""
    from scipy.stats import norm
    return float(norm.cdf(-.5333 - .6330 * spread))


def macro_board(R: Row, m: Row, N: Row, T: Any, C: Row) -> str:
    F, S, out = m["macro"]["facts"], m["macro"]["series"], ""
    K = N.get("countries") or []
    if K:
        heads = ["Economy", "Policy rate", "Inflation", "Core inflation", "Growth", "Unemployment", "Business survey", "Our reading"]
        out += grp("Five economies on one page") + '<div class="rp scroll">' + rp.table(heads, [[f"<b>{esc(x['name'])}</b>", *(T(x.get(k) or "n/a") for k in ("rate", "inflation", "core", "growth", "jobs", "survey", "read"))] for x in K], (0, 1, 2, 3, 4, 5, 6, 7)) + "</div>"
    if N.get("banks"):
        out += grp("Central banks") + '<div class="rp scroll">' + rp.table(["Bank", "Last decision", "What it signals", "Next meeting", "Balance sheet", "Direction"], [[f"<b>{esc(x['name'])}</b>", *(T(x.get(k) or "n/a") for k in ("last", "guidance", "next", "assets", "stance"))] for x in N["banks"]], (0, 1, 2, 3, 4, 5)) + "</div>"
        if N.get("divergence"):
            out += f"<p>{T(N['divergence'])}</p>"
    rec = []
    if "y10" in F and "y3m" in F:
        g = F["y10"] - F["y3m"]
        rec.append(("Recession chance in 12 months", p(curve_recession(g)), f"from a {rp.n(g, 2)}-point gap, 10-year minus 3-month"))
    if "UNRATE" in S and (x := sahm(S["UNRATE"])) is not None:
        rec.append(("Sahm rule", rp.n(x, 2) + " points", "0.50 or more has marked recessions"))
    if "hy_spread" in F:
        rec.append(("High-yield spread", rp.n(F["hy_spread"], 2, "%"), f"{rp.sgn(100 * F.get('hy_spread_chg91', 0), 0, ' bp')} in three months"))
    if "nfci" in F:
        rec.append(("Financial conditions", rp.n(F["nfci"], 2), "below zero is looser than average"))
    if m["results"]:
        s = [r for r in m["results"] if r["surprise"] is not None]
        hi = sum(r["surprise"] > 0 for r in s)
        rec.append(("US surprises this week", f"{hi} of {len(s)}", "releases above consensus"))
    if rec:
        out += grp("Recession and credit watch") + tile(rec) + note("The recession chance is the published New York Fed type of model, applied here to one input: the yield curve. It ignores everything else and gave false alarms in 2022 to 2024.")
    raw, real = R["raw"], []
    g = lambda k: raw.get(f"fred {k}")  # noqa: E731
    if (x := g("INDPRO")) is not None and len(x) > 12:
        real.append(("Industrial production", dp(x.iloc[-1] / x.iloc[-13] - 1), f"on the year, {x.index[-1]:%B}"))
    if (x := g("HOUST")) is not None and len(x) > 12:
        real.append(("Housing starts", rp.n(x.iloc[-1] / 1000, 2, " mn"), f"yearly rate, {rp.sgn(100 * (x.iloc[-1] / x.iloc[-13] - 1), 0)} on the year"))
    if (x := g("GFDEGDQ188S")) is not None:
        real.append(("Federal debt", rp.n(x.iloc[-1], 0, "%"), f"of GDP, quarter from {x.index[-1]:%B %Y}"))
    if (x := g("MTSDS133FMS")) is not None and len(x) > 12:
        real.append(("Federal deficit", usd(-1e6 * x.tail(12).sum()), "last 12 months"))
    if (x := g("T5YIFR")) is not None:
        real.append(("Long-run expected inflation", rp.n(x.iloc[-1], 2, "%"), "for 5 years, starting in 5 years"))
    if (x := g("BAMLC0A0CM")) is not None:
        real.append(("Investment-grade spread", rp.n(x.iloc[-1], 2, "%"), "over Treasuries"))
    if real:
        out += grp("Production, housing and public debt") + tile(real)
    liq = R.get("net_liquidity")
    if liq is not None:
        q = (R.get("regimes") or {}).get("liquidity") or {}
        a = q.get("after") or {}
        words = " ".join(f"{k}: stocks returned {p(x['mean'])} a year over {x['n']} weeks." for k, x in a.items())
        out += two(chart(C, "liq", "US net liquidity, US$ trillion", [("Net liquidity", liq.tail(260), A)], 210, "num2", src="Fed assets minus the Treasury account minus reverse repos. Weekly, via FRED."),
                   grp("How liquidity works") + "<p>When the Fed adds reserves, or the Treasury spends its cash, banks and funds hold more money than they need. Some of it moves into riskier assets. The reverse drains them.</p>"
                   + (f"<p>Net liquidity is <b>{esc(q['label'].lower())}</b> over 13 weeks. Since 2006, in the week after each state: {esc(words)} A difference this size can be chance, because market conditions and Fed policy move together.</p>" if a else "")
                   + (f"<p>Bitcoin link: correlation {rp.n(R['btc_liquidity']['r'], 2)} with four-week changes, over {R['btc_liquidity']['n']} periods. Values inside ±{rp.n(R['btc_liquidity']['band'], 2)} cannot be told from zero.</p>" if R.get("btc_liquidity") else ""))
    if R.get("countries"):
        out += grp("How country markets moved, in US dollars") + heat(["1 week", "1 month", "3 months", "This year"], [(esc(x["name"]), [cell(x["w1"], .04, 1, unit="%"), cell(x["m1"], .08, 1, unit="%"), cell(x["m3"], .15, 1, unit="%"), cell(x["ytd"], .3, 1, unit="%")]) for x in R["countries"]]) + note("Funds listed in the US, dividends included.")
    return out


# ------------------------------------------------------------------ 3. breadth
def breadth(R: Row, C: Row) -> str:
    b = R.get("breadth")
    if not b:
        return gone(R, "Market breadth", "chapter breadth")
    s, c, names = b["series"], b["contrib"], R["names"]
    w, mo = c["week"], c["month"]
    out = lead(f"{b['verdict']} participation: {b['score']} of 6 checks are positive.", " ".join(b["divergences"]) or "Price and breadth tell the same story. We see no divergence.")
    out += tile([("Rose and fell on the day", f"{b['up']} / {b['down']}", f"{p(b['up_volume'])} of dollar volume in rising stocks"), ("Above 20-day average", p(b["above"][20]), f"{p(b['above_m'][20])} a month ago"),
                 ("Above 50-day average", p(b["above"][50]), f"{p(b['above_m'][50])} a month ago"), ("Above 200-day average", p(b["above"][200]), f"{p(b['above_m'][200])} a month ago"),
                 ("52-week highs and lows", f"{b['highs']} / {b['lows']}", "on closing prices"), ("Ten largest companies", p(b["top10_weight"]), f"of the index, like {b['effective']:.0f} equal holdings")])
    out += two(chart(C, "brd", "Share of S&P 500 stocks above their average", [("200-day", 100 * s["above"][200], A), ("50-day", 100 * s["above"][50], B)], 230, "pc", [50]),
               chart(C, "adl", "Advance-decline line, two years", [("Rising minus falling stocks, added up", s["ad"], A)], 230, "num0"))
    out += two(chart(C, "eqw", "Equal-weight against normal S&P 500", [("Equal weight / normal, start = 1", s["rel"], A)], 190, "num2", [1], "A falling line means that the largest companies do better than the rest."),
               grp("The six checks") + '<ul class="checks">' + "".join(f'<li class="{"y" if v else "x"}">{esc(t)}</li>' for t, v in b["tests"]) + "</ul>"
               + f"<p>The index gained {p(w['index'], 1)} in a week, and {p(w['top10'] / w['index']) if w['index'] > 0 else 'n/a'} of that came from its ten largest companies. The typical stock moved {dp(w['median'])}. Over a month the index moved {dp(mo['index'])} and the typical stock {dp(mo['median'])}.</p>")
    lab = {"week": "1 week", "month": "1 month", "quarter": "3 months"}
    rows = [(lab[k], [cell(x["index"], .06, 1, unit="%"), cell(x["top10"], .06, 1, unit="%"), cell(x["index"] - x["top10"], .06, 1, unit="%"), f'<td><span style="background:var(--soft)">{p(x["share_up"])}</span></td>', cell(x["median"], .06, 1, unit="%"), cell(b["equal_vs_cap"][k], .04, 1, unit="%")]) for k, x in c.items()]
    out += grp("Who moved the index?") + heat(["Index", "From the top 10", "From the other stocks", "Stocks that rose", "Typical stock", "Equal weight minus normal"], rows)
    nm = lambda x: "".join(f"<li><b>{esc(names.get(t, t))}</b><em>{dp(v, 2)}</em></li>" for t, v in x.items())  # noqa: E731
    out += '<div class="three" style="margin-top:18px"><div>' + grp("Helped most this week, points") + f'<ul class="rows tight k2">{nm(w["best"])}</ul></div><div>' + grp("Hurt most this week, points") + f'<ul class="rows tight k2">{nm(w["worst"])}</ul></div><div>' + grp("Sector participation")
    out += '<ul class="bars sm">' + "".join(f'<li><span>{esc(k)}</span><div><i style="width:{100 * x["above50"]:.0f}%;background:var(--s1)"></i></div><b>{p(x["above50"])}</b></li>' for k, x in sorted(b["sectors"].items(), key=lambda t: -t[1]["above50"])) + "</ul>" + note("Share of stocks above their 50-day average.") + "</div></div>"
    return out + note(f"{b['members']} current S&P 500 members, closes of {b['date']}. Past values use today's members, so history looks slightly better than it was.")


# ------------------------------------------------------------------ 4. cross-asset
def relations(R: Row, m: Row, C: Row) -> str:
    X = R.get("relations")
    if not X:
        return gone(R, "Cross-asset correlation", "chapter relations")
    good = [x for x in X if "r30" in x]
    brk = [x for x in good if x["break"]]
    odd = [x for x in good if x["odd"]]
    out = lead(f"{len(brk)} of {len(good)} relationships have changed." if brk else "The main relationships look the same as over the past year.",
               (" ".join(f"{esc(x['name'])}: {rp.n(x['r30'], 2)} over 30 days, against {rp.n(x['r252'], 2)} over a year." for x in brk) + " " if brk else "")
               + (f"Unusual sign: {esc(', '.join(x['name'] for x in odd))}." if odd else "No pair moves against its usual direction."))
    sg = {1: "together", -1: "opposite", 0: "varies"}
    rows = [(esc(x["name"]), [cell(x["r30"], 1, 2, 1), cell(x["r90"], 1, 2, 1), cell(x["r252"], 1, 2, 1), f'<td class="nw">{gauge(x["rank"])}</td>', f"<td>{sg[x['sign']]}</td>", f"<td>{brief.tag('CHECK', 'Changed') if x['break'] else 'Stable'}</td>"]) for x in good]
    out += heat(["30 days", "90 days", "1 year", "30-day rank, 5 years", "Usual direction", "State"], rows)
    out += "".join(note(f"{esc(x['name'])}: not shown, {esc(x['missing'])} is missing.") for x in X if "missing" in x)
    pick = lambda *n: [(x["name"], x["series"], c) for q, c in zip(n, (A, B)) for x in good if x["name"] == q]  # noqa: E731
    for k, t, ns in (("rel1", "Stocks against yields and real yields, 90-day correlation", ("Stocks and Treasury yields", "Nasdaq 100 and real yields")), ("rel2", "Bitcoin, 90-day correlation", ("Bitcoin and Nasdaq 100", "Gold and Bitcoin"))):
        s = pick(*ns)
        out += ('<div class="two">' if k == "rel1" else "") + (chart(C, k, t, s, 220, "num2", [0]) if s else "<div></div>") + ("</div>" if k == "rel2" else "")
    return out + note("Correlation of daily changes on shared trading days, from −1 to 1. Green means they move together, red means opposite. It shows what moves together, not what causes what. "
                      "Bitcoin also trades at weekends, and those moves are counted in Monday's change. “Changed” means that the 30-day value is more than " + rp.n(R["cfg"]["correlations"]["break_gap"], 2) + " away from the one-year value.")


# ------------------------------------------------------------------ 5. flows and positioning
def flow_view(R: Row, N: Row, T: Any, C: Row) -> str:
    F, P, a = R.get("flows") or [], R.get("positioning") or [], R.get("appetite")
    out = ""
    if a:
        out += lead(f"{a['word']}: net {rp.sgn(a['net'], 0, '')} of {len(a['votes'])} votes.", T(N["flows"]) if N.get("flows") else "")
        out += '<ul class="votes">' + "".join(f'<li class="{"y" if v > 0 else "x" if v < 0 else ""}"><b>{"▲" if v > 0 else "▼" if v < 0 else "–"}</b><span>{esc(n)}</span><em>{dp(x)}</em></li>' for n, x, v in a["votes"]) + "</ul>" + note("An arrow up means money moves toward risk. Buying Treasuries counts as away from risk.")
    if F:
        out += grp("Fund flows: measured") + '<div class="scroll"><table class="dt"><thead><tr><th>Fund</th><th class="l">Holds</th><th>Assets</th><th>1 week</th><th>4 weeks</th><th>3 months</th><th>4 weeks, % of assets</th><th class="l">Rank, 3 years</th></tr></thead><tbody>' + "".join(
            f'<tr><td><b>{x["symbol"]}</b></td><td class="l">{esc(x["name"])}</td><td>{usd(x["assets"])}</td><td>{usd(x["w1"], True)}</td><td>{usd(x["m1"], True)}</td><td>{usd(x["m3"], True)}</td><td>{dp(x["m1_pct"])}</td><td class="l nw">{gauge(x["rank"])}</td></tr>' for x in F) + "</tbody></table></div>"
        out += note(f"New or cancelled fund shares times value per share, from State Street's daily files to {max(x['date'] for x in F)}. One fund family only, so this is a sample of the market. A large one-day block can be a tax trade by a dealer and not an investor's view.")
    if P:
        out += grp("Futures positions: reported") + '<div class="scroll"><table class="dt"><thead><tr><th>Market</th><th>Net, % of open interest</th><th>1 week</th><th>4 weeks</th><th class="l">Rank</th><th class="l">Crowding</th><th class="l">What it means</th></tr></thead><tbody>' + "".join(
            f'<tr><td><b>{esc(x["name"])}</b></td><td>{rp.n(x["net"], 1, "%")}</td><td>{rp.sgn(x["week"], 1, "")}</td><td>{rp.sgn(x["month"], 1, "")}</td><td class="l nw">{gauge(x["rank"])}</td><td class="l">{brief.tag("CHECK", x["crowd"]) if x["crowd"] != "Not extreme" else x["crowd"]}</td>'
            f'<td class="wrap">{"Good news is already bought. Bad news can force selling." if x["crowd"] == "Crowded long" else "Many are short. Good news can force buying." if x["crowd"] == "Crowded short" else "Still short, but less than usual. Few forced buyers are left." if x["crowd"] == "Small short" else "Still long, but less than usual. Few forced sellers are left." if x["crowd"] == "Small long" else "Far from normal for this market, but the net position is small." if x["crowd"].startswith("Unusually") else "No pressure from positions alone."}</td></tr>' for x in P) + "</tbody></table></div>"
        out += note(f"Hedge funds and other speculators, CFTC report of {P[0]['date']}, published three days later. Rank compares with up to {max(x['weeks'] for x in P)} weeks.")
        top = [x for x in P if x["symbol"] in ("^GSPC", "BTC-USD")] or P[:2]
        out += chart(C, "cot", "Net futures position, % of open interest", [(x["name"], x["series"], c) for x, c in zip(top[:2], (A, B))], 200, "num0", [0])
    q, raw = [], R["raw"]
    st = raw.get("stablecoins")
    if st is not None:
        q.append(("Dollar stablecoins", usd(float(st.iloc[-1])), f"{usd(float(st.iloc[-1] - st.iloc[-31]))} change in 30 days"))
    for c in ("BTC", "ETH"):
        f, o = raw.get(f"funding {c}"), raw.get(f"oi {c}")
        if f is not None:
            q.append((f"{c} funding, yearly", rp.n(100 * float(f.tail(21).mean()) * 3 * 365, 1, "%"), "7-day average. Positive: buyers pay sellers"))
        if o is not None and len(o) > 8:
            q.append((f"{c} open futures", usd(float(o.iloc[-1])), f"{rp.sgn(100 * (o.iloc[-1] / o.iloc[-8] - 1), 0)} in 7 days, OKX only"))
    if q:
        out += grp("Crypto: proxies, not ownership") + tile(q)
        if N.get("crypto_flows"):
            out += f"<p>{T(N['crypto_flows'])}</p>"
        if st is not None:
            out += chart(C, "stb", "Dollar stablecoins in circulation, US$ billion", [("Stablecoins", st.tail(730) / 1e9, A)], 180, "num0")
    e = R.get("earnings")
    own = ""
    if e:
        o = e["table"]["heldPercentInstitutions"].dropna()
        own = f"The median institutional stake in the {len(o)} largest companies is {p(float(o.median()))}. "
    return out + grp("What each source can tell you") + '<div class="defs"><p><b>Ownership</b> ' + own + "It comes from quarterly filings, so it is up to four and a half months old.</p><p><b>Flows</b> Fund creations are real money, but we see one fund family only.</p><p><b>Proxies</b> Futures, funding and stablecoins hint at positions. They do not say who holds them.</p></div>" + note("Not available from a free source that we trust: exchange reserves, daily Bitcoin fund flows by issuer as data, and market-wide fund flows.")


# ------------------------------------------------------------------ 6. volatility
def term_chart(t: list[tuple[int, float, float]], w: int = 420, h: int = 200) -> str:
    v = [x for r in t for x in r[1:]]
    lo, hi = min(v) - 1, max(v) + 1
    X = lambda i: 40 + i * (w - 80) / (len(t) - 1)  # noqa: E731
    Y = lambda y: 14 + (hi - y) / (hi - lo) * (h - 44)  # noqa: E731
    g = [f'<line x1="30" x2="{w - 10}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="var(--line)"/><text x="0" y="{Y(k) + 4:.1f}">{k:g}</text>' for k in axis(lo, hi)]
    for j, c in ((2, MID), (1, A)):
        g.append(f'<path fill="none" stroke="{c}" stroke-width="2.5" d="M' + "L".join(f"{X(i):.1f} {Y(r[j]):.1f}" for i, r in enumerate(t)) + '"/>')
        g += [f'<circle cx="{X(i):.1f}" cy="{Y(r[j]):.1f}" r="4" fill="{c}"/>' for i, r in enumerate(t)]
    g += [f'<text x="{X(i):.1f}" y="{Y(r[1]) + 18:.1f}" text-anchor="middle" class="k">{r[1]:.1f}</text><text x="{X(i):.1f}" y="{h - 4}" text-anchor="middle">{n}</text>' for i, (r, n) in enumerate(zip(t, ("9 days", "30 days", "3 months", "6 months")))]
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="VIX by maturity">{"".join(g)}</svg>'


def volatility(R: Row, N: Row, T: Any, C: Row) -> str:
    v = R.get("volatility")
    if not v:
        return gone(R, "Volatility", "chapter volatility")
    normal, gap = v["slope"] < 1, v["premium"]
    out = lead(f"Options price in {'less' if gap < 0 else 'more'} movement than stocks have just shown.",
               f"The VIX is {rp.n(v['vix'])}, and the S&P 500 moved at a {rp.n(v['rv'])}% yearly pace over 21 days. That gap of {rp.sgn(gap, 1, ' points')} ranks at {p(v['premium_rank'])} of the past five years. "
               + ("A negative gap means that traders expect calm to return. If they are wrong, protection was cheap." if gap < 0 else "A positive gap is normal. It is what buyers of protection pay."))
    mv = v["move"]
    out += tile([("Expected move, one day", f"±{rp.n(mv['day'])}%", "S&P 500, about two days in three"), ("Expected move, one week", f"±{rp.n(mv['week'])}%", "from the VIX"), ("Expected move, one month", f"±{rp.n(mv['month'])}%", "from the VIX"),
                 ("Realized volatility", v["state"], "against a month ago"), ("VIX curve", "Normal" if normal else "Inverted", f"30-day / 3-month {rp.n(v['slope'], 2)}. Inverted {p(v['inverted'])} of days since 2006"),
                 ("Implied above later actual", p(v["after"]["over"]), f"of days since {v['after']['from']}, by {rp.n(v['after']['mean'])} points on average")])
    out += two(chart(C, "vix", "Implied against realized volatility, S&P 500", [("VIX", v["series"]["vix"], A), ("Realized, 21 days", v["series"]["rv"], B)], 240, "num0"),
               '<div class="chead"><h3>VIX by maturity</h3><div class="key"><span><i style="border-color:var(--s1)"></i>Now</span><span><i style="border-color:var(--mid)"></i>A month ago</span></div></div><div class="ch">' + term_chart(v["term"]) + "</div>" + note("An upward curve means that the near term looks calmer than the future. Stress turns it downward."))
    out += two(grp("Volatility by market") + '<div class="scroll"><table class="dt"><thead><tr><th>Market</th><th>Level</th><th>1 week</th><th class="l">Rank, 5 years</th></tr></thead><tbody>' + "".join(
        f'<tr><td>{esc(x["name"])}</td><td><b>{rp.n(x["last"])}</b></td><td>{rp.sgn(x["week"], 1, "")}</td><td class="l nw">{gauge(x["rank"])}</td></tr>' for x in v["indices"]) + "".join(
        f'<tr><td>{x["name"]} (Deribit)</td><td><b>{rp.n(x["iv"])}</b></td><td>{rp.sgn(x["week"], 1, "")}</td><td class="l nw">{gauge(x["rank"])}</td></tr>' for x in v["crypto"] if x["iv"] is not None) + "</tbody></table></div>" + note("Crypto ranks use about 900 days. " + " ".join(f"{x['name']} realized volatility is {rp.n(x['rv'], 0)}%." for x in v["crypto"])),
        grp("Option positions") + (_option_table(v) if v["options"] else gone(R, "Option data")))
    return out + (f"<p>{T(N['volatility'])}</p>" if N.get("volatility") else "") + note("Volatility says how far prices may move, not in which direction. Nothing in this chapter is a forecast of up or down.")


def _option_table(v: Row) -> str:
    O = v["options"]
    mid = {s: min(o["expiries"], key=lambda e: abs(e["days"] - 30)) if o["expiries"] else None for s, o in O.items()}
    rows = [("Put / call, open", lambda s, o: rp.n(o["pc_oi"], 2)), ("Put / call, traded", lambda s, o: rp.n(o["pc_volume"], 2)), ("Implied volatility, about 30 days", lambda s, o: p(mid[s] and mid[s]["atm"], 1)), ("Skew: puts minus calls", lambda s, o: rp.n(100 * mid[s]["skew"], 1, " points") if mid[s] else rp.NA),
            ("Expected move, about 30 days", lambda s, o: "±" + p(mid[s]["move"], 1) if mid[s] else rp.NA), ("Most open puts at", lambda s, o: rp.n(o["put_wall"], 0)), ("Most open calls at", lambda s, o: rp.n(o["call_wall"], 0)), ("Dealer gamma per 1% move (estimate)", lambda s, o: usd(o["gamma"]))]
    return ('<div class="scroll"><table class="dt"><thead><tr><th></th>' + "".join(f"<th>{s}</th>" for s in O) + "</tr></thead><tbody>" + "".join(f"<tr><td>{a}</td>{''.join(f'<td>{f(s, o)}</td>' for s, o in O.items())}</tr>" for a, f in rows) + "</tbody></table></div>"
            + note("Expiries up to 60 days, Yahoo. The gamma figure assumes that dealers sold every put and bought every call. Nobody publishes their true position, so treat it as a rough sign only: above zero tends to dampen moves, below zero tends to add to them."))


def labels(points: list[tuple[str, float, float]], every: list[tuple[float, float]], w: float, h: float, must: bool = False) -> dict[str, tuple[float, float, str]]:
    """A free place for each label, clear of every dot and every other label. Without one: left out, or the right side if `must`."""
    put: dict[str, tuple[float, float, str]] = {}
    used: list[tuple[float, float, float, float]] = [(x - 6, y - 6, x + 6, y + 6) for x, y in every]
    for name, x, y in points:
        size, spots = 6.6 * len(name), [(9, 4, "start"), (-9, 4, "end"), (0, -10, "middle"), (0, 19, "middle"), (9, -9, "start"), (9, 17, "start"), (-9, -9, "end"), (-9, 17, "end"), (9, 28, "start"), (9, -21, "start")]
        for dx, dy, a in spots:
            x0 = x + dx - (0 if a == "start" else size if a == "end" else size / 2)
            b = (x0, y + dy - 10, x0 + size, y + dy + 3)
            if b[0] < 0 or b[2] > w or b[1] < 0 or b[3] > h or any(b[0] < u[2] and u[0] < b[2] and b[1] < u[3] and u[1] < b[3] for u in used):
                continue
            put[name] = (x + dx, y + dy, a)
            used.append(b)
            break
        else:
            if must:
                put[name] = (x + 9, y + 4, "start")
    return put


# ------------------------------------------------------------------ 7. sectors
def rotation(rows: list[Row], w: int = 560, h: int = 400) -> str:
    pts = [q for r in rows for q in r["trail"]]
    mx, my = max(abs(q[0]) for q in pts) * 1.12, max(abs(q[1]) for q in pts) * 1.12
    X = lambda v: w / 2 + v / mx * (w / 2 - 14)  # noqa: E731
    Y = lambda v: h / 2 - v / my * (h / 2 - 20)  # noqa: E731
    g = [f'<rect x="{w / 2}" y="0" width="{w / 2}" height="{h / 2}" fill="rgba(var(--upbg),.07)"/><rect x="0" y="{h / 2}" width="{w / 2}" height="{h / 2}" fill="rgba(var(--downbg),.07)"/>',
         f'<line x1="0" x2="{w}" y1="{h / 2}" y2="{h / 2}" stroke="var(--axis)"/><line x1="{w / 2}" x2="{w / 2}" y1="0" y2="{h}" stroke="var(--axis)"/>']
    g += [f'<text x="{x}" y="{y}" text-anchor="{a}" class="k">{t}</text>' for x, y, a, t in ((w - 8, 16, "end", "Leading"), (8, 16, "start", "Improving"), (8, h - 8, "start", "Lagging"), (w - 8, h - 8, "end", "Weakening"))]
    ends = [(esc(r["name"]), X(r["trail"][-1][0]), Y(r["trail"][-1][1])) for r in rows]
    spot = labels(ends, [(x, y) for _, x, y in ends], w, h, must=True)
    for r in rows:
        xy = [(X(a), Y(b)) for a, b in r["trail"]]
        x, y = xy[-1]
        lx, ly, la = spot[esc(r["name"])]
        c = "var(--up)" if r["level"] >= 0 else "var(--down)"
        tip = f"<b>{esc(r['name'])}</b><div><span>1 month against the index</span><span>{100 * r['rs1']:+.1f}%</span></div><div><span>3 months</span><span>{100 * r['rs3']:+.1f}%</span></div>"
        g.append(f'<g tabindex="0" data-tip="{esc(tip)}"><path d="M{"L".join(f"{a:.1f} {b:.1f}" for a, b in xy)}" fill="none" stroke="{c}" stroke-width="1.5" opacity=".45"/><circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{c}" stroke="var(--surf)" stroke-width="2"/>'
                 f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{la}" class="k">{esc(r["name"])}</text></g>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Sector rotation">{"".join(g)}</svg>'


def sectors(R: Row, N: Row, T: Any) -> str:
    s = R.get("sectors")
    if not s or not s["rows"]:
        return gone(R, "Sector data", "chapter sectors")
    X, P = s["rows"], s["pairs"]
    by = {k: [r["name"] for r in X if r["phase"] == k] for k in ("Leading", "Improving", "Weakening", "Lagging")}
    cy, gr = P["Cyclical minus defensive"], P["Growth minus value"]
    out = lead(f"Leading: {esc(', '.join(by['Leading']) or 'none')}. Lagging: {esc(', '.join(by['Lagging']) or 'none')}.",
               f"Cyclical sectors moved {dp(cy['m1'])} against defensive ones in a month, and {dp(cy['m3'])} in three. Growth moved {dp(gr['m1'])} against value in a month. " + (T(N["sectors"]) if N.get("sectors") else ""))
    out += '<div class="two wide"><div><div class="chead"><h3>Sector rotation against the S&amp;P 500</h3></div><div class="ch">' + rotation(X) + "</div>" + note("Right: stronger than its own three-month average against the index. Up: gaining strength over ten days. The tail shows the last three weeks. Rotation describes the past and does not predict the next step.") + "</div><div>"
    out += grp("Style balance") + heat(["1 week", "1 month", "3 months"], [(esc(k), [cell(x[q], .06, 1, unit="%") for q in ("w1", "m1", "m3")]) for k, x in P.items()]) + grp("Cheap and expensive") + _pe_bars(X, s["market_pe"]) + "</div></div>"
    out += grp("Every sector, every measure") + heat(["1 week", "1 month", "3 months", "This year", "1 month against index", "Stocks above 50-day", "Fund flow, 4 weeks", "Flow rank", "Sales growth", "Profit growth", "Operating margin", "Price / next profit", "Phase"], [
        (f"<b>{esc(r['name'])}</b>", [cell(r["w1"], .06, 1), cell(r["m1"], .1, 1), cell(r["m3"], .2, 1), cell(r["ytd"], .4, 1), cell(r["rs1"], .08, 1), cell(None if r["breadth"] is None else r["breadth"] - .5, .5, 0, tip="") if r["breadth"] is None else f'<td><span style="{shade(r["breadth"] - .5, .5)}">{100 * r["breadth"]:.0f}</span></td>', cell(r["flow"], .08, 1),
                                     f'<td><span style="background:var(--soft)">{100 * r["flow_rank"]:.0f}</span></td>' if ok(r["flow_rank"]) else "<td>n/a</td>", *(f'<td>{rp.n(100 * r[k], 0) if ok(r.get(k)) else "n/a"}</td>' for k in ("growth", "eps_growth", "margin")), f"<td>{rp.n(r.get('pe'))}</td>", f"<td>{r['phase']}</td>"]) for r in X])
    return out + note("All figures in percent, except price / next profit. Growth and margins are the median company, latest report, Yahoo. The price ratio adds up all companies with a positive forecast. A low ratio can mean a bargain or a profit peak, as with chip makers today. Flows cover the State Street sector funds only.")


def _pe_bars(X: list[Row], mk: float | None) -> str:
    d = sorted((r for r in X if ok(r.get("pe"))), key=lambda r: r["pe"])
    if not d:
        return '<p class="mut">No valuation data today.</p>'
    top = max(r["pe"] for r in d) * 1.05
    return ('<ul class="bars sm">' + "".join(f'<li><span>{esc(r["name"])}</span><div class="ref"><i style="width:{100 * r["pe"] / top:.0f}%;background:var(--s1)"></i>{f"<u style=left:{100 * mk / top:.1f}%></u>" if mk else ""}</div><b>{rp.n(r["pe"])}</b></li>' for r in d) + "</ul>"
            + note(f"Price divided by expected profit for the next year. The line marks the whole index at {rp.n(mk)}." if mk else ""))


# ------------------------------------------------------------------ 8. earnings
def scatter(t: pd.DataFrame, w: int = 560, h: int = 330) -> str:
    d = t[(t["forwardPE"] > 0) & t["revenueGrowth"].notna() & t["operatingMargins"].notna()].copy()
    d["x"], d["y"] = d["forwardPE"].clip(upper=60), (100 * d["revenueGrowth"]).clip(-20, 100)
    x1, y0, y1 = d["x"].max() * 1.06, min(d["y"].min(), 0) - 4, d["y"].max() * 1.08
    X = lambda v: 34 + v / x1 * (w - 46)  # noqa: E731
    Y = lambda v: 10 + (y1 - v) / (y1 - y0) * (h - 44)  # noqa: E731
    g = [f'<line x1="34" x2="{w - 12}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="var(--line)"/><text x="28" y="{Y(k) + 4:.1f}" text-anchor="end">{k:g}</text>' for k in axis(y0, y1, 5)]
    g += [f'<text x="{X(k):.1f}" y="{h - 18}" text-anchor="middle">{k:g}</text>' for k in axis(0, x1, 6)]
    g.append(f'<text x="{w - 12}" y="{h - 3}" text-anchor="end">Price / next year\'s expected profit →</text><text x="34" y="{h - 3}">↑ Sales growth, %</text>')
    at = {s: (X(r["x"]), Y(r["y"])) for s, r in d.iterrows()}
    spot = labels([(s, *at[s]) for s in d["marketCap"].nlargest(12).index], list(at.values()), w, h - 30)
    for s, r in d.iterrows():
        x, y, c = X(r["x"]), Y(r["y"]), "var(--s1)" if r["operatingMargins"] >= .25 else "var(--mid)" if r["operatingMargins"] >= .12 else "var(--hot)"
        tip = f"<b>{esc(r['name'])}</b><div><span>Price / profit</span><span>{r['forwardPE']:.1f}</span></div><div><span>Sales growth</span><span>{100 * r['revenueGrowth']:.0f}%</span></div><div><span>Operating margin</span><span>{100 * r['operatingMargins']:.0f}%</span></div>"
        g.append(f'<g tabindex="0" data-tip="{esc(tip)}"><circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{c}" stroke="var(--surf)" stroke-width="1.5"/>' + (f'<text x="{spot[s][0]:.1f}" y="{spot[s][1]:.1f}" text-anchor="{spot[s][2]}" class="k">{s}</text>' if s in spot else "") + "</g>")
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Growth and price of large companies">{"".join(g)}</svg>'


def earnings(R: Row, N: Row, T: Any) -> str:
    e = R.get("earnings")
    if not e:
        return gone(R, "Analyst estimates", "chapter earnings")
    t = e["table"]
    word = "rising" if (e["breadth"] or 0) > .1 else "falling" if (e["breadth"] or 0) < -.1 else "steady"
    sec = sorted(e["sector"].items(), key=lambda x: -(x[1][0] - x[1][1]) / sum(x[1]))
    out = lead(f"Profit estimates are {word}: {e['up']} raised and {e['down']} cut in 30 days.", (T(N["earnings"]) if N.get("earnings") else ""))
    out += tile([("Revision breadth", rp.sgn(100 * e["breadth"], 0) if e["breadth"] is not None else rp.NA, "raised minus cut, as a share of all changes"), ("Beat the last estimate", p(e["beat"]), f"of {e['with_surprise']} companies"), ("Typical surprise", dp(e["surprise"]), "profit per share, last quarter"),
                 ("This year's estimate", dp(e["median90"]), "typical change in 90 days")])
    out += '<div class="two wide"><div><div class="chead"><h3>Quality is not the same as value</h3><div class="key">' + "".join(f'<span><i class="box" style="background:{c}"></i>{n}</span>' for c, n in (("var(--s1)", "margin 25% or more"), ("var(--mid)", "12 to 25%"), ("var(--hot)", "below 12%"))) + "</div></div><div class='ch'>" + scatter(t) + "</div>" + note(f"The {e['n']} largest S&P 500 companies. Up is faster growth, left is a lower price, gold is a better margin. Ratios above 60 and growth above 100% are drawn at the edge.") + "</div><div>"
    out += grp("Revisions by sector, 30 days") + '<ul class="bars sm">' + "".join(f'<li><span>{esc(k)}</span><div><i style="width:{100 * u / (u + d):.0f}%;background:var(--s1)"></i></div><b>{u} / {d}</b></li>' for k, (u, d) in sec) + "</ul>" + note("Raised / cut. The bar is the raised share.") + "</div></div>"
    if e["calendar"]:
        out += grp("Next reports") + '<div class="scroll"><table class="dt"><thead><tr><th>Company</th><th class="l">Date, New York</th><th>Expected profit per share</th><th>Value</th></tr></thead><tbody>' + "".join(
            f'<tr><td><b>{esc(x["symbol"])}</b> {esc(x["name"])}</td><td class="l">{pd.Timestamp(x["time"]).tz_convert("America/New_York"):%a %d %b %Y}</td><td>{rp.n(x["eps"], 2)}</td><td>{usd(x["cap"])}</td></tr>' for x in e["calendar"][:14]) + "</tbody></table></div>" + note("Yahoo calendar. Dates can move until the company confirms them.")
    d = t.sort_values("rev30", ascending=False)
    row = lambda s, r: [f"<b>{s}</b> {esc(r['name'])}", p(r["surprise"], 1), dp(r["rev30"]), dp(r["rev90"]), f"{r['up30']:.0f} / {r['down30']:.0f}" if ok(r["up30"]) and ok(r["down30"]) else rp.NA, p(r["next_growth"]), p(r["revenueGrowth"]), p(r["operatingMargins"]), rp.n(r["forwardPE"])]  # noqa: E731
    out += more(f"All {e['n']} companies", rp.table(["Company", "Last surprise", "Estimate, 30 days", "Estimate, 90 days", "Raised / cut", "Expected growth, next year", "Sales growth", "Operating margin", "Price / next profit"], [row(s, r) for s, r in d.iterrows()]))
    if N.get("corporate"):
        out += grp("Corporate developments") + '<div class="tms">' + "".join(f'<article class="tm"><h3>{esc(x["title"])}</h3><p>{T(x["what"])}</p><dl><dt>Quality</dt><dd>{T(x["quality"])}</dd><dt>Price</dt><dd>{T(x["price"])}</dd><dt>Watch</dt><dd>{T(x["watch"])}</dd></dl></article>' for x in N["corporate"]) + "</div>"
    return out + note("Estimates and reported figures: Yahoo. Insider trades are not shown, because the free data mix purchases with share grants. Buyback amounts need company filings and are not collected.")


# ------------------------------------------------------------------ 9. geopolitics
def geopolitics(N: Row, T: Any) -> str:
    G_ = N.get("geopolitics") or []
    if not G_:
        return '<p class="mut">No geopolitical notes were written for today.</p>'
    out = lead(T(N["geopolitics_lead"])) if N.get("geopolitics_lead") else ""
    lv = {3: ("High", "bad"), 2: ("Medium", "w"), 1: ("Low", "")}
    out += '<div class="tms">' + "".join(
        f'<article class="tm"><div class="chead"><h3>{esc(x["title"])}</h3><span class="tag {lv[x["exposure_level"]][1]}">{lv[x["exposure_level"]][0]} exposure</span></div><dl>' + "".join(f"<dt>{a}</dt><dd>{T(x[k])}</dd>" for a, k in (
            ("What happened", "what"), ("Who is exposed", "exposure"), ("Path to markets", "path"), ("Most affected", "assets"), ("If it calms", "bull"), ("If it worsens", "bear"), ("Probability", "probability"), ("Watch", "watch")) if x.get(k)) + "</dl></article>" for x in G_) + "</div>"
    return out + note("Exposure is our judgement of how much markets would move, not how likely the event is. We give no probability unless a tested method or a traded price supports it. The stress chapter shows what an oil shock would do to prices.")


# ------------------------------------------------------------------ 10. regimes
def ribbon(g: Row, w: int = 1100, h: int = 250) -> str:
    x = g["close"]
    lg = np.log(x.to_numpy(float))
    t0, t1, lo, hi = x.index[0], x.index[-1], lg.min(), lg.max()
    X = lambda t: 4 + (pd.Timestamp(t) - t0) / (t1 - t0) * (w - 70)  # noqa: E731
    Y = lambda v: 8 + (hi - v) / (hi - lo) * (h - 34)  # noqa: E731
    out = [f'<rect x="{X(max(pd.Timestamp(s["from"]), t0)):.1f}" y="4" width="{max(X(s["to"]) - X(max(pd.Timestamp(s["from"]), t0)), 1):.1f}" height="{h - 26}" fill="{TONE[s["state"]]}"/>' for s in g["spells"] if s["state"] != "Sideways"]
    k = range(0, len(x), 3)
    out.append(f'<path fill="none" stroke="var(--ink)" stroke-width="1.6" d="M' + "L".join(f"{X(x.index[i]):.1f} {Y(lg[i]):.1f}" for i in [*k, len(x) - 1]) + '"/>')
    out += [f'<text x="{X(f"{y}-01-01"):.1f}" y="{h - 5}">{y}</text>' for y in range(t0.year + 1, t1.year + 1)] + [f'<text x="{w - 60}" y="{Y(v) + 4:.1f}">{math.exp(v):,.0f}</text>' for v in (lg[-1],)]
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Price with trend regimes">{"".join(out)}</svg>'


def probs(d: Row, colors: tuple[str, ...] = (A, MID, B)) -> str:
    return '<div class="stack">' + "".join(f'<i style="flex:{max(v, .001):.3f};background:{c}" title="{esc(k)}"></i>' for (k, v), c in zip(d.items(), colors)) + '</div><div class="key">' + "".join(f'<span><i class="box" style="background:{c}"></i>{esc(k)} <b>{p(v)}</b></span>' for (k, v), c in zip(d.items(), colors)) + "</div>"


def regimes(R: Row, m: Row) -> str:
    Z = R.get("regimes")
    if not Z:
        return gone(R, "Regime analysis", "chapter engines")
    s, start = Z["^GSPC"], Z["test_start"][:4]
    good = [t for t in Z["tests"] if t["x2"]["low"] > 0]
    out = lead(f"S&amp;P 500: {s['rules']['trend'].lower()} trend, {s['rules']['vol'].lower()} volatility, {s['hmm_label'].lower()} state.",
               f"{'None' if not good else len(good)} of the {len(Z['tests'])} regime rules improved results since {start} with any certainty. Use regimes to judge risk and position size, not direction.")
    names = {"^GSPC": "S&P 500", "GC=F": "Gold", "BTC-USD": "Bitcoin"}
    out += '<div class="three">' + "".join(
        f'<div class="pan"><div class="ph"><h3>{names[k]}</h3><em>{z["date"]}</em></div><p class="big">{z["rules"]["trend"]}</p><p>{z["rules"]["vol"]} volatility. {"The models agree." if z["hmm_label"] == z["gmm_label"] else "The two models disagree, so confidence is low."}</p>'
        f'<h4>Markov model{"" if z["confident"] else " (uncertain)"}</h4>{probs(z["hmm"])}<h4>Mixture model</h4>{probs(z["gmm"])}</div>' for k in names if (z := Z.get(k))) + "</div>"
    out += grp("S&P 500 and its trend regime since 2018") + '<div class="key"><span><i class="box" style="background:rgba(var(--upbg),.35)"></i>Bull</span><span><i class="box" style="background:rgba(var(--downbg),.35)"></i>Bear</span><span><i class="box" style="background:var(--soft)"></i>Sideways</span></div><div class="ch">' + ribbon(s) + "</div>"
    tr, st = s["trend_transitions"], list(s["trend_transitions"].index)
    out += two(grp("How likely is a switch tomorrow?") + heat([f"to {x.lower()}" for x in st], [(f"From {x.lower()}", [f'<td><span style="background:rgba(var(--upbg),{.55 * tr.loc[x, y]:.2f})">{p(tr.loc[x, y], 1)}</span></td>' for y in st]) for x in st])
               + note("Average length: " + ", ".join(f"{k.lower()} {v:.0f} trading days" for k, v in s["trend_durations"].items()) + ". Regimes last, but the end shows only afterwards."), _conditional(Z))
    rows = []
    for t in Z["tests"]:
        a, b = t["x1"], t["x2"]
        rows.append([esc(t["name"]), rp.n(a["hold"], 2), rp.n(a["rule"], 2), rp.n(b["rule"], 2), f"{rp.sgn(b['gap'], 2, '')} ({rp.n(b['low'], 2)} to {rp.n(b['high'], 2)})", f"{p(a['dd_rule'])} / {p(a['dd_hold'])}", p(a["invested"]), str(a["switches"]), brief.tag("PASS", "Helped") if b["low"] > 0 else brief.tag("", "Not shown")])
    out += grp(f"Does acting on regimes help? Tested since {start}") + '<div class="rp scroll">' + rp.table(["Rule on the S&P 500 fund", "Sharpe, always hold", "Sharpe, rule", "Rule, 2x costs", "Difference (95% range)", "Deepest fall, rule / hold", "Invested", "Switches", "Result"], rows) + "</div>"
    return out + note(f"Models were fixed on data to the end of {int(start) - 1} and use only what was known each day. Cash earns nothing here. Four rules were tried, so one good result can be luck. Bull means above a rising 200-day average, bear means below a falling one. "
                      "The mixture model looks at each day alone, so it switches more often than the Markov model.")


def _conditional(Z: Row) -> str:
    c, names = Z["conditional"], {"SPY": "US stocks", "IWM": "Small stocks", "XLK": "Technology", "XLP": "Consumer staples", "IEF": "Treasuries", "GLD": "Gold", "BTC-USD": "Bitcoin"}
    st = ["Bull", "Sideways", "Bear"]
    g = {(r.asset, r.state): r for r in c.itertuples()}
    rows = [(n, [cell(g[a, s].mean, .4 if a != "BTC-USD" else 1, 0, unit="%" + (" *" if abs(g[a, s].t) >= 2 else ""), tip=f"<b>{n}, {s.lower()}</b><div><span>Days</span><span>{g[a, s].n}</span></div><div><span>Volatility</span><span>{100 * g[a, s].vol:.0f}%</span></div><div><span>t-statistic</span><span>{g[a, s].t:.1f}</span></div>") if (a, s) in g else "<td>n/a</td>" for s in st]) for a, n in names.items()]
    return grp("Average yearly return after each S&P 500 regime") + heat(st, rows) + note("History since 2006, or since the fund began. * marks a value that is unlikely to be zero. Before costs, and no forecast.")


# ------------------------------------------------------------------ 11. simulations
def fan_svg(f: dict[str, list[float]], w: int = 560, h: int = 260) -> str:
    q = {k: [0.0, *v] for k, v in f.items()}
    n = len(q["0.5"])
    lo, hi = min(q["0.05"]) * 1.05, max(q["0.95"]) * 1.05
    X = lambda i: 4 + i / (n - 1) * (w - 60)  # noqa: E731
    Y = lambda v: 8 + (hi - v) / (hi - lo) * (h - 34)  # noqa: E731
    L = lambda y: [f"{X(i):.1f} {Y(v):.1f}" for i, v in enumerate(y)]  # noqa: E731
    g = [f'<line x1="4" x2="{w - 56}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="var(--line)"/><text x="{w - 50}" y="{Y(k) + 4:.1f}">{100 * k:+.0f}%</text>' for k in axis(lo, hi, 5)]
    g += [f'<path d="M{"L".join(L(q[a]) + L(q[b])[::-1])}Z" fill="var(--s1)" opacity="{o}"/>' for a, b, o in (("0.05", "0.95", .16), ("0.25", "0.75", .26))]
    g.append(f'<path d="M{"L".join(L(q["0.5"]))}" fill="none" stroke="var(--s1)" stroke-width="2"/>')
    g += [f'<text x="{X(i):.1f}" y="{h - 5}" text-anchor="{a}">{t}</text>' for i, a, t in ((0, "start", "Today"), (21, "middle", "1 month"), (n - 1, "end", "3 months"))]
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Simulated range">{"".join(g)}</svg>'


def whisk(z: Row, top: float) -> str:
    X = lambda v: 50 + 50 * v / top  # noqa: E731
    return (f'<div class="wk" aria-hidden="true"><i style="left:{X(z["p5"]):.1f}%;width:{X(z["p95"]) - X(z["p5"]):.1f}%"></i><b style="left:{X(z["p25"]):.1f}%;width:{X(z["p75"]) - X(z["p25"]):.1f}%"></b><u></u></div>')


def simulations(R: Row) -> str:
    Z, C = R.get("paths"), R["cfg"]["monte_carlo"]
    if not Z:
        return gone(R, "Simulation", "chapter engines")
    use, H = "block", C["horizons"]
    sp = Z["S&P 500"][use]["h"][21]
    hit = {k: float(np.nanmean([z[k]["h"][h]["replay"]["inside"] for z in Z.values() for h in H[:2]])) for k in METHOD}
    best = min(hit, key=lambda k: abs(hit[k] - .9))
    out = lead(f"S&amp;P 500 in a month: nine chances in ten to end between {dp(sp['p5'])} and {dp(sp['p95'])}.",
               f"The chance of a fall of more than 5% is {p(sp['down5'])}. On the way, the average worst dip is {p(-sp['drawdown'], 1)}. These ranges use today's volatility and assume no average gain, because no test supports a drift.")
    out += '<div class="row mcs" role="group" aria-label="Market">' + "".join(f'<button data-m="{i}" aria-pressed="{"true" if not i else "false"}">{esc(n)}</button>' for i, n in enumerate(Z)) + "</div>"
    for i, (n, z) in enumerate(Z.items()):
        top = max(max(abs(z[k]["h"][63][q]) for q in ("p5", "p95")) for k in METHOD) * 1.04
        rows = "".join(f"<tr><td>{METHOD[k]}</td><td class='wide'>{whisk(z[k]['h'][63], top)}</td>" + "".join(f"<td>{v}</td>" for v in (dp(y["p5"]), dp(y["p25"]), dp(y["p75"]), dp(y["p95"]), p(y["down10"]), p(y["up5"]), p(-y["drawdown"], 1), p(-y["es95"], 1), p(y["replay"]["inside"]))) + "</tr>" for k in METHOD for y in [z[k]["h"][63]])
        Y3 = [z[use]["h"][h] for h in H]
        near = "".join(f"<tr><td>{a}</td>" + "".join(f"<td>{f(y)}</td>" for y in Y3) + "</tr>" for a, f in (
            ("Low end (5%)", lambda y: dp(y["p5"])), ("Lower quarter", lambda y: dp(y["p25"])), ("Middle", lambda y: dp(y["p50"])), ("Upper quarter", lambda y: dp(y["p75"])), ("High end (95%)", lambda y: dp(y["p95"])),
            ("Chance of any fall", lambda y: p(1 - y["up"])), ("Chance of falling over 5%", lambda y: p(y["down5"])), ("Chance of rising over 5%", lambda y: p(y["up5"])), ("Worst dip", lambda y: p(-y["drawdown"], 1)), ("Bad case", lambda y: p(-y["es95"], 1)), ("Range held in the past", lambda y: p(y["replay"]["inside"]))))
        out += (f'<div class="mcp" data-m="{i}"{" hidden" if i else ""}><div class="two wide"><div><div class="chead"><h3>{esc(n)}: simulated change from today</h3><div class="key"><span><i class="box" style="background:color-mix(in srgb,var(--s1) 42%,transparent)"></i>middle half</span><span><i class="box" style="background:color-mix(in srgb,var(--s1) 18%,transparent)"></i>9 in 10</span></div></div><div class="ch">{fan_svg(z[use]["fan"])}</div></div>'
                f'<div>{grp("By horizon")}<div class="scroll"><table class="dt"><thead><tr><th></th><th>1 week</th><th>1 month</th><th>3 months</th></tr></thead><tbody>{near}</tbody></table></div>'
                + note("Bad case: average of the worst 1 in 20 outcomes. Worst dip: average deepest fall on the way.") + "</div></div>"
                + grp("Five methods, three months ahead") + f'<div class="scroll"><table class="dt"><thead><tr><th>Method</th><th></th><th>5%</th><th>25%</th><th>75%</th><th>95%</th><th>Below −10%</th><th>Above +5%</th><th>Worst dip</th><th>Bad case</th><th>Held in the past</th></tr></thead><tbody>{rows}</tbody></table></div></div>')
    out += note("“Held in the past” replays each method since 2014 with the data of that time. The 5 to 95% range should hold 90% of the time. Averaged over all markets for one week and one month: " + ", ".join(f"{METHOD[k].lower()} {p(v)}" for k, v in hit.items()) + f". Closest to 90%: {METHOD[best].lower()}.")
    w = C["reference_portfolio"]
    return out + more("What each method assumes", "<ul>" + "".join(f"<li><b>{a}</b>: {b}</li>" for a, b in (
        ("Normal moves", "independent daily moves from a bell curve. Simple, and it understates crashes."), ("Fat tails", f"the same with a Student t distribution with {C['student_df']} degrees of freedom, so large moves are more common."),
        ("Past moves, rescaled", "real past days in random order, scaled to today's volatility."), ("Past moves in blocks", f"the same, drawn in runs of {C['block']} days, so bad days stay together. This is the version in the chart."), ("Same volatility state only", "past days that were as calm or as wild as today. Not scaled."))) + "</ul>"
        + f"<p>{C['paths']:,} paths each, seed {C['seed']}. The example portfolio holds {esc(', '.join(f'{v:.0%} {k}' for k, v in w.items()))}. It is an example, not your holdings and not a recommendation.</p>")


# ------------------------------------------------------------------ 12. stress
def stress(R: Row) -> str:
    Z = R.get("stress")
    if not Z:
        return gone(R, "Stress testing", "chapter engines")
    S, N, sc = Z["est"], R["stress_names"], R["cfg"]["stress"]["scenarios"]
    P, b = Z["port"], Z["bad_weeks"]
    ex = P["Example portfolio"]
    worst = min(ex, key=ex.get)
    unit = {"stocks": "%", "oil": "%", "dollar": "%", "crypto": "%", "yield": " bp", "credit": " bp"}
    nm = {"stocks": "stocks", "oil": "oil", "dollar": "dollar", "crypto": "Bitcoin", "yield": "10-year yield", "credit": "credit spread"}
    out = lead(f"The example portfolio loses most in: {esc(sc[worst]['name'])} ({rp.n(ex[worst], 0, '%')}).",
               f"In the worst tenth of weeks for stocks, average correlation between assets was {rp.n(b['corr_bad'], 2)}, against {rp.n(b['corr_other'], 2)} in other weeks, and volatility was {rp.n(b['vol_bad'] / b['vol_other'], 1)} times as high. {'Spreading money across assets helps less when you need it most.' if b['corr_bad'] > b['corr_other'] else 'In this sample, spreading money still helped in bad weeks.'}")
    cols = [s for s in ("SPY", "^NDX", "IWM", "EEM", "IEF", "TLT", "HYG", "GLD", "UUP", "USO", "BTC-USD", "ETH-USD") if s in N]
    sec = [s for s in ("XLK", "XLC", "XLY", "XLF", "XLI", "XLB", "XLE", "XLV", "XLP", "XLU", "XLRE") if s in N]
    rows = []
    for k, x in sc.items():
        tip = "".join(f"<div><span>{nm[a]}</span><span>{v:+g}{unit[a]}</span></div>" for a, v in x["shocks"].items())
        ports = [f'<td><span style="{shade(P[q][k], 25)};font-weight:650">{rp.n(P[q][k], 0)}</span></td>' for q in P]
        rows.append((f'<span class="sc" tabindex="0" data-tip="{esc("<b>Assumed shock</b>" + tip)}">{esc(x["name"])}</span>', [*ports, *(cell(S[k].get(s), 30, 0, 1) for s in cols)]))
    out += grp("Eleven scenarios: estimated change in percent") + heat([*(q.replace(" portfolio", " port&shy;folio") for q in P), *(esc(N[s]) for s in cols)], rows, "slim first")
    out += note("Bold columns are portfolios. Choose a scenario name to see the assumed shock. Estimates multiply the shock by each asset's usual sensitivity in normal weeks, so a real crisis can be worse.")
    rows = []
    for k, x in sc.items():
        est = sorted(((S[k][s], s) for s in sec if s in S[k]), reverse=True)
        hed = [N[s] for s in ("IEF", "TLT", "GLD", "UUP") if S[k].get(s, -1) > 1.64 * Z["se"][k].get(s, 9) and S[k][s] > .5]
        rows.append([esc(x["name"]), ", ".join(f"{v:+g}".replace("-", "−") + f"{unit[a]} {nm[a]}" for a, v in x["shocks"].items()), ", ".join(f"{esc(N[s])} {rp.n(v, 0)}" for v, s in est[:2]), ", ".join(f"{esc(N[s])} {rp.n(v, 0)}" for v, s in est[-2:][::-1]), esc(", ".join(hed)) or "none that is clear"])
    out += grp("Who holds up, who does not, and what might hedge") + '<div class="rp scroll">' + rp.table(["Scenario", "Assumed shock", "Sectors that hold up best", "Hit hardest", "May offset losses"], rows, (0, 1, 2, 3, 4)) + "</div>"
    ep = [(k, v) for k, v in Z["episodes"].items()]
    rows = [(f"{esc(k)}<em>{R['cfg']['stress']['episodes'][k][0][:7]}</em>", [*(f'<td><span style="{shade(Z["episode_port"][q][k], 25)};font-weight:650">{rp.n(Z["episode_port"][q][k], 0) if ok(Z["episode_port"][q][k]) else "n/a"}</span></td>' for q in P), *(cell(v.get(s), 30, 0, 1) for s in cols)]) for k, v in ep]
    out += grp("What really happened in past shocks, percent") + heat([*(q.replace(" portfolio", " port&shy;folio") for q in P), *(esc(N[s]) for s in cols)], rows, "slim first") + note("Observed price changes between fixed dates, dividends included, for today's weights.")
    f = Z["fits"]
    dr = Z["drivers"]
    lost = [nm[a] for a in dict.fromkeys(a for x in sc.values() for a in x["shocks"]) if a not in dr and a != "crypto"]      # a Bitcoin shock has its own model
    if lost:
        out += note(f"Missing today: {', '.join(lost)}. The scenarios above leave that part of the shock out, so they understate its effect.")
    out += more("Sensitivities behind the estimates", rp.table(["Asset", *(nm[k].capitalize() for k in dr), "Explained", "Weeks"], [[esc(N[s]), *(f"{rp.n(x['b'][k], 2 if unit[k] == '%' else 3)}{' *' if abs(x['t'][k]) >= 2 else ''}" for k in dr), p(x["r2"]), str(x["n"])] for s, x in f.items()]) + "<p>Change in percent for a 1% move, or for 1 basis point in yields and spreads. * marks a clear effect.</p>")
    return out + '<div class="defs"><p><b>Assumption</b> The size of each shock. We chose it, and it is not a forecast.</p><p><b>Estimate</b> How assets would react, from up to five years of weekly data. Credit data cover about three years.</p><p><b>Observation</b> The table of past shocks. Real prices, no model.</p></div>'


# ------------------------------------------------------------------ 13. factors
def factors(R: Row, C: Row) -> str:
    Z = R.get("factors")
    if not Z:
        return gone(R, "Factor data", "chapter factors")
    X = sorted(Z["rows"], key=lambda r: -r["m3"])
    out = lead(f"Strongest style in three months: {X[0]['name'].lower()} ({dp(X[0]['m3'])} against the market). Weakest: {X[-1]['name'].lower()} ({dp(X[-1]['m3'])}).", "A style is a group of stocks with one thing in common, such as a low price or stable profits. Styles take turns, and no test here shows that anyone can time them.")
    out += '<div class="scroll"><table class="dt"><thead><tr><th>Style</th><th>1 week</th><th>1 month</th><th>3 months</th><th>1 year</th><th class="l">1-year result, rank in 5 years</th><th>Below its peak</th><th>Deepest fall</th><th>Yearly swing</th></tr></thead><tbody>' + "".join(
        f'<tr><td><b>{x["name"]}</b> <span class="n">{x["symbol"]}</span></td>' + "".join(f"<td>{dp(x[k])}</td>" for k in ("w1", "m1", "m3", "y1")) + f'<td class="l nw">{gauge(x["rank"])}</td><td>{p(x["fall"])}</td><td>{p(x["worst"])}</td><td>{p(x["te"], 1)}</td></tr>' for x in X) + "</tbody></table></div>"
    out += note("All figures are against the S&P 500 fund. The rank is our only sign of crowding: near 100 means that the style has already done unusually well. Free data do not show who owns it.")
    pick = [x for x in X if x["name"] in ("Value", "Momentum", "Low volatility")]
    g = {(r.asset, r.state): r for r in Z["by_regime"].itertuples()}
    st = ["Bull", "Sideways", "Bear"]
    out += two(chart(C, "fac", "Styles against the market, three years", [(x["name"], x["series"], c) for x, c in zip(pick, (A, B, G))], 250, "num2", [1]),
               grp("Yearly result against the market, by S&P 500 regime") + heat(st, [(x["name"], [cell(g[x["name"], s].mean, .1, 1, unit="%" + (" *" if abs(g[x["name"], s].t) >= 2 else "")) if (x["name"], s) in g else "<td>n/a</td>" for s in st]) for x in X]) + note(f"Since {Z['from']}, when all funds existed. * marks a value that is unlikely to be zero. With 21 cells, one such value is expected by luck."))
    c = Z["corr"]
    right = ""
    if Z.get("french"):
        right = grp("Academic factors since 2010") + '<div class="scroll"><table class="dt"><thead><tr><th>Factor</th><th>Last year</th><th>Average a year</th><th>t</th><th>Deepest fall</th></tr></thead><tbody>' + "".join(f"<tr><td>{x['name']}</td><td>{dp(x['y1'])}</td><td>{dp(x['mean'])}</td><td>{rp.n(x['t'], 1)}</td><td>{p(x['worst'])}</td></tr>" for x in Z["french"]) + "</tbody></table></div>" + note(f"Long one side, short the other, before costs. Kenneth French's library, to {Z['french_date']}.")
    out += two(grp("Do styles move together? Last year") + heat([esc(k) for k in c], [(esc(i), [f'<td><span class="n">–</span></td>' if i == j else cell(c.loc[i, j], 1, 2, 1) for j in c]) for i in c.index], "slim corr"), right)
    return out


# ------------------------------------------------------------------ 14. theses
FIELDS = (("argument", "The argument"), ("quant", "Quantitative evidence"), ("fundamental", "Fundamentals"), ("technical", "Price trend"), ("macro", "Macro"), ("against", "Evidence against"), ("catalysts", "Catalysts"), ("risks", "Risks"), ("invalid", "Wrong if"), ("horizon", "Time frame"))


def theses(N: Row, fx: Row, d: Row, T: Any) -> str:
    X = N.get("theses") or []
    if not X:
        return '<p class="mut">No investment theses were written for today.</p>'
    V, out = {v["symbol"]: v for v in fx["views"]}, ""
    for x in X:
        v = V.get(x.get("symbol"))
        new, old = (v["decision"]["call"], v["decision"]["existing"]) if v else ("WAIT", "HOLD")
        model = ""
        if v:
            w = fx_levels(v)
            model = f'<dl class="lvl wide"><dt>Trigger</dt><dd>{w[0]}</dd><dt>Target</dt><dd>{w[1]}</dd><dt>Stop</dt><dd>{w[2]}</dd><dt>Reward to risk</dt><dd>{v["plan"]["reward_risk"]:g} to 1</dd><dt>Approved size</dt><dd>{p(v["decision"]["max_size"])}</dd></dl>' + note("Arithmetic for a buyer of strength. Conditional and not approved.")
        cases = "".join(f'<div class="case {k}"><h3>{n}</h3><p>{T(x[k])}</p></div>' for k, n in (("bull", "Bull case"), ("base", "Base case"), ("bear", "Bear case")))
        out += (f'<details class="th"{" open" if x is X[0] else ""}><summary><b>{esc(x["name"])}</b><span>{T(x["final"])}</span><i>New {brief.tag(new)} Holding {brief.tag(old)}</i></summary><div class="cases">{cases}</div>'
                f'<div class="two thb"><dl class="rec">{"".join(f"<dt>{n}</dt><dd>{T(x[k])}</dd>" for k, n in FIELDS if x.get(k))}</dl><div><h4>What the rules say</h4><p>{esc(v["decision"]["why"]) if v else "No forecast model was tested for this one, so a new position is WAIT by rule."}</p>{model}'
                f'<h4>How sure are we?</h4><p>{T(x["confidence"])}</p></div></div></details>')
    return lead("No thesis below is a trade today.", "Each one shows the case for, the case against and what would change our mind. The text is judgement. The decision tags follow the tested rules, and the risk engine can still block them.") + out


def fx_levels(v: Row) -> list[str]:
    from .forecast_view import fmt
    return [fmt(v, v["plan"][k]) for k in ("trigger", "target", "invalidation")]


# ------------------------------------------------------------------ 15. accuracy and attribution
def accuracy(R: Row) -> str:
    a, M, h = R["accuracy"], R["models"], R["halves"]
    out = ""
    if a["n"]:
        out += grp("Live forecasts with an outcome") + tile([("Settled", str(a["n"]), f"{a['pending']} still open, from {a['days']} day{'s' if a['days'] != 1 else ''}"), ("Direction correct", p(a["accuracy"]), f"{p(a['rose'])} of markets rose"), ("Precision / recall", f"{p(a['precision'])} / {p(a['recall'])}", f"F1 {rp.n(a['f1'], 2)}"),
                                                              ("Brier score", rp.n(a["brier"], 3), "0.250 is a coin flip, lower is better"), ("Average error", p(a["mae"], 2), f"{p(a['mae_base'], 2)} if you assume no change"), ("80% range held", p(a["coverage"]), f"bias {dp(a['bias'], 2)}, RMSE {p(a['rmse'], 2)}")])
        if a["n"] < 100:
            out += f"<p><b>Too few to judge.</b> These {a['n']} outcomes come from {a['days']} forecast day{'s' if a['days'] != 1 else ''}, and markets move together. At least 100 separate outcomes are needed to tell skill from luck.</p>"
    if M:
        good = sum(x["gain"] is not None and x["gain"] > 0 and (x["p"] or 1) < .05 for x in M)
        out += grp("Models on past data since 2021, one week ahead") + '<div class="scroll"><table class="dt"><thead><tr><th>Market</th><th>Forecasts</th><th>Correct</th><th>Weeks that rose</th><th>Precision</th><th>Recall</th><th>F1</th><th>p against base rate</th></tr></thead><tbody>' + "".join(
            f"<tr><td>{esc(x['name'])}</td><td>{x['n']:,}</td><td>{p(x['accuracy'], 1)}</td><td>{p(x['rose'], 1)}</td><td>{p(x['precision'], 1)}</td><td>{p(x['recall'], 1)}</td><td>{rp.n(x['f1'], 2)}</td><td>{rp.n(x['p'], 2)}</td></tr>" for x in M) + "</tbody></table></div>"
        out += f"<p>{'No' if not good else good} model beats simply assuming that the past share of rising weeks continues. A high recall often only means that the model nearly always says “up”.</p>"
    if h:
        ch = h["second"] - h["first"]
        out += grp("Is it getting better or worse?") + f"<p>The 80% price ranges held {p(h['first'], 1)} of the time in the first half of the replay and {p(h['second'], 1)} in the second, over {h['n']} forecasts. {'That is stable.' if abs(ch) < .04 else 'They became ' + ('too wide.' if h['second'] > .84 else 'less reliable.' if h['second'] < .76 else 'more accurate.')} The live record is too short for a trend.</p>"
    return out


def attribution(R: Row, r: Row) -> str:
    a, q = R.get("attribution"), r.get("portfolio")
    if not a:
        return gone(R, "Performance attribution", "chapter attribution")
    out = lead(f"The research portfolio returned {p(a['return'], 1)} a year, against {p(a['bench'], 1)} for simply holding the same assets.",
               f"That is {dp(a['active'])} a year with a t-statistic of {rp.n(a['active_t'], 1)}. {'A gap this size can be luck.' if abs(a['active_t']) < 2 else 'The gap is unlikely to be luck alone.'} The portfolio also took {'less' if a['vol'] < a['bench_vol'] else 'more'} risk: {p(a['vol'], 1)} volatility against {p(a['bench_vol'], 1)}.")
    out += tile([("Active return", dp(a["active"]), "a year, after costs"), ("Tracking error", p(a["te"], 1), "yearly gap to the benchmark"), ("Information ratio", rp.n(a["ir"], 2), "active return per unit of gap"), ("Market sensitivity", rp.n(a["beta"], 2), "1 moves like the benchmark")])
    left = right = ""
    if q:
        c = sorted(q["contribution_oos"].items(), key=lambda t: -t[1])
        nm = {"trading_costs": "Trading costs and slippage", "holding_costs": "Holding costs"}
        left = grp("Where the return came from") + rp.bars([(nm.get(k, k), 100 * v) for k, v in c], "Contribution by asset", "%", 460, 24, 160)
        b = q["brinson_oos"]
        right = grp("Against buy and hold, by group") + heat(["Allocation", "Selection", "Interaction", "Timing of trades", "Costs"], [(esc(k.capitalize()), [cell(x[j], .1, 1, unit="%") for j in ("allocation", "selection", "interaction", "trading", "costs")]) for k, x in b.items()]) + note("Allocation: holding more or less of a group. Selection: choosing within it. Totals over the whole test period.")
        out += two(f'<div class="rp">{left}</div>', right)
    f = a.get("factors")
    if f:
        out += two(grp("Explained by known factors") + '<div class="scroll"><table class="dt"><thead><tr><th>Factor</th><th>Exposure</th><th>t</th><th>Return a year</th><th>Share of risk</th></tr></thead><tbody>' + "".join(f"<tr><td>{x['name']}</td><td>{rp.n(x['beta'], 2)}</td><td>{rp.n(x['t'], 1)}</td><td>{dp(x['contrib'])}</td><td>{p(x['risk'])}</td></tr>" for x in f["rows"])
                   + f"<tr><td><b>Not explained (alpha)</b></td><td></td><td>{rp.n(f['alpha_t'], 1)}</td><td>{dp(f['alpha'])}</td><td>{p(1 - f['r2'])}</td></tr></tbody></table></div>" + note(f"US stock factors, daily, {a['from']} to {f['to']}. Explains {p(f['r2'])} of the moves."),
                   grp("What we cannot split") + '<dl class="rec"><dt>Currency</dt><dd>None. Every asset trades in US dollars. Your own result in rupiah would also depend on USD/IDR.</dd><dt>Volatility control</dt><dd>Part of the strategies. It was not recorded on its own, so we do not show a figure.</dd><dt>Slippage</dt><dd>Included in trading costs as an assumption, not measured from real trades.</dd><dt>Bonds and gold</dt><dd>The factor table covers stock factors only, so bond and gold returns land in the unexplained part.</dd></dl>')
    return out + note("A simulation after costs on past data. No real money was invested.")


# ------------------------------------------------------------------ numbers the desk notes may use
def names(R: Row) -> dict[str, float]:
    o: dict[str, float] = {}
    if b := R.get("breadth"):
        o |= {f"br{n}": 100 * x for n, x in b["above"].items()} | {f"br{n}_m": 100 * x for n, x in b["above_m"].items()} | {"br_top10": 100 * b["top10_weight"], "br_up": b["up"], "br_down": b["down"], "br_score": b["score"], "br_eq_w": 100 * b["equal_vs_cap"]["week"], "br_eq_m": 100 * b["equal_vs_cap"]["month"],
                                                                                                                                                  "br_med_m": 100 * b["contrib"]["month"]["median"], "br_med_w": 100 * b["contrib"]["week"]["median"], "br_top_share_w": 100 * b["contrib"]["week"]["top10"] / b["contrib"]["week"]["index"]}
    for x in R.get("flows") or []:
        o |= {f"fl_{x['symbol'].lower()}_{k}": x[k] / 1e9 for k in ("w1", "m1", "m3")}
    for x in R.get("positioning") or []:
        k = {"^GSPC": "spx", "^NDX": "ndx", "GC=F": "gold", "CL=F": "oil", "BTC-USD": "btc", "US10Y": "ust", "DX-Y.NYB": "dxy"}.get(x["symbol"])
        if k:
            o |= {f"cot_{k}": x["net"], f"cot_{k}_rank": 100 * x["rank"]}
    if v := R.get("volatility"):
        o |= {"rv": v["rv"], "vrp": v["premium"], "vol_day": v["move"]["day"], "vol_week": v["move"]["week"], "vol_month": v["move"]["month"]} | {f"iv_{x['name'].lower()}": x["iv"] for x in v["crypto"] if x["iv"]}
    if s := R.get("sectors"):
        o |= {f"sec_{r['symbol'].lower()}_{k}": 100 * r[k] for r in s["rows"] for k in ("w1", "m1", "m3", "ytd")} | {f"pe_{r['symbol'].lower()}": r["pe"] for r in s["rows"] if ok(r.get("pe"))} | ({"pe_spx": s["market_pe"]} if s["market_pe"] else {})
    if e := R.get("earnings"):
        o |= {"rev_up": e["up"], "rev_down": e["down"], "beat": 100 * e["beat"]}
        for s, x in e["table"].iterrows():
            o |= {f"co_{s.lower()}_pe": x["forwardPE"]} | {f"co_{s.lower()}_{k}": 100 * x[c] for k, c in (("growth", "revenueGrowth"), ("margin", "operatingMargins"), ("rev90", "rev90")) if ok(x[c])}
    if z := R.get("paths"):
        for n, k in (("S&P 500", "spx"), ("Gold", "gold"), ("Bitcoin", "btc"), ("Nasdaq 100", "ndx"), ("US Treasuries", "ief")):
            if n in z:
                o |= {f"mc_{k}_{h}_{q}": 100 * z[n]["block"]["h"][h][q] for h in (5, 21, 63) for q in ("p5", "p95", "down5", "down10", "up5")}
    if z := R.get("stress"):
        o |= {f"st_{k}_{s.lower().replace('^', '').replace('-usd', '')}": v for k, x in z["est"].items() for s, v in x.items()} | {f"st_{k}_example": v for k, v in z["port"]["Example portfolio"].items()}
    if z := R.get("regimes"):
        o |= {"reg_calm": 100 * z["^GSPC"]["hmm"]["Calm"], "reg_normal": 100 * z["^GSPC"]["hmm"]["Normal"], "reg_turb": 100 * z["^GSPC"]["hmm"]["Turbulent"]}
    a = R["accuracy"]
    if a["n"]:
        o |= {"acc_n": a["n"], "acc": 100 * a["accuracy"], "acc_cov": 100 * (a["coverage"] or 0)}
    st = R["raw"].get("stablecoins")
    if st is not None:
        o |= {"stable": float(st.iloc[-1]) / 1e9, "stable_m1": float(st.iloc[-1] - st.iloc[-31]) / 1e9}
    for c in ("btc", "eth"):
        f = R["raw"].get(f"funding {c.upper()}")
        if f is not None:
            o[f"fund_{c}"] = 100 * float(f.tail(21).mean()) * 3 * 365
    return {k: float(v) for k, v in o.items() if ok(v)}
