"""Decision views of the dashboard: executive brief, decision matrix, risk ladder, companies, event timeline, data checks.

Everything here only arranges numbers computed elsewhere. Model output, judgement and approved positions are always labelled apart."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from ..research.signal_lab import acceptable_breaches
from . import forecast_view as fv
from . import report as rp
from .events import WIB
from .fmt import esc, num
from .forecasts import LABEL
from .insights import sgn

Row = dict[str, Any]
STATE = {"PASS": "ok", "OK": "ok", "FAIL": "bad", "GAP": "bad", "CHECK": "w", "NOT TESTED": "", "INSUFFICIENT DATA": "",
         "BUY": "ok", "SELL": "bad", "WAIT": "w", "NO TRADE": "bad", "HOLD": ""}


def pct(x: float | None, d: int = 0) -> str:
    return rp.n(None if x is None else 100 * x, d, "%")


def tag(s: str, text: str | None = None) -> str:
    return f'<span class="tag {STATE.get(s, "")}">{esc(text or s)}</span>'


def panel(title: str, body: str, kind: str = "") -> str:
    """`kind` says who speaks: model, judgement or data."""
    return f'<div class="pan"><div class="ph"><h3>{title}</h3>{f"<em>{kind}</em>" if kind else ""}</div>{body}</div>'


def spark(y: list[float], w: int = 92, h: int = 26) -> str:
    lo, hi = min(y), max(y)
    d = "L".join(f"{i * w / (len(y) - 1):.1f} {h - 3 - (v - lo) / ((hi - lo) or 1) * (h - 6):.1f}" for i, v in enumerate(y))
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" aria-hidden="true"><path d="M{d}" fill="none" stroke="var(--s1)" stroke-width="1.5"/></svg>'


def ticker(fx: Row) -> str:
    out = ""
    for v in fx["views"]:
        y, bond = v["history"]["y"], v["unit"] == "yield"
        ch = 100 * (y[-1] - y[-2]) if bond else 100 * (y[-1] / y[-2] - 1)
        out += (f'<button data-go="{esc(v["symbol"])}"><span>{esc(v["name"])}</span><b>{fv.fmt(v, v["spot"])}</b>'
                f'{rp.delta(ch, 0 if bond else 1, " bp" if bond else "%")}{spark(y[-60:])}</button>')
    return f'<div class="tick" role="group" aria-label="Last daily closes">{out}</div>'


# ------------------------------------------------------------------ 1. executive brief
def stances(fx: Row) -> tuple[str, str, str, str]:
    """(new position, why, existing position, why) for all markets together."""
    C, V = fx["conclusion"], fx["views"]
    act = {k: C["calls"][k] for k in ("BUY", "SELL") if C["calls"][k]}
    new = " and ".join(act) if act else "WAIT" if C["calls"]["WAIT"] else "NO TRADE"
    why = ("; ".join(f"{k}: {', '.join(x)}" for k, x in act.items()) + ". Stay out of every other market." if act else
           f"{C['supported'] or 'None'} of the {C['tests']} forecast tests passed. Without a tested edge, opening a position is a guess that still pays costs.")
    sell = [v["name"] for v in V if v["decision"].get("existing") == "SELL"]
    hold = "Hold means keep, within your own risk limits. It is not a reason to add."
    return (new, why, "SELL" if len(sell) == len(V) else "HOLD",
            f"Sell {', '.join(sell)}. No tested model argues for selling the rest. {hold}" if sell else f"No tested model argues for selling either. {hold}")


def tilt(m: Row, names: dict[str, str]) -> tuple[list[str], list[str]]:
    """Markets the analyst leans toward and against. Judgement only."""
    L = m["analyst"].get("lean") or {}
    up, down = ([names[s] for s, x in L.items() if s in names and w in x["view"].lower()] for w in ("higher", "lower"))
    return up, down


def executive(fx: Row, d: Row, m: Row, r: Row, T: Any, pulse: str = "", changed: str = "", questions: str = "") -> str:
    """`pulse`, `changed` and `questions` are ready-made blocks from the research desk."""
    V, a, F, C = fx["views"], m["analyst"], m["macro"]["facts"], fx["conclusion"]
    names = {v["symbol"]: v["name"] for v in V}
    new, why, old, why2 = stances(fx)
    good, vix, fg = sum(t["grade"] == "Supported" for t in d["tests"]), m["rows"]["^VIX"], F.get("fear_greed")
    neg = sum(s[1] == -1 for s in m["signals"])
    head = (f'<div class="stance"><div class="st {STATE.get(new, "")}"><span>New positions</span><strong>{new}</strong><p>{esc(why)}</p></div>'
            f'<div class="st"><span>Positions you already hold</span><strong>{old}</strong><p>{esc(why2)}</p></div></div>')
    tiles = [("Risk stance", esc(m["stance"][0]), f"{neg} of {len(m['signals'])} market signals negative"),
             ("Macro regime", esc(m["regime"][:1].upper() + m["regime"][1:]), "read from market prices"),
             ("Stock volatility (VIX)", rp.n(vix["last"]), f"{sgn(vix['w1'])} in a week"),
             ("Crypto fear and greed", rp.n(fg, 0) + " of 100" if fg is not None else rp.NA, "low means fear"),
             ("Tests passed", f"{C['supported'] + good} of {C['tests'] + len(d['tests'])}", "forecasts and signals"),
             ("Approved positions", str(approved(r)), "by the risk engine")]
    kpi = '<div class="kpis six">' + "".join(f"<div><span>{x}</span><b>{y}</b><em>{z}</em></div>" for x, y, z in tiles) + "</div>"
    drv = [x for x in fx["drivers"] if x["direction"]][:5] or fx["drivers"][:3]
    eq, cls = {1: "supports stocks", -1: "weighs on stocks", 0: "mixed for stocks"}, {1: "u", -1: "d", 0: "n"}
    item = lambda b, s, e, c="": f'<li><b>{b}</b><span>{s}</span><em class="{c}">{e}</em></li>'
    drivers = '<ul class="rows">' + "".join(item(esc(x["name"]), esc(x["observed"]), eq[k], cls[k]) for x in drv for k in [x["effect"].get("^GSPC", 0)]) + "</ul>"
    hot, down = sum(v["regime"]["vol"] == "high" for v in V), sum("downtrend" in v["regime"]["trend"] for v in V)
    risk = (f'<p class="lead">{hot} of {len(V)} markets show high volatility and {down} are in a downtrend.</p><ul class="rows tight">'
            + "".join(item(esc(v["name"]), esc(v["regime"]["trend"]), f'{v["regime"]["vol"]} volatility', "d" if v["regime"]["vol"] == "high" else "n") for v in V) + "</ul>")
    up, lo = tilt(m, names)
    none = "None. No model passed its tests." if not C["supported"] else "None."
    prefer = (f'<dl class="pa"><dt>Preferred, by tested models</dt><dd>{esc(", ".join(C["calls"]["BUY"])) or none}</dd>'
              f'<dt>Avoid, by tested models</dt><dd>{esc(", ".join(C["calls"]["SELL"])) or none}</dd>'
              f'<dt>Our lean: slightly higher</dt><dd>{esc(", ".join(up)) or "None"}</dd><dt>Our lean: slightly lower</dt><dd>{esc(", ".join(lo)) or "None"}</dd></dl>'
              '<p class="mut">A lean is an opinion based on the news and data below. It is not a signal and opens no position.</p>')
    end = m["generated"] + pd.Timedelta(days=8)
    ev = sorted([e for e in m["ahead"] if e["time"] <= end], key=lambda e: (-e["importance"], e["time"]))[:6]
    cats = ('<ul class="rows">' + "".join(item(esc(e["name"]), f"{fv.wib(e['time'])} WIB", rp.dots(e["importance"])) for e in sorted(ev, key=lambda e: e["time"])) + "</ul>"
            if ev else '<p class="mut">No main release in the next week.</p>')
    if a.get("catalysts"):
        cats += '<ul class="dotl">' + "".join(f"<li>{T(x)}</li>" for x in a["catalysts"][1:]) + "</ul>"
    w, wrong = next((f for f in m["forecasts"] if f["symbol"] == "^GSPC" and "prob" in f), None), []
    if w and "^GSPC" in names:
        v = next(v for v in V if v["symbol"] == "^GSPC")
        wrong.append(f"The S&amp;P 500 closes below {fv.fmt(v, w['lower'])} ({esc(w['lower_label'])}) or above {fv.fmt(v, w['upper'])} ({esc(w['upper_label'])})")
    wrong += [T(x) for x in a.get("invalidation") or []]
    wrong.append("A forecast model passes all six tests and you approve risk limits. Then WAIT can become a trade")
    body = ((panel("The week in short", f'<p>{T(a["summary"])}</p>', "Judgement") if a.get("summary") else "")
            + panel("What drives markets", drivers, "Data, effect is judgement") + panel("Preferred and avoided", prefer, "Model, then judgement")
            + panel("Risk across markets", risk, "Data") + panel("Catalysts next week", cats, "Calendar")
            + panel("What would prove this wrong", '<ul class="dotl">' + "".join(f"<li>{x}.</li>" for x in wrong) + "</ul>", "Data and judgement"))
    body += panel("Since the last report", changed, "Data") if changed else ""
    out = head + pulse + questions + kpi + f'<div class="pans">{body}</div>'
    if a.get("takeaways"):
        out += '<h3 class="grp">Five things to know</h3><dl class="five">' + "".join(f"<div><dt>{esc(x['tag'])}</dt><dd>{T(x['text'])}</dd></div>" for x in a["takeaways"]) + "</dl>"
    elif not a.get("summary"):
        out += '<p class="mut">There is no analyst commentary for today. Every number is current.</p>'
    return out


# ------------------------------------------------------------------ 4. decision matrix
def span_bar(v: Row, f: Row, widest: float) -> str:
    """80% range as a move from today's level, on one scale for all markets."""
    if "0.8" not in f["publish"]:
        return rp.NA
    lo, hi = (50 + 50 * (x / v["spot"] - 1) / widest for x in f["interval"]["0.8"])
    return f'<div class="rng" aria-hidden="true"><i style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></i><u></u></div>{fv.span(v, v["main"], "0.8")}'


def shares(x: Row) -> str:
    """Fall, flat, rise as one bar."""
    return fv.bar({"bear": x["down"], "base": x["flat"], "bull": x["up"]})


def matrix(fx: Row, m: Row, T: Any) -> str:
    V, words, rows = fx["views"], m["analyst"].get("lean") or {}, ""
    moves = [abs(x / v["spot"] - 1) for v in V if v["main"] in v["forecast"] for x in v["forecast"][v["main"]]["interval"]["0.8"]]
    widest = max(moves, default=1) * 1.05
    for v in V:
        f, d, p, b, x = v["forecast"].get(v["main"]), v["decision"], v["plan"], v["barrier"].get(v["main"]), words.get(v["symbol"])
        test = next((t for t in v["tests"] if t["horizon"] == v["main"]), {})
        src = "From past moves" if not f or f["source"] == "history" else LABEL[f["source"]]
        hit = (f'If bought today: target first {pct(b["target_first"])}, stop first {pct(b["stop_first"])}. Average result {rp.delta(100 * b["payoff"], 1)}' if b else "Too little history")
        cells = [
            ("Market", f'<button class="lk" data-go="{esc(v["symbol"])}">{esc(v["name"])}</button><b class="px">{fv.fmt(v, v["spot"])}</b><span class="na">{esc(v["regime"]["trend"])}, {v["regime"]["vol"]} volatility</span>'),
            ("Fall, flat or rise", f'{shares(f["direction"])}<span class="na">{src}. Model test: {esc(str(test.get("grade") or "not run")).lower()}</span>' if f else rp.NA),
            ("80% range", span_bar(v, f, widest) if f else rp.NA),
            ("Our view", f'<b>{esc(x["view"])}</b><br>{T(x["why"])}' if x else rp.NA),
            ("Levels for a long position", "<dl class='lvl'>" + "".join(f"<dt>{a}</dt><dd>{fv.fmt(v, p[k])}</dd>" for a, k in (("Trigger", "trigger"), ("Target", "target"), ("Invalid", "invalidation"))) + "</dl>"),
            ("Reward to risk", f'<b>{p["reward_risk"]:g} to 1</b><br><span class="na">{hit}</span>'),
            ("Decision", f'<div class="dec"><span>New</span>{tag(d["call"])}<span>Holding</span>{tag(d["existing"])}</div><span class="na">Approved size {pct(d["max_size"])}. Review a holding at {fv.fmt(v, p["review"])}</span>')]
        rows += "<tr>" + "".join(f'<td data-l="{a}">{c}</td>' for a, c in cells) + "</tr>"
    K, C = fx["cfg"]["decision"], fx["conclusion"]
    tgt = sorted({v["forecast"][v["main"]]["target"] for v in V if v["main"] in v["forecast"]})
    heads = ("Market", "Fall, flat or rise", "80% range", "Our view", "Levels for a long position", "Reward to risk", "Decision")
    why = (f"{C['supported']} of {C['tests']} forecast tests passed." if C["supported"] else f"None of the {C['tests']} forecast tests passed, so no model can justify a trade.")
    return (f'<p class="lead">{why}</p><div class="scroll"><table class="mx"><thead><tr class="src"><th></th><th colspan="2">Model output</th><th>Judgement</th><th colspan="2">Conditional, not approved</th><th>Rule</th></tr><tr>'
            + "".join(f"<th>{h}</th>" for h in heads) + f'</tr></thead><tbody>{rows}</tbody></table></div><div class="defs">'
            "<p><b>WAIT</b> No tested edge, or one too small to cover costs. Open nothing.</p><p><b>NO TRADE</b> Too little data, or the risk engine blocks it.</p>"
            "<p><b>HOLD</b> Only for something you already own. No tested model argues for selling it.</p></div>"
            f'<p class="mut">One week ahead, to {" or ".join(f"{pd.Timestamp(t):%d %B}" for t in tgt)}. Flat means a move under {fx["cfg"]["distribution"]["neutral_band"]:g} of normal weekly volatility. '
            f"The levels are arithmetic for someone who buys strength. The trigger is a close at the {fx['cfg']['features']['channel']}-day high. For the 10-year yield it is the low, because bonds gain when yields fall. "
            f"The stop is {K['stop_atr']:g} times the {K['atr_bars']}-day average range, and the target is {K['reward_risk']:g} times that distance. So {pct(V[0]['plan']['break_even'])} of finished trades must win to break even before costs. "
            "Average result: one trade bought at today's close and held for up to a week, after double costs. It mostly reflects past drift. None of these levels has passed a test or been approved.</p>")


# ------------------------------------------------------------------ 3. macro transmission and calendar
ARROW = {"up": ("▲", "u"), "down": ("▼", "d"), "flat": ("–", "n")}


def transmission(x: Row, T: Any) -> str:
    e = x.get("effects") or {}
    chips = "".join(f'<span>{k.capitalize()} <i class="{ARROW[e[k]][1]}">{ARROW[e[k]][0]} {e[k]}</i></span>' for k in ("rates", "inflation", "liquidity", "growth") if k in e)
    rows = [("What happened", x["what"]), ("Against expectations", x.get("expected")), ("What it means", x["means"]), ("Why it matters", x["matters"]), ("Path to markets", x["channel"]),
            ("Tends to gain", x["gains"]), ("Under pressure", x["loses"]), ("Wrong if", x.get("wrong"))]
    return (f'<article class="tm"><span class="lab">{esc(x["region"])}</span><h3>{esc(x["title"])}</h3>{f"<div class=chips>{chips}</div>" if chips else ""}<dl>'
            + "".join(f"<dt>{a}</dt><dd>{T(b)}</dd>" for a, b in rows if b) + "</dl></article>")


def timeline(events: list[Row]) -> str:
    days: dict[Any, list[Row]] = {}
    for e in events:
        days.setdefault(e["time"].tz_convert(WIB).date(), []).append(e)
    return '<div class="tl">' + "".join(
        f'<div class="{"hi" if max(e["importance"] for e in E) == 3 else ""}"><b>{t:%a} {t.day} {t:%b}</b>' + "".join(
            f'<p><time>{e["time"].tz_convert(WIB):%H.%M}</time> {esc(e["name"])} {rp.dots(e["importance"])}</p>' for e in E) + "</div>" for t, E in days.items()) + "</div>"


def released(m: Row) -> str:
    if not m["results"]:
        return '<p class="mut">No US release this week could be matched with a forecast.</p>'

    def word(r: Row) -> str:
        s = r["surprise"]
        return rp.NA if s is None else "In line" if abs(s) < 10 ** -r["dec"] / 2 else f"<b>{'Above' if s > 0 else 'Below'}</b> by {rp.n(abs(s), r['dec'], " points" if r['unit'] == '%' else r['unit'])}"
    return rp.table(["Release", "WIB", "Previous", "Consensus", "Actual", "Against consensus"],
                    [[f"<b>{esc(r['name'])}</b>", f"<span class='nw'>{fv.wib(pd.Timestamp(r['time']))}</span>", rp.n(r.get("previous"), r["dec"], r["unit"]), rp.n(r["forecast"], r["dec"], r["unit"]),
                      f"<b>{rp.n(r['actual'], r['dec'], r['unit'])}</b>", word(r)] for r in sorted(m["results"], key=lambda r: str(r["time"]))], (0, 1, 5)) \
        + '<p class="mut">Actual and previous: official agencies, via FRED. Previous includes later revisions. Consensus: Forex Factory.</p>'


# ------------------------------------------------------------------ 5. risk
def approved(r: Row) -> int:
    return sum(s["decision"] in ("APPROVE", "RESIZE") for s in r["signals"]) if r.get("limits") else 0


def ladder(d: Row, r: Row, fx: Row | None) -> str:
    on = sum(1 for v in d["assets"] for s in v["states"].values() if s and math.isfinite(s))
    n = len(d["tests"]) + (fx["conclusion"]["tests"] if fx else 0)
    good = sum(t["grade"] == "Supported" for t in d["tests"]) + (fx["conclusion"]["supported"] if fx else 0)
    prop = [s for s in r["signals"] if s.get("status") and s["proposed"] != "cash"]
    steps = [("Research signals", on, f"readings point up or down across {len(d['assets'])} assets. They describe the market and are not advice."),
             ("Passed every test", good, f"of {n} tests. Only these may drive a decision."),
             ("Portfolio proposals", len(prop), "strategies would hold something today, on unvalidated research weights."),
             ("Risk-approved positions", approved(r), "after the risk engine's review." if r.get("limits") else
              "No approved risk limits exist, so the risk engine blocks everything. Only you can set them.")]
    return '<ol class="lad">' + "".join(f'<li class="{"" if k else "zero"}"><span>{a}</span><b>{k}</b><p>{t}</p></li>' for a, k, t in steps) + "</ol>"


def loss_test(d: Row, level: float = .05) -> str:
    """Breach count of each asset against the counts the Kupiec test accepts."""
    rows, ok, n = "", 0, len(d["assets"])
    for v in d["assets"]:
        t = v["var_test"]
        lo, hi = acceptable_breaches(t["n"], level)
        good = t["kupiec_p"] > .05 and t["independence_p"] > .05
        ok += good
        S = lambda x: 100 * min(max((x / t["n"] - .03) / .04, 0), 1)
        rows += (f'<tr><td>{esc(v["name"])}</td><td>{num(v["var"], "%")}</td><td><b>{t["breaches"]}</b> of {t["n"]:,}</td><td>{level * t["n"]:.0f}</td><td class="l nw"><div class="acc" aria-hidden="true">'
                 f'<i style="left:{S(lo):.1f}%;width:{S(hi) - S(lo):.1f}%"></i><u style="left:{S(t["breaches"]):.1f}%"></u></div> {lo} to {hi}</td><td>{num(t["kupiec_p"])}</td><td>{num(t["independence_p"])}</td>'
                 f'<td class="l">{tag("PASS" if good else "FAIL", "Pass" if good else "Fail")}</td></tr>')
    br, tot = sum(v["var_test"]["breaches"] for v in d["assets"]), sum(v["var_test"]["n"] for v in d["assets"])
    return (f'<h3 class="grp">Are the daily loss estimates accurate?</h3><p class="lead">{"Yes" if ok == n else "Not for all"}: {ok} of {n} assets pass both tests since 2021.</p>'
            f"<p>The estimate is the loss that should be exceeded on {pct(level)} of days. Losses went beyond it on {num(br / tot, '%')} of days. That measures the estimate. "
            "It does not mean a risk limit was broken.</p>"
            '<div class="scroll"><table><thead><tr><th>Asset</th><th>Estimate now</th><th>Days beyond it</th><th>Expected</th><th class="l">Accepted count</th><th>Count p</th><th>Clustering p</th><th class="l">Result</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div><p class="mut">An asset passes if its count is close enough to {pct(level)} (Kupiec test) and bad days do not cluster (Christoffersen test), both with p above 0.05. '
            f"These assets often move together, so {n} results are not {n} independent proofs.</p>")


EVENT = {"equity crash": "Stock crash: stocks −15% to −20%", "crypto crash": "Crypto crash: coins −50%", "risk off moderate": "Moderate sell-off: stocks −6% to −8%",
         "rate shock": "Rate shock: yields about 1 point higher", "worst 5d": "Worst five days of the past year"}


def stress(r: Row) -> str:
    if not r["risk"]:
        return ""
    x, top = r.get("exposure") or {}, max(abs(i["value"]) for i in r["risk"]) or 1
    bars = "".join(f'<li><span>{esc(EVENT.get(i["name"], i["name"]))}<em>{esc(i["type"])}</em></span><div><i style="width:{100 * max(i["value"], 0) / top:.0f}%"></i></div><b>{num(i["value"], "%")}</b></li>' for i in r["risk"])
    side = ""
    if x.get("share"):
        big = max(x["share"], key=x["share"].get)
        side = '<dl class="rec">' + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in (
            ("Invested", pct(x["gross"])), ("Adjusted for correlation", f"{pct(x['adjusted_gross'])}, because the holdings partly offset each other"),
            ("Volatility, yearly", num(x["vol"], "%")), ("If all move together", f"{num(x['vol_one'], '%')} volatility, with no diversification left"),
            ("Largest source of risk", f"{esc(big)}, {pct(x['share'][big])} of the total"))) + "</dl>"
    return ('<h3 class="grp">Stress tests of the strategy portfolio</h3><p>Loss as a share of portfolio value, on research weights that nobody approved.</p>'
            f'<div class="two"><ul class="bars">{bars}</ul><div>{side}</div></div><p class="mut">Shock sizes are assumptions. Bond, gold, oil and dollar funds are shocked by what they hold, not as stocks. '
            "Treasuries and the dollar get no credit as a hedge.</p>")


# ------------------------------------------------------------------ 6. companies
RULE = {"roe": ("Return on equity", 1), "net_margin": ("Net profit margin", 1), "cash_conversion": ("Cash flow to profit", 0), "net_debt_to_ebitda": ("Net debt to EBITDA", 0),
        "revenue_cagr": ("Sales growth a year", 1), "pe": ("Price to earnings", 0)}
AREAS = {"quality": "Business quality", "health": "Financial health", "valuation": "Valuation", "margin": "Margin of safety"}


def company(c: Row, mos: float) -> str:
    if c.get("error") or not c.get("a"):
        return (f'<article class="co"><div class="chead"><h3>{esc(c["symbol"])}</h3>{tag("INSUFFICIENT DATA", "No data")}</div>'
                f'<p>{esc(c.get("error") or "No assessment was saved. Run the fundamentals command again.")}</p></article>')
    a, v, d = c["a"], c["model"], c["a"]["discount"]
    ok, graph = c["base"] is not None, ""
    if ok:
        lo, hi = min(c["bear"], c["price"]) * .9, max(c["bull"], c["price"]) * 1.05
        X = lambda x: 100 * (x - lo) / (hi - lo)
        graph = (f'<div class="vr" role="img" aria-label="Price {c["price"]:.0f}. Model value {c["bear"]:.0f} to {c["bull"]:.0f}"><i style="left:{X(c["bear"]):.1f}%;width:{X(c["bull"]) - X(c["bear"]):.1f}%"></i>'
                 f'<s style="left:{X(c["base"]):.1f}%"></s><u style="left:{X(c["price"]):.1f}%"></u></div><div class="vl">'
                 + "".join(f"<span>{k.capitalize()} <b>{num(c[k])}</b></span>" for k in ("bear", "base", "bull")) + f'<span class="p">Price <b>{num(c["price"])}</b></span></div>')
    say = f"The price is {esc(a['position'])}" + (f", {pct(abs(d))} {'below' if d > 0 else 'above'} the base value. A margin of safety needs a price at least {pct(mos)} below it." if d is not None else ".")

    def show(k: str, x: float | None) -> str:
        return rp.n(None if x is None else 100 * x, 1, "%") if RULE.get(k, ("", 0))[1] else rp.n(x, 1)
    table = [[RULE.get(x["metric"], (x["metric"], 0))[0], f"{'at least' if '>' in x['op'] else 'at most'} {show(x['metric'], x['limit'])}",
              rp.NA if x["result"].startswith("n/a") else show(x["metric"], x["value"]), "not used for banks" if x["result"].startswith("n/a") else x["result"]] for x in c["rules"]]
    if ok:
        table.append(["Price against base value", "at most the base value", num(c["price"]), "pass" if c["price"] <= c["base"] else "fail"])
    P = lambda k: pct(v.get(k), 1)
    asm = [("Method", esc(c["valuation_model"] or "n/a")), ("Beta", f"{rp.n(c['beta'], 2)}, shrunk toward 1 from {rp.n(c['beta_raw'], 2)}"), ("Cost of equity", P("cost_of_equity"))]
    if "wacc" in v:
        asm += [("Discount rate", P("wacc")), ("Cost of debt", f"{P('cost_of_debt')}, {esc(v['cost_of_debt_source'])}"), ("Growth in year 1", f"{P('start_growth')} (past {P('historical_revenue_cagr')})"),
                ("Growth the price implies", P("implied_start_growth")), ("Value beyond the forecast", pct(v.get("terminal_share_of_ev")))]
    elif "roe_median" in v:
        asm += [("Median return on equity", P("roe_median")), ("Book value a share", num(v["book_value_per_share"]))]
    asm += [("Base value at the raw beta", num(c["raw_beta_base"])), ("F-score, available signals", esc(c["f_score"])), ("Altman Z", rp.n(c["altman_z"], 1)), ("Fiscal years", str(len(c["periods"] or [])))]
    flags = '<ul class="dotl warn">' + "".join(f"<li>{esc(x).replace(' -', ' −')}</li>" for x in a["flags"]) + "</ul>" if a["flags"] else ""
    return (f'<article class="co"><div class="chead"><h3>{esc(c["symbol"])} <span class="na">{esc(c["sector"] or "")}</span></h3>{tag(a["overall"], "Screen: " + a["overall"].lower())}</div>'
            f'<div class="four">{"".join(f"<div><span>{n}</span>{tag(a[k], a[k].capitalize())}</div>" for k, n in AREAS.items())}</div>{graph}<p>{say}</p>{flags}'
            f'<details><summary>Rules and assumptions</summary><div class="rp">{rp.table(["Rule", "Needs", "Has", "Result"], table, (0, 1, 3))}</div><dl class="rec">'
            + "".join(f"<dt>{x}</dt><dd>{y}</dd>" for x, y in asm) + f'</dl><p class="mut">Price of {esc(str(c["price_date"]))}.</p></details></article>')


def companies(f: Row, cfg: Row) -> str:
    v, mos, n = cfg["valuation"], cfg["margin_of_safety"], sum((c.get("a") or {}).get("overall") == "PASS" for c in f["rows"])
    good, cheap = (", ".join(c["symbol"] for c in f["rows"] if (c.get("a") or {}).get(k) == "PASS") or "none" for k in ("quality", "valuation"))
    return (f'<p class="lead">{n or "None"} of {len(f["rows"])} companies pass{"es" if n == 1 else ""} every check.</p><p>Good business quality: {good}. Price at or below the base value: {cheap}. '
            "A good company at a high price is not the same as a good investment.</p>"
            f'<div class="cos">{"".join(company(c, mos) for c in f["rows"])}</div><p class="mut">Model values rest on assumptions and are not price targets: equity risk premium {pct(v["equity_risk_premium"], 1)}, '
            f'risk-free rate {pct(f.get("risk_free"), 2)} ({esc(f.get("risk_free_source") or "n/a")}), long-run growth {pct(v["terminal_growth"], 1)}, {v["forecast_years"]}-year forecast. '
            f"Bear and bull shift growth by {pct(v['scenario_growth_shift'])} and the discount rate by {pct(v['scenario_wacc_shift'])}. Banks use return on equity and book value instead of cash flow. "
            "Financial health of banks is not tested, because capital ratios are not in the data.</p>")


# ------------------------------------------------------------------ 7. forecast record and 9. data checks
def record(fx: Row) -> str:
    names, rows = {v["symbol"]: v for v in fx["views"]}, []
    for r in reversed((fx["live"].get("log") or [])[-200:]):
        v = names.get(r["symbol"])
        if v is None:
            continue
        g, a = r.get("direction"), r["actual"]
        err = rp.NA if a is None else rp.n(100 * abs(a - r["median"]), 0, " bp") if r["unit"] == "yield" else rp.n(100 * abs(a / r["median"] - 1), 2, "%")
        rows.append([f"<span class='nw'>{pd.Timestamp(r['recorded_utc']).tz_convert(WIB):%d %b %Y, %H.%M}</span>", f"<b>{esc(v['name'])}</b>", fv.horizon(v, r["horizon"]), esc(r["model_version"]), pct(r["p_up"]),
                     f"{pct(g['down'])} / {pct(g['flat'])} / {pct(g['up'])}" if g else rp.NA, f"<span class='nw'>{rp.n(r['range80'][0], v['dec'])} to {fv.fmt(v, r['range80'][1])}</span>" if r["range80"] else rp.NA,
                     f"<span class='nw'>{pd.Timestamp(r['target']):%d %b %Y}</span>", "pending" if a is None else fv.fmt(v, a), err])
    out = fv.live(fx)
    if rows:
        out += (f"<details><summary>The {len(rows)} latest recorded forecasts</summary><div class='rp scroll tall'>" + rp.table(
            ["Recorded, WIB", "Market", "Horizon", "Version", "Rise", "Fall / flat / rise", "80% range", "Due", "Actual", "Error"], rows, (0, 1, 2, 3, 7)) + "</div></details>")
    return out


def quality_table(Q: list[dict[str, str]]) -> str:
    order, words = {"GAP": 0, "CHECK": 1, "OK": 2}, {"OK": "Fine", "CHECK": "Use with care", "GAP": "Missing"}
    return (f'<p class="lead">{sum(x["status"] == "OK" for x in Q)} of {len(Q)} checks are fine.</p><div class="scroll"><table class="dq"><tbody>'
            + "".join(f'<tr><td>{tag(x["status"], words[x["status"]])}</td><td class="l"><b>{esc(x["name"])}</b></td><td class="wrap">{esc(x["detail"])}</td></tr>'
                      for x in sorted(Q, key=lambda x: order[x["status"]])) + "</tbody></table></div>")
