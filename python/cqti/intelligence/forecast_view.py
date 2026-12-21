"""Forecast and decision blocks for the dashboard and the PDF. Shows only what `forecasts` computed."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from models.forecasting import CANDIDATES, TRENDS

from . import report as rp
from .events import REACTION, WIB
from .fmt import esc
from .forecasts import EVENT_COL, GROUP, LABEL, cases
from .scenarios import rounded

Row = dict[str, Any]


def fmt(v: Row, x: float | None) -> str:
    return rp.n(x, v["dec"], "%" if v["unit"] == "yield" else "")


def prob(x: float | None) -> str:
    return rp.n(None if x is None else 100 * x, 0, "%")


def move(v: Row, f: Row, dec: int = 1) -> str:
    """Expected move: percent for prices, basis points for yields."""
    return rp.delta(100 * f["mean_level_change"], 0, " bp", False) if v["unit"] == "yield" else rp.delta(100 * f["mean_move"], dec, "%", False)


def span(v: Row, h: int, lv: str) -> str:
    f = v["forecast"].get(h)
    if f is None or lv not in f["publish"]:
        return rp.NA
    a, b = f["interval"][lv]
    return f"<span class='nw'>{rp.n(a, v['dec'])} to {fmt(v, b)}</span>"


def call(c: str) -> str:
    return f'<span class="tag {"w" if c in ("WAIT", "NO TRADE") else ""}">{c}</span>'


def wib(t: pd.Timestamp) -> str:
    x = t.tz_convert(WIB)
    return f"{x:%a} {x.day} {x:%b}, {x:%H.%M}"


def bar(p: dict[str, float]) -> str:
    r = rounded(p)
    return '<div class="pbar">' + "".join(f'<i class="{k}" style="flex:{max(r[k], 10)}">{r[k]}%</i>' for k in ("bear", "base", "bull")) + "</div>"


def horizon(v: Row, h: int) -> str:
    names = {1: "1 day", 5: "1 week", 10: "2 weeks", 20: "1 month", 7: "1 week", 14: "2 weeks", 30: "1 month"}
    return names.get(h, f"{h} days")


# ------------------------------------------------------------------ decision and weekly outlook
def decision_table(fx: Row, m: Row, T: Any, lean: bool = True) -> str:
    weekly, words, rows = {f["symbol"]: f for f in m["forecasts"]}, m["analyst"].get("lean") or {}, []
    for v in fx["views"]:
        d, f, w = v["decision"], v["forecast"].get(v["main"]), weekly.get(v["symbol"])
        has = w and "prob" in w
        lv = "<br>".join(f"{a} {rp.n(d[k], 2)}" for a, k in (("stop", "stop"), ("target", "target")) if d[k]) or "None"
        row = [f"<b class='nw'>{esc(v['name'])}</b><br><span class='na nw'>{esc(str(v['regime']['trend']))}</span>", call(d["call"]), fmt(v, v["spot"]),
               prob(f and f["p_up"]), move(v, f) if f else rp.NA, span(v, v["main"], "0.8"), bar(w["prob"]) if has else rp.NA,
               f"<span class='nw'>below {fmt(v, w['lower'])}</span><br><span class='na nw'>{esc(w['lower_label'])}</span>" if has else rp.NA,
               f"<span class='nw'>above {fmt(v, w['upper'])}</span><br><span class='na nw'>{esc(w['upper_label'])}</span>" if has else rp.NA, lv]
        if lean:
            x = words.get(v["symbol"])
            row.append(f"<b>{esc(x['view'])}.</b> {T(x['why'])}" if x else rp.NA)
        rows.append(row)
    head = ["Market, trend", "Decision", "Last close", "Chance of a rise", "Average move", "80% range", "Bearish, base, bullish", "Bearish means", "Bullish means", "Entry levels"]
    return rp.table(head + (["<span style='display:block;min-width:150px'>Our lean (judgement)</span>"] if lean else []), rows, (0, 1, 6, 7, 8, 9, 10))


def reading(fx: Row, m: Row) -> list[tuple[str, str]]:
    """The conclusion as label and sentence. Direction is named only when a Supported model gives it."""
    C, V = fx["conclusion"], fx["views"]
    up = [v for v in V if (f := v["forecast"].get(v["main"])) and f["source"] != "history"]
    trend = ", ".join(f"{n} {k.lower()}" for k, n in C["trend"].items() if n)
    ev = [e for e in m["ahead"] if e["importance"] == 3][:3]
    closest = [(t, v) for v in V for t in v["tests"] if t["grade"] == "Weak"]
    strong = (", ".join(f"{v['name']} ({horizon(v, t['horizon'])})" for v in V for t in v["tests"] if t["grade"] == "Supported")
              or "None" + (". Closest, graded weak: " + ", ".join(f"{v['name']} {horizon(v, t['horizon'])}" for t, v in closest[:4]) if closest else ""))
    direction = ("; ".join(f"{v['name']} {'up' if v['forecast'][v['main']]['p_up'] > .5 else 'down'}" for v in up) if up else
                 "No tested model can name one. The chances shown only reflect past drift and today's volatility")
    act = C["calls"]["BUY"] + C["calls"]["SELL"]
    return [("Market regime", f"{m['stance'][0]}, {m['regime'].lower()}. Trends across the {len(V)} markets: {trend}."), ("Most likely direction", direction + "."),
            ("Strongest validated signals", strong + "."),
            ("Events to watch", "; ".join(f"{e['name']} ({wib(e['time'])} WIB)" for e in ev) + "." if ev else "No major release is scheduled."),
            ("Key risks", ", ".join(r["name"].lower() for r in m["risks"][:3]).capitalize() + "."),
            ("Conclusion", f"Act only on {', '.join(act)}, within the sizes shown." if act else
             "Keep existing positions within your own risk limits and open nothing new on these signals. Use the ranges to judge how far prices can move.")]


# ------------------------------------------------------------------ one market
def scenario_cards(v: Row, w: Row | None, fx: Row, m: Row) -> str:
    if not w or "prob" not in w:
        return f'<p class="mut">No scenario probabilities: {esc(w["test"]["reason"]) if w else "this market is not in the weekly test"}.</p>'
    p, c, out = rounded(w["prob"]), cases(v["symbol"], w, fx["drivers"], m["ahead"]), ""
    for k, name, rule in (("bull", "Bullish", f"Close above {fmt(v, w['upper'])}"), ("base", "Base case", f"Close from {fmt(v, w['lower'])} to {fmt(v, w['upper'])}"),
                          ("bear", "Bearish", f"Close below {fmt(v, w['lower'])}")):
        r = w["scenario_range"][k]
        out += (f'<div class="case {k}"><h3>{name} <b>{p[k]}%</b></h3><p>{rule}. If so, usually {rp.n(r[0], v["dec"])} to {fmt(v, r[1])}.</p>' if r else
                f'<div class="case {k}"><h3>{name} <b>{p[k]}%</b></h3><p>{rule}.</p>')
        out += "<dl>" + "".join(f"<dt>{a}</dt><dd>{esc(c[k][b])}</dd>" for a, b in (("Assumes", "assume"), ("Catalyst", "catalyst"), ("Wrong if", "wrong"))) + "</dl></div>"
    return (f'<div class="cases">{out}</div><p class="mut">Close on {pd.Timestamp(w["target"]):%d %B}. The percentages and price ranges are model output and total 100%. '
            "Assumptions and catalysts are our judgement.</p>")


def outputs(v: Row, closes: bool = True) -> str:
    """Three separate answers: direction, price range, and target before stop. Each with its record since 2021.

    `closes`: show the target and stop table from past closes. The page with simulated paths shows that one instead."""
    H = [h for h in v["horizons"] if h in v["forecast"]]
    when = lambda h: f"<b>{horizon(v, h)}</b><br><span class='na nw'>{pd.Timestamp(v['forecast'][h]['target']):%d %b}</span>"
    A, B, C, p = [], [], [], v["plan"]
    for h in H:
        f, s, q = v["forecast"][h], v["scores"][h], v["barrier"].get(h) or {}
        d, r, c = f["direction"], s.get("direction") or {}, s["coverage"]
        g = lambda x: f"{prob(x['down'])} / {prob(x['flat'])} / {prob(x['up'])}"
        A.append([when(h), bar({"bear": d["down"], "base": d["flat"], "bull": d["up"]}), g(r["forecast"]) if r.get("forecast") else rp.NA, g(r["observed"]) if r.get("observed") else rp.NA,
                  f"{rp.n(r.get('brier'), 3)} / {rp.n(r.get('brier_even'), 3)}"])
        vol = rp.n(f["volatility"] * 100, 0, " bp") if v["unit"] == "yield" else rp.n(f["volatility"] * 100, 1, "%")
        held = " / ".join(prob(c.get(k)) for k in ("0.5", "0.8", "0.95"))
        B.append([when(h), fmt(v, f["median"]), move(v, f), vol, *(span(v, h, k) for k in ("0.5", "0.8", "0.95")), held])
        o = (lambda k, w: prob((q.get(w) or {}).get(k)))
        C.append([when(h), prob(q.get("target_first")), prob(q.get("stop_first")), prob(q.get("neither")), f"{o('target_first', 'forecast')} / {o('target_first', 'observed')}",
                  f"{o('stop_first', 'forecast')} / {o('stop_first', 'observed')}", rp.delta(100 * q["payoff"], 2) if q else rp.NA])
    src = "Past moves scaled to today's volatility" if all(v["forecast"][h]["source"] == "history" for h in H) else "A tested model where one passed, otherwise past moves"
    dist = rp.n(100 * p["distance"], 1, "%")
    third = f'''<h3 class="grp">C. Target or stop: which comes first?</h3><div class="rp scroll">{rp.table(["Within", "Target first", "Stop first", "Neither", "Target first, forecast / happened", "Stop first, forecast / happened", "Average result"], C)}</div>
<p class="mut">For a long position in {esc(v["meta"]["trade"])} from today's close: target {rp.n(100 * p["distance"] * p["reward_risk"], 1, "%")} up, stop {dist} down, measured on daily closes. Average result is after double costs. A lower Brier score is better.</p>'''
    return (f'''<h3 class="grp">A. Direction: will it fall, stay flat or rise?</h3><p class="mut">{src}. These shares carry past drift, not a view on direction.</p>
<div class="rp scroll">{rp.table(["Horizon", "Fall, flat, rise", "Forecast since 2021", "Happened since 2021", "Brier score / even thirds"], A, (0, 1))}</div>
<h3 class="grp">B. Price range: how far can it move?</h3><div class="rp scroll">{rp.table(["Horizon", "Middle", "Average move", "Volatility", "50% range", "80% range", "95% range", "Held since 2021, 50 / 80 / 95%"], B)}</div>''' + (third if closes else '<p class="mut">A lower Brier score is better. The chances of reaching a target before a stop are in <a href="#barriers">Scenarios</a>.</p>'))


def detail_rows(v: Row, fx: Row, m: Row) -> str:
    """Every field of the decision record. Empty fields say why they are empty."""
    d, K, f = v["decision"], fx["cfg"]["decision"], v["forecast"].get(v["decision"]["horizon"]) or v["forecast"].get(v["main"])
    live = d["entry"] is not None
    tr = next((t for t in v["tests"] if t["horizon"] == d["horizon"]), {})
    sel = next((r for r in tr.get("rows") or [] if r["model"] == tr.get("selected")), None)
    dr = [x for x in fx["drivers"] if x["effect"][v["symbol"]]]
    sup, hurt = ([x["name"].lower() for x in dr if x["effect"][v["symbol"]] == s] for s in (1, -1))
    end = pd.Timestamp(f["target"], tz="UTC") + pd.Timedelta(days=1) if f else m["generated"]
    ev = [e["name"] for e in m["ahead"] if e["time"] <= end][:3]
    rows = [("Instrument", esc(v["meta"]["trade"]) + (" (falls when the yield rises)" if v["trade_side"] < 0 else "")), ("Horizon", horizon(v, d["horizon"])),
            ("Predicted direction", "None: no model passed" if not f or f["source"] == "history" else ("Up" if f["p_up"] > .5 else "Down")),
            ("Chance of a rise", f"{prob(f['p_up'])}, from {"past prices scaled to today's volatility" if f["source"] == "history" else LABEL[f["source"]]}" if f else rp.NA), ("Average move", move(v, f) if f else rp.NA),
            ("Uncertainty", f"80% range {span(v, d['horizon'], '0.8')}"), ("Entry", esc(d["entry"] or "None. A model must first pass every test.")),
            ("Stop", f"{rp.n(d['stop'], 2)}" if live else f"Method: {K['stop_atr']} times the {K['atr_bars']}-day average range, now {rp.n(100 * v['stop_pct'], 1, '%')} of price"),
            ("Target", f"{rp.n(d['target'], 2)}" if live else f"Method: {K['reward_risk']} times the stop distance"),
            ("Reward to risk", f"{d['reward_risk']}, payoff {rp.n(100 * d['bracket_payoff'], 2, '%')} after costs" if live else f"{v['plan']['reward_risk']:g} to 1 by design. No tested edge supports it"),
            ("If you already hold it", f"{d['existing']}. {esc(d['existing_why'])}"), ("Largest size allowed", rp.n(100 * d["max_size"], 0, "%") + ("" if live else " (no approved position)")),
            ("Technical evidence", f"{v['regime']['trend']}, {v['regime']['vol']} volatility. Best model before 2021: {LABEL[tr['selected']]}, "
             f"then {'better' if sel['test']['gain'] > 0 else 'worse'} than the base rate (p {rp.n(sel['test']['p'], 2)}). Grade: {tr['grade'].lower()}" if sel else "Too little data to test a model"),
            ("Macro evidence (judgement)", (f"Helped by {', '.join(sup)}. " if sup else "Nothing clearly helps. ") + (f"Held back by {', '.join(hurt)}." if hurt else "")),
            ("Catalysts", esc("; ".join(ev)) or "No major release in the window"),
            ("What would change this", "The model stops pointing this way, or the stop is hit" if live else "A model that passes all six tests, and approved risk limits")]
    return "<dl class='rec'>" + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in rows) + "</dl>"


def driver_table(v: Row, fx: Row) -> str:
    sign = {1: '<span class="u">▲ Helps</span>', -1: '<span class="d">▼ Weighs</span>', 0: '<span class="n">– Neutral</span>'}
    if v["unit"] == "yield" or v["symbol"] == "DX-Y.NYB":
        sign = {1: '<span class="u">▲ Lifts</span>', -1: '<span class="d">▼ Lowers</span>', 0: '<span class="n">– Neutral</span>'}
    mac = next((r for t in v["tests"] if t["horizon"] == v["main"] for r in t["rows"] if r["model"] == "macro"), None)
    note = (f"These arrows are our judgement. The macro model was tested on its own: since 2021 it was {'better' if mac['test']['gain'] > 0 else 'worse'} than the base rate "
            f"at one week (p {rp.n(mac['test']['p'], 2)}), so macro data {'is not proven to' if mac['test']['p'] > .05 else 'may'} improve this forecast." if mac else "")
    return rp.table(["Driver", "Now", "Effect", "Why"], [[f"<b>{esc(d['name'])}</b>", esc(d["observed"]), f"<span class='nw'>{sign[d['effect'][v['symbol']]]}</span>", esc(d["how"])]
                                                          for d in fx["drivers"]], (0, 1, 2, 3)) + f'<p class="mut">{note}</p>'


def event_rows(v: Row, m: Row, T: Any) -> str:
    end = pd.Timestamp(v["forecast"][v["horizons"][-1]]["target"], tz="UTC") + pd.Timedelta(days=1)
    rows = []
    for i, e in enumerate([e for e in m["ahead"] if e["time"] <= end], 1):
        how = rp.NA
        if e["kind"] in REACTION:
            w, s = REACTION[e["kind"]][0], REACTION[e["kind"]][1 + EVENT_COL[v["symbol"]]]
            how = f"{esc(w)}: " + {"+": '<span class="u">▲ up</span>', "-": '<span class="d">▼ down</span>', "0": "no usual effect"}[s]
        rows.append([str(i), f"<span class='nw'>{wib(e['time'])}</span>", f"<b>{esc(e['name'])}</b><br><span class='na'>{T(e['source'])}, {esc(e['status'])}</span>",
                     rp.dots(e["importance"]), T(str(e["consensus"])) if e["consensus"] else "n/a", how])
    return rp.table(["No.", "WIB", "Event", "Weight", "Consensus", "Usual first effect"], rows, (0, 1, 2, 3, 5)) if rows else '<p class="mut">No major release on this timeline.</p>'


def votes(v: Row) -> str:
    """Every model's current chance of a rise at one week, against the base rate."""
    M = v["models"][v["main"]]
    now, base = M["now"], M["base"]
    if not now:
        return '<p class="mut">Too little data to train the models.</p>'
    W, L, R = 340, 150, 296
    xs = [now[k] for k in CANDIDATES if now.get(k) is not None and math.isfinite(now[k])]
    half = max(0.1, *(abs(x - .5) for x in [*xs, base])) * 1.05
    X = lambda p: L + (p - .5 + half) / (2 * half) * (R - L)
    out, y = [f'<line x1="{X(.5):.1f}" x2="{X(.5):.1f}" y1="12" y2="{len(xs) * 15 + 18}" stroke="var(--axis)"/>', rp._t(X(.5), 8, "50%", anchor="middle"),
              f'<line x1="{X(base):.1f}" x2="{X(base):.1f}" y1="12" y2="{len(xs) * 15 + 18}" stroke="var(--s2)" stroke-dasharray="3 3"/>'], 24
    for k in CANDIDATES:
        p = now.get(k)
        if p is None or not math.isfinite(p):
            continue
        out += [rp._t(0, y + 3, LABEL[k], "k"), f'<circle cx="{X(p):.1f}" cy="{y}" r="4" fill="var(--s1)" stroke="var(--surf,var(--card))"/>', rp._t(R + 8, y + 3, f"{100 * p:.0f}%", "k")]
        y += 15
    up = sum(p > base for p in xs)
    return (f"{rp._svg(W, y, out, 'Chance of a rise by model')}<p class='mut'>{up} of {len(xs)} models are above the base rate of {prob(base)} (dashed), "
            f"{len(xs) - up} at or below it. None of them sets the forecast unless it passed the tests.</p>")


def market_panel(v: Row, w: Row | None, fx: Row, m: Row, T: Any, extra: Any = None) -> str:
    s = v["scores"][v["main"]]
    cov = ", ".join(f"{100 * float(k):.0f}% range held {prob(x)}" for k, x in s["coverage"].items()) or "too little history to test"
    live = f"Central forecast error is {rp.n(s['mae_ratio'], 2)} times that of assuming no change." if "mae_ratio" in s else ""
    return f"""<div class="fpanel" data-s="{esc(v['symbol'])}" hidden>
<div class="chead"><h3 class="ftitle">{esc(v['name'])}: {v['decision']['call']}</h3><div class="row frange"><button data-k="1">1 week</button><button data-k="3">1 month</button>{'<button data-k="live">Live</button>' if v["symbol"] in live_symbols(m) else ""}</div></div>
<p class="mut">{esc(v['decision']['why'])}</p><div class="live" hidden></div><div class="fkey"></div><div class="ch fan"></div>
<p class="mut fnote">Solid: closes. Dashed: the middle of the forecast. Shaded: ranges. Numbers mark the events listed below. Test since 2021: {cov}. {live}</p>
<h3 class="grp">Next week: three scenarios</h3>{scenario_cards(v, w, fx, m)}
{outputs(v, extra is None)}
{extra(v, fx) if extra else ""}
<div class="two"><div><h3 class="grp">Decision record</h3>{detail_rows(v, fx, m)}</div><div><h3 class="grp">Do the models agree? Chance of a rise in one week</h3><div class="rp small">{votes(v)}</div>
<h3 class="grp">Forecast against outcome, last 60 weeks (replay)</h3><div class="ch rep"></div><p class="mut">Band: the 80% range set one week earlier. Dots: what happened. This replays the method on past data. It is not a live record.</p></div></div>
<h3 class="grp">How the economy reaches this market</h3><div class="rp scroll">{driver_table(v, fx)}</div>
<h3 class="grp">Events on this timeline</h3><div class="rp scroll">{event_rows(v, m, T)}</div></div>"""


def forecast(fx: Row, m: Row, T: Any, extra: Any = None) -> str:
    weekly = {f["symbol"]: f for f in m["forecasts"]}
    return '<div class="row" id="ftabs"></div>' + "".join(market_panel(v, weekly.get(v["symbol"]), fx, m, T, extra) for v in fx["views"])


def live_symbols(m: Row) -> Row:
    return (m.get("live_charts") or {}).get("symbols") or {}


def payload(fx: Row, m: Row) -> Row:
    """Only what the charts need."""
    last = max(pd.Timestamp(v["fan"]["dates"][-1], tz="UTC") for v in fx["views"]) + pd.Timedelta(days=1)
    return {"views": [{k: v[k] for k in ("symbol", "name", "dec", "unit", "spot", "horizons", "fan", "history", "replay")}
                      | {"plan": {k: v["plan"][k] for k in ("trigger", "invalidation")}, "publish": {h: f["publish"] for h, f in v["forecast"].items()}, "call": v["decision"]["call"]} for v in fx["views"]],
            "events": [{"date": f"{e['time']:%Y-%m-%d}", "when": wib(e["time"]), "name": e["name"], "importance": e["importance"]} for e in m["ahead"] if e["time"] <= last],
            "live": m.get("live_charts")}


# ------------------------------------------------------------------ evidence
def _cell(x: float | None, peak: float, text: str, tip: str) -> str:
    if x is None or not math.isfinite(x):
        return '<td><span class="n">–</span></td>'
    c = "upbg" if x >= 0 else "downbg"
    return f'<td><span tabindex="0" style="background:rgba(var(--{c}),{min(abs(x) / peak, 1) * .62:.2f})" data-tip="{esc(tip)}">{text}</span></td>'


def _line(a: str, b: str) -> str:
    return f"<div><span>{a}</span><span>{b}</span></div>"


def model_heat(fx: Row) -> str:
    """t-statistic of each model's gain over the base rate, one week ahead, since 2021."""
    V, out = fx["views"], ""
    short = {"^GSPC": "S&P 500", "^NDX": "Nasdaq", "^DJI": "Dow", "BTC-USD": "Bitcoin", "ETH-USD": "Ether", "GC=F": "Gold", "CL=F": "Crude", "DX-Y.NYB": "Dollar", "US10Y": "10-year"}
    for k in (*CANDIDATES, "history"):
        cells = ""
        for v in V:
            t = next((t for t in v["tests"] if t["horizon"] == v["main"]), {})
            r = next((r for r in t.get("rows") or [] if r["model"] == k), None)
            if r is None:
                cells += _cell(None, 1, "", "")
                continue
            a, s = r["test"], t["selected"] == k
            cells += _cell(a["t"], 3, rp.n(a["t"], 1) + (" ●" if s else ""), f"<b>{esc(v['name'])}: {LABEL[k]}</b>" + _line("p against the base rate", rp.n(a["p"], 2))
                           + _line("Direction correct", prob(a.get("accuracy"))) + _line("Rose in the period", prob(a.get("always_up"))) + _line("Brier score", rp.n(a.get("brier"), 3))
                           + _line("Brier, base rate", rp.n(a.get("brier_base"), 3)) + _line("Sharpe, double costs", rp.n(r["money2x"]["sharpe"], 2)) + _line("Sharpe, holding", rp.n(t["hold2x"]["sharpe"], 2)))
        out += f"<tr><td>{LABEL[k]} <em>{GROUP[k]}</em></td>{cells}</tr>"
    return f'<table class="heat"><thead><tr><th></th>{"".join(f"<th class=c>{short[v["symbol"]]}</th>" for v in V)}</tr></thead><tbody>{out}</tbody></table>'


def regime_heat(fx: Row) -> str:
    T = {(r["model"], r["regime"]): r for r in fx["study"]["regime_table"]}
    cols = [*TRENDS, "high", "low"]
    names = {"high": "High volatility", "low": "Low volatility"}
    body = "".join(f"<tr><td>{LABEL[k]}</td>" + "".join(_cell((r := T.get((k, c))) and r["t"], 3, rp.n(r["t"], 1) if r else "", f"<b>{LABEL[k]}</b>" + _line(names.get(c, c), f"{r['n']} days" if r else ""))
                                                        for c in cols) + "</tr>" for k in CANDIDATES)
    return f'<table class="heat slim"><thead><tr><th></th>{"".join(f"<th class=c>{names.get(c, c)}</th>" for c in cols)}</tr></thead><tbody>{body}</tbody></table>'


def calibration_chart(fx: Row, w: int = 340, h: int = 250) -> str:
    """Forecast chance against how often prices rose."""
    C, x0, y0 = fx["study"]["calibration"], 40, h - 34
    S = lambda v: (v - .2) / .6
    X, Y = (lambda v: x0 + S(v) * (w - x0 - 14)), (lambda v: y0 - S(v) * (y0 - 12))
    out = [f'<line x1="{X(.2)}" y1="{Y(.2)}" x2="{X(.8):.1f}" y2="{Y(.8):.1f}" stroke="var(--axis)" stroke-dasharray="4 3"/>']
    for g in (.2, .4, .6, .8):
        out += [f'<line x1="{x0}" x2="{w - 14}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="var(--line)"/>', rp._t(x0 - 6, Y(g) + 3, f"{g:.0%}", anchor="end"), rp._t(X(g), y0 + 14, f"{g:.0%}", anchor="middle")]
    for k, c in (("history", "var(--s1)"), ("selected", "var(--s2)")):
        for r in C.get(k, []):
            tip = f"<b>{'Published method' if k == 'history' else 'Best model before 2021'}</b>" + _line("Forecast", prob(r["forecast"])) + _line("Happened", prob(r["observed"])) + _line("Forecasts", f"{r['n']:,}")
            x, y = (min(max(r[a], .2), .8) for a in ("forecast", "observed"))
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="5" fill="{c}" stroke="var(--surf,var(--card))" stroke-width="1.5" tabindex="0" data-tip="{esc(tip)}"/>')
    out.append(rp._t((x0 + w) / 2, h - 4, "Forecast chance of a rise", anchor="middle"))
    return rp._svg(w, h, out, "Forecast chance of a rise against observed frequency")


def test_table(fx: Row) -> str:
    rows = []
    for v in fx["views"]:
        for t in v["tests"]:
            r = next((r for r in t["rows"] or [] if r["model"] == t["selected"]), None)
            if r is None:
                rows.append([esc(v["name"]), horizon(v, t["horizon"]), "Too little data", *[rp.NA] * 14, esc(t["grade"])])
                continue
            a, b, c = r["test"], r["money2x"], r["money"]
            rows.append([esc(v["name"]), horizon(v, t["horizon"]), LABEL[t["selected"]], rp.n(a["p"], 3), prob(a["accuracy"]), prob(a["always_up"]), prob(a["precision"]), prob(a["recall"]),
                         rp.n(a["brier"], 3), rp.n(a["brier_base"], 3), rp.n(a["log_loss"], 3), prob(a["calibration_error"]), f"{rp.n(c['sharpe'], 2)} / {rp.n(b['sharpe'], 2)}",
                         rp.n(t["hold2x"]["sharpe"], 2), rp.n(b["profit_factor"], 2), rp.n(t["dsr"], 2), prob(t["pbo"]), esc(t["grade"])])
    return rp.table(["Market", "Horizon", "Selected before 2021", "p", "Direction correct", "Rose", "Precision", "Recall", "Brier", "Base rate Brier", "Log loss", "Calibration error",
                     "Sharpe, 1x / 2x costs", "Holding", "Profit factor", "Deflated Sharpe", "Overfitting", "Grade"], rows, (0, 1, 2, 17))


def more_scores(fx: Row) -> str:
    """Confusion counts and payoff figures of the selected models at one week."""
    rows = []
    for v in fx["views"]:
        t = next((t for t in v["tests"] if t["horizon"] == v["main"]), {})
        r = next((r for r in t.get("rows") or [] if r["model"] == t["selected"]), None)
        if r:
            a, b = r["test"], r["money2x"]
            rows.append([esc(v["name"]), LABEL[t["selected"]], *(f"{a[k]:,}" for k in ("tp", "fp", "tn", "fn")), rp.n(1e4 * b["expected_value"], 1), rp.n(b["sortino"], 2),
                         rp.n(100 * b["max_drawdown"], 0, "%"), prob(b["in_market"])])
    return rp.table(["Market", "Model", "Rise called, rose", "Rise called, fell", "Fall called, fell", "Fall called, rose", "Return a day, bp", "Sortino", "Deepest fall", "Time in market"], rows, (0, 1))


def best_table(fx: Row) -> str:
    """Highest gain in the test period by market. Hindsight, so not a recommendation."""
    rows = []
    for v in fx["views"]:
        t = next((t for t in v["tests"] if t["horizon"] == v["main"]), {})
        c = [r for r in t.get("rows") or [] if r["model"] in CANDIDATES]
        if c:
            r = max(c, key=lambda r: r["test"]["gain"])
            rows.append([esc(v["name"]), LABEL[t["selected"]] if t["selected"] else rp.NA, LABEL[r["model"]], rp.n(r["test"]["p"], 2), "Yes" if r["test"]["gain"] > 0 else "No"])
    return rp.table(["Market", "Best before 2021", "Best since 2021", "p", "Better than the base rate"], rows, (0, 1, 2, 4))


def coverage_table(fx: Row) -> str:
    rows = []
    for v in fx["views"]:
        s = v["scores"][v["main"]]
        c, t = s["coverage"], s["touch"]
        rows.append([esc(v["name"]), *(prob(c.get(k)) for k in ("0.5", "0.8", "0.95")), rp.n(s.get("mae_ratio"), 3), f"{prob(t['up_forecast'])} / {prob(t['up_observed'])}", f"{prob(t['down_forecast'])} / {prob(t['down_observed'])}"])
    return rp.table(["Market", "50% range held", "80% range held", "95% range held", "Error against no change", "Upper level touched, forecast / actual", "Lower level touched, forecast / actual"], rows)


def trading(L: Row) -> str:
    """Net figures of recorded BUY and SELL calls. Without such calls there is nothing to measure."""
    t = L.get("trades") or {"n": 0}
    if not t["n"]:
        return "<p>Net result per trade, Sharpe ratio and deepest fall: n/a. No BUY or SELL has been recorded and settled.</p>"
    return (f"<p>{t['n']} settled BUY or SELL calls. Net result per trade {rp.n(100 * t['expectancy'], 2, '%')}, winners {prob(t['win_rate'])}, Sharpe ratio {rp.n(t['sharpe'], 2)}, "
            f"deepest fall {rp.n(100 * t['max_drawdown'], 1, '%')}.</p>")


def live(fx: Row) -> str:
    L = fx["live"]
    if not L["recorded"]:
        return '<p class="mut">No forecast is recorded yet.</p>'
    out = (f"<p><b>{L['recorded']} forecasts recorded, {L['scored']} with an outcome.</b> " + (f"The next one is due after the close of {pd.Timestamp(L['next']):%d %B %Y}." if L["next"] else "") + "</p>")
    if not L["scored"]:
        return out + ('<p class="mut">There is no live track record yet. Direction, Brier score, log loss, calibration, range coverage and net results appear here as outcomes arrive. '
                      'Each record is locked to the one before it, so a later change would be detected.</p>')
    row = lambda k, b: [esc(str(k)), str(b["n"]), prob(b["accuracy"]), prob(b["always_up"]), rp.n(b["brier"], 3), rp.n(b["mean_error"] * 100, 2, "%"), rp.n(b["no_change_error"] * 100, 2, "%"), prob(b["coverage"].get("0.8")),
                        rp.n(b["log_loss"], 3), rp.n(100 * b["calibration_gap"], 0, " points")]
    rows = [row("All", L["all"]), *(row(f"{k} day{'' if int(k) == 1 else 's'} ahead", b) for k, b in L["by_horizon"].items()), *(row(k, b) for k, b in L["by_regime"].items())]
    return out + '<div class="rp scroll">' + rp.table(["Group", "Forecasts", "Direction correct", "Rose", "Brier", "Mean error", "Error, no change", "80% range held", "Log loss", "Forecast minus actual rises"], rows) + "</div>" + trading(L) + (
        '<p class="mut">Fewer than 100 outcomes cannot separate skill from luck.</p>' if L["scored"] < 100 else "")


def evidence(fx: Row, side: str = "") -> str:
    """Model tests. `side` replaces the calibration chart when the page shows fuller calibration elsewhere."""
    C, more = fx["conclusion"], lambda t, b: f"<details><summary>{t}</summary><div class='rp scroll'>{b}</div></details>"
    verdict = (f"{C['supported']} of {C['tests']} tests passed. " + ("No model earns the right to drive a decision." if not C["supported"] else "Only those models can drive a decision."))
    side = side or ("<h3 class='grp'>Can the chances be trusted?</h3><div class='key'><span><i class='box' style='background:var(--s1)'></i>Published method</span>"
                    f"<span><i class='box' style='background:var(--s2)'></i>Models chosen before 2021</span></div><div class='rp small'>{calibration_chart(fx)}</div><p class='mut'>Points on the line are well calibrated. One week ahead, since 2021.</p>")
    return (f'<h3 class="grp">Forecast models: are they better than the base rate?</h3><p>{verdict}</p><div class="scroll">{model_heat(fx)}</div>'
            '<p class="mut">One week ahead, since 2021. Each cell is a t-statistic: green is better than simply using the past share of rising weeks, red is worse. About 2 or more would suggest skill. '
            "● marks the model chosen on data before 2021, the only one that counts as a test. The others are for information.</p>"
            f'<div class="two"><div><h3 class="grp">Models by market regime</h3><div class="scroll">{regime_heat(fx)}</div><p class="mut">All markets together, t-statistic since 2021. With {len(CANDIDATES) * 7} cells, '
            f"a few high values are expected by luck.</p></div><div>{side}</div></div>"
            + more(f"All {C['tests']} tests, with every score", test_table(fx)) + more("Hits, misses and payoff at one week", more_scores(fx))
            + more("Best model by market, with hindsight", best_table(fx)) + more("How often the ranges held", coverage_table(fx)))


# ------------------------------------------------------------------ static charts for the PDF
def fan_svg(v: Row, k: int = 1, w: int = 235, h: int = 122) -> str:
    """Small fan chart: closes, central path and the ranges that passed their coverage test."""
    H = v["horizons"][k]
    hist, F = v["history"]["y"][-(H * 4 if k > 1 else 40):], v["fan"]
    pub = [lv for lv in ("0.95", "0.8", "0.5") if lv in v["forecast"][H]["publish"]]
    n0, x1 = len(hist), w - 40
    vals = hist + [x for lv in pub for s in ("lo", "hi") for x in F[f"{s}{lv}"][:H]] + F["mid"][:H]
    lo, hi = min(vals), max(vals)
    X = lambda i: 2 + i / (n0 - 1 + H) * (x1 - 2)
    Y = lambda y: 6 + (hi - y) / ((hi - lo) or 1) * (h - 22)
    P = lambda ys, a: " L".join(f"{X(a + i):.1f} {Y(y):.1f}" for i, y in enumerate(ys))
    out, last = [], hist[-1]
    for lv in pub:
        up, dn = [last, *F[f"hi{lv}"][:H]], [last, *F[f"lo{lv}"][:H]]
        back = " L".join(f"{X(n0 - 1 + i):.1f} {Y(y):.1f}" for i, y in reversed(list(enumerate(dn))))
        out.append(f'<path d="M{P(up, n0 - 1)} L{back}Z" fill="var(--s1)" opacity="{ {"0.95": .14, "0.8": .2, "0.5": .28}[lv] }"/>')
    out += [f'<line x1="{X(n0 - 1):.1f}" x2="{X(n0 - 1):.1f}" y1="4" y2="{h - 16}" stroke="var(--axis)"/>', f'<path d="M{P(hist, 0)}" fill="none" stroke="var(--ink)" stroke-width="1.5"/>',
            f'<path d="M{P([last, *F["mid"][:H]], n0 - 1)}" fill="none" stroke="var(--s1)" stroke-width="1.6" stroke-dasharray="4 3"/>']
    if "0.8" in pub:
        out += [rp._t(x1 + 4, Y(F[f"{s}0.8"][H - 1]) + 3, rp.n(F[f"{s}0.8"][H - 1], v["dec"]), "k") for s in ("hi", "lo")]
    out += [rp._t(2, h - 3, f"{pd.Timestamp(v['history']['dates'][-n0]):%d %b}"), rp._t(x1, h - 3, f"{pd.Timestamp(F['dates'][H - 1]):%d %b}", anchor="end")]
    return rp._svg(w, h, out, f"{v['name']} forecast")


def pdf_pages(fx: Row, m: Row, T: Any) -> tuple[str, str]:
    C, L = fx["conclusion"], fx["live"]
    one = (f"<div><h2>CQTI investment decision and weekly outlook<small>{esc(C['headline'])}</small></h2><dl class='concl'>" + "".join(f"<dt>{a}</dt><dd>{esc(b)}</dd>" for a, b in reading(fx, m))
           + f"</dl></div><div>{decision_table(fx, m, T, lean=False)}<p class='src'>One week ahead. WAIT means no trade. Chances and ranges come from a model of past prices. Entry levels stay empty until a model "
           "passes every test and the risk engine approves.</p></div><div><h2>Macro drivers<small>Our judgement, not model output</small></h2>"
           + rp.table(["Driver", "Now", *[esc(v["name"].replace("US 10-year yield", "10-year").replace("Dollar index", "Dollar").replace("WTI crude", "Oil")) for v in fx["views"]]],
                      [[f"<b>{esc(d['name'])}</b>", esc(d["observed"]), *[{1: "<span class='up'>▲</span>", -1: "<span class='down'>▼</span>", 0: "·"}[d["effect"][v["symbol"]]] for v in fx["views"]]] for d in fx["drivers"]], (0, 1)) + "</div>")
    figs = "".join(f"<div><h3>{esc(v['name'])}</h3>{fan_svg(v)}</div>" for v in fx["views"] if v["main"] in v["forecast"])
    grades = {g: sum(t["grade"] == g for v in fx["views"] for t in v["tests"]) for g in ("Supported", "Weak", "No evidence", "Too little data")}
    two = (f"<div><h2>One-week forecast ranges<small>Dashed: middle of the forecast. Shaded: 50%, 80% and 95% ranges. Labels: 80%</small></h2><div class='g3'>{figs}</div></div>"
           f"<div class='g2'><div><h3>Can the chances be trusted?</h3>{calibration_chart(fx, 340, 220)}<p class='src'>First colour: published method. Second: models chosen before 2021. On the line is well calibrated.</p></div>"
           f"<div><h3>What the tests say</h3><p>{len(CANDIDATES)} models and combinations were tested on {len(fx['views'])} markets and four horizons. One model per market and horizon was chosen on data before 2021 and tested once on later data. "
           f"Result: {', '.join(f'{k.lower()} {n}' for k, n in grades.items() if n)}.</p>"
           f"<p style='margin-top:5px'>Live record: {L['recorded']} forecasts stored, {L['scored']} with an outcome. " + ("There is no live track record yet." if not L["scored"] else f"Direction was correct in {prob(L['all']['accuracy'])}.")
           + "</p><p style='margin-top:5px'>The test period was used in earlier CQTI work, so only the live record is untouched evidence. Economic surprises are not a model input, because no history of past consensus is available.</p></div></div>"
           f"<div><h3>How often the ranges held since 2021, one week ahead</h3>{coverage_table(fx)}</div>")
    return one, two


__all__ = ["evidence", "forecast", "payload", "pdf_pages"]
