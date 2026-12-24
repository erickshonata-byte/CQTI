"""The first page and the page of each market. Both only arrange results from the other modules, and link to their chapters."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from . import brief, desk
from . import desk_view as dv
from . import forecast_view as fv
from . import lab_view as lv
from . import plan_view as pv
from . import report as rp
from .fmt import esc

Row = dict[str, Any]
GROUP = "Market Intelligence"          # asset pages belong to this group in the menu


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().replace("&", "")).strip("-").replace("s-p", "sp")


def upper(x: str) -> str:
    return x[:1].upper() + x[1:]


def day(x: Any) -> str:
    t = pd.Timestamp(x)
    return f"{t.day} {t:%B}"


# ------------------------------------------------------------------ one market, four voices
def frame(v: Row, fx: Row, m: Row, R: Row, T: Any) -> str:
    """Observed data, model output, interpretation and implication for one market, with the reasons to trust them or not."""
    r, h = m["rows"][v["symbol"]], v["main"]
    f, d, pl, x = v["forecast"].get(h), v["decision"], v["plan"], (m["analyst"].get("lean") or {}).get(v["symbol"])
    u = {"%": "%", "bp": " bp"}.get(r["unit"], "")
    dd = 0 if r["unit"] == "bp" else 1
    seen = f"Close {fv.fmt(v, v['spot'])}, {rp.delta(r['w1'], dd, u)} in a week and {rp.delta(r['m1'], dd, u)} in a month. {v['regime']['trend']}, {v['regime']['vol']} volatility."
    M = v["models"].get(h) or {}
    model, trust = "Too little history for a forecast.", [("Data", f"close of {day(v['date'])}")]
    ok = sum(t["grade"] == "Supported" for t in v["tests"])
    if f:
        model = f"Chance of a rise in a week: {fv.prob(f['p_up'])}" + (f", against {fv.prob(M['base'])} in all past weeks" if M.get("base") is not None else "") + f". 80% range: {fv.span(v, h, '0.8')}."
        cov = v["scores"][h]["coverage"].get("0.8")
        trust += [("Model confidence", f"{'low, ' if not ok else ''}{ok or 'none'} of {len(v['tests'])} tests passed"), ("80% range held", f"{fv.prob(cov)} of the time since 2021"), ("Sample", f"{v['scores'][h]['n']:,} overlapping weeks"), ("Normal week", f"±{rp.n(100 * f['volatility'], 1, '%') if v['unit'] != 'yield' else rp.n(100 * f['volatility'] * v['spot'], 0, ' bp')}")]
    q = next((y for y in ((R.get("lab") or {}).get("disagreement") or {}).get("rows", []) if y["symbol"] == v["symbol"]), None)
    if q:
        side = lambda k: ", ".join(n.lower() for n, s in q["side"].items() if s == k) or "none"  # noqa: E731
        trust += [("Models pointing up", side(1)), ("Models pointing down", side(-1)), ("Agreement", q["state"].lower())]
    read = f"<b>{esc(x['view'])}.</b> {T(x['why'])}." if x else "No view was written today."
    low = v["unit"] == "yield"
    imp = (f"New position: <b>{d['call']}</b>. Already held: <b>{d['existing']}</b>. A close {'below' if low else 'above'} {fv.fmt(v, pl['trigger'])} would show strength{' in bonds' if low else ''}. Even then, a rule must first pass its test. "
           f"Review a holding {'above' if low else 'below'} {fv.fmt(v, pl['review'])}.")
    return lv.evidence(seen, model, read, imp, trust)


# ------------------------------------------------------------------ overview
def state(R: Row, m: Row) -> str:
    """Eight readings. Each opens its chapter."""
    out: list[str] = []
    L = R.get("lab") or {}

    def add(go: str, name: str, word: str, text: str) -> None:
        out.append(f'<a href="#{go}"><span>{name}</span><b>{esc(word)}</b><em>{text}</em></a>')
    none = ("Not available", "see data checks")
    z = (R.get("regimes") or {}).get("^GSPC")
    add("regimes", "Market regime", *((f"{z['rules']['trend']}, {z['rules']['vol'].lower()} volatility", f"S&amp;P 500. Markov model: {z['hmm_label'].lower()}, {dv.p(max(z['hmm'].values()))} likely") if z else none))
    neg = sum(s[1] == -1 for s in m["signals"])
    add("economy", "Macro stance", upper(m["regime"]), f"{m['stance'][0]}: {neg} of {len(m['signals'])} market votes negative")
    b = R.get("breadth")
    add("breadth", "Equity breadth", *((f"{b['verdict']} participation", f"{dv.p(b['above'][200])} of stocks above their 200-day average") if b else none))
    t, rel = L.get("contagion"), [x for x in R.get("relations") or [] if "r30" in x]
    brk = sum(bool(x["break"]) for x in rel)
    add("relations", "Cross-asset links", *((f"{brk} of {len(rel)} changed" if brk else "Stable", f"spillover index {rp.n(float(t['index'].iloc[-1]), 0, '%')}, rank {100 * t['rank']:.0f} of 100" if t else "30 days against one year") if rel else none))
    v = R.get("volatility")
    if v:
        k = next((x["rank"] for x in v["indices"] if x["symbol"] == "^VIX"), .5)
        add("volatility", "Volatility", "Calm options, wild prices" if k < .5 and v["state"] == "High" else "Calm" if k < .35 else "Normal" if k < .7 else "Stressed", f"VIX {rp.n(v['vix'])}, realized volatility {v['state'].lower()}")
    else:
        add("volatility", "Volatility", *none)
    q = L.get("liquidity")
    add("liquidity", "Liquidity and credit", *((q["word"], f"{sum(x['vote'] > 0 for x in q['votes'])} measures easier, {sum(x['vote'] < 0 for x in q['votes'])} tighter in three months") if q else none))
    e = R.get("earnings")
    add("earnings", "Profit estimates", *(("Rising" if (e["breadth"] or 0) > .1 else "Falling" if (e["breadth"] or 0) < -.1 else "Flat", f"{e['up']} raised, {e['down']} cut in 30 days") if e else none))
    g = L.get("disagreement")
    if g:
        n = sum(x["state"] == "Split" for x in g["rows"])
        add("modellab", "Model disagreement", f"{n} of {len(g['rows'])} markets split" if n else "No deep split", "models are shown apart, not averaged")
    else:
        add("modellab", "Model disagreement", *none)
    return f'<div class="state">{"".join(out)}</div>'


def rows(items: list[tuple[str, str, str, str]]) -> str:
    return '<ul class="rows">' + "".join(f'<li><b>{b}</b><span>{s}</span><em class="{c}">{e}</em></li>' for b, s, e, c in items) + "</ul>"


def page(fx: Row, d: Row, m: Row, r: Row, T: Any, R: Row | None) -> str:
    R = R or {}
    L, N, a, C = R.get("lab") or {}, R.get("notes") or {}, m["analyst"], fx["conclusion"]
    V = {v["symbol"]: v for v in fx["views"]}
    new, why, old, _ = brief.stances(fx)
    good, n = C["supported"] + sum(t["grade"] == "Supported" for t in d["tests"]), C["tests"] + len(d["tests"])
    s = L.get("lab")
    extra = f"<dt>Strategies supported</dt><dd>{sum(x['grade'] == 'Supported' for x in s['rows'])} of {len(s['rows'])}</dd>" if s else ""
    head = esc(a.get("headline") or "Markets today")
    dek = f'<p class="dek">{T(a["standfirst"])}</p>' if a.get("standfirst") else ""
    auto = fx.get("takeaways")
    text = (f'<p class="sum">{T(a["summary"])}</p>' if a.get("summary") else f'<p class="sum">{esc(auto["conclusion"])}</p>' if auto
            else '<p class="sum">There is no analyst commentary for today. Every number is current.</p>')
    out = (f'<section id="summary"><div class="hero"><div><h1>{head}</h1>{dek}{text}</div><aside class="stanceb" aria-label="CQTI research stance"><span>Research stance, new positions</span><strong>{new.capitalize() if new in ("WAIT", "NO TRADE") else new}</strong>'
           f'<p>{esc(why)}</p><dl><dt>Positions already held</dt><dd>{old.capitalize()}</dd><dt>Forecast and signal tests passed</dt><dd>{good} of {n}</dd>{extra}<dt>Approved by the risk engine</dt><dd>{brief.approved(r)}</dd></dl></aside></div>')
    out += pv.takeaways(auto, conclusion=bool(a.get("summary"))) if auto else ""
    out += state(R, m) + '<p class="mut">These describe today. They are not signals. Choose one to see its evidence.</p>'

    drv = [x for x in fx["drivers"] if x["direction"]][:6] or fx["drivers"][:4]
    eq, cls = {1: "▲ supports stocks", -1: "▼ weighs on stocks", 0: "mixed for stocks"}, {1: "u", -1: "d", 0: "n"}
    dr = rows([(esc(x["name"]), esc(x["observed"]), eq[k], cls[k]) for x in drv for k in [x["effect"].get("^GSPC", 0)]])
    first = next(iter(V.values()))
    cov = first["scores"][first["main"]]["coverage"].get("0.8")
    out += (f'<div class="lead2"><div class="cbox"><div class="chead"><h3>{esc(first["name"])}: past six months and the next four weeks</h3></div><div id="ofkey"></div><div class="ch" id="ofan" data-h="330"></div>'
            f'<p class="mut">Ranges, not a target. The middle line is close to flat because no model has shown skill at direction. The 80% range for one week held {fv.prob(cov)} of the time since 2021. Numbers mark events, point at them for details. Source: Yahoo closes to {day(first["date"])}, CQTI forecast {esc(fx["cfg"]["version"])}.</p></div>'
            f'<div><h2>What drives markets</h2>{dr}<p class="mut" style="margin-top:8px">Figures are data. The effect on stocks is the usual one, and it is our judgement.</p></div></div>')
    out += f'<h3 class="grp">The case for US stocks today, step by step</h3>{frame(first, fx, m, R, T)}'
    if a.get("takeaways"):
        out += '<h3 class="grp">What matters now, analyst judgement</h3><ol class="find">' + "".join(f'<li><b>{esc(x["tag"])}</b><p>{T(x["text"])}</p></li>' for x in a["takeaways"]) + "</ol>"

    top = sorted(m["risks"], key=lambda x: -x["score"])[:4]
    risk = rows([(esc(x["name"]), T(x["why"]), f'{rp.dots(x["level"])}', "") for x in top])
    th = (L.get("theses") or {}).get("rows") or []
    order = {"Strengthened": 0, "Mixed": 1, "Little changed": 2, "Weakened": 3, "Broken": 4}
    up = sorted(th, key=lambda x: (order[x["word"]], x["minus"] - x["plus"]))[:4]
    opp = (rows([(esc(x["name"]), T(x["final"]), lv.status(x["word"]), "") for x in up]) if up else '<p class="mut">No thesis was written for today.</p>')
    ev = [x for x in L.get("catalysts") or [] if x["date"] is not None and x["level"] >= 2][:6]
    cat = rows([(esc(x["title"]), f'{x["date"]:%a} {day(x["date"])}. {esc(x["assets"])}', rp.dots(x["level"]), "") for x in ev]) if ev else rows([(esc(e["name"]), f"{fv.wib(e['time'])} WIB", rp.dots(e["importance"]), "") for e in m["near"][:6]])
    out += ('<div class="cols"><div><h2>Biggest risks</h2>' + risk + '<a class="go" href="#risk">Risk monitor</a></div><div><h2>Where opportunities may emerge</h2>' + opp
            + ('<p class="mut" style="margin-top:8px">Judgement, not signals. None may be traded until a rule passes.</p><a class="go" href="#theses">All investment theses</a>' if R else "") + '</div><div><h2>Next catalysts</h2>' + cat + (f'<a class="go" href="#{"catalysts" if ev else "week"}">Full calendar</a>') + "</div></div>")

    moved = [x for x in th if x["word"] != "Little changed"]
    left = "<h2>Theses with new evidence</h2>" + (rows([(esc(x["name"]), "; ".join(f"{esc(y['name'])} {'+' if y['change'] > 0 else '−'}{rp.n(abs(y['change']), y['dec'])}" for y in x["month"] if y["effect"]) or esc(x["act"]), lv.status(x["word"]), "") for x in moved]) if moved else '<p class="mut">No thesis has enough new evidence to change its status.</p>') + ('<a class="go" href="#changes">Thesis change detector</a>' if th else "")
    right = "<h2>Since the last saved report</h2>" + dv.changed(R)
    out += f'<div class="cols c2"><div>{left}</div><div>{right}</div></div>'
    wrong = [T(x) for x in a.get("invalidation") or []] + ["A forecast model passes all its tests and you approve risk limits. Then Wait can become a trade"]
    out += '<h3 class="grp">What would prove this wrong</h3><ul class="dotl">' + "".join(f"<li>{x}.</li>" for x in wrong) + "</ul>"
    if N.get("questions"):
        out += "<details><summary>Nine questions, short answers</summary>" + dv.questions(N, T) + "</details>"
    return out + "</section>"


# ------------------------------------------------------------------ asset pages
def picker(fx: Row, now: str) -> str:
    return '<div class="apick" role="group" aria-label="Markets">' + "".join(f'<a href="#asset-{slug(v["name"])}"{" aria-current=page" if v["symbol"] == now else ""}>{esc(v["name"])}</a>' for v in fx["views"]) + "</div>"


def horizons(v: Row) -> str:
    out = []
    for h in v["horizons"]:
        f, t = v["forecast"].get(h), next((t for t in v["tests"] if t["horizon"] == h), {})
        if f:
            g = f["direction"]
            out.append([fv.horizon(v, h), day(f["target"]), f"{fv.prob(g['down'])} / {fv.prob(g['flat'])} / {fv.prob(g['up'])}", fv.fmt(v, f["median"]), fv.span(v, h, "0.5"), fv.span(v, h, "0.8"), fv.span(v, h, "0.95"), esc(str(t.get("grade") or "not run"))])
    return '<div class="rp scroll">' + rp.table(["Ahead", "To", "Fall / flat / rise", "Middle", "50% range", "80% range", "95% range", "Best model's test"], out, (0, 1, 7)) + "</div>"


def asset(v: Row, fx: Row, m: Row, R: Row, T: Any, long: bool, compare: str | None) -> str:
    """One market on one page: price, evidence, forecast, models, regime, links, thesis and dates."""
    s, L, N, r = v["symbol"], R.get("lab") or {}, R.get("notes") or {}, m["rows"][v["symbol"]]
    u, dd = {"%": "%", "bp": " bp"}.get(r["unit"], ""), 0 if r["unit"] == "bp" else 1
    ch = "".join(f'<div class="chg"><span>{n}</span>{rp.delta(r[k], dd, u)}</div>' for n, k in (("Day", "d1"), ("Week", "w1"), ("Month", "m1"), ("This year", "ytd"), ("From its high", "from_high")))
    out = (picker(fx, s) + f'<section id="asset-{slug(v["name"])}"><div class="ah"><h1>{esc(v["name"])}</h1><div class="big">{fv.fmt(v, v["spot"])}</div>{ch}<button class="star" data-w="{esc(s)}">Watch</button></div>')
    live = m.get("live_charts") or {}
    if s in ((live.get("stream") or {}).get("symbols") or {}):
        out += f'<div class="spot" data-s="{esc(s)}" hidden></div>'
    if long:
        out += (f'<div class="cbox"><div class="chead"><h3>Daily close</h3><div class="key"><span><i style="border-color:var(--s1)"></i>Close</span><span><i style="border-color:var(--s2)"></i>200-day average</span><span><i style="border-color:var(--mid)"></i>50-day average</span></div></div>'
                f'<div class="ch aprice"></div><p class="mut">Source: {"US Treasury" if v["unit"] == "yield" else "Yahoo"}, daily closes to {day(v["date"])}.</p></div>')
    if s in (live.get("symbols") or {}):
        out += f'<div class="cbox lbox" hidden><div class="chead"><h3>Live chart</h3></div><div class="live" data-s="{esc(s)}"></div></div>'
    out += f'<h3 class="grp">What we know, and what we conclude</h3>{frame(v, fx, m, R, T)}'
    out += ('<div class="two"><div class="cbox"><div class="chead"><h3>Forecast ranges, four weeks</h3></div><div class="fkey"></div><div class="ch fan" data-h="300"></div></div>'
            f'<div><h3 class="grp" style="margin-top:0">Chance of a rise in one week, model by model</h3><div class="rp small">{fv.votes(v)}</div></div></div>')
    out += f'<h3 class="grp">Forecast by horizon</h3>{horizons(v)}'
    if compare:
        out += f'<div class="cbox compare" data-must="{esc(compare)}" style="margin-top:24px"></div>'
    name = {"^GSPC": "S&P 500", "^NDX": "Nasdaq 100", "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "GC=F": "Gold", "CL=F": "Oil", "DX-Y.NYB": "Dollar"}.get(s, v["name"])
    corr = m["corr"]
    key = next((c for c in corr.columns if c in (name, v["name"]) or c.lower().startswith(name.lower())), None) if hasattr(corr, "columns") else None
    left = f'<h3 class="grp">How the economy reaches this market</h3><div class="rp scroll">{fv.driver_table(v, fx)}</div>'
    right = ""
    if key:
        c = corr[key].drop(key).dropna().sort_values(key=abs, ascending=False)
        right += '<h3 class="grp">Moves with, past 60 trading days</h3><ul class="rows tight k2">' + "".join(f'<li><b>{esc(k)}</b><em>{"together" if x > .2 else "opposite" if x < -.2 else "little link"}, {rp.n(x, 2)}</em></li>' for k, x in c.items()) + "</ul>"
    t = next((x for x in (L.get("theses") or {}).get("rows") or [] if x["symbol"] == s), None)
    if t:
        right += f'<h3 class="grp">Investment thesis {lv.status(t["word"])}</h3><p><b>{T(t["final"])}</b></p><p>{esc(t["act"])}</p><a class="go" href="#changes">See the evidence</a>'
    out += f'<div class="two"><div>{left}</div><div>{right}</div></div>'
    q = next((x for x in N.get("theses") or [] if x.get("symbol") == s), None)
    if q:
        out += '<h3 class="grp">Three scenarios</h3><div class="cases">' + "".join(f'<div class="case {c}"><h3>{n}</h3><p>{T(q[k])}</p></div>' for k, n, c in (("bull", "Bull", "bull"), ("base", "Base", "base"), ("bear", "Bear", "bear"))) + f'</div><dl class="rec" style="margin-top:16px"><dt>Wrong if</dt><dd>{T(q["invalid"])}</dd><dt>Horizon</dt><dd>{T(q["horizon"])}</dd><dt>Confidence</dt><dd>{T(q["confidence"])}</dd></dl>'
    out += f'<h3 class="grp">Dates to watch</h3><div class="rp scroll">{fv.event_rows(v, m, T)}</div>'
    return out + "</section>"


def closes(m: Row, fx: Row, years: int = 5) -> Row:
    """Daily closes of each forecast market for its own page."""
    out = {}
    for v in fx["views"]:
        x = desk.naive(m["prices"][v["symbol"]]).dropna()
        x = x[x.index >= x.index[-1] - pd.DateOffset(years=years)]
        out[v["symbol"]] = {"dates": [f"{t:%Y-%m-%d}" for t in x.index], "y": [float(f"{y:.6g}") for y in x]}
    return out


COMPARE = {"SPY": "S&P 500", "QQQ": "Nasdaq 100", "IWM": "US small stocks", "VGK": "Europe", "EEM": "Emerging markets", "EWJ": "Japan", "IEF": "Medium Treasuries", "TLT": "Long Treasuries", "HYG": "High-yield bonds", "GLD": "Gold", "USO": "Oil",
           "UUP": "Dollar", "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health care", "XLP": "Consumer staples", "XLU": "Utilities", "XLI": "Industrials", "XLRE": "Real estate"}
PAGE_FUND = {"^GSPC": "SPY", "^NDX": "QQQ", "BTC-USD": "BTC-USD", "ETH-USD": "ETH-USD", "GC=F": "GLD", "CL=F": "USO", "DX-Y.NYB": "UUP", "US10Y": "IEF"}


def comparable(px: pd.DataFrame | None, years: int = 5) -> Row | None:
    """Total-return prices on US trading days for the comparison chart."""
    if px is None or "SPY" not in px:
        return None
    p = px[px["SPY"].notna()]
    p = p[p.index >= p.index[-1] - pd.DateOffset(years=years)]
    have = {s: n for s, n in COMPARE.items() if s in p and p[s].notna().mean() > .8}
    return {"dates": [f"{t:%Y-%m-%d}" for t in p.index], "s": {s: {"name": n, "y": [None if pd.isna(y) else float(f"{y:.5g}") for y in p[s]]} for s, n in have.items()}}
