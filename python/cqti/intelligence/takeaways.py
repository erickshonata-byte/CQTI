"""Conclusion and key takeaways, written by code from the day's computed results.

Every sentence is a fixed template filled with numbers that other modules computed; nothing is judged or invented here.
A missing input drops its takeaway. Analyst commentary, when written, is shown separately as judgement."""
from __future__ import annotations

from typing import Any

import pandas as pd

Row = dict[str, Any]
NEAR = 0.05                 # coverage within 5 points of 80% counts as close to intended


def pc(x: float | None, d: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def names(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def evidence(fx: Row, d: Row | None) -> Row:
    C = fx["conclusion"]
    sig = [t for t in (d or {}).get("tests", [])]
    good, n = C["supported"] + sum(t["grade"] == "Supported" for t in sig), C["tests"] + len(sig)
    act = {k: C["calls"][k] for k in ("BUY", "SELL") if C["calls"][k]}
    if act:
        text = f"{good} of {n} forecast and signal tests passed. Tested calls: " + "; ".join(f"{k} {names(v)}" for k, v in act.items()) + ". Every other market: WAIT."
        return {"tag": "Evidence", "tone": "good", "text": text, "link": "decision"}
    return {"tag": "Evidence", "tone": "wait", "link": "forecast",
            "text": f"No tested edge: {good} of {n} forecast and signal tests passed out of sample after costs. New positions: WAIT on all {len(fx['views'])} markets; existing ones: HOLD."}


def premia(fx: Row) -> Row | None:
    """The stored study of risk premia, and how far its forward record has come."""
    S = (fx.get("premia") or {}).get("study")
    if not S:
        return None
    good = [t["name"] for t in S["tests"] if t["grade"] == "Supported"]
    weeks = max((r["done"] for r in fx["premia"]["forward"]["rows"] if r["kind"] != "sale"), default=0)
    text = f"{len(good)} of {len(S['tests'])} risk premia passed the history test{': ' + names(good) if good else ''}. "
    text += f"The forward record has {weeks} finished week{'' if weeks == 1 else 's'} of the {fx['premia']['forward']['weeks']} needed before any verdict."
    return {"tag": "Risk premia", "tone": "info", "text": text, "link": "premia"}


def regression(fx: Row) -> Row | None:
    rows = ((fx.get("alpha") or {}).get("vol") or {}).get("rows") or []
    if not rows:
        return None
    r = next((x for x in rows if x["symbol"] == "SPY" and x["horizon"] == "week"), rows[0])
    return {"tag": "Volatility", "tone": "info", "link": "regression",
            "text": f"Movement can be forecast, direction cannot: a regression explains {pc(r['r2'])} of changes in next-week volatility of the {r['name']} on unseen data. A normal move over the next week is \u00b1{100 * r['move']:.1f}%."}


def alpha(fx: Row) -> Row | None:
    D = (fx.get("alpha") or {}).get("alpha")
    if not D or not D["rows"]:
        return None
    got = [r for r in D["rows"] if r["found"]]
    both = [r for r in got if r["grade"] == "Supported"]
    return {"tag": "Alpha", "tone": "info", "link": "alpha",
            "text": f"{len(got)} of {len(D['rows'])} strategies earned more than their market exposure explains{': ' + '; '.join(r['name'] for r in got) if got else ''}. "
                    f"{len(both) if both else 'None'} also passed the main test, so {'the risk review comes next' if both else 'this is no reason to trade'}."}


def together(fx: Row) -> Row | None:
    """One correction for every main test on the page."""
    E = fx.get("every")
    if not E or not E["n"]:
        return None
    n = len({k.split(": ", 1)[-1] for k in E["keep"]})       # one strategy can appear in two groups
    return {"tag": "All tests", "tone": "good" if E["keep"] else "wait", "link": "evidence",
            "text": f"{E['n']} tests taken together: {E['low']} look good alone, about {E['luck']:.0f} would by luck, and {n or 'none'} {'strategy survives' if n == 1 else 'survive'} one correction for all. That step alone is not a pass."}


def ranges(fx: Row) -> Row | None:
    try:
        main = fx["cfg"]["main"]
        r = fx["intel"]["calibration"]["ranges"][main]["0.8"]["mean"]
    except (KeyError, TypeError, IndexError):
        return None
    near = abs(r - 0.8) <= NEAR
    text = (f"Price ranges are the usable part: one-week 80% ranges held {pc(r)} of the time since 2021, close to the 80% intended. Use them to size risk, not to pick a side."
            if near else f"One-week 80% ranges held {pc(r)} of the time since 2021, against 80% intended, so treat them with care when sizing risk.")
    for k, word in (("low", "too narrow in calm markets"), ("high", "too wide in turbulent ones")):    # same test as intel_view.width_warning
        q = (fx["intel"]["calibration"].get("range_vol") or {}).get(k, {}).get("0.8", {})
        if "ci" in q and not q["ci"][0] <= .8 <= q["ci"][1] and (q["mean"] < .8) == (k == "low"):
            now = [v["name"] for v in fx["views"] if v["regime"].get("vol") == k]
            text += f" They run {word} ({pc(q['mean'])} held){f'; that applies now to {names(now)}' if now else ''}."
    return {"tag": "Ranges", "tone": "info" if near else "caution", "link": "validation", "text": text, "near": near}


def regimes(fx: Row) -> Row | None:
    V = fx["views"]
    down = [v["name"] for v in V if "downtrend" in v["regime"]["trend"].lower()]
    up = [v["name"] for v in V if "uptrend" in v["regime"]["trend"].lower()]
    hot = [v for v in V if v["regime"].get("vol") == "high"]
    if not V:
        return None
    wide = max((v for v in V if v.get("stop_pct")), key=lambda v: v["stop_pct"], default=None)
    trend = f"{len(down)} of {len(V)} markets {'is in a downtrend' if len(down) == 1 else 'are in downtrends'}"
    if up:
        trend += f" and {len(up)} {'is in an uptrend' if len(up) == 1 else 'are in uptrends'}"
    text = f"{trend}; {len(hot)} {'has' if len(hot) == 1 else 'have'} high volatility{f' ({names([v['name'] for v in hot])})' if hot else ''}."
    if wide:
        k = fx["cfg"]["decision"]["risk_per_trade"]
        text += f" The widest stop is {wide['name']} at {pc(wide['stop_pct'], 1)} (2.5 average daily ranges): a {pc(k)} loss budget allows at most {pc(k / wide['stop_pct'], 1)} of capital there."
    return {"tag": "Regime", "tone": "info", "text": text, "link": "regimes"}


def implied(fx: Row) -> list[Row]:
    S = fx.get("implied") or {}
    out = []
    gaps = []
    for sym, o in (S.get("options") or {}).items():
        r = next((r for r in o["rows"] if r["horizon"] == 7), None)
        v = next((v for v in fx["views"] if v["symbol"] == sym), None)
        f = ((v or {}).get("forecast") or {})
        mine = (f.get(7) or f.get("7") or {}).get("p_up")
        if r and r.get("p_up") is not None and mine is not None:
            gaps.append((abs(r["p_up"] - mine), v["name"], r["p_up"], mine, r))
    if gaps:
        g, name, opt, mine, r = max(gaps)
        agree = "agree" if g < 0.05 else "disagree"
        out.append({"tag": "Options", "tone": "info", "link": "implied",
                    "text": f"Options and CQTI {agree} on direction: {name} has a {pc(opt)} chance of being higher in about a week by options and {pc(mine)} by CQTI. "
                            f"Options' 80% range is {r['q10']:,.0f} to {r['q90']:,.0f}."})
    fed = next((e for e in S.get("fed") or []), None)
    top = next((o for o in (fed or {}).get("outcomes", []) if o.get("share") is not None), None)
    cpi = next((e for e in S.get("cpi") or [] if e.get("values")), None)
    if top:
        word = {"Fed maintains rate": "a hold", "Hike 25bps": "a 0.25 hike", "Cut 25bps": "a 0.25 cut", "Hike >25bps": "a hike above 0.25", "Cut >25bps": "a cut above 0.25"}.get(top["label"], top["label"])
        t = f"Event markets price {word} at the Fed on {pd.Timestamp(fed['date']):%d %b} at {pc(top['share'])}"
        if cpi:
            t += f"; the next CPI is most likely {cpi['likely']}% ({'month' if cpi['series'].endswith('CPI') else 'year'} on {'month' if cpi['series'].endswith('CPI') else 'year'})"
        out.append({"tag": "Policy odds", "tone": "info", "text": t + ".", "link": "implied"})
    return out


def events(m: Row | None, now: pd.Timestamp) -> Row | None:
    near = [e for e in (m or {}).get("near") or [] if e.get("importance") == 3 and now <= pd.Timestamp(e["time"]) <= now + pd.Timedelta(days=7)]
    if not near:
        return None
    first = near[0]
    return {"tag": "Next 7 days", "tone": "caution", "link": "week",
            "text": f"{len(near)} high-impact release{'s' if len(near) > 1 else ''} in the next week, first {first['name']} on {pd.Timestamp(first['time']):%a %d %b}. "
                    "How each market reacted on past release days is in Scenarios and simulations."}


def backdrop(m: Row | None) -> Row | None:
    if not m or not m.get("stance"):
        return None
    label, score = m["stance"][0], m["stance"][1]
    return {"tag": "Backdrop", "tone": "info", "link": "economy",
            "text": f"Market backdrop reads {label.lower()}: net {score:+d} of {len(m.get('signals') or [])} market signals. A description of today, not a forecast."}


def risk(fx: Row) -> Row:
    R = fx.get("risk") or {}
    if R.get("configured"):
        n = sum(v["decision"]["call"] in ("BUY", "SELL") and v["decision"].get("max_size", 0) > 0 for v in fx["views"])
        return {"tag": "Risk engine", "tone": "info", "link": "plans", "text": f"Risk limits are configured; {n} position{'s' if n != 1 else ''} approved by the risk engine today."}
    return {"tag": "Risk engine", "tone": "wait", "link": "plans",
            "text": "No risk limits are configured, so the risk engine would veto any position even after a test passes. Only the owner can create config/risk_limits.yaml."}


def build(fx: Row, d: Row | None, m: Row | None, now: pd.Timestamp) -> Row:
    """{"conclusion": one sentence, "items": [{"tag", "tone", "text", "link"}]}."""
    items = [evidence(fx, d), premia(fx), alpha(fx), together(fx), regression(fx), ranges(fx), regimes(fx), *implied(fx), events(m, now), backdrop(m), risk(fx)]
    items = [x for x in items if x]
    C = fx["conclusion"]
    act = {k: C["calls"][k] for k in ("BUY", "SELL") if C["calls"][k]}
    if act:
        head = "Act only where a rule passed: " + "; ".join(f"{k} {names(v)}" for k, v in act.items()) + "."
    else:
        head = f"Wait: no rule has a tested edge after costs, so no new position on any of the {len(fx['views'])} markets."
    r = ranges(fx)
    tail = " One-week ranges held close to their stated rate, so use them to size risk." if r and r["near"] else ""
    if not (fx.get("risk") or {}).get("configured"):
        tail += " Risk limits are not configured."
    return {"conclusion": head + tail, "items": items}
