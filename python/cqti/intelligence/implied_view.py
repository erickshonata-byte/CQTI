"""Market-implied outlook chapter: option and event-market chances next to CQTI's own forecasts.

Numbers come from `implied.today`. This file arranges and explains them. Rules: research/implied/README.md."""
from __future__ import annotations

from typing import Any

import pandas as pd

from . import report as rp
from .desk_view import grp, lead, more, note, ok, p, tile, two
from .fmt import esc

Row = dict[str, Any]
FED = {"Cut >25bps": "Cut more than 0.25", "Cut 25bps": "Cut 0.25", "Fed maintains rate": "Hold", "Hike 25bps": "Hike 0.25", "Hike >25bps": "Hike more than 0.25"}
SPAN = {1: "1 day", 7: "1 week", 14: "2 weeks", 30: "1 month"}
NAME = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum"}
CLEAR = 0.05                    # a chance within 5 points of 50% is described as no clear direction


def date(x: Any) -> str:
    t = pd.Timestamp(x)
    return f"{t.day} {t:%b %Y}"


def money(x: Any) -> str:
    return rp.n(x, 0 if ok(x) and abs(x) >= 100 else 2, "") if ok(x) else rp.NA


def cqti_up(fx: Row, sym: str, h: int) -> float | None:
    v = next((v for v in fx.get("views", []) if v["symbol"] == sym), None)
    f = (v or {}).get("forecast", {})
    got = f.get(h) or f.get(str(h))
    return got["p_up"] if got else None


def word(x: float | None) -> str:
    if not ok(x):
        return "no reading"
    return "no clear direction" if abs(x - 0.5) < CLEAR else "leans higher" if x > 0.5 else "leans lower"


def missing(S: Row, keys: list[str], what: str) -> str:
    why = "; ".join(f"{k}: {S['errors'][k]}" for k in keys if k in S["errors"])
    return note(f"{esc(what)} is missing today{f' ({esc(why)})' if why else ''}. Nothing is estimated in its place.")


def bars(values: list[Row]) -> str:
    keep = [v for v in values if v["p"] >= 0.01]
    rest = 1 - sum(v["p"] for v in keep)
    tail = note(f"Values with less than 1% each are left out; together {p(rest)}.") if rest >= 0.005 else ""
    return tail if not keep else '<ul class="bars sm">' + "".join(f'<li><span>{esc(v["label"])}</span><div><i style="width:{100 * v["p"]:.0f}%;background:var(--s1)"></i></div><b>{p(v["p"])}</b></li>' for v in keep) + "</ul>" + tail


def options(S: Row, fx: Row) -> str:
    rows = []
    for sym, o in S["options"].items():
        for r in o["rows"]:
            mine = cqti_up(fx, sym, r["horizon"])
            gap = (r["p_up"] - mine) if ok(r["p_up"]) and ok(mine) else None
            rows.append([f"<b class='nw'>{NAME.get(sym, esc(sym))}</b><br><span class='na nw'>about {SPAN.get(r['horizon'], r['horizon'])}</span>",
                         f"<span class='nw'>{date(r['expiry'])}</span><br><span class='na'>{rp.n(r['days'], 1)} days</span>", f"<b>{p(r['p_up'])}</b><br><span class='na'>{word(r['p_up'])}</span>",
                         f"{p(mine)}<br><span class='na nw'>{SPAN.get(r['horizon'], '')} model</span>" if ok(mine) else rp.NA, rp.delta(100 * gap, 0, " pts", False) if ok(gap) else rp.NA,
                         money(r["median"]), f"<span class='nw'>{money(r['q10'])} to {money(r['q90'])}</span>", f"± {money(r['move_1sd'])}", p(r["atm_iv"]), f"{r['strikes']}"])
    if not rows:
        return missing(S, [k for k in S["errors"] if k.startswith(("options", "index"))], "Option prices")
    stale = [f"{NAME.get(s, s)} ({esc(o['stale'])})" for s, o in S["options"].items() if o.get("stale")]
    return ('<div class="rp scroll wide">' + rp.table(["Market", "Option expiry", "Options: chance higher", "CQTI: chance higher", "Gap", "Options middle", "Options 80% range", "Usual move", "Implied volatility", "Strikes"], rows, (0,)) + "</div>"
            + (note(f"Old copy used, not recorded: {', '.join(stale)}.") if stale else "")
            + note("Chance higher: that the price at expiry is above today's index price. The expiry closest to each CQTI horizon is used, so dates differ a little; CQTI's horizon is shown under its number. "
                   "Usual move: one standard deviation implied by options. Implied volatility is yearly. Gap: options minus CQTI, in percentage points."))


def positions(S: Row) -> str:
    """Open interest per expiry, max pain and walls, with the touch chances option prices imply."""
    rows = []
    for sym, o in S["options"].items():
        for r in o.get("positions", []):
            wall = lambda k, oi, t: (f"{money(r[k])}<br><span class='na nw'>{rp.n(r[oi], 0)} open · {p(r[t])} touch</span>" if ok(r[k]) else rp.NA)  # noqa: E731
            rows.append([f"<b class='nw'>{NAME.get(sym, esc(sym))}</b>", f"<span class='nw'>{date(r['expiry'])}</span><br><span class='na'>{rp.n(r['days'], 1)} days</span>",
                         f"{'<b>' if r['big'] else ''}{p(r['share'])}{'</b>' if r['big'] else ''}<br><span class='na nw'>≈ ${rp.n(r['notional'] / 1e6, 0)}m</span>",
                         rp.n(r["put_call"], 2) if ok(r["put_call"]) else rp.NA, f"{money(r['max_pain'])}<br><span class='na'>{rp.delta(100 * r['pain_gap'], 0, '%', False)}</span>",
                         wall("put_wall", "put_wall_oi", "touch_put"), wall("call_wall", "call_wall_oi", "touch_call")])
    if not rows:
        return missing(S, [k for k in S["errors"] if k.startswith("options")], "Option open interest")
    pin = S.get("pins") or {"n": 0}
    sc = ("too few settled expiries to judge" if not pin.get("enough") else
          f"settled closer to max pain {p(pin['pin']['closer'])} of the time (p = {rp.n(pin['pin']['p_value'], 3)}); walls touched {p(pin.get('sweep', {}).get('touched'))} "
          f"against {p(pin.get('sweep', {}).get('implied'))} implied")
    return ('<div class="rp scroll wide">' + rp.table(["Market", "Expiry", "Share of open interest", "Put/call", "Max pain, gap to index", "Put wall below", "Call wall above"], rows, (0,)) + "</div>"
            + note("Share: this expiry's open interest out of all listed options; bold when at least 5%, the expiries that are tested. Max pain: the strike where option holders would be paid least. "
                   "Walls: the put strike below and the call strike above today's index price with the most open interest. Touch: option-implied chance of trading there before expiry "
                   "(twice the chance of ending beyond it). Max pain far from the index usually means old options bought at other prices, not a target.")
            + note(f"<b>Untested.</b> Whether expiries pull prices to max pain or sweep the walls is a pre-registered test in research/implied/README.md; {pin['n']} expiries scored so far, {sc}."))


def fed(S: Row) -> str:
    if not S["fed"]:
        return missing(S, ["kalshi KXFEDDECISION"], "Fed decision market")
    order = ["Cut >25bps", "Cut 25bps", "Fed maintains rate", "Hike 25bps", "Hike >25bps"]
    head = FED
    rate = {e["event"].split("-")[-1]: e for e in S["rate"]}
    rows = []
    for e in S["fed"]:
        got = {o["label"]: o["share"] for o in e["outcomes"]}
        top = next((o for o in e["outcomes"] if ok(o["share"])), None)
        r = rate.get(e["event"].split("-")[-1], {})
        rows.append([f"<b class='nw'>{date(e['date'])}</b>", *(p(got.get(k)) if ok(got.get(k)) else rp.NA for k in order),
                     f"<b>{esc(head.get(top['label'], top['label']))}</b>" if top else rp.NA,
                     f"{rp.n(r['median'], 2, '%')}<br><span class='na nw'>80%: {rp.n(r['q10'], 2)} to {rp.n(r['q90'], 2, '%')}</span>" if ok(r.get("median")) else rp.NA,
                     rp.n(100 * e["raw_sum"], 0, "¢") if ok(e["raw_sum"]) else rp.NA])
    return ('<div class="rp scroll wide">' + rp.table(["Meeting", *(head[k] for k in order), "Most likely", "Rate after (upper bound)", "Prices add to"], rows, (0,)) + "</div>"
            + note("Shares of each outcome from contract prices, rescaled to add to 100%. Prices add to: the raw total of the middle prices; the gap from 100¢ is the bid-ask spread and fee. "
                   "Rate after: the middle and 80% range of the upper bound of the Fed funds target from the rate ladder market. Outcomes with a bid-ask gap wider than 10¢ have no price."))


def cpi(S: Row) -> str:
    if not S["cpi"]:
        return missing(S, ["kalshi KXCPI", "kalshi KXCPIYOY"], "Inflation markets")
    blocks = []
    for e in S["cpi"]:
        what = "CPI, month on month" if e["series"].endswith("CPI") else "CPI, year on year"
        if not e["values"]:
            blocks.append(f"<h4>{what}</h4>" + note("No usable prices today."))
            continue
        blocks.append(f"<h4>{what}: {esc(e['title'])}</h4><p class='mut'>Released about {date(e['date'])}. Most likely {esc(e['likely'])}%; middle {rp.n(e['median'], 1, '%')}; 80% range {rp.n(e['q10'], 1)} to {rp.n(e['q90'], 1, '%')}.</p>" + bars(e["values"]))
    return two(*(blocks + [""])[:2]) if len(blocks) <= 2 else "".join(blocks)


def record(S: Row) -> str:
    sc = S.get("scores", {})
    o, e = sc.get("option", {"n": 0}), sc.get("event", {"n": 0})
    msg = lambda s: "too few to judge" if not s.get("enough") else ""   # noqa: E731
    items = [("Options scored", f"{o['n']:,}", msg(o) or f"Brier {rp.n(o['brier'], 3)} against 0.250 for a 50:50 guess"),
             ("Options direction right", p(o.get("hit")) if o["n"] else rp.NA, msg(o) or "share where the side above 50% happened"),
             ("Inside the 80% range", p(o.get("inside80")) if o["n"] else rp.NA, msg(o) or "should be near 80%"),
             ("Event prices scored", f"{e['n']:,}", msg(e) or f"Brier {rp.n(e['brier'], 3)}; lower is better")]
    return tile(items) + note(f"{S.get('ledger_rows', 0):,} rows in the ledger; {S.get('recorded', 0)} added today. Each day's prices are recorded once, before the outcome, and never changed. "
                              "Options are scored with the Deribit delivery price on the expiry day; event prices with the market's settlement.")


def chapter(fx: Row) -> str:
    S = fx.get("implied")
    if not S:
        return note("The market-implied outlook was not collected in this build.")
    wk = {s: next((r for r in o["rows"] if r["horizon"] == 7), None) for s, o in S["options"].items()}
    leans = [f"{NAME.get(s, s)} {p(r['p_up'])} ({word(r['p_up'])})" for s, r in wk.items() if r and ok(r["p_up"])]
    head = (f"Options price these chances of being higher in about a week: {', '.join(leans)}." if leans else "Option prices are missing today.")
    out = lead(head, "These are risk-neutral chances: they include what traders pay for protection, so falls tend to look a little likelier than they turn out. "
                     "They show what the market expects, not an edge. Nothing here feeds a CQTI model; the record below tests how good they are.")
    first = next((e for e in S["fed"]), None)
    ftop = next((o for o in (first or {}).get("outcomes", []) if ok(o["share"])), None)
    c0 = next((e for e in S["cpi"] if e["values"]), None)
    t = [(f"{NAME.get(s, s)}, about 1 week", p(r["p_up"]), f"80% range {money(r['q10'])} to {money(r['q90'])}") for s, r in wk.items() if r]
    if ftop:
        t.append((f"Fed, {date(first['date'])}", esc(FED.get(ftop["label"], ftop["label"])), f"{p(ftop['share'])} chance"))
    if c0:
        t.append(("Next CPI, " + ("month" if c0["series"].endswith("CPI") else "year"), f"{esc(c0['likely'])}%", f"most likely; 80% range {rp.n(c0['q10'], 1)} to {rp.n(c0['q90'], 1, '%')}"))
    out += tile(t) if t else ""
    out += grp("Crypto options against CQTI") + options(S, fx)
    out += grp("Crypto option positioning at expiry") + positions(S)
    out += grp("Fed decisions") + fed(S)
    out += grp("Inflation") + cpi(S)
    out += grp("Track record of market-implied chances") + record(S)
    src = f"Deribit public API (options, index and delivery prices); Kalshi public API (event markets). Snapshot {esc(S['observed_utc'])}, version {esc(S['version'])}."
    gone = {k: v for k, v in S["errors"].items()}
    out += more("Sources and method", note(src) + note("Options: the implied volatility of out-of-the-money options at each strike gives call prices (Black-76 on the expiry's forward); "
                                                       "minus their slope in the strike is the chance of ending above that strike. Only listed strikes are used; beyond them nothing is extrapolated. "
                                                       "Events: middle of the best bid and ask, in cents per dollar paid if the outcome happens.")
                + (note("Unavailable: " + "; ".join(f"{esc(k)}: {esc(v)}" for k, v in gone.items())) if gone else ""))
    return out
