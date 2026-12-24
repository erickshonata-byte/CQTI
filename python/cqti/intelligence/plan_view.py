"""Quant trade plans chapter and the overview's conclusion and key takeaways.

Numbers come from `trade_plan.plans` and `takeaways.build`; this file arranges them."""
from __future__ import annotations

from typing import Any

from . import brief
from . import report as rp
from .desk_view import grp, lead, note, ok, p, tile
from .fmt import esc
from .intel_view import switch
from .trade_plan import GATES

Row = dict[str, Any]
TONE = {"good": "ok", "wait": "w", "caution": "w", "info": ""}


def px(x: Any, dec: int | None = None) -> str:
    """A price; without `dec`, two decimals below 1,000 and none above."""
    return rp.n(x, dec if dec is not None else 2 if abs(x) < 1000 else 0) if ok(x) else rp.NA


def mark(x: bool | None) -> str:
    return brief.tag("PASS", "Pass") if x is True else brief.tag("FAIL", "Fail") if x is False else '<span class="na">not reached</span>'


def takeaways(T: Row, conclusion: bool = True) -> str:
    """Numbered takeaways, each linked to the chapter with its evidence; the conclusion sentence first unless the page shows it already."""
    items = "".join(f'<li><b>{esc(x["tag"])}</b><p>{esc(x["text"])} <a href="#{x["link"]}">Evidence</a></p></li>' for x in T["items"])
    top = f'<div class="take"><p class="lead">{esc(T["conclusion"])}</p></div>' if conclusion else ""
    return (f'<h3 class="grp">{"Conclusion and key takeaways" if conclusion else "Key takeaways"}</h3>{top}'
            f'<ol class="find">{items}</ol><p class="mut">Written by code from today\'s computed results, with fixed wording. Not investment advice.</p>')


def matrix(P: list[Row]) -> str:
    rows = [[f"<b class='nw'>{esc(x['name'])}</b>", brief.tag(x["call"]), *(mark(g) for g in x["gates"]), f"{x['passed']} of {len(GATES)}"] for x in P]
    return '<div class="rp scroll wide">' + rp.table(["Market", "Call", *GATES, "Passed"], rows, (0,)) + "</div>"


def case_rows(x: Row) -> str:
    rows = []
    for c in x["cases"]:
        pay = c["payoff"]
        rows.append([f"<b>{c['side'].capitalize()}</b>", px(c["entry"]), f"{px(c['stop'])}<br><span class='na'>{p(c['stop_pct'], 1)}</span>",
                     f"{px(c['target'])}<br><span class='na'>{p(c['target_pct'], 1)}</span>", p(c["size"], 0), p(c["loss_if_stopped"], 2),
                     f"{p(c['target_first'], 0)} / {p(c['stop_first'], 0)}", f"{p(c['neither'], 0)}<br><span class='na'>{rp.delta(100 * c['rest'], 2, '%', False) if ok(c['rest']) else ''}</span>",
                     rp.delta(100 * pay, 2, "%") if ok(pay) else rp.NA])
    return ('<div class="rp scroll wide">' + rp.table(["If opened now", f"Entry ({esc(x['trade'])}, next open)", "Stop", "Target", "Size, share of capital", "Loss if stopped",
                                                        "Past: target first / stop first", "Past: neither, its share of the move", "Past payoff after double costs"], rows, (0,)) + "</div>")


def ticket(x: Row) -> str:
    D = x["decision"]
    head = tile([("Call, new position", esc(x["call"]), esc(x["why"])), ("Already holding", esc(x["existing"] or "HOLD"), esc(D.get("existing_why", ""))),
                 ("Gates passed", f"{x['passed']} of {len(GATES)}", f"first block: {esc(x['blocker'])}" if x["blocker"] else "every gate passed"),
                 ("Round-trip cost, doubled", p(x["cost"], 2), f"decision horizon {D.get('horizon')} days")])
    out, k = head, x.get("now")
    if k:
        out += note(f"Cost of this trade now, both ways: {p(k['round_trip'], 3)} for US${k['notional']:,.0f}, with market impact" + (f" and a thin market ({esc(k['thin'])}: spread doubled, volume halved, an assumption)" if k["thin"] else "") + ". "
                    + ("This is above the doubled cost used in the gates. Wait for a normal session or trade smaller." if k["round_trip"] > x["cost"] else "The doubled cost used in the gates covers it."))
    if x["call"] in ("BUY", "SELL"):
        out += lead(f"{esc(x['call'])} {esc(x['trade'])} at the next open, stop {px(D['stop'])}, target {px(D['target'])}, size up to {p(D['max_size'], 0)} of capital.",
                    "Paper or simulation only. Cancel if the model no longer points the same way at the open.")
    out += "<h4>Levels if a position were opened now</h4>" + (case_rows(x) if x["cases"] else note("Stop and target cannot be computed from the stored prices."))
    out += note("Stop: 2.5 average daily ranges. Target: 1.5 times the stop. Size: the smaller of a 10% yearly volatility target and a 1% loss at the stop. "
                "Past rates: share of days since 2021 when the target or the stop was reached first within the horizon, stop first on ties; "
                "neither: paths that reached neither level and closed at the horizon, with their contribution to the average move. "
                "Payoff: target-first share times the target, minus stop-first share times the stop, plus the neither contribution, minus double costs. "
                "A side pays only if its past payoff after double costs is above zero and a tested model points that way.")
    if any(ok(c["payoff"]) and c["payoff"] > 0 for c in x["cases"]) and x["call"] not in ("BUY", "SELL"):
        out += note("<b>A positive past payoff is not a signal here.</b> It mostly reflects how often this market rose or fell since 2021, the drift that every model starts from. "
                    "No model has shown it can tell when that drift will hold, which is why the call stays " + esc(x["call"]) + ".")
    b = x.get("breakout")
    if b:
        up = b["trigger"] >= x["spot"]          # a long trigger is the highest close, an inverse one the lowest
        out += ("<h4>Breakout levels, conditional</h4>" + note(f"In {esc(x['name'])} points. Trigger: a close {'above' if up else 'below'} {px(b['trigger'], x['dec'])}, the {'highest' if up else 'lowest'} close of {b['channel']} bars"
                                                               f"{' (reached today)' if b.get('triggered') else ''}. Target {px(b['target'], x['dec'])}, invalidation {px(b['invalidation'], x['dec'])}. "
                                                               "Arithmetic for planning, not a tested signal."))
    if x["fix"]:
        out += "<h4>What would change this plan</h4><ul>" + "".join(f"<li>{esc(f)}</li>" for f in x["fix"]) + "</ul>"
    return out


def chapter(P: list[Row]) -> str:
    act = [x for x in P if x["call"] in ("BUY", "SELL")]
    if act:
        top = f"{len(act)} market{'s' if len(act) > 1 else ''} clear every gate: " + ", ".join(f"{x['call']} {x['name']}" for x in act) + "."
    else:
        top = f"No market clears every gate today, so every plan is {P[0]['call'] if len({x['call'] for x in P}) == 1 else 'WAIT or NO TRADE'}."
    blocks = {}
    for x in P:
        blocks.setdefault(x["blocker"] or "None", []).append(x["name"])
    sub = "Blocked at: " + "; ".join(f"{esc(k.lower())} ({', '.join(esc(n) for n in v)})" for k, v in blocks.items() if k != "None") + "." if len(act) < len(P) else ""
    out = lead(top, sub + " Each plan is what a systematic desk would trade if all six gates passed. Research and paper simulation only: no order is sent.")
    out += grp("Six gates for every market") + matrix(P)
    out += note("Gates are checked in order; after a failure the rest are not reached. Risk limits are a fact about the setup and are always shown.")
    out += grp("Trade tickets") + switch([(x["name"], ticket(x)) for x in P], 0, "Market")
    return out
