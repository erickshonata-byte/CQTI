"""Risk premia chapter: stored study, today's readings, forward record. Also one correction over every test on the page.

Numbers come from research/premia/results.json (`premia_study`) and the forward ledger (`premia_live`). This file arranges them."""
from __future__ import annotations

from typing import Any

import pandas as pd

from . import brief
from . import report as rp
from .desk_view import A, B, G, chart, grp, lead, more, note, ok, p, two
from .fmt import esc
from .lab_view import ci, evidence

Row = dict[str, Any]
TONE = {"Supported": "OK", "Not supported": "CHECK", "Too little data": "CHECK"}


def amount(t: Row, x: Any) -> str:
    """Yearly result: percent of capital, or volatility points for the sale of variance."""
    if not ok(x):
        return rp.NA
    return rp.delta(x, 1, " pts") if t["unit"] == "points" else rp.delta(100 * x, 1, "%")


def curve(t: Row) -> pd.Series:
    s = pd.Series(t["curve"], dtype=float)
    s.index = pd.to_datetime(s.index)
    return s if t["unit"] == "points" else 100 * s


def failed(t: Row) -> str:
    bad = [k for k, v in t["checks"].items() if not v]
    return "none" if not bad else "; ".join(esc(k[0].lower() + k[1:]) for k in bad)


def forward(V: Row) -> str:
    """The record written before the outcomes."""
    X, weeks = V["rows"], V["weeks"]
    out = grp("Forward record: written down before the outcome")
    if not X:
        out += note("No row yet. The next recording build adds the first one.")
    else:
        rows = [[f"<b>{esc(x['rule'])}</b>", esc(x["since"]), str(x["done"]), rp.NA if x["sum"] is None else rp.delta(x["sum"], 1, " pts") if x["kind"] == "sale" else rp.delta(100 * x["sum"], 2, "%"),
                 f"{x['wins']} of {x['done']}" if x["done"] else rp.NA, esc(x["now"])] for x in X]
        out += '<div class="rp scroll">' + rp.table(["Rule", "Since", "Finished periods", "Result after costs", "Periods above zero", "Would hold now"], rows, (0, 1, 5)) + "</div>"
    out += note(f"One row a week for each rule, one a month for sales of volatility. No verdict before {weeks} weeks. Plus: held long. Minus: sold short. "
                "Hypothetical: the risk engine blocks every position. Coins are recorded on OKX, the study used Binance.")
    if V["errors"]:
        out += note("Not recorded in this build: " + "; ".join(f"{esc(k)} ({esc(v)})" for k, v in V["errors"].items()) + ".")
    return out


def chapter(S: Row | None, V: Row, C: Row) -> str:
    if not S:
        return note("The study has not been run. Create it with <code>python run_cqti.py premia</code>.") + forward(V)
    X, K = S["tests"], S["coins"]
    good = [t for t in X if t["grade"] == "Supported"]
    thin = [t for t in X if t["grade"] == "Too little data"]
    top = max((t for t in X if t not in thin), key=lambda t: t["sharpe2"])
    out = lead(f"{len(good) if good else 'None'} of {len(X)} risk premia passed every check." + (f" {esc(', '.join(t['name'] for t in good))}." if good else ""),
               f"Highest Sharpe ratio at double costs: {esc(top['name'])}, {rp.n(top['sharpe2'], 2)}, likely range {rp.n(top['range'][0], 2)} to {rp.n(top['range'][1], 2)}. "
               + ("A pass means worth recording forward. It is not a signal." if good else f"It failed on: {failed(top)}."))
    dead = len(K["dead"])
    out += evidence(f"{K['used']} coins were among the 40 most traded at least once since 2020. {dead} of them no longer trade, and they are in the test.",
                    f"{len(good)} of {len(X)} tests pass all five checks. {X[0]['trials']} settings were run, and every one is counted.",
                    "A premium is payment for a risk. A good average can hide rare, deep losses, so read the deepest fall next to the return.",
                    "Keep recording forward. Nothing here is approved for trading.",
                    [("Costs", "normal and double, larger for large trades"), ("Rules fixed", "24 December 2026, before the first run"), ("Study run", S["run_utc"][:10]), ("Bias", "only coins that Binance listed")])
    rows = [[f"<b>{esc(t['name'])}</b>", brief.tag(TONE[t["grade"]], t["grade"]), amount(t, t["gross_year"]), amount(t, t["year"]), rp.n(t["sharpe"], 2), ci((t["sharpe2"], *t["range"])), amount(t, t["fall"]), rp.n(t["dsr"], 2),
             f"{t['from'][:4]} to {t['to'][:4]}"] for t in X]
    out += grp("Results") + '<div class="rp scroll">' + rp.table(["Premium", "Verdict", "A year, before costs", "A year, after costs", "Sharpe", "Sharpe at 2x costs (95% range)", "Deepest fall", "Deflated Sharpe", "Sample"], rows, (0, 1)) + "</div>"
    out += note("Above cash, on fixed capital, not compounded. Pts: volatility points for each unit sold. A small account cannot trade variance directly; that test asks whether the premium exists. Deflated Sharpe needs 0.95 or more.")
    N = {t["name"]: t for t in X}
    pick = [(n, curve(N[n]), c) for n, c in (("Coin momentum", A), ("Coin carry", B), ("Funding carry, BTC and ETH", G)) if n in N]
    left = chart(C, "prc", "Crypto premia, summed result after costs, %", pick, 270, "num0", [0], "Weekly. Dead coins included.")
    vp = [(n, curve(N[n]), c) for n, c in (("Volatility premium, S&P 500", A),) if n in N]
    right = chart(C, "prv", "Volatility premium, S&P 500, summed points", vp, 270, "num0", [0], "One sale a month at the VIX, after one point of cost.") if vp else ""
    out += two(left, right)
    ys = sorted({y for t in X for y in t["years"]})[-8:]                          # the newest years must be visible without scrolling
    out += grp("Result by year, after costs") + '<div class="rp scroll">' + rp.table(["Premium", *ys], [[esc(t["name"]), *(amount(t, t["years"].get(y)) for y in ys)] for t in X]) + "</div>"
    faded = [t for t in X if t["year"] > 0 and len(t["years"]) > 3 and sum(t["years"][y] for y in sorted(t["years"])[-2:]) < 0]
    if faded:
        out += note(f"Good on average, but negative over the last two calendar years together: {esc(', '.join(t['name'] for t in faded))}. The average then describes the past, not today.")
    f = next((t["funding_by_year"] for t in X if t.get("funding_by_year")), None)
    if f:
        ys = sorted({y for v in f.values() for y in v})
        a = grp("Average funding a year, % of the position") + '<div class="rp scroll">' + rp.table(["Coin", *ys], [[esc(c.removesuffix("USDT")), *(rp.n(100 * v[y], 1) if y in v else rp.NA for y in ys)] for c, v in f.items()]) + "</div>" + note("What buyers of perpetual futures paid the sellers, before costs.")
        q = [t for t in X if "turnover" in t]
        b = grp("Where the coin results come from, % a year") + '<div class="rp scroll">' + rp.table(["Ranking", "Price", "Funding", "Costs", "Turnover", "Closed by delisting"],
            [[esc(t["name"]), rp.delta(100 * t["price_year"], 1), rp.delta(100 * t["funding_year"], 1), rp.delta(-100 * t["cost_year"], 1), rp.n(t["turnover"], 0, "x"), str(t["dead"])] for t in q]) + "</div>" + note("A coin that stops trading is closed with an extra 20% loss.")
        out += two(a, b)
    v = [t for t in X if "implied" in t]
    if v:
        out += grp("Implied against later volatility") + '<div class="rp scroll">' + rp.table(["Market", "Average implied", "Average later", "Months implied was higher", "Months", "Worst month"],
            [[esc(t["name"].split(", ", 1)[1]), rp.n(t["implied"], 1), rp.n(t["later"], 1), p(t["share_above"]), str(t["n"]), rp.delta(t["worst"], 1, " pts")] for t in v]) + "</div>"
    out += forward(V)
    chk = list(X[0]["checks"])
    out += more("All five checks, test by test", rp.table(["Premium", *chk], [[esc(t["name"]), *("Yes" if t["checks"][k] else "No" for k in chk)] for t in X], tuple(range(6))))
    out += more("Every setting: Sharpe at double costs", rp.table(["Premium", "By setting", "First half / second half", "p"], [[esc(t["name"]), "  ".join(f"<span class='nw'>{esc(k)}: <b>{rp.n(x, 2)}</b></span>" for k, x in t["grid"].items()), f"{rp.n(t['halves'][0], 2)} / {rp.n(t['halves'][1], 2)}", rp.n(t["p"], 3)] for t in X], (0, 1)))
    out += more("What each rule does", rp.table(["Premium", "Rule"], [[esc(t["name"]), esc(t["text"])] for t in X], (0, 1)))
    return out + note("Gold is not tested: its curve follows interest rates and free history is missing. Oil uses USO against the front contract as a stand-in for the curve.")


def macro(Z: Row | None) -> str:
    """Stored test of macro indicators against US stocks (research/macro_predictors)."""
    if not Z:
        return ""
    T, good = Z["tests"], [t for t in Z["tests"] if t["supported"]]
    best = min(T, key=lambda t: t["p"])
    out = grp("Do macro indicators predict US stocks?")
    out += (f"<p><b>{len(good) if good else 'None'} of {len(T)} tests passed</b> (S&amp;P 500 and Nasdaq, 1, 3 and 12 months ahead, out of sample since 2000). Closest: {esc(best['indicator'].lower())}, {esc(best['market'])}, {best['horizon']} months. "
            f"It named the direction in {p(best['up_model'], 1)} of months. Always saying up: {p(best['up_always'], 1)}.</p>")
    R = sorted(Z["risk"], key=lambda x: -x["auc"])[:6]
    a = grp("Better at warning of a fall") + '<div class="rp scroll">' + rp.table(["Indicator", "10% fall within 6 months, worst fifth", "All months", "Ranking score (range)"],
        [[esc(x["indicator"]), p(x["worst_fifth"]), p(x["base"]), f"<span class='nw'>{rp.n(x['auc'], 2)} ({rp.n(x['ci'][0], 2)} to {rp.n(x['ci'][1], 2)})</span>"] for x in R]) + "</div>" + note("S&P 500. A score of 0.50 is a coin toss. Whole history and revised data, so a description, not a tested rule.")
    M = Z["same_month"]
    first = next(iter(M.values()))
    b = grp("What moves with stocks in the same month") + '<div class="rp scroll">' + rp.table(["A typical rise in", *(esc(k) for k in M)], [[f"{esc(k)} ({rp.n(first['sd'][k], 2)}{'%' if k in ('Oil', 'Dollar') else ' points'})", *(rp.delta(m["per_one_sd"][k], 1, "%") for m in M.values())] for k in first["sd"]]) + "</div>"
    b += note(f"Since 1990. Together they explain {p(first['r2'])} of monthly moves in the {esc(next(iter(M)))}. The change must be known first, so this is not a forecast.")
    return out + two(a, b) + note(f"Study of {Z['manifest']['created_utc'][:10]}, not updated daily.")


def together(E: Row | None) -> str:
    """Every main test on the page under one correction."""
    if not E or not E["n"]:
        return ""
    k = E["keep"]
    out = grp(f"All {E['n']} tests together")
    out += f"<p>{E['low']} of {E['n']} tests look good on their own (p below 0.05). Luck alone would give about {rp.n(E['luck'], 0)}. After one correction for all of them, <b>{len(k) if k else 'none'}</b> {'survive' if len(k) != 1 else 'survives'}{': ' + esc('; '.join(k)) if k else ''}.{' One strategy appears in two groups.' if len({x.split(': ', 1)[-1] for x in k}) < len(k) else ''}</p>"
    out += '<div class="rp scroll">' + rp.table(["Group", "Tests", "p below 0.05", "Survive"], [[esc(f), str(x["n"]), str(x["low"]), str(x["keep"])] for f, x in E["families"].items()]) + "</div>"
    out += more("The five strongest", rp.table(["Group", "Test", "p"], [[esc(a), esc(b), rp.n(c, 4)] for a, b, c in E["best"]], (0, 1)))
    return out + note(f"Benjamini-Hochberg, {p(E['q'])} false discovery rate, one-sided. Surviving this step alone is not a pass: each group also has its own checks. Discarded settings are not in this count; each group corrects for its own.")
