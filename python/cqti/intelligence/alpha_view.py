"""Pages for the volatility regression, the alpha analysis and the short guide to the important data. Numbers: `alpha_build` and the market facts."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from . import report as rp
from .desk_view import A, B, axis, chart, dp, gone, grp, lead, more, note, ok, p, two
from .fmt import esc
from .lab_view import evidence

Row = dict[str, Any]
R2 = "R² is the share of the ups and downs that the forecast explains: 100% is perfect, 0% is no better than the past average."


def points(d: pd.DataFrame, step: int, label: str, unit: str, w: int = 430, h: int = 300) -> str:
    """Forecast against outcome, one dot for each separate period. The diagonal is a perfect forecast."""
    d = d.dropna().iloc[::-step]
    both = d.to_numpy()
    lo, hi = float(both.min()), float(both.max())
    pad = (hi - lo) * .05
    lo, hi = (0.0 if lo >= 0 else lo - pad), hi + pad
    X = lambda v: 38 + (v - lo) / (hi - lo) * (w - 50)  # noqa: E731
    Y = lambda v: 10 + (hi - v) / (hi - lo) * (h - 52)  # noqa: E731
    g = [f'<line x1="38" x2="{w - 12}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="var(--line)"/><text x="32" y="{Y(k) + 4:.1f}" text-anchor="end">{rp.n(k, 0)}</text>' for k in axis(lo, hi, 5)]
    g += [f'<text x="{X(k):.1f}" y="{h - 24}" text-anchor="middle">{rp.n(k, 0)}</text>' for k in axis(lo, hi, 5)]
    g.append(f'<line x1="{X(lo):.1f}" y1="{Y(lo):.1f}" x2="{X(hi):.1f}" y2="{Y(hi):.1f}" stroke="var(--mid)" stroke-dasharray="4 4"/>')
    for t, r in d.iterrows():
        tip = f"<b>{t:%d %b %Y}</b><div><span>Forecast</span><span>{r['f']:.1f}{unit}</span></div><div><span>Happened</span><span>{r['y']:.1f}{unit}</span></div>"
        g.append(f'<circle cx="{X(r["f"]):.1f}" cy="{Y(r["y"]):.1f}" r="4" fill="{A}" stroke="var(--surf)" stroke-width="1" tabindex="0" data-tip="{esc(tip)}"/>')
    g.append(f'<text x="{w - 12}" y="{h - 6}" text-anchor="end">Forecast, % →</text><text x="38" y="{h - 6}">↑ What happened, %</text>')
    return f'<div class="cbox"><div class="chead"><h3>{esc(label)}</h3></div><svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{"".join(g)}</svg></div>'


def regression(Z: Row | None, C: Row) -> str:
    if not Z or not Z.get("vol") or not Z["vol"]["rows"]:
        return gone(Z, "The volatility regression", "vol")
    X, S = Z["vol"]["rows"], Z["vol"]["series"]
    good = [r for r in X if r["passed"]]
    r2s, ret = [r["r2"] for r in X], [r["return_r2"] for r in X]
    out = lead("How much a price moves can be forecast. Which way it moves cannot.",
               f"The regression explains {p(min(r2s))} to {p(max(r2s))} of the changes in volatility, on data it had not seen. The same method explains about {p(max(0.0, float(np.median(ret))))} of the changes in return.")
    out += evidence(f"Large moves come in clusters. {len(X)} tests: seven markets, next week and next month, since 2014 at the earliest.", f"{len(good)} of {len(X)} volatility tests passed. None of the return forecasts is useful.",
                    "A volatility forecast sets the size of a position and the distance of a stop. It says nothing about up or down.", "Use the expected move below as a normal range, not as a target.",
                    [("Method", "linear regression, refitted every 21 sessions"), ("Rules fixed", "24 December 2026, before the first run"), ("Typical error", f"{p(float(np.median([r['error'] for r in X])))} of the volatility level")])
    if v := S.get("SPY"):
        r = next(x for x in X if x["symbol"] == "SPY" and x["horizon"] == "month")
        out += chart(C, "reg_vol", "S&P 500 fund: volatility over the next month, forecast and actual, % a year", [("Actual", v["vol"]["y"].dropna(), B), ("Forecast", v["vol"]["f"], A)], 260, "num0",
                     src="Each date shows the forecast made that day and what followed. The actual line stops a month ago, because the newest forecasts are not finished.")
        out += two(points(v["vol"], r["days"], f"Volatility: R² {p(r['r2'])}", "%"), points(v["ret"], r["days"], f"Return, same method: R² {rp.n(100 * r['return_r2'], 0, '%')}", "%"))
        out += note("S&P 500 fund, one dot a month. Dots near the dashed line are good forecasts. R² is measured on logs of volatility. " + R2)
    out += grp("Accuracy and today's forecast") + '<div class="rp scroll">' + rp.table(["Market", "Period", "R²", "R², last month repeated", "R², same method on return", "80% range held", "Volatility last month", "Forecast (80% range)", "Normal move", "Verdict"],
        [[esc(r["name"]), f"<span class='nw'>next {r['horizon']}</span>", f"<b>{p(r['r2'])}</b>", p(r["r2_last"]), rp.n(100 * r["return_r2"], 0, "%"), p(r["held"]), p(r["recent"]),
          f"<span class='nw'>{p(r['now']['f'])} ({p(r['now']['lo'])} to {p(r['now']['hi'])})</span>", f"±{p(r['move'], 1)}", "Passed" if r["passed"] else "Not proven"] for r in X], (0, 1)) + "</div>"
    out += note("Normal move: one standard deviation over the period; about two in three moves stay inside it. Volatility is per year. A pass means better than repeating last month and better than a weighted average of recent days. "
                "It is a risk tool, not a trading edge, so it is kept out of the count of return tests.")
    return out + line(Z, C)


def line(Z: Row, C: Row) -> str:
    L = Z.get("line")
    if not L:
        return gone(Z, "The price trend line", "line")
    out = grp("The straight line through price: a good fit, a poor forecast")
    out += chart(C, "reg_line", f"{L['name']} and its straight trend line, three years", [("Trend line, extended one month", L["path"], B), (L["name"], L["price"], A)], 240, "num0")
    gap = L["last"] / L["path"].iloc[L["window"] - 1] - 1
    return out + (f"<p>The line fits the past well: R² {p(L['now_fit'])} now and {p(L['fit'])} in a typical window. As a forecast one month ahead it did <b>worse than assuming no change</b>. "
                  f"Over {L['n']} separate months its R² was {rp.n(L['r2'], 1)}, and it named the direction {p(L['hit'])} of the time. Always saying up was right {p(L['up'])} of the time.</p>"
                  if L["r2"] < 0 else f"<p>R² inside the window: {p(L['now_fit'])}. One month ahead, against no change: {p(L['r2'])}, over {L['n']} separate months.</p>") + note(
        f"Price is {p(abs(gap), 1)} {'above' if gap > 0 else 'below'} the line today. That is a description. The line is redrawn with every new price, so it always looks right afterwards.")


def alpha(Z: Row | None, C: Row) -> str:
    D = (Z or {}).get("alpha")
    if not D or not D["rows"]:
        return gone(Z, "The alpha analysis", "alpha")
    X, Q = sorted(D["rows"], key=lambda r: -r["t"]), D["lasting"]
    found = [r for r in X if r["found"]]
    ready = [r for r in found if r["grade"] == "Supported"]
    names = "; ".join(esc(r["name"]) for r in found)
    out = lead(f"{len(found) if found else 'None'} of {len(X)} strategies earned something the market does not explain. {'None of them' if not ready else len(ready)} also passed {'its' if len(ready) < 2 else 'their'} own main test.",
               "Alpha is the return left after removing what simply holding the market would have earned. Beta is how strongly a strategy follows the market.")
    fund = [r for r in X if r["main"] == "SPY" and r["name"] != "Oil carry"]
    out += evidence(f"{sum(r['alpha'] < 0 for r in fund)} of {len(fund)} fund strategies have negative alpha: holding their market exposure directly paid more.",
                    f"Alpha found: {names}." if found else "No strategy has alpha that survives the checks.",
                    "Alpha in the past is not alpha today. Compare the whole period with the last three years, and read the risk notes in Risk premia and coins." if found else "What these strategies earned came from market exposure.",
                    "Keep the forward record running. Nothing here is approved for trading." if not ready else "A candidate for the risk review, which has the last word.",
                    [("Returns", "weekly, above Treasury bills, after costs"), ("Errors", "allow for changing volatility"), ("Correction", f"{len(X)} strategies tested together")])
    rng = lambda r: f"<span class='nw'>{dp(r['alpha'])} ({rp.n(100 * r['low'], 1)} to {rp.n(100 * r['high'], 1)})</span>"  # noqa: E731
    out += grp("Strategies") + '<div class="rp scroll">' + rp.table(["Strategy", "Alpha", "Own main test", "Return a year", "Alpha a year (95% range)", "Alpha, last 3 years", "Beta", "Explained by markets", "Since"],
        [[f"<b>{esc(r['name'])}</b>", "Found" if r["found"] else "Not proven", esc(r["grade"]), dp(r["year"]), rng(r), dp(r["recent"]), rp.n(r["beta"][r["main"]], 2), p(r["r2"]), r["from"][:4]] for r in X], (0, 1, 2)) + "</div>"
    out += note("Return is above Treasury bills. Fund strategies are measured against stocks, Treasuries, gold and oil together; beta is to the S&P 500. Coin rules are measured against Bitcoin and Ethereum; beta is to Bitcoin. "
                "Found: survives the correction, positive in both halves and in the last three years. Sales of volatility are left out, because they are measured in points.")
    top = sorted((r for r in X if r["main"] != "SPY"), key=lambda r: -r["t"])[:3]
    a = chart(C, "alpha_coin", "Coin rules: summed return without the market part, %", [(r["name"], r["curve"], c) for r, c in zip(top, (A, B, "var(--s3)"))], 240, "num0", [0]) if top else ""
    f3 = sorted(fund, key=lambda r: -r["t"])[:3]
    b = chart(C, "alpha_fund", "Fund strategies: summed return without the market part, %", [(r["name"], r["curve"], c) for r, c in zip(f3, (A, B, "var(--s3)"))], 240, "num0", [0]) if f3 else ""
    out += two(a, b) + note("The three strongest of each kind. Market exposure is estimated over the whole period, so this describes the past.")
    clear = [r for r in D["assets"] if r["clear"]]
    out += grp("Markets and companies against the S&P 500, last three years") + '<div class="rp scroll">' + rp.table(["Asset", "Alpha a year (95% range)", "Beta", "Explained by the S&P 500", "Clear?"],
        [[esc(r["name"]), rng(r), rp.n(r["beta"]["SPY"], 2), p(r["r2"]), "Yes" if r["clear"] else "No"] for r in D["assets"]]) + "</div>"
    out += note(f"{len(clear) if clear else 'None'} of {len(D['assets'])} differ from zero clearly enough after the correction. Beta 1.5: a 1% rise in the S&P 500 came with a 1.5% rise. The companies were picked because they are large today, which flatters them.")
    good = Q["p"] < .05
    out += grp("Does alpha last?") + (f"<p><b>{'Somewhat' if good else 'Not in sector funds'}.</b> Ranking sectors on last year's alpha {'helped' if good else 'did not help'} to pick the next quarter's winners: average rank correlation {rp.n(Q['ic'], 2)} "
            f"(1 is perfect, 0 is chance; p {rp.n(Q['p'], 2)}), over {Q['n']} separate quarters. The ranking pointed the right way in {p(Q['positive'])} of them.</p>")
    return out + more("All checks", rp.table(["Strategy", *X[0]["checks"], "p", "First half", "Second half", "Alpha against the main market alone"],
                      [[esc(r["name"]), *("Yes" if v else "No" for v in r["checks"].values()), rp.n(r["p"], 3), dp(r["halves"][0]), dp(r["halves"][1]), dp(r["simple"])] for r in X], (0,)))


GUIDE = (  # fact, name, decimals, unit, what it is, why it matters
    ("cpi_yoy", "Inflation (CPI)", 1, "%", "How much consumer prices rose in a year. The Fed aims for about 2% on a similar measure.", "High inflation keeps interest rates high, which weighs on stocks, bonds and crypto."),
    ("fed_upper", "Fed policy rate, upper end", 2, "%", "What the central bank sets for overnight money.", "A higher rate makes cash more attractive and borrowing dearer."),
    ("y10", "10-year Treasury yield", 2, "%", "What the US government pays to borrow for ten years.", "It is the yardstick for all other assets. A quick rise hurts technology shares most."),
    ("hy_spread", "Credit spread, risky companies", 2, " pts", "Extra interest risky companies pay above the government.", "In our data credit spreads move with stocks more than yields, oil or the dollar do. Widening is a warning."),
    ("payrolls", "Jobs added in the month", 0, "k", "New jobs outside farming.", "Weak numbers raise fear of recession, but also hope for lower rates. The market reaction can go either way."),
    ("unemployment", "Unemployment rate", 1, "%", "Share of the workforce looking for a job.", "Low is healthy. A steady rise from its low has often come with a recession."),
    ("claims", "New jobless claims, a week", 0, "k", "People asking for unemployment pay for the first time.", "The fastest look at layoffs. It rises early when the economy turns."),
    ("gdpnow", "Growth estimate, this quarter", 1, "%", "The Atlanta Fed's running estimate of growth, at a yearly rate.", "Slower growth means slower profits. It is an estimate and can change a lot."),
    ("vix", "VIX", 1, "", "The move option buyers expect in the S&P 500, per year.", "High means fear. It helps to forecast how far prices move, not which way."),
)


def guide(F: Row, vix: pd.Series | None = None) -> str:
    F = dict(F)
    if ok(F.get("y10")) and ok(F.get("y10_d1")):
        F["y10_prev"] = F["y10"] - F["y10_d1"] / 100
    if vix is not None and len(v := vix.dropna()) > 1:
        F["vix"], F["vix_prev"] = float(v.iloc[-1]), float(v.iloc[-2])
    rows = [[f"<b>{esc(n)}</b>", rp.n(F[k], d, u), rp.n(F.get(f"{k}_prev"), d, u), a, b] for k, n, d, u, a, b in GUIDE if ok(F.get(k))]
    if not rows:
        return ""
    return grp("The important data, in plain words") + '<div class="rp scroll">' + rp.table(["Number", "Now", "Before", "What it is", "Why it matters"], rows, (0, 3, 4)) + "</div>" + note("k: thousand. Now: the latest published value. Before: the value published just before it, a day, week or month earlier. The effects are the usual ones. No macro number passed our test as a forecast of direction."
        + (" The yearly inflation rate of the month before is missing, because the official series has a gap." if ok(F.get("cpi_yoy")) and not ok(F.get("cpi_yoy_prev")) else ""))
