"""Risk stance, rule-based investment insights and the risk ranking.

Each insight rule looks for one measurable condition and returns None when it is absent, so a quiet
week gives fewer insights. `strength` (how unusual the move is) orders them. Implications are general
market research: they name exposures and never tell the reader to buy or sell."""
from __future__ import annotations

from typing import Any

import pandas as pd

Row = dict[str, Any]


def sgn(x: float, dec: int = 1, unit: str = "%") -> str:
    """Signed number with a true minus sign."""
    s = f"{abs(x):,.{dec}f}"
    zero = not s.strip("0.,")
    return ("" if zero else "−" if x < 0 else "+") + s + unit


def signals(rows: dict[str, Row], facts: dict[str, float], rel: list[Row]) -> list[tuple[str, int, str]]:
    """Seven votes: +1 supports risk taking, -1 opposes it, 0 is mixed or unknown."""
    out = []

    def vote(name: str, ok: bool, v: int, text: str) -> None:
        if ok:
            out.append((name, v, text))
    sp, btc, vix = rows.get("^GSPC"), rows.get("BTC-USD"), rows.get("^VIX")
    tr = {"Up": 1, "Down": -1}
    if sp:
        vote("S&P 500 trend", True, tr.get(sp["trend"], 0), f"{sp['trend']}, {sgn(sp['from_high'])} from its high")
    if btc:
        vote("Bitcoin trend", True, tr.get(btc["trend"], 0), f"{btc['trend']}, {sgn(btc['from_high'])} from its high")
    if vix:
        v = vix["last"]
        vote("Volatility (VIX)", True, 1 if v < 17 else -1 if v > 22 else 0, f"{v:.1f}")
    if "hy_spread" in facts:
        c = facts.get("hy_spread_chg28", float("nan"))
        vote("Credit spreads", c == c, 1 if c < -.1 else -1 if c > .1 else 0,
             f"{facts['hy_spread']:.2f}%, {sgn(c * 100, 0, ' bp')} in a month")
    if "nfci" in facts:
        c = facts.get("nfci_chg28", float("nan"))
        vote("Financial conditions", c == c, 1 if c < -.02 else -1 if c > .02 else 0,
             "easing" if c < -.02 else "tightening" if c > .02 else "little changed")
    if "real10_m1" in facts:
        c = facts["real10_m1"]
        vote("Real yields", True, 1 if c < -10 else -1 if c > 10 else 0, f"{sgn(c, 0, ' bp')} in a month")
    if "fear_greed" in facts:
        v = facts["fear_greed"]
        vote("Crypto sentiment", True, 1 if v > 55 else -1 if v < 45 else 0, f"{v:.0f} of 100")
    return out


def stance(sig: list[tuple[str, int, str]]) -> tuple[str, int]:
    """Risk-on or risk-off needs a net three votes; fewer than five usable signals is 'Unclear'."""
    if len(sig) < 5:
        return "Unclear", 0
    n = sum(v for _, v, _ in sig)
    return ("Risk-on" if n >= 3 else "Risk-off" if n <= -3 else "Neutral"), n


def build(rows: dict[str, Row], facts: dict[str, float], rel: list[Row], corr: pd.DataFrame,
          next_event: str) -> list[dict[str, Any]]:
    """Insights ordered by strength. Every number comes from the rows and facts passed in."""
    R, F, out = rows, facts, []

    def add(tag: str, strength: float, title: str, obs: str, ev: str, imp: str, cat: str, inv: str) -> None:
        out.append({"tag": tag, "strength": float(strength), "title": title, "observation": obs, "evidence": ev,
                    "implication": imp, "catalyst": cat, "invalidation": inv})

    def lvl(r: Row, side: str) -> str:
        x = r.get(side)
        return f"{x[0]:,.{r['dec']}f} ({x[1]})" if x else "a new one-year extreme"
    sp, nd, btc, gold, oil, rut = (R.get(k) for k in ("^GSPC", "^NDX", "BTC-USD", "GC=F", "CL=F", "^RUT"))
    if sp and sp["trend"] != "Up" and sp["w1"] > 0 and abs(sp["z_w1"]) >= 1:
        add("Equities", abs(sp["z_w1"]) + .5, "A strong rebound inside an unrepaired trend",
            f"The S&P 500 rose {sp['w1']:.1f}% in five sessions but is still {abs(sp['from_high']):.1f}% below its "
            "one-year high.",
            f"Trend reading: {sp['trend'].lower()}. Next resistance is {lvl(sp, 'resistance')}. RSI {sp['rsi']:.0f}.",
            "Rebounds below long averages are fragile. Broad index exposure earns confirmation only above "
            "resistance.", next_event, f"A close above {lvl(sp, 'resistance')} repairs the trend."
            if sp["resistance"] else "A new one-year high repairs the trend.")
    if rel:
        top, low = rel[0], rel[-1]
        if top["w1"] - low["w1"] >= 4:
            add("Sector rotation", (top["w1"] - low["w1"]) / 4, f"{top['name']} led, {low['name'].lower()} lagged",
                f"{top['name']} beat the S&P 500 by {top['w1']:.1f} points this week; {low['name'].lower()} trailed by "
                f"{abs(low['w1']):.1f}.",
                f"Over three months the gaps are {sgn(top['m3'], 1, '')} and {sgn(low['m3'], 1, '')} points. "
                f"{sum(r['w1'] > 0 for r in rel)} of {len(rel)} groups beat the index.",
                "Few groups beating the index means concentrated leadership: index returns then depend on one theme."
                if sum(r["w1"] > 0 for r in rel) <= len(rel) / 3 else
                "Several groups beat the index, so the move does not rest on one theme.",
                "Company results and export policy for the leading group",
                f"{top['name']} falling behind the S&P 500 for a full week.")
    if "real10_w1" in F and "breakeven_chg7" in F and abs(F["y10_w1"]) >= 8:
        up = F["y10_w1"] > 0
        real = abs(F["real10_w1"]) > abs(F["breakeven_chg7"] * 100)
        add("Rates", abs(F["y10_w1"]) / 8, f"Yields {'rose' if up else 'fell'} because of "
            f"{'real rates' if real else 'inflation expectations'}",
            f"The 10-year yield moved {sgn(F['y10_w1'], 0, ' bp')} in a week to {F['y10']:.2f}%.",
            f"Real yield {sgn(F['real10_w1'], 0, ' bp')} to {F['real10']:.2f}%; market inflation expectations "
            f"{sgn(F['breakeven_chg7'] * 100, 0, ' bp')} to {F['breakeven']:.2f}%.",
            ("Higher real yields raise the hurdle for long-duration growth stocks, gold and crypto."
             if up else "Lower real yields relieve growth stocks, gold and crypto.") if real else
            "The move reflects inflation pricing, which favors commodities over nominal bonds.",
            next_event, f"The 10-year real yield moving back {'below' if up else 'above'} "
            f"{F['real10'] - F['real10_w1'] / 100:.2f}%.")
    if "hikes_priced" in F and abs(F["hikes_priced"]) >= 25:
        up = F["hikes_priced"] > 0
        add("Policy", abs(F["hikes_priced"]) / 35, f"The 2-year yield prices {'more hikes' if up else 'cuts'}",
            f"The 2-year yield is {F['y2']:.2f}%, {abs(F['hikes_priced']):.0f} bp {'above' if up else 'below'} the "
            f"middle of the Fed's range ({F['fed_mid']:.2f}%).",
            f"Core CPI is {F['core_cpi_yoy']:.1f}% on the year and {F['core_cpi_ann3']:.1f}% annualized over three "
            "months. The gap also includes a term premium, so it is not a pure forecast.",
            "Cash and short bills pay more than before and compete with assets that have no yield."
            if up else "Falling policy expectations favor longer bonds and rate-sensitive assets.",
            next_event, f"The 2-year yield falling below {F['fed_upper']:.2f}%, the top of the Fed's range."
            if up else f"The 2-year yield rising above {F['fed_mid']:.2f}%.")
    if btc and nd and nd["w1"] - btc["w1"] >= 3:
        c = corr.loc["Bitcoin", "Nasdaq 100"] if "Bitcoin" in corr and "Nasdaq 100" in corr else float("nan")
        add("Digital assets", (nd["w1"] - btc["w1"]) / 4, "Bitcoin is not sharing the equity rebound",
            f"Bitcoin returned {sgn(btc['w1'])} in seven days against {sgn(nd['w1'])} for the Nasdaq 100 in five sessions.",
            (f"Their 60-day correlation is {c:.2f}. " if c == c else "")
            + f"Bitcoin is {abs(btc['from_high']):.0f}% below its one-year high, with RSI {btc['rsi']:.0f}.",
            "Weak participation in a risk rally points to selling specific to crypto, so equity strength alone "
            "is not a reason to expect a crypto recovery.",
            "Spot ETF flows and the next resistance test", f"A daily close above {lvl(btc, 'resistance')}.")
    if oil and abs(oil["w1"]) >= 4 or oil and abs(oil["d1"]) >= 2.5:
        be = F.get("breakeven_chg7", 0) * 100
        calm = abs(be) < 8
        add("Commodities", abs(oil["d1"]) / 2, f"Oil {'jumped' if oil['d1'] > 0 else 'fell'}, "
            f"{'but inflation pricing is calm' if calm else 'and inflation pricing moved too'}",
            f"WTI moved {sgn(oil['d1'])} in a day and {sgn(oil['w1'])} in a week, to US${oil['last']:.2f}.",
            f"Ten-year inflation expectations changed {sgn(be, 0, ' bp')} in a week, to {F['breakeven']:.2f}%."
            if "breakeven" in F else "",
            "Bond markets treat the oil move as temporary. Energy producers are the direct exposure; airlines and "
            "consumers carry the cost if it lasts." if calm else
            "The oil move is feeding inflation pricing, which limits how far central banks can ease.",
            "Shipping and supply headlines", f"WTI closing {'below' if oil['d1'] > 0 else 'above'} "
            f"{lvl(oil, 'support' if oil['d1'] > 0 else 'resistance')}.")
    if gold and "real10_w1" in F and gold["w1"] * F["real10_w1"] > 0 and abs(F["real10_w1"]) >= 5:
        add("Gold", abs(F["real10_w1"]) / 8, "Gold is moving against its usual rate signal",
            f"Gold returned {sgn(gold['w1'])} this week while the real 10-year yield moved "
            f"{sgn(F['real10_w1'], 0, ' bp')}.", f"Trend {gold['trend'].lower()}, RSI {gold['rsi']:.0f}, managed-money "
            f"positioning at the {gold.get('cot_pct', float('nan')):.0f}th percentile of three years.",
            "Demand other than rates is at work, so gold is diversifying rate risk for now.",
            next_event, f"A close below {lvl(gold, 'support')}.")
    if sp and "hy_spread" in F and sp["from_high"] <= -5 and F.get("hy_spread_chg91", 9) < .5:
        add("Credit", 1.0, "Credit has not confirmed the equity correction",
            f"The high-yield spread is {F['hy_spread']:.2f}% while the S&P 500 is {abs(sp['from_high']):.1f}% below its high.",
            f"The spread changed {sgn(F['hy_spread_chg91'] * 100, 0, ' bp')} in three months.",
            "Lenders are not pricing recession. The correction looks like a valuation and rates event, not a "
            "credit one.", "Year-end funding and refinancing news",
            f"The spread widening above {F['hy_spread'] + 1:.1f}%.")
    if F.get("hy_spread_chg91", 0) >= .5:
        c = F["hy_spread_chg91"] * 100
        add("Credit", c / 50, "Credit is repricing, not only stocks",
            f"The high-yield spread widened {c:.0f} bp in three months to {F['hy_spread']:.2f}%.",
            f"It moved {sgn(F['hy_spread_chg28'] * 100, 0, ' bp')} in the last month. Higher-risk borrowers now pay "
            "more on top of higher Treasury yields.",
            "Lenders are asking for more protection, which makes leveraged and unprofitable companies the weak "
            "point. Balance-sheet quality matters more than sector.", "Year-end funding and refinancing news",
            f"The spread falling back below {F['hy_spread'] - c / 200:.1f}%.")
    if sp and rut and abs(rut["m1"] - sp["m1"]) >= 2.5:
        d = rut["m1"] - sp["m1"]
        add("Relative strength", abs(d) / 4, f"Small companies are {'leading' if d > 0 else 'lagging'}",
            f"The Russell 2000 returned {sgn(rut['m1'])} in a month against {sgn(sp['m1'])} for the S&P 500.",
            f"Russell trend {rut['trend'].lower()}; it is {abs(rut['from_high']):.1f}% below its high.",
            "Small companies carry more floating-rate debt, so they are the cleaner read on higher policy rates."
            if d < 0 else "Leadership from small companies signals confidence in domestic growth.",
            next_event, "The one-month gap closing.")
    return sorted(out, key=lambda x: -x["strength"])


def risks(rows: dict[str, Row], facts: dict[str, float], rel: list[Row], corr: pd.DataFrame, near: list[Row],
          impact: dict[str, int], judged: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank = assumed impact (config) x warning level 0-3 (measured, or `judged` with a source)."""
    F, out, vix, sp = facts, [], rows.get("^VIX"), rows.get("^GSPC")

    def add(key: str, name: str, level: int, why: str, watch: str, basis: str = "measured") -> None:
        out.append({"key": key, "name": name, "level": level, "impact": impact[key], "score": level * impact[key],
                    "why": why, "watch": watch, "basis": basis})
    grade = lambda v, cuts: sum(v >= c for c in cuts)  # noqa: E731
    if "core_cpi_ann3" in F:
        add("inflation", "Inflation surprise", grade(max(F["core_cpi_ann3"], F["core_cpi_yoy"]), (2.3, 2.8, 3.3)),
            f"Core CPI runs at {F['core_cpi_ann3']:.1f}% annualized over three months and core PCE at "
            f"{F.get('core_pce_yoy', float('nan')):.1f}% on the year, against a 2% target.",
            "Monthly core PCE of 0.3% or more")
    if "hikes_priced" in F:
        add("central_banks", "Central bank tightening", grade(abs(F["hikes_priced"]), (15, 35, 60)),
            f"The 2-year yield sits {F['hikes_priced']:.0f} bp above the middle of the Fed's range, so markets already "
            "price more tightening and can be surprised either way.", "Fed speeches and the January decision")
    if "hy_spread" in F:
        lv = grade(F["hy_spread"], (3.5, 4.5, 6)) + (F.get("hy_spread_chg91", 0) >= 1)
        lv = 3 if F.get("unemployment_chg91", 0) >= .3 else min(3, lv)
        add("recession", "Recession", lv,
            f"High-yield spread {F['hy_spread']:.2f}% ({sgn(F.get('hy_spread_chg91', 0) * 100, 0, ' bp')} in three "
            f"months), unemployment {F.get('unemployment', float('nan')):.1f}%, payrolls "
            f"averaging {F.get('payrolls_3m', float('nan')):.0f}k a month over three months, GDPNow "
            f"{F.get('gdpnow', float('nan')):.1f}%.", "Claims above 250k or a spread above 4.5%")
    if "nfci" in F:
        res = F.get("reserves_chg91", 0) * 1000
        add("liquidity", "Liquidity", grade(F["nfci"], (-.4, -.1, .2)) if res > -150 else
            max(2, grade(F["nfci"], (-.4, -.1, .2))),
            f"Financial conditions index {sgn(F['nfci'], 2, '')} (below zero is loose). Bank reserves changed "
            f"{sgn(res, 0, '')} billion dollars in three months.", "Funding rates over year-end")
    if vix and sp:
        add("volatility", "Market volatility", grade(vix["last"], (17, 22, 30)),
            f"VIX {vix['last']:.1f}. The S&P 500's realized volatility is {sp['vol']:.0f}%, higher than "
            f"{sp['vol_pct']:.0f}% of the past five years.", "VIX back above 25")
    breadth = next((r for r in rel if r["symbol"] == "RSP"), None)
    if breadth:
        add("concentration", "Concentration", grade(-breadth["w1"], (.5, 1, 2)),
            f"The equal-weight S&P 500 trailed the index by {abs(breadth['w1']):.1f} points this week."
            if breadth["w1"] < 0 else f"The equal-weight index beat the S&P 500 by {breadth['w1']:.1f} points.",
            "Equal-weight index relative to the S&P 500")
    big = [e for e in near if e["importance"] == 3]
    add("events", "Scheduled events", min(3, len(big)),
        f"{len(big)} high-importance release{'s' if len(big) != 1 else ''} in the next two weeks, in thin holiday trading."
        if near and near[0]["time"].month == 12 else f"{len(big)} high-importance releases in the next two weeks.",
        big[0]["name"] if big else "No major release")
    for k, j in judged.items():
        if not j.get("source"):
            raise ValueError(f"judged risk without a source: {k}")
        add(k, j["name"], int(j["level"]), j["why"], j["watch"], "analyst judgement")
    return sorted(out, key=lambda r: (-r["score"], -r["impact"]))
