"""Analytics of the institutional research chapters: breadth, flows, positioning, volatility, sectors, earnings, factors, regimes, stress.

Every function takes data and returns plain numbers. Missing input gives None, and the page then says so."""
from __future__ import annotations

import hashlib
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models import macro_stress, market_regimes, monte_carlo

Row = dict[str, Any]
CODE = (macro_stress, market_regimes, monte_carlo)


def rank_pct(s: pd.Series, n: int) -> float:
    """Share of the last n values at or below the latest one."""
    x = s.dropna().tail(n)
    return float((x <= x.iloc[-1]).mean()) if len(x) > 20 else float("nan")


def ret(s: pd.Series, n: int) -> float:
    s = s.dropna()
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else float("nan")


def ytd(s: pd.Series) -> float:
    s = s.dropna()
    old = s[s.index.year < s.index[-1].year]
    return float(s.iloc[-1] / old.iloc[-1] - 1) if len(old) else float("nan")


def naive(s: pd.Series) -> pd.Series:
    return s if s.index.tz is None else s.tz_localize(None)


# ------------------------------------------------------------------ C. breadth
def contribution(C: pd.DataFrame, w: pd.Series, n: int) -> Row:
    """Return points of each member over n days: start weight times return. The start weight is taken back from today's."""
    r = C.iloc[-1] / C.iloc[-1 - n] - 1
    w0 = w / (1 + r)
    w0 /= w0.sum()
    c = (w0 * r).dropna().sort_values(ascending=False)
    return {"index": float(c.sum()), "top10": float(c.reindex(w.nlargest(10).index).sum()), "share_up": float((r.dropna() > 0).mean()),
            "median": float(r.median()), "best": c.head(5).to_dict(), "worst": c.tail(5).iloc[::-1].to_dict()}


def breadth(C: pd.DataFrame, V: pd.DataFrame, weights: pd.Series, M: pd.DataFrame, spy: pd.Series, rsp: pd.Series) -> Row:
    """Participation of today's S&P 500 members. Past values use today's members, so they look slightly too good."""
    day = spy.dropna().index[-1]
    C, V = C.loc[:day], V.loc[:day]
    live = C.columns[C.loc[day].notna()] if day in C.index else C.columns[:0]
    if len(live) < 400:
        raise ValueError(f"only {len(live)} members have a close on {day.date()}")
    C, V = C[live], V[live]
    up, dn = (C.diff() > 0).sum(axis=1), (C.diff() < 0).sum(axis=1)
    above = {}
    for n in (20, 50, 200):
        ma = C.rolling(n).mean()
        above[n] = ((C > ma).sum(axis=1) / ma.notna().sum(axis=1).replace(0, np.nan)).tail(504)
    hi, lo = (C >= C.rolling(252).max()).sum(axis=1), (C <= C.rolling(252).min()).sum(axis=1)
    dv = C * V
    uv = dv.where(C.diff() > 0).sum(axis=1) / dv.where(C.diff() != 0).sum(axis=1)
    w = weights.reindex(live).fillna(0)
    w /= w.sum()
    sector = M["sector"].reindex(live)
    ma50, m1 = C.iloc[-1] > C.tail(50).mean(), C.iloc[-1] > C.iloc[-22]
    secs = {s: {"n": int(len(x)), "above50": float(ma50[x].mean()), "up_month": float(m1[x].mean()), "weight": float(w[x].sum())}
            for s, x in sector.groupby(sector).groups.items()}
    rel = (rsp / spy).dropna()
    out = {"date": str(day.date()), "members": len(live), "up": int(up.iloc[-1]), "down": int(dn.iloc[-1]), "up5": int(up.tail(5).sum()), "down5": int(dn.tail(5).sum()),
           "above": {n: float(a.iloc[-1]) for n, a in above.items()}, "above_m": {n: float(a.iloc[-22]) for n, a in above.items()},
           "highs": int(hi.iloc[-1]), "lows": int(lo.iloc[-1]), "up_volume": float(uv.iloc[-1]), "up_volume5": float(uv.tail(5).mean()),
           "top10_weight": float(w.nlargest(10).sum()), "effective": float(1 / (w ** 2).sum()), "top10": w.nlargest(10).to_dict(),
           "contrib": {k: contribution(C, w, n) for k, n in (("week", 5), ("month", 21), ("quarter", 63))}, "sectors": secs,
           "equal_vs_cap": {k: ret(rsp, n) - ret(spy, n) for k, n in (("week", 5), ("month", 21), ("quarter", 63), ("year", 252))}}
    out["series"] = {"ad": (up - dn).tail(504).cumsum(), "above": above, "spy": spy.tail(504), "rel": rel.tail(504) / rel.iloc[-504], "hl": (hi - lo).tail(252)}
    A, m = out["above"], out["contrib"]["month"]
    tests = [("More stocks rose than fell this week", out["up5"] > out["down5"]), ("More than half are above their 50-day average", A[50] > .5),
             ("More than half are above their 200-day average", A[200] > .5), ("More 52-week highs than lows", out["highs"] > out["lows"]),
             ("Equal-weight index beat the normal index over a month", out["equal_vs_cap"]["month"] > 0), ("The typical stock rose over a month", m["median"] > 0)]
    k = sum(b for _, b in tests)
    near, div = spy.iloc[-1] / spy.tail(63).max() - 1, []
    if ret(spy, 21) > 0 and A[50] < out["above_m"][50]:
        div.append("The index rose over a month while fewer stocks stayed above their 50-day average.")
    if near > -.02 and A[200] < .5:
        div.append("The index is close to its three-month high, but fewer than half of its stocks are above their 200-day average.")
    if ret(spy, 5) > 0 and out["equal_vs_cap"]["week"] < -.005:
        div.append("This week's gain came mostly from the largest companies. The equal-weight index lagged.")
    if ret(spy, 21) < 0 and A[50] > out["above_m"][50]:
        div.append("The index fell over a month while more stocks moved above their 50-day average. That is an improvement under the surface.")
    return out | {"tests": tests, "score": k, "verdict": "Broad" if k >= 5 else "Mixed" if k >= 3 else "Narrow", "divergences": div, "from_high": float(spy.iloc[-1] / spy.tail(252).max() - 1)}


# ------------------------------------------------------------------ D. cross-asset relationships
def relationships(S: dict[str, pd.Series], cfg: Row) -> list[Row]:
    """Rolling correlation of daily changes. Yields use differences, everything else log returns."""
    chg = lambda x, k: x.diff() if k in ("US10Y", "REAL10", "BE10") else np.log(x.where(x > 0)).diff()  # noqa: E731
    out = []
    for name, a, b, sign in cfg["pairs"]:
        if a not in S or b not in S:
            out.append({"name": name, "missing": a if a not in S else b})
            continue
        d = pd.concat([S[a], S[b]], axis=1, keys=["a", "b"]).dropna()
        z = pd.concat([chg(d["a"], a), chg(d["b"], b)], axis=1, keys=["a", "b"]).dropna()
        r30, r90, r252 = (z["a"].rolling(n).corr(z["b"]) for n in (*cfg["windows"], 252))
        if r252.dropna().empty:
            out.append({"name": name, "missing": "a full year of history"})
            continue
        now, base = float(r30.iloc[-1]), float(r252.iloc[-1])
        out.append({"name": name, "sign": sign, "r30": now, "r90": float(r90.iloc[-1]), "r252": base, "rank": rank_pct(r30, 1260), "break": abs(now - base) > cfg["break_gap"],
                    "odd": bool(sign and now * sign < -.2), "series": r90.dropna().tail(756), "date": str(z.index[-1].date())})
    return out


def liquidity_link(btc: pd.Series, net: pd.Series) -> Row | None:
    """Bitcoin and US net liquidity: four-week changes, sampled every four weeks so that windows do not overlap."""
    d = pd.concat([np.log(btc).reindex(net.index, method="ffill", limit=5), net], axis=1, keys=["b", "l"]).dropna().iloc[::-4].iloc[::-1].diff().dropna().tail(65)
    return {"r": float(d["b"].corr(d["l"])), "n": len(d), "band": float(1.96 / math.sqrt(len(d)))} if len(d) >= 40 else None


# ------------------------------------------------------------------ E. flows and positioning
def flow(d: pd.DataFrame) -> pd.Series:
    """Daily net flow in dollars: change in shares outstanding times value per share. A share split is not a flow."""
    k = d["shares"] / d["shares"].shift()
    split = ((k > 1.4) | (k < .7)) & ((d["assets"] / d["assets"].shift() - 1).abs() < .15)
    return (d["shares"].diff() * d["nav"]).where(~split, 0.0).iloc[1:]


def flows(raw: Row, names: dict[str, Row]) -> list[Row]:
    out = []
    for s, x in names.items():
        d = raw.get(f"flow {s}")
        if d is None or len(d) < 300:
            continue
        f, a = flow(d), d["assets"]
        m = f.rolling(20).sum() / a.shift(20)
        out.append({"symbol": s, **x, "date": str(d.index[-1].date()), "assets": float(a.iloc[-1]), "w1": float(f.tail(5).sum()), "m1": float(f.tail(20).sum()), "m3": float(f.tail(63).sum()),
                    "m1_pct": float(m.iloc[-1]), "rank": rank_pct(m, 756), "cum": f.tail(252).cumsum()})
    return out


def crowding(net: float, p: float) -> str:
    """A high rank is a crowded long only when the net position is long and not small (5% of open interest)."""
    if abs(net) < 5 and not .1 < p < .9:
        return "Unusually high" if p >= .9 else "Unusually low"
    if p >= .9:
        return "Crowded long" if net > 0 else "Small short"
    if p <= .1:
        return "Crowded short" if net < 0 else "Small long"
    return "Not extreme"


def positioning(series: dict[str, Any], names: dict[str, str]) -> list[Row]:
    out = []
    for k, d in series.items():
        if not k.startswith("cot ") or k[4:] not in names or len(d) < 52:
            continue
        x = d["net_pct"]
        p = float((x <= x.iloc[-1]).mean())
        out.append({"name": names[k[4:]], "symbol": k[4:], "net": float(x.iloc[-1]), "rank": p, "week": float(x.iloc[-1] - x.iloc[-2]), "month": float(x.iloc[-1] - x.iloc[-5]), "weeks": len(x),
                    "date": str(x.index[-1].date()), "crowd": crowding(float(x.iloc[-1]), p), "series": x})
    return sorted(out, key=lambda r: -r["rank"])


def risk_appetite(F: list[Row], cot: list[Row], rel: Row) -> Row:
    """Six plain votes on whether money moves into risk (+1) or out of it (-1). Small moves count zero."""
    def share(groups: tuple[str, ...]) -> float | None:
        xs = [x for x in F if x.get("group") in groups]
        return sum(x["m1"] for x in xs) / sum(x["assets"] for x in xs) if xs else None

    def sign(v: float | None, cut: float) -> int:
        return 0 if v is None or not math.isfinite(v) or abs(v) < cut else 1 if v > 0 else -1
    eq, cr, sf = share(("Stocks",)), share(("Credit",)), share(("Treasuries", "Cash"))
    n = next((x for x in cot if x["symbol"] == "^GSPC"), None)
    votes = [("Stock funds, four weeks", eq, sign(eq, .005)), ("Corporate bond funds, four weeks", cr, sign(cr, .01)), ("Treasury and bill funds, four weeks", sf, -sign(sf, .01)),
             ("Fund position in S&P 500 futures, four weeks", n and n["month"] / 100, sign(n and n["month"], 1)), ("Cyclical against defensive sectors, one month", rel["cyc_def"], sign(rel["cyc_def"], .01)),
             ("High-yield bonds against Treasuries, one month", rel["hy_ief"], sign(rel["hy_ief"], .005))]
    k = sum(v for *_, v in votes)
    return {"votes": votes, "net": k, "word": "Into risk" if k >= 2 else "Out of risk" if k <= -2 else "No clear direction"}


# ------------------------------------------------------------------ F. volatility and options
def d1(s: float, k: Any, t: Any, v: Any) -> Any:
    return np.log(s / k) / (v * np.sqrt(t)) + v * np.sqrt(t) / 2


def implied(price: np.ndarray, s: float, k: np.ndarray, t: np.ndarray, call: np.ndarray) -> np.ndarray:
    """Black-Scholes volatility by bisection with zero rates. Only short, out-of-the-money options, so rates matter little."""
    from scipy.stats import norm
    lo, hi = np.full(len(k), .01), np.full(len(k), 5.0)
    for _ in range(50):
        v = (lo + hi) / 2
        a = d1(s, k, t, v)
        b = a - v * np.sqrt(t)
        p = np.where(call, s * norm.cdf(a) - k * norm.cdf(b), k * norm.cdf(-b) - s * norm.cdf(-a))
        lo, hi = np.where(p < price, v, lo), np.where(p < price, hi, v)
    return np.where((v > .02) & (v < 4.5), v, np.nan)


def options(x: Row) -> Row:
    """Put/call ratios, skew, expected move and an ESTIMATE of dealer gamma for one fund."""
    from scipy.stats import norm
    d, s = x["chain"].copy(), x["spot"]
    d[["openInterest", "volume"]] = d[["openInterest", "volume"]].fillna(0)
    quoted = (d["bid"] > 0) & (d["ask"] >= d["bid"])
    d["px"], d["t"], d["is_call"] = ((d["bid"] + d["ask"]) / 2).where(quoted, d["lastPrice"]), d["days"].clip(lower=1) / 365, d["side"] == "call"
    otm = d[((d["is_call"] & (d["strike"] >= s)) | (~d["is_call"] & (d["strike"] < s))) & (d["px"] > .02) & d["strike"].between(.7 * s, 1.3 * s)].copy()
    otm["iv"] = implied(otm["px"].to_numpy(float), s, otm["strike"].to_numpy(float), otm["t"].to_numpy(float), otm["is_call"].to_numpy())
    otm = otm.dropna(subset=["iv"])
    exp = []
    for e, g in otm.groupby("expiry"):
        near = g[(g["strike"] / s - 1).abs() < .01]
        if len(near) < 2:
            continue
        atm, t = float(near["iv"].median()), float(g["t"].iloc[0])
        delta = pd.Series(norm.cdf(d1(s, g["strike"], t, g["iv"])), index=g.index) - (~g["is_call"]).astype(float)
        at = {}
        for side, target in ((False, -.25), (True, .25)):
            h = g[g["is_call"] == side]
            at[side] = float(h.loc[(delta[h.index] - target).abs().nsmallest(3).index, "iv"].median()) if len(h) >= 3 else float("nan")
        exp.append({"expiry": e, "days": int(g["days"].iloc[0]), "atm": atm, "skew": at[False] - at[True], "move": atm * math.sqrt(t)})
    iv = d.merge(otm.drop_duplicates(["expiry", "strike"])[["expiry", "strike", "iv"]], on=["expiry", "strike"], how="left")["iv"].to_numpy()
    d["iv"] = iv
    ok = d[d["iv"].notna() & (d["openInterest"] > 0)]
    gamma = norm.pdf(d1(s, ok["strike"], ok["t"], ok["iv"])) / (s * ok["iv"] * np.sqrt(ok["t"]))
    dealer = gamma * ok["openInterest"] * 100 * s * s * .01 * np.where(ok["is_call"], 1, -1)
    by, walls = d.groupby("side")[["openInterest", "volume"]].sum(), d.groupby(["side", "strike"])["openInterest"].sum()
    return {"spot": s, "expiries": exp, "pc_oi": float(by.loc["put", "openInterest"] / by.loc["call", "openInterest"]), "pc_volume": float(by.loc["put", "volume"] / by.loc["call", "volume"]),
            "oi": float(by["openInterest"].sum()), "gamma": float(dealer.sum()), "cover": float(ok["openInterest"].sum() / d["openInterest"].sum()), "quoted": float(quoted.mean()),
            "put_wall": float(walls["put"].idxmax()), "call_wall": float(walls["call"].idxmax())}


def volatility(px: pd.DataFrame, raw: Row, spx: pd.Series, btc: pd.Series, eth: pd.Series) -> Row:
    def g(s: str) -> pd.Series | None:
        return px[s].dropna() if s in px and px[s].notna().any() else None
    names = {"^VIX": "S&P 500 (VIX)", "^VVIX": "The VIX itself (VVIX)", "^SKEW": "Price of crash cover (SKEW)", "^MOVE": "Treasuries (MOVE)", "^GVZ": "Gold (GVZ)", "^OVX": "Oil (OVX)"}
    idx = [{"symbol": s, "name": n, "last": float(x.iloc[-1]), "week": float(x.iloc[-1] - x.iloc[-6]), "rank": rank_pct(x, 1260), "date": str(x.index[-1].date())} for s, n in names.items() if (x := g(s)) is not None]
    term = [(d, float(x.iloc[-1]), float(x.iloc[-22])) for s, d in (("^VIX9D", 9), ("^VIX", 30), ("^VIX3M", 91), ("^VIX6M", 182)) if (x := g(s)) is not None]
    vix, r = g("^VIX"), np.log(spx).diff()
    rv = r.rolling(21).std() * math.sqrt(252) * 100
    gap, after = (vix - rv).dropna(), (vix - rv.shift(-21)).dropna()   # `after` describes the past only
    slope = (vix / g("^VIX3M")).dropna()
    state = "Expanding" if rv.iloc[-1] > rv.iloc[-22] * 1.1 else "Contracting" if rv.iloc[-1] < rv.iloc[-22] * .9 else "Steady"
    crypto = []
    for k, n, c in (("BTC", "Bitcoin", btc), ("ETH", "Ethereum", eth)):
        v, o, h = raw.get(f"dvol {k}"), raw.get(f"options {k}"), np.log(c).diff().rolling(30).std() * math.sqrt(365) * 100
        crypto.append({"name": n, "iv": None if v is None else float(v.iloc[-1]), "rank": None if v is None else rank_pct(v, 900), "week": None if v is None else float(v.iloc[-1] - v.iloc[-8]),
                       "rv": float(h.iloc[-1]), "pc_oi": None if o is None else float(o[o.side == "put"].oi.sum() / o[o.side == "call"].oi.sum())})
    v = float(vix.iloc[-1])
    return {"indices": idx, "term": term, "vix": v, "rv": float(rv.iloc[-1]), "premium": float(gap.iloc[-1]), "premium_rank": rank_pct(gap, 1260),
            "after": {"mean": float(after.mean()), "over": float((after > 0).mean()), "n": len(after), "from": str(after.index[0].year)}, "slope": float(slope.iloc[-1]), "inverted": float((slope > 1).mean()),
            "state": state, "move": {"day": v / math.sqrt(252), "week": v * math.sqrt(5 / 252), "month": v * math.sqrt(21 / 252)}, "crypto": crypto,
            "options": {s: options(x) for s in ("SPY", "QQQ", "IWM") if (x := raw.get(f"chain {s}"))}, "series": {"vix": vix.tail(756), "rv": rv.tail(756)}}


# ------------------------------------------------------------------ G. sectors
def agg_pe(cap: pd.Series, pe: pd.Series) -> float | None:
    """Total value over total earnings. Companies without a positive ratio are left out, which flatters the figure."""
    ok = cap.notna() & (pe > 0)
    return float(cap[ok].sum() / (cap[ok] / pe[ok]).sum()) if ok.sum() >= 5 else None


def sectors(px: pd.DataFrame, raw: Row, cfg: Row, br: Row | None) -> Row:
    spy, info, M, rows = px["SPY"].dropna(), raw.get("info"), raw.get("members"), []
    inv = {v: k for k, v in cfg["gics"].items()}
    F = {x["symbol"]: x for x in flows(raw, {s: {"name": n} for s, n in cfg["sectors"].items()})}
    for s, n in cfg["sectors"].items():
        x = px[s].dropna()
        if x.index[-1] != spy.index[-1]:
            continue
        rs = (x / spy).dropna()
        z = 100 * (rs / rs.rolling(63).mean() - 1)          # strength against its own quarter, in percent
        at = lambda k: [float(z.iloc[-1 - k]), float(z.iloc[-1 - k] - z.iloc[-11 - k])]  # noqa: E731
        own, b = F.get(s, {}), (br or {"sectors": {}})["sectors"].get(inv[s], {})
        row = {"symbol": s, "name": n, "w1": ret(x, 5), "m1": ret(x, 21), "m3": ret(x, 63), "ytd": ytd(x), "rs1": ret(rs, 21), "rs3": ret(rs, 63), "level": at(0)[0], "push": at(0)[1], "trail": [at(k) for k in (15, 10, 5, 0)],
               "above200": bool(x.iloc[-1] > x.tail(200).mean()), "flow": own.get("m1_pct"), "flow_usd": own.get("m1"), "flow_rank": own.get("rank"), "breadth": b.get("above50"), "weight": b.get("weight")}
        row["phase"] = ("Leading" if row["push"] >= 0 else "Weakening") if row["level"] >= 0 else ("Improving" if row["push"] >= 0 else "Lagging")
        if info is not None and M is not None:
            I = info.reindex(M.index[M["sector"] == inv[s]])
            row |= {"pe": agg_pe(I["marketCap"], I["forwardPE"]), "growth": float(I["revenueGrowth"].median()), "eps_growth": float(I["earningsGrowth"].median()), "margin": float(I["operatingMargins"].median())}
        rows.append(row)
    avg = lambda xs, n: float(np.mean([ret(px[s], n) for s in xs]))  # noqa: E731
    pairs = {k: {p: avg(a, n) - avg(b, n) for p, n in (("w1", 5), ("m1", 21), ("m3", 63))} for k, a, b in (
        ("Cyclical minus defensive", cfg["cyclical"], cfg["defensive"]), ("Growth minus value", ["IWF"], ["IWD"]), ("Small minus large companies", ["IWM"], ["SPY"]), ("Chips minus technology", ["SMH"], ["XLK"]))}
    return {"rows": sorted(rows, key=lambda r: -r["rs1"]), "pairs": pairs, "market_pe": agg_pe(info["marketCap"], info["forwardPE"]) if info is not None else None}


# ------------------------------------------------------------------ H. earnings
def earnings(raw: Row, M: pd.DataFrame | None) -> Row | None:
    e, info, cal = raw.get("estimates"), raw.get("info"), raw.get("earnings")
    if e is None or not len(e) or "eps_now" not in e:
        return None
    n = e.drop(columns=[c for c in ("next", "surprise_quarter", "ex_dividend") if c in e]).apply(pd.to_numeric, errors="coerce")
    n["rev30"], n["rev90"] = (n["eps_now"] / n[k].where(n[k] > 0) - 1 for k in ("eps_30d", "eps_90d"))
    n["next_growth"] = n["eps_next"] / n["eps_now"].where(n["eps_now"] > 0) - 1
    keep = ["forwardPE", "revenueGrowth", "operatingMargins", "marketCap", "heldPercentInstitutions", "dividendYield"]
    T = n.join(info.reindex(n.index)[keep] if info is not None else pd.DataFrame(np.nan, index=n.index, columns=keep))
    T["name"], T["sector"] = (M[c].reindex(T.index) if M is not None else T.index for c in ("name", "sector"))
    T["next"] = e.get("next")
    up, dn, s, buys = n["up30"].sum(), n["down30"].sum(), n["surprise"].dropna(), n.get("insider_buys", pd.Series(dtype=float)).dropna()
    grp = T.groupby("sector")[["up30", "down30"]].sum()
    out = {"table": T, "n": len(T), "up": int(up), "down": int(dn), "breadth": float((up - dn) / (up + dn)) if up + dn else None, "raised": int((n["rev30"] > .001).sum()), "cut": int((n["rev30"] < -.001).sum()),
           "median90": float(n["rev90"].median()), "beat": float((s > 0).mean()), "surprise": float(s.median()), "with_surprise": len(s), "insiders": {"bought": int((buys > 0).sum()), "n": len(buys)},
           "sector": {k: (int(r.up30), int(r.down30)) for k, r in grp.iterrows() if r.up30 + r.down30 > 0}, "calendar": []}
    if cal is not None and M is not None:
        c = cal.rename(columns=lambda x: str(x).strip())
        tk = next((k for k in ("Symbol", "Ticker", "index") if k in c), c.columns[0])
        dt = next((k for k in c.columns if "Date" in str(k)), None)
        if dt:
            c = c[c[tk].isin(M.index)].drop_duplicates(tk).sort_values(dt)
            out["calendar"] = [{"symbol": r[tk], "name": M["name"].get(r[tk]), "time": r[dt], "eps": r.get("EPS Estimate"), "cap": r.get("Marketcap")} for _, r in c.iterrows()]
    return out


# ------------------------------------------------------------------ M. factors
def factors(px: pd.DataFrame, raw: Row, cfg: Row, regime: pd.Series) -> Row:
    b, rows, X = px[cfg["benchmark"]].dropna(), [], {}
    for n, s in cfg["factors"].items():
        rel = (px[s] / b).dropna()
        X[n], gap = np.log(rel).diff().dropna(), rel / rel.cummax() - 1
        rows.append({"name": n, "symbol": s, **{k: ret(rel, d) for k, d in (("w1", 5), ("m1", 21), ("m3", 63), ("y1", 252))}, "fall": float(gap.iloc[-1]), "worst": float(gap.min()), "from": str(rel.index[0].year),
                     "te": float(X[n].tail(252).std() * math.sqrt(252)), "rank": rank_pct(rel / rel.shift(252) - 1, 1260), "series": rel.tail(756) / rel.tail(756).iloc[0]})
    D = pd.DataFrame(X)
    out = {"rows": rows, "corr": D.tail(252).corr(), "by_regime": market_regimes.conditional(naive(regime), D, list(market_regimes.TREND)), "from": str(D.dropna().index[0].date())}
    f5, mom = raw.get("french5"), raw.get("frenchmom")
    if f5 is not None and mom is not None:
        F = f5.join(mom.set_axis(["Mom"], axis=1), how="inner").loc["2010":] / 100
        names = {"HML": "Value", "Mom": "Momentum", "RMW": "Profitability", "SMB": "Size", "CMA": "Low investment"}
        R = F[list(names)]
        L = np.log1p(R).cumsum()
        out["french"] = [{"name": v, "y1": float(np.expm1(L[k].iloc[-1] - L[k].iloc[-253])), "mean": float(R[k].mean() * 252), "t": float(R[k].mean() / R[k].std() * math.sqrt(len(R))),
                          "worst": float(np.expm1((L[k] - L[k].cummax()).min()))} for k, v in names.items()]
        out["french_date"], out["french_daily"] = str(F.index[-1].date()), F
    return out


# ------------------------------------------------------------------ O. attribution of the research portfolio
def attribution(nav: pd.DataFrame | None, primary: str | None, F: pd.DataFrame | None, start: str = "2021-01-01") -> Row | None:
    """Active return, tracking error and factor contributions of the saved research portfolio since `start`."""
    import statsmodels.api as sm
    if nav is None or primary is None:
        return None
    n = nav.rename(columns=str)
    n.index = pd.to_datetime(n.index)
    n.index = (n.index.tz_localize(None) if n.index.tz is not None else n.index).normalize()
    p = next((c for c in (primary, "Portfolio") if c in n), n.columns[0])
    h = next(c for c in n if "hold" in c.lower())
    r = n[[p, h]].pct_change(fill_method=None).loc[start:].dropna().set_axis(["p", "b"], axis=1)
    a, yr = r["p"] - r["b"], math.sqrt(252)
    te = float(a.std() * yr)
    out = {"n": len(r), "from": str(r.index[0].date()), "to": str(r.index[-1].date()), "return": float(r["p"].mean() * 252), "bench": float(r["b"].mean() * 252), "active": float(a.mean() * 252), "te": te, "ir": float(a.mean() * 252 / te),
           "beta": float(r["p"].cov(r["b"]) / r["b"].var()), "vol": float(r["p"].std() * yr), "bench_vol": float(r["b"].std() * yr), "active_t": float(a.mean() / a.std() * math.sqrt(len(a)))}
    if F is None:
        return out
    d, nm = r.join(F, how="inner").dropna(), {"Mkt-RF": "Market", "SMB": "Size", "HML": "Value", "RMW": "Profitability", "CMA": "Low investment", "Mom": "Momentum"}
    if len(d) > 250:
        y = d["p"] - d["RF"]
        f = sm.OLS(y, sm.add_constant(d[list(nm)])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out["factors"] = {"rows": [{"name": v, "beta": float(f.params[c]), "t": float(f.tvalues[c]), "contrib": float(f.params[c] * d[c].mean() * 252), "risk": float(f.params[c] * d[c].cov(y) / y.var())} for c, v in nm.items()],
                          "alpha": float(f.params["const"] * 252), "alpha_t": float(f.tvalues["const"]), "r2": float(f.rsquared), "to": str(d.index[-1].date()), "excess": float(y.mean() * 252), "n": len(d)}
    return out


# ------------------------------------------------------------------ N. forecast accuracy
def _f1(tp: int, fp: int, fn: int) -> Row:
    pr, rc = tp / (tp + fp) if tp + fp else None, tp / (tp + fn) if tp + fn else None
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr and rc else None}


def accuracy(log: list[Row]) -> Row:
    """Scores of settled live forecasts. The direction call is the side of 50% for a rise. Errors are in percent of the outcome."""
    d = [r for r in log if r.get("actual") is not None]
    if not d:
        return {"n": 0, "pending": len(log)}
    up, call = np.array([r["actual"] > r["spot"] for r in d]), np.array([r["p_up"] >= .5 for r in d])
    e, base = (np.array([r[k] / r["actual"] - 1 for r in d]) for k in ("median", "spot"))
    p, cov = np.clip([r["p_up"] for r in d], .01, .99), [r["range80"][0] <= r["actual"] <= r["range80"][1] for r in d if r["range80"]]
    return {"n": len(d), "pending": len(log) - len(d), "days": len({str(r["recorded_utc"])[:10] for r in d}), "accuracy": float((call == up).mean()), "rose": float(up.mean()),
            **_f1(int((call & up).sum()), int((call & ~up).sum()), int((~call & up).sum())), "brier": float(((p - up) ** 2).mean()), "log_loss": float(-np.where(up, np.log(p), np.log(1 - p)).mean()),
            "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()), "mae_base": float(np.abs(base).mean()), "coverage": float(np.mean(cov)) if cov else None}


def model_scores(fx: Row) -> list[Row]:
    """Precision, recall and F1 of each selected model since 2021, at the main horizon."""
    out = []
    for v in fx["views"]:
        t = next((t for t in v["tests"] if t["horizon"] == v["main"]), {})
        r = next((r for r in t.get("rows") or [] if r["model"] == t.get("selected")), None)
        if r:
            a = r["test"]
            tp, fp, fn, tn = (a[k] for k in ("tp", "fp", "fn", "tn"))
            n = tp + fp + fn + tn
            out.append({"name": v["name"], "model": t["selected"], "n": n, "accuracy": (tp + tn) / n, "rose": (tp + fn) / n, **_f1(tp, fp, fn), "gain": a.get("gain"), "p": a.get("p")})
    return out


def replay_halves(fx: Row) -> Row | None:
    """Share of past 80% ranges that held, first against second half of the replay."""
    a: list[bool] = []
    b: list[bool] = []
    for v in fx["views"]:
        r = v["replay"]
        if r.get("dates"):
            hit = [lo <= y <= hi for lo, y, hi in zip(r["lo"], r["actual"], r["hi"])]
            a, b = a + hit[:len(hit) // 2], b + hit[len(hit) // 2:]
    return {"first": float(np.mean(a)), "second": float(np.mean(b)), "n": len(a) + len(b)} if a and b else None


# ------------------------------------------------------------------ heavy engines, cached by input
def engines(close: pd.DataFrame, drivers: Row, assets: dict[str, str], weights: dict[str, dict[str, float]], cfg: Row, cache: Path) -> Row:
    """Regimes, Monte Carlo and stress. The cache key covers the code, the settings and every price."""
    h = hashlib.sha256(repr((cfg["regimes"], cfg["monte_carlo"], cfg["stress"], sorted(assets.items()), weights)).encode())
    for p in (*(Path(m.__file__) for m in CODE), Path(__file__)):
        h.update(p.read_bytes())
    for x in (close, *(drivers[k] for k in sorted(drivers))):
        h.update(b"-" if x is None else pd.util.hash_pandas_object(x.round(6)).to_numpy().tobytes())
    f = cache / f"engines_{h.hexdigest()[:16]}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {"regimes": regimes(close, drivers.get("liquidity"), cfg["regimes"]), "paths": simulations(close, cfg["monte_carlo"]), "stress": stress(close, drivers, assets, weights, cfg["stress"])}
    cache.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def regimes(close: pd.DataFrame, liq: pd.Series | None, C: Row) -> Row:
    """Labels for three markets, conditional results, and four rules that would act on the S&P 500 labels."""
    k, out, L = C["states"], {}, {}
    names = ["Calm", "Normal", "Turbulent"]
    for s in ("^GSPC", "GC=F", "BTC-USD"):
        x = close[s].dropna()
        R, G, H = market_regimes.rules(x), market_regimes.mixture(x, C["train_end"], k, C["seed"]), market_regimes.markov(x, C["train_end"], k)
        hl, gl = (P.idxmax(axis=1).map(dict(zip(P, names))) for P in (H, G))
        L[s] = {"rules": R, "hmm": hl, "gmm": gl}
        out[s] = {"rules": R.iloc[-1].to_dict(), "date": str(x.index[-1].date()), "hmm": dict(zip(names, H.iloc[-1].tolist())), "gmm": dict(zip(names, G.iloc[-1].tolist())), "hmm_label": hl.iloc[-1], "gmm_label": gl.iloc[-1],
                  "confident": bool(H.iloc[-1].max() >= C["confidence"]), "transitions": market_regimes.transitions(hl, names), "durations": market_regimes.durations(hl), "gmm_durations": market_regimes.durations(gl),
                  "agree": float((hl.reindex(gl.index) == gl).mean()), "spells": market_regimes.spells(R["trend"], "2018-01-01"), "turbulent": H[f"s{k - 1}"].loc["2018":], "trend": R["trend"],
                  "trend_transitions": market_regimes.transitions(R["trend"], list(market_regimes.TREND)), "trend_durations": market_regimes.durations(R["trend"]), "close": x.loc["2018":]}
    S = L["^GSPC"]
    ret_ = close[["SPY", "IEF", "GLD", "BTC-USD", "IWM", "XLK", "XLP"]].loc[close["SPY"].notna()].pct_change(fill_method=None)
    out["conditional"] = market_regimes.conditional(S["rules"]["trend"], ret_, list(market_regimes.TREND))
    out["conditional_vol"] = market_regimes.conditional(S["hmm"], ret_, names)
    B, start, spy = C["bootstrap"], str((pd.Timestamp(C["train_end"]) + pd.Timedelta(days=1)).date()), ret_["SPY"].dropna()
    rules = {"Stay out when the trend rule says bear": S["rules"]["trend"] == "Bear", "Stay out when volatility ranks high": S["rules"]["vol"] == "High",
             "Stay out in the Markov model's turbulent state": S["hmm"] == names[-1], "Stay out in the mixture model's turbulent state": S["gmm"] == names[-1]}
    out["tests"] = [{"name": n, **{f"x{m}": market_regimes.overlay_test(spy, r, m * C["cost_per_side"], start, B["n"], B["block"], C["seed"]) for m in (1, 2)}} for n, r in rules.items()]
    out["test_start"] = start
    if liq is not None and len(liq) > 60:
        ch = liq.diff(13)
        lab = pd.Series(np.where(ch > 0, "Expanding", "Contracting"), index=liq.index, dtype=object).where(ch.notna())
        wk = close["SPY"].dropna().reindex(liq.index, method="ffill", limit=5).pct_change(fill_method=None)
        d = pd.concat([lab.shift(1), wk], axis=1, keys=["s", "r"]).dropna()
        out["liquidity"] = {"label": lab.iloc[-1], "change": float(ch.iloc[-1]), "date": str(liq.index[-1].date()), "level": float(liq.iloc[-1]), "series": liq.tail(260),
                            "after": {s: {"mean": float(g["r"].mean() * 52), "n": len(g), "t": float(g["r"].mean() / g["r"].std() * math.sqrt(len(g)))} for s, g in d.groupby("s")}}
    return out


def simulations(close: pd.DataFrame, C: Row) -> Row:
    out = {n: monte_carlo.run(np.log(close[s].dropna()).diff().dropna(), C) for s, n in C["markets"].items()}
    w = C["reference_portfolio"]
    R = close[list(w)].loc[close["SPY"].notna()].dropna().pct_change().dropna()
    return out | {"Example portfolio": monte_carlo.run(np.log1p(R @ pd.Series(w)), C)}


def stress(close: pd.DataFrame, D: Row, assets: dict[str, str], weights: dict[str, dict[str, float]], C: Row) -> Row:
    drv = macro_stress.driver_moves(close, D["yield10"], D.get("spread")).tail(C["window_weeks"])
    W = 100 * macro_stress.weekly(close[list(assets)]).pct_change(fill_method=None)
    main = tuple(k for k in ("stocks", "yield", "credit", "oil", "dollar") if drv[k].notna().sum() >= 60)
    plain = {s: macro_stress.betas(W[s], drv, main) for s in assets}
    crypto = {s: macro_stress.betas(W[s], drv, (*main, "crypto")) for s in assets if s != "BTC-USD"}
    est, se = {}, {}
    for k, sc in C["scenarios"].items():
        got = {s: macro_stress.impact(f, sc["shocks"]) for s, f in (crypto if "crypto" in sc["shocks"] else plain).items() if f}
        est[k], se[k] = {s: max(v["move"], -95.0) for s, v in got.items()}, {s: v["se"] for s, v in got.items()}
        if "crypto" in sc["shocks"]:
            est[k]["BTC-USD"], se[k]["BTC-USD"] = float(sc["shocks"]["crypto"]), 0.0
    ep = {n: macro_stress.episode(close[list(assets)], a, b).dropna().to_dict() for n, (a, b) in C["episodes"].items()}
    core = [s for s in ("SPY", "IEF", "GLD", "BTC-USD", "EEM", "HYG") if s in W]
    return {"drivers": list(main), "fits": {s: {k: f[k] for k in ("n", "r2", "b", "t")} for s, f in plain.items() if f}, "est": est, "se": se, "episodes": ep, "weights": weights, "core": core,
            "port": {n: {k: sum(w * est[k].get(s, np.nan) for s, w in ws.items()) for k in est} for n, ws in weights.items()},
            "episode_port": {n: {k: sum(w * e[s] for s, w in ws.items()) if all(s in e for s in ws) else None for k, e in ep.items()} for n, ws in weights.items()},
            "bad_weeks": macro_stress.stressed_stats(W[core].tail(C["window_weeks"]), drv["stocks"])}
