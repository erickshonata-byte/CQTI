"""Research lab for the dashboard: allocation, strategy laboratory, contagion, valuation, liquidity, model disagreement,
catalysts and the thesis change detector.

Each block runs on its own. A block that fails is named in the errors and its chapter says what is missing."""
from __future__ import annotations

import hashlib
import io
import json
import math
import pickle
import re
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from models import allocation, contagion, market_regimes, strategy_lab, valuation

from ..config import REPO_ROOT
from ..research.stats import hac_lags, hac_ols
from . import biff, desk, desk_view, report
from .desk_data import _stored, xlsx_rows

Row = dict[str, Any]
ERP = "https://pages.stern.nyu.edu/~adamodar/pc/implprem/ERPbymonth.xlsx"
SHILLER = "https://shillerdata.com/"
ENGINE_CODE = (allocation, strategy_lab, market_regimes)


# ------------------------------------------------------------------ data
def parse_erp(blob: bytes) -> pd.DataFrame:
    """Damodaran's monthly implied equity risk premium: index level, 10-year yield, premium on trailing 12-month cash."""
    rows = xlsx_rows(blob)
    h = [x.strip() for x in rows[0]]
    k = {n: h.index(c) for n, c in (("price", "S&P 500"), ("yield10", "T.Bond Rate"), ("premium", "ERP (T12m)"), ("cash", "CF (Trailing 12 month)"))}
    found = re.search(rb'<workbookPr[^>]*date1904="(1|true)"', zipfile.ZipFile(io.BytesIO(blob)).read("xl/workbook.xml"))
    base = pd.Timestamp("1904-01-01" if found else "1899-12-30")          # Excel for Mac counts days from 1904
    out = {}
    for r in rows[1:]:
        if r and re.fullmatch(r"\d{5}(\.0+)?", r[0].strip()):
            out[base + pd.Timedelta(days=int(float(r[0])))] = {n: float(r[i]) if len(r) > i and r[i].strip() not in ("", "NA") else np.nan for n, i in k.items()}
    d = pd.DataFrame(out).T.sort_index()
    if not len(d) or (pd.Timestamp.now() - d.index[-1]).days > 200 or d.index[-1] > pd.Timestamp.now() + pd.Timedelta(days=5):
        raise ValueError("the dates in the premium file do not end near today")
    return d


def shiller(f: Any) -> pd.DataFrame:
    """Robert Shiller's monthly file. Its address changes, so it is read from his page first."""
    m = re.search(r'((?:https:)?//img1\.wsimg\.com/[^"\s]*ie_data\.xls[^"\s]*)', f.text(SHILLER))
    if not m:
        raise ValueError("the data file is no longer linked on shillerdata.com")
    u = m[1].replace("&amp;", "&")
    d = valuation.shiller(biff.numbers(f.blob(u if u.startswith("https") else "https:" + u), "Data"))
    if len(d) < 1500 or not 5 < d["cape"].dropna().iloc[-1] < 100:
        raise ValueError("the file does not look like the usual Shiller data")
    return d


def collect(f: Any, root: Path, errors: Row) -> Row:
    return {"erp": _stored(root, "erp_v2", 24, lambda: parse_erp(f.blob(ERP)), errors), "shiller": _stored(root, "shiller", 24, lambda: shiller(f), errors)}


# ------------------------------------------------------------------ slow engines, cached
def engines(px: pd.DataFrame, C: Row, cache: Path) -> Row:
    """Allocation and strategy studies. The key covers the code, the settings and every price."""
    use = list(dict.fromkeys([*C["allocation"]["assets"], *C["lab"]["basket"], *C["lab"]["styles"]]))
    P = px[use][px["SPY"].notna()]
    h = hashlib.sha256(repr([C[k] for k in ("cost_bps", "execution_lag", "split", "bootstrap", "pass", "allocation", "lab")]).encode())
    for m in ENGINE_CODE:
        h.update(Path(m.__file__).read_bytes())
    h.update(pd.util.hash_pandas_object(P.round(6)).to_numpy().tobytes())
    f = cache / f"lab_{h.hexdigest()[:16]}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        a, b = ex.submit(allocation.study, P, C), ex.submit(strategy_lab.study, P, C)
        out = {"allocation": a.result(), "lab": b.result()}
    cache.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


# ------------------------------------------------------------------ valuation
def value_view(L: Row, raw: Row, R: Row, data: Row, C: Row, gics: Row) -> Row:
    V, info, M = C["valuation"], raw.get("info"), raw.get("members")
    y10, be = data.get("DGS10"), data.get("T10YIE")
    out: Row = {"y10": float(y10.dropna().iloc[-1]) if y10 is not None else None, "breakeven": float(be.dropna().iloc[-1]) if be is not None else None}
    if L.get("shiller") is not None:
        s = L["shiller"]
        out["history"] = valuation.history(s, V["since"])
        e = s["eps"].dropna()
        out["eps_growth"] = {n: float((e.iloc[-1] / e.iloc[-1 - 12 * n]) ** (1 / n) - 1) for n in (10, 30, 50)}
    if L.get("erp") is not None:
        p = L["erp"]["premium"].dropna()
        out["erp"] = {"series": p, "now": float(p.iloc[-1]), "date": str(p.index[-1].date()), "rank": float((p < p.iloc[-1]).mean()), "median": float(p.median()), "from": str(p.index[0].date()), "y10_then": float(L["erp"]["yield10"].iloc[-1])}
    if info is not None and M is not None:
        I = info.reindex(M.index)
        out["market"] = valuation.aggregate(I)
        rev, rows = (R.get("earnings") or {}).get("sector", {}), []
        for g, sym in gics.items():
            x = valuation.aggregate(I[M["sector"] == g])
            u, dn = rev.get(g, (0, 0))
            rows.append({"symbol": sym, "name": g, **x, "up": u, "down": dn, "rev": (u - dn) / (u + dn) if u + dn >= 5 else None})
        mk = out["market"]["pe"]
        for r in rows:
            dear, better = (r["pe"] or 0) > (mk or np.inf), r["rev"] is not None and r["rev"] > 0
            r["group"] = None if r["pe"] is None or mk is None or r["rev"] is None else ("Dear, profits improving" if better else "Dear, profits not improving") if dear else ("Cheaper, profits improving" if better else "Cheaper, profits not improving")
        out["sectors"] = sorted(rows, key=lambda r: -(r["pe"] or 0))
        if mk and out["y10"]:
            rf = out["y10"] / 100
            out["yield"] = 1 / mk
            out["gap"] = 1 / mk - (out["y10"] - (out["breakeven"] or np.nan)) / 100
            out["implied"] = [{"erp": e, "growth": valuation.implied_growth(mk, 1.0, V["years"], rf, rf + e, V["payout"])} for e in V["assumed_erp"]]
            out["assume"] = {"years": V["years"], "payout": V["payout"], "long_run": rf}
    return out


# ------------------------------------------------------------------ liquidity
def illiquidity(raw: Row, costs: Row, order: float = 1e7) -> Row:
    """Today's index members sorted by price impact per dollar traded (Amihud). Next-month return, before and after the cost of trading."""
    C, V = (raw["stocks"][k].copy() for k in ("close", "volume"))
    C = C.loc[:, C.notna().sum() > 300]
    V, r = V.reindex(columns=C.columns), C.pct_change(fill_method=None)
    usd = C * V
    ami = (r.abs() / usd.where(usd > 0)).rolling(63, min_periods=50).mean()
    adv, sd = usd.rolling(63, min_periods=50).median(), r.rolling(63, min_periods=50).std()
    bps = (costs["commission_bps"]["equity"] + costs["half_spread_bps"]["equity"] + costs["slippage_bps"]["equity"]) / 1e4 + costs["impact_k"] * sd * np.sqrt(order / adv)
    p = C.index.to_period("M")
    ends = C.index[np.append(p[1:] != p[:-1], False)]
    ends, q_of, got, turn = ends[ends >= ami.dropna(how="all").index[0]], {}, [], {k: [] for k in range(5)}
    for a, b in zip(ends, ends[1:]):
        q = pd.qcut(ami.loc[a].dropna(), 5, labels=False)
        m = C.loc[b] / C.loc[a] - 1
        got.append([float(m[q.index[q == k]].mean()) for k in range(5)])
        for k in range(5):
            now = set(q.index[q == k])
            if k in q_of:
                turn[k].append(len(now - q_of[k]) / max(len(now), 1))
            q_of[k] = now
    G = pd.DataFrame(got)
    q = pd.qcut(ami.iloc[-1].dropna(), 5, labels=False)
    rows = []
    for k in range(5):
        i, t = q.index[q == k], float(np.mean(turn[k]))
        c = float(bps.iloc[-1][i].mean())
        gross = float(G[k].mean() * 12)
        rows.append({"name": ("Most liquid", "2", "3", "4", "Least liquid")[k], "adv": float(adv.iloc[-1][i].median()), "cost": c, "gross": gross, "net": gross - 12 * 2 * t * c, "vol": float(G[k].std() * math.sqrt(12)), "turnover": t, "w1": float((C.iloc[-1][i] / C.iloc[-6][i] - 1).mean()), "m1": float((C.iloc[-1][i] / C.iloc[-22][i] - 1).mean())})
    d = G[4] - G[0]
    return {"rows": rows, "months": len(G), "spread": float(d.mean() * 12), "t": float(d.mean() / d.std() * math.sqrt(len(d))), "order": order, "from": str(ends[0].date())}


def liquidity_view(raw: Row, data: Row, R: Row, costs: Row) -> Row:
    out: Row = {"net": R.get("net_liquidity"), "nfci": data.get("NFCI"), "hy": data.get("BAMLH0A0HYM2"), "ig": raw.get("fred BAMLC0A0CM"), "stress": raw.get("fred STLFSI4"), "lending": raw.get("fred DRTSCILM"), "banks": []}
    for n, s in (("Federal Reserve", data.get("WALCL")), ("European Central Bank", raw.get("fred ECBASSETSW")), ("Bank of Japan", raw.get("fred JPNASSETS"))):
        if s is None or len(s.dropna()) < 60:
            out["banks"].append({"name": n, "yoy": None, "q": None, "date": None})
            continue
        s = s.dropna()
        ago = lambda d: float(s.loc[:s.index[-1] - pd.Timedelta(days=d)].iloc[-1])  # noqa: E731
        out["banks"].append({"name": n, "yoy": float(s.iloc[-1] / ago(364) - 1), "q": float(s.iloc[-1] / ago(91) - 1), "date": str(s.index[-1].date())})
    out["stocks"] = illiquidity(raw, costs) if raw.get("stocks") else None
    votes = []
    for n, s, good, days, step in (("Fed net liquidity", out["net"], 1, 91, .05), ("Financial conditions index", out["nfci"], -1, 91, .05), ("High-yield spread", out["hy"], -1, 91, .15), ("Investment-grade spread", out["ig"], -1, 91, .05), ("Bank lending standards", out["lending"], -1, 91, 3)):
        if s is None or len(s.dropna()) < 20:
            continue
        s = s.dropna()
        ch = float(s.iloc[-1] - s.loc[:s.index[-1] - pd.Timedelta(days=days)].iloc[-1])
        votes.append({"name": n, "now": float(s.iloc[-1]), "change": ch, "vote": 0 if abs(ch) < step else int(np.sign(ch) * good), "date": str(s.index[-1].date()), "rank": float((s.tail(1300) < s.iloc[-1]).mean())})
    k = sum(v["vote"] for v in votes)
    return out | {"votes": votes, "net_votes": k, "word": "Easier" if k >= 2 else "Tighter" if k <= -2 else "Little changed"}


# ------------------------------------------------------------------ earnings depth
def earnings_depth(raw: Row) -> Row | None:
    e = raw.get("estimates")
    if e is None or "eps_low" not in e:
        return None
    n = e.apply(pd.to_numeric, errors="coerce")
    avg = n["eps_now"].where(n["eps_now"] > 0)
    disp = ((n["eps_high"] - n["eps_low"]) / avg).where(n["analysts"] >= 5)
    path = {k: float((n[c] / n["eps_90d"].where(n["eps_90d"] > 0) - 1).median()) for k, c in ((90, "eps_90d"), (60, "eps_60d"), (30, "eps_30d"), (7, "eps_7d"), (0, "eps_now")) if c in n}
    sur = [{"back": 4 - i, "median": float(n[f"s{i}"].median()), "beat": float((n[f"s{i}"].dropna() > 0).mean()), "n": int(n[f"s{i}"].notna().sum())} for i in range(1, 5) if f"s{i}" in n]
    return {"dispersion": disp, "median": float(disp.median()), "path": path, "surprises": sur, "n": int(disp.notna().sum()), "analysts": float(n["analysts"].median())}


# ------------------------------------------------------------------ concentration and tail monitor
def concentration(px: pd.DataFrame, R: Row, C: Row, w: dict[str, float]) -> Row:
    names = {**C["allocation"]["assets"], "BTC-USD": "Bitcoin"}
    x = px[list(w)][px["SPY"].notna()].ffill(limit=2).pct_change(fill_method=None)
    out = allocation.concentration(w, x, names)
    g = C["allocation"]["groups"]
    out["groups"] = pd.DataFrame(out["rows"]).assign(g=lambda d: d["symbol"].map(g)).groupby("g")[["weight", "risk", "stress"]].sum().sort_values("risk", ascending=False).reset_index().to_dict("records")
    F = (R.get("stress") or {}).get("fits") or {}
    if all(s in F for s in w):
        out["factors"] = {k: float(sum(v * F[s]["b"].get(k, 0) for s, v in w.items())) for k in F["SPY"]["b"]}
    return out


def tail_monitor(T: Row, R: Row, px: pd.DataFrame) -> list[Row]:
    rk = lambda s: float((s < s.iloc[-1]).mean())  # noqa: E731
    out = [{"name": "Spillover between markets", "value": f"{T['index'].iloc[-1]:.0f}%", "rank": T["rank"], "why": "Share of each market's surprise that comes from other markets"}]
    p = px[list(T["names"])][px["SPY"].notna()].ffill(limit=2)
    r = np.log(p).diff().dropna().tail(1323)
    a = pd.Series({r.index[t - 1]: float(np.linalg.eigvalsh(r.iloc[t - 63:t].corr().to_numpy())[-1] / r.shape[1]) for t in range(len(r), 62, -10)}).sort_index()
    out.append({"name": "One common force", "value": f"{100 * a.iloc[-1]:.0f}%", "rank": rk(a), "why": "Part of all moves in the past quarter that one factor explains"})
    for x in (R.get("volatility") or {}).get("indices") or []:
        if x["symbol"] in ("^VIX", "^SKEW", "^VVIX", "^MOVE"):
            out.append({"name": {"^VIX": "Expected stock volatility (VIX)", "^SKEW": "Price of crash protection (SKEW)", "^VVIX": "Uncertainty about volatility (VVIX)", "^MOVE": "Expected bond volatility (MOVE)"}[x["symbol"]], "value": f"{x['last']:.1f}", "rank": x["rank"], "why": "Options market, percentile of five years"})
    return out


# ------------------------------------------------------------------ model disagreement
def disagreement(fx: Row, d: Row, R: Row, C: Row, runs_text: Any = None) -> Row:
    """Seven kinds of model side by side. Nothing is averaged. Two tests say whether averaging or disagreement carries information."""
    K, rows = C["disagreement"], []
    rev = (R.get("earnings") or {}).get("breadth")
    for v in fx["views"]:
        M = v["models"][v["main"]]
        now, base = M["now"] or {}, M["base"]
        fam = {}
        for n, ks in K["families"].items():
            x = [now[k] for k in ks if now.get(k) is not None and math.isfinite(now[k])]
            fam[n] = None if not x or base is None else float(np.mean(x)) - base
        side = {n: None if t is None else 0 if abs(t) < K["cut"] else int(np.sign(t)) for n, t in fam.items()}
        fund = int(np.sign(rev)) if rev is not None and abs(rev) > .1 and v["symbol"] in ("^GSPC", "^NDX", "^DJI") else None
        up, dn = sum(s == 1 for s in side.values()), sum(s == -1 for s in side.values())
        t = [x for x in fam.values() if x is not None]
        ens = next((r["test"] for run in v["tests"] if run["horizon"] == v["main"] for r in run["rows"] if r["model"] == "ens_equal"), None)
        rows.append({"symbol": v["symbol"], "name": v["name"], "base": base, "tilt": fam, "side": side, "fundamental": fund, "vol": v["regime"]["vol"], "trend": v["regime"]["trend"], "range": v["forecast"].get(v["main"], {}).get("volatility"), "up": up, "down": dn,
                     "spread": float(max(t) - min(t)) if t else None, "state": "No data" if not t else "Split" if min(up, dn) >= 2 else "Some disagreement" if min(up, dn) == 1 else "One-sided" if max(up, dn) >= 2 else "No clear view",
                     "ensemble": None if not ens else {"gain": ens["gain"], "t": ens["t"], "n": ens["n"]}})
    return {"rows": sorted(rows, key=lambda r: (-min(r["up"], r["down"]), -(r["spread"] or 0))), "tests": split_tests(d, K), "families": list(K["families"])}


def split_tests(d: Row, K: Row) -> Row:
    """Since `test_start`: is the average of five signals a guide to the next month, and are moves larger when signals conflict?"""
    A, B, lone, h = [], [], {}, K["hold"]
    for v in d["assets"]:
        S, c = d["states"][v["symbol"]], v["_series"]["c"]
        r = np.log(c).diff()
        sd = r.rolling(63).std().replace(0, np.nan)
        fwd = (np.log(c).shift(-h - 1) - np.log(c).shift(-1)) / (sd * math.sqrt(h))
        S = S.reindex(c.index)
        conflict = ((S > 0).any(axis=1) & (S < 0).any(axis=1)).astype(float).where(S.notna().all(axis=1))
        A.append((np.sign(S.mean(axis=1)) * (fwd - fwd.loc[str(K["test_start"]):].mean())).rename(v["symbol"]))
        B.append(pd.concat([conflict, fwd.abs()], axis=1, keys=["c", "m"]).assign(s=v["symbol"]))
        for k in S:
            lone.setdefault(k, []).append((np.sign(S[k]) * (fwd - fwd.loc[str(K["test_start"]):].mean())).rename(v["symbol"]))
    day = lambda i: pd.DatetimeIndex(i).tz_localize(None).normalize()  # noqa: E731

    def score(xs: list[pd.Series]) -> Row:
        z = pd.concat([x.set_axis(day(x.index)) for x in xs], axis=1).loc[str(K["test_start"]):].mean(axis=1).dropna()
        res, _ = hac_ols(z.to_numpy(), np.ones(len(z)), max(h, hac_lags(len(z))))
        return {"mean": float(z.mean()), "t": float(res.tvalues[0]), "n": len(z)}
    b = pd.concat([x.set_axis(day(x.index)) for x in B]).loc[str(K["test_start"]):].dropna().rename_axis("day")
    one = b.groupby(["day", "c"])["m"].mean().unstack()
    both = one.dropna()
    g = (both[1.0] - both[0.0]).to_numpy()
    res, _ = hac_ols(g, np.ones(len(g)), max(h, hac_lags(len(g))))
    singles = {k: score(x) for k, x in lone.items()}
    return {"combine": score(A), "singles": singles, "conflict": {"with": float(b.loc[b["c"] == 1, "m"].mean()), "without": float(b.loc[b["c"] == 0, "m"].mean()), "gap": float(g.mean()), "t": float(res.tvalues[0]), "n": len(g), "share": float(b["c"].mean())}, "hold": h, "from": str(K["test_start"])}


# ------------------------------------------------------------------ thesis change detector
def track(px: pd.DataFrame, m: Row, data: Row, R: Row, stocks: Row | None) -> dict[str, pd.Series]:
    """Monitored figures that have a daily or weekly history, so an earlier value can be read back."""
    g = lambda s: px[s].dropna()  # noqa: E731
    gap = lambda s: 100 * (s / s.rolling(200).mean() - 1)  # noqa: E731
    rs = lambda a: 100 * (a / g("SPY")).dropna().pct_change(63, fill_method=None)  # noqa: E731
    RAW, Z = R.get("raw") or {}, R.get("regimes") or {}
    S: dict[str, Any] = {f"gap_{k}": gap(g(s)) for k, s in (("spx", "^GSPC"), ("ndx", "^NDX"), ("ief", "IEF"), ("gold", "GC=F"), ("wti", "CL=F"), ("btc", "BTC-USD")) if s in px}
    S |= {"rs_xlk": rs(g("XLK")), "rs_smh": rs(g("SMH")), "rs_def": (rs(g("XLP")) + rs(g("XLV"))) / 2, "vix": g("^VIX"), "dxy": g("DX-Y.NYB")}
    S |= {f"turb_{k}": 100 * Z[s]["turbulent"] for k, s in (("spx", "^GSPC"), ("gold", "GC=F"), ("btc", "BTC-USD")) if s in Z}
    a, b, y2 = data.get("DGS10"), data.get("T10YIE"), data.get("DGS2")
    S |= {k: s for k, s in (("y10", a), ("breakeven", b), ("y2", y2), ("hy_spread", data.get("BAMLH0A0HYM2"))) if s is not None}
    if a is not None and b is not None:
        S["real10"] = (a - b).dropna()
        x = pd.concat([np.log(g("^GSPC")).diff(), a.diff()], axis=1).dropna()
        S["link_stock_yield"] = x.iloc[:, 0].rolling(60).corr(x.iloc[:, 1])
    if data.get("ICSA") is not None:
        S["claims"] = data["ICSA"] / 1000
    st, f, iv = RAW.get("stablecoins"), RAW.get("funding BTC"), RAW.get("dvol BTC")
    S |= {k: s for k, s in (("stable_m1", None if st is None else (st - st.shift(30)) / 1e9), ("fund_btc", None if f is None else 100 * f.rolling(21).mean() * 3 * 365), ("iv_bitcoin", iv)) if s is not None}
    if stocks and "NVDA" in stocks["close"]:
        S["rs_nvda"] = rs(stocks["close"]["NVDA"].dropna().set_axis(pd.to_datetime(stocks["close"]["NVDA"].dropna().index)))
    return {k: desk.naive(s).dropna() for k, s in S.items()}


def values(S: dict[str, pd.Series], names: dict[str, float], R: Row, at: Any = None, back: int = 0) -> dict[str, float]:
    """Every monitored figure as known on `at`. With `back` days, only the figures that have a history."""
    out: dict[str, float] = {}
    for k, s in S.items():
        s = s.loc[:pd.Timestamp(at)] if at is not None else s
        if len(s):
            s = s.loc[:s.index[-1] - pd.Timedelta(days=back)] if back else s
            if len(s):
                out[k] = float(s.iloc[-1])
    if back:
        b = R.get("breadth")
        return out | ({"br200": 100 * b["above_m"][200]} if b else {}) | ({"core_pce_yoy": names["core_pce_yoy_prev"]} if "core_pce_yoy_prev" in names else {})
    e = R.get("earnings") or {}
    if e.get("breadth") is not None:
        out["rev_net"] = 100 * e["breadth"]
        u, d = e["sector"].get("Information Technology", (0, 0))
        if u + d:
            out["rev_tech"] = 100 * (u - d) / (u + d)
    return out | {k: float(names[k]) for k in ("core_pce_yoy", "pe_spx", "pe_xlk", "pe_xlp", "br200", "gdpnow", "fl_gld_m1", "cot_oil", "co_nvda_rev90", "co_nvda_pe", "co_nvda_margin") if k in names and math.isfinite(names[k])}


def broken(name: str, v: dict[str, float], month: dict[str, float], px: pd.DataFrame) -> list[tuple[str, bool]]:
    """The machine-readable part of each thesis's own invalidation rule."""
    def high(s: str) -> bool:
        x = px[s].dropna()
        return bool(x.iloc[-1] > x.iloc[-56:-1].max())
    g = lambda k: v.get(k, float("nan"))  # noqa: E731
    up = lambda k, step: v.get(k, 0) - month.get(k, v.get(k, 0)) >= step  # noqa: E731
    if name == "US stocks":
        return [("More than 60% of stocks above their 200-day average", g("br200") > 60), ("S&P 500 above its 55-day high", high("^GSPC"))]
    if name == "US Treasuries":
        return [("Expected inflation up over four weeks", up("breakeven", .1)), ("10-year yield up over four weeks", up("y10", .15))]
    if name == "Technology and chips":
        return [("More estimates cut than raised in technology", g("rev_tech") < 0)]
    if name == "Nvidia":
        return [("Profit estimate lower than 90 days ago", g("co_nvda_rev90") < 0)]
    if name == "Defensive sectors":
        r = px[["SPY", "XLP", "XLV"]].dropna().pct_change()
        bad = r[r["SPY"] <= -.01].tail(1)
        return [("Fell as much as the index on its last fall of 1% or more", bool(len(bad) and bad[["XLP", "XLV"]].mean(axis=1).iloc[0] <= bad["SPY"].iloc[0]))]
    if name == "Gold":
        return [("Close above the 55-day high", high("GC=F"))]
    if name == "Oil":
        return [("Close above the 55-day high", high("CL=F"))]
    if name == "Bitcoin":
        return [("Close above the 200-day average", g("gap_btc") > 0)]
    return []


def compare(mon: list[Row], now: dict[str, float], old: dict[str, float]) -> tuple[list[Row], int, int]:
    """Changes that reach the smallest step that counts, with their effect on the thesis."""
    out = []
    for x in mon:
        a, b = old.get(x["key"]), now.get(x["key"])
        if a is None or b is None:
            out.append(x | {"old": a, "now": b, "change": None, "effect": None})
            continue
        c = b - a
        out.append(x | {"old": a, "now": b, "change": c, "effect": 0 if abs(c) < x["step"] - 1e-9 else int(np.sign(c)) * x["good"]})
    return out, sum(x["effect"] == 1 for x in out), sum(x["effect"] == -1 for x in out)


def judge(plus: int, minus: int, checks: list[tuple[str, bool]], strong: int) -> tuple[str, str]:
    if checks and all(x for _, x in checks):
        return "Broken", "Its own invalidation rule is met. Rewrite or drop the thesis."
    net = plus - minus
    if net <= -strong:
        return "Weakened", "Review it before adding to anything that depends on it."
    if net >= strong:
        return "Strengthened", "The case has more support. It is still not a signal, because no model passed its tests."
    if plus and minus:
        return "Mixed", "New evidence points both ways. No change to the implication."
    return "Little changed", "No change to the implication."


def ledger(path: Path) -> list[Row]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def entry(day: str, v: dict[str, float], N: Row, made: str, source: str = "") -> Row:
    return {"day": day, "made": made, "source": source, "values": {k: round(x, 6) for k, x in sorted(v.items())}, "theses": {t["name"]: {k: t.get(k) for k in ("final", "argument", "confidence", "invalid", "horizon")} for t in N.get("theses") or []}}


def theses(C: Row, N: Row, v: dict[str, float], month: dict[str, float], px: pd.DataFrame, day: str, path: Path) -> Row:
    """Each thesis today against the last recorded report and against four weeks ago."""
    past = [r for r in ledger(path) if r["day"] < day]
    prev, out = past[-1] if past else None, []
    for t in N.get("theses") or []:
        mon = C["monitors"].get(t["name"])
        if not mon:
            continue
        ch = broken(t["name"], v, month, px)
        week, a, b = compare(mon, v, prev["values"]) if prev else ([], 0, 0)
        four, c, e = compare(mon, v, month)
        # the month decides, because a few days rarely move an investment case; the short window is shown next to it
        word, act = judge(c, e, ch, C["strong"])
        old = (prev or {}).get("theses", {}).get(t["name"])
        out.append({"name": t["name"], "symbol": t.get("symbol"), "final": t["final"], "before": old, "same": bool(old and old["final"] == t["final"]), "since": week, "month": four, "plus": c, "minus": e, "short": judge(a, b, [], C["strong"])[0] if prev else None, "word": word, "act": act, "checks": ch,
                    "history": [{"day": r["day"], "final": r["theses"].get(t["name"], {}).get("final")} for r in past[-6:]]})
    return {"rows": out, "previous": prev and prev["day"], "source": prev and prev.get("source"), "count": len(past)}


# ------------------------------------------------------------------ catalysts
def catalysts(m: Row, R: Row, raw: Row, N: Row, now: pd.Timestamp) -> list[Row]:
    """One dated list: releases and central banks, company results, dividends, and the sourced items of the notes."""
    today, out = now.tz_convert("Asia/Jakarta").tz_localize(None).normalize(), []
    bank = ("fed", "ecb", "boj", "boe", "china")
    MOVES = {"inflation": "Bonds, the dollar, gold, growth stocks", "jobs": "Bonds, the dollar, stocks", "growth": "Stocks, bonds", "china": "Metals, the yuan, Asian stocks", "boj": "The yen, Japanese stocks, funded trades", "fed": "Every market", "ecb": "The euro, European bonds", "boe": "The pound, UK bonds"}
    WHY = {"PCE inflation": "The inflation measure that the Fed targets", "CPI": "The first look at the month's inflation, so it moves rate expectations most", "PPI": "Costs of companies, part of which later reach consumers",
           "payrolls": "Shows if weak hiring is turning into job losses", "GDP": "Shows how fast the economy was growing", "retail sales": "Shows if households still spend", "minutes": "Shows how divided the Fed is about the next step",
           "JOLTS": "Fewer openings come before higher unemployment", "PMI": "An early survey of orders, prices and jobs", "consumer confidence": "Falling confidence can come before weaker spending", "durable goods": "Orders for machines show companies' plans",
           "summary of opinions": "Hints about the pace of further rate increases", "FOMC": "The decision on the most important interest rate", "loan prime rate": "A cut would show more support for growth"}
    for e in m["ahead"]:
        why = next((w for k, w in WHY.items() if k.lower() in e["name"].lower()), "")
        extra = f"Forecast {e['consensus']}" if e.get("consensus") else f"Last {e['previous_text']}" if e.get("previous_text") else ""
        out.append({"date": e["time"].tz_convert("Asia/Jakarta").tz_localize(None), "type": "Central bank" if e["kind"] in bank else "Economy", "title": e["name"], "why": ". ".join(x for x in (why, extra) if x), "assets": MOVES["jobs" if "payrolls" in e["name"] or "JOLTS" in e["name"] else e["kind"]] if e["kind"] in MOVES else "Stocks, bonds", "level": e["importance"], "source": e.get("source") or "", "timed": True})
    W = raw.get("weights")
    for c in ((R.get("earnings") or {}).get("calendar") or [])[:40]:
        w = float(W.get(c["symbol"], 0)) if W is not None else 0
        if w >= .25:
            t = pd.Timestamp(c["time"])
            out.append({"date": t.tz_convert("Asia/Jakarta").tz_localize(None).normalize() if t.tzinfo else t.normalize(), "type": "Earnings", "title": f"{c['name']} results", "why": f"Earnings estimate US${float(c['eps']):.2f} a share. {w:.1f}% of the S&P 500" if c.get("eps") is not None and math.isfinite(float(c["eps"])) else f"{w:.1f}% of the S&P 500", "assets": f"{c['symbol']} and its sector", "level": 3 if w >= 2 else 2 if w >= .7 else 1, "source": "Yahoo Finance"})
    E = raw.get("estimates")
    if E is not None and "ex_dividend" in E:
        x = pd.to_datetime(E["ex_dividend"], errors="coerce").dropna()
        for s, t in x[(x >= today) & (x <= today + pd.Timedelta(days=45))].items():
            out.append({"date": t, "type": "Dividend", "title": f"{R.get('names', {}).get(s, s)} trades without its dividend", "why": "The price normally opens lower by about the dividend", "assets": s, "level": 1, "source": "Yahoo Finance"})
    for c in N.get("catalysts") or []:
        out.append({"date": pd.Timestamp(c["date"]) if c.get("date") else None, "when": c.get("when"), "type": c["type"], "title": c["title"], "why": c["why"], "assets": c["assets"], "level": c.get("level", 2), "source": "", "note": True})
    return sorted((x for x in out if x["date"] is None or x["date"] >= today), key=lambda x: (x["date"] is None, x["date"] or today, -x["level"]))


# ------------------------------------------------------------------ all together
def build(f: Any, raw: Row, data: Row, m: Row, d: Row, fx: Row, R: Row, px: pd.DataFrame, C: Row, rcfg: Row, costs: Row, root: Path) -> Row:
    L: Row = {"cfg": C}
    E = R["errors"]

    def put(k: str, fn: Callable[[], Any]) -> Any:
        try:
            L[k] = fn()
        except Exception as e:                             # named on the page, never hidden
            L[k] = None
            E[f"chapter {k}"] = f"{type(e).__name__}: {e}"[:200]
        return L[k]
    src = collect(f, root / "processed" / "desk", E)
    e = put("engines", lambda: engines(px, C, root / "processed" / "desk")) or {}
    L |= {"allocation": e.get("allocation"), "lab": e.get("lab")}
    L.pop("engines")
    put("valuation", lambda: value_view(src, raw, R, data, C, rcfg["gics"]))
    put("liquidity", lambda: liquidity_view(raw, data, R, costs))
    put("depth", lambda: earnings_depth(raw))
    t = put("contagion", lambda: contagion.study(px, C["contagion"]))
    w = rcfg["monte_carlo"]["reference_portfolio"]
    put("concentration", lambda: concentration(px, R, C, w))
    put("tails", lambda: tail_monitor(t, R, px) if t else None)
    put("disagreement", lambda: disagreement(fx, d, R, C))
    return L


def monitor(m: Row, d: Row, R: Row, data: Row, raw: Row, px: pd.DataFrame, now: pd.Timestamp, write: bool, path: Path | None = None) -> None:
    """Fill the thesis and catalyst blocks. They need the day's notes. A recording build appends one line a day to the ledger."""
    L, C = R["lab"], R["lab"]["cfg"]["theses"]
    N, day, path = R.get("notes") or {}, str(now.tz_convert("Asia/Jakarta").date()), path or REPO_ROOT / C["ledger"]
    try:
        S = track(px, m, data, R, raw.get("stocks"))
        nm = report.names(m["macro"]["facts"], m["rows"], m["relative"], m["corr"]) | desk_view.names(R)
        v, mo = values(S, nm, R), values(S, nm, R, back=28)
        L["theses"] = theses(C, N, v, mo, px, day, path)
        if write and N.get("theses") and day not in {r["day"] for r in ledger(path)}:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as h:
                h.write(json.dumps(entry(day, v, N, now.isoformat(timespec="seconds")), ensure_ascii=False) + "\n")
    except Exception as e:
        L["theses"] = None
        R["errors"]["chapter theses"] = f"{type(e).__name__}: {e}"[:200]
    try:
        L["catalysts"] = catalysts(m, R, raw, N, now)
    except Exception as e:
        L["catalysts"] = None
        R["errors"]["chapter catalysts"] = f"{type(e).__name__}: {e}"[:200]


def names(L: Row | None) -> dict[str, float]:
    """Figures of the lab that the written notes may use."""
    o: dict[str, float] = {}
    if v := (L or {}).get("valuation"):
        if h := v.get("history"):
            o |= {"cape": h["cape"]["now"], "cape_median": h["cape"]["median"], "cape_rank": 100 * h["cape"]["rank"]}
        if x := v.get("market"):
            o |= {k: x[c] for k, c in (("ev_spx", "ev"), ("ps_spx", "ps")) if x[c]}
        if x := v.get("erp"):
            o |= {"erp": 100 * x["now"], "erp_rank": 100 * x["rank"]}
        if v.get("gap") is not None:
            o["val_gap"] = 100 * v["gap"]
        for x in v.get("implied") or []:
            if x["growth"] is not None:
                o[f"implied_{100 * x['erp']:.0f}"] = 100 * x["growth"]
    if t := (L or {}).get("contagion"):
        o |= {"spill": float(t["index"].iloc[-1]), "spill_rank": 100 * t["rank"], "corr_calm": t["avg"][0], "corr_stress": t["avg"][1]}
    if c := (L or {}).get("concentration"):
        r = {x["symbol"]: x for x in c["rows"]}
        o |= {"risk_btc": 100 * r["BTC-USD"]["risk"], "risk_spy": 100 * r["SPY"]["risk"]} if {"BTC-USD", "SPY"} <= set(r) else {}
    if q := (L or {}).get("disagreement"):
        o["split_markets"] = sum(x["state"] == "Split" for x in q["rows"])
    if s := (L or {}).get("lab"):
        o |= {"lab_n": len(s["rows"]), "lab_ok": sum(x["grade"] == "Supported" for x in s["rows"])}
    return {k: float(x) for k, x in o.items() if x is not None and math.isfinite(x)}
