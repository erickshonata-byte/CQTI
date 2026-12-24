"""Runs the volatility regression, the price line and the alpha analysis for the dashboard (config/alpha.yaml, research/alpha/PLAN.md)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from models import alpha as al

from ..research.stats import benjamini_hochberg

Row = dict[str, Any]


def bars(long: pd.DataFrame, s: str) -> pd.DataFrame:
    d = long[long["symbol"] == s].set_index("ts").sort_index()
    d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    return d


def volatility(long: pd.DataFrame, C: Row) -> Row:
    V, vix, rows, show = C["volatility"], bars(long, "^VIX")["close"], [], {}
    for s, name in V["assets"].items():
        b, coin = bars(long, s), s.endswith("-USD")
        if len(b) < V["min_train"] + 300:
            continue
        ppy, r = 365 if coin else 252, np.log(b["close"]).diff()
        for hz, hs in V["horizons"].items():
            h = hs["crypto" if coin else "fund"]
            X, y, rivals = al.vol_frame(b, h, V["windows"], ppy, None if coin else vix, V["ewma"])
            w = al.walk(X, y, h, V["min_train"], V["refit"], V["range"])
            Z = pd.DataFrame({f"r{n}": r.rolling(n).sum() for n in V["windows"]}).assign(vol=X[f"v{V['windows'][-1]}"])
            q = al.walk(Z, al.ahead(r, h) * h, h, V["min_train"], V["refit"], V["range"])
            done, last = q.dropna(), w.iloc[-1]
            z, move = {k: float(math.exp(last[k])) for k in ("f", "lo", "hi")}, math.sqrt(h / ppy)
            rows.append({"symbol": s, "name": name, "horizon": hz, "days": h, **al.judge_vol(w, rivals, h), "return_r2": al.r2(done["y"], done["f"], done["mean"]),
                         "return_hit": float(((done["f"] > 0) == (done["y"] > 0)).mean()), "return_up": float((done["y"] > 0).mean()),
                         "now": z, "recent": float(math.exp(rivals["last"].iloc[-1])), "date": str(w.index[-1].date()), "move": z["f"] * move})
            if s in ("SPY", "BTC-USD") and hz == "month":
                show[s] = {"vol": 100 * np.exp(w[["f", "y"]]), "ret": 100 * q[["f", "y"]]}
    for r, k in zip(rows, benjamini_hochberg([r["p"] for r in rows], C["alpha"]["fdr"])):
        r["passed"] = bool(k and r["beats"] and min(r["halves"]) > 0)
    return {"rows": rows, "series": show}


def line(long: pd.DataFrame, C: Row) -> Row:
    L = C["line"]
    c = bars(long, L["symbol"])["close"].dropna()
    n, h = L["window"], L["horizon"]
    a, b, q = al.fit_line(c.iloc[-n:].to_numpy())
    idx = c.index[-n:].append(pd.bdate_range(c.index[-1] + pd.Timedelta(days=1), periods=h))
    return {"name": L["name"], "now_fit": q, "last": float(c.iloc[-1]), "line": float(math.exp(a + b * (n - 1 + h))), "slope": float(math.exp(b * 252) - 1), "window": n, "horizon": h, **al.line_test(c, n, h),
            "price": c.iloc[-n:], "path": pd.Series(np.exp(a + b * np.arange(n + h)), index=idx)}


def weekly(long: pd.DataFrame, names: list[str], bills: pd.Series) -> pd.DataFrame:
    """Weekly returns above bills, weeks ending Sunday. The week still running is left out."""
    P = pd.DataFrame({s: bars(long, s)["adj_close"] for s in names}).resample("W-SUN").last()
    last = bars(long, "SPY").index[-1]
    P = P[P.index <= last + pd.Timedelta(days=2)]
    return P.pct_change(fill_method=None).sub(bills.reindex(P.index), axis=0)


def strategies(long: pd.DataFrame, lab: Row | None, S: Row | None, C: Row) -> Row:
    A = C["alpha"]
    irx = bars(long, "^IRX")["close"] / 100 / al.WEEKS
    bills = irx.resample("W-SUN").last().ffill(limit=2).shift(1)                # the rate known when the week starts
    W = weekly(long, list(dict.fromkeys([*A["fund_benchmarks"], *A["coin_benchmarks"], *A["assets"]])), bills)
    X = []
    if lab:
        for g in lab["rows"]:
            nav = lab["nav"][g["name"]].dropna()
            nav.index = pd.DatetimeIndex(nav.index).tz_localize(None)
            r = nav.resample("W-SUN").last().pct_change(fill_method=None)
            X.append((g["name"], r.sub(bills.reindex(r.index)), A["fund_benchmarks"], g["grade"]))
    for t in (S or {}).get("tests", []):
        if t["name"] in A["coin_rules"] + A["fund_rules"]:
            c = pd.Series(t["curve"], dtype=float)
            c.index = pd.to_datetime(c.index)
            X.append((t["name"], c.diff(), A["coin_benchmarks"] if t["name"] in A["coin_rules"] else A["fund_benchmarks"], t["grade"]))
    rows, k = [], A["recent_weeks"]
    for name, r, bench, grade in X:
        d = pd.concat([r.rename("r"), W[bench]], axis=1).dropna()
        full, m = al.alpha(d["r"], d[bench]), len(d) // 2
        parts = {"halves": [al.alpha(x["r"], x[bench])["alpha"] for x in (d.iloc[:m], d.iloc[m:])], "recent": al.alpha(d["r"].iloc[-k:], d[bench].iloc[-k:])["alpha"]}
        rest = d["r"] - d[bench] @ pd.Series(full["beta"])
        rows.append({"name": name, "main": bench[0], "grade": grade, **full, **parts, "simple": al.alpha(d["r"], d[bench[:1]])["alpha"], "curve": 100 * rest.cumsum()})
    for r, keep in zip(rows, benjamini_hochberg([r["p"] for r in rows], A["fdr"]) if rows else []):
        r["checks"] = {"Survives the correction for many tests": bool(keep), "Above zero in both halves": min(r["halves"]) > 0, "Above zero in the last three years": r["recent"] > 0}
        r["found"] = all(r["checks"].values())
    own = [{"symbol": s, "name": n, **al.alpha(W[s].iloc[-k:], W[["SPY"]].iloc[-k:])} for s, n in A["assets"].items() if s in W and W[s].iloc[-k:].notna().sum() > k * .9]
    two = [2 * min(x["p"], 1 - x["p"]) for x in own]
    for x, keep in zip(own, benjamini_hochberg(two, A["fdr"]) if own else []):
        x["clear"] = bool(keep)
    sec = [s for s in A["sectors"] if s in W]
    return {"rows": rows, "assets": sorted(own, key=lambda x: -x["alpha"]), "lasting": al.lasting(W[sec].iloc[1:], W["SPY"].iloc[1:], A["past_weeks"], A["next_weeks"]), "weeks": k, "to": str(W.index[-1].date())}


def build(long: pd.DataFrame, lab: Row | None, S: Row | None, C: Row) -> Row:
    """Each part runs alone; a part that fails is named, not guessed."""
    out: Row = {"errors": {}, "version": C["version"]}
    for k, fn in (("vol", lambda: volatility(long, C)), ("line", lambda: line(long, C)), ("alpha", lambda: strategies(long, lab, S, C))):
        try:
            out[k] = fn()
        except Exception as e:  # noqa: BLE001
            out["errors"][k] = f"{type(e).__name__}: {e}"
    return out


def snapshot(Z: Row) -> Row:
    """The numbers without the long series, for data.json."""
    drop = lambda x: {k: v for k, v in x.items() if not isinstance(v, (pd.Series, pd.DataFrame))}  # noqa: E731
    out = {"version": Z["version"], "errors": Z["errors"]}
    if "vol" in Z:
        out["volatility"] = Z["vol"]["rows"]
    if "line" in Z:
        out["line"] = drop(Z["line"])
    if "alpha" in Z:
        out["alpha"] = Z["alpha"] | {"rows": [drop(r) for r in Z["alpha"]["rows"]]}
    return out
