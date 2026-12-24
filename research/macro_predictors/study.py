"""Macro indicators and US stocks. Rules: PLAN.md. Run: python research/macro_predictors/study.py  (PROTOTYPE, writes results.json)"""
from __future__ import annotations

import io
import json
import pickle
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from cqti.manifest import build_manifest, sha256_file  # noqa: E402
from cqti.research.stats import benjamini_hochberg  # noqa: E402

FRED = "T10Y3M BAA10Y VIXCLS UNRATE ICSA CFNAI NFCI CPIAUCSL FEDFUNDS DGS10 PERMIT M2SL TB3MS GS10 TB3MS BAA DCOILWTICO DTWEXBGS DTWEXM".split()
CACHE = ROOT / "data" / "raw" / "macro_predictors"
OOS, HALF, HORIZONS, SEED = pd.Timestamp("2000-01-31"), pd.Timestamp("2012-12-31"), (1, 3, 12), 20261224
SIGN = {"Yield curve 10y-3m": 1, "Credit spread": 1, "Credit spread, 3-month change": -1, "VIX": 1, "Variance premium": 1, "Unemployment vs 12-month low": -1,
        "Jobless claims vs year ago": -1, "National activity (3-mo avg)": 1, "Financial conditions": -1, "Inflation": -1, "Fed funds, 12-month change": -1, "10-year yield, 3-month change": -1,
        "Building permits vs year ago": 1, "Real money growth": 1, "CAPE": -1, "Price vs 10-month average": 1}
DANGER = SIGN | {"VIX": -1, "Credit spread": -1, "Variance premium": -1}


def get(name: str, url: str) -> str:
    p = CACHE / f"{name}.txt"
    if not p.exists():
        for i in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={} if "yahoo" not in url else {"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                    b = r.read()
                break
            except Exception:
                if i == 3:
                    raise
                time.sleep(3 * (i + 1))
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
        print(name, len(b), flush=True)
    return p.read_text(encoding="utf-8")


def fred(i: str) -> pd.Series:
    d = pd.read_csv(io.StringIO(get(i, f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}&cosd=1950-01-01")), index_col=0, parse_dates=True, na_values=".")
    return d.iloc[:, 0].dropna()


def yahoo(s: str) -> pd.Series:
    r = json.loads(get(s.strip("^"), f"https://query1.finance.yahoo.com/v8/finance/chart/{s.replace('^', '%5E')}?period1=-700000000&period2=1798070400&interval=1d"))["chart"]["result"][0]
    c = pd.Series(r["indicators"]["quote"][0]["close"], index=pd.to_datetime(r["timestamp"], unit="s").normalize()).dropna()
    return c[~c.index.duplicated(keep="last")]


def hac(x: np.ndarray, lag: int) -> float:
    """t statistic of the mean, Newey-West."""
    e = x - x.mean()
    v = e @ e + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) for k in range(1, lag + 1))
    return float(x.mean() * len(x) / np.sqrt(v)) if v > 0 else 0.0


def out_of_sample(x: pd.Series, y: pd.Series, sign: int, h: int) -> dict | None:
    """`y[t]`: excess return over the h months after t. A forecast at t uses pairs whose outcome ended by t."""
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    X, Y, rows = d["x"].to_numpy(), d["y"].to_numpy(), []
    pos = {t: k for k, t in enumerate(y.index)}
    at = np.array([pos[t] for t in d.index])
    for k in np.flatnonzero(d.index >= OOS):
        n = int(np.searchsorted(at, at[k] - h, "right"))
        if n < 96:
            continue
        a, b = X[:n], Y[:n]
        m = b.mean()
        s = ((a - a.mean()) @ (b - m)) / ((a - a.mean()) @ (a - a.mean()))
        rows.append((d.index[k], Y[k], m, m + s * (X[k] - a.mean()) if s * sign > 0 else m))
    if len(rows) < 120:
        return None
    r = pd.DataFrame(rows, columns=["t", "y", "m", "f"]).set_index("t")
    r2 = lambda q: float(1 - ((q.y - q.f) ** 2).sum() / ((q.y - q.m) ** 2).sum())  # noqa: E731
    cw = ((r.y - r.m) ** 2 - (r.y - r.f) ** 2 + (r.m - r.f) ** 2).to_numpy()
    t = hac(cw, h + 3) if cw.std() > 0 else 0.0
    return {"r2": r2(r), "r2_early": r2(r[:HALF]), "r2_late": r2(r[HALF:].iloc[1:]), "t": t, "p": float(norm.sf(t)), "n": len(r), "from": str(r.index[0].date()),
            "up_model": float(((r.f > 0) == (r.y > 0)).mean()), "up_always": float((r.y > 0).mean())}


def auc(score: np.ndarray, hit: np.ndarray) -> float:
    n = hit.sum()
    return float((rankdata(score)[hit].sum() - n * (n + 1) / 2) / (n * (len(hit) - n))) if 0 < n < len(hit) else np.nan


def main() -> None:
    with ThreadPoolExecutor(3) as ex:
        F = dict(zip(dict.fromkeys(FRED), ex.map(fred, dict.fromkeys(FRED))))
    px = {"S&P 500": yahoo("^GSPC"), "Nasdaq": yahoo("^IXIC")}
    f = next(ROOT.glob("data/processed/**/shiller.pkl"))
    o = pickle.loads(f.read_bytes())
    cape = (o[1] if isinstance(o, tuple) else o)["cape"]
    cape.index = pd.DatetimeIndex(cape.index).tz_localize(None)
    end = pd.Timestamp("2026-11-30")                                  # last finished month
    M = lambda s, how="last": getattr(s.resample("ME"), how)()  # noqa: E731
    late = lambda s: M(s).shift(1)                                     # a monthly statistic is known one month later  # noqa: E731
    spx = M(px["S&P 500"])
    rv = (np.log(px["S&P 500"]).diff() ** 2).resample("ME").mean() * 252 * 1e4
    un, cpi, m2 = M(F["UNRATE"]), M(F["CPIAUCSL"]), M(F["M2SL"])
    baa = M(F["BAA"]) - M(F["GS10"])                                    # monthly averages: longer history than the daily spread
    curve = (M(F["GS10"], "mean") - M(F["TB3MS"], "mean"))
    P = {"Yield curve 10y-3m": curve, "Credit spread": baa, "Credit spread, 3-month change": baa.diff(3), "VIX": M(F["VIXCLS"]), "Variance premium": M(F["VIXCLS"]) ** 2 - rv,
         "Unemployment vs 12-month low": (un - un.rolling(12).min()).shift(1), "Jobless claims vs year ago": M(F["ICSA"], "mean").pct_change(12, fill_method=None), "National activity (3-mo avg)": M(F["CFNAI"]).rolling(3).mean().shift(1),
         "Financial conditions": M(F["NFCI"], "mean"), "Inflation": cpi.pct_change(12, fill_method=None).shift(1), "Fed funds, 12-month change": M(F["FEDFUNDS"]).diff(12), "10-year yield, 3-month change": M(F["DGS10"]).diff(3),
         "Building permits vs year ago": late(F["PERMIT"]).pct_change(12, fill_method=None), "Real money growth": (m2 / cpi).pct_change(12, fill_method=None).shift(1), "CAPE": M(cape), "Price vs 10-month average": spx / spx.rolling(10).mean() - 1}
    P = {k: v.replace([np.inf, -np.inf], np.nan)[:end] for k, v in P.items()}
    bill = (M(F["TB3MS"]) / 1200)
    tests = []
    for mkt, d in px.items():
        c = M(d)[:end]
        ex = np.log(c).diff() - bill.reindex(c.index).shift(1)
        for h in HORIZONS:
            y = ex.rolling(h).sum().shift(-h)
            for k, x in P.items():
                if k == "Price vs 10-month average":
                    x = c / c.rolling(10).mean() - 1
                r = out_of_sample(x.reindex(y.index), y, SIGN[k], h)
                if r:
                    tests.append({"market": mkt, "horizon": h, "indicator": k, **r})
    keep = benjamini_hochberg([t["p"] for t in tests], 0.10)
    for t, k in zip(tests, keep):
        t["fdr"], t["supported"] = bool(k), bool(k and t["r2"] > 0 and t["r2_early"] > 0 and t["r2_late"] > 0)

    # risk: a fall of 10% or more within six months
    c, day = spx[:end], px["S&P 500"]
    fall = pd.Series({t: day[t + pd.Timedelta(days=1):t + pd.DateOffset(months=6)].min() / c[t] - 1 for t in c.index[:-6]})
    hit, risk, g = fall <= -.10, [], np.random.default_rng(SEED)
    for k, x in P.items():
        d = pd.concat([-DANGER[k] * x, hit], axis=1, keys=["s", "h"]).dropna()["1950":]
        s, w = d["s"].to_numpy(float), d["h"].to_numpy(bool)
        bs = []
        for _ in range(1000):
            i = (g.integers(0, len(s) - 24, len(s) // 24 + 1)[:, None] + np.arange(24)).ravel()[:len(s)]
            bs.append(auc(s[i], w[i]))
        top = s >= np.quantile(s, .8)
        risk.append({"indicator": k, "auc": auc(s, w), "ci": [float(q) for q in np.nanquantile(bs, [.025, .975])], "from": str(d.index[0].date()), "base": float(w.mean()), "worst_fifth": float(w[top].mean()), "now_percentile": float((s <= -DANGER[k] * x.dropna().iloc[-1]).mean()), "now": float(x.dropna().iloc[-1])})

    # description: what moves together
    usd = np.log(M(F["DTWEXM"])).diff().where(lambda z: z.index < "2006-02-28").combine_first(np.log(M(F["DTWEXBGS"])).diff())
    D = pd.DataFrame({"10-year yield": M(F["DGS10"]).diff(), "Credit spread": M(F["BAA10Y"]).diff(), "Oil": np.log(M(F["DCOILWTICO"]).clip(lower=1)).diff() * 100, "Dollar": usd * 100})
    same = {}
    for mkt, d in px.items():
        z = D.assign(y=np.log(M(d)).diff() * 100)["1990":end].dropna()
        A = np.column_stack([np.ones(len(z)), (z[D.columns] / z[D.columns].std())])
        b, *_ = np.linalg.lstsq(A, z["y"], rcond=None)
        same[mkt] = {"r2": float(1 - ((z["y"] - A @ b) ** 2).sum() / ((z["y"] - z["y"].mean()) ** 2).sum()), "per_one_sd": dict(zip(D.columns, map(float, b[1:]))), "sd": {k: float(v) for k, v in z[D.columns].std().items()}, "n": len(z)}
    dd = pd.concat([np.log(day).diff(), F["DGS10"].diff()], axis=1, keys=["s", "y"]).dropna()["1962":]
    inf = P["Inflation"].reindex(dd.index, method="ffill")
    corr = {k: {"corr": float(dd[m].corr().iloc[0, 1]), "days": int(m.sum())} for k, m in (("inflation above 3%", inf > .03), ("inflation below 3%", inf <= .03), ("1962-1999", dd.index < "2000"), ("2000-2020", (dd.index >= "2000") & (dd.index < "2021")), ("2021 on", dd.index >= "2021"))}
    out = {"version": "mp-1.0", "tests": tests, "risk": risk, "same_month": same, "stock_yield": corr, "events": events(px),
           "manifest": build_manifest("macro_predictors", seed=SEED, files={p.name: sha256_file(p) for p in sorted(CACHE.glob("*.txt"))})}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


def events(px: dict[str, pd.Series]) -> dict:
    f = next(iter(ROOT.glob("data/processed/**/event_dates.json")), None)
    if not f:
        return {}
    E, out = json.loads(f.read_text(encoding="utf-8")), {}
    for name, days in E.items():
        if name == "complete" or not days:                      # a list of names, not of dates
            continue
        i = pd.DatetimeIndex(pd.to_datetime([d if isinstance(d, str) else d[0] for d in days], utc=True)).tz_localize(None).normalize().unique()
        for mkt, c in px.items():
            r = 100 * np.log(c).diff()
            r = r[max(i.min(), pd.Timestamp("1994-01-01")):i.max()]
            m = r.index.isin(i)
            for lab, w in (("all", m == m), ("to 2015", r.index < "2016"), ("2016 on", r.index >= "2016")):
                a, b = r[m & w], r[~m & w]
                if len(a) > 20:
                    out[f"{name} | {mkt} | {lab}"] = {"n": len(a), "mean": float(a.mean()), "other": float(b.mean()), "t": float((a.mean() - b.mean()) / (a.std() / len(a) ** .5)), "size_ratio": float(a.abs().mean() / b.abs().mean())}
    return out


if __name__ == "__main__":
    main()
