"""Volatility regression, straight price line and alpha. Pure functions; rules in research/alpha/PLAN.md.

Volatility: per year, as a fraction. Alpha: simple return per year above Treasury bills, arithmetic (weekly mean times 52)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from cqti.research.stats import hac_lags, hac_ols

Row = dict[str, Any]
WEEKS = 52


# ------------------------------------------------------------------ volatility
def day_variance(b: pd.DataFrame) -> pd.Series:
    """Overnight move squared plus Garman-Klass. `b`: open, high, low, close."""
    o, h, l, c = (np.log(b[k]) for k in ("open", "high", "low", "close"))  # noqa: E741
    v = (o - c.shift()) ** 2 + .5 * (h - l) ** 2 - (2 * math.log(2) - 1) * (c - o) ** 2
    return v.clip(lower=1e-7)


def ahead(x: pd.Series, h: int) -> pd.Series:
    """Mean of the next `h` values: known only `h` rows later."""
    return x.rolling(h).mean().shift(-h)


def vol_frame(b: pd.DataFrame, h: int, windows: list[int], ppy: int, vix: pd.Series | None, lam: float) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Inputs, target and the two rivals, all in logs of yearly volatility."""
    v = day_variance(b)
    lv = lambda x: .5 * np.log(x * ppy)  # noqa: E731
    X = pd.DataFrame({f"v{n}": lv(v.rolling(n).mean()) for n in windows})
    if vix is not None:
        X["vix"] = np.log(vix.reindex(X.index).ffill(limit=3) / 100)
    return X, lv(ahead(v, h)), pd.DataFrame({"last": X[f"v{windows[-1]}"], "ewma": lv(v.ewm(alpha=1 - lam, min_periods=windows[-1]).mean())})


def walk(X: pd.DataFrame, y: pd.Series, h: int, first: int, refit: int, cover: float) -> pd.DataFrame:
    """Least-squares forecasts for every row after the first fit. A fit at row s uses only rows whose outcome ended by s."""
    ok = X.notna().all(axis=1)
    X, y = X[ok], y[ok]
    A, t = np.column_stack([np.ones(len(X)), X.to_numpy()]), y.to_numpy()
    out = np.full((len(X), 4), np.nan)
    for s in range(first + h, len(X), refit):
        P, q = A[:s - h + 1], t[:s - h + 1]
        good = np.isfinite(q)
        b = np.linalg.lstsq(P[good], q[good], rcond=None)[0]
        lo, hi = np.quantile(q[good] - P[good] @ b, [(1 - cover) / 2, (1 + cover) / 2])
        f = A[s:s + refit] @ b
        out[s:s + refit] = np.column_stack([f, f + lo, f + hi, np.full(len(f), q[good].mean())])
    return pd.DataFrame(out, index=X.index, columns=["f", "lo", "hi", "mean"]).assign(y=y).dropna(subset=["f"])


def r2(y: pd.Series, f: pd.Series, base: pd.Series) -> float:
    return float(1 - ((y - f) ** 2).sum() / ((y - base) ** 2).sum())


def one_sided(x: pd.Series, lags: int) -> tuple[float, float]:
    """t and p of a mean above zero, HAC errors."""
    x = x.dropna().to_numpy()
    if len(x) < 10 or x.std() < 1e-15:
        return float("nan"), float("nan")
    r, _ = hac_ols(x, np.ones(len(x)), max(lags, hac_lags(len(x))))
    return float(r.tvalues[0]), float(norm.sf(r.tvalues[0]))


def judge_vol(w: pd.DataFrame, rivals: pd.DataFrame, h: int) -> Row:
    d = w.join(rivals).dropna()
    e = {k: (d["y"] - d[k]) ** 2 for k in ("f", "last", "ewma")}
    best = min(("last", "ewma"), key=lambda k: e[k].mean())
    t, p = one_sided(e[best] - e["f"], h)
    m = len(d) // 2
    return {"n": len(d), "from": str(d.index[0].date()), "r2": r2(d["y"], d["f"], d["mean"]), "r2_last": r2(d["y"], d["last"], d["mean"]), "r2_ewma": r2(d["y"], d["ewma"], d["mean"]),
            "halves": [r2(x["y"], x["f"], x["mean"]) for x in (d.iloc[:m], d.iloc[m:])], "corr": float(np.corrcoef(d["y"], d["f"])[0, 1]), "rival": best, "t": t, "p": p, "beats": bool(e["f"].mean() < min(e["last"].mean(), e["ewma"].mean())),
            "error": float((np.exp((d["f"] - d["y"]).abs()) - 1).median()), "held": float(((d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).mean())}


# ------------------------------------------------------------------ straight line
def fit_line(p: np.ndarray) -> tuple[float, float, float]:
    """Intercept, slope per session and R2 of log price on time."""
    x, y = np.arange(len(p)), np.log(p)
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b), float(1 - ((y - a - b * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def line_test(c: pd.Series, n: int, h: int) -> Row:
    """The line's price `h` sessions ahead against 'no change', on separate periods."""
    R = []
    for s in range(n, len(c) - h + 1, h):
        a, b, q = fit_line(c.iloc[s - n:s].to_numpy())
        R.append((q, a + b * (n - 1 + h) - math.log(c.iloc[s - 1]), math.log(c.iloc[s - 1 + h] / c.iloc[s - 1])))
    q, f, y = np.array(R).T
    return {"n": len(R), "fit": float(np.median(q)), "r2": float(1 - ((y - f) ** 2).sum() / (y ** 2).sum()), "hit": float(((f > 0) == (y > 0)).mean()), "up": float((y > 0).mean())}


# ------------------------------------------------------------------ alpha
def alpha(r: pd.Series, B: pd.DataFrame) -> Row:
    """`r`, `B`: weekly returns above bills."""
    d = pd.concat([r.rename("r"), B], axis=1).dropna()
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1:].to_numpy()])
    f, L = hac_ols(d["r"].to_numpy(), X)
    a, se, res = float(f.params[0]), float(f.bse[0]), d["r"].to_numpy() - X @ f.params
    return {"n": len(d), "from": str(d.index[0].date()), "alpha": a * WEEKS, "low": (a - 1.96 * se) * WEEKS, "high": (a + 1.96 * se) * WEEKS, "t": a / se, "p": float(norm.sf(a / se)), "beta": dict(zip(d.columns[1:], map(float, f.params[1:]))),
            "r2": float(f.rsquared), "info": float(a / res.std(ddof=X.shape[1]) * math.sqrt(WEEKS)), "year": float(d["r"].mean() * WEEKS), "lags": L}


def lasting(R: pd.DataFrame, m: pd.Series, past: int, nxt: int) -> Row:
    """Rank correlation of alpha over `past` weeks with alpha over the next `nxt` weeks, separate periods. Beta comes from the past only."""
    out = {}
    for s in range(past, len(R) - nxt + 1, nxt):
        A, F, x, z = R.iloc[s - past:s], R.iloc[s:s + nxt], m.iloc[s - past:s], m.iloc[s:s + nxt]
        A = A.loc[:, A.notna().all() & F.notna().all()]
        if A.shape[1] < 6:
            continue
        beta = A.apply(lambda c: np.cov(c, x)[0, 1] / x.var(ddof=1))
        a, f = A.mean() - beta * x.mean(), F[A.columns].mean() - beta * z.mean()
        k = a.rank(ascending=False)
        out[R.index[s]] = (float(spearmanr(a, f)[0]), float((f[k <= 3].mean() - f[k > len(k) - 3].mean()) * WEEKS))
    d = pd.DataFrame(out, index=["ic", "spread"]).T
    t, p = one_sided(d["ic"], 0)
    return {"n": len(d), "ic": float(d["ic"].mean()), "t": t, "p": p, "positive": float((d["ic"] > 0).mean()), "spread": float(d["spread"].mean()), "from": str(d.index[0].date())}
