"""Four ways to simulate the next days of a market or portfolio, with a replay that checks their ranges.

normal:     independent normal moves at today's volatility.
student:    as normal, with fat tails (Student t).
historical: past daily moves, rescaled from their own volatility to today's (filtered historical simulation).
block:      the same moves drawn in blocks, so calm and wild spells stay together.
regime:     only past days whose volatility state matches today's, unscaled.

The average daily move is set to zero. A drift estimated from past years would add a view that no test supports."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

METHODS = ("normal", "student", "historical", "block", "regime")


def ewma(r: np.ndarray, lam: float) -> np.ndarray:
    """Daily volatility forecast made the day before, for each row (last element: for the next day)."""
    from scipy.signal import lfilter
    v0 = r[:60].var()
    v = np.r_[v0, lfilter([1 - lam], [1, -lam], r ** 2, zi=[lam * v0])[0]]
    return np.sqrt(v)


def paths(r: np.ndarray, h: int, n: int, method: str, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Cumulative log returns, shape (n, h). `r`: past daily log returns, oldest first."""
    sd = ewma(r, cfg["ewma_lambda"])
    now, z = sd[-1], (r / sd[:-1])[60:]
    z = (z - z.mean()) / z.std()
    if method == "normal":
        e = rng.standard_normal((n, h)) * now
    elif method == "student":
        df = cfg["student_df"]
        e = rng.standard_t(df, (n, h)) * np.sqrt((df - 2) / df) * now
    elif method == "historical":
        e = rng.choice(z, (n, h)) * now
    elif method == "block":
        b = min(cfg["block"], h)
        i = rng.integers(0, len(z) - b + 1, (n, h // b + 1))
        e = z[(i[:, :, None] + np.arange(b)).reshape(n, -1)[:, :h]] * now
    elif method == "regime":
        past = sd[60:-1]
        lo, hi = np.quantile(past, [1 / 3, 2 / 3])
        k = lambda s: np.digitize(s, [lo, hi])  # noqa: E731
        pool = r[60:][k(past) == k(now)]
        e = rng.choice(pool - pool.mean(), (n, h))
    else:
        raise ValueError(method)
    return np.cumsum(e, axis=1)


def summary(p: np.ndarray) -> dict[str, float]:
    """Outcome figures at the end of the paths. Losses are negative; expected drawdown is the average worst fall on the way."""
    end = np.expm1(p[:, -1])
    level = np.exp(np.c_[np.zeros(len(p)), p])
    dd = (level / np.maximum.accumulate(level, axis=1) - 1).min(axis=1)
    q = np.quantile(end, [.05, .25, .5, .75, .95])
    return {"p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4], "up": float((end > 0).mean()), "down5": float((end < -.05).mean()), "down10": float((end < -.10).mean()),
            "up5": float((end > .05).mean()), "es95": float(end[end <= q[0]].mean()), "drawdown": float(dd.mean()), "drawdown95": float(np.quantile(dd, .05))}


def fan(p: np.ndarray) -> dict[str, list[float]]:
    return {str(q): np.expm1(np.quantile(p, q, axis=0)).tolist() for q in (.05, .25, .5, .75, .95)}


def replay(r: pd.Series, h: int, method: str, cfg: dict[str, Any]) -> dict[str, float]:
    """Every `step` days since `start`: was the later outcome inside the 5 to 95% range? Uses past data only at each date."""
    R, first = cfg["replay"], max(int(r.index.searchsorted(pd.Timestamp(cfg["replay"]["start"]))), 750)
    x, hit, low, n = r.to_numpy(), 0, 0, 0
    for t in range(first, len(x) - h + 1, max(R["step"], h)):
        rng = np.random.default_rng([cfg["seed"], t])
        q = np.quantile(paths(x[max(0, t - 2520):t], h, R["paths"], method, cfg, rng)[:, -1], [.05, .95])
        y = x[t:t + h].sum()
        hit, low, n = hit + (q[0] <= y <= q[1]), low + (y < q[0]), n + 1
    return {"n": n, "inside": hit / n if n else float("nan"), "below": low / n if n else float("nan")}


def run(r: pd.Series, cfg: dict[str, Any], test: bool = True) -> dict[str, Any]:
    """Every method at every horizon for one daily log-return series."""
    out: dict[str, Any] = {}
    for m in METHODS:
        p = paths(r.to_numpy()[-2520:], max(cfg["horizons"]), cfg["paths"], m, cfg, np.random.default_rng(cfg["seed"]))
        out[m] = {"fan": fan(p), "h": {h: summary(p[:, :h]) | ({"replay": replay(r, h, m, cfg)} if test else {}) for h in cfg["horizons"]}}
    return out
