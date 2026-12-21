"""How good are probability and range forecasts, and how sure can we be? Rules: research/forecasting/VALIDATION_PLAN.md.

Forecasts overlap in time and markets move together, so rows are not independent. Every interval here comes from a circular
block bootstrap over dates that keeps all rows of a date together. All scores are ratios of sums, so one resampling step
serves every score."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EDGE = 1e-6


def effective_n(x: Any, lags: int) -> float:
    """Number of independent observations with the same information about the mean (Bartlett weights). Never above n."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    x = x - x.mean() if n else x
    v = float((x ** 2).sum())
    if n < 3 or v <= 0:
        return float(n)
    L = min(max(int(lags), 1), n - 2)
    s = 1 + 2 * sum((1 - k / (L + 1)) * float((x[k:] * x[:-k]).sum()) / v for k in range(1, L + 1))
    return float(np.clip(n / max(s, 1e-9), 1, n))


def effective_rows(day_mean: pd.Series, row_var: float, n: int, lags: int) -> float:
    """Independent rows behind a pooled average: variance of one row over the variance of the pooled mean, at most n."""
    v = float(day_mean.var(ddof=0))
    if v <= 0 or row_var <= 0:
        return float(n)
    return float(np.clip(row_var / (v / effective_n(day_mean, lags)), 1, n))


def block_length(h: int, B: dict[str, Any]) -> int:
    return max(int(B["min_block"]), 2 * int(h))


def block_sums(S: np.ndarray, block: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Column sums of `n` circular block resamples of the rows of S. Shape (n, columns)."""
    T = len(S)
    b = int(min(max(block, 1), T))
    c = np.vstack([np.zeros(S.shape[1]), np.cumsum(np.vstack([S, S[:b]]), axis=0)])
    full, rest = divmod(T, b)
    i = rng.integers(0, T, (n, full))
    out = (c[i + b] - c[i]).sum(axis=1)
    if rest:
        j = rng.integers(0, T, n)
        out += c[j + rest] - c[j]
    return out


def interval(x: np.ndarray, level: float = 0.95) -> list[float]:
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [(1 - level) / 2, (1 + level) / 2])] if len(x) else [float("nan")] * 2


def verdict(ci: list[float]) -> str:
    return "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "unclear"


def daily(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Sum of each column by date, oldest first."""
    return d.groupby("date", sort=True)[cols].sum().to_numpy(float)


def score(d: pd.DataFrame, h: int, B: dict[str, Any], seed: int, bins: int = 0) -> dict[str, Any]:
    """Scores of the chances `p` against the benchmark `base`. `d`: date, p, base and y (1 if it rose), one row per forecast."""
    d = d.dropna(subset=["p", "base", "y"])
    if len(d) < 60:
        return {"n": len(d)}
    p, b, y = (d[k].to_numpy(float) for k in ("p", "base", "y"))
    q, r = np.clip(p, EDGE, 1 - EDGE), np.clip(b, EDGE, 1 - EDGE)
    W = pd.DataFrame({"date": d["date"].to_numpy(), "n": 1.0, "p": p, "y": y, "sp": (p - y) ** 2, "sb": (b - y) ** 2,
                      "lp": -(y * np.log(q) + (1 - y) * np.log(1 - q)), "lb": -(y * np.log(r) + (1 - y) * np.log(1 - r))})
    cols = ["n", "p", "y", "sp", "sb", "lp", "lb"]
    if bins:
        g = np.empty(len(p), int)
        for k, i in enumerate(np.array_split(np.argsort(p, kind="stable"), bins)):
            g[i] = k
        for k in range(bins):
            W[f"n{k}"], W[f"p{k}"], W[f"y{k}"] = (g == k) * 1.0, (g == k) * p, (g == k) * y
            cols += [f"n{k}", f"p{k}", f"y{k}"]
    S, block = daily(W, cols), block_length(h, B)
    R, one = block_sums(S, block, int(B["n"]), np.random.default_rng(seed)), S.sum(axis=0, keepdims=True)
    at = {c: i for i, c in enumerate(cols)}

    def f(M: np.ndarray, a: str, z: str = "n") -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return M[:, at[a]] / M[:, at[z]]
    skill, gain, gap = ([g(M) for M in (one, R)] for g in (lambda M: 1 - f(M, "sp", "sb"), lambda M: f(M, "lb") - f(M, "lp"), lambda M: f(M, "p") - f(M, "y")))
    e = W.assign(e=y - p).groupby("date")["e"].mean()
    out = {"n": len(d), "days": len(S), "block": block, "brier": float(f(one, "sp")[0]), "brier_base": float(f(one, "sb")[0]),
           "bss": float(skill[0][0]), "bss_ci": interval(skill[1]), "log_loss": float(f(one, "lp")[0]), "log_loss_base": float(f(one, "lb")[0]),
           "gain": float(gain[0][0]), "gain_ci": interval(gain[1]), "gap": float(gap[0][0]), "gap_ci": interval(gap[1]),
           "forecast": float(p.mean()), "observed": float(y.mean()), "n_eff": effective_rows(e, float((y - p).var()), len(d), block)}
    out["verdict"] = verdict(out["bss_ci"])
    if bins:
        out["bins"] = [{"n": int(one[0, at[f"n{k}"]]), "forecast": float(f(one, f"p{k}", f"n{k}")[0]), "observed": float(f(one, f"y{k}", f"n{k}")[0]),
                        "ci": interval(f(R, f"y{k}", f"n{k}"))} for k in range(bins)]
        o, m = out["observed"], len(d)
        out |= {"reliability": float(sum(x["n"] * (x["forecast"] - x["observed"]) ** 2 for x in out["bins"]) / m),
                "resolution": float(sum(x["n"] * (x["observed"] - o) ** 2 for x in out["bins"]) / m), "uncertainty": o * (1 - o)}
    return out


def ratio_test(d: pd.DataFrame, h: int, B: dict[str, Any], seed: int) -> dict[str, Any]:
    """Skill 1 - sum(a) / sum(b) with its interval. `d`: date, a (loss) and b (loss of the benchmark)."""
    d = d.dropna()
    if len(d) < 60:
        return {"n": len(d)}
    S = daily(d, ["a", "b"])
    R, t = block_sums(S, block_length(h, B), int(B["n"]), np.random.default_rng(seed)), S.sum(axis=0)
    ci = interval(1 - R[:, 0] / R[:, 1])
    return {"n": len(d), "skill": float(1 - t[0] / t[1]), "ci": ci, "verdict": verdict(ci)}


def mean_ci(d: pd.DataFrame, col: str, h: int, B: dict[str, Any], seed: int) -> dict[str, Any]:
    """Average of a column over rows, with its interval."""
    d = d.dropna(subset=[col])
    if len(d) < 60:
        return {"n": len(d)}
    S = daily(d.assign(one=1.0), [col, "one"])
    R = block_sums(S, block_length(h, B), int(B["n"]), np.random.default_rng(seed))
    return {"n": len(d), "mean": float(S[:, 0].sum() / S[:, 1].sum()), "ci": interval(R[:, 0] / R[:, 1])}


def pinball(y: np.ndarray, q: np.ndarray, a: float) -> np.ndarray:
    """Loss of the quantile forecast `q` at probability `a`. Lower is better."""
    e = y - q
    return np.maximum(a * e, (a - 1) * e)


def quantile_losses(m: pd.Series, h: int, D: dict[str, Any], lam: float, factor: pd.Series | None = None) -> pd.DataFrame:
    """Average pinball loss, per date, of the published quantiles (`scaled`) and of past moves without rescaling (`plain`).

    `factor`, if given, multiplies the expected volatility at each date; the loss is `event`. All losses are in units of the
    expected volatility of that date, so calm and wild markets weigh the same. Past data only."""
    sd = np.sqrt((m.diff() ** 2).ewm(alpha=1 - lam, min_periods=60).mean() * h)
    y = m.shift(-h) - m
    levels = sorted({0.5, *[x for lv in D["levels"] for x in ((1 - lv) / 2, (1 + lv) / 2)]})
    ways = {"scaled": sd, "plain": pd.Series(1.0, index=m.index)} | ({} if factor is None else {"event": sd * factor})
    out = {}
    for k, s in ways.items():
        roll = (y / s).shift(h).rolling(D["window"], min_periods=D["min_window"])
        out[k] = sum(pinball(y.to_numpy(), (roll.quantile(a) * s).to_numpy(), a) for a in levels) / len(levels) / sd.to_numpy()
    return pd.DataFrame(out, index=m.index)


def independent_views(P: pd.DataFrame) -> float:
    """How many separate opinions a set of models holds: participation ratio of the eigenvalues of their correlation matrix."""
    C = P.loc[:, P.std() > 1e-9].dropna().corr().to_numpy()
    if len(C) < 2:
        return float(len(C))
    v = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(v.sum() ** 2 / (v ** 2).sum())
