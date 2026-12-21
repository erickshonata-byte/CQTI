"""How markets behaved on the days of past economic events. Rules: research/forecasting/VALIDATION_PLAN.md.

Moves are close to close, in units of the volatility expected the day before. "Surprise" is the change of the US 2-year yield on
the day. It is known only afterwards, so the conditional figures describe reactions and cannot be traded."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def daily_z(m: pd.Series, lam: float) -> pd.DataFrame:
    """Daily move `r` and the same move in volatility units `z`."""
    r = m.diff()
    return pd.DataFrame({"r": r, "z": r / np.sqrt((r ** 2).ewm(alpha=1 - lam, min_periods=60).mean()).shift(1)})


def on_days(index: pd.DatetimeIndex, dates: list[pd.Timestamp]) -> np.ndarray:
    if not len(dates):
        return np.zeros(len(index), bool)
    return (index.tz_localize(None) if index.tz else index).normalize().isin(pd.DatetimeIndex(dates))


def next_session(index: pd.DatetimeIndex, dates: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """First session after each date. For markets whose daily close comes before the announcement."""
    flat = (index.tz_localize(None) if index.tz else index).normalize()
    i = flat.searchsorted(pd.DatetimeIndex(dates), side="right") if len(dates) else []
    return [flat[k] for k in i if k < len(flat)]


def ratio_ci(e: np.ndarray, o: np.ndarray, n: int, seed: int) -> list[float]:
    """Interval of the volatility ratio. Events are weeks apart, so they are resampled one by one."""
    a = (e ** 2)[np.random.default_rng(seed).integers(0, len(e), (n, len(e)))].mean(axis=1)
    return [float(x) for x in np.quantile(np.sqrt(a / (o ** 2).mean()), [.025, .975])]


def slope(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Move per basis point, with a heteroskedasticity-robust t-statistic (HC1)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 20 or x.std() == 0:
        return {"n": len(x)}
    X = np.column_stack([np.ones(len(x)), x])
    G = np.linalg.inv(X.T @ X)
    b = G @ X.T @ y
    e = y - X @ b
    V = G @ (X.T * e ** 2) @ X @ G * len(x) / (len(x) - 2)
    return {"n": len(x), "beta": float(b[1]), "t": float(b[1] / np.sqrt(V[1, 1])) if V[1, 1] > 0 else float("inf")}


def reaction(D: pd.DataFrame, hit: np.ndarray, other: np.ndarray, surprise: pd.Series, E: dict[str, Any], boot: int, seed: int) -> dict[str, Any] | None:
    """One market and one kind of event. `hit`: event days. `other`: days without a listed event. `surprise`: basis points, same index as D."""
    d, z0 = D[hit].dropna(), D.loc[other, "z"].dropna().to_numpy()
    if len(d) < E["min_events"]:
        return None
    s, z, r = surprise.reindex(d.index).to_numpy(float), d["z"].to_numpy(), d["r"].to_numpy()
    seen, c = np.isfinite(s), E["cut_bp"]
    out = {"n": len(d), "from": f"{d.index[0]:%Y-%m-%d}", "to": f"{d.index[-1]:%Y-%m-%d}", "up": float((r > 0).mean()), "ratio": float(np.sqrt((z ** 2).mean() / (z0 ** 2).mean())),
           "ratio_ci": ratio_ci(z, z0, boot, seed), "q": [float(x) for x in np.quantile(z, [.1, .25, .5, .75, .9])],
           "slope": slope(100 * r, s), "slope_other": slope(100 * D.loc[other, "r"].to_numpy(), surprise[other].to_numpy(float)), "cases": {}}
    for k, on in (("dovish", s <= -c), ("small", np.abs(s) < c), ("hawkish", s >= c)):
        n = int((on & seen).sum())
        out["cases"][k] = {"n": n, "share": float(n / max(seen.sum(), 1))} | ({"move": float(z[on].mean()), "up": float((r[on] > 0).mean())} if n >= 8 else {})
    return out


def variance_factor(m: pd.Series, days: dict[str, list[pd.Timestamp]], h: int, lam: float, least: int) -> pd.Series:
    """Volatility of the next h days against an average h days, given which listed events fall in them. 1 while nothing is known.

    Event effects at date t use only days up to t. The calendar of the next h days is published in advance. To get today's
    value, append the coming sessions to `m` as missing values."""
    z2, F = daily_z(m, lam)["z"] ** 2, pd.DataFrame({k: on_days(m.index, v) for k, v in days.items()}, index=m.index)
    every = z2.expanding(least * 10).mean().ffill()
    quiet = (z2.where(~F.any(axis=1)).expanding(least * 5).mean().ffill() / every)
    total, used, free = pd.Series(0.0, index=m.index), pd.Series(0.0, index=m.index), pd.Series(True, index=m.index)
    for k in F:                                                     # a day with two events counts once, for the first in the list
        f = F[k] & free
        free &= ~F[k]
        q = z2.where(F[k]).expanding(least).mean().ffill() / every
        n = sum(f.astype(float).shift(-i, fill_value=0.0) for i in range(1, h + 1))
        total += (n * q).where(q.notna(), 0.0)
        used += n.where(q.notna(), 0.0)
    out = np.sqrt((total + (h - used) * quiet) / h)
    return out.where(np.isfinite(out), 1.0)
