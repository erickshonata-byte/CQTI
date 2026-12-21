"""Which comes first, the target or the stop? Simulated daily paths with highs, lows and gaps. Rules: research/forecasting/VALIDATION_PLAN.md.

Whole past days are kept together (open, high, low and close against the close before, in units of that day's expected volatility)
and drawn in blocks. Volatility then updates along each simulated path. No path has an expected
gain on any day, whatever its volatility, and the average price stays at the entry price. Entry is the last close.
If one day touches both levels the stop counts first, because daily bars do not show the order."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NEVER = 10 ** 6
SIDES = ("target_first", "stop_first", "neither")


def day_shapes(b: dict[str, pd.Series], lam: float) -> pd.DataFrame:
    """Each day in volatility units, and `sd`, the daily volatility expected AFTER that day's close."""
    c = np.log(b["close"])
    sd = np.sqrt((c.diff() ** 2).ewm(alpha=1 - lam, min_periods=60).mean())
    d = pd.DataFrame({k: (np.log(b[k]) - c.shift(1)) / sd.shift(1) for k in ("open", "high", "low", "close")})
    hi, lo = d[["open", "high", "close"]].max(axis=1, skipna=False), d[["open", "low", "close"]].min(axis=1, skipna=False)
    return d.assign(high=hi, low=lo, sd=sd)


def simulate(shapes: np.ndarray, sd: float, h: int, n: int, block: int, lam: float, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Log price against the entry: arrays (n, h) of open, high, low and close. `shapes`: past days, columns open, high, low, close."""
    z = shapes - shapes[:, 3].mean()
    grid = np.linspace(0, 1, 41)                                   # expected gain of one day against volatility: a zero average LOG move still gains
    b = min(block, h)
    i = (rng.integers(0, len(z) - b + 1, (n, h // b + 1))[:, :, None] + np.arange(b)).reshape(n, -1)[:, :h]
    x, v = np.zeros(n), np.full(n, sd * sd)
    out = np.empty((4, n, h))
    for k in range(h):
        step = z[i[:, k]] * np.sqrt(v)[:, None]
        s = np.sqrt(v)
        g = grid * s.max()
        step -= np.interp(s, g, np.log(np.exp(z[:, 3, None] * g).mean(axis=0)))[:, None]      # each path at its own volatility
        step -= np.log(np.exp(x + step[:, 3]).mean())                                          # what is left from drawing days in blocks
        out[:, :, k] = (x[:, None] + step).T
        x = out[3, :, k].copy()
        v = lam * v + (1 - lam) * step[:, 3] ** 2
    return dict(zip(("open", "high", "low", "close"), out))


def first_hit(P: dict[str, np.ndarray], target: Any, stop: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day the target comes first, day the stop comes first, simple return at that exit). Days count from 1; NEVER if it does not come first.

    `target` > 0 and `stop` > 0 are simple returns, one number or one per path. An open beyond a level fills at the open."""
    n, h = P["close"].shape
    up, dn = (np.broadcast_to(x, n) for x in (np.log1p(target), np.log1p(-np.asarray(stop, dtype=float))))
    a, b = P["high"] >= up[:, None], P["low"] <= dn[:, None]
    ta, tb = np.where(a.any(1), a.argmax(1) + 1, NEVER), np.where(b.any(1), b.argmax(1) + 1, NEVER)
    at = lambda t: P["open"][np.arange(n), np.minimum(t, h) - 1]  # noqa: E731
    gap = (ta == tb) & (ta < NEVER) & (at(ta) >= up)                # opened above the target, fell to the stop later that day
    win = (ta < tb) | gap
    lose = (tb < NEVER) & ~win
    ex = np.where(win, np.maximum(up, at(ta)), np.where(lose, np.minimum(dn, at(tb)), np.nan))
    return np.where(win, ta, NEVER), np.where(lose, tb, NEVER), np.expm1(ex)


def summary(P: dict[str, np.ndarray], target: float, stop: float, horizons: list[int], cost: float) -> dict[int, dict[str, float]]:
    """Chances (total 1), average days to each level when it comes first, and the average result after `cost`, for every horizon."""
    ta, tb, ex = first_hit(P, target, stop)
    out = {}
    for h in horizons:
        w, s = ta <= h, tb <= h
        rest = ~(w | s)
        r = np.where(rest, np.expm1(P["close"][:, h - 1]), ex) - cost
        gain, loss = r[r > 0], r[r <= 0]
        out[h] = {"target_first": float(w.mean()), "stop_first": float(s.mean()), "neither": float(rest.mean()),
                  "days_target": float(ta[w].mean()) if w.any() else float("nan"), "days_stop": float(tb[s].mean()) if s.any() else float("nan"),
                  "payoff": float(r.mean()), "gross": float(r.mean() + cost), "se": float(r.std(ddof=1) / np.sqrt(len(r))),
                  "avg_gain": float(gain.mean()) if len(gain) else 0.0, "avg_loss": float(-loss.mean()) if len(loss) else 0.0, "win_share": float((r > 0).mean())}
    return out


def actual(b: dict[str, pd.Series], stop: pd.Series, reward: float, h: int) -> pd.DataFrame:
    """What really happened after each close: target_first, stop_first, neither (1 or 0). Missing until h days have passed.

    A day with only a close counts as a day whose open, high and low equal that close."""
    c = np.log(b["close"])
    t = np.arange(max(len(c) - h, 0))
    f = {k: np.log(b[k]).fillna(c).to_numpy() for k in ("open", "high", "low", "close")}
    ix = t[:, None] + np.arange(1, h + 1)
    P = {k: x[ix] - f["close"][t, None] for k, x in f.items()}
    s = stop.to_numpy(float)[t]
    good = np.isfinite(s) & (s < 1)
    s = np.where(good, s, .5)
    ta, tb, _ = first_hit(P, reward * s, s)
    y = np.column_stack([ta <= h, tb <= h, (ta > h) & (tb > h)]).astype(float)
    y[~good] = np.nan
    return pd.DataFrame(y, index=c.index[t], columns=list(SIDES)).reindex(c.index)


def replay(b: dict[str, pd.Series], stop: pd.Series, reward: float, horizons: list[int], lam: float, K: dict[str, Any], cut: pd.Timestamp, seed: int) -> pd.DataFrame:
    """Forecast, benchmark and outcome at every `step` days since `cut`, from data of that day only.

    Benchmark: how often each outcome happened in the past window, counting only periods that were over. `a` and `b`: three-outcome Brier scores."""
    S, Q, H = day_shapes(b, lam), K["replay"], max(horizons)
    X, sd, st, rows = S[["open", "high", "low", "close"]].to_numpy(), S["sd"].to_numpy(), stop.to_numpy(float), []
    Y = {h: actual(b, stop, reward, h) for h in horizons}
    past = {h: Y[h].shift(h).rolling(Q["window"], min_periods=Q["min_past"]).mean() for h in horizons}
    for t in range(max(int(S.index.searchsorted(cut)), 750), len(S) - min(horizons), Q["step"]):
        pool = X[max(0, t - K["history"] + 1):t + 1]
        pool = pool[np.isfinite(pool).all(axis=1)]
        if len(pool) < 500 or not np.isfinite(st[t] + sd[t]) or st[t] >= 1:
            continue
        F = summary(simulate(pool, sd[t], H, Q["paths"], K["block"], lam, np.random.default_rng([seed, t])), reward * st[t], st[t], horizons, 0.0)
        for h in horizons:
            y, q = Y[h].iloc[t].to_numpy(), past[h].iloc[t].to_numpy()
            if np.isfinite(y).all() and np.isfinite(q).all():
                f = np.array([F[h][k] for k in SIDES])
                rows.append((S.index[t], h, *f, *y, float(((f - y) ** 2).sum()), float(((q - y) ** 2).sum())))
    return pd.DataFrame(rows, columns=["date", "h", *(f"f_{k}" for k in SIDES), *(f"y_{k}" for k in SIDES), "a", "b"])
