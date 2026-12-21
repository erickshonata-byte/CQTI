"""What moved a model's forecast: Shapley values, importance, stability and sensitivity. Rules: research/forecasting/VALIDATION_PLAN.md.

This explains the MODEL. It does not show what causes prices. A model that failed its test can be explained perfectly and still be wrong."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import forecasting as fc
from .calibration import block_length, block_sums, effective_n, interval

MODELS = ("logistic", "ridge", "boosting", "macro")


def columns(name: str, X: pd.DataFrame) -> list[str]:
    """The inputs that `forecasting._fit_predict` gives to this model."""
    if name in ("logistic", "ridge"):
        return list(fc.PRICE)
    return [c for c in X if (c.startswith("m_") if name == "macro" else c != "turbulent")]


def shapley_rows(x: np.ndarray, back: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rows to score, and the order of inputs in each permutation. A walk starts at a past row and switches to `x` one input at a time."""
    k = len(x)
    order = np.array([rng.permutation(k) for _ in range(n)])
    Z = np.repeat(back[rng.integers(0, len(back), n)][:, None, :], k + 1, axis=1)
    for w in range(n):
        for j, c in enumerate(order[w]):
            Z[w, j + 1:, c] = x[c]
    return Z.reshape(-1, k), order


def shapley_values(p: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, float]:
    """(contribution of each input, average starting forecast). The start plus all contributions equals the forecast."""
    n, k = order.shape
    P = p.reshape(n, k + 1)
    out = np.zeros(k)
    np.add.at(out, order, np.diff(P, axis=1))
    return out / n, float(P[:, 0].mean())


def explain(m: pd.Series, X: pd.DataFrame, h: int, cfg: dict[str, Any], A: dict[str, Any], min_train: int, cut: pd.Timestamp, seed: int) -> dict[str, Any]:
    """For each model: today's contributions, the effect of one normal change in an input, importance since `cut`, stability over refits.

    Uses the refit dates of `forecasting.walk_forward`, so today's forecast is the one already published by the study."""
    n, step = len(m), cfg["walk_forward"]["refit"]
    move = (m.shift(-h) - m).to_numpy()
    sd = np.sqrt((m.diff() ** 2).ewm(alpha=1 - cfg["features"]["ewma_lambda"], min_periods=60).mean() * h).to_numpy()
    good = X["mom"].notna().to_numpy()
    starts = list(range(int(np.argmax(good)) + min_train + h, n, step))
    return {name: _one_model(name, m, X, h, cfg, A, move, sd, good, [a for a in starts if a == starts[-1] or X.index[min(a + step, n) - 1] >= cut], cut, seed) for name in MODELS} if starts else {}


def _one_model(name: str, m: pd.Series, X: pd.DataFrame, h: int, cfg: dict[str, Any], A: dict[str, Any], move: np.ndarray, sd: np.ndarray, good: np.ndarray,
               starts: list[int], cut: pd.Timestamp, seed: int) -> dict[str, Any]:
    cols, step, n = columns(name, X), cfg["walk_forward"]["refit"], len(m)
    V, k = X[cols], len(cols)
    push, worse, count, c, sens, now, start = [], np.zeros(k), 0, np.zeros(k), np.zeros((k, 2)), float("nan"), float("nan")
    for a in starts:
        te, last = np.arange(a, min(a + step, n)), a == starts[-1]
        tr = np.flatnonzero(good[:a - h] & np.isfinite(move[:a - h]))
        rng = np.random.default_rng([seed, a, MODELS.index(name)])
        B, T = V.iloc[tr].to_numpy(float), V.iloc[te].to_numpy(float)
        back = B[rng.integers(0, len(B), A["background"])]

        def swap(rows: np.ndarray, j: int, v: Any) -> np.ndarray:
            Z = rows.copy()
            Z[:, j] = v
            return Z
        with np.errstate(all="ignore"):
            lo, hi, dev = np.nanquantile(B, .1, axis=0), np.nanquantile(B, .9, axis=0), np.nanstd(B, axis=0)
        parts = {"test": T, "shift": np.vstack([swap(T, j, np.roll(T[:, j], max(len(te) // 2, 1))) for j in range(k)]),
                 "ends": np.vstack([swap(back, j, v[j]) for j in range(k) for v in (lo, hi)])}
        if last:
            S, order = shapley_rows(T[-1], back, A["permutations"], rng)
            parts |= {"walks": S, "nudge": np.vstack([swap(T[-1:], j, T[-1, j] + s * dev[j]) for j in range(k) for s in (-1, 1)])}
        full = pd.DataFrame(np.nan, index=range(sum(map(len, parts.values()))), columns=X.columns)
        full[cols] = np.vstack(list(parts.values()))
        p = np.clip(fc._fit_predict(name, X.iloc[tr], (move[tr] > 0).astype(int), move[tr] / sd[tr], full, cfg["models"]), fc.EPS, 1 - fc.EPS)
        got = dict(zip(parts, np.split(p, np.cumsum([len(x) for x in parts.values()])[:-1])))
        e = got["ends"].reshape(k, 2, -1).mean(axis=2)
        push.append(e[:, 1] - e[:, 0])
        o = np.isfinite(move[te]) & (X.index[te] >= cut)
        if o.any():
            y = (move[te][o] > 0).astype(float)
            worse += (fc.log_loss(got["shift"].reshape(k, -1)[:, o], y) - fc.log_loss(got["test"][o], y)).sum(axis=1)
            count += int(o.sum())
        if last:
            c, start = shapley_values(got["walks"], order)
            sens, now = got["nudge"].reshape(k, 2), float(got["test"][-1])
    D = np.array(push)
    same = np.where(D[-1] != 0, (np.sign(D) == np.sign(D[-1])).mean(axis=0), 0.0)
    x = V.iloc[-1].to_numpy(float)
    return {"now": now, "start": start, "refits": len(D), "inputs": [
        {"key": q, "value": float(x[j]), "contribution": float(c[j]), "effect": float(D[-1][j]), "stable": float(same[j]),
         "importance": float(worse[j] / count) if count else float("nan"), "down": float(sens[j, 0] - now), "up": float(sens[j, 1] - now)} for j, q in enumerate(cols)]}


def history_parts(z: np.ndarray, B: dict[str, Any], h: int, seed: int) -> dict[str, Any]:
    """The published chance of a rise split into an even start, the shape of past moves and past drift, with the interval of that chance.

    `z`: past h-day moves in volatility units, oldest first. Shape: what is left of 50% once the average move is removed."""
    z = z[np.isfinite(z)]
    up, flat, block = float((z > 0).mean()), float((z > z.mean()).mean()), block_length(h, B)
    R = block_sums(np.column_stack([z > 0, z]).astype(float), block, int(B["n"]), np.random.default_rng(seed)) / len(z)
    return {"p_up": up, "shape": flat - .5, "drift": up - flat, "ci": interval(R[:, 0]), "mean_z": float(z.mean()), "mean_z_ci": interval(R[:, 1]),
            "n": len(z), "n_eff": effective_n(z, block)}
