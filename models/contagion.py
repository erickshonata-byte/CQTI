"""How shocks travel between markets: links in calm and in stress, joint bad days, and a spillover index."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .allocation import bad_weeks

Row = dict[str, Any]


def spillover(x: np.ndarray, horizon: int) -> np.ndarray:
    """Share of each market's forecast error (row) that comes from shocks in each other market (column).

    Diebold and Yilmaz (2012): a VAR(1) and the generalized decomposition, which does not depend on the order of the markets."""
    y, z = x[1:], np.column_stack([np.ones(len(x) - 1), x[:-1]])
    b = np.linalg.lstsq(z, y, rcond=None)[0]
    e = y - z @ b
    s, a, k = e.T @ e / (len(y) - z.shape[1]), b[1:].T, x.shape[1]
    top, low, p = np.zeros((k, k)), np.zeros(k), np.eye(k)
    for _ in range(horizon):
        top += (p @ s) ** 2 / np.diag(s)
        low += np.diag(p @ s @ p.T)
        p = p @ a
    t = top / low[:, None]
    return t / t.sum(axis=1, keepdims=True)


def total(m: np.ndarray) -> float:
    """Average share of forecast error that comes from other markets, in percent."""
    return 100 * float((m.sum() - np.trace(m)) / len(m))


def study(px: pd.DataFrame, C: Row) -> Row:
    names, S = C["assets"], C["spillover"]
    p = px[list(names)]
    p = p[p["SPY"].notna()].ffill(limit=2)
    full = np.log(p).diff()
    r = full.tail(C["days"])
    bad = bad_weeks(r["SPY"], C["days"]).reindex(r.index, fill_value=False)
    calm, stress = r[~bad].corr(min_periods=100), r[bad].corr(min_periods=60)
    day, out = r["SPY"] <= r["SPY"].quantile(C["tail"]), []
    for a in names:
        if a != "SPY":
            x = r[a].dropna()
            d = day.reindex(x.index)
            out.append({"symbol": a, "name": names[a], "joint": float((x[d] <= x.quantile(C["tail"])).mean()), "mean": float(np.expm1(x[d].mean())), "calm": float(calm.loc["SPY", a]), "stress": float(stress.loc["SPY", a]), "n": int(d.sum())})
    q, path = full.tail(S["history_days"] + S["window"]).dropna(), {}
    for t in range(len(q), S["window"] - 1, -S["step"]):
        path[q.index[t - 1]] = total(spillover(q.iloc[t - S["window"]:t].to_numpy(), S["horizon"]))
    s, m = pd.Series(path).sort_index(), spillover(q.tail(S["window"]).to_numpy(), S["horizon"])
    give, take = m.sum(axis=0) - np.diag(m), m.sum(axis=1) - np.diag(m)
    first = lambda y: float(np.linalg.eigvalsh(y.corr().to_numpy())[-1] / y.shape[1])  # noqa: E731
    return {"names": names, "calm": calm, "stress": stress, "tails": sorted(out, key=lambda z: -z["joint"]), "tail": C["tail"], "index": s, "rank": float((s < s.iloc[-1]).mean()), "matrix": pd.DataFrame(m, index=q.columns, columns=q.columns),
            "net": sorted(({"name": names[a], "give": float(g), "take": float(t), "net": float(g - t)} for a, g, t in zip(q.columns, give, take)), key=lambda z: -z["net"]),
            "absorption": first(q.tail(63)), "absorption_year": first(q.tail(252)), "days": int(bad.sum()), "from": str(r.index[0].date()), "avg": tuple(float(z.to_numpy()[np.triu_indices(len(z), 1)].mean()) for z in (calm, stress))}
