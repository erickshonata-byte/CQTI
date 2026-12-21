"""Asset mixes compared after costs, with their risk contributions. Weights use trailing prices only and trade with a delay."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from portfolio.optimization import minimum_variance, risk_contributions, risk_parity

from . import market_regimes
from .strategy_lab import YEAR, gap, metrics, run, sharpe, yearly

Row = dict[str, Any]


def weights(kind: str, px: pd.DataFrame, S: Row, C: Row, bear: pd.Series) -> pd.DataFrame:
    """Month-end target weights, held until the next month end. What does not add up to one stays in cash."""
    n = C["window"]
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    if kind == "fixed":
        return w.assign(**S["weights"])
    if kind == "equal":
        return w + 1 / px.shape[1]
    r, p, above, out = np.log(px).diff(), px.index.to_period("M"), px > px.rolling(200).mean(), {}
    for t in px.index[np.append(p[1:] != p[:-1], False)]:
        if kind == "regime":
            out[t] = pd.Series(S["bear"] if bear.get(t, False) else S["weights"]).reindex(px.columns).fillna(0.0)
            continue
        x = r.loc[:t].tail(n)
        have = x.columns[x.notna().sum() >= n * .95]
        if len(x) < n or len(have) < 3:
            continue
        cov = x[have].cov() * YEAR
        if kind == "inverse_vol":
            v = 1 / np.sqrt(np.diag(cov))
            y = pd.Series(v / v.sum(), index=have)
        else:
            y = (minimum_variance(cov, max_weight=C["max_weight"]) if kind == "min_var" else risk_parity(cov)).weights
        if kind == "trend_parity":
            y = y * above.loc[t, have].astype(float)
        out[t] = y.reindex(px.columns).fillna(0.0)
    return pd.DataFrame(out).T.reindex(px.index).ffill().fillna(0.0) if out else w


def bad_weeks(spy: pd.Series, days: int = 2520) -> pd.Series:
    """Days inside the worst tenth of five-day periods for US stocks."""
    w = spy.rolling(5).sum().tail(days)
    return w <= w.quantile(.10)


def study(px: pd.DataFrame, C: Row) -> Row:
    A, B, cost, lag, split = C["allocation"], C["bootstrap"], C["cost_bps"] / 1e4, C["execution_lag"], pd.Timestamp(C["split"])
    P = px[list(A["assets"])].dropna(how="all").ffill(limit=3)
    ret, lab = P.pct_change(fill_method=None), market_regimes.rules(P["SPY"].dropna())["trend"]
    bad = bad_weeks(ret["SPY"])
    cov, stress = ret.tail(A["window"]).cov() * YEAR, ret.reindex(bad.index)[bad].cov() * YEAR
    W = {n: weights(s["kind"], P, s, A, lab == "Bear") for n, s in A["mixes"].items()}
    R = {n: run(w, ret, cost, lag).loc[A["start"]:] for n, w in W.items()}
    b, rows = R[A["benchmark"]]["net"], []
    reg = lab.shift(1).reindex(b.index)
    vol = lambda w, S: math.sqrt(max(float(w @ S @ w), 0.0))  # noqa: E731
    for n, s in A["mixes"].items():
        d, x2, w = R[n], run(W[n], ret, 2 * cost, lag).loc[A["start"]:]["net"], W[n].iloc[-1]
        g1, g2 = (gap(d["net"], b, B), gap(x2, b, B)) if n != A["benchmark"] else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        halves = tuple(sharpe(d["net"][m]) - sharpe(b[m]) for m in (b.index < split, b.index >= split))
        rc, rs = risk_contributions(w, cov), risk_contributions(w, stress)
        rows.append({"name": n, "style": s["style"], "weights": {k: float(v) for k, v in w.items() if v > .0005}, "cash": max(0.0, float(1 - w.sum())), "risk": rc[rc.abs() > 1e-6].to_dict(), "risk_stress": rs[rs.abs() > 1e-6].to_dict(),
                     "vol_now": vol(w, cov), "vol_stress": vol(w, stress), **metrics(d["net"]), "sharpe2": sharpe(x2), "gap": g1, "gap2": g2, "halves": halves, "turnover": float(d["turnover"].mean() * YEAR),
                     "years": yearly(d["net"]), "recent": metrics(d["net"].loc[str(split.date()):]), "supported": bool(g2[1] > 0 and min(halves) > 0),
                     "regimes": {k: {"mean": float(d["net"][reg == k].mean() * YEAR), "vol": float(d["net"][reg == k].std() * math.sqrt(YEAR)), "n": int((reg == k).sum())} for k in market_regimes.TREND}})
    by = {k: {a: float(ret.loc[A["start"]:, a][reg == k].mean() * YEAR) for a in P} for k in market_regimes.TREND}
    return {"rows": rows, "nav": pd.DataFrame({n: (1 + d["net"]).cumprod() for n, d in R.items()}), "assets": A["assets"], "groups": A["groups"], "regime": lab.iloc[-1], "by_regime": by, "days": {k: int((reg == k).sum()) for k in market_regimes.TREND},
            "from": str(b.index[0].date()), "to": str(b.index[-1].date()), "benchmark": A["benchmark"], "vols": pd.Series(np.sqrt(np.diag(cov)), index=P.columns).to_dict()}


def concentration(w: dict[str, float], ret: pd.DataFrame, names: dict[str, str]) -> Row:
    """Where a given mix carries its risk, in the past year and in the worst weeks for stocks."""
    x, s = ret[list(w)].dropna().tail(2520), pd.Series(w)
    bad = bad_weeks(x["SPY"])
    a, b = risk_contributions(s, x.tail(YEAR).cov()), risk_contributions(s, x.reindex(bad.index)[bad].cov())
    e = np.linalg.eigvalsh(x.tail(YEAR).corr().to_numpy())
    p = e / e.sum()
    return {"rows": [{"name": names.get(k, k), "symbol": k, "weight": float(s[k]), "risk": float(a[k]), "stress": float(b[k])} for k in s.index], "bets": float(np.exp(-(p * np.log(p)).sum())), "effective": float(1 / (s ** 2).sum())}
