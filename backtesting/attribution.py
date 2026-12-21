"""Performance attribution that reconciles exactly to the simulated return.

Daily effects use holdings at the previous close. Trading after the open makes the realized P&L
differ from holdings x return; that difference is reported as `trading`, not hidden. Effects are
linked over time with Carino (1999) coefficients, so they add up to the cumulative return."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.factors import factor_regression

from .engine import BacktestResult


def _log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(ln(1+a) - ln(1+b)) / (a - b), with the limit 1/(1+a) when a == b."""
    d = a - b
    same = np.abs(d) < 1e-12
    return np.where(same, 1 / (1 + a), (np.log1p(a) - np.log1p(b)) / np.where(same, 1.0, d))


def carino_link(effects: pd.DataFrame, rp: pd.Series, rb: pd.Series) -> pd.Series:
    """Sum of linked effects. If each row of `effects` sums to rp - rb, the result sums to the
    difference of the compounded returns."""
    a, b = rp.to_numpy(), rb.to_numpy()
    A, B = np.prod(1 + a) - 1, np.prod(1 + b) - 1
    k = _log_ratio(a, b) / _log_ratio(np.array([A]), np.array([B]))[0]
    return effects.mul(k, axis=0).sum()


def _nav_prev(res: BacktestResult) -> pd.Series:
    return res.nav.shift(1).fillna(res.meta["initial_capital"])


def contribution(res: BacktestResult, start=None, end=None) -> pd.Series:
    """Linked contribution of each symbol, plus `trading_costs` and `holding_costs`, to the
    cumulative net return over [start, end]."""
    nav0 = _nav_prev(res)
    e = res.pnl.div(nav0, axis=0)
    tc = res.trade_costs.sum(axis=1)
    e["trading_costs"] = -tc / nav0
    e["holding_costs"] = -(res.costs - tc) / nav0
    e, r = e.loc[start:end], res.returns.loc[start:end]
    return carino_link(e, r, r * 0.0)


def brinson(res: BacktestResult, bench: BacktestResult, groups: dict[str, str], start=None,
            end=None) -> pd.DataFrame:
    """Brinson–Fachler allocation / selection / interaction by group against a benchmark run on
    the same calendar, plus `trading` and `costs`. Cash is a group with zero return. Where one
    side holds nothing in a group, that group's return is taken from the other side, so the
    effect falls in allocation. The grand total equals the difference in cumulative return."""
    g = pd.Series({c: groups.get(c, "other") for c in res.weights.columns})
    names = sorted(g.unique()) + ["cash"]

    def side(x: BacktestResult):
        w = x.weights.shift(1).fillna(0.0)
        nav0 = _nav_prev(x)
        r = x.pnl.div(nav0, axis=0)                       # realized contribution per symbol
        held = _asset_return(x) * w                       # holdings x close-to-close return
        wg = w.T.groupby(g).sum().T.reindex(columns=names, fill_value=0.0)
        wg["cash"] = 1 - wg.drop(columns="cash").sum(axis=1)
        cg = held.T.groupby(g).sum().T.reindex(columns=names, fill_value=0.0)
        return wg, cg, (r - held).sum(axis=1), -x.costs / nav0

    wp, cp, tp, kp = side(res)
    wb, cb, tb, kb = side(bench)
    rp = (cp / wp.where(wp.abs() > 1e-12))
    rb = (cb / wb.where(wb.abs() > 1e-12))
    rp, rb = rp.fillna(rb).fillna(0.0), rb.fillna(rp).fillna(0.0)
    tot = (wb * rb).sum(axis=1)
    parts = {"allocation": (wp - wb).mul(rb.sub(tot, axis=0)), "selection": wb * (rp - rb),
             "interaction": (wp - wb) * (rp - rb)}
    e = pd.concat({k: v for k, v in parts.items()}, axis=1)
    e[("trading", "total")] = tp - tb
    e[("costs", "total")] = kp - kb
    s = carino_link(e.loc[start:end], res.returns.loc[start:end], bench.returns.loc[start:end])
    out = s.unstack(0).reindex(columns=["allocation", "selection", "interaction", "trading",
                                        "costs"]).fillna(0.0)
    out = out.reindex([*names, "total"]).fillna(0.0)
    out.loc["total"] = out.sum()
    return out


def _asset_return(x: BacktestResult) -> pd.DataFrame:
    """Close-to-close asset returns stored by the engine (missing = 0: position is marked
    stale, so it earns nothing that day)."""
    return x.asset_returns.fillna(0.0)


def factor_attribution(r: pd.Series, factors: pd.DataFrame, ppy: int) -> pd.DataFrame:
    """Annualized arithmetic mean return split into beta x factor mean, plus alpha (HAC t).
    Rows add up to the mean return on the common sample."""
    d = pd.concat([r.rename("_r"), factors], axis=1).dropna()
    fr = factor_regression(d["_r"], d[factors.columns])
    rows = {c: {"beta": fr.betas[c], "t": fr.beta_t[c],
                "return_ann": fr.betas[c] * d[c].mean() * ppy} for c in factors.columns}
    rows["alpha"] = {"beta": np.nan, "t": fr.alpha_t, "return_ann": fr.alpha * ppy}
    out = pd.DataFrame(rows).T
    out.loc["total"] = [np.nan, np.nan, out["return_ann"].sum()]
    return out
