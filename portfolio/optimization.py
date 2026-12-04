"""Portfolio optimization. Every optimizer returns an OptResult whose `status` is checked:
on solver failure, infeasibility or degenerate inputs the result is NO TRADE (zero weights),
never a silent fallback to an arbitrary portfolio."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cqti.research.covariance import nearest_psd


@dataclass
class OptResult:
    weights: pd.Series
    status: str        # "optimal" | "no_trade: <reason>"
    objective: float = float("nan")

    @property
    def ok(self) -> bool:
        return self.status == "optimal"


def _no_trade(index, reason: str) -> OptResult:
    return OptResult(pd.Series(0.0, index=index), f"no_trade: {reason}")


def _check(cov: pd.DataFrame) -> str | None:
    c = cov.to_numpy()
    if c.size == 0 or not np.all(np.isfinite(c)):
        return "covariance has missing/non-finite values"
    return None


def mean_variance(mu: pd.Series, cov: pd.DataFrame, risk_aversion: float = 5.0,
                  long_only: bool = True, max_weight: float = 1.0, budget: float = 1.0,
                  allow_cash: bool = True, min_expected_return: float = 0.0) -> OptResult:
    """max w'mu - (lambda/2) w'Σw  s.t.  sum(w) <= budget (== if not allow_cash), bounds.
    If no asset has mu > min_expected_return, the answer is NO TRADE (cash)."""
    idx = cov.index
    if (err := _check(cov)) or mu.reindex(idx).isna().any():
        return _no_trade(idx, err or "missing expected returns")
    m = mu.reindex(idx).to_numpy()
    if allow_cash and long_only and not (m > min_expected_return).any():
        return _no_trade(idx, "no asset with positive expected excess return")
    S = nearest_psd(cov.to_numpy())
    n = len(idx)
    lb = 0.0 if long_only else -max_weight
    cons = [{"type": "ineq" if allow_cash else "eq", "fun": lambda w: budget - w.sum()}]
    obj = lambda w: -(w @ m - 0.5 * risk_aversion * w @ S @ w)
    jac = lambda w: -(m - risk_aversion * S @ w)
    res = minimize(obj, np.full(n, min(budget / n, max_weight)), jac=jac, method="SLSQP",
                   bounds=[(lb, max_weight)] * n, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        return _no_trade(idx, f"solver failed: {res.message}")
    w = np.where(np.abs(res.x) < 1e-8, 0.0, res.x)
    return OptResult(pd.Series(w, index=idx), "optimal", float(-res.fun))


def minimum_variance(cov: pd.DataFrame, long_only: bool = True, max_weight: float = 1.0
                     ) -> OptResult:
    idx = cov.index
    if err := _check(cov):
        return _no_trade(idx, err)
    S = nearest_psd(cov.to_numpy())
    n = len(idx)
    res = minimize(lambda w: w @ S @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * S @ w,
                   method="SLSQP", bounds=[(0.0 if long_only else -max_weight, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 500, "ftol": 1e-14})
    if not res.success:
        return _no_trade(idx, f"solver failed: {res.message}")
    return OptResult(pd.Series(np.where(np.abs(res.x) < 1e-8, 0.0, res.x), index=idx), "optimal",
                     float(res.fun))


def risk_parity(cov: pd.DataFrame, budgets: pd.Series | None = None) -> OptResult:
    """Equal (or budgeted) risk contribution, long-only, fully invested (Spinu convex form)."""
    idx = cov.index
    if err := _check(cov):
        return _no_trade(idx, err)
    S = nearest_psd(cov.to_numpy())
    n = len(idx)
    b = np.full(n, 1.0 / n) if budgets is None else budgets.reindex(idx).to_numpy()
    obj = lambda y: 0.5 * y @ S @ y - b @ np.log(y)
    jac = lambda y: S @ y - b / y
    res = minimize(obj, np.full(n, 1.0), jac=jac, method="L-BFGS-B", bounds=[(1e-10, None)] * n,
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000})
    if not res.success:
        return _no_trade(idx, f"solver failed: {res.message}")
    w = res.x / res.x.sum()
    return OptResult(pd.Series(w, index=idx), "optimal", float(res.fun))


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Fractional contribution of each asset to portfolio variance (sums to 1)."""
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    S = cov.to_numpy()
    tot = w @ S @ w
    if tot <= 0:
        return pd.Series(0.0, index=cov.index)
    return pd.Series(w * (S @ w) / tot, index=cov.index)


def allocate_strategies(strategy_returns: pd.DataFrame, method: str = "inverse_vol",
                        min_obs: int = 126, min_active_share: float = 0.25) -> OptResult:
    """Risk-adjusted capital allocation across strategy return streams (trailing data only).

    Streams with < min_obs observations, or that are invested (non-zero return) on fewer than
    `min_active_share` of days, get 0: a mostly-idle stream has artificially low volatility and
    would otherwise dominate inverse-vol / risk-parity weights. If none qualify -> NO TRADE."""
    r = strategy_returns.dropna(how="all")
    ok = [c for c in r.columns if r[c].count() >= min_obs and r[c].std() > 0
          and float((r[c].dropna().abs() > 1e-12).mean()) >= min_active_share]
    if not ok:
        return _no_trade(strategy_returns.columns, "insufficient strategy history")
    sub = r[ok].dropna()
    if method == "inverse_vol":
        iv = 1.0 / sub.std(ddof=1)
        w = iv / iv.sum()
        res = OptResult(w, "optimal")
    elif method == "risk_parity":
        res = risk_parity(sub.cov())
    else:
        raise ValueError(f"unknown allocation method {method!r}")
    return OptResult(res.weights.reindex(strategy_returns.columns).fillna(0.0), res.status,
                     res.objective)
