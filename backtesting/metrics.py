"""Performance metrics (CLAUDE.md §7). Returns are simple daily NAV returns; `ppy` annualizes."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cqti.research.returns import annualized_return, drawdown

from .engine import BacktestResult, round_trips


def max_drawdown_and_duration(nav: pd.Series) -> tuple[float, int]:
    dd = drawdown(nav)
    under = (dd < 0).to_numpy()
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return float(dd.min()), int(longest)


def sortino(r: pd.Series, ppy: int) -> float:
    downside = np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2))
    return float(r.mean() / downside * np.sqrt(ppy)) if downside > 0 else float("nan")


def var_es(r: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical one-period VaR and ES as positive loss fractions."""
    x = r.dropna().to_numpy()
    if len(x) == 0:
        return float("nan"), float("nan")
    q = np.quantile(x, 1 - level)
    return float(-q), float(-x[x <= q].mean())


def benchmark_relative(r: pd.Series, b: pd.Series, ppy: int) -> dict[str, float]:
    d = pd.concat([r, b], axis=1).dropna()
    if len(d) < 3:
        return {}
    y, x = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
    beta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    alpha = float((y.mean() - beta * x.mean()) * ppy)
    active = y - x
    te = float(active.std(ddof=1) * np.sqrt(ppy))
    ir = float(active.mean() * ppy / te) if te > 0 else float("nan")
    return {"alpha_ann": alpha, "beta": beta, "tracking_error": te, "information_ratio": ir,
            "correlation": float(np.corrcoef(y, x)[0, 1])}


def compute_metrics(res: BacktestResult, benchmark_returns: pd.Series | None = None,
                    gross: BacktestResult | None = None, start=None, end=None) -> dict[str, Any]:
    """Full metric set over [start, end] (defaults: whole sample)."""
    ppy = res.meta["ppy"]
    sl = slice(start, end)
    r = res.returns.loc[sl]
    nav = res.nav.loc[sl]
    nav = nav / nav.iloc[0] * (1 + r.iloc[0])
    vol = float(r.std(ddof=1) * np.sqrt(ppy))
    cagr = annualized_return(r, ppy)
    mdd, mdd_dur = max_drawdown_and_duration(pd.concat([pd.Series([1.0]), nav.reset_index(drop=True)]))
    trips = round_trips(res)
    if len(trips):
        trips = trips[(trips["entry"] >= r.index[0]) & (trips["entry"] <= r.index[-1])]
    wins, losses = trips.loc[trips["pnl"] > 0, "pnl"], trips.loc[trips["pnl"] < 0, "pnl"]
    gross_exp = res.weights.loc[sl].abs().sum(axis=1)
    var95, es95 = var_es(r, 0.95)
    m: dict[str, Any] = {
        "start": str(r.index[0].date()), "end": str(r.index[-1].date()), "n_days": len(r),
        "total_return": float(np.prod(1 + r.to_numpy()) - 1), "cagr": cagr, "ann_vol": vol,
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(ppy)) if r.std(ddof=1) > 0 else float("nan"),
        "sortino": sortino(r, ppy), "max_drawdown": mdd, "max_drawdown_days": mdd_dur,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "hit_rate_daily": float((r[gross_exp.shift(1, fill_value=0) > 0] > 0).mean())
        if (gross_exp > 0).any() else float("nan"),
        "n_trades": int(len(trips)),
        "win_rate": float((trips["pnl"] > 0).mean()) if len(trips) else float("nan"),
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0
        else float("nan"),
        "avg_holding_bars": float(trips["bars"].mean()) if len(trips) else float("nan"),
        "turnover_ann": float(res.turnover.loc[sl].mean() * ppy),
        "costs_total": float(res.costs.loc[sl].sum()),
        "avg_gross_exposure": float(gross_exp.mean()),
        "avg_net_exposure": float(res.weights.loc[sl].sum(axis=1).mean()),
        "max_gross_exposure": float(gross_exp.max()),
        "no_trade_share": float((gross_exp == 0).mean()),
        "var95_1d": var95, "es95_1d": es95,
        "skew": float(r.skew()), "excess_kurtosis": float(r.kurt()),
    }
    if gross is not None:
        gr = gross.returns.loc[sl]
        m["cagr_gross"] = annualized_return(gr, ppy)
        m["sharpe_gross"] = float(gr.mean() / gr.std(ddof=1) * np.sqrt(ppy)) if gr.std(ddof=1) > 0 else float("nan")
        m["cost_drag_cagr"] = m["cagr_gross"] - cagr
    if benchmark_returns is not None:
        b = benchmark_returns.loc[sl]
        m["benchmark"] = {"cagr": annualized_return(b, ppy),
                          "sharpe": float(b.mean() / b.std(ddof=1) * np.sqrt(ppy)),
                          "max_drawdown": max_drawdown_and_duration((1 + b.fillna(0)).cumprod())[0]}
        m.update(benchmark_relative(r, b, ppy))
    m.update({k: res.meta[k] for k in ("stale_marks", "partial_fills", "forced_exits", "blocked_trades_no_open",
                                         "cost_multiplier", "risk_engine")})
    return m
