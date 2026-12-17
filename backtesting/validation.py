"""Backtest orchestration and validation: gross/net/stress runs, IS/OOS split, walk-forward,
parameter sensitivity, sub-periods, look-ahead audit, multiple-testing (DSR) bookkeeping."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cqti.research.stats import deflated_sharpe_ratio
from strategies.base import MarketData, Strategy

from .costs import CostModel
from .engine import BacktestResult, run_backtest
from .metrics import benchmark_relative, compute_metrics


def utc_ts(x) -> pd.Timestamp:
    """Timestamp in UTC whether x is naive (interpreted as UTC) or tz-aware."""
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


@dataclass
class Universe:
    """Symbol -> asset class, and the annualization factor for the run.

    Crypto (24/7, UTC days) cannot share a run with exchange-traded instruments: on days one
    calendar trades and the other does not, missing closes would force spurious exits and break
    trailing windows. Such universes are rejected; run them separately."""
    asset_class: dict[str, str]

    def __post_init__(self) -> None:
        classes = set(self.asset_class.values()) - {"index"}
        if "crypto" in classes and len(classes) > 1:
            raise ValueError("mixed trading calendars: crypto cannot be combined with "
                             f"{sorted(classes - {'crypto'})} in one run; run them separately")

    def ppy(self, cfg: dict) -> int:
        classes = set(self.asset_class.values())
        ann = cfg["research"]["annualization"]
        return max(int(ann[c]) for c in classes)   # crypto present -> 365

    def tradable(self, cfg: dict) -> dict[str, bool]:
        blocked = set(cfg["backtest"].get("non_tradable_asset_classes", []))
        return {s: a not in blocked for s, a in self.asset_class.items()}


def simulate(weights: pd.DataFrame, data: MarketData, cfg: dict, uni: Universe, *,
             cost_multiplier: float = 1.0, gross: bool = False, risk_engine=None
             ) -> BacktestResult:
    cols = list(data.close.columns)
    cm = (CostModel.zero(len(cols)) if gross else
          CostModel.from_config(cfg, [uni.asset_class[c] for c in cols], cost_multiplier))
    bt = cfg["backtest"]
    return run_backtest(weights, data.close, data.open, cm,
                        initial_capital=float(bt["initial_capital"]), ppy=uni.ppy(cfg),
                        volume=data.volume, adv_window=int(bt.get("adv_window", 20)),
                        max_adv_participation=bt.get("max_adv_participation"),
                        tradable=uni.tradable(cfg), risk_engine=risk_engine)


@dataclass
class Evaluation:
    strategy: str
    params: dict[str, Any]
    net: BacktestResult
    gross: BacktestResult
    stress: BacktestResult
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Primary benchmark: buy-and-hold of the strategy's own universe, simulated through the
    # same engine (next-open fills, same cost model, same windows). None for risk-gated runs.
    primary: BacktestResult | None = None
    primary_stress: BacktestResult | None = None


def evaluate(strategy: Strategy, data: MarketData, cfg: dict, uni: Universe, *,
             benchmark: pd.Series | None = None, oos_start: str | None = None,
             risk_engine=None, primary_benchmark: bool = True) -> Evaluation:
    """Net, gross and cost-stressed runs; metrics for full / in-sample / out-of-sample.

    `benchmark` (secondary, e.g. SPY) is a gross close-to-close return series aligned to the
    strategy calendar (see `align_benchmark_returns`). The primary benchmark is buy-and-hold of
    the strategy's own universe through the same engine and costs (skipped for risk-gated runs).
    """
    w = strategy.target_weights(data)
    mult = float(cfg["backtest"].get("cost_stress_multiplier", 2.0))
    net = simulate(w, data, cfg, uni, risk_engine=risk_engine)
    gross = simulate(w, data, cfg, uni, gross=True, risk_engine=risk_engine)
    stress = simulate(w, data, cfg, uni, cost_multiplier=mult, risk_engine=risk_engine)
    ev = Evaluation(strategy.name, dict(strategy.p), net, gross, stress)
    if primary_benchmark and risk_engine is None:
        bw = buy_and_hold_weights(data)
        ev.primary = simulate(bw, data, cfg, uni)
        ev.primary_stress = simulate(bw, data, cfg, uni, cost_multiplier=mult)
    periods = {"full": (None, None)}
    if oos_start:
        cut = utc_ts(oos_start)
        periods["in_sample"] = (None, cut - pd.Timedelta(days=1))
        periods["out_of_sample"] = (cut, None)
    for name, (a, b) in periods.items():
        if len(net.returns.loc[a:b]) < 2:
            continue
        ev.metrics[name] = compute_metrics(net, benchmark, gross, a, b)
        ev.metrics[name]["stress_cagr"] = compute_metrics(stress, None, None, a, b)["cagr"]
        ev.metrics[name]["stress_sharpe"] = compute_metrics(stress, None, None, a, b)["sharpe"]
        if ev.primary is not None:
            pm = compute_metrics(ev.primary, None, None, a, b)
            ev.metrics[name]["primary_benchmark"] = {
                k: pm[k] for k in ("cagr", "ann_vol", "sharpe", "sortino", "max_drawdown",
                                   "max_drawdown_days", "calmar", "turnover_ann")}
            ev.metrics[name]["primary_benchmark"]["stress_sharpe"] = compute_metrics(
                ev.primary_stress, None, None, a, b)["sharpe"]
            rel = benchmark_relative(net.returns.loc[a:b], ev.primary.returns.loc[a:b],
                                     net.meta["ppy"])
            ev.metrics[name]["vs_primary"] = rel
    return ev


def buy_and_hold_weights(data: MarketData) -> pd.DataFrame:
    """Equal-weight, fully invested buy-and-hold of the universe (weight 1/n on each symbol
    with a close; held constant, so the engine trades only at entry and on data gaps)."""
    have = data.close.notna()
    n = have.sum(axis=1).replace(0, np.nan)
    return have.astype(float).div(n, axis=0).fillna(0.0)


def align_benchmark_returns(close: pd.Series, index: pd.Index) -> pd.Series:
    """Gross close-to-close benchmark returns on another instrument's calendar.

    Returns are computed on the benchmark's own trading rows; on calendar days on which the
    benchmark does not trade (e.g. weekends for SPY when the strategy is crypto) the return is
    0 because a held position keeps its last price. The first trading day after a closure
    therefore carries the full close-to-close move (e.g. Friday -> Monday). Outside the
    benchmark's own date span the value is NaN (nothing is extrapolated)."""
    own = close.dropna()
    if own.empty:
        return pd.Series(np.nan, index=index)
    idx = pd.DatetimeIndex(index)
    px = own.reindex(idx.union(own.index)).ffill().reindex(idx)
    px[(idx < own.index[0]) | (idx > own.index[-1])] = np.nan
    return px.pct_change(fill_method=None)


def drop_incomplete_bars(long: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """Remove bars that were not yet final at `asof` (default: now, UTC), using the stored
    `available_at` timestamp. Guards backtests and paper runs against in-progress bars."""
    if "available_at" not in long.columns:
        return long
    asof = utc_ts(asof) if asof is not None else pd.Timestamp.now(tz="UTC")
    return long[long["available_at"] <= asof]


def subperiod_table(res: BacktestResult, freq: str = "YE", tolerance_days: int = 7
                    ) -> pd.DataFrame:
    """Per calendar period: actual first/last bar, number of bars, whether the period is
    fully covered (first and last bar within `tolerance_days` of the period bounds), the
    period (not annualized) return, annualized vol and Sharpe, and the share of days with any
    position. Partial periods (sample start/end, warm-up) are labelled, never shown as full."""
    rows = []
    for t, r in res.returns.groupby(pd.Grouper(freq=freq)):
        if len(r) < 2:
            continue
        p_end = t.normalize()
        p_start = (p_end - pd.tseries.frequencies.to_offset(freq)) + pd.Timedelta(days=1)
        complete = ((r.index[0].normalize() - p_start).days <= tolerance_days
                    and (p_end - r.index[-1].normalize()).days <= tolerance_days)
        sd = r.std(ddof=1)
        inv = res.weights.loc[r.index].abs().sum(axis=1) > 0
        rows.append({"period": f"{p_end.year}" + ("" if complete else " (partial)"),
                     "first_bar": str(r.index[0].date()), "last_bar": str(r.index[-1].date()),
                     "n_bars": len(r), "complete": bool(complete),
                     "return": float(np.prod(1 + r) - 1),
                     "vol_ann": float(sd * np.sqrt(res.meta["ppy"])),
                     "sharpe": float(r.mean() / sd * np.sqrt(res.meta["ppy"])) if sd > 0 else np.nan,
                     "invested_share": float(inv.mean())})
    return pd.DataFrame(rows)


def param_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


def walk_forward(strategy_cls: type[Strategy], grid: list[dict[str, Any]], data: MarketData,
                 cfg: dict, uni: Universe, train_bars: int, test_bars: int,
                 base_params: dict[str, Any] | None = None, end=None) -> dict[str, Any]:
    """Rolling-origin walk-forward. In each fold the variant with the best *net train-window*
    Sharpe is selected and evaluated on the following test window only.

    Each variant is simulated once over the full sample (strategies are causal; verified by
    look-ahead tests), and windows are sliced from those runs. Approximation (documented):
    switching between variants at fold boundaries incurs no extra transition cost.
    `end` restricts folds to dates <= end (e.g. the IS boundary, keeping the OOS untouched)."""
    base = base_params or {}
    runs = []
    for g in grid:
        s = strategy_cls(**{**base, **g})
        runs.append(simulate(s.target_weights(data), data, cfg, uni).returns)
    R = pd.concat(runs, axis=1)
    R.columns = range(len(grid))
    if end is not None:
        R = R.loc[:utc_ts(end)]
    ppy = uni.ppy(cfg)
    folds, oos = [], []
    start = train_bars
    while start + 1 < len(R):
        tr = R.iloc[start - train_bars:start]
        te = R.iloc[start:start + test_bars]
        sr = tr.mean() / tr.std(ddof=1).replace(0, np.nan)
        best = int(sr.fillna(-np.inf).idxmax())
        oos.append(te[best])
        folds.append({"test_start": str(te.index[0].date()), "test_end": str(te.index[-1].date()),
                      "chosen": grid[best], "train_sharpe_ann": float(sr[best] * np.sqrt(ppy)),
                      "test_sharpe_ann": float(te[best].mean() / te[best].std(ddof=1) * np.sqrt(ppy))
                      if te[best].std(ddof=1) > 0 else float("nan")})
        start += test_bars
    oos_r = pd.concat(oos) if oos else pd.Series(dtype=float)
    per_variant_sr = (R.mean() / R.std(ddof=1)).replace([np.inf, -np.inf], np.nan).dropna()
    dsr = (deflated_sharpe_ratio(oos_r, n_trials=len(grid), var_sr_trials=float(per_variant_sr.var()))
           if len(oos_r) > 10 and len(per_variant_sr) > 1 else float("nan"))
    # Per-period net Sharpe of every grid variant over the walk-forward window, aligned with
    # `grid` (NaN where undefined), so callers can record each variant in the trial register.
    all_sr = (R.mean() / R.std(ddof=1)).replace([np.inf, -np.inf], np.nan)
    return {"folds": folds, "oos_returns": oos_r, "n_variants": len(grid),
            "variant_params": [dict(g) for g in grid],
            "variant_sharpes": [float(all_sr[i]) for i in range(len(grid))],
            "window": [str(R.index[0].date()), str(R.index[-1].date())] if len(R) else None,
            "oos_sharpe_ann": float(oos_r.mean() / oos_r.std(ddof=1) * np.sqrt(ppy))
            if len(oos_r) > 1 and oos_r.std(ddof=1) > 0 else float("nan"),
            "deflated_sharpe_prob": dsr}


def sensitivity(strategy_cls: type[Strategy], base_params: dict[str, Any], param: str,
                values: list[Any], data: MarketData, cfg: dict, uni: Universe,
                start=None, end=None) -> pd.DataFrame:
    rows = []
    for v in values:
        s = strategy_cls(**{**base_params, param: v})
        res = simulate(s.target_weights(data), data, cfg, uni)
        m = compute_metrics(res, start=start, end=end)
        rows.append({param: v, "cagr": m["cagr"], "sharpe": m["sharpe"],
                     "max_drawdown": m["max_drawdown"], "turnover_ann": m["turnover_ann"],
                     "no_trade_share": m["no_trade_share"]})
    return pd.DataFrame(rows)


def sensitivity_grid(strategy_cls: type[Strategy], base_params: dict[str, Any],
                     grid: dict[str, list[Any]], data: MarketData, cfg: dict, uni: Universe,
                     start=None, end=None) -> pd.DataFrame:
    """One-at-a-time sensitivity: each parameter varied over its values with all others at
    `base_params`, evaluated net and at the stress cost multiple over [start, end] only (use the
    training window). Descriptive: nothing is selected from this table."""
    mult = float(cfg["backtest"].get("cost_stress_multiplier", 2.0))
    base_p = strategy_cls(**base_params).p
    rows = []
    for param, values in grid.items():
        for v in values:
            s = strategy_cls(**{**base_params, param: v})
            w = s.target_weights(data)
            m = compute_metrics(simulate(w, data, cfg, uni), start=start, end=end)
            ms = compute_metrics(simulate(w, data, cfg, uni, cost_multiplier=mult),
                                 start=start, end=end)
            rows.append({"param": param, "value": v,
                         "is_base": v == base_p.get(param),
                         "cagr": m["cagr"], "ann_vol": m["ann_vol"], "sharpe": m["sharpe"],
                         "stress_sharpe": ms["sharpe"], "max_drawdown": m["max_drawdown"],
                         "avg_gross_exposure": m["avg_gross_exposure"],
                         "turnover_ann": m["turnover_ann"], "no_trade_share": m["no_trade_share"]})
    return pd.DataFrame(rows)


def lookahead_audit(strategy: Strategy, data: MarketData, cut: int, seed: int = 0) -> bool:
    """True if perturbing all prices after row `cut` leaves weights at rows < cut unchanged."""
    rng = np.random.default_rng(seed)
    shock = pd.DataFrame(np.exp(rng.normal(0, 0.05, data.close.iloc[cut:].shape)),
                         index=data.close.index[cut:], columns=data.close.columns)
    def pert(x):
        if x is None:
            return None
        y = x.copy()
        y.iloc[cut:] = y.iloc[cut:] * shock
        return y
    alt = MarketData(pert(data.close), pert(data.open), pert(data.high), pert(data.low),
                     data.volume)
    a = strategy.target_weights(data).iloc[:cut]
    b = strategy.target_weights(alt).iloc[:cut]
    return bool(np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True))


def buy_and_hold_returns(close: pd.Series) -> pd.Series:
    """Benchmark daily returns (gross, close-to-close) on the series' own calendar. To compare
    with a strategy on a different calendar use `align_benchmark_returns`."""
    return close.dropna().pct_change(fill_method=None)
