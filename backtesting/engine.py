"""Daily event-loop backtester (simulation only; no broker connectivity).

Timing: target weights decided at the close of bar t -> reviewed by the risk engine at t ->
executed at the open of bar t+1 (config backtest.execution = next_open). Same-bar execution is
impossible by construction.

Rules (deterministic, documented):
* A symbol with no open price at t+1 cannot trade that day; its position is held.
* Positions are marked at the last available price when a close is missing ("stale mark",
  counted in the result). Prices are never invented.
* Non-tradable asset classes (config backtest.non_tradable_asset_classes) are forced to 0.
* Trades are capped at max_adv_participation x trailing ADV notional (partial fills, counted).
* Delisting / end of data: a position in a symbol whose data ends before the sample end is
  closed at its last available close (with costs), counted as `forced_exits`.
* Costs: backtesting.costs.CostModel. Gross results are a parallel run with zero costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from cqti.logging_utils import get_logger

from .costs import CostModel, trailing_adv_notional

log = get_logger(__name__)


class RiskReviewer(Protocol):
    def review(self, ts: pd.Timestamp, proposed: pd.Series, state: dict[str, Any]) -> Any:
        """Return an object with `.action` ('APPROVE'|'RESIZE'|'VETO'), `.weights` (pd.Series)
        and `.reasons` (list[str])."""


@dataclass
class BacktestResult:
    nav: pd.Series
    returns: pd.Series
    weights: pd.DataFrame          # end-of-day held weights
    targets: pd.DataFrame          # approved targets decided at close t
    proposed: pd.DataFrame         # strategy targets before risk review
    trades: pd.DataFrame           # traded notional per day/symbol
    costs: pd.Series               # transaction + holding costs per day (currency)
    turnover: pd.Series            # sum |trade| / NAV at open
    pnl: pd.DataFrame              # per-symbol P&L per day (before costs)
    trade_costs: pd.DataFrame      # per-symbol transaction costs per day
    risk_log: pd.DataFrame
    asset_returns: pd.DataFrame    # close-to-last-mark returns behind `pnl` (attribution)
    meta: dict[str, Any] = field(default_factory=dict)


def run_backtest(target_weights: pd.DataFrame, close: pd.DataFrame, open_: pd.DataFrame,
                 cost_model: CostModel, *, initial_capital: float, ppy: int = 252,
                 volume: pd.DataFrame | None = None, adv_window: int = 20,
                 max_adv_participation: float | None = None,
                 tradable: dict[str, bool] | None = None,
                 risk_engine: RiskReviewer | None = None,
                 risk_lookback: int = 252) -> BacktestResult:
    cols = list(close.columns)
    W = target_weights.reindex(index=close.index, columns=cols).fillna(0.0)
    if tradable:
        blocked = [c for c in cols if not tradable.get(c, True)]
        if blocked and (W[blocked].abs().to_numpy() > 0).any():
            log.warning("forcing non-tradable symbols to 0: %s", blocked)
        W[blocked] = 0.0
    O = open_.reindex_like(close).to_numpy(dtype=float)
    C = close.to_numpy(dtype=float)
    Wn = W.to_numpy()
    rets = close.pct_change(fill_method=None)
    sigma = rets.rolling(adv_window, min_periods=adv_window).std().shift(1).to_numpy()
    adv = trailing_adv_notional(close, volume, adv_window).to_numpy()
    n, k = C.shape
    has_any = np.isfinite(C)
    last_valid = np.where(has_any.any(axis=0), n - 1 - np.argmax(has_any[::-1], axis=0), -1)
    forced_exits = 0

    pos = np.zeros(k)
    cash = float(initial_capital)
    last_px = np.full(k, np.nan)
    nav = np.zeros(n)
    held_w = np.zeros((n, k))
    approved = np.zeros((n, k))
    trades = np.zeros((n, k))
    tcost = np.zeros((n, k))
    pnl = np.zeros((n, k))
    aret = np.full((n, k), np.nan)
    costs = np.zeros(n)
    turnover = np.zeros(n)
    pending: np.ndarray | None = None
    stale_marks = partial_fills = blocked_trades = 0
    risk_rows: list[dict[str, Any]] = []
    rets_np = rets.to_numpy()

    for i in range(n):
        o, c = O[i], C[i]
        has_o, has_c = np.isfinite(o), np.isfinite(c)
        mark0 = last_px
        # 1) overnight move to the open
        ok = has_o & np.isfinite(last_px)
        g = np.where(ok, o / np.where(ok, last_px, 1.0), 1.0)
        pnl[i] += pos * (g - 1.0)
        pos = pos * g
        last_px = np.where(has_o, o, last_px)
        nav_open = cash + pos.sum()
        # 2) execute targets decided at the previous close
        if pending is not None and nav_open > 0:
            tgt = pending * nav_open
            want = tgt - pos
            can = has_o & np.isfinite(last_px)
            blocked_trades += int(np.sum(~can & (np.abs(want) > 1e-9)))
            trade = np.where(can, want, 0.0)
            if max_adv_participation is not None:
                cap = max_adv_participation * adv[i]
                capped = np.isfinite(cap) & (np.abs(trade) > cap)
                partial_fills += int(capped.sum())
                trade = np.where(capped, np.sign(trade) * cap, trade)
            cst = cost_model.trade_cost(trade, adv[i], sigma[i])
            pos = pos + trade
            cash -= trade.sum() + cst.sum()
            trades[i], tcost[i] = trade, cst
            costs[i] += cst.sum()
            turnover[i] = np.abs(trade).sum() / nav_open
        # 3) open -> close
        ok = has_c & np.isfinite(last_px)
        g = np.where(ok, c / np.where(ok, last_px, 1.0), 1.0)
        pnl[i] += pos * (g - 1.0)
        pos = pos * g
        stale_marks += int(np.sum((pos != 0) & ~has_c))
        last_px = np.where(has_c, c, last_px)
        aret[i] = last_px / mark0 - 1.0
        ended = (last_valid == i) & (i < n - 1) & (pos != 0)
        if ended.any():  # data ends (delisting / end of coverage): exit at last close
            ex = np.where(ended, -pos, 0.0)
            cst = cost_model.trade_cost(ex, adv[i], sigma[i])
            pos = pos + ex
            cash -= ex.sum() + cst.sum()
            trades[i] += ex
            tcost[i] += cst
            costs[i] += cst.sum()
            forced_exits += int(ended.sum())
        # 4) holding costs (borrow, cash interest)
        hc = cost_model.holding_cost(pos, cash, ppy)
        cash -= hc
        costs[i] += hc
        nav[i] = cash + pos.sum()
        held_w[i] = pos / nav[i] if nav[i] > 0 else 0.0
        # 5) decision at the close of bar i (for execution at i+1)
        prop = Wn[i]
        if nav[i] <= 0:
            prop = np.zeros(k)  # ruin: safe state
        if risk_engine is not None:
            lo = max(0, i - risk_lookback + 1)
            state = {"nav": nav[: i + 1], "held_weights": pd.Series(held_w[i], index=cols),
                     "asset_returns": pd.DataFrame(rets_np[lo:i + 1], columns=cols),
                     "adv_notional": pd.Series(adv[i], index=cols), "ppy": ppy}
            dec = risk_engine.review(close.index[i], pd.Series(prop, index=cols), state)
            app = dec.weights.reindex(cols).fillna(0.0).to_numpy()
            if dec.action != "APPROVE" or np.abs(prop).sum() > 0:
                risk_rows.append({"ts": close.index[i], "action": dec.action,
                                  "proposed_gross": float(np.abs(prop).sum()),
                                  "approved_gross": float(np.abs(app).sum()),
                                  "reasons": "; ".join(dec.reasons)})
        else:
            app = prop
        approved[i] = app
        pending = app

    idx = close.index
    nav_s = pd.Series(nav, index=idx, name="nav")
    ret = nav_s.pct_change().fillna(nav_s.iloc[0] / initial_capital - 1.0)
    mk = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    return BacktestResult(
        nav=nav_s, returns=ret, weights=mk(held_w), targets=mk(approved), proposed=W,
        trades=mk(trades), costs=pd.Series(costs, index=idx), turnover=pd.Series(turnover, index=idx),
        pnl=mk(pnl), trade_costs=mk(tcost),
        risk_log=pd.DataFrame(risk_rows, columns=["ts", "action", "proposed_gross",
                                                  "approved_gross", "reasons"]),
        asset_returns=mk(aret),
        meta={"initial_capital": initial_capital, "ppy": ppy, "execution": "next_open",
              "stale_marks": stale_marks, "partial_fills": partial_fills, "forced_exits": forced_exits,
              "blocked_trades_no_open": blocked_trades, "cost_multiplier": cost_model.multiplier,
              "risk_engine": type(risk_engine).__name__ if risk_engine else
              "NOT APPLIED (research-only; not a tradable result)"})


def round_trips(res: BacktestResult) -> pd.DataFrame:
    """Per-symbol round trips from held positions: entry/exit dates, bars held, P&L net of
    the symbol's transaction costs."""
    rows = []
    w = res.weights.to_numpy()
    pnl = res.pnl.to_numpy() - res.trade_costs.to_numpy()
    idx = res.weights.index
    for j, sym in enumerate(res.weights.columns):
        side, start = 0.0, None
        acc = 0.0
        for i in range(len(idx)):
            s = float(np.sign(round(w[i, j], 12)))
            acc += pnl[i, j]
            if side == 0 and s != 0:
                side, start, acc = s, i, pnl[i, j]
            elif side != 0 and s != side:
                rows.append({"symbol": sym, "side": side, "entry": idx[start], "exit": idx[i],
                             "bars": i - start, "pnl": acc})
                side, start, acc = s, (i if s != 0 else None), (pnl[i, j] if s != 0 else 0.0)
        if side != 0 and start is not None:
            rows.append({"symbol": sym, "side": side, "entry": idx[start], "exit": pd.NaT,
                         "bars": len(idx) - 1 - start, "pnl": acc})
    return pd.DataFrame(rows, columns=["symbol", "side", "entry", "exit", "bars", "pnl"])
