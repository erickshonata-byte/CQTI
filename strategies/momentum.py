"""Time-series and cross-sectional momentum (status: IMPLEMENTED, not backtested)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.features import momentum
from cqti.research.signals import cross_sectional_rank

from .base import (COSTS_NOTE, MarketData, Param, Strategy, StrategySpec, common_params,
                   hold_between_rebalances, periods_per_year, vol_scale)


class TimeSeriesMomentum(Strategy):
    spec = StrategySpec(
        name="ts_momentum",
        hypothesis=("Assets whose own trailing 12-month return (skipping the last month) is "
                    "positive tend to keep rising over the next month, and vice versa, because "
                    "of slow information diffusion, under-reaction and hedging-demand flows; "
                    "prediction: sign(12-1 return) has positive predictive correlation with "
                    "next-month return net of costs. Falsified if OOS net Sharpe <= 0 or the "
                    "HAC t-stat of the predictive slope < 2."),
        cfa_areas=("Quantitative Methods", "Equity Investments", "Alternative Investments",
                   "Portfolio Management"),
        required_data="Daily adjusted closes for each asset; >= lookback+vol_window bars.",
        entry_rules=("At each rebalance, long if 12-1 momentum t-stat > entry_t, short if < "
                     "-entry_t (shorts only if allow_short)."),
        exit_rules="Position goes to 0 when |momentum t-stat| <= entry_t at a rebalance.",
        position_sizing=("Per-asset weight = sign * min(target_vol / trailing vol, max_leverage) "
                         "/ number of assets (equal risk budget)."),
        stop_loss="Optional price stop from entry close (default none: trend payoffs are convex).",
        take_profit="None by default.",
        costs_and_slippage=COSTS_NOTE,
        risk_constraints="max_weight per asset, max_gross; risk engine limits bind on top.",
        no_trade_conditions=("Fewer than lookback+vol_window bars of history",
                             "Missing close at decision bar",
                             "|momentum t-stat| <= entry_t (weak trend evidence)",
                             "Short signal while allow_short is False"),
        parameters={
            "lookback": Param(252, "12 months: standard horizon in the time-series momentum "
                              "literature (Moskowitz, Ooi & Pedersen 2012)."),
            "skip": Param(21, "Skip the most recent month to avoid the short-term reversal "
                          "effect (Jegadeesh 1990)."),
            "vol_window": Param(60, "~3 months: responsive enough for vol targeting while "
                                "keeping estimation noise moderate."),
            "target_vol": Param(0.10, "10% annualized per-asset risk budget, a conventional "
                                "level that keeps assets comparable in risk terms."),
            "max_leverage": Param(1.0, "No leverage per asset: research default is unlevered."),
            "entry_t": Param(1.0, "Momentum must exceed one standard error of the 12-1 return "
                             "(t > 1); under a driftless random walk this leaves the long-only "
                             "book in NO TRADE ~84% of the time, filtering noise-driven costs."),
            "rebalance_every": Param(21, "Monthly rebalance matches the monthly prediction "
                                     "horizon and limits turnover."),
            "allow_short": Param(False, "Long-only by default: borrow costs and availability "
                                 "for shorts are not measured in the current data."),
            **common_params(max_weight=0.25, max_gross=1.0, stop_loss=None, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        px = data.close
        r = px.pct_change(fill_method=None)
        mom = momentum(px, p["lookback"], p["skip"])
        horizon = p["lookback"] - p["skip"]
        sd = r.rolling(p["vol_window"]).std(ddof=1) * np.sqrt(horizon)
        tstat = mom / sd
        sig = np.sign(tstat).where(tstat.abs() > p["entry_t"], 0.0)
        if not p["allow_short"]:
            sig = sig.clip(lower=0.0)
        scale = vol_scale(r, p["vol_window"], p["target_vol"], periods_per_year(px.index),
                          p["max_leverage"])
        n = px.notna().sum(axis=1).replace(0, np.nan)
        w = (sig * scale).div(n, axis=0)
        return hold_between_rebalances(w.fillna(0.0), p["rebalance_every"])


class CrossSectionalMomentum(Strategy):
    spec = StrategySpec(
        name="xs_momentum",
        hypothesis=("Within a universe, assets with the highest 12-1 month returns outperform "
                    "those with the lowest over the next month (Jegadeesh & Titman 1993). "
                    "Prediction: positive rank IC and positive net top-minus-bottom spread OOS. "
                    "Falsified if the OOS mean IC is not significantly > 0 (HAC) or net spread <= 0."),
        cfa_areas=("Equity Investments", "Quantitative Methods", "Portfolio Management"),
        required_data=("Daily adjusted closes for a universe of >= min_names assets; note "
                       "survivorship bias with current-constituent universes."),
        entry_rules="At each rebalance, long the top `top_frac` by 12-1 momentum rank.",
        exit_rules="Names leaving the top bucket at a rebalance are sold.",
        position_sizing="Equal weight across selected names, gross scaled to max_gross.",
        stop_loss="None by default (cross-sectional ranks are re-evaluated monthly).",
        take_profit="None.",
        costs_and_slippage=COSTS_NOTE,
        risk_constraints="max_weight per name, max_gross; risk engine binds on top.",
        no_trade_conditions=("Fewer than min_names assets with valid momentum at the rebalance",
                             "Warm-up period (< lookback bars)", "Missing close at decision bar"),
        parameters={
            "lookback": Param(252, "12-month formation period (Jegadeesh & Titman 1993)."),
            "skip": Param(21, "Skip-month avoids the 1-month reversal effect."),
            "top_frac": Param(0.3, "Top 30%: wide enough for diversification in small universes."),
            "min_names": Param(5, "Ranking fewer than 5 names is not a meaningful cross-section."),
            "rebalance_every": Param(21, "Monthly, matching formation/holding conventions."),
            **common_params(max_weight=0.35, max_gross=1.0, stop_loss=None, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        mom = momentum(data.close, p["lookback"], p["skip"])
        rk = cross_sectional_rank(mom)
        valid = mom.notna().sum(axis=1)
        thr = 1 - 2 * p["top_frac"]
        sel = (rk >= thr).astype(float).where(rk.notna(), 0.0)
        cnt = sel.sum(axis=1).replace(0, np.nan)
        w = sel.div(cnt, axis=0) * p["max_gross"]
        w = w.mul((valid >= p["min_names"]).astype(float), axis=0)
        return hold_between_rebalances(w.fillna(0.0), p["rebalance_every"])
