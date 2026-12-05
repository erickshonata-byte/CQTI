"""Trend following: moving-average filter confirmed by Donchian breakout (IMPLEMENTED)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.features import donchian_position

from .base import (COSTS_NOTE, MarketData, Param, Strategy, StrategySpec, common_params,
                   periods_per_year, vol_scale)


class TrendFollowing(Strategy):
    spec = StrategySpec(
        name="trend_following",
        hypothesis=("Prices of liquid assets exhibit persistent trends at multi-month horizons "
                    "(behavioral under-reaction, then herding; risk-premium flows). Prediction: "
                    "holding assets while fast MA > slow MA and exiting otherwise yields a higher "
                    "net Sharpe and smaller max drawdown than buy-and-hold OOS. Falsified if "
                    "OOS net Sharpe difference vs buy-and-hold is not > 0 with 90% bootstrap CI."),
        cfa_areas=("Quantitative Methods", "Alternative Investments", "Portfolio Management"),
        required_data="Daily adjusted closes; >= slow window + vol window bars.",
        entry_rules=("Enter long when fast SMA > slow SMA AND price breaks above the prior "
                     "`breakout` day high (Donchian position > 1)."),
        exit_rules=("Exit when fast SMA < slow SMA or price breaks below the prior `exit_window` "
                    "day low (trailing channel exit)."),
        position_sizing="target_vol / trailing vol per asset, capped, divided by asset count.",
        stop_loss="Channel exit acts as a trailing stop; optional fixed stop via stop_loss.",
        take_profit="None (lets trends run).",
        costs_and_slippage=COSTS_NOTE,
        risk_constraints="max_weight per asset, max_gross; risk engine binds on top.",
        no_trade_conditions=("Warm-up (< slow + vol window bars)", "Missing close at decision bar",
                             "Moving averages not aligned (fast <= slow) for new entries",
                             "Short signals when allow_short is False"),
        parameters={
            "fast": Param(50, "50-day SMA: common medium-term trend proxy."),
            "slow": Param(200, "200-day SMA: long-term trend filter widely studied (Faber 2007)."),
            "breakout": Param(55, "55-day Donchian entry, a classic channel length."),
            "exit_window": Param(20, "20-day low exit: faster than entry to protect gains."),
            "vol_window": Param(60, "~3-month vol estimate for sizing."),
            "target_vol": Param(0.10, "10% per-asset annualized risk budget."),
            "max_leverage": Param(1.0, "Unlevered per asset."),
            "allow_short": Param(False, "Long-only default; shorting costs not measured."),
            **common_params(max_weight=0.25, max_gross=1.0, stop_loss=None, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        px = data.close
        r = px.pct_change(fill_method=None)
        up = px.rolling(p["fast"]).mean() > px.rolling(p["slow"]).mean()
        warm = px.rolling(p["slow"]).mean().notna()
        entry_l = (donchian_position(px, p["breakout"]) > 1) & up
        exit_l = (~up) | (px < px.shift(1).rolling(p["exit_window"]).min())
        entry_s = (donchian_position(px, p["breakout"]) < -1) & ~up & warm
        exit_s = up | (px > px.shift(1).rolling(p["exit_window"]).max())
        pos = np.zeros(px.shape)
        el, xl, es, xs = (a.to_numpy() for a in (entry_l, exit_l, entry_s, exit_s))
        w_ok = warm.to_numpy()
        for t in range(1, len(px)):
            prev = pos[t - 1]
            cur = prev.copy()
            cur[(prev > 0) & xl[t]] = 0
            cur[(prev < 0) & xs[t]] = 0
            cur[(cur == 0) & el[t] & w_ok[t]] = 1
            if p["allow_short"]:
                cur[(cur == 0) & es[t]] = -1
            pos[t] = cur
        sig = pd.DataFrame(pos, index=px.index, columns=px.columns)
        scale = vol_scale(r, p["vol_window"], p["target_vol"], periods_per_year(px.index),
                          p["max_leverage"])
        n = px.notna().sum(axis=1).replace(0, np.nan)
        return (sig * scale).div(n, axis=0).fillna(0.0)
