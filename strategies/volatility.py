"""Volatility-managed exposure (IMPLEMENTED)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.returns import ewma_volatility

from .base import COSTS_NOTE, MarketData, Param, Strategy, StrategySpec, common_params


class VolatilityManaged(Strategy):
    spec = StrategySpec(
        name="vol_managed",
        hypothesis=("Volatility clusters but expected returns do not rise proportionally with "
                    "volatility, so scaling exposure by the inverse of forecast variance/vol "
                    "improves the Sharpe ratio relative to constant exposure (Moreira & Muir "
                    "2017). Prediction: OOS net Sharpe of the managed position exceeds that of "
                    "buy-and-hold; alpha in a regression on buy-and-hold is > 0 (HAC). Falsified "
                    "if the Sharpe difference CI includes 0 after 2x cost stress."),
        cfa_areas=("Quantitative Methods", "Portfolio Management", "Derivatives"),
        required_data="Daily adjusted closes of the managed asset(s); >= warm-up bars.",
        entry_rules=("Exposure = min(target_vol / EWMA vol forecast, max_leverage); exposure is "
                     "set to 0 when trailing return over trend_window is below crash_filter."),
        exit_rules="Exposure re-set each rebalance; 0 when forecast unavailable or filter fails.",
        position_sizing="Inverse-vol scaling, divided equally across assets.",
        stop_loss="Optional fixed stop via stop_loss (default none; scaling already de-risks).",
        take_profit="None.",
        costs_and_slippage=COSTS_NOTE + " Exposure changes only when it moves by > band.",
        risk_constraints="max_leverage per asset, max_gross; risk engine binds on top.",
        no_trade_conditions=("EWMA vol forecast unavailable (warm-up)", "Missing close",
                             "Trailing trend_window return < crash_filter (momentum-crash guard)",
                             "Exposure change smaller than `band` (hold, no trade)"),
        parameters={
            "lam": Param(0.94, "RiskMetrics daily decay (half-life ~11 days)."),
            "target_vol": Param(0.12, "12%: roughly long-run equity-index vol scaled down, so "
                                "average exposure is near but below 1."),
            "max_leverage": Param(1.0, "No leverage in research default."),
            "trend_window": Param(126, "6-month trailing return for the crash filter."),
            "crash_filter": Param(-0.20, "Exit when the asset is down >20% over 6 months: deep "
                                  "drawdowns are where vol-scaling alone reacts too slowly."),
            "band": Param(0.10, "No-trade band: skip exposure changes < 10 points to save costs."),
            **common_params(max_weight=1.0, max_gross=1.0, stop_loss=None, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        px = data.close
        r = px.pct_change(fill_method=None)
        vol = ewma_volatility(r, p["lam"], 252, min_periods=60)
        expo = (p["target_vol"] / vol.where(vol > 0)).clip(upper=p["max_leverage"])
        trend = px / px.shift(p["trend_window"]) - 1.0
        expo = expo.where(trend >= p["crash_filter"], 0.0).where(trend.notna())
        n = px.notna().sum(axis=1).replace(0, np.nan)
        target = expo.div(n, axis=0).fillna(0.0).to_numpy()
        out = np.zeros_like(target)
        for t in range(len(target)):
            prev = out[t - 1] if t else np.zeros(target.shape[1])
            move = np.abs(target[t] - prev) > p["band"] / max(target.shape[1], 1)
            out[t] = np.where(move | (target[t] == 0), target[t], prev)
        return pd.DataFrame(out, index=px.index, columns=px.columns)
