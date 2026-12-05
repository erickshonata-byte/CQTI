"""Short-horizon mean reversion with z-score bands and regime filters (IMPLEMENTED)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.features import sma_ratio, zscore
from cqti.research.regime import volatility_regime

from .base import (COSTS_NOTE, MarketData, Param, Strategy, StrategySpec, common_params,
                   periods_per_year)


class ZScoreMeanReversion(Strategy):
    spec = StrategySpec(
        name="mean_reversion",
        hypothesis=("Large short-term deviations of a liquid asset's price from its 20-day mean, "
                    "in the absence of a strong long-term trend, partially revert within days "
                    "because liquidity providers are compensated for absorbing temporary order "
                    "imbalances. Prediction: after |z| > entry_z, the next-5-day return has the "
                    "opposite sign to z on average, net of costs. Falsified if the OOS mean "
                    "post-signal return is not significantly of the predicted sign (HAC)."),
        cfa_areas=("Quantitative Methods", "Equity Investments"),
        required_data="Daily adjusted closes; >= max(trend_window, rank window) bars.",
        entry_rules=("Long when z < -entry_z, short when z > entry_z (shorts only if "
                     "allow_short), provided trend and volatility filters pass."),
        exit_rules="Exit when |z| < exit_z, or after max_hold bars (time stop).",
        position_sizing="Equal fraction `unit_weight` per active position.",
        stop_loss="Fixed stop_loss from entry close (reversion failed / regime change).",
        take_profit="Handled by the exit band (|z| < exit_z); optional fixed take_profit.",
        costs_and_slippage=COSTS_NOTE + " High-turnover strategy: cost stress is decisive.",
        risk_constraints="max_weight, max_gross; risk engine binds on top.",
        no_trade_conditions=("Warm-up", "Missing close at decision bar",
                             "Strong trend: |price/SMA(trend_window) - 1| > trend_cap",
                             "High-volatility regime at t-1 (trailing vol percentile >= 0.8 before the move)",
                             "|z| between exit_z and entry_z with no open position"),
        parameters={
            "window": Param(20, "20 days ~ one month: the horizon at which short-term reversal "
                            "is documented for liquid assets."),
            "entry_z": Param(2.0, "2 standard deviations: a deviation large enough to be unusual "
                             "under the trailing distribution while still occurring regularly."),
            "exit_z": Param(0.5, "Exit near the mean but before full convergence to save costs."),
            "max_hold": Param(10, "Time stop: reversion should occur within ~2 weeks; longer "
                              "holds indicate the hypothesis failed for this episode."),
            "trend_window": Param(200, "Long-term trend filter; fading strong trends is avoided."),
            "trend_cap": Param(0.10, "Skip when price is >10% away from its 200-day mean."),
            "unit_weight": Param(0.2, "20% NAV per position keeps the book diversified."),
            "allow_short": Param(False, "Long-only default; shorting costs not measured."),
            **common_params(max_weight=0.2, max_gross=1.0, stop_loss=0.08, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        px = data.close
        r = px.pct_change(fill_method=None)
        z = zscore(px, p["window"]).to_numpy()
        trend_ok = (sma_ratio(px, p["trend_window"]).abs() <= p["trend_cap"]).to_numpy()
        ppy = periods_per_year(px.index)   # 1-year percentile window in bars of this calendar
        regs = [volatility_regime(r[c], p["window"], ppy, ppy) for c in px.columns]
        # regime as of t-1: judge the environment *before* the move being faded
        vol_ok = (np.column_stack([(g.shift(1).notna() & (g.shift(1) != "high")).to_numpy()
                                   for g in regs])
                  if regs else np.zeros(px.shape, bool))
        pos = np.zeros(px.shape)
        age = np.zeros(px.shape[1])
        for t in range(1, len(px)):
            cur = pos[t - 1].copy()
            zt = z[t]
            held = cur != 0
            age = np.where(held, age + 1, 0)
            close_ = held & ((np.abs(zt) < p["exit_z"]) | (age >= p["max_hold"]) | np.isnan(zt))
            cur[close_] = 0
            age[close_] = 0
            can = (cur == 0) & trend_ok[t] & vol_ok[t] & ~np.isnan(zt)
            cur[can & (zt < -p["entry_z"])] = 1
            if p["allow_short"]:
                cur[can & (zt > p["entry_z"])] = -1
            pos[t] = cur
        return pd.DataFrame(pos * p["unit_weight"], index=px.index, columns=px.columns)
