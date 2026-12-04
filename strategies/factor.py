"""Multi-factor cross-sectional equity strategy: momentum + low volatility (IMPLEMENTED)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.features import momentum
from cqti.research.signals import cross_sectional_rank

from .base import (COSTS_NOTE, MarketData, Param, Strategy, StrategySpec, common_params,
                   hold_between_rebalances)


class MomentumLowVolFactor(Strategy):
    spec = StrategySpec(
        name="factor_mom_lowvol",
        hypothesis=("Stocks combining strong 12-1 momentum and low trailing volatility earn "
                    "higher risk-adjusted returns than the equal-weight universe (momentum: "
                    "under-reaction; low-vol: leverage constraints / lottery preferences). "
                    "Prediction: OOS composite-score rank IC > 0 and long-only top bucket has "
                    "positive net alpha vs equal-weight universe (HAC). Falsified otherwise."),
        cfa_areas=("Equity Investments", "Portfolio Management", "Quantitative Methods"),
        required_data=("Daily adjusted closes for an equity universe of >= min_names stocks. "
                       "Current yfinance universes are survivorship-biased; results must say so."),
        entry_rules="At each rebalance hold the top `top_n` names by composite rank.",
        exit_rules="Names that drop out of the top `top_n` at a rebalance are sold.",
        position_sizing="Equal weight across held names, total = max_gross.",
        stop_loss="None (factor portfolios are re-ranked monthly).",
        take_profit="None.",
        costs_and_slippage=COSTS_NOTE,
        risk_constraints="max_weight per name, max_gross; risk engine binds on top.",
        no_trade_conditions=("Fewer than min_names stocks with complete factor data",
                             "Warm-up (< lookback bars)", "Missing close at decision bar"),
        parameters={
            "mom_lookback": Param(252, "12-month momentum formation."),
            "mom_skip": Param(21, "Skip-month for short-term reversal."),
            "vol_window": Param(252, "One-year volatility: the standard low-vol sort horizon."),
            "w_mom": Param(0.5, "Equal factor weights: no in-sample optimization of the blend."),
            "w_lowvol": Param(0.5, "Equal factor weights: no in-sample optimization of the blend."),
            "top_n": Param(3, "Concentrated enough to express the signal in small universes."),
            "min_names": Param(5, "Cross-sectional ranks need a minimal breadth."),
            "rebalance_every": Param(21, "Monthly rebalancing, a common factor convention."),
            **common_params(max_weight=0.4, max_gross=1.0, stop_loss=None, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        px = data.close
        r = px.pct_change(fill_method=None)
        mom = momentum(px, p["mom_lookback"], p["mom_skip"])
        vol = r.rolling(p["vol_window"]).std(ddof=1)
        both = mom.notna() & vol.notna()
        score = (p["w_mom"] * cross_sectional_rank(mom.where(both))
                 + p["w_lowvol"] * cross_sectional_rank((-vol).where(both)))
        rk = score.rank(axis=1, ascending=False, method="first")
        sel = (rk <= p["top_n"]).astype(float)
        ok = both.sum(axis=1) >= p["min_names"]
        w = sel.div(sel.sum(axis=1).replace(0, np.nan), axis=0) * p["max_gross"]
        w = w.mul(ok.astype(float), axis=0)
        return hold_between_rebalances(w.fillna(0.0), p["rebalance_every"])
