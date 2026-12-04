"""Cointegration pairs trading with rolling, look-ahead-free pair validation (IMPLEMENTED)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cqti.research.timeseries import engle_granger, half_life

from .base import COSTS_NOTE, MarketData, Param, Strategy, StrategySpec, common_params


class PairsTrading(Strategy):
    spec = StrategySpec(
        name="pairs_stat_arb",
        hypothesis=("Two economically linked assets (e.g. same sector / substitute exposures) "
                    "share a common stochastic trend, so their log-price spread is stationary; "
                    "deviations revert as arbitrageurs trade them back. Prediction: when the "
                    "trailing Engle-Granger test rejects no-cointegration and the spread z-score "
                    "exceeds entry_z, the spread reverts within ~2 half-lives, net of costs and "
                    "borrow. Falsified if OOS net P&L of signalled trades is not > 0 (bootstrap CI)."),
        cfa_areas=("Quantitative Methods", "Equity Investments", "Derivatives"),
        required_data="Daily adjusted closes for both legs; >= formation bars of overlap.",
        entry_rules=("Every `refit` bars re-estimate on the trailing `formation` window only: "
                     "EG p-value < max_pvalue and half-life within [1, max_half_life]. If valid, "
                     "enter short spread when z > entry_z, long spread when z < -entry_z."),
        exit_rules="Exit when |z| < exit_z, or |z| > stop_z (relationship break), or on invalidation.",
        position_sizing=("Spread unit: +1 y / -beta x in log-price terms, scaled so gross "
                         "exposure = gross_per_pair."),
        stop_loss="Spread stop at |z| > stop_z; positions also closed when the pair fails a refit test.",
        take_profit="Exit band |z| < exit_z.",
        costs_and_slippage=COSTS_NOTE + " Requires short borrow on one leg (config short_borrow_bps).",
        risk_constraints="max_weight per leg, max_gross; risk engine binds on top.",
        no_trade_conditions=("Fewer than `formation` overlapping bars",
                             "Trailing EG p-value >= max_pvalue (no cointegration evidence)",
                             "Half-life outside [1, max_half_life]", "Missing price on either leg",
                             "Hedge ratio <= 0 (not an economic substitute pair)"),
        parameters={
            "y": Param(None, "Dependent leg symbol; set per pair from an economic rationale."),
            "x": Param(None, "Independent leg symbol."),
            "formation": Param(252, "One year of daily data for a stable cointegration estimate."),
            "refit": Param(21, "Monthly re-validation balances adaptivity and estimation noise."),
            "max_pvalue": Param(0.05, "Conventional 5% test size; multiple-pair searches must "
                                "additionally control FDR at the research stage."),
            "max_half_life": Param(30, "Reversion slower than ~6 weeks ties up capital and "
                                   "raises the risk of regime change."),
            "entry_z": Param(2.0, "Two-sigma deviation of the spread."),
            "exit_z": Param(0.5, "Exit close to equilibrium to save costs."),
            "stop_z": Param(4.0, "A 4-sigma move suggests a structural break, not noise."),
            "gross_per_pair": Param(0.5, "Half of NAV gross per pair (two legs)."),
            **common_params(max_weight=0.5, max_gross=1.0, stop_loss=None, take_profit=None),
        })

    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        p = self.p
        ys, xs = p["y"], p["x"]
        if ys is None or xs is None:
            raise ValueError("pairs_stat_arb requires y and x parameters")
        px = data.close
        w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
        ly, lx = np.log(px[ys]), np.log(px[xs])
        n = len(px)
        valid, beta, alpha, mu, sd = False, np.nan, np.nan, np.nan, np.nan
        pos = 0
        for t in range(p["formation"], n):
            if (t - p["formation"]) % p["refit"] == 0:
                win = pd.concat([ly.iloc[t - p["formation"] + 1:t + 1],
                                 lx.iloc[t - p["formation"] + 1:t + 1]], axis=1).dropna()
                valid = False
                if len(win) >= int(0.9 * p["formation"]):
                    eg = engle_granger(win.iloc[:, 0], win.iloc[:, 1])
                    beta = eg["hedge_ratio"]
                    if eg["p_value"] < p["max_pvalue"] and beta > 0:
                        alpha = float((win.iloc[:, 0] - beta * win.iloc[:, 1]).mean())
                        spr = win.iloc[:, 0] - alpha - beta * win.iloc[:, 1]
                        hl = half_life(spr)
                        mu, sd = float(spr.mean()), float(spr.std(ddof=1))
                        valid = 1 <= hl <= p["max_half_life"] and sd > 0
                if not valid:
                    pos = 0
            if not valid or np.isnan(ly.iloc[t]) or np.isnan(lx.iloc[t]):
                pos = 0
                continue
            z = (ly.iloc[t] - alpha - beta * lx.iloc[t] - mu) / sd
            if pos != 0 and (abs(z) < p["exit_z"] or abs(z) > p["stop_z"]):
                pos = 0
            elif pos == 0 and p["entry_z"] < abs(z) <= p["stop_z"]:
                pos = -int(np.sign(z))
            if pos != 0:
                g = p["gross_per_pair"] / (1.0 + beta)
                w.iloc[t, w.columns.get_loc(ys)] = pos * g
                w.iloc[t, w.columns.get_loc(xs)] = -pos * beta * g
        return w
