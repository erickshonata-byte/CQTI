"""Stress tests and scenario analysis on proposed weights. Losses are positive fractions of NAV.

Scenario shocks below are *hypothetical assumptions* (not historical data); historical
scenarios are computed from the trailing return window actually available."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Hypothetical one-day instantaneous shocks by asset class (assumptions, reviewable in code).
HYPOTHETICAL_SCENARIOS: dict[str, dict[str, float]] = {
    "equity_crash": {"equity": -0.20, "etf": -0.15, "index": -0.20, "crypto": -0.30},
    "crypto_crash": {"equity": -0.03, "etf": -0.02, "index": -0.03, "crypto": -0.50},
    "risk_off_moderate": {"equity": -0.08, "etf": -0.06, "index": -0.08, "crypto": -0.20},
}


def hypothetical_losses(weights: pd.Series, asset_class: dict[str, str],
                        scenarios: dict[str, dict[str, float]] | None = None,
                        overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Loss = -sum_i w_i * shock_i. `overrides` sets symbol-level shocks (e.g. TLT +5%)."""
    sc = scenarios or HYPOTHETICAL_SCENARIOS
    out = {}
    for name, shocks in sc.items():
        s = pd.Series({sym: shocks.get(asset_class.get(sym, ""), 0.0) for sym in weights.index})
        if overrides:
            s.update(pd.Series(overrides))
        out[name] = float(-(weights * s).sum())
    return out


def historical_worst_window(weights: pd.Series, asset_returns: pd.DataFrame,
                            horizon: int = 5) -> float:
    """Worst cumulative loss of the current weights over any `horizon`-day window of history."""
    held = weights[weights != 0].index
    if len(held) == 0:
        return 0.0
    r = asset_returns[held].dropna(how="any")
    if len(r) < horizon:
        return float("nan")
    cum = np.log1p(r).rolling(horizon).sum().dropna()
    port = (np.expm1(cum) * weights[held]).sum(axis=1)
    return float(max(-port.min(), 0.0))


def correlation_breakdown_vol(weights: pd.Series, asset_returns: pd.DataFrame, ppy: int) -> float:
    """Annualized vol if all pairwise correlations went to +1 with unchanged asset vols."""
    held = weights[weights != 0].index
    if len(held) == 0:
        return 0.0
    vol = asset_returns[held].std(ddof=1).to_numpy()
    w = weights[held].to_numpy()
    return float(abs(w @ vol) * np.sqrt(ppy))


def stress_report(weights: pd.Series, asset_returns: pd.DataFrame, asset_class: dict[str, str],
                  ppy: int) -> dict[str, float]:
    rep = {f"hyp_{k}": v for k, v in hypothetical_losses(weights, asset_class).items()}
    rep["hist_worst_5d"] = historical_worst_window(weights, asset_returns, 5)
    rep["corr_breakdown_vol_ann"] = correlation_breakdown_vol(weights, asset_returns, ppy)
    return rep
