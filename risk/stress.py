"""Stress tests and scenario analysis on proposed weights. Losses are positive fractions of NAV.

Scenario shocks below are *hypothetical assumptions* (not historical data); historical
scenarios are computed from the trailing return window actually available."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Hypothetical one-day instantaneous shocks by asset class (assumptions, reviewable in code).
# A fund listed in EXPOSURE takes the shock of what it holds; everything else takes its class shock.
# Treasuries and the dollar get no credit as hedges (0, not a gain), because that hedge has failed before.
HYPOTHETICAL_SCENARIOS: dict[str, dict[str, float]] = {
    "equity_crash": {"equity": -0.20, "etf": -0.15, "index": -0.20, "crypto": -0.30, "treasury": 0.0, "treasury_long": 0.0,
                     "credit_ig": -0.06, "credit_hy": -0.12, "gold": -0.05, "oil": -0.25, "dollar": 0.0},
    "crypto_crash": {"equity": -0.03, "etf": -0.02, "index": -0.03, "crypto": -0.50, "treasury": 0.0, "treasury_long": 0.0,
                     "credit_ig": 0.0, "credit_hy": -0.01, "gold": 0.0, "oil": -0.02, "dollar": 0.0},
    "risk_off_moderate": {"equity": -0.08, "etf": -0.06, "index": -0.08, "crypto": -0.20, "treasury": 0.0, "treasury_long": 0.0,
                          "credit_ig": -0.02, "credit_hy": -0.05, "gold": -0.02, "oil": -0.10, "dollar": 0.0},
    # Yields up by about one percentage point: fund losses are roughly duration times the move.
    "rate_shock": {"equity": -0.10, "etf": -0.10, "index": -0.10, "crypto": -0.20, "treasury": -0.07, "treasury_long": -0.16,
                   "credit_ig": -0.09, "credit_hy": -0.06, "gold": -0.08, "oil": -0.05, "dollar": 0.0},
}
EXPOSURE: dict[str, str] = {"IEF": "treasury", "TIP": "treasury", "TLT": "treasury_long", "LQD": "credit_ig", "HYG": "credit_hy",
                            "GLD": "gold", "USO": "oil", "UUP": "dollar"}


def shock(scenario: dict[str, float], symbol: str, asset_class: dict[str, str]) -> float:
    """The scenario's move for one symbol: by what it holds if known, otherwise by its class, else 0."""
    g = EXPOSURE.get(symbol)
    return scenario[g] if g in scenario else scenario.get(asset_class.get(symbol, ""), 0.0)


def hypothetical_losses(weights: pd.Series, asset_class: dict[str, str],
                        scenarios: dict[str, dict[str, float]] | None = None,
                        overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Loss = -sum_i w_i * shock_i. `overrides` sets symbol-level shocks (e.g. TLT +5%)."""
    sc = scenarios or HYPOTHETICAL_SCENARIOS
    out = {}
    for name, shocks in sc.items():
        s = pd.Series({sym: shock(shocks, sym, asset_class) for sym in weights.index})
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


def correlation_exposure(weights: pd.Series, asset_returns: pd.DataFrame, ppy: int) -> dict[str, object]:
    """How much of the risk is hidden by diversification. Volatilities are annualized; shares of risk add to 1.

    `vol_one`: volatility if every correlation went to 1. `adjusted_gross`: gross exposure times vol / vol_one,
    the size of a single position in one fully correlated asset that would carry the same risk."""
    held = weights[weights != 0].index
    if len(held) == 0:
        return {"gross": 0.0, "net": 0.0, "vol": 0.0, "vol_one": 0.0, "adjusted_gross": 0.0, "share": {}}
    w, r = weights[held], asset_returns[held].dropna()
    cov = r.cov() * ppy
    var = float(w @ cov @ w)
    one = float((w.abs() * np.sqrt(np.diag(cov))).sum())
    vol, gross = float(np.sqrt(max(var, 0.0))), float(w.abs().sum())
    return {"gross": gross, "net": float(w.sum()), "vol": vol, "vol_one": one, "adjusted_gross": gross * vol / one if one else 0.0,
            "share": (w * (cov @ w) / var).to_dict() if var > 0 else {}}


def stress_report(weights: pd.Series, asset_returns: pd.DataFrame, asset_class: dict[str, str],
                  ppy: int) -> dict[str, float]:
    rep = {f"hyp_{k}": v for k, v in hypothetical_losses(weights, asset_class).items()}
    rep["hist_worst_5d"] = historical_worst_window(weights, asset_returns, 5)
    rep["corr_breakdown_vol_ann"] = correlation_breakdown_vol(weights, asset_returns, ppy)
    return rep
