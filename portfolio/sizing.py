"""Position sizing. All outputs are target weights (fractions of NAV); they still go through the
risk engine. Inputs that cannot be estimated (NaN, zero variance) map to 0 = NO TRADE."""
from __future__ import annotations

import numpy as np
import pandas as pd


def inverse_volatility_weights(vol: pd.Series, gross: float = 1.0) -> pd.Series:
    """w_i proportional to 1/vol_i, scaled to `gross`. NaN/<=0 vol -> 0."""
    inv = (1.0 / vol.where(vol > 0)).fillna(0.0)
    s = inv.sum()
    return inv / s * gross if s > 0 else inv * 0.0


def volatility_target_scale(weights: pd.Series, cov_ann: pd.DataFrame, target_vol: float,
                            max_leverage: float) -> float:
    """Scalar k so that the portfolio's ex-ante annualized vol equals target_vol (capped)."""
    w = weights.reindex(cov_ann.index).fillna(0.0).to_numpy()
    var = float(w @ cov_ann.to_numpy() @ w)
    if var <= 0 or not np.isfinite(var):
        return 0.0
    return float(min(target_vol / np.sqrt(var), max_leverage / max(np.abs(w).sum(), 1e-12)))


def fixed_fractional_size(nav: float, risk_fraction: float, entry: float, stop: float) -> float:
    """Units such that hitting the stop loses `risk_fraction` of NAV (risk-per-trade sizing)."""
    dist = abs(entry - stop)
    if dist <= 0 or not np.isfinite(dist):
        return 0.0
    return nav * risk_fraction / dist


def fractional_kelly(mu_ann: float, sigma_ann: float, fraction: float = 0.25,
                     cap: float = 1.0) -> float:
    """f = fraction * mu/sigma^2 (continuous-time Kelly), capped. Full Kelly is not used: it is
    extremely sensitive to estimation error in mu."""
    if sigma_ann <= 0 or not np.isfinite(mu_ann) or not np.isfinite(sigma_ann):
        return 0.0
    return float(np.clip(fraction * mu_ann / sigma_ann ** 2, -cap, cap))


def apply_no_trade_band(target: pd.Series, current: pd.Series, band: float) -> pd.Series:
    """Keep the current weight where |target - current| <= band (cost-aware rebalancing)."""
    cur = current.reindex(target.index).fillna(0.0)
    return target.where((target - cur).abs() > band, cur)
