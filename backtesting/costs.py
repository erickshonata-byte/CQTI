"""Transaction-cost model (CLAUDE.md §7). All parameters come from config `costs`.

Per-trade cost as a fraction of traded notional:
    (commission + half_spread + slippage) / 1e4  +  impact_k * sigma_daily * sqrt(participation)
participation = |trade notional| / trailing ADV notional (unknown ADV -> participation 1: conservative).
Holding costs per day: short notional * borrow_bps/1e4/ppy; cash earns/pays cash_rate/ppy.
`multiplier` scales every cost component (cost stress, e.g. 2x).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    fixed_bps: np.ndarray            # per symbol: commission + half-spread + slippage
    impact_k: float
    short_borrow_bps_annual: float
    cash_rate_annual: float
    multiplier: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict, asset_classes: list[str], multiplier: float = 1.0
                    ) -> "CostModel":
        c = cfg["costs"]
        fixed = np.array([c["commission_bps"][a] + c["half_spread_bps"][a] + c["slippage_bps"][a]
                          for a in asset_classes], dtype=float)
        return cls(fixed, float(c["impact_k"]), float(c["short_borrow_bps_annual"]),
                   float(c["cash_rate_annual"]), multiplier)

    @classmethod
    def zero(cls, n: int) -> "CostModel":
        return cls(np.zeros(n), 0.0, 0.0, 0.0, 0.0)

    def trade_cost(self, trade_notional: np.ndarray, adv_notional: np.ndarray,
                   sigma_daily: np.ndarray) -> np.ndarray:
        a = np.abs(trade_notional)
        part = np.where((adv_notional > 0) & np.isfinite(adv_notional), a / adv_notional, 1.0)
        sig = np.where(np.isfinite(sigma_daily), sigma_daily, 0.0)
        frac = self.fixed_bps / 1e4 + self.impact_k * sig * np.sqrt(part)
        return self.multiplier * a * frac

    def holding_cost(self, pos_notional: np.ndarray, cash: float, ppy: int) -> float:
        """Positive number = cost for the day (borrow minus cash interest)."""
        short = np.abs(np.minimum(pos_notional, 0.0)).sum()
        borrow = short * self.short_borrow_bps_annual / 1e4 / ppy
        interest = cash * self.cash_rate_annual / ppy
        return self.multiplier * borrow - interest


def trailing_adv_notional(close: pd.DataFrame, volume: pd.DataFrame | None, window: int
                          ) -> pd.DataFrame:
    """Trailing mean dollar volume known at the previous close (shifted by one bar)."""
    if volume is None:
        return pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    return (close * volume).rolling(window, min_periods=window).mean().shift(1)
