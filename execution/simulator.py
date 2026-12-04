"""SIMULATED execution only (CLAUDE.md §1). There is no broker, exchange or network code here
and none may be added. Fill simulation for research lives in backtesting/engine.py (next-open
fills, cost model, ADV caps); this module exposes a paper-trading style helper that replays a
decision through the same cost model, for illustration and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtesting.costs import CostModel

LIVE_TRADING_ENABLED = False  # constant; there is intentionally no code path that changes it


def simulate_fills(current: pd.Series, target: pd.Series, nav: float, prices: pd.Series,
                   cost_model: CostModel, adv_notional: pd.Series, sigma: pd.Series
                   ) -> pd.DataFrame:
    """Simulated order list to move `current` -> `target` weights at `prices` (no real orders)."""
    cols = target.index
    trade = ((target - current.reindex(cols).fillna(0.0)) * nav).to_numpy()
    cost = cost_model.trade_cost(trade, adv_notional.reindex(cols).to_numpy(),
                                 sigma.reindex(cols).to_numpy())
    px = prices.reindex(cols).to_numpy()
    return pd.DataFrame({"notional": trade, "est_cost": cost,
                         "units": np.where(px > 0, trade / px, np.nan), "simulated": True},
                        index=cols)
