"""Multi-strategy portfolio targets from trailing information only.

On the first bar of each month, capital is allocated across strategies using their standalone
net returns up to that close; the split is then held until the next month. Daily target =
sum(allocation x strategy weights), scaled down (never up) to the volatility target and passed
through the construction constraints. With too little history the target is cash (NO TRADE)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .constraints import apply_constraints
from .optimization import allocate_strategies
from .sizing import volatility_target_scale


def allocation_path(returns: pd.DataFrame, method: str, window: int, min_obs: int,
                    min_active_share: float = 0.25) -> pd.DataFrame:
    """Daily strategy allocations, re-estimated on the first bar of each month. 'equal' gives
    1/n to every strategy once `min_obs` bars exist."""
    idx = returns.index
    month = pd.Series(idx.year * 12 + idx.month, index=idx)
    out = pd.DataFrame(np.nan, index=idx, columns=returns.columns)
    out.iloc[0] = 0.0
    for t in idx[(month != month.shift(1)).to_numpy()]:
        h = returns.loc[:t].tail(window)
        if len(h) < min_obs:
            out.loc[t] = 0.0
        elif method == "equal":
            out.loc[t] = 1.0 / returns.shape[1]
        else:
            out.loc[t] = allocate_strategies(h, method, min_obs, min_active_share).weights
    return out.ffill()


def combined_targets(strategy_weights: dict[str, pd.DataFrame], alloc: pd.DataFrame,
                     close: pd.DataFrame, pcfg: dict[str, Any], groups: dict[str, str], ppy: int
                     ) -> pd.DataFrame:
    """Constrained, volatility-targeted symbol weights decided at each close."""
    cols = list(close.columns)
    raw = sum(w.reindex(index=close.index, columns=cols).fillna(0.0).mul(alloc[s], axis=0)
              for s, w in strategy_weights.items())
    rets = close.pct_change(fill_method=None)
    win, out = int(pcfg["cov_window"]), pd.DataFrame(0.0, index=close.index, columns=cols)
    for i in np.flatnonzero(raw.abs().sum(axis=1).to_numpy() > 0):
        w = raw.iloc[i]
        held = w.index[w != 0]
        h = rets[held].iloc[max(0, i - win + 1): i + 1].dropna()
        if len(h) < win // 2:
            continue                                         # risk not estimable: NO TRADE
        k = volatility_target_scale(w[held], h.cov() * ppy, pcfg["target_vol"],
                                    float(w.abs().sum()))    # cap = own gross: never scales up
        out.iloc[i] = apply_constraints(w * min(k, 1.0), max_weight=pcfg["max_weight"],
                                        groups=groups, group_caps=pcfg["group_caps"],
                                        max_gross=pcfg["max_gross"]).to_numpy()
    return out
