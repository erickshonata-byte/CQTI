"""Strategy registry: name -> class."""
from __future__ import annotations

from .base import Strategy
from .factor import MomentumLowVolFactor
from .mean_reversion import ZScoreMeanReversion
from .momentum import CrossSectionalMomentum, TimeSeriesMomentum
from .stat_arb import PairsTrading
from .trend import TrendFollowing
from .volatility import VolatilityManaged

STRATEGIES: dict[str, type[Strategy]] = {
    c.spec.name: c for c in (TimeSeriesMomentum, CrossSectionalMomentum, TrendFollowing,
                             ZScoreMeanReversion, PairsTrading, MomentumLowVolFactor,
                             VolatilityManaged)
}


def get_strategy(name: str, **params) -> Strategy:
    if name not in STRATEGIES:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(STRATEGIES)}")
    return STRATEGIES[name](**params)
