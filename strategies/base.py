"""Strategy contract.

A strategy maps market data to *target weights* (fraction of portfolio NAV per symbol, signed)
decided with data available at the close of bar t. The backtester executes them at a later bar
(next open by default). The risk engine reviews every target portfolio before execution and may
resize or veto it; strategies cannot bypass it.

NO TRADE is encoded as weight 0 and is the default for every condition the strategy cannot
evaluate: warm-up, missing data at t, insufficient statistical evidence, or failed filters.
A missing close for a symbol at t yields target 0 for that symbol (exit / no entry).

Status of every strategy in this package: IMPLEMENTED (code + unit tests). None is BACKTESTED or
VALIDATED until a report in reports/ says so (CLAUDE.md §6).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class MarketData:
    """Wide (date x symbol) frames. `close` is dividend/split-adjusted (signals and P&L);
    open/high/low are adjusted with the same factor (adj_close / close)."""
    close: pd.DataFrame
    open: pd.DataFrame | None = None
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None

    @classmethod
    def from_long(cls, long: pd.DataFrame) -> "MarketData":
        def wide(col):
            w = long.pivot(index="ts", columns="symbol", values=col).sort_index()
            w.columns.name = None
            return w
        raw_close, adj = wide("close"), wide("adj_close")
        factor = adj / raw_close   # NaN where adj_close missing -> NaN prices -> NO TRADE
        return cls(close=adj, open=wide("open") * factor, high=wide("high") * factor,
                   low=wide("low") * factor, volume=wide("volume"))

    def subset(self, symbols: list[str]) -> "MarketData":
        f = lambda x: None if x is None else x.reindex(columns=symbols)
        return MarketData(f(self.close), f(self.open), f(self.high), f(self.low), f(self.volume))

    def trim(self) -> "MarketData":
        """Keep only rows on which at least one symbol has a close (drops rows that exist only
        because another instrument printed on a holiday). No values are filled."""
        keep = self.close.notna().any(axis=1)
        f = lambda x: None if x is None else x.loc[keep]
        return MarketData(f(self.close), f(self.open), f(self.high), f(self.low), f(self.volume))


@dataclass(frozen=True)
class Param:
    value: Any
    rationale: str


@dataclass(frozen=True)
class StrategySpec:
    name: str
    hypothesis: str
    cfa_areas: tuple[str, ...]
    required_data: str
    entry_rules: str
    exit_rules: str
    position_sizing: str
    stop_loss: str
    take_profit: str
    costs_and_slippage: str
    risk_constraints: str
    no_trade_conditions: tuple[str, ...]
    parameters: dict[str, Param] = field(default_factory=dict)
    status: str = "IMPLEMENTED"

    def missing_fields(self) -> list[str]:
        bad = [k for k, v in self.__dict__.items() if v in ("", (), None, {})]
        bad += [f"parameters.{k}.rationale" for k, p in self.parameters.items()
                if not p.rationale.strip()]
        return bad


COSTS_NOTE = ("Costs are applied by the backtester from config/cqti.yaml `costs` "
              "(commission + half-spread + slippage + impact_k*sqrt(participation), short "
              "borrow, financing) and stressed at 2x; results are reported gross and net.")


class Strategy(ABC):
    spec: StrategySpec

    def __init__(self, **overrides: Any) -> None:
        unknown = set(overrides) - set(self.spec.parameters)
        if unknown:
            raise ValueError(f"{self.spec.name}: unknown parameters {sorted(unknown)}")
        self.p = {k: v.value for k, v in self.spec.parameters.items()}
        self.p.update(overrides)

    @property
    def name(self) -> str:
        return self.spec.name

    @abstractmethod
    def raw_weights(self, data: MarketData) -> pd.DataFrame:
        """Unconstrained target weights decided at close t (NaN allowed = no decision)."""

    def target_weights(self, data: MarketData) -> pd.DataFrame:
        """Raw weights -> stops -> NO TRADE on missing data -> per-asset and gross caps."""
        w = self.raw_weights(data).reindex_like(data.close)
        w = w.where(data.close.notna(), 0.0).fillna(0.0)
        w = apply_stops(w, data.close, self.p.get("stop_loss"), self.p.get("take_profit"))
        cap = self.p.get("max_weight")
        if cap is not None:
            w = w.clip(lower=-cap, upper=cap)
        gmax = self.p.get("max_gross")
        if gmax is not None:
            g = w.abs().sum(axis=1)
            w = w.mul(np.minimum(1.0, gmax / g.where(g > 0, np.inf)), axis=0)
        return w.fillna(0.0)


# ---- shared helpers ---------------------------------------------------------------------

def periods_per_year(index: pd.Index) -> int:
    """Annualization factor implied by the bar calendar: 365 if the series has weekend bars
    (crypto trades every UTC day), else 252 (exchange trading days). The calendar type is known
    ex ante, so this uses no price information."""
    idx = pd.DatetimeIndex(index)
    return 365 if len(idx) and bool((idx.day_of_week >= 5).any()) else 252


def periods_per_year(index: pd.Index) -> int:
    """Annualization factor implied by the bar calendar: 365 if the series has weekend bars
    (crypto trades every UTC day), else 252 (exchange trading days). The calendar type is known
    ex ante, so this uses no price information."""
    idx = pd.DatetimeIndex(index)
    return 365 if len(idx) and bool((idx.day_of_week >= 5).any()) else 252


def vol_scale(r: pd.DataFrame, window: int, target_vol: float, ppy: int,
              max_leverage: float) -> pd.DataFrame:
    """Per-asset scale = target_vol / trailing annualized vol, capped. NaN during warm-up."""
    vol = r.rolling(window).std(ddof=1) * np.sqrt(ppy)
    return (target_vol / vol.where(vol > 0)).clip(upper=max_leverage)


def hold_between_rebalances(w: pd.DataFrame, every: int) -> pd.DataFrame:
    """Keep decisions only on every `every`-th bar and hold them in between (position holding,
    not data filling). Bars before the first rebalance are NO TRADE."""
    keep = np.zeros(len(w), dtype=bool)
    keep[::every] = True
    return w.where(pd.Series(keep, index=w.index), np.nan).ffill().fillna(0.0)


def apply_stops(w: pd.DataFrame, close: pd.DataFrame, stop_loss: float | None,
                take_profit: float | None) -> pd.DataFrame:
    """Path-dependent stop-loss / take-profit overlay on decided targets.

    Entry reference = close of the bar at which the position side was decided. When the signed
    return since entry breaches -stop_loss or +take_profit, the target goes to 0 and stays 0
    until the raw signal returns to 0 or flips side (no immediate re-entry)."""
    if not stop_loss and not take_profit:
        return w
    out = w.to_numpy(copy=True)
    px = close.reindex_like(w).to_numpy()
    for j in range(out.shape[1]):
        side, entry, locked = 0.0, np.nan, 0.0
        for t in range(out.shape[0]):
            s = float(np.sign(out[t, j]))
            if locked != 0.0:
                if s == locked:
                    out[t, j] = 0.0
                    continue
                locked = 0.0
            if s == 0.0:
                side, entry = 0.0, np.nan
                continue
            if s != side or np.isnan(entry):
                side, entry = s, px[t, j]
                continue
            if np.isnan(px[t, j]):
                continue
            ret = side * (px[t, j] / entry - 1.0)
            if (stop_loss and ret <= -stop_loss) or (take_profit and ret >= take_profit):
                out[t, j] = 0.0
                locked, side, entry = side, 0.0, np.nan
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def common_params(max_weight: float, max_gross: float, stop_loss: float | None,
                  take_profit: float | None) -> dict[str, Param]:
    return {
        "max_weight": Param(max_weight, "Single-name concentration cap inside the strategy; the "
                            "risk engine applies its own (binding) limits on top."),
        "max_gross": Param(max_gross, "Caps total gross exposure so a strategy never requests "
                           "leverage beyond its design; risk engine leverage limit still binds."),
        "stop_loss": Param(stop_loss, "Loss from entry close at which the position is cut, "
                           "bounding tail loss per position; None means no price stop."),
        "take_profit": Param(take_profit, "Gain from entry close at which profit is taken; None "
                             "lets winners run (appropriate for trend/momentum payoffs)."),
    }
