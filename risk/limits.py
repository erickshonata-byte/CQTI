"""Risk limits. Only the human owner edits config/risk_limits.yaml (CLAUDE.md §8, §15).
If the file is absent or invalid, `load_limits` returns None and the risk engine VETOes
every non-empty proposal."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cqti.config import RISK_LIMITS_FILE, ConfigError, load_yaml


@dataclass(frozen=True)
class RiskLimits:
    max_gross: float                 # sum |w|
    max_net: float                   # |sum w|
    max_position_weight: float       # max |w_i|
    max_short_weight: float          # max |w_i| for w_i < 0 (0 => long-only)
    max_portfolio_vol_ann: float     # ex-ante, trailing covariance
    max_var95_1d: float              # historical, fraction of NAV
    max_es975_1d: float              # historical, fraction of NAV
    drawdown_resize_level: float     # e.g. 0.10 -> resize when NAV is 10% below peak
    drawdown_resize_factor: float    # e.g. 0.5
    drawdown_halt_level: float       # e.g. 0.20 -> VETO (safe state) below this
    max_avg_pairwise_corr: float     # among held assets
    corr_breach_scale: float         # gross scale applied on a correlation breach
    max_days_adv: float              # position notional / ADV notional
    stress_max_loss: float           # worst scenario loss, fraction of NAV
    min_history_bars: int            # trailing returns required to evaluate risk
    max_missing_frac: float          # tolerated missing returns in the risk window
    asset_class_max_gross: MappingProxyType = MappingProxyType({})
    veto_action: str = "flatten"     # "flatten" (safe state = cash) | "hold"

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (int, float)) and v < 0:
                raise ConfigError(f"risk limit {f.name} must be >= 0 (got {v})")
        if self.veto_action not in ("flatten", "hold"):
            raise ConfigError("veto_action must be 'flatten' or 'hold'")


def limits_from_dict(d: dict[str, Any]) -> RiskLimits:
    known = {f.name for f in fields(RiskLimits)}
    unknown = set(d) - known
    if unknown:
        raise ConfigError(f"unknown risk limit keys: {sorted(unknown)}")
    d = dict(d)
    d["asset_class_max_gross"] = MappingProxyType(dict(d.get("asset_class_max_gross") or {}))
    try:
        return RiskLimits(**d)
    except TypeError as e:
        raise ConfigError(f"incomplete risk limits: {e}") from e


def load_limits(path: str | Path | None = None) -> tuple[RiskLimits | None, str]:
    """Return (limits, message). Missing or invalid file -> (None, reason)."""
    p = Path(path) if path else RISK_LIMITS_FILE
    if not p.exists():
        return None, f"no risk limits configured ({p} not found)"
    try:
        return limits_from_dict(load_yaml(p).get("limits", {})), f"loaded {p}"
    except ConfigError as e:
        return None, f"invalid risk limits: {e}"
