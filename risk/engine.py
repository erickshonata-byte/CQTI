"""Risk engine with veto authority (CLAUDE.md §8).

review(ts, proposed, state) -> RiskDecision(action, weights, reasons, metrics)
  APPROVE : proposal within all limits, unchanged
  RESIZE  : proposal scaled/clipped to fit limits
  VETO    : safe state (flat by default; `veto_action: hold` keeps current weights)

Order of checks (each logged):
 0. no limits configured                       -> VETO
 1. empty proposal (NO TRADE)                  -> APPROVE (always allowed)
 2. insufficient / missing risk data           -> VETO
 3. drawdown >= halt level                     -> VETO
 4. per-position, short, liquidity (ADV) caps  -> clip
 5. gross / net / asset-class gross            -> scale
 6. drawdown >= resize level                   -> scale
 7. ex-ante vol, VaR95, ES97.5                 -> scale (homogeneous of degree 1)
 8. correlation crowding                       -> scale
 9. stress losses (hypothetical + historical)  -> scale
Any exception inside the engine -> VETO (fail closed).
The engine never increases a proposal; strategies cannot change its limits (frozen dataclass).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cqti.logging_utils import get_logger

from . import measures, stress
from .limits import RiskLimits

log = get_logger(__name__)
TOL = 1e-9


@dataclass
class RiskDecision:
    action: str
    weights: pd.Series
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def _worst(rep: dict[str, float]) -> float:
    vals = [v for k, v in rep.items() if k.startswith(("hyp_", "hist_")) and np.isfinite(v)]
    return float(max(vals)) if vals else 0.0


class RiskEngine:
    def __init__(self, limits: RiskLimits | None, asset_class: dict[str, str],
                 limits_message: str = "") -> None:
        self._limits = limits
        self.asset_class = dict(asset_class)
        self.limits_message = limits_message
        self.decisions: list[dict[str, Any]] = []

    @property
    def limits(self) -> RiskLimits | None:
        return self._limits

    def review(self, ts, proposed: pd.Series, state: dict[str, Any]) -> RiskDecision:
        try:
            dec = self._review(proposed.astype(float).fillna(0.0), state)
        except Exception as e:  # fail closed
            log.exception("risk engine error -> VETO")
            dec = self._veto(proposed, state, [f"VETO: risk engine error: {e!r}"])
        self.decisions.append({"ts": ts, "action": dec.action, "reasons": list(dec.reasons),
                               **dec.metrics})
        return dec

    def _veto(self, proposed: pd.Series, state: dict[str, Any], reasons: list[str]) -> RiskDecision:
        L = self._limits
        if L is not None and L.veto_action == "hold" and "held_weights" in state:
            w = state["held_weights"].reindex(proposed.index).fillna(0.0)
        else:
            w = pd.Series(0.0, index=proposed.index)
        return RiskDecision("VETO", w, reasons)

    def _review(self, w: pd.Series, state: dict[str, Any]) -> RiskDecision:
        L = self._limits
        if L is None:
            return self._veto(w, state,
                              [f"VETO: {self.limits_message or 'no risk limits configured'}"])
        if w.abs().sum() <= TOL:
            return RiskDecision("APPROVE", w * 0.0, ["NO TRADE proposal"])
        orig = w.copy()
        reasons: list[str] = []
        ppy = int(state.get("ppy", 252))
        R: pd.DataFrame = state.get("asset_returns", pd.DataFrame())
        held = w[w.abs() > TOL].index

        # 2. data sufficiency
        if len(R) < L.min_history_bars:
            return self._veto(w, state, [f"VETO: risk window {len(R)} < {L.min_history_bars} bars"])
        miss = float(R.reindex(columns=held).isna().mean().max())
        if miss > L.max_missing_frac:
            return self._veto(w, state,
                              [f"VETO: missing returns {miss:.1%} > {L.max_missing_frac:.1%}"])

        # 3. drawdown halt
        dd = measures.current_drawdown(np.asarray(state.get("nav", [])))
        if -dd >= L.drawdown_halt_level:
            return self._veto(w, state, [f"VETO: drawdown {dd:.1%} beyond halt "
                                         f"{-L.drawdown_halt_level:.1%}"])

        # 4. position, short and liquidity caps
        if (w.abs() > L.max_position_weight + TOL).any():
            reasons.append(f"position cap {L.max_position_weight:.0%}")
            w = w.clip(-L.max_position_weight, L.max_position_weight)
        if (w < -L.max_short_weight - TOL).any():
            reasons.append(f"short cap {L.max_short_weight:.0%}")
            w = w.clip(lower=-L.max_short_weight)
        adv = state.get("adv_notional")
        nav_arr = np.asarray(state.get("nav", []), dtype=float)
        nav_now = float(nav_arr[-1]) if len(nav_arr) else float("nan")
        if adv is not None and np.isfinite(nav_now) and nav_now > 0:
            cap = L.max_days_adv * adv.reindex(w.index) / nav_now
            over = cap.notna() & (w.abs() > cap + TOL)
            if over.any():
                reasons.append(f"liquidity cap {L.max_days_adv} x ADV on {list(w.index[over])}")
                w = w.where(~over, np.sign(w) * cap)

        def scale(k: float, why: str) -> None:
            nonlocal w
            if k < 1.0 - TOL:
                w = w * max(k, 0.0)
                reasons.append(f"{why} (x{k:.3f})")

        # 5. exposure
        g = w.abs().sum()
        if g > L.max_gross:
            scale(L.max_gross / g, f"gross {g:.2f} > {L.max_gross}")
        nt = abs(w.sum())
        if nt > L.max_net:
            scale(L.max_net / nt, f"net {nt:.2f} > {L.max_net}")
        for cls, lim in L.asset_class_max_gross.items():
            cg = w[[s for s in w.index if self.asset_class.get(s) == cls]].abs().sum()
            if cg > lim:
                scale(lim / cg, f"{cls} gross {cg:.2f} > {lim}")

        # 6. drawdown resize
        if -dd >= L.drawdown_resize_level:
            scale(L.drawdown_resize_factor,
                  f"drawdown {dd:.1%} beyond {-L.drawdown_resize_level:.1%}")

        # 7. vol / VaR / ES (all homogeneous of degree 1 in w)
        vol = measures.portfolio_vol_ann(w, R, ppy)
        if vol > L.max_portfolio_vol_ann:
            scale(L.max_portfolio_vol_ann / vol, f"ex-ante vol {vol:.1%} > {L.max_portfolio_vol_ann:.1%}")
        var, _ = measures.historical_var_es(measures.portfolio_returns(w, R))
        if np.isfinite(var) and var > L.max_var95_1d:
            scale(L.max_var95_1d / var, f"VaR95 {var:.2%} > {L.max_var95_1d:.2%}")
        _, es = measures.historical_var_es(measures.portfolio_returns(w, R))
        if np.isfinite(es) and es > L.max_es975_1d:
            scale(L.max_es975_1d / es, f"ES97.5 {es:.2%} > {L.max_es975_1d:.2%}")

        # 8. correlation crowding
        rho = measures.avg_pairwise_corr(w, R)
        if np.isfinite(rho) and rho > L.max_avg_pairwise_corr:
            scale(L.corr_breach_scale, f"avg pairwise corr {rho:.2f} > {L.max_avg_pairwise_corr:.2f}")

        # 9. stress
        worst = _worst(stress.stress_report(w, R, self.asset_class, ppy))
        if worst > L.stress_max_loss:
            scale(L.stress_max_loss / worst, f"stress loss {worst:.1%} > {L.stress_max_loss:.1%}")

        fvar, fes = measures.historical_var_es(measures.portfolio_returns(w, R))
        metrics = {"gross": float(w.abs().sum()), "net": float(w.sum()),
                   "vol_ann": measures.portfolio_vol_ann(w, R, ppy), "var95": fvar,
                   "es975": fes, "drawdown": dd,
                   "stress_worst": _worst(stress.stress_report(w, R, self.asset_class, ppy))}
        if w.abs().sum() <= TOL:
            return RiskDecision("VETO", w * 0.0, reasons + ["VETO: nothing left after limits"],
                                metrics)
        changed = not np.allclose(w.to_numpy(), orig.to_numpy(), atol=1e-12)
        return RiskDecision("RESIZE" if changed else "APPROVE", w, reasons, metrics)
