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

        # Steps 7-9 use one held-asset return matrix (complete rows only), computed once.
        # Same definitions as risk.measures / risk.stress, in NumPy for speed.
        hr = _HeldRisk(w, R, self.asset_class, ppy)

        # 7. vol / VaR / ES (all homogeneous of degree 1 in w)
        vol = hr.vol(w)
        if vol > L.max_portfolio_vol_ann:
            scale(L.max_portfolio_vol_ann / vol, f"ex-ante vol {vol:.1%} > {L.max_portfolio_vol_ann:.1%}")
        var, _ = hr.var_es(w)
        if np.isfinite(var) and var > L.max_var95_1d:
            scale(L.max_var95_1d / var, f"VaR95 {var:.2%} > {L.max_var95_1d:.2%}")
        _, es = hr.var_es(w)
        if np.isfinite(es) and es > L.max_es975_1d:
            scale(L.max_es975_1d / es, f"ES97.5 {es:.2%} > {L.max_es975_1d:.2%}")

        # 8. correlation crowding
        rho = hr.avg_corr
        if np.isfinite(rho) and rho > L.max_avg_pairwise_corr:
            scale(L.corr_breach_scale, f"avg pairwise corr {rho:.2f} > {L.max_avg_pairwise_corr:.2f}")

        # 9. stress
        worst = hr.stress_worst(w)
        if worst > L.stress_max_loss:
            scale(L.stress_max_loss / worst, f"stress loss {worst:.1%} > {L.stress_max_loss:.1%}")

        fvar, fes = hr.var_es(w)
        metrics = {"gross": float(w.abs().sum()), "net": float(w.sum()),
                   "vol_ann": hr.vol(w), "var95": fvar, "es975": fes, "drawdown": dd,
                   "stress_worst": hr.stress_worst(w)}
        if w.abs().sum() <= TOL:
            return RiskDecision("VETO", w * 0.0, reasons + ["VETO: nothing left after limits"],
                                metrics)
        changed = not np.allclose(w.to_numpy(), orig.to_numpy(), atol=1e-12)
        return RiskDecision("RESIZE" if changed else "APPROVE", w, reasons, metrics)


class _HeldRisk:
    """Pre-computed risk inputs for the assets held in a proposal (rows with any missing
    held-asset return are excluded, as in risk.measures)."""

    def __init__(self, w: pd.Series, R: pd.DataFrame, asset_class: dict[str, str], ppy: int,
                 horizon: int = 5) -> None:
        self.held = list(w.index[w.abs() > TOL])
        self.ppy = ppy
        X = R.reindex(columns=self.held).dropna(how="any").to_numpy(dtype=float)
        self.X = X
        k = len(self.held)
        self.cov = np.cov(X, rowvar=False, ddof=1).reshape(k, k) if len(X) > 1 else np.zeros((k, k))
        if k >= 2 and len(X) > 1:
            d = np.sqrt(np.diag(self.cov))
            c = self.cov / np.outer(d, d)
            self.avg_corr = float(np.nanmean(c[np.triu_indices(k, 1)]))
        else:
            self.avg_corr = float("nan")
        if len(X) >= horizon:
            cs = np.vstack([np.zeros((1, k)), np.cumsum(np.log1p(X), axis=0)])
            self.win = np.expm1(cs[horizon:] - cs[:-horizon])     # rolling horizon-day returns
        else:
            self.win = None
        self.shocks = np.array([[sc.get(asset_class.get(s, ""), 0.0) for s in self.held]
                                for sc in stress.HYPOTHETICAL_SCENARIOS.values()]).reshape(-1, k)

    def _v(self, w: pd.Series) -> np.ndarray:
        return w.reindex(self.held).to_numpy(dtype=float)

    def vol(self, w: pd.Series) -> float:
        v = self._v(w)
        return float(np.sqrt(max(v @ self.cov @ v, 0.0) * self.ppy)) if len(v) else 0.0

    def var_es(self, w: pd.Series) -> tuple[float, float]:
        if len(self.X) == 0 or not self.held:
            return float("nan"), float("nan")
        return measures.historical_var_es(pd.Series(self.X @ self._v(w)))

    def stress_worst(self, w: pd.Series) -> float:
        v = self._v(w)
        vals = list(-(self.shocks @ v)) if len(v) else [0.0]
        if self.win is not None and len(v):
            vals.append(max(-float((self.win @ v).min()), 0.0))
        vals = [x for x in vals if np.isfinite(x)]
        return float(max(vals)) if vals else 0.0
