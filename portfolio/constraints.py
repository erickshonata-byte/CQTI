"""Portfolio constraints and benchmark-relative analytics. Constraints only ever reduce
exposure, so satisfying one cannot break another; freed weight goes to cash. These are
construction rules, not risk limits: the risk engine still reviews the result."""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_constraints(w: pd.Series, *, max_weight: float, groups: dict[str, str],
                      group_caps: dict[str, float], max_gross: float = 1.0) -> pd.Series:
    """Clip each |w| to max_weight, scale groups to their gross cap, then scale total gross.
    Non-finite weights become 0 (NO TRADE in that symbol)."""
    x = w.where(np.isfinite(w), 0.0).clip(-max_weight, max_weight)
    g = pd.Series({s: groups.get(s, "other") for s in x.index})
    gross = x.abs().groupby(g).sum()
    k = pd.Series({n: min(1.0, group_caps.get(n, np.inf) / v) if v > 0 else 1.0
                   for n, v in gross.items()})
    x = x * g.map(k)
    t = x.abs().sum()
    return x * min(1.0, max_gross / t) if t > 0 else x


def benchmark_relative(w: pd.Series, wb: pd.Series, cov: pd.DataFrame, ppy: int
                       ) -> dict[str, float]:
    """Ex-ante active risk of weights `w` against benchmark `wb` (per-period covariance)."""
    S = cov.to_numpy()
    p, b = (x.reindex(cov.index).fillna(0.0).to_numpy() for x in (w, wb))
    vb = float(b @ S @ b)
    return {"active_share": float(np.abs(p - b).sum() / 2),
            "tracking_error_ann": float(np.sqrt(max((p - b) @ S @ (p - b), 0.0) * ppy)),
            "beta_to_benchmark": float(p @ S @ b / vb) if vb > 0 else float("nan")}


def concentration(w: pd.Series, cov: pd.DataFrame) -> dict[str, float]:
    """Effective number of positions (1/HHI) and diversification ratio (weighted average
    volatility / portfolio volatility). NaN for an empty portfolio."""
    x = w.reindex(cov.index).fillna(0.0)
    g = x.abs().sum()
    if g <= 0:
        return {"effective_n": float("nan"), "diversification_ratio": float("nan")}
    v = float(np.sqrt(x @ cov @ x))
    return {"effective_n": float(1 / ((x.abs() / g) ** 2).sum()),
            "diversification_ratio": float(x.abs() @ np.sqrt(np.diag(cov)) / v)
            if v > 0 else float("nan")}
