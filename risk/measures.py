"""Risk measures on proposed weights using trailing asset returns (per-period, simple)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st


def portfolio_returns(weights: pd.Series, asset_returns: pd.DataFrame) -> pd.Series:
    """Hypothetical returns of *current* weights over the trailing window (missing -> 0 contribution
    is NOT assumed: rows with any missing held-asset return are dropped)."""
    held = weights[weights != 0].index
    if len(held) == 0:
        return pd.Series(0.0, index=asset_returns.index)
    r = asset_returns[held].dropna(how="any")
    return r @ weights[held]


def historical_var_es(pr: pd.Series, var_level: float = 0.95, es_level: float = 0.975
                      ) -> tuple[float, float]:
    x = pr.dropna().to_numpy()
    if len(x) == 0:
        return float("nan"), float("nan")
    var = -np.quantile(x, 1 - var_level)
    q = np.quantile(x, 1 - es_level)
    es = -x[x <= q].mean()
    return float(max(var, 0.0)), float(max(es, 0.0))


def parametric_var(weights: pd.Series, cov: pd.DataFrame, level: float = 0.95) -> float:
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    return float(st.norm.ppf(level) * np.sqrt(max(w @ cov.to_numpy() @ w, 0.0)))


def portfolio_vol_ann(weights: pd.Series, asset_returns: pd.DataFrame, ppy: int) -> float:
    held = weights[weights != 0].index
    if len(held) == 0:
        return 0.0
    cov = asset_returns[held].dropna(how="any").cov()
    w = weights[held].to_numpy()
    return float(np.sqrt(max(w @ cov.to_numpy() @ w, 0.0) * ppy))


def avg_pairwise_corr(weights: pd.Series, asset_returns: pd.DataFrame) -> float:
    held = weights[weights != 0].index
    if len(held) < 2:
        return float("nan")
    c = asset_returns[held].dropna(how="any").corr().to_numpy()
    iu = np.triu_indices_from(c, k=1)
    return float(np.nanmean(c[iu]))


def current_drawdown(nav: np.ndarray) -> float:
    if len(nav) == 0:
        return 0.0
    peak = np.max(nav)
    return float(nav[-1] / peak - 1.0) if peak > 0 else -1.0


def exposure_report(weights: pd.Series, asset_class: dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame({"w": weights, "cls": [asset_class.get(s, "unknown") for s in weights.index]})
    g = df.groupby("cls")["w"]
    return pd.DataFrame({"gross": g.apply(lambda x: x.abs().sum()), "net": g.sum(),
                         "long": g.apply(lambda x: x[x > 0].sum()),
                         "short": g.apply(lambda x: x[x < 0].sum())})


def concentration_hhi(weights: pd.Series) -> float:
    g = weights.abs().sum()
    return float(((weights.abs() / g) ** 2).sum()) if g > 0 else 0.0
