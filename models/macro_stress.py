"""Macro stress tests: how far each asset usually moves with stocks, yields, credit, oil, the dollar and crypto.

`betas` regresses weekly returns on weekly driver moves. A scenario multiplies those sensitivities by ASSUMED driver moves.
Sensitivities come from ordinary weeks, so a real crisis can be worse. Episodes are observed returns, with no model."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DRIVERS = ("stocks", "yield", "credit", "oil", "dollar", "crypto")


def weekly(close: pd.DataFrame) -> pd.DataFrame:
    return close.ffill(limit=4).resample("W-FRI").last()


def driver_moves(close: pd.DataFrame, yield10: pd.Series | None, spread: pd.Series | None) -> pd.DataFrame:
    """Weekly moves: percent for prices, basis points for the 10-year yield and the credit spread. A missing driver stays empty."""
    w = weekly(close)
    bp = lambda s: 100 * s.resample("W-FRI").last().diff()  # noqa: E731
    out = {"stocks": w["^GSPC"], "oil": w["USO"], "dollar": w["UUP"], "crypto": w["BTC-USD"]}
    d = pd.DataFrame({k: 100 * v.pct_change(fill_method=None) for k, v in out.items()})
    d["yield"] = bp(yield10) if yield10 is not None else np.nan
    d["credit"] = bp(spread) if spread is not None else np.nan
    return d[list(DRIVERS)]


def betas(y: pd.Series, D: pd.DataFrame, use: tuple[str, ...]) -> dict[str, Any]:
    """Least squares with Newey-West errors (4 lags). y in percent."""
    import statsmodels.api as sm
    d = pd.concat([y.rename("y"), D[list(use)]], axis=1).dropna()
    if len(d) < 60:
        return {}
    m = sm.OLS(d["y"], sm.add_constant(d[list(use)])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return {"n": len(d), "r2": float(m.rsquared), "b": {k: float(m.params[k]) for k in use}, "t": {k: float(m.tvalues[k]) for k in use}, "cov": m.cov_params().loc[list(use), list(use)],
            "resid": float(m.resid.std(ddof=len(use) + 1))}


def impact(fit: dict[str, Any], shocks: dict[str, float]) -> dict[str, float]:
    """Estimated move in percent, with the standard error that comes from the sensitivities alone. Unnamed drivers stay still."""
    x = np.array([shocks.get(k, 0.0) for k in fit["b"]])
    return {"move": float(x @ np.array(list(fit["b"].values()))), "se": float(np.sqrt(x @ fit["cov"].to_numpy() @ x))}


def episode(close: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Observed percent change from the close on or before `start` to the close on or before `end`."""
    a, b = (close.ffill(limit=5).loc[:d].iloc[-1] for d in (start, end))
    return 100 * (b / a - 1)


def stressed_stats(ret: pd.DataFrame, stocks: pd.Series, q: float = .1) -> dict[str, float]:
    """Average pairwise correlation and volatility in the worst tenth of stock weeks, against all other weeks."""
    d = ret.dropna()
    bad = stocks.reindex(d.index) <= stocks.reindex(d.index).quantile(q)
    avg = lambda x: float(x.corr().to_numpy()[np.triu_indices(x.shape[1], 1)].mean())  # noqa: E731
    return {"corr_bad": avg(d[bad]), "corr_other": avg(d[~bad]), "vol_bad": float(d[bad].std().mean()), "vol_other": float(d[~bad].std().mean()), "weeks": int(bad.sum())}
