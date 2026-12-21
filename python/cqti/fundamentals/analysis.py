"""Statement analysis. Every output is DERIVED from reported items; NaN inputs give NaN outputs.
Ratios are decimals. Balance-sheet averages use the opening and closing balance."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    """a/b, NaN where the denominator is zero or negative (ratio not meaningful)."""
    return a / b.where(b > 0)


def effective_tax_rate(f: pd.DataFrame) -> pd.Series:
    """tax / pretax income, NaN for loss years or rates outside [0, 1]."""
    t = _div(f["tax"], f["pretax_income"])
    return t.where((t >= 0) & (t <= 1))


def free_cash_flow(f: pd.DataFrame) -> pd.Series:
    """CFO + capex (capex is reported as a negative number)."""
    return f["cfo"] + f["capex"]


def ratios(f: pd.DataFrame) -> pd.DataFrame:
    """Profitability, DuPont, growth, leverage, liquidity and earnings quality by fiscal year."""
    o = pd.DataFrame(index=f.index)
    avg_ta = (f["total_assets"] + f["total_assets"].shift(1)) / 2
    o["gross_margin"] = _div(f["gross_profit"], f["revenue"])
    o["operating_margin"] = _div(f["operating_income"], f["revenue"])
    o["net_margin"] = _div(f["net_income"], f["revenue"])
    o["asset_turnover"] = _div(f["revenue"], f["total_assets"])
    o["equity_multiplier"] = _div(f["total_assets"], f["equity"])
    o["roe"] = _div(f["net_income"], f["equity"])     # = margin x turnover x multiplier
    o["roa"] = _div(f["net_income"], f["total_assets"])
    invested = f["total_debt"] + f["equity"] - f["cash"]
    o["roic"] = _div(f["ebit"] * (1 - effective_tax_rate(f)), invested)
    o["fcf"] = free_cash_flow(f)
    o["fcf_margin"] = _div(o["fcf"], f["revenue"])
    o["revenue_growth"] = _div(f["revenue"], f["revenue"].shift(1)) - 1
    o["net_income_growth"] = _div(f["net_income"], f["net_income"].shift(1)) - 1
    o["share_change"] = _div(f["shares"], f["shares"].shift(1)) - 1
    o["debt_to_equity"] = _div(f["total_debt"], f["equity"])
    o["net_debt_to_ebitda"] = _div(f["total_debt"] - f["cash"], f["ebit"] + f["depreciation"])
    o["interest_coverage"] = _div(f["ebit"], f["interest_expense"])
    o["current_ratio"] = _div(f["current_assets"], f["current_liabilities"])
    o["cash_conversion"] = _div(f["cfo"], f["net_income"])
    o["accruals"] = (f["net_income"] - f["cfo"]) / avg_ta     # high = lower earnings quality
    return o


def cagr(s: pd.Series) -> float:
    """Compound annual growth between the first and last values, using elapsed years."""
    s = s.dropna()
    if len(s) < 2 or s.iloc[0] <= 0 or s.iloc[-1] <= 0:
        return float("nan")
    years = (s.index[-1] - s.index[0]).days / 365.25
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1)


def piotroski(f: pd.DataFrame) -> dict[str, object]:
    """Piotroski (2000) F-score signals for the latest year. Signals whose inputs are missing
    are None and reduce `n_available`; they are not scored as failures or rescaled."""
    names = ("roa_positive", "cfo_positive", "roa_up", "cfo_gt_net_income", "leverage_down",
             "current_ratio_up", "no_dilution", "gross_margin_up", "turnover_up")
    if len(f) < 2:
        return {"score": None, "n_available": 0, "signals": dict.fromkeys(names)}
    r = ratios(f)
    lev = f["long_term_debt"] / f["total_assets"]
    c, p = -1, -2

    def gt(a: float, b: float) -> bool | None:
        return None if not (np.isfinite(a) and np.isfinite(b)) else bool(a > b)

    def ge(a: float, b: float) -> bool | None:
        x = gt(b, a)
        return None if x is None else not x

    sig = dict(zip(names, (
        gt(r["roa"].iloc[c] if np.isfinite(r["roa"].iloc[c]) else np.nan, 0.0),
        gt(f["cfo"].iloc[c], 0.0), gt(r["roa"].iloc[c], r["roa"].iloc[p]),
        gt(f["cfo"].iloc[c], f["net_income"].iloc[c]), gt(lev.iloc[p], lev.iloc[c]),
        gt(r["current_ratio"].iloc[c], r["current_ratio"].iloc[p]),
        ge(f["shares"].iloc[p], f["shares"].iloc[c]),
        gt(r["gross_margin"].iloc[c], r["gross_margin"].iloc[p]),
        gt(r["asset_turnover"].iloc[c], r["asset_turnover"].iloc[p]))))
    known = [v for v in sig.values() if v is not None]
    return {"score": int(sum(known)), "n_available": len(known), "signals": sig}


def altman_z(row: pd.Series, market_cap: float) -> float:
    """Altman (1968) Z for public manufacturers. Not meaningful for financial companies."""
    ta = row["total_assets"]
    return float(1.2 * (row["current_assets"] - row["current_liabilities"]) / ta
                 + 1.4 * row["retained_earnings"] / ta + 3.3 * row["ebit"] / ta
                 + 0.6 * market_cap / row["total_liabilities"] + row["revenue"] / ta)
