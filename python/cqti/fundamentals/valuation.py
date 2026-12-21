"""Valuation. Outputs are MODEL ESTIMATES driven by stated ASSUMPTIONS, reported as ranges;
they are not price targets. A model returns a `not_applicable` reason instead of a number when
its inputs are missing or its conditions fail."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .analysis import cagr, effective_tax_rate


def capital_cost(*, beta: float, risk_free: float, erp: float, debt: float, market_cap: float,
                 cost_of_debt: float, tax_rate: float) -> dict[str, float]:
    """CAPM cost of equity and market-value WACC (annual decimals)."""
    ke = risk_free + beta * erp
    v = debt + market_cap
    return {"cost_of_equity": ke,
            "wacc": market_cap / v * ke + debt / v * cost_of_debt * (1 - tax_rate),
            "debt_weight": debt / v}


def growth_path(start: float, terminal: float, years: int) -> np.ndarray:
    """Linear fade from `start` in year 1 to `terminal` in the last explicit year."""
    return np.linspace(start, terminal, years)


def dcf_ev(fcff0: float, g1: float, g_term: float, wacc: float, years: int) -> dict[str, float]:
    """Enterprise value of year-end FCFF growing along `growth_path`, then Gordon growth."""
    if wacc <= g_term:
        raise ValueError(f"WACC {wacc:.4f} must exceed terminal growth {g_term:.4f}")
    cf = fcff0 * np.cumprod(1 + growth_path(g1, g_term, years))
    disc = (1 + wacc) ** -np.arange(1, years + 1)
    pv = float(cf @ disc)
    tv = float(cf[-1] * (1 + g_term) / (wacc - g_term) * disc[-1])
    return {"ev": pv + tv, "pv_explicit": pv, "pv_terminal": tv, "terminal_share": tv / (pv + tv)}


@dataclass
class Inputs:
    """Everything a valuation needs, already as-of filtered."""
    f: pd.DataFrame            # canonical statements, shares on the price's split basis
    price: float               # close at the valuation date (split- but not dividend-adjusted)
    beta: float
    risk_free: float
    a: dict[str, Any]          # config fundamentals.valuation
    financial: bool = False

    @property
    def shares(self) -> float:
        return float(self.f["shares"].iloc[-1])

    @property
    def market_cap(self) -> float:
        return self.price * self.shares


def normalized_fcff(f: pd.DataFrame, default_tax: float) -> tuple[float, float]:
    """(FCFF0, margin): median FCFF margin over the available years x latest revenue.
    FCFF = CFO + capex + interest x (1 - t). Missing interest counts as zero add-back (this
    understates FCFF and is disclosed in the report)."""
    t = effective_tax_rate(f).fillna(default_tax)
    fcff = f["cfo"] + f["capex"] + f["interest_expense"].fillna(0.0) * (1 - t)
    m = float((fcff / f["revenue"]).median())
    return m * float(f["revenue"].iloc[-1]), m


def dcf(i: Inputs) -> dict[str, Any]:
    """Bear/base/bull FCFF DCF per share, WACC x terminal-growth grid, and the growth rate the
    market price implies (reverse DCF)."""
    a, last = i.a, i.f.iloc[-1]
    if i.financial:
        return {"not_applicable": "FCFF is not meaningful for a financial company"}
    need = {"total_debt": last["total_debt"], "cash": last["cash"], "shares": last["shares"],
            "cfo": last["cfo"], "capex": last["capex"], "beta": i.beta, "price": i.price,
            "risk_free": i.risk_free}
    bad = [k for k, v in need.items() if not np.isfinite(v)]
    if bad:
        return {"not_applicable": f"missing inputs: {bad}"}
    fcff0, margin = normalized_fcff(i.f, a["default_tax_rate"])
    if fcff0 <= 0:
        return {"not_applicable": "normalized FCFF is not positive"}
    tax = effective_tax_rate(i.f).iloc[-1]
    tax_src = "reported" if np.isfinite(tax) else "assumption"
    tax = float(tax) if np.isfinite(tax) else a["default_tax_rate"]
    kd = last["interest_expense"] / last["total_debt"] if last["total_debt"] > 0 else np.nan
    kd_src = "reported" if np.isfinite(kd) and 0 < kd < a["max_cost_of_debt"] else "assumption"
    kd = float(kd) if kd_src == "reported" else a["default_cost_of_debt"]
    if kd < i.risk_free:                   # old coupons or capitalized interest: no company borrows today below the Treasury rate
        kd, kd_src = i.risk_free, "raised to the risk-free rate"
    cc = capital_cost(beta=i.beta, risk_free=i.risk_free, erp=a["equity_risk_premium"],
                      debt=last["total_debt"], market_cap=i.market_cap, cost_of_debt=kd,
                      tax_rate=tax)
    wacc, gt, yrs = cc["wacc"], a["terminal_growth"], int(a["forecast_years"])
    if wacc - gt < a["min_wacc_spread"]:
        return {"not_applicable": f"WACC {wacc:.4f} is within {a['min_wacc_spread']} of terminal "
                                  "growth; the terminal value would be unstable"}
    hist = cagr(i.f["revenue"])
    if not np.isfinite(hist):
        return {"not_applicable": "revenue growth cannot be computed"}
    lo, hi = a["growth_bounds"]
    g = float(np.clip(hist, lo, hi))
    minority = last["total_equity_incl_minority"] - last["stockholders_equity"]
    minority = float(minority) if np.isfinite(minority) else 0.0
    bridge = -last["total_debt"] + last["cash"] - minority

    def per_share(g1: float, w: float, tg: float) -> float:
        return float((dcf_ev(fcff0, g1, tg, w, yrs)["ev"] + bridge) / i.shares)

    s = a["scenario_growth_shift"]
    scen = {"bear": per_share(g - s, wacc + a["scenario_wacc_shift"], gt),
            "base": per_share(g, wacc, gt),
            "bull": per_share(g + s, wacc - a["scenario_wacc_shift"], gt)
            if wacc - a["scenario_wacc_shift"] > gt else float("nan")}
    grid = {f"{w:.4f}": {f"{tg:.4f}": per_share(g, w, tg) if w > tg else float("nan")
                         for tg in (gt - 0.005, gt, gt + 0.005)}
            for w in (wacc - 0.01, wacc, wacc + 0.01)}
    fn = lambda x: per_share(x, wacc, gt) - i.price
    implied = float(brentq(fn, -0.5, 1.0)) if fn(-0.5) < 0 < fn(1.0) else float("nan")
    return {"per_share": scen, "grid_wacc_by_terminal_growth": grid,
            "implied_start_growth": implied, "historical_revenue_cagr": hist, "start_growth": g,
            "fcff0": fcff0, "fcff_margin": margin, "tax_rate": tax, "tax_source": tax_src,
            "cost_of_debt": kd, "cost_of_debt_source": kd_src, **cc,
            "terminal_share_of_ev": dcf_ev(fcff0, g, gt, wacc, yrs)["terminal_share"]}


def justified_pb(i: Inputs) -> dict[str, Any]:
    """Justified P/B = (ROE - g)/(ke - g) for financial companies, with ROE = median of the
    available years and g = terminal growth."""
    ke = i.risk_free + i.beta * i.a["equity_risk_premium"]
    roe = float((i.f["net_income"] / i.f["equity"].where(i.f["equity"] > 0)).median())
    g, bvps = i.a["terminal_growth"], float(i.f["equity"].iloc[-1]) / i.shares
    if not all(np.isfinite(x) for x in (ke, roe, bvps)) or ke - g < i.a["min_wacc_spread"]:
        return {"not_applicable": "inputs missing or cost of equity too close to growth"}
    s = i.a["scenario_wacc_shift"]
    v = lambda r, k: float((r - g) / (k - g) * bvps) if k > g else float("nan")
    return {"per_share": {"bear": v(roe - 0.02, ke + s), "base": v(roe, ke),
                          "bull": v(roe + 0.02, ke - s)},
            "roe_median": roe, "cost_of_equity": ke, "book_value_per_share": bvps}


def multiples(i: Inputs) -> dict[str, float]:
    """Trailing (last fiscal year) multiples; NaN when the denominator is not positive."""
    x, mc = i.f.iloc[-1], i.market_cap
    ev = mc + x["total_debt"] - x["cash"]
    d = lambda a, b: float(a / b) if np.isfinite(a) and np.isfinite(b) and b > 0 else float("nan")
    fcf = x["cfo"] + x["capex"]
    out = {"pe": d(mc, x["net_income"]), "pb": d(mc, x["equity"]), "ps": d(mc, x["revenue"]),
           "fcf_yield": float(fcf / mc), "dividend_yield": float(-x["dividends"] / mc)}
    if not i.financial:    # enterprise multiples are not meaningful for banks
        out |= {"ev_ebitda": d(ev, x["ebit"] + x["depreciation"]), "ev_sales": d(ev, x["revenue"])}
    return out


def relative_value(mult: pd.DataFrame, min_peers: int) -> pd.DataFrame:
    """Each company's multiple / median of the OTHER companies (leave-one-out) - 1.
    NaN when fewer than `min_peers` other values exist."""
    out = pd.DataFrame(np.nan, index=mult.index, columns=mult.columns)
    for s in mult.index:
        peers = mult.drop(index=s)
        ok = peers.count() >= min_peers
        out.loc[s] = (mult.loc[s] / peers.median() - 1).where(ok)
    return out
