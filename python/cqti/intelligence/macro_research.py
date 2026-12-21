"""Macro research: turns official series into dated facts and an indicator table.

A fact is a number with an observation date and a publisher. A series older than its publication
rhythm allows is dropped and listed as missing, so an old value never passes for a current one.
Values are the latest published vintage, including revisions."""
from __future__ import annotations

from typing import Any

import pandas as pd

from .official import ECB, FRED

MAX_AGE = {"D": 10, "W": 16, "M": 95, "Q": 215}      # days since the observation date
FREQ = {**{k: "M" for k in FRED}, "ICSA": "W", "NFCI": "W", "WALCL": "W", "WRESBAL": "W", "WTREGEN": "W",
        "A191RL1Q225SBEA": "Q", "GDPNOW": "Q", "DFEDTARU": "D", "DFEDTARL": "D", "T10YIE": "D",
        "BAMLH0A0HYM2": "D", "RRPONTSYD": "D", "DGS10": "D", "DGS2": "D", "ecb_deposit": "D", "ea_hicp": "M",
        "ea_core": "M", "ea_gdp": "Q", "curve": "D", "real_curve": "D", "fear_greed": "D"}


def fresh(data: dict[str, Any], now: pd.Timestamp) -> tuple[dict[str, Any], dict[str, str]]:
    """Split collected series into usable ones and reasons for the rest."""
    ok, missing = {}, {}
    for k, v in data.items():
        if v is None or not len(v):
            missing[k] = "source unavailable"
        elif (age := (now - v.index[-1]).days) > MAX_AGE[FREQ.get(k, "W")]:
            missing[k] = f"last observation {v.index[-1].date()} is {age} days old"
        else:
            ok[k] = v
    return ok, missing


def yoy(s: pd.Series, lag: int = 0) -> float:
    """Percent change on a year earlier, matched by calendar month (gaps are not bridged)."""
    t = s.index[-1 - lag]
    ref = s.get(t - pd.DateOffset(years=1))
    return float("nan") if ref is None else float((s.iloc[-1 - lag] / ref - 1) * 100)


def mom(s: pd.Series, lag: int = 0) -> float:
    return float((s.iloc[-1 - lag] / s.iloc[-2 - lag] - 1) * 100)


def ann3(s: pd.Series, lag: int = 0) -> float:
    """Three-month change at an annual rate, percent."""
    return float(((s.iloc[-1 - lag] / s.iloc[-4 - lag]) ** 4 - 1) * 100)


def change_since(s: pd.Series, days: int) -> float:
    """Latest value minus the last value at least `days` calendar days earlier."""
    past = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
    return float(s.iloc[-1] - past.iloc[-1]) if len(past) else float("nan")


def build(data: dict[str, Any], now: pd.Timestamp) -> dict[str, Any]:
    """facts: {name: number}; asof: {name: date}; table: rows for the report; missing: reasons."""
    d, missing = fresh(data, now)
    facts: dict[str, float] = {}
    asof: dict[str, str] = {}

    def put(name: str, value: float, when: pd.Timestamp) -> None:
        if pd.notna(value):
            facts[name], asof[name] = float(value), str(when.date())
    for k, n in (("CPIAUCSL", "cpi"), ("CPILFESL", "core_cpi"), ("PCEPI", "pce"), ("PCEPILFE", "core_pce"),
                 ("PPIFIS", "ppi"), ("PPIFES", "core_ppi"), ("CES0500000003", "wages")):
        if k in d:
            for tag, fn in (("yoy", yoy), ("mom", mom), ("ann3", ann3)):
                put(f"{n}_{tag}", fn(d[k]), d[k].index[-1])
                put(f"{n}_{tag}_prev", fn(d[k], 1), d[k].index[-2])
    for k, n in (("RSAFS", "retail"), ("RSFSXMV", "retail_ex_autos"), ("DGORDER", "durables")):
        if k in d:
            put(f"{n}_mom", mom(d[k]), d[k].index[-1])
            put(f"{n}_mom_prev", mom(d[k], 1), d[k].index[-2])
    if "PAYEMS" in d:
        x = d["PAYEMS"].diff()
        put("payrolls", x.iloc[-1], x.index[-1])
        put("payrolls_prev", x.iloc[-2], x.index[-2])
        put("payrolls_3m", x.tail(3).mean(), x.index[-1])
    for k, n, scale in (("UNRATE", "unemployment", 1), ("ICSA", "claims", 1e-3), ("A191RL1Q225SBEA", "gdp", 1),
                        ("GDPNOW", "gdpnow", 1), ("GACDFSA066MSFRBPHI", "philly", 1),
                        ("HSN1F", "new_homes", 1), ("UMCSENT", "sentiment", 1),
                        ("DFEDTARU", "fed_upper", 1), ("DFEDTARL", "fed_lower", 1),
                        ("T10YIE", "breakeven", 1), ("BAMLH0A0HYM2", "hy_spread", 1), ("NFCI", "nfci", 1),
                        ("WALCL", "fed_assets", 1e-6), ("WRESBAL", "reserves", 1e-6),
                        ("RRPONTSYD", "rrp", 1), ("WTREGEN", "tga", 1e-3), ("ecb_deposit", "ecb_deposit", 1),
                        ("ea_hicp", "ea_hicp", 1), ("ea_core", "ea_core", 1), ("ea_gdp", "ea_gdp", 1),
                        ("fear_greed", "fear_greed", 1)):
        if k in d:
            put(n, d[k].iloc[-1] * scale, d[k].index[-1])
            put(f"{n}_prev", d[k].iloc[-2] * scale, d[k].index[-2])
            for days in (7, 28, 91):
                put(f"{n}_chg{days}", change_since(d[k], days) * scale, d[k].index[-1])
    if "ICSA" in d:
        put("claims_4w", d["ICSA"].tail(4).mean() / 1000, d["ICSA"].index[-1])
    for k, pre in (("curve", "y"), ("real_curve", "real")):
        if k in d:
            for col, n in (("3 MO", "3m"), ("2 YR", "2"), ("5 YR", "5"), ("10 YR", "10"), ("30 YR", "30")):
                if col in d[k]:
                    s = d[k][col].dropna()
                    put(f"{pre}{n}", s.iloc[-1], s.index[-1])
                    put(f"{pre}{n}_d1", (s.iloc[-1] - s.iloc[-2]) * 100, s.index[-1])
                    put(f"{pre}{n}_w1", (s.iloc[-1] - s.iloc[-6]) * 100, s.index[-1])
                    put(f"{pre}{n}_m1", change_since(s, 28) * 100, s.index[-1])
                    put(f"{pre}{n}_ytd", (s.iloc[-1] - s[s.index.year < s.index[-1].year].iloc[-1]) * 100,
                        s.index[-1])
    if "y2" in facts and "y10" in facts:
        put("slope", (facts["y10"] - facts["y2"]) * 100, d["curve"].index[-1])
        put("slope_m1", facts["y10_m1"] - facts["y2_m1"], d["curve"].index[-1])
    if "y2" in facts and "fed_upper" in facts:
        mid = (facts["fed_upper"] + facts["fed_lower"]) / 2
        put("fed_mid", mid, d["DFEDTARU"].index[-1])
        put("hikes_priced", (facts["y2"] - mid) * 100, d["curve"].index[-1])
    if all(k in facts for k in ("fed_assets", "rrp", "tga")):
        w = pd.concat([d["WALCL"] / 1e6, d["WTREGEN"] / 1e6, d["RRPONTSYD"].reindex(
            d["WALCL"].index, method="ffill", limit=5) / 1e3], axis=1).dropna()
        net = w.iloc[:, 0] - w.iloc[:, 1] - w.iloc[:, 2]
        put("net_liquidity", net.iloc[-1], net.index[-1])
        put("net_liquidity_chg91", change_since(net, 91) * 1000, net.index[-1])
    return {"facts": facts, "asof": asof, "table": _table(facts, asof), "missing": missing, "series": d}


def _table(f: dict[str, float], asof: dict[str, str]) -> list[dict[str, Any]]:
    """Grouped indicator rows: latest, previous, and the direction that matters for policy."""
    spec = [("Inflation", "CPI, yearly", "cpi_yoy", "cpi_yoy_prev", "%", 1, "BLS"),
            ("Inflation", "Core CPI, yearly", "core_cpi_yoy", "core_cpi_yoy_prev", "%", 1, "BLS"),
            ("Inflation", "Core CPI, 3 months annualized", "core_cpi_ann3", "core_cpi_ann3_prev", "%", 1, "BLS"),
            ("Inflation", "PCE, yearly", "pce_yoy", "pce_yoy_prev", "%", 1, "BEA"),
            ("Inflation", "Core PCE, yearly", "core_pce_yoy", "core_pce_yoy_prev", "%", 1, "BEA"),
            ("Jobs", "Payrolls, monthly change", "payrolls", "payrolls_prev", "k", 0, "BLS"),
            ("Jobs", "Unemployment rate", "unemployment", "unemployment_prev", "%", 1, "BLS"),
            ("Jobs", "Initial jobless claims", "claims", "claims_prev", "k", 0, "Labor Dept."),
            ("Growth", "Real GDP, annualized", "gdp", "gdp_prev", "%", 1, "BEA"),
            ("Growth", "GDPNow, this quarter", "gdpnow", None, "%", 1, "Atlanta Fed"),
            ("Growth", "Retail sales, monthly", "retail_mom", "retail_mom_prev", "%", 1, "Census"),
            ("Conditions", "High-yield spread", "hy_spread", "hy_spread_prev", "%", 2, "ICE BofA"),
            ("Conditions", "Financial conditions index", "nfci", "nfci_prev", "", 2, "Chicago Fed"),
            ("Conditions", "Bank reserves, US$ trillion", "reserves", "reserves_prev", "", 2, "Fed")]
    return [{"group": g, "name": n, "value": f[k], "previous": f.get(p) if p else None, "suffix": u, "dec": dec,
             "source": s, "date": asof[k]} for g, n, k, p, u, dec, s in spec if k in f]


__all__ = ["build", "fresh", "yoy", "mom", "ann3", "change_since", "ECB", "FRED"]
