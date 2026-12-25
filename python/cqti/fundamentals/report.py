"""Assemble, screen and render the fundamental research report. Each section is labelled
REPORTED (vendor data), DERIVED (arithmetic on reported data), ASSUMPTION (config) or
MODEL ESTIMATE."""
from __future__ import annotations

import operator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.data.storage import Storage, wide_prices
from cqti.manifest import build_manifest, write_json

from . import analysis as an
from . import valuation as va
from .data import FundamentalsStore
from .edgar import read_best

_OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


def adjust_shares(f: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
    """Put reported share counts on the split basis of the stored prices: multiply each period's
    count by every split after the period end. `splits`: UTC-indexed ratio, 0/NaN = none."""
    f = f.copy()
    s = splits[splits.fillna(0) > 0]
    for t in f.index:
        f.loc[t, "shares"] *= float(s[s.index > t.tz_localize("UTC")].prod())
    return f


def weekly_beta(px: pd.DataFrame, symbol: str, bench: str, years: int, min_weeks: int) -> float:
    """OLS beta of weekly (Friday) total returns; NaN with fewer than `min_weeks` pairs."""
    if symbol not in px or bench not in px:
        return float("nan")
    w = px[[symbol, bench]].resample("W-FRI").last().pct_change(fill_method=None).dropna()
    w = w[w.index > w.index[-1] - pd.DateOffset(years=years)] if len(w) else w
    return float(w.cov().loc[symbol, bench] / w[bench].var()) if len(w) >= min_weeks \
        else float("nan")


def screen(metrics: dict[str, float], rules: list[dict[str, Any]], financial: bool
           ) -> dict[str, Any]:
    """PASS needs every applicable rule to pass; a fail wins over missing data."""
    rows = []
    for r in rules:
        if financial and r.get("skip_financial"):
            res = "n/a (financial)"
        else:
            v = metrics.get(r["metric"], float("nan"))
            res = ("missing" if not np.isfinite(v)
                   else "pass" if _OPS[r["op"]](v, r["value"]) else "fail")
        rows.append({"rule": f"{r['metric']} {r['op']} {r['value']}", "result": res, "area": r.get("area", "quality"),
                     "metric": r["metric"], "op": r["op"], "limit": r["value"], "value": metrics.get(r["metric"], float("nan"))})
    got = {x["result"] for x in rows}
    verdict = ("FAIL" if "fail" in got else "INSUFFICIENT DATA" if "missing" in got
               or "pass" not in got else "PASS")
    return {"verdict": verdict, "rules": rows}


def assess(r: dict[str, Any], fc: dict[str, Any]) -> dict[str, Any]:
    """Four separate verdicts (quality, health, valuation, margin of safety), the overall one and cautions.

    PASS / FAIL / NOT TESTED. Overall: FAIL if any area fails, INSUFFICIENT DATA if any area could not be tested."""
    def area(name: str) -> str:
        got = {x["result"] for x in r["screen"]["rules"] if x["area"] == name}
        return "FAIL" if "fail" in got else "PASS" if "pass" in got and "missing" not in got else "NOT TESTED"
    v, price, out = r["valuation"].get("per_share"), r["price"], {k: area(k) for k in ("quality", "health", "valuation")}
    disc, where = float("nan"), "no model value"
    if v and np.isfinite(v["base"]) and v["base"] > 0:
        disc = 1 - price / v["base"]
        where = ("below the bear value" if price < v["bear"] else "between bear and base" if price <= v["base"] else
                 "between base and bull" if price <= v["bull"] else "above the bull value")
        out["valuation"] = "FAIL" if price > v["base"] else out["valuation"]
        out["margin"] = "PASS" if disc >= fc["margin_of_safety"] else "FAIL"
    else:
        out["margin"] = "NOT TESTED"
    out["overall"] = "FAIL" if "FAIL" in out.values() else "INSUFFICIENT DATA" if "NOT TESTED" in out.values() else "PASS"
    w, k, val = [], fc["flags"], r["valuation"]
    if np.isfinite(r["beta_raw"]) and r["beta_raw"] < k["low_beta"]:
        w.append(f"Raw beta is only {r['beta_raw']:.2f}. The model uses {r['beta']:.2f}.")
    if "start_growth" in val and abs(val["start_growth"] - val["historical_revenue_cagr"]) > 1e-9:
        w.append(f"Past growth of {val['historical_revenue_cagr']:.1%} a year is outside the allowed range, so {val['start_growth']:.0%} is used.")
    if val.get("terminal_share_of_ev", 0) > k["terminal_share"]:
        w.append(f"{val['terminal_share_of_ev']:.0%} of the value lies beyond the ten-year forecast.")
    if len(r["periods"]) < k["min_periods"]:
        w.append(f"Only {len(r['periods'])} fiscal years are available.")
    if val.get("cost_of_debt_source", "reported") != "reported":
        w.append("Reported interest looks too low for today's rates, so the risk-free rate is used." if "raised" in val["cost_of_debt_source"]
                 else "Interest expense is missing, so the cost of debt is assumed.")
    if v and np.isfinite(disc) and disc < -0.5:
        w.append("The price is far above the base value. Either investors expect much faster growth or the model misses something.")
    return out | {"discount": disc, "position": where, "flags": w}


def analyse(symbols: list[str], store: FundamentalsStore, market: Storage, cfg: dict,
            as_of: pd.Timestamp) -> dict[str, Any]:
    fc = cfg["fundamentals"]
    bench = fc["beta"]["benchmark"]
    end = as_of.tz_localize("UTC") + pd.Timedelta(days=1)
    long = market.read_market(sorted({*symbols, bench, "^TNX"}))
    splits = long.pivot(index="ts", columns="symbol", values="splits") if len(long) else \
        pd.DataFrame()
    seen = long[long["available_at"] < end] if len(long) else long
    adj = wide_prices(seen, "adj_close") if len(seen) else pd.DataFrame()
    raw = wide_prices(seen, "close") if len(seen) else pd.DataFrame()
    if "^TNX" in raw and raw["^TNX"].notna().any():
        tnx = raw["^TNX"].dropna()
        rf, rf_src = float(tnx.iloc[-1]) / 100, f"^TNX close {tnx.index[-1].date()}"
    else:
        rf, rf_src = fc["valuation"]["risk_free_fallback"], "ASSUMPTION (^TNX not stored)"
    out: dict[str, Any] = {}
    inputs: dict[str, va.Inputs] = {}
    for s in symbols:
        f = read_best(store.root.parents[1], s, fc, as_of)
        if f.empty:
            out[s] = {"error": "no statements available at this date"}
            continue
        if s not in raw or raw[s].dropna().empty:
            out[s] = {"error": "no market price available at this date"}
            continue
        px = raw[s].dropna()
        attrs = dict(f.attrs)
        f = adjust_shares(f, splits[s])
        fin = fc["sector"].get(s) == "financial"
        raw_b, k = weekly_beta(adj, s, bench, fc["beta"]["years"], fc["beta"]["min_weeks"]), fc["beta"].get("raw_weight", 1.0)
        i = va.Inputs(f, float(px.iloc[-1]), k * raw_b + 1 - k, rf, fc["valuation"], fin)
        value = va.justified_pb if fin else va.dcf
        inputs[s] = i
        r = an.ratios(f)
        mult = va.multiples(i)
        m = {**r.iloc[-1].to_dict(), **mult, "revenue_cagr": an.cagr(f["revenue"])}
        out[s] = {"sector": fc["sector"].get(s, "unclassified"), "price": i.price,
                  "price_date": str(px.index[-1].date()), "market_cap": i.market_cap,
                  "beta": i.beta, "beta_raw": raw_b, "retrieved_utc": attrs["retrieved_utc"], "source": attrs["source"], "filled": attrs["filled"],
                  "filed": str((f["available_at"].iloc[-1] - pd.Timedelta(days=1)).date()) if attrs["source"] == "SEC filings" else None,
                  "periods": [str(x.date()) for x in f.index], "statements": f, "ratios": r,
                  "multiples": mult, "revenue_cagr": m["revenue_cagr"],
                  "piotroski": an.piotroski(f),
                  "altman_z": float("nan") if fin else an.altman_z(f.iloc[-1], i.market_cap),
                  "valuation_model": "justified P/B" if fin else "FCFF DCF",
                  "valuation": value(i),
                  "raw_beta_base": (value(replace(i, beta=raw_b)).get("per_share") or {}).get("base", float("nan")),
                  "screen": screen(m, fc["screen"], fin)}
        out[s]["assessment"] = assess(out[s], fc)
    mult = pd.DataFrame({s: out[s]["multiples"] for s in inputs}).T
    return {"as_of": as_of, "risk_free": rf, "risk_free_source": rf_src, "companies": out,
            "relative": va.relative_value(mult, fc["min_peers"]) if len(mult) else mult}


def _n(v: Any, pct: bool = False, nd: int = 2) -> str:
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:,.{nd}f}"


_PCT = {"gross_margin", "operating_margin", "net_margin", "roe", "roa", "roic", "fcf_margin",
        "revenue_growth", "net_income_growth", "share_change", "accruals", "fcf_yield",
        "dividend_yield"}


def _source(r: dict[str, Any]) -> str:
    """Where the statements of one company come from (REPORTED)."""
    if r["source"] != "SEC filings":
        return "Yahoo statements with assumed dates. No SEC copy is stored."
    gaps = f" Not tagged there, so from Yahoo: {', '.join(x.replace('_', ' ') for x in r['filled'])}." if r["filled"] else ""
    return f"SEC filings. The latest annual report was filed on {r['filed']}.{gaps}"


def render(res: dict[str, Any], cfg: dict) -> str:
    fc, a = cfg["fundamentals"], cfg["fundamentals"]["valuation"]
    co = {s: r for s, r in res["companies"].items() if "error" not in r}
    L = [f"# Fundamental research — as of {res['as_of']:%Y-%m-%d}", "",
         "**Status: PROTOTYPE.** CFA areas: Financial Statement Analysis, Equity Investments, "
         "Corporate Issuers. Valuation ranges are model outputs under the assumptions below. "
         "They are not price targets, recommendations or investment advice.", "",
         "## Summary", "",
         "| company | price (REPORTED) | bear / base / bull per share (MODEL ESTIMATE) | model | "
         "screen | F-score |", "|---|---|---|---|---|---|"]
    for s, r in res["companies"].items():
        if "error" in r:
            L.append(f"| {s} | n/a | {r['error']} | | INSUFFICIENT DATA | |")
            continue
        v = r["valuation"].get("per_share")
        L.append(f"| {s} | {_n(r['price'])} ({r['price_date']}) | " +
                 (" / ".join(_n(v[k]) for k in ("bear", "base", "bull")) if v else
                  f"not applicable: {r['valuation']['not_applicable']}") +
                 f" | {r['valuation_model']} | {r['assessment']['overall']} | "
                 f"{r['piotroski']['score']} of {r['piotroski']['n_available']} available |")
    L += ["", "## Assumptions (ASSUMPTION unless stated)", "",
          f"- Risk-free rate {res['risk_free']:.2%}: {res['risk_free_source']}.",
          *[f"- {s}: {_source(r)}" for s, r in co.items()],
          f"- Yahoo figures count as known {fc['reporting_lag_days']} days after the period ends, because Yahoo gives no filing dates.",
          *[f"- {k}: {v}" for k, v in a.items()], ""]
    if co:
        rel = res["relative"]
        L += ["## Relative valuation (DERIVED)", "",
              "Multiple, then premium (+) or discount (−) to the median of the other companies. "
              "The peer set is small and crosses sectors, so this is descriptive only.", "",
              "| company | " + " | ".join(rel.columns) + " |", "|---|" + "---|" * len(rel.columns)]
        for s in co:
            L.append(f"| {s} | " + " | ".join(
                f"{_n(co[s]['multiples'].get(c), c in _PCT)} ({_n(rel.loc[s, c], True)})"
                for c in rel.columns) + " |")
        L.append("")
    for s, r in co.items():
        v = r["valuation"]
        L += [f"## {s} ({r['sector']})", "",
              f"Statements retrieved {r['retrieved_utc']}; fiscal periods {', '.join(r['periods'])}."
              f" Market cap {_n(r['market_cap'] / 1e9)}bn (DERIVED); weekly beta {_n(r['beta'])} "
              f"after shrinking {_n(r['beta_raw'])} toward 1 (MODEL ESTIMATE); Altman Z {_n(r['altman_z'])} (DERIVED).", "",
              "Ratios (DERIVED from reported statements):", "",
              "| ratio | " + " | ".join(r["periods"]) + " |", "|---|" + "---|" * len(r["periods"])]
        for c in r["ratios"].columns:
            if c == "fcf":
                L.append("| fcf (bn) | " + " | ".join(_n(x / 1e9) for x in r["ratios"][c]) + " |")
            else:
                L.append(f"| {c} | " + " | ".join(_n(x, c in _PCT) for x in r["ratios"][c]) + " |")
        L += ["", f"Valuation ({r['valuation_model']}, MODEL ESTIMATE):", ""]
        if "not_applicable" in v:
            L.append(f"- Not applicable: {v['not_applicable']}.")
        elif r["valuation_model"] == "FCFF DCF":
            L += [f"- WACC {v['wacc']:.2%}, cost of equity {v['cost_of_equity']:.2%}, cost of debt "
                  f"{v['cost_of_debt']:.2%} ({v['cost_of_debt_source']}), tax {v['tax_rate']:.1%} "
                  f"({v['tax_source']}).",
                  f"- Start growth {v['start_growth']:.1%} (historical revenue CAGR "
                  f"{v['historical_revenue_cagr']:.1%}, clipped), fading to "
                  f"{a['terminal_growth']:.1%}. Normalized FCFF {v['fcff0'] / 1e9:,.1f}bn.",
                  f"- Terminal value is {v['terminal_share_of_ev']:.0%} of enterprise value.",
                  f"- Start growth implied by the market price: {_n(v['implied_start_growth'], True)}.",
                  "", "| WACC \\ terminal growth | " + " | ".join(
                      next(iter(v["grid_wacc_by_terminal_growth"].values()))) + " |",
                  "|---|---|---|---|"]
            L += [f"| {w} | " + " | ".join(_n(x) for x in row.values()) + " |"
                  for w, row in v["grid_wacc_by_terminal_growth"].items()]
        else:
            L.append(f"- Median ROE {v['roe_median']:.1%}, cost of equity {v['cost_of_equity']:.2%},"
                     f" book value per share {v['book_value_per_share']:,.2f}.")
        L += ["", "Verdicts: " + ", ".join(f"{k} {r['assessment'][k]}" for k in ("quality", "health", "valuation", "margin")) + f". Price is {r['assessment']['position']}.", "",
            f"Accounting rules: **{r['screen']['verdict']}** — " + "; ".join(
            f"{x['rule']}: {x['result']}" for x in r["screen"]["rules"]) + ".", "",
            "F-score signals: " + "; ".join(
                f"{k} {'n/a' if x is None else 'yes' if x else 'no'}"
                for k, x in r["piotroski"]["signals"].items()) + ".", ""]
    L += ["## Limitations", "",
          "- SEC figures are read as filed by the as-of date. Items taken from Yahoo are the latest restated values with an "
          "assumed date, so they do not reproduce what investors saw then. Do not use those as backtest inputs.",
          f"- The newest {cfg['fundamentals']['history_years']} fiscal years are used. Total debt from the SEC leaves out operating leases; Yahoo includes them.",
          "- Missing values show as n/a.",
          "- If interest expense is missing, its add-back is zero, which understates FCFF.",
          "- The company list is today's large caps: survivorship-biased.",
          "- A screen pass is not a trade signal. Positions need a validated strategy and the "
          "risk engine; with no approved limits the answer is NO TRADE.", ""]
    return "\n".join(L)


def write_report(out: Path, res: dict[str, Any], cfg: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(render(res, cfg), encoding="utf-8")

    def ser(o: Any) -> Any:
        if isinstance(o, pd.DataFrame):
            d = o.copy()
            d.index = d.index.map(str)
            return ser(d.to_dict("index"))
        if isinstance(o, dict):
            return {str(k): ser(v) for k, v in o.items()}
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    write_json(out / "results.json", ser(res))
    write_json(out / "manifest.json", build_manifest(
        "fundamental_report", as_of=str(res["as_of"].date()), config=cfg["fundamentals"],
        statements={s: r.get("retrieved_utc") for s, r in res["companies"].items()}))
    return out / "report.md"
