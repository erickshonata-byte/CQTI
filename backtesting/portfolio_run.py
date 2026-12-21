"""Multi-strategy portfolio research run and report.

PRE-SPECIFIED CRITERION (fixed 2026-12-17, before the first run): the primary variant
(`portfolio.method`) shows evidence of adding value only if, out of sample, (a) its Sharpe at 2x
costs is > 0 and (b) the 95% paired bootstrap CI of its net Sharpe minus that of equal-weight
buy-and-hold of the same universe lies above 0. Otherwise the conclusion is NO EVIDENCE. The other
variants are reported for context and never selected on their results."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.manifest import build_manifest, write_json
from cqti.research.covariance import sample_cov
from portfolio.backtest import allocation_path, combined_targets
from portfolio.constraints import benchmark_relative, concentration
from strategies.base import MarketData, Strategy

from .attribution import brinson, contribution, factor_attribution
from .diagnostics import sharpe_difference_ci
from .engine import BacktestResult
from .metrics import compute_metrics
from .report import DISCLAIMER, df_md
from .trial_log import data_hash, main_run_record
from .validation import Universe, buy_and_hold_weights, simulate, utc_ts

HYPOTHESIS = ("Allocating risk across several simple rules on the same ETFs, using trailing "
              "volatility only, gives a higher net Sharpe ratio than buying and holding them.")


def evaluate_portfolio(strategies: dict[str, tuple[Strategy, list[str]]], data: MarketData,
                       cfg: dict, uni: Universe, factors: pd.DataFrame, risk_engine, seed: int
                       ) -> dict[str, Any]:
    pc, groups, ppy = cfg["portfolio"], cfg["groups"], uni.ppy(cfg)
    oos = utc_ts(cfg["backtest"]["oos_start"])
    mult = float(cfg["backtest"]["cost_stress_multiplier"])
    weights, standalone = {}, {}
    for name, (s, syms) in strategies.items():
        weights[name] = s.target_weights(data.subset(syms))
        standalone[name] = simulate(weights[name].reindex(columns=data.close.columns,
                                                          fill_value=0.0), data, cfg, uni).returns
    standalone = pd.DataFrame(standalone)
    bw = buy_and_hold_weights(data)
    bench = simulate(bw, data, cfg, uni)
    b = cfg["comparison"]["bootstrap"]
    periods = {"in_sample": (None, oos - pd.Timedelta(days=1)), "out_of_sample": (oos, None)}
    runs: dict[str, Any] = {}
    for v in pc["variants"]:
        alloc = allocation_path(standalone, v, pc["alloc_window"], pc["min_obs"],
                                pc["min_active_share"])
        w = combined_targets(weights, alloc, data.close, pc, groups, ppy)
        net, gross = simulate(w, data, cfg, uni), simulate(w, data, cfg, uni, gross=True)
        stress = simulate(w, data, cfg, uni, cost_multiplier=mult)
        m = {}
        for p, (a, z) in periods.items():
            m[p] = compute_metrics(net, bench.returns, gross, a, z)
            m[p]["stress_sharpe"] = compute_metrics(stress, None, None, a, z)["sharpe"]
        runs[v] = {"metrics": m, "net": net, "alloc": alloc, "targets": w,
                   "sharpe_diff_ci": sharpe_difference_ci(
                       net.returns.loc[oos:], bench.returns.loc[oos:], ppy, int(b["n_boot"]),
                       float(b["mean_block"]), seed)}
    main = runs[pc["method"]]
    net: BacktestResult = main["net"]
    gated = simulate(main["targets"], data, cfg, uni, risk_engine=risk_engine)
    recent = data.close.pct_change(fill_method=None).tail(pc["alloc_window"]).dropna()
    cov, last = sample_cov(recent), net.targets.iloc[-1]
    ok = main["metrics"]["out_of_sample"]["stress_sharpe"] > 0 and main["sharpe_diff_ci"][1] > 0
    return {"runs": runs, "primary": pc["method"], "standalone": standalone,
            "benchmark": {p: compute_metrics(bench, None, None, a, z)
                          for p, (a, z) in periods.items()},
            "contribution_oos": contribution(net, oos), "bench": bench,
            "brinson_oos": brinson(net, bench, groups, oos),
            "factor_oos": factor_attribution(net.returns.loc[oos:], factors.loc[oos:], ppy),
            "correlation_oos": standalone.loc[oos:].corr(),
            "latest": {"date": str(last.name.date()), "targets": last[last != 0].to_dict(),
                       **benchmark_relative(last, bw.iloc[-1], cov, ppy),
                       **concentration(last, cov)},
            "gated": compute_metrics(gated), "gated_actions":
                gated.risk_log["action"].value_counts().to_dict(),
            "conclusion": "CONSISTENT WITH HYPOTHESIS (not validated)" if ok else "NO EVIDENCE"}


def trial_records(res: dict[str, Any], data: MarketData, cfg: dict, ppy: int) -> list[dict]:
    sample = [str(data.close.index[0].date()), str(data.close.index[-1].date())]
    return [main_run_record(
        source="portfolio", strategy="multi_strategy_portfolio",
        universe=list(data.close.columns), hypothesis=HYPOTHESIS, metrics=r["metrics"], ppy=ppy,
        params={k: x for k, x in cfg["portfolio"].items() if k not in ("variants", "method")}
        | {"method": v}, benchmark="equal-weight buy-and-hold of the universe", cfg=cfg,
        oos_start=cfg["backtest"]["oos_start"], sample=sample, data_hash=data_hash(data.close),
        test_results={"sharpe_diff_ci95": list(r["sharpe_diff_ci"])},
        classification=("REJECTED" if res["conclusion"] == "NO EVIDENCE" else "BACKTESTED")
        if v == res["primary"] else None) for v, r in res["runs"].items()]


def write_portfolio_report(out: Path, res: dict[str, Any], cfg: dict, risk_message: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    keys = ["cagr", "cagr_gross", "ann_vol", "sharpe", "stress_sharpe", "sortino",
            "max_drawdown", "max_drawdown_days", "calmar", "turnover_ann", "cost_drag_cagr",
            "es95_1d", "avg_gross_exposure", "no_trade_share", "beta", "tracking_error",
            "information_ratio"]
    tabs = []
    for p in ("in_sample", "out_of_sample"):
        t = pd.DataFrame({v: r["metrics"][p] for v, r in res["runs"].items()}
                         | {"buy_and_hold": res["benchmark"][p]}).reindex(keys)
        tabs += [f"### {p}", "", df_md(t.rename_axis("metric").reset_index()), ""]
    lst, pc = res["latest"], cfg["portfolio"]
    alloc = res["runs"][res["primary"]]["alloc"]
    ci = pd.DataFrame([{"variant": v, "Sharpe difference": r["sharpe_diff_ci"][0],
                        "95% low": r["sharpe_diff_ci"][1], "95% high": r["sharpe_diff_ci"][2]}
                       for v, r in res["runs"].items()])
    md = ["# Multi-strategy portfolio — research report", "",
          "**Status: BACKTESTED (research simulation), NOT VALIDATED.** CFA area: Portfolio "
          "Management. " + DISCLAIMER, "", f"**Conclusion: {res['conclusion']}** (primary variant "
          f"`{res['primary']}`, criterion fixed in `backtesting/portfolio_run.py`).", "",
          "## Hypothesis", "", HYPOTHESIS, "", "## Method", "",
          f"- Strategies: {', '.join(pc['strategies'])}. This includes rules the comparison "
          "rejected, to avoid selecting on results.",
          f"- Capital split re-estimated monthly from the trailing {pc['alloc_window']} bars of "
          f"standalone net returns; scaled down to {pc['target_vol']:.0%} ex-ante volatility, never "
          f"up; {pc['max_weight']:.0%} position cap; group caps {pc['group_caps']}.",
          "- Next-open fills and costs from config; 2x cost stress. The benchmark is equal-weight "
          "buy-and-hold of the same ETFs through the same engine.", "", "## Results (net)", "", *tabs,
          "`beta`, `tracking_error` and `information_ratio` are against buy-and-hold.", "",
          "### OOS net Sharpe minus buy-and-hold (paired block bootstrap)", "", df_md(ci), "",
          "## OOS attribution (primary variant)", "",
          "Linked contributions; they add up to the cumulative net return.", "",
          df_md(res["contribution_oos"].rename("contribution").rename_axis("item").reset_index()),
          "", "Brinson–Fachler against buy-and-hold; adds up to the cumulative return difference. "
          "`trading` is the effect of trading at the open instead of holding.", "",
          df_md(res["brinson_oos"].rename_axis("group").reset_index()), "",
          "Return-based factors (total returns, annualized):", "",
          df_md(res["factor_oos"].rename_axis("factor").reset_index()), "",
          "## Diversification", "", "Average capital split: " + ", ".join(
              f"{k} {x:.0%}" for k, x in alloc[alloc.sum(axis=1) > 0].mean().items()) + ".", "",
          "OOS correlation of standalone strategy returns:", "",
          df_md(res["correlation_oos"].rename_axis("strategy").reset_index()), "",
          f"Latest research targets ({lst['date']}), before risk review: " + (", ".join(
              f"{k} {x:.1%}" for k, x in lst["targets"].items()) or "cash") + ".",
          f"Active share {lst['active_share']:.1%}, ex-ante tracking error "
          f"{lst['tracking_error_ann']:.1%}, beta {lst['beta_to_benchmark']:.2f}, effective "
          f"positions {lst['effective_n']:.1f}.", "", "## Risk engine", "",
          f"{risk_message} Decisions: {res['gated_actions']}. Risk-gated NO TRADE share: "
          f"{res['gated']['no_trade_share']:.0%}.", "", "## Limitations", "",
          "- The OOS period was known to the designer, so it is not a blind test.",
          "- Current ETFs only (survivorship bias); costs are assumptions.",
          "- The three variants are highly correlated. They are added to the trial register, which is "
          "not a full multiple-testing correction.", "", DISCLAIMER, ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    write_json(out / "results.json", {
        "conclusion": res["conclusion"], "primary": res["primary"], "latest": lst,
        "metrics": {v: r["metrics"] for v, r in res["runs"].items()},
        "benchmark": res["benchmark"], "gated_no_trade_share": res["gated"]["no_trade_share"],
        "sharpe_diff_ci": {v: list(r["sharpe_diff_ci"]) for v, r in res["runs"].items()},
        "contribution_oos": res["contribution_oos"].to_dict(),
        "brinson_oos": res["brinson_oos"].to_dict("index")})
    pd.DataFrame({**{v: r["net"].nav for v, r in res["runs"].items()},
                  "buy_and_hold": res["bench"].nav}).to_csv(out / "nav.csv")
    write_json(out / "manifest.json", build_manifest(
        "portfolio_report", config=cfg, seed=cfg["research"]["seed"]))
    return out / "report.md"
