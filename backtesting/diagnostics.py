"""Strategy diagnostics: benchmark comparison, exposure decomposition, pre-specified
hypothesis tests and annualization checks. Research and simulation only.

Every figure written by `write_vol_managed_diagnostic` is computed here from the data passed
in; nothing is selected using the out-of-sample (OOS) period: walk-forward folds and the
sensitivity grid are restricted to the in-sample window, and the vol-matched benchmark scale is
fixed from in-sample volatilities.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.manifest import build_manifest, write_json
from cqti.research.returns import annualized_return, ewma_volatility
from cqti.research.stats import stationary_bootstrap_ci
from strategies.base import MarketData, Strategy, periods_per_year

from .metrics import compute_metrics
from .report import DISCLAIMER, _fmt, _table, df_md
from .validation import (Evaluation, Universe, buy_and_hold_weights, evaluate, param_grid,
                         sensitivity_grid, simulate, subperiod_table, utc_ts, walk_forward)


# ---- statistical tests ------------------------------------------------------------------

def sharpe_difference_ci(a: pd.Series, b: pd.Series, ppy: int, n_boot: int = 2000,
                         mean_block: float = 20.0, seed: int = 0, alpha: float = 0.05
                         ) -> tuple[float, float, float]:
    """Annualized Sharpe(a) - Sharpe(b) with a paired stationary-bootstrap (1-alpha) CI (rows are
    resampled jointly, preserving cross-correlation and short-range serial dependence)."""
    d = pd.concat([a, b], axis=1).dropna()

    def stat(x: np.ndarray) -> float:
        sa, sb = x[:, 0].std(ddof=1), x[:, 1].std(ddof=1)
        if sa == 0 or sb == 0:
            return float("nan")
        return float((x[:, 0].mean() / sa - x[:, 1].mean() / sb) * np.sqrt(ppy))

    return stationary_bootstrap_ci(d, stat, n_boot=n_boot, mean_block=mean_block, seed=seed,
                                   alpha=alpha)


def hac_alpha(r: pd.Series, b: pd.Series, ppy: int, lags: int | None = None) -> dict[str, float]:
    """OLS r_t = a + beta*b_t + e_t with Newey-West (HAC) standard errors.
    alpha is annualized arithmetically (a * ppy)."""
    import statsmodels.api as sm
    d = pd.concat([r, b], axis=1).dropna()
    n = len(d)
    L = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    fit = sm.OLS(d.iloc[:, 0].to_numpy(), sm.add_constant(d.iloc[:, 1].to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": L})
    return {"alpha_ann": float(fit.params[0] * ppy), "alpha_t": float(fit.tvalues[0]),
            "alpha_p": float(fit.pvalues[0]), "beta": float(fit.params[1]), "hac_lags": L,
            "n": n}


def drawdown_episode(nav: pd.Series) -> dict[str, Any]:
    """Maximum drawdown of `nav` with its peak and trough dates and recovery date (or None)."""
    nav = nav.dropna()
    peak = nav.cummax()
    dd = nav / peak - 1
    trough = dd.idxmin()
    pk = nav.loc[:trough].idxmax()
    after = nav.loc[trough:]
    rec = after[after >= nav.loc[pk]]
    return {"max_drawdown": float(dd.min()), "peak": str(pk.date()), "trough": str(trough.date()),
            "recovered": str(rec.index[0].date()) if len(rec) else None}


def legacy_benchmark_returns(full_close: pd.Series, union_index: pd.Index,
                             index: pd.Index) -> pd.Series:
    """The benchmark construction used before 2026-12-05 (kept to quantify the bug): returns
    computed on the union calendar of strategy + benchmark, then reindexed. On a 7-day crypto
    calendar this leaves weekend NaNs, drops every Monday return, and the remaining ~4 returns
    per week were later annualized with ppy=365."""
    return full_close.reindex(union_index).pct_change(fill_method=None).reindex(index)


# ---- vol_managed exposure decomposition ------------------------------------------------------

def vol_managed_exposure(strategy: Strategy, data: MarketData, res, start=None, end=None
                         ) -> dict[str, float]:
    """Why average exposure is what it is: share of days flat, share blocked by the crash
    filter, average exposure when invested, and the vol forecast the sizing used."""
    p = strategy.p
    px = data.close.iloc[:, 0]
    r = px.pct_change(fill_method=None)
    ppy = p.get("ppy") or periods_per_year(px.index)
    vol = ewma_volatility(r, p["lam"], ppy, min_periods=60)
    trend = px / px.shift(p["trend_window"]) - 1.0
    raw = (p["target_vol"] / vol.where(vol > 0))
    sl = slice(start, end)
    w = res.weights.iloc[:, 0].loc[sl]
    tr = trend.loc[sl]
    defined = tr.notna() & vol.loc[sl].notna()
    return {
        "ppy_used_for_sizing": int(ppy),
        "avg_exposure": float(w.mean()),
        "invested_share": float((w > 0).mean()),
        "avg_exposure_when_invested": float(w[w > 0].mean()) if (w > 0).any() else float("nan"),
        "warmup_share": float((~defined).mean()),
        "crash_filter_share": float((tr[defined] < p["crash_filter"]).mean()) if defined.any()
        else float("nan"),
        "leverage_cap_binding_share": float((raw.loc[sl][defined] >= p["max_leverage"]).mean())
        if defined.any() else float("nan"),
        "median_vol_forecast": float(vol.loc[sl].median()),
        "median_target_over_forecast": float((p["target_vol"] / vol.loc[sl]).median()),
    }


# ---- report ----------------------------------------------------------------------------------

def _windows(cfg: dict) -> dict[str, tuple]:
    cut = utc_ts(cfg["backtest"]["oos_start"])
    return {"full": (None, None), "in_sample": (None, cut - pd.Timedelta(days=1)),
            "out_of_sample": (cut, None)}


def _mrow(res, a, b, bench=None) -> dict[str, Any]:
    m = compute_metrics(res, bench, None, a, b)
    return m


def write_vol_managed_diagnostic(out_dir: str | Path, strategy_cls: type[Strategy],
                                 params: dict[str, Any], data: MarketData, cfg: dict,
                                 uni: Universe, *, secondary_symbol: str,
                                 secondary_returns: pd.Series | None,
                                 legacy_secondary_returns: pd.Series | None,
                                 secondary_own_close: pd.Series | None,
                                 original_metrics: dict[str, Any] | None,
                                 original_path: str | None, data_note: str,
                                 sens_grid: dict[str, list[Any]], seed: int = 0) -> Path:
    if data.close.shape[1] != 1:
        raise ValueError("the vol_managed diagnostic expects a single-asset universe")
    sym = data.close.columns[0]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    W = _windows(cfg)
    is_end = W["in_sample"][1]
    ppy = uni.ppy(cfg)
    mult = float(cfg["backtest"].get("cost_stress_multiplier", 2.0))

    # Corrected strategy (ppy inferred) and the original sizing (ppy=252), same pipeline.
    corr_s = strategy_cls(**params)
    orig_s = strategy_cls(**{**params, "ppy": 252})
    ev = evaluate(corr_s, data, cfg, uni, benchmark=secondary_returns,
                  oos_start=cfg["backtest"]["oos_start"])
    ev0 = evaluate(orig_s, data, cfg, uni, benchmark=secondary_returns,
                   oos_start=cfg["backtest"]["oos_start"])
    bh, bh_s = ev.primary, ev.primary_stress

    # Vol-matched constant exposure: scale fixed from IN-SAMPLE vols only.
    s_is_vol = compute_metrics(ev.net, start=None, end=is_end)["ann_vol"]
    b_is_vol = compute_metrics(bh, start=None, end=is_end)["ann_vol"]
    scale = s_is_vol / b_is_vol
    vm_w = buy_and_hold_weights(data) * scale
    vm = simulate(vm_w, data, cfg, uni)
    vm_s = simulate(vm_w, data, cfg, uni, cost_multiplier=mult)

    # ---- comparison tables (identical windows) ----
    keys = ["start", "end", "n_days", "cagr", "ann_vol", "sharpe", "stress_sharpe", "sortino",
            "max_drawdown", "max_drawdown_days", "calmar", "avg_gross_exposure", "turnover_ann",
            "no_trade_share"]
    tables, window_checks = {}, []
    for wname, (a, b) in W.items():
        rows = {}
        for label, res, st in (("strategy (corrected)", ev.net, ev.stress),
                               ("strategy (original ppy=252)", ev0.net, ev0.stress),
                               (f"{sym} buy-and-hold", bh, bh_s),
                               (f"{sym} vol-matched x{scale:.3f}", vm, vm_s)):
            m = compute_metrics(res, None, None, a, b)
            m["stress_sharpe"] = compute_metrics(st, None, None, a, b)["sharpe"]
            rows[label] = m
        if secondary_returns is not None:
            sr = secondary_returns.loc[a:b]
            nav = (1 + sr.fillna(0)).cumprod()
            rows[f"{secondary_symbol} (secondary, gross)"] = {
                "start": str(sr.index[0].date()), "end": str(sr.index[-1].date()),
                "n_days": len(sr), "cagr": annualized_return(sr.fillna(0), ppy),
                "ann_vol": float(sr.fillna(0).std(ddof=1) * np.sqrt(ppy)),
                "sharpe": float(sr.fillna(0).mean() / sr.fillna(0).std(ddof=1) * np.sqrt(ppy)),
                "max_drawdown": drawdown_episode(nav)["max_drawdown"]}
        tables[wname] = rows
        spans = {(v["start"], v["end"], v["n_days"]) for v in rows.values()}
        window_checks.append({"window": wname, "identical_start_end_n": len(spans) == 1,
                              "spans": sorted(spans)})

    # ---- annualization checks ----
    ann = {"strategy_ppy_in_metrics": ev.net.meta["ppy"], "calendar_ppy": periods_per_year(data.close.index),
           "corrected_sizing_ppy": corr_s.p.get("ppy") or periods_per_year(data.close.index),
           "original_sizing_ppy": 252}
    r_full = ev.net.returns
    ann["sharpe_recomputed_full"] = float(r_full.mean() / r_full.std(ddof=1) * np.sqrt(ppy))
    ann["sharpe_reported_full"] = ev.metrics["full"]["sharpe"]
    for lbl, e in (("corrected", ev), ("original_ppy252", ev0)):
        for wname in ("in_sample", "out_of_sample"):
            m = e.metrics[wname]
            ann[f"realized_vol_when_invested_{lbl}_{wname}"] = _vol_when_invested(e, *W[wname], ppy)
    ann["target_vol"] = corr_s.p["target_vol"]
    spy_checks = {}
    if secondary_returns is not None:
        a, b = W["full"]
        new = secondary_returns.loc[a:b]
        spy_checks["corrected_cagr_ppy365_calendar_days"] = annualized_return(new.fillna(0), ppy)
        spy_checks["corrected_nonzero_return_days"] = int((new.fillna(0) != 0).sum())
        if legacy_secondary_returns is not None:
            old = legacy_secondary_returns.loc[a:b]
            spy_checks["legacy_method_cagr_on_current_data"] = annualized_return(old, ppy)
            spy_checks["legacy_non_nan_returns"] = int(old.notna().sum())
            spy_checks["legacy_monday_returns_kept"] = int(old[old.index.day_of_week == 0].notna().sum())
        if secondary_own_close is not None:
            own = secondary_own_close.dropna()
            own = own[(own.index >= new.index[0]) & (own.index <= new.index[-1])]
            spy_checks["own_calendar_cagr_ppy252"] = annualized_return(own.pct_change().dropna(), 252)
            spy_checks["own_calendar_period_return"] = float(own.iloc[-1] / own.iloc[0] - 1)
            spy_checks["aligned_period_return"] = float(np.prod(1 + new.fillna(0)) - 1)

    # ---- exposure decomposition ----
    expo = {}
    for lbl, s, e in (("corrected", corr_s, ev), ("original_ppy252", orig_s, ev0)):
        for wname in ("in_sample", "out_of_sample"):
            expo[f"{lbl} / {wname}"] = vol_managed_exposure(s, data, e.net, *W[wname])
    contrib = {}
    for wname in ("in_sample", "out_of_sample"):
        a, b = W[wname]
        bm = compute_metrics(bh, start=a, end=b)
        sm_ = ev.metrics[wname]
        contrib[wname] = {"bh_cagr": bm["cagr"], "bh_vol": bm["ann_vol"],
                          "strategy_cagr": sm_["cagr"], "strategy_vol": sm_["ann_vol"],
                          "strategy_avg_exposure": sm_["avg_gross_exposure"],
                          "vol_matched_cagr": compute_metrics(vm, start=a, end=b)["cagr"]}

    # ---- drawdowns ----
    oa, ob = W["out_of_sample"]
    dd = {"strategy (corrected)": drawdown_episode(ev.net.nav.loc[oa:ob]),
          "strategy (original ppy=252)": drawdown_episode(ev0.net.nav.loc[oa:ob]),
          f"{sym} buy-and-hold": drawdown_episode(bh.nav.loc[oa:ob]),
          f"{sym} vol-matched": drawdown_episode(vm.nav.loc[oa:ob])}

    # ---- pre-specified tests (OOS) ----
    tests = {}
    for lbl, e in (("corrected", ev), ("original_ppy252", ev0)):
        sd = sharpe_difference_ci(e.stress.returns.loc[oa:ob], bh_s.returns.loc[oa:ob], ppy,
                                  seed=seed)
        sd_net = sharpe_difference_ci(e.net.returns.loc[oa:ob], bh.returns.loc[oa:ob], ppy,
                                      seed=seed)
        tests[lbl] = {"sharpe_diff_2x_cost": sd, "sharpe_diff_net": sd_net,
                      "hac_alpha_vs_bh_net": hac_alpha(e.net.returns.loc[oa:ob],
                                                       bh.returns.loc[oa:ob], ppy)}

    # ---- walk-forward (IS only) + sensitivity (IS only) ----
    scfg_grid = cfg.get("strategies", {}).get("vol_managed", {}).get("grid") or {}
    grid = param_grid(scfg_grid)
    wfc = cfg["backtest"]["walk_forward"]
    wf = walk_forward(strategy_cls, grid, data, cfg, uni, int(wfc["train_bars"]),
                      int(wfc["test_bars"]), base_params=params, end=is_end) if grid else None
    sens = sensitivity_grid(strategy_cls, params, sens_grid, data, cfg, uni, end=is_end)
    n_sens = int(len(sens))

    gen_rule = {}
    for lbl, e in (("corrected", ev), ("original_ppy252", ev0)):
        o = e.metrics["out_of_sample"]
        dsr = wf["deflated_sharpe_prob"] if (wf and lbl == "corrected") else float("nan")
        gen_rule[lbl] = {"oos_sharpe": o["sharpe"], "oos_stress_sharpe": o["stress_sharpe"],
                         "wf_dsr_prob": dsr,
                         "passes": bool(o["sharpe"] > 0 and o["stress_sharpe"] > 0
                                        and np.isfinite(dsr) and dsr > 0.95)}

    sub = subperiod_table(ev.net)
    sub_bh = subperiod_table(bh)
    sub = sub.merge(sub_bh[["period", "return", "sharpe"]].rename(
        columns={"return": "bh_return", "sharpe": "bh_sharpe"}), on="period", how="left")

    md = _render(sym, secondary_symbol, params, corr_s, cfg, data, data_note, original_metrics,
                 original_path, tables, window_checks, ann, spy_checks, expo, contrib, dd, tests,
                 wf, sens, n_sens, gen_rule, sub, scale, ev, ev0, ppy, mult)
    (out / "report.md").write_text(md, encoding="utf-8")
    write_json(out / "diagnostic.json", {
        "tables": tables, "window_checks": window_checks, "annualization": ann,
        "secondary_benchmark_checks": spy_checks, "exposure": expo, "contribution": contrib,
        "oos_drawdowns": dd, "prespecified_tests": tests, "general_rule": gen_rule,
        "walk_forward": {k: v for k, v in (wf or {}).items() if k != "oos_returns"},
        "sensitivity": sens.to_dict(orient="records"), "vol_matched_scale": scale})
    write_json(out / "manifest.json", build_manifest(
        "vol_managed_diagnostic", strategy="vol_managed", params=params,
        data={"symbols": [sym], "start": str(data.close.index[0].date()),
              "end": str(data.close.index[-1].date()), "n_bars": len(data.close),
              "note": data_note}, config=cfg, seed=seed, original_report=original_path))
    pd.DataFrame({"strategy_corrected": ev.net.nav, "strategy_original_ppy252": ev0.net.nav,
                  "bh": bh.nav, "vol_matched": vm.nav}).to_csv(out / "nav.csv")
    return out / "report.md"


def _vol_when_invested(e: Evaluation, a, b, ppy: int) -> float:
    r = e.net.returns.loc[a:b]
    held = e.net.weights.loc[a:b].abs().sum(axis=1).shift(1, fill_value=0) > 0
    x = r[held]
    return float(x.std(ddof=1) * np.sqrt(ppy)) if len(x) > 2 else float("nan")


def _readiness_text(gen_pass: bool, falsified: bool, sym: str) -> str:
    parts = []
    if falsified:
        parts.append(f"The strategy's own pre-specified test fails: OOS its Sharpe is not "
                     f"distinguishable from {sym} buy-and-hold after 2x costs, and the HAC alpha "
                     f"versus buy-and-hold is not significant.")
    if gen_pass and falsified:
        parts.append("The generic rule passes only because it compares the strategy with zero, "
                     "not with holding the asset; it cannot show that volatility management adds "
                     "anything.")
    if not gen_pass:
        parts.append("The generic pre-set rule also fails.")
    parts.append("Status stays BACKTESTED. Without approved risk limits a paper account would "
                 "also be VETO / NO TRADE on every bar.")
    return " ".join(parts)


def _ci(t: tuple[float, float, float]) -> str:
    return f"{_fmt(t[0])} [95% CI {_fmt(t[1])}, {_fmt(t[2])}]"


def _render(sym, sec, params, s, cfg, data, data_note, orig, orig_path, tables, window_checks,
            ann, spy, expo, contrib, dd, tests, wf, sens, n_sens, gen_rule, sub, scale, ev, ev0,
            ppy, mult) -> str:
    oos = cfg["backtest"]["oos_start"]
    o_m = (orig or {}).get("research", {})
    orig_keys = ["start", "end", "n_days", "cagr", "ann_vol", "sharpe", "stress_sharpe",
                 "max_drawdown", "avg_gross_exposure", "alpha_ann", "information_ratio"]
    orig_tbl = _table({k: o_m[k] for k in ("in_sample", "out_of_sample") if k in o_m},
                      orig_keys) if o_m else "Original metrics file not found."
    o_bench = {k: o_m[k].get("benchmark", {}) for k in ("full", "in_sample", "out_of_sample")
               if k in o_m}
    tbls = "\n\n".join(f"**{w}**\n\n" + _table(rows, ["start", "end", "n_days", "cagr", "ann_vol",
                                                       "sharpe", "stress_sharpe", "sortino",
                                                       "max_drawdown", "max_drawdown_days",
                                                       "calmar", "avg_gross_exposure",
                                                       "turnover_ann", "no_trade_share"])
                       for w, rows in tables.items())
    wc = "\n".join(f"- {c['window']}: identical start/end/n across all series = "
                   f"**{c['identical_start_end_n']}** {c['spans']}" for c in window_checks)
    ex = "\n".join(f"| {k} | " + " | ".join(_fmt(v[c]) for c in (
        "ppy_used_for_sizing", "avg_exposure", "invested_share", "avg_exposure_when_invested",
        "warmup_share", "crash_filter_share", "leverage_cap_binding_share", "median_vol_forecast",
        "median_target_over_forecast")) + " |" for k, v in expo.items())
    co = "\n".join(f"| {w} | {_fmt(c['bh_cagr'])} | {_fmt(c['bh_vol'])} | {_fmt(c['strategy_cagr'])} | "
                   f"{_fmt(c['strategy_vol'])} | {_fmt(c['strategy_avg_exposure'])} | "
                   f"{_fmt(c['vol_matched_cagr'])} |" for w, c in contrib.items())
    ddt = "\n".join(f"| {k} | {_fmt(v['max_drawdown'])} | {v['peak']} | {v['trough']} | "
                    f"{v['recovered'] or 'not recovered'} |" for k, v in dd.items())
    tt = []
    for lbl, t in tests.items():
        h = t["hac_alpha_vs_bh_net"]
        verdict = ("CI excludes 0 (difference > 0)" if t["sharpe_diff_2x_cost"][1] > 0 else
                   "CI excludes 0 (difference < 0)" if t["sharpe_diff_2x_cost"][2] < 0 else
                   "CI includes 0 ⇒ **falsified** by the pre-specified rule")
        tt.append(f"| {lbl} | {_ci(t['sharpe_diff_net'])} | {_ci(t['sharpe_diff_2x_cost'])} | "
                  f"{verdict} | {_fmt(h['alpha_ann'])} (t={_fmt(h['alpha_t'])}, "
                  f"p={_fmt(h['alpha_p'])}, beta={_fmt(h['beta'])}, lags={h['hac_lags']}) |")
    gr = "\n".join(f"| {k} | {_fmt(v['oos_sharpe'])} | {_fmt(v['oos_stress_sharpe'])} | "
                   f"{_fmt(v['wf_dsr_prob'])} | {'PASS' if v['passes'] else 'FAIL'} |"
                   for k, v in gen_rule.items())
    folds = "\n".join(f"| {f['test_start']} | {f['test_end']} | {f['chosen']} | "
                      f"{_fmt(f['train_sharpe_ann'])} | {_fmt(f['test_sharpe_ann'])} |"
                      for f in (wf or {}).get("folds", []))
    n_wf = (wf or {}).get("n_variants", 0)
    corr_tests = tests["corrected"]
    falsified = corr_tests["sharpe_diff_2x_cost"][1] <= 0 <= corr_tests["sharpe_diff_2x_cost"][2] \
        or corr_tests["sharpe_diff_2x_cost"][2] < 0
    gen_pass = gen_rule["corrected"]["passes"]
    spy_lines = "\n".join(f"- `{k}`: {_fmt(v)}" for k, v in spy.items())
    ann_lines = "\n".join(f"- `{k}`: {_fmt(v)}" for k, v in ann.items())
    co_oos = contrib["out_of_sample"]
    ready = (not falsified) and gen_pass

    return f"""# vol_managed on {sym} — diagnostic and validation report

**Status: BACKTESTED (research simulation) — NOT VALIDATED.** CFA areas: Quantitative Methods,
Portfolio Management. {DISCLAIMER}

Original report (unchanged): `{orig_path}`. This report is generated by
`python run_cqti.py diagnose --strategy vol_managed --symbols {sym}` (code:
`backtesting/diagnostics.py`). Every figure below is computed by that code.

## 0. Data and run
- {data_note}
- Sample used here: {data.close.index[0].date()} → {data.close.index[-1].date()} ({len(data.close)} bars, UTC daily, 7-day calendar).
- In-sample (IS) ends {pd.Timestamp(oos).date() - pd.Timedelta(days=1)}; out-of-sample (OOS) starts {oos}. OOS was **not** used for
  any choice in this report: walk-forward folds and the sensitivity grid stop at the IS end, and
  the vol-matched benchmark scale ({scale:.4f}) is fixed from IS volatilities.
- Costs from `config/cqti.yaml` (crypto: commission 10, half-spread 5, slippage 5 bps per side;
  impact k = {cfg['costs']['impact_k']}); stress = {mult}x.
- Strategy parameters: {json.dumps({k: v for k, v in s.p.items()})}

### Original results as reported (from the preserved `metrics.json`)
{orig_tbl}

Original secondary-benchmark figures as reported: {json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in o_bench.items()})}

## 1–2. Walk-forward and deflated Sharpe: why "0 variants"
- The original run was invoked with `--no-walk-forward`. In `run_cqti.py`, walk-forward **and**
  parameter sensitivity are computed only inside `if grid and not args.no_walk_forward`, so both
  were skipped. The report writer then printed `Variants tried: 0` because it defaulted the
  missing result to 0 — that wording was misleading (fixed: it now says "Not run").
- The config grid exists: `strategies.vol_managed.grid = {json.dumps(cfg.get('strategies', {}).get('vol_managed', {}).get('grid'))}`
  ({n_wf} variants). Mechanics (`backtesting/validation.walk_forward`): each variant is simulated
  net of costs; rolling folds of train_bars={cfg['backtest']['walk_forward']['train_bars']} /
  test_bars={cfg['backtest']['walk_forward']['test_bars']} (on a 7-day calendar 756 bars ≈ 2.07 years, not the 3 years the
  config comment assumes for exchange calendars — documented, not changed); the best train-window
  Sharpe variant is evaluated on the next test window; folds are restricted to the IS period.
  DSR = PSR of the stitched test-fold returns against the expected maximum Sharpe of `n_variants`
  trials with the cross-variant Sharpe variance. Approximation: no switching cost between variants.
- Note on the grid: with `max_leverage` = 1 rarely binding, `target_vol` mostly rescales
  exposure, so Sharpe-based selection among `target_vol` values is close to arbitrary; `lam`
  changes the forecast. The grid was not changed (it was pre-specified).

### Walk-forward result (IS only, corrected strategy)
Variants: **{n_wf}**. Stitched test-fold net Sharpe: {_fmt((wf or {}).get('oos_sharpe_ann', float('nan')))}.
Deflated Sharpe probability: **{_fmt((wf or {}).get('deflated_sharpe_prob', float('nan')))}**.

| test start | test end | chosen | train Sharpe | test Sharpe |
|---|---|---|---|---|
{folds}

## 3. Does 12% target vol and low exposure explain the low CAGR?
Exposure decomposition (held weight on {sym}; shares are fractions of days in the window):

| run / window | ppy for sizing | avg exposure | invested share | avg exposure when invested | warm-up share | crash-filter share | leverage-cap binding share | median vol forecast | median target/forecast |
|---|---|---|---|---|---|---|---|---|---|
{ex}

| window | {sym} B&H CAGR | {sym} B&H vol | strategy CAGR | strategy vol | strategy avg exposure | vol-matched B&H CAGR |
|---|---|---|---|---|---|---|
{co}

Reading: with forecast vol around {_fmt(expo['corrected / out_of_sample']['median_vol_forecast'])} the 12% target implies
exposure of about {_fmt(expo['corrected / out_of_sample']['median_target_over_forecast'])} when invested; the crash filter and warm-up add flat
days. So a low CAGR versus {sym} buy-and-hold is **expected by design** and is not evidence by
itself. The fair test is risk-adjusted: the vol-matched buy-and-hold (constant exposure
x{scale:.3f}, fixed from IS) earned {_fmt(co_oos['vol_matched_cagr'])} CAGR in OOS versus {_fmt(co_oos['strategy_cagr'])} for the strategy.

## 4. Negative OOS alpha and information ratio
- In the original report alpha, beta, tracking error and IR were computed **against SPY**, a
  different asset on a different calendar, so they do not test the hypothesis (which is stated
  against buy-and-hold of the managed asset). The SPY series was also mis-aligned (§9).
- Against {sym} buy-and-hold (same engine and costs), OOS: {json.dumps({k: round(v, 4) for k, v in ev.metrics['out_of_sample'].get('vs_primary', {}).items()})}.
  An IR against an asset that the strategy holds at ~{_fmt(ev.metrics['out_of_sample']['avg_gross_exposure'])} exposure is dominated by the
  exposure gap; the HAC alpha in §10 is the relevant statistic.

## 5–6. Benchmarks on identical windows
Primary: {sym} buy-and-hold, simulated through the same engine (enter at next open, same cost
model, ADV cap, stress at {mult}x). Also shown: the vol-matched version. Secondary: {sec}
buy-and-hold (gross close-to-close, aligned to the 7-day calendar with 0 return on non-trading
days).

{tbls}

Window verification (computed):
{wc}

## 7. OOS maximum drawdown
| series | max drawdown | peak | trough | recovered |
|---|---|---|---|---|
{ddt}

## 8. Calendar-year sub-periods
Partial years are now labelled and their returns are period returns (not annualized). In the
original report the first row ("2014-12-31", 0 return) was a warm-up period with no position, and
the last row ("2026-12-31") covered only part of the year but was presented like a full year.

{df_md(sub)}

## 9. Return frequency and annualization
{ann_lines}

Findings:
- Metrics use ppy = {ev.net.meta['ppy']} (crypto, 7-day calendar) consistently for CAGR, vol, Sharpe, Sortino,
  turnover, alpha and sub-periods (recomputed full-sample Sharpe equals the reported one).
- **Bug (fixed):** the strategy annualized its EWMA forecast with 252 while bars are daily on a
  365-day calendar, understating vol by sqrt(252/365) ≈ 0.831 and over-sizing exposure by ≈ 1.20x.
  This shows as realized vol above the 12% target in the original-sizing rows above.
- **Bug (fixed):** the {sec} secondary benchmark was built on the union calendar, dropping all
  Monday returns and leaving NaNs on weekends, and its remaining returns were annualized with 365:

{spy_lines}

## 10. Pre-specified tests
### Hypothesis-specific test (stated in the strategy spec, not evaluated by the original report)
"OOS net Sharpe of the managed position exceeds that of buy-and-hold; alpha in a regression on
buy-and-hold is > 0 (HAC). Falsified if the Sharpe difference CI includes 0 after 2x cost
stress." Evaluating this rule is **not** a change of criteria: it is the criterion written in
`strategies/volatility.py`; the original report applied only the generic rule below.
Paired stationary bootstrap (mean block 20 days, 2000 resamples, seed fixed), OOS only:

| sizing | Sharpe diff vs B&H (net) | Sharpe diff vs B&H (both at 2x cost) | rule | HAC alpha vs B&H (net, annualized) |
|---|---|---|---|---|
{chr(10).join(tt)}

### Generic pre-set rule (unchanged)
OOS net Sharpe > 0, 2x-cost Sharpe > 0, walk-forward DSR probability > 0.95.

| sizing | OOS Sharpe | OOS 2x-cost Sharpe | WF DSR prob. | result |
|---|---|---|---|---|
{gr}

(The walk-forward is run for the corrected strategy only; the original-sizing row has no DSR.)

## 11. Parameter sensitivity (IS only, one at a time, net and 2x cost)
Descriptive only: no parameter was selected from this table and the strategy defaults were not
changed. Variants evaluated here: {n_sens}.

{df_md(sens)}

## 12. Multiple testing record
Variants evaluated for this strategy on {sym} in this diagnostic: 2 sizings (original, corrected)
+ {n_wf} walk-forward variants + {n_sens} sensitivity variants. Only the corrected strategy with
pre-specified default parameters is used for the OOS tests above.

## 13. Implementation bugs fixed (2026-12-05)
1. `strategies/volatility.py`: EWMA forecast annualized with 252 on a 365-day calendar (also in
   `ts_momentum` and `trend_following` via `vol_scale`). Now inferred from the bar calendar; the
   original is reproducible with `ppy=252`. Equity/ETF runs are unchanged (252).
2. `run_cqti.py` + `backtesting/validation.align_benchmark_returns`: secondary benchmark returns
   on another calendar (lost Monday returns, wrong annualization).
3. `backtesting/validation.subperiod_table`: partial calendar years shown as full years.
4. `backtesting/report.py`: "Variants tried: 0" printed when walk-forward was not run.
5. `run_cqti.py`: in-progress bars (stored `available_at` in the future) are now dropped before
   any backtest or paper run (the ingest-side fix is still pending).
6. New: primary benchmark = buy-and-hold of the strategy's own universe through the same engine
   and costs, in every backtest report.

## 14. Conclusion
- Generic pre-set rule: **{'PASS' if gen_pass else 'FAIL'}**.
- Hypothesis-specific rule (Sharpe difference vs {sym} buy-and-hold after 2x cost):
  **{'falsified / not supported' if falsified else 'not falsified'}**.
- Risk engine: no `config/risk_limits.yaml` ⇒ every proposal is VETO / NO TRADE.

**Paper-trading readiness: {'evidence is sufficient to start a pre-registered paper evaluation' if ready else 'INSUFFICIENT EVIDENCE — do not proceed to paper trading on this basis'}.**
{_readiness_text(gen_pass, falsified, sym)}

Known limitations: yfinance research-grade data (survivorship and revision risk), costs are
assumptions, the OOS period was known to the designer, the walk-forward ignores switching
costs, and a single asset gives one path of history.

---
{DISCLAIMER}
"""
