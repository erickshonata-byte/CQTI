"""Multi-strategy research evaluation (research and simulation only).

PRE-SPECIFIED RULES (fixed in code on 2026-12-05 before the comparison was run):

Each run = one strategy on one universe, identical IS/OOS boundary (`backtest.oos_start`).
Walk-forward folds and the sensitivity grid use in-sample data only; the OOS period is used
only to compute the tests below, never to choose parameters. Strategy defaults are not changed.

Own falsification test = the test written in each strategy's `spec.hypothesis`, evaluated on
OOS data (see `own_test`). Classification of a run:

* REJECTED — look-ahead audit fails, OR OOS 2x-cost net Sharpe <= 0, OR the strategy's own
  falsification condition is met.
* BACKTESTED (screen passed) — not rejected AND OOS net Sharpe > 0 AND OOS 2x-cost Sharpe > 0
  AND walk-forward deflated-Sharpe probability > 0.95 AND own test passed AND the universe is
  not hindsight-selected. Candidate for pre-registered validation only.
* INSUFFICIENT EVIDENCE — neither of the above (e.g. own test inconclusive, DSR <= 0.95,
  hindsight-biased universe).
* VALIDATED — never assigned by this code: CLAUDE.md §6/§15 require criteria pre-registered
  before the OOS data were seen and an independent risk-manager review. The 2021+ OOS period
  was known to the designer, so it cannot validate anything.

Ranking (evidence first, not CAGR): classification tier (BACKTESTED > INSUFFICIENT EVIDENCE >
REJECTED), then robustness score = mean of [WF DSR probability, share of IS sensitivity variants
with positive 2x-cost Sharpe, share of complete OOS calendar years with positive return], then
OOS 2x-cost Sharpe.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cqti.research.features import momentum, zscore
from cqti.research.signals import (cross_sectional_rank, forward_returns,
                                   information_coefficient)
from cqti.research.stats import hac_mean_test, stationary_bootstrap_ci
from strategies.base import MarketData, Strategy

from .diagnostics import hac_alpha, sharpe_difference_ci
from .metrics import compute_metrics
from .validation import (Evaluation, Universe, evaluate, lookahead_audit, param_grid,
                         sensitivity_grid, subperiod_table, utc_ts, walk_forward)

TIERS = {"BACKTESTED": 0, "INSUFFICIENT EVIDENCE": 1, "REJECTED": 2}


# ---- helpers for the own tests ------------------------------------------------------------

def _rebalance_dates(index: pd.Index, start: pd.Timestamp, step: int) -> pd.Index:
    """Non-overlapping evaluation dates from `start`, every `step` bars, with a full forward
    window inside the sample."""
    pos = np.flatnonzero(index >= start)
    pos = pos[pos + step < len(index)][::step]
    return index[pos]


def _round_trip_cost(cfg: dict, asset_class: str) -> float:
    c = cfg["costs"]
    per_side = (c["commission_bps"][asset_class] + c["half_spread_bps"][asset_class]
                + c["slippage_bps"][asset_class]) / 1e4
    return 2 * per_side


def own_test(strategy: Strategy, data: MarketData, ev: Evaluation, cfg: dict, uni: Universe,
             oos: pd.Timestamp, boot: dict[str, Any], seed: int) -> dict[str, Any]:
    """The falsification test stated in the strategy's hypothesis, on OOS data.
    Returns {'test', 'passed', 'falsified', 'detail'}; 'falsified' False with 'passed' False
    means inconclusive (not significant either way)."""
    name, p = strategy.name, strategy.p
    px = data.close
    ppy = ev.net.meta["ppy"]
    o_net = ev.net.returns.loc[oos:]
    m_oos = ev.metrics["out_of_sample"]
    nb, mb = int(boot["n_boot"]), float(boot["mean_block"])

    if name == "ts_momentum":
        h = int(p["rebalance_every"])
        dates = _rebalance_dates(px.index, oos, h)
        sig = np.sign(momentum(px, p["lookback"], p["skip"]))
        s = (sig * forward_returns(px, h)).loc[dates].mean(axis=1).dropna()
        t = hac_mean_test(s)
        passed = bool(m_oos["sharpe"] > 0 and t.t_stat >= 2)
        return {"test": "OOS net Sharpe > 0 and HAC t-stat of sign-momentum predictive return "
                        f">= 2 (monthly, {h}-bar non-overlapping)",
                "passed": passed, "falsified": not passed,
                "detail": {"oos_net_sharpe": m_oos["sharpe"], "pred_mean": t.mean,
                           "hac_t": t.t_stat, "p": t.p_value, "n_months": t.n}}

    if name == "xs_momentum":
        h = int(p["rebalance_every"])
        dates = _rebalance_dates(px.index, oos, h)
        ic = information_coefficient(momentum(px, p["lookback"], p["skip"]),
                                     forward_returns(px, h), int(p["min_names"]), dates=dates,
                                     skip_constant=True)
        t = hac_mean_test(ic)
        bh = ev.metrics["out_of_sample"]["primary_benchmark"]["cagr"]
        spread = m_oos["cagr"] - bh
        sig_pos = bool(t.mean > 0 and t.p_value < 0.05)
        passed = bool(sig_pos and spread > 0)
        return {"test": "OOS mean rank IC significantly > 0 (HAC, p<0.05) and net spread > 0 "
                        "(approximated by long-only top bucket net CAGR minus equal-weight B&H "
                        "net CAGR, because the implementation is long-only)",
                "passed": passed, "falsified": not passed,
                "detail": {"mean_ic": t.mean, "hac_t": t.t_stat, "p": t.p_value, "n": t.n,
                           "net_spread_cagr": spread}}

    if name == "trend_following":
        est, lo, hi = sharpe_difference_ci(o_net, ev.primary.returns.loc[oos:], ppy, nb, mb,
                                           seed, alpha=0.10)
        passed = bool(lo > 0)
        return {"test": "OOS net Sharpe difference vs buy-and-hold > 0 with 90% bootstrap CI",
                "passed": passed, "falsified": not passed,
                "detail": {"sharpe_diff": est, "ci90_lo": lo, "ci90_hi": hi}}

    if name == "mean_reversion":
        z = zscore(px, p["window"])
        h = 5
        fwd = forward_returns(px, h)
        cost = pd.Series({c: _round_trip_cost(cfg, uni.asset_class[c]) for c in px.columns})
        ev_mask = (z.abs() > p["entry_z"])
        y = (-np.sign(z) * fwd).sub(cost, axis=1).where(ev_mask)
        s = y.loc[oos:].mean(axis=1).dropna()
        t = hac_mean_test(s, lags=h)
        passed = bool(t.mean > 0 and t.p_value < 0.05)
        return {"test": "OOS mean post-signal 5-day return (sign-adjusted, net of round-trip "
                        "cost) significantly > 0 (HAC, p<0.05)",
                "passed": passed, "falsified": not passed,
                "detail": {"mean": t.mean, "hac_t": t.t_stat, "p": t.p_value,
                           "n_signal_days": t.n}}

    if name == "pairs_stat_arb":
        held = ev.net.weights.abs().sum(axis=1).shift(1, fill_value=0) > 0
        r = o_net[held.loc[oos:]]
        if len(r) < 20:
            return {"test": "OOS net P&L of signalled trades > 0 (bootstrap CI)",
                    "passed": False, "falsified": False,
                    "detail": {"n_days_in_trade": int(len(r)),
                               "note": "too few OOS trade days to test"}}
        est, lo, hi = stationary_bootstrap_ci(r, lambda x: float(np.sum(x)), n_boot=nb,
                                              mean_block=mb, seed=seed)
        passed = bool(lo > 0)
        return {"test": "OOS net P&L of signalled trades > 0 (95% stationary-bootstrap CI)",
                "passed": passed, "falsified": bool(hi < 0) or not passed,
                "detail": {"sum_net_return": est, "ci_lo": lo, "ci_hi": hi,
                           "n_days_in_trade": int(len(r))}}

    if name == "factor_mom_lowvol":
        h = int(p["rebalance_every"])
        r = px.pct_change(fill_method=None)
        mom = momentum(px, p["mom_lookback"], p["mom_skip"])
        vol = r.rolling(p["vol_window"]).std(ddof=1)
        both = mom.notna() & vol.notna()
        score = (p["w_mom"] * cross_sectional_rank(mom.where(both))
                 + p["w_lowvol"] * cross_sectional_rank((-vol).where(both)))
        dates = _rebalance_dates(px.index, oos, h)
        ic = information_coefficient(score, forward_returns(px, h), int(p["min_names"]),
                                     dates=dates, skip_constant=True)
        a = hac_alpha(o_net, ev.primary.returns.loc[oos:], ppy)
        passed = bool(ic.mean() > 0 and a["alpha_ann"] > 0 and a["alpha_p"] < 0.05)
        return {"test": "OOS composite rank IC > 0 and net alpha vs equal-weight universe > 0 "
                        "(HAC, p<0.05)",
                "passed": passed, "falsified": not passed,
                "detail": {"mean_ic": float(ic.mean()), "n_ic": int(len(ic)), **a}}

    if name == "vol_managed":
        est, lo, hi = sharpe_difference_ci(ev.stress.returns.loc[oos:],
                                           ev.primary_stress.returns.loc[oos:], ppy, nb, mb,
                                           seed)
        a = hac_alpha(o_net, ev.primary.returns.loc[oos:], ppy)
        passed = bool(lo > 0 and a["alpha_ann"] > 0 and a["alpha_p"] < 0.05)
        return {"test": "OOS Sharpe difference vs buy-and-hold after 2x costs: 95% CI excludes 0 "
                        "(positive); HAC alpha vs buy-and-hold > 0 (p<0.05)",
                "passed": passed, "falsified": not passed,
                "detail": {"sharpe_diff_2x": est, "ci_lo": lo, "ci_hi": hi, **a}}

    return {"test": "none defined", "passed": False, "falsified": False, "detail": {}}


def classify(lookahead_ok: bool, oos: dict[str, Any], dsr: float, own: dict[str, Any],
             hindsight: bool) -> tuple[str, list[str]]:
    """Apply the pre-specified rules in the module docstring. Returns (label, reasons)."""
    reasons = []
    if not lookahead_ok:
        reasons.append("look-ahead audit FAILED")
    if not oos["stress_sharpe"] > 0:
        reasons.append(f"OOS 2x-cost Sharpe {oos['stress_sharpe']:.3f} <= 0")
    if own["falsified"]:
        reasons.append("own test FAILED (hypothesis falsified); pass condition was: " + own["test"])
    if reasons:
        return "REJECTED", reasons
    if not oos["sharpe"] > 0:
        reasons.append("OOS net Sharpe <= 0")
    if not (np.isfinite(dsr) and dsr > 0.95):
        reasons.append(f"walk-forward DSR probability {dsr:.3f} <= 0.95" if np.isfinite(dsr)
                       else "walk-forward DSR unavailable")
    if not own["passed"]:
        reasons.append("own test not passed (inconclusive)")
    if hindsight:
        reasons.append("hindsight-selected universe")
    if reasons:
        return "INSUFFICIENT EVIDENCE", reasons
    return "BACKTESTED", ["passes the pre-specified screen; still needs pre-registered "
                          "validation and independent risk review"]


def evaluate_run(strategy_cls: type[Strategy], params: dict[str, Any], scfg: dict[str, Any],
                 data: MarketData, cfg: dict, uni: Universe, secondary: pd.Series | None,
                 run: dict[str, Any], seed: int, register=None) -> dict[str, Any]:
    """Evaluate one strategy/universe run under the pre-specified rules. If `register` (a
    `cqti.research.trials.TrialRegister`) is given, every evaluated variant — walk-forward grid,
    sensitivity rows and the default run with its classification — is appended to it, and a
    register-aware DSR is added as `register_dsr` (descriptive; classification is unchanged and
    still uses the local-grid DSR fixed in the pre-specified rules)."""
    oos_s = cfg["backtest"]["oos_start"]
    oos = utc_ts(oos_s)
    is_end = oos - pd.Timedelta(days=1)
    strat = strategy_cls(**params)
    ev = evaluate(strat, data, cfg, uni, benchmark=secondary, oos_start=oos_s)
    grid_d = scfg.get("grid") or {}
    wfc = cfg["backtest"]["walk_forward"]
    wf = (walk_forward(strategy_cls, param_grid(grid_d), data, cfg, uni, int(wfc["train_bars"]),
                       int(wfc["test_bars"]), base_params=params, end=is_end) if grid_d else None)
    base = strat.p
    sgrid = scfg.get("sensitivity") or {k: sorted(set(v) | {base[k]}) for k, v in grid_d.items()}
    sens = sensitivity_grid(strategy_cls, params, sgrid, data, cfg, uni, end=is_end)
    la = lookahead_audit(strategy_cls(**params), data, int(len(data.close) * 0.8))
    own = own_test(strat, data, ev, cfg, uni, oos, cfg["comparison"]["bootstrap"], seed)
    sub = subperiod_table(ev.net)
    sub_oos = sub[(sub["complete"]) & (pd.to_datetime(sub["first_bar"]) >= pd.Timestamp(oos_s))]
    dsr = wf["deflated_sharpe_prob"] if wf else float("nan")
    label, reasons = classify(la, ev.metrics["out_of_sample"], dsr, own,
                              bool(run.get("hindsight_universe")))
    sens_pos = float((sens["stress_sharpe"] > 0).mean()) if len(sens) else float("nan")
    yrs_pos = float((sub_oos["return"] > 0).mean()) if len(sub_oos) else float("nan")
    parts = [x for x in (dsr, sens_pos, yrs_pos) if np.isfinite(x)]
    out = {"strategy": strat.name, "label": run["label"], "symbols": list(data.close.columns),
            "params": {k: v for k, v in strat.p.items()}, "ppy": ev.net.meta["ppy"],
            "sample": [str(data.close.index[0].date()), str(data.close.index[-1].date())],
            "metrics": ev.metrics, "walk_forward": {k: v for k, v in (wf or {}).items()
                                                    if k != "oos_returns"},
            "sensitivity": sens.to_dict(orient="records"), "lookahead_ok": la,
            "own_test": own, "classification": label, "reasons": reasons,
            "robustness": {"wf_dsr": dsr, "sens_positive_stress_share": sens_pos,
                           "oos_years_positive_share": yrs_pos,
                           "score": float(np.mean(parts)) if parts else float("nan")},
            "subperiods": sub.to_dict(orient="records"),
            "n_variants": 1 + (wf["n_variants"] if wf else 0) + len(sens),
            "hindsight_universe": bool(run.get("hindsight_universe"))}
    out["register_dsr"] = None
    if register is not None:
        from . import trial_log as tl
        uni_syms = list(data.close.columns)
        ppy = int(ev.net.meta["ppy"])
        common = dict(strategy=strat.name, universe=uni_syms, hypothesis=strategy_cls.spec.hypothesis,
                      benchmark=f"buy-and-hold of the run universe ({run.get('label')})",
                      cfg=cfg, data_hash=tl.data_hash(data.close))
        recs = []
        if wf:
            recs += tl.walk_forward_records(wf, base_params=dict(strat.p), ppy=ppy, **common)
        first = str(data.close.index[0].date())
        recs += tl.sensitivity_records(sens.to_dict(orient="records"), base_params=dict(strat.p),
                                       ppy=ppy, window=[first, str(is_end.date())], **common)
        recs.append(tl.main_run_record(
            source="compare", params=dict(strat.p), metrics=ev.metrics, ppy=ppy,
            oos_start=oos_s, sample=out["sample"], test_results=own, classification=label,
            **common))
        out["register_dsr"] = tl.record_and_deflate(register, recs,
                                                    wf["oos_returns"] if wf else None,
                                                    strat.name, uni_syms)
    return out


def rank_runs(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(r):
        rb = r["robustness"]["score"]
        ss = r["metrics"]["out_of_sample"]["stress_sharpe"]
        return (TIERS[r["classification"]], -(rb if np.isfinite(rb) else -1),
                -(ss if np.isfinite(ss) else -99))
    return sorted(results, key=key)


# ---- report ---------------------------------------------------------------------------------

def _f(v: Any, nd: int = 3) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "n/a" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def render_report(results: list[dict[str, Any]], cfg: dict, data_checks: list[dict[str, Any]],
                  code_checks: list[str], run_note: str) -> str:
    from .report import DISCLAIMER
    ranked = rank_runs(results)
    oos = cfg["backtest"]["oos_start"]
    rid = lambda r: f"{r['strategy']} / {r['label']}"
    lines = [f"# CQTI strategy comparison — {pd.Timestamp.now(tz='UTC'):%Y-%m-%d}", "",
             "**Research simulation only. No strategy is approved for paper trading by this "
             "report.** " + DISCLAIMER, "",
             f"{run_note}", "",
             "## Method (pre-specified in `backtesting/comparison.py` before running)",
             f"- Identical boundary for every run: IS ends {pd.Timestamp(oos).date() - pd.Timedelta(days=1)}, OOS starts {oos}. "
             "IS start differs by data availability (BTC 2014-09-17, others 2010-01-04).",
             "- Net of costs from `config/cqti.yaml` (commission, half-spread, slippage, sqrt "
             "impact, borrow); 2x-cost stress for every run; next-open execution; ADV cap.",
             "- Primary benchmark: buy-and-hold of the run's own universe (equal weight, same "
             "engine and costs): BTC buy-and-hold for crypto runs, equal-weight ETF8 / "
             "STOCK5 / XOM+XLE otherwise. Secondary: SPY (gross, aligned to the run calendar).",
             "- Walk-forward (config grid) and one-at-a-time sensitivity (grid values plus the "
             "default) use IS data only. OOS is used only for the tests. Defaults unchanged.",
             "- Own test: the falsification rule written in each strategy's hypothesis.",
             "- Labels: REJECTED (look-ahead fail, OOS 2x-cost Sharpe <= 0, or own falsification "
             "met); BACKTESTED (passes every screen; candidate only); INSUFFICIENT EVIDENCE "
             "(otherwise); VALIDATED is never assigned here (needs pre-registration before the "
             "OOS data were seen plus independent risk review; the 2021+ OOS was known to the "
             "designer).", "",
             "## Data and code checks", ""]
    lines += [f"- {c}" for c in code_checks]
    lines += ["", "| symbol | stored first bar | stored last bar | rows | in-progress bars stored | "
              "used last bar |", "|---|---|---|---|---|---|"]
    lines += [f"| {d['symbol']} | {d['first']} | {d['last']} | {d['rows']} | {d['incomplete']} | "
              f"{d['used_last']} |" for d in data_checks]
    lines += ["", "## Ranking (evidence quality, then robustness, then OOS 2x-cost Sharpe)", "",
              "| rank | run | classification | own test | WF DSR | sens. positive (IS, 2x) | "
              "OOS years positive | OOS net Sharpe | OOS 2x Sharpe | B&H OOS Sharpe | OOS MaxDD | "
              "B&H OOS MaxDD |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranked, 1):
        o = r["metrics"]["out_of_sample"]
        pb = o.get("primary_benchmark", {})
        rb = r["robustness"]
        lines.append(f"| {i} | {rid(r)} | **{r['classification']}** | "
                     f"{'pass' if r['own_test']['passed'] else ('falsified' if r['own_test']['falsified'] else 'inconclusive')} | "
                     f"{_f(rb['wf_dsr'])} | {_f(rb['sens_positive_stress_share'], 2)} | "
                     f"{_f(rb['oos_years_positive_share'], 2)} | {_f(o['sharpe'])} | "
                     f"{_f(o['stress_sharpe'])} | {_f(pb.get('sharpe', np.nan))} | "
                     f"{_f(o['max_drawdown'])} | {_f(pb.get('max_drawdown', np.nan))} |")
    counts = pd.Series([r["classification"] for r in results]).value_counts().to_dict()
    # Cross-run multiple-testing check (descriptive; does not change any label)
    from cqti.research.stats import benjamini_hochberg
    pv = {rid(r): r["own_test"]["detail"].get("p", r["own_test"]["detail"].get("alpha_p"))
          for r in results}
    pv = {k: v for k, v in pv.items() if v is not None and np.isfinite(v)}
    bh = dict(zip(pv, benjamini_hochberg(list(pv.values()), q=0.05))) if pv else {}
    lines += ["", f"Counts: {counts}. VALIDATED: 0 (by design, see Method).", "",
              "Cross-run check of own-test p-values (Benjamini-Hochberg FDR 5% over the "
              f"{len(pv)} runs whose own test has a p-value; descriptive, labels unchanged): "
              + ", ".join(f"{k} p={_f(pv[k], 4)} → {'survives' if bh[k] else 'does not survive'}"
                          for k in pv) + ".", "",
              "## Performance (net unless stated; IS and OOS)", "",
              "| run | window | CAGR | gross CAGR | 2x-cost CAGR | vol | Sharpe | Sortino | "
              "2x Sharpe | MaxDD | turnover/yr | avg gross exp. | NO TRADE share | B&H CAGR | "
              "B&H Sharpe | SPY Sharpe |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ranked:
        for w in ("in_sample", "out_of_sample"):
            m = r["metrics"][w]
            pb = m.get("primary_benchmark", {})
            sb = m.get("benchmark", {})
            lines.append(f"| {rid(r)} | {w} | {_f(m['cagr'])} | {_f(m.get('cagr_gross', np.nan))} | "
                         f"{_f(m['stress_cagr'])} | {_f(m['ann_vol'])} | {_f(m['sharpe'])} | "
                         f"{_f(m['sortino'])} | {_f(m['stress_sharpe'])} | {_f(m['max_drawdown'])} | "
                         f"{_f(m['turnover_ann'], 2)} | {_f(m['avg_gross_exposure'])} | "
                         f"{_f(m['no_trade_share'])} | {_f(pb.get('cagr', np.nan))} | "
                         f"{_f(pb.get('sharpe', np.nan))} | {_f(sb.get('sharpe', np.nan))} |")
    lines += ["", "## Per-run detail", ""]
    for r in ranked:
        o = r["metrics"]["out_of_sample"]
        vp = o.get("vs_primary", {})
        wf = r["walk_forward"]
        lines += [f"### {rid(r)} — {r['classification']}",
                  f"- Universe: {', '.join(r['symbols'])}; sample {r['sample'][0]} → "
                  f"{r['sample'][1]}; ppy {r['ppy']}"
                  + ("; **hindsight-selected universe**" if r["hindsight_universe"] else ""),
                  f"- Reasons: {'; '.join(r['reasons'])}",
                  f"- Own test: {r['own_test']['test']} → "
                  f"{json_compact(r['own_test']['detail'])}",
                  f"- vs primary benchmark (OOS, net): alpha {_f(vp.get('alpha_ann', np.nan))}, "
                  f"beta {_f(vp.get('beta', np.nan))}, IR {_f(vp.get('information_ratio', np.nan))}",
                  f"- Walk-forward (IS): {wf.get('n_variants', 0)} variants, stitched test Sharpe "
                  f"{_f(wf.get('oos_sharpe_ann', np.nan))}, DSR {_f(wf.get('deflated_sharpe_prob', np.nan))}",
                  f"- Look-ahead audit: {'PASS' if r['lookahead_ok'] else 'FAIL'}; variants "
                  f"evaluated for this run: {r['n_variants']}",
                  _register_line(r.get("register_dsr")), "",
                  "IS sensitivity (one at a time; descriptive, nothing selected):", "",
                  "| param | value | default | IS Sharpe | IS 2x Sharpe | IS MaxDD | turnover/yr |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {s['param']} | {s['value']} | {'yes' if s['is_base'] else ''} | "
                  f"{_f(s['sharpe'])} | {_f(s['stress_sharpe'])} | {_f(s['max_drawdown'])} | "
                  f"{_f(s['turnover_ann'], 2)} |" for s in r["sensitivity"]]
        lines.append("")
    total = sum(r["n_variants"] for r in results)
    lines += ["## Multiple testing", "",
              f"Runs: {len(results)}. Variants evaluated in total (defaults + walk-forward grids "
              f"+ sensitivity): {total}. Each walk-forward DSR deflates only its own grid; the "
              "project-wide count above is larger, so every DSR here is optimistic.", "",
              "Trial register (`research.trial_register`): every variant above, including the "
              "rejected ones, is appended to the project-wide append-only register. The "
              "register-aware DSR per run (family = same strategy and universe; project = all "
              "recorded trials) is shown for information only. It is NOT a full multiple-testing "
              "correction (trials are correlated, Sharpe variance mixes universes and segments, "
              "trials before 2026-12-08 are missing, method not validated), and the pre-specified "
              "classification above does not use it.", "",
              "## Limitations", "",
              "- yfinance research-grade data; current-constituent universes (survivorship bias); "
              "STOCK5 is hindsight-selected.",
              "- Costs are assumptions, not calibrated. Walk-forward ignores switching costs.",
              "- Lookbacks are in bars: on the 7-day crypto calendar 252 bars ≈ 8.3 months and "
              "21 bars ≈ 3 weeks (parameters were not re-specified for crypto; documented).",
              "- One historical path per universe; OOS 2021+ was known to the designer.",
              "- No `config/risk_limits.yaml`: every risk-gated decision is VETO / NO TRADE.", "",
              "## Paper-trading position", "",
              "No strategy is approved for paper trading. A BACKTESTED label means only that the "
              "run passed this screen; moving any run forward requires a pre-registered "
              "evaluation plan, `quant-researcher` then independent `risk-manager` review "
              "(CLAUDE.md §15), and owner-approved risk limits.", "", "---", DISCLAIMER]
    return "\n".join(lines)


def _register_line(rd: dict[str, Any] | None) -> str:
    if not rd:
        return "- Trial register: not recorded for this run."
    f, p = rd["family"], rd["project"]
    return (f"- Register-aware DSR (descriptive, not a full correction): family "
            f"{_f(f['dsr_prob'])} over {f['n_distinct_trials']} distinct trials; project-wide "
            f"{_f(p['dsr_prob'])} over {p['n_distinct_trials']} distinct trials.")


def json_compact(d: dict[str, Any]) -> str:
    return "{" + ", ".join(f"{k}: {_f(v, 4)}" for k, v in d.items()) + "}"
