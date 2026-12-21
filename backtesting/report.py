"""Research report writer (CLAUDE.md §13). Every number in the report comes from the
Evaluation / walk-forward objects passed in; conclusions are rule-based, never upgraded."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.manifest import build_manifest, write_json
from strategies.base import StrategySpec

from .attribution import contribution
from .validation import Evaluation, utc_ts

DISCLAIMER = ("Results are historical simulations under stated assumptions. They are not "
              "expected future returns and not investment advice.")


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return "n/a" if not np.isfinite(v) else f"{v:.4f}"
    return str(v)


def _table(m: dict[str, dict[str, Any]], keys: list[str]) -> str:
    cols = list(m)
    out = ["| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(_fmt(m[c].get(k, float('nan'))) for c in cols) + " |")
    return "\n".join(out)


def df_md(df: pd.DataFrame) -> str:
    """Markdown table without optional dependencies."""
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(rows)


def _wf_text(wf: dict[str, Any] | None) -> str:
    if not wf:
        return ("**Not run** (`--no-walk-forward`, or no `grid` in config). No variants were "
                "evaluated, so the deflated Sharpe probability is undefined (n/a) and the "
                "pre-set success rule cannot pass. Parameter sensitivity is computed in the same "
                "step and is therefore also unavailable.")
    return (f"Variants tried: **{wf.get('n_variants', 0)}** (grid from config). Stitched "
            f"test-fold net Sharpe: {_fmt(wf.get('oos_sharpe_ann', float('nan')))}; deflated "
            f"Sharpe probability: {_fmt(wf.get('deflated_sharpe_prob', float('nan')))}. "
            "Approximation: no transition cost when switching variants between folds."
            + _register_text(wf.get("register_dsr")))


def _register_text(rd: dict[str, Any] | None) -> str:
    if not rd:
        return ""
    f, p = rd["family"], rd["project"]
    return (f" Register-aware DSR (descriptive only, NOT a full multiple-testing correction; the "
            f"success rule above still uses the local-grid DSR): strategy/universe family "
            f"{_fmt(f['dsr_prob'])} over {f['n_distinct_trials']} distinct recorded trials; "
            f"project-wide {_fmt(p['dsr_prob'])} over {p['n_distinct_trials']}. " + rd["caveat"])


def _bench_section(ev: Evaluation) -> str:
    if not any("primary_benchmark" in v for v in ev.metrics.values()):
        return "Primary benchmark: not computed."
    keys = ["cagr", "ann_vol", "sharpe", "stress_sharpe", "sortino", "max_drawdown",
            "max_drawdown_days", "calmar"]
    pb = {k: v["primary_benchmark"] for k, v in ev.metrics.items() if "primary_benchmark" in v}
    rel = {k: v.get("vs_primary", {}) for k, v in ev.metrics.items() if "primary_benchmark" in v}
    nl2 = "\n\n"
    return ("### Primary benchmark: buy-and-hold, same engine and costs (net)" + nl2
            + _table(pb, keys) + nl2 + "Strategy versus primary benchmark:" + nl2
            + _table(rel, ["alpha_ann", "beta", "tracking_error", "information_ratio",
                           "correlation"]))


def conclusion(ev: Evaluation, gated: Evaluation | None, wf: dict[str, Any] | None) -> str:
    lines = []
    if gated is not None:
        acts = gated.net.risk_log["action"].value_counts().to_dict() if len(gated.net.risk_log) else {}
        if (gated.net.weights.abs().sum(axis=1) == 0).all():
            lines.append(f"**NO TRADE.** The risk-gated run held no positions (risk decisions: "
                         f"{acts}). Reason: {gated.net.risk_log['reasons'].iloc[0] if len(gated.net.risk_log) else 'n/a'}")
        else:
            lines.append(f"Risk-gated run decisions: {acts}.")
    oos = ev.metrics.get("out_of_sample")
    dsr = wf.get("deflated_sharpe_prob") if wf else float("nan")
    if oos is None:
        lines.append("No out-of-sample period available: **insufficient evidence**.")
    elif oos["sharpe"] > 0 and oos["stress_sharpe"] > 0 and np.isfinite(dsr) and dsr > 0.95:
        lines.append("OOS net and 2x-cost Sharpe are positive and the walk-forward deflated "
                     "Sharpe probability exceeds 0.95: evidence is *consistent* with the "
                     "hypothesis. Status remains BACKTESTED until pre-registered validation "
                     "and independent risk review are completed.")
    else:
        lines.append(f"**No evidence of an edge** under the pre-set rule (OOS net Sharpe "
                     f"{_fmt(oos['sharpe'])}, 2x-cost Sharpe {_fmt(oos['stress_sharpe'])}, "
                     f"walk-forward DSR probability {_fmt(dsr)}; rule requires all > 0 and "
                     f"DSR > 0.95).")
    return "\n\n".join(lines)


def _contribution_section(ev: Evaluation, cfg: dict[str, Any]) -> str:
    """Contribution of each symbol and of costs, per period."""
    oos = utc_ts(cfg["backtest"]["oos_start"])
    cols = {}
    for name, a, z in (("in_sample", None, oos - pd.Timedelta(days=1)), ("out_of_sample", oos, None)):
        if len(ev.net.returns.loc[a:z]):
            cols[name] = contribution(ev.net, a, z)
    t = pd.DataFrame(cols)
    t.loc["total"] = t.sum()
    return df_md(t.rename_axis("item").reset_index())


def write_report(out_dir: str | Path, spec: StrategySpec, ev: Evaluation,
                 gated: Evaluation | None, wf: dict[str, Any] | None,
                 sens: pd.DataFrame | None, sub: pd.DataFrame, data_info: dict[str, Any],
                 cfg: dict[str, Any], lookahead_ok: bool, risk_message: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["start", "end", "n_days", "total_return", "cagr", "cagr_gross", "cost_drag_cagr",
            "stress_cagr", "ann_vol", "sharpe", "sharpe_gross", "stress_sharpe", "sortino",
            "max_drawdown", "max_drawdown_days", "calmar", "hit_rate_daily", "n_trades",
            "win_rate", "profit_factor", "avg_holding_bars", "turnover_ann", "avg_gross_exposure",
            "avg_net_exposure", "no_trade_share", "var95_1d", "es95_1d", "skew",
            "excess_kurtosis", "alpha_ann", "beta", "tracking_error", "information_ratio"]
    bench_rows = {k: v.get("benchmark", {}) for k, v in ev.metrics.items()}
    params = "\n".join(f"| {k} | {_fmt(ev.params.get(k))} | {p.rationale} |"
                       for k, p in spec.parameters.items())
    folds = "\n".join(f"| {f['test_start']} | {f['test_end']} | {f['chosen']} | "
                      f"{_fmt(f['train_sharpe_ann'])} | {_fmt(f['test_sharpe_ann'])} |"
                      for f in (wf or {}).get("folds", []))
    md = f"""# {spec.name} — research backtest report

**Status: BACKTESTED (research simulation) — NOT VALIDATED.**
**CFA areas:** {', '.join(spec.cfa_areas)}.
{DISCLAIMER}

## Hypothesis (pre-specified in code: `strategies/`)
{spec.hypothesis}

Pre-set success rule used below: OOS net Sharpe > 0, 2x-cost Sharpe > 0, and walk-forward
deflated-Sharpe probability > 0.95. Otherwise the conclusion is "no evidence of an edge".

## Data
- Provider: {data_info.get('provider')} (research-grade; see docs/DATA_PROVIDERS.md)
- Universe: {', '.join(data_info.get('symbols', []))}
- Sample: {data_info.get('start')} → {data_info.get('end')} ({data_info.get('n_bars')} bars)
- Primary benchmark: buy-and-hold of {', '.join(data_info.get('symbols', []))} simulated
  through the same engine (next-open fill, same cost model, same windows)
- Secondary benchmark: {data_info.get('benchmark')} buy-and-hold, gross close-to-close, on the
  strategy's calendar (0 return on days it does not trade)
- **Limitations:** current-constituent universe from yfinance ⇒ **survivorship bias**; no
  point-in-time vintages (history may have been revised); adjusted prices use Yahoo's method;
  ad-hoc market closures appear as missing sessions; costs are assumptions, not measurements.

## Method
- Rules: entry — {spec.entry_rules} Exit — {spec.exit_rules}
- Sizing: {spec.position_sizing} Stop: {spec.stop_loss} Take-profit: {spec.take_profit}
- NO TRADE conditions: {'; '.join(spec.no_trade_conditions)}
- Execution: decision at close t, fill at next open; missing open ⇒ no trade; ADV cap
  {cfg['backtest'].get('max_adv_participation')}; delisted/ended data ⇒ exit at last close.
- Costs (per side, bps): commission {cfg['costs']['commission_bps']}, half-spread
  {cfg['costs']['half_spread_bps']}, slippage {cfg['costs']['slippage_bps']}; impact k =
  {cfg['costs']['impact_k']}; short borrow {cfg['costs']['short_borrow_bps_annual']} bps/yr;
  cash rate {cfg['costs']['cash_rate_annual']}. Stress run at {cfg['backtest'].get('cost_stress_multiplier')}x.
- Look-ahead audit (future-price perturbation leaves past weights unchanged): **{'PASS' if lookahead_ok else 'FAIL'}**

### Parameters and rationale
| parameter | value | rationale |
|---|---|---|
{params}

## Results — research run (risk engine NOT applied; not a tradable result)
In-sample / out-of-sample split at {cfg['backtest'].get('oos_start')} (OOS not used for design or tuning).

{_table(ev.metrics, keys)}

{_bench_section(ev)}

Secondary benchmark (same windows): {json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in bench_rows.items()})}.
`alpha_ann`, `beta`, `tracking_error` and `information_ratio` in the table above are versus this
secondary benchmark.

Data-handling counters: stale marks {ev.net.meta['stale_marks']}, partial fills
{ev.net.meta['partial_fills']}, forced exits {ev.net.meta['forced_exits']}, blocked trades
(no open) {ev.net.meta['blocked_trades_no_open']}.

### Performance attribution (linked; adds up to the cumulative net return)
{_contribution_section(ev, cfg)}

## Walk-forward (rolling origin, in-sample period only)
{_wf_text(wf)}

| test start | test end | chosen | train Sharpe | test Sharpe |
|---|---|---|---|---|
{folds}

## Robustness
### Parameter sensitivity (in-sample period only, net)
{df_md(sens) if sens is not None and len(sens) else 'n/a'}

### Sub-periods (calendar years, net; partial years labelled, returns not annualized)
{df_md(sub) if len(sub) else 'n/a'}

## Risk engine
{risk_message}

## Conclusion
{conclusion(ev, gated, wf)}

## Provenance
See `manifest.json` (git commit, config, data snapshot hashes, package versions).

---
{DISCLAIMER}
"""
    (out / "report.md").write_text(md, encoding="utf-8")
    write_json(out / "metrics.json", {"research": ev.metrics,
                                      "risk_gated": gated.metrics if gated else None,
                                      "walk_forward": {k: v for k, v in (wf or {}).items()
                                                       if k != "oos_returns"}})
    write_json(out / "manifest.json", build_manifest(
        "backtest_report", strategy=spec.name, params=ev.params, data=data_info,
        config=cfg, lookahead_audit=lookahead_ok))
    ev.net.nav.to_frame("nav_net").join(ev.gross.nav.rename("nav_gross")).join(
        ev.stress.nav.rename("nav_stress")).to_csv(out / "nav.csv")
    return out / "report.md"
