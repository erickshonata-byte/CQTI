"""CQTI command-line entry point. Research and simulation only: there are no live-trading commands.

Usage (from the repo root, with .venv active):
    python run_cqti.py ingest [--symbols SPY QQQ] [--start 2010-01-01] [--end 2024-12-31]
    python run_cqti.py status
    python run_cqti.py strategies
    python run_cqti.py backtest --strategy ts_momentum [--symbols ...] [--no-walk-forward]
    python run_cqti.py diagnose --strategy vol_managed --symbols BTC-USD [--original <report dir>]
    python run_cqti.py paper --strategy ts_momentum --since 2026-12-01   (simulation only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cqti.config import load_config, resolve_path  # noqa: E402
from cqti.logging_utils import configure_logging, get_logger  # noqa: E402

log = get_logger("cqti.cli")


def _universe(cfg: dict, symbols: list[str] | None) -> dict[str, list[str]]:
    uni = cfg["data"]["universe"]
    if not symbols:
        return {k: list(v) for k, v in uni.items()}
    out: dict[str, list[str]] = {}
    for s in symbols:
        ac = next((k for k, v in uni.items() if s in v), None)
        if ac is None:
            raise SystemExit(f"{s} is not in config data.universe; add it with its asset class")
        out.setdefault(ac, []).append(s)
    return out


def cmd_ingest(args: argparse.Namespace, cfg: dict) -> int:
    from cqti.data.pipeline import ingest
    from cqti.data.providers import get_provider
    from cqti.data.storage import Storage

    st = Storage(resolve_path(cfg["paths"]["data_root"]), resolve_path(cfg["paths"]["duckdb"]))
    s = ingest(cfg, get_provider(cfg["data"]["provider"]), st, _universe(cfg, args.symbols),
               args.start or cfg["data"]["start"], args.end, cfg["data"]["interval"])
    print(f"ingested: {len(s.ok)}  failed: {len(s.failed)}")
    for sym, rep in s.reports.items():
        print(f"  {sym:8s} valid={rep['rows_valid']:6d} quarantined={rep['rows_quarantined']:4d} "
              f"missing_sessions={len(rep['missing_sessions']):4d} passed={rep['passed']}")
    for sym, err in s.failed.items():
        print(f"  {sym:8s} FAILED: {err}")
    return 0 if not s.failed else 2


def cmd_status(args: argparse.Namespace, cfg: dict) -> int:
    from cqti.data.storage import Storage
    st = Storage(resolve_path(cfg["paths"]["data_root"]))
    df = st.read_market()
    if df.empty:
        print("market layer is empty: run `python run_cqti.py ingest` first")
        return 0
    g = df.groupby("symbol")["ts"].agg(["min", "max", "count"])
    print(g.to_string())
    return 0


def _universe_map(cfg: dict) -> dict[str, str]:
    return {s: ac for ac, syms in cfg["data"]["universe"].items() for s in syms}


def cmd_strategies(args: argparse.Namespace, cfg: dict) -> int:
    from strategies.registry import STRATEGIES
    for name, cls in STRATEGIES.items():
        sp = cls.spec
        print(f"{name} [{sp.status}] — {sp.hypothesis[:110]}...")
        print(f"    NO TRADE: {'; '.join(sp.no_trade_conditions)}")
    return 0


def _load_run(args: argparse.Namespace, cfg: dict):
    """Shared loader for backtest/paper: strategy config, market data, benchmark, universe."""
    from backtesting.validation import Universe, align_benchmark_returns, drop_incomplete_bars
    from cqti.data.storage import Storage
    from strategies.base import MarketData
    from strategies.registry import STRATEGIES

    if args.strategy not in STRATEGIES:
        raise SystemExit(f"unknown strategy {args.strategy!r}; see `python run_cqti.py strategies`")
    scfg = (cfg.get("strategies") or {}).get(args.strategy, {})
    symbols = args.symbols or scfg.get("symbols")
    if not symbols:
        raise SystemExit("no symbols: pass --symbols or set strategies.<name>.symbols in config")
    amap = _universe_map(cfg)
    missing = [s for s in symbols if s not in amap]
    if missing:
        raise SystemExit(f"symbols not in config data.universe: {missing}")
    try:
        uni = Universe({s: amap[s] for s in symbols})
    except ValueError as e:
        raise SystemExit(str(e))
    bench = cfg["backtest"].get("benchmark", "SPY")
    st = Storage(resolve_path(cfg["paths"]["data_root"]))
    long = st.read_market(sorted(set(symbols) | {bench}), args.start, args.end)
    if long.empty:
        raise SystemExit("no market data: run `python run_cqti.py ingest` first")
    n0 = len(long)
    long = drop_incomplete_bars(long)   # in-progress bars (available_at in the future) are unusable
    if len(long) < n0:
        log.warning("dropped %d in-progress bar(s) not final as of now", n0 - len(long))
    full = MarketData.from_long(long)
    data = full.subset(list(symbols)).trim()
    if data.close.empty:
        raise SystemExit("selected symbols have no data")
    bret = (align_benchmark_returns(full.close[bench], data.close.index)
            if bench in full.close else None)
    return STRATEGIES[args.strategy], dict(scfg.get("params") or {}), scfg, data, bret, uni, \
        list(symbols), bench


def _trial_register(cfg: dict):
    from cqti.research.trials import TrialRegister
    return TrialRegister(resolve_path(cfg["research"]["trial_register"]))


def _record_backtest_trials(cfg, cls, strat, params, data, ev, wf, sens, scfg, bench, oos,
                            is_end):
    """Append every variant evaluated by `backtest` to the trial register; return the
    register-aware DSR (descriptive) or None."""
    from backtesting import trial_log as tl
    reg = _trial_register(cfg)
    syms = list(data.close.columns)
    ppy = int(ev.net.meta["ppy"])
    common = dict(strategy=strat.name, universe=syms, hypothesis=cls.spec.hypothesis,
                  benchmark=f"secondary: {bench}", cfg=cfg, data_hash=tl.data_hash(data.close))
    recs = []
    if wf is not None:
        recs += tl.walk_forward_records(wf, base_params=dict(strat.p), ppy=ppy, **common)
    if sens is not None and is_end is not None:
        p0 = next(iter(scfg["grid"]))
        recs += tl.sensitivity_records(sens.to_dict(orient="records"), base_params=dict(strat.p),
                                       ppy=ppy, window=[str(data.close.index[0].date()),
                                                        str(is_end.date())],
                                       param_key=p0, **common)
    sample = [str(data.close.index[0].date()), str(data.close.index[-1].date())]
    if oos and "out_of_sample" in ev.metrics:
        recs.append(tl.main_run_record(source="backtest", params=dict(strat.p),
                                       metrics=ev.metrics, ppy=ppy, oos_start=oos, sample=sample,
                                       **common))
    out = tl.record_and_deflate(reg, recs, wf["oos_returns"] if wf else None, strat.name, syms)
    print(f"trial register: {len(recs)} record(s) appended to {reg.path}")
    return out


def cmd_backtest(args: argparse.Namespace, cfg: dict) -> int:
    import pandas as pd
    from backtesting.report import write_report
    from backtesting.validation import (evaluate, lookahead_audit, param_grid, sensitivity,
                                        subperiod_table, walk_forward)
    from risk.engine import RiskEngine
    from risk.limits import load_limits

    cls, params, scfg, data, bret, uni, symbols, bench = _load_run(args, cfg)
    strat = cls(**params)
    oos = cfg["backtest"].get("oos_start")
    is_end = (pd.Timestamp(oos, tz="UTC") - pd.Timedelta(days=1)) if oos else None

    ev = evaluate(strat, data, cfg, uni, benchmark=bret, oos_start=oos)
    limits, msg = load_limits()
    gated = evaluate(cls(**params), data, cfg, uni, benchmark=bret, oos_start=oos,
                     risk_engine=RiskEngine(limits, uni.asset_class, msg))
    risk_message = (f"Risk-gated run: limits {'loaded' if limits else 'NOT configured'} — {msg}. "
                    f"Decisions: {gated.net.risk_log['action'].value_counts().to_dict()}.")
    wf = sens = None
    grid = param_grid(scfg.get("grid") or {})
    if grid and not args.no_walk_forward:
        wfc = cfg["backtest"]["walk_forward"]
        wf = walk_forward(cls, grid, data, cfg, uni, int(wfc["train_bars"]), int(wfc["test_bars"]),
                          base_params=params, end=is_end)
        p0, vals = next(iter(scfg["grid"].items()))
        sens = sensitivity(cls, params, p0, list(vals), data, cfg, uni, end=is_end)
    cut = int(len(data.close) * 0.8)
    la = lookahead_audit(cls(**params), data, cut)
    reg_dsr = _record_backtest_trials(cfg, cls, strat, params, data, ev, wf, sens,
                                      scfg, bench, oos, is_end)
    if wf is not None:
        wf["register_dsr"] = reg_dsr
    info = {"provider": cfg["data"]["provider"], "symbols": list(symbols), "benchmark": bench,
            "start": str(data.close.index[0].date()), "end": str(data.close.index[-1].date()),
            "n_bars": len(data.close)}
    out = resolve_path(cfg["paths"]["reports"]) / f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}_{args.strategy}"
    path = write_report(out, cls.spec, ev, gated, wf, sens, subperiod_table(ev.net), info, cfg,
                        la, risk_message)
    m = ev.metrics
    for k in ("in_sample", "out_of_sample"):
        if k in m:
            print(f"{k:14s} net CAGR={m[k]['cagr']:+.4f} Sharpe={m[k]['sharpe']:+.3f} "
                  f"MaxDD={m[k]['max_drawdown']:+.4f} NO-TRADE share={m[k]['no_trade_share']:.3f}")
    print(risk_message)
    print(f"look-ahead audit: {'PASS' if la else 'FAIL'}; report: {path}")
    return 0


def cmd_diagnose(args: argparse.Namespace, cfg: dict) -> int:
    """Diagnostic and validation report for vol_managed (single asset). Writes a NEW folder
    under reports/; never overwrites an existing backtest report."""
    import json

    import pandas as pd
    from backtesting.diagnostics import legacy_benchmark_returns, write_vol_managed_diagnostic
    from cqti.data.storage import Storage
    from strategies.base import MarketData

    if args.strategy != "vol_managed":
        raise SystemExit("diagnose currently supports --strategy vol_managed only")
    cls, params, scfg, data, bret, uni, symbols, bench = _load_run(args, cfg)
    if len(symbols) != 1:
        raise SystemExit("diagnose expects exactly one symbol")
    st = Storage(resolve_path(cfg["paths"]["data_root"]))
    long_all = st.read_market(sorted(set(symbols) | {bench}), args.start, args.end)
    n_incomplete = int((long_all["available_at"] > pd.Timestamp.now(tz="UTC")).sum())
    full = MarketData.from_long(long_all[long_all["available_at"] <= pd.Timestamp.now(tz="UTC")])
    legacy = (legacy_benchmark_returns(full.close[bench], full.close.index, data.close.index)
              if bench in full.close else None)
    root = resolve_path(cfg["paths"]["reports"])
    orig_path = Path(args.original) if args.original else None
    orig = (json.loads((orig_path / "metrics.json").read_text(encoding="utf-8"))
            if orig_path and (orig_path / "metrics.json").exists() else None)
    out = root / f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}_{args.strategy}_{symbols[0]}_diagnostic"
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite a report")
    note = (f"yfinance daily bars from the local market layer; {n_incomplete} in-progress bar(s) "
            f"(available_at later than the run time) excluded; data read "
            f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC")
    sens_grid = dict(scfg.get("sensitivity") or {})
    path = write_vol_managed_diagnostic(
        out, cls, params, data, cfg, uni, secondary_symbol=bench, secondary_returns=bret,
        legacy_secondary_returns=legacy,
        secondary_own_close=full.close[bench] if bench in full.close else None,
        original_metrics=orig, original_path=str(orig_path) if orig_path else None,
        data_note=note, sens_grid=sens_grid, seed=int(cfg["research"].get("seed", 0)))
    print(f"diagnostic report: {path}")
    return 0


def cmd_compare(args: argparse.Namespace, cfg: dict) -> int:
    """Multi-strategy research evaluation (pre-specified rules in backtesting/comparison.py).
    Writes reports/strategy_comparison/<date>/; never overwrites an existing folder."""
    import inspect
    import json
    import re

    import pandas as pd
    from backtesting.comparison import evaluate_run, render_report
    from cqti.data.storage import Storage
    from cqti.manifest import build_manifest, write_json
    from strategies.registry import STRATEGIES

    out = (resolve_path(cfg["paths"]["reports"]) / "strategy_comparison"
           / f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}")
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite a report")
    runs = cfg["comparison"]["runs"]
    if args.only:
        runs = [r for r in runs if r["strategy"] in args.only]
    seed = int(cfg["research"].get("seed", 0))
    register = _trial_register(cfg)
    ok, problems = register.verify()
    if not ok:
        raise SystemExit(f"trial register failed verification, not running: {problems[:3]}")
    results, used = [], {}
    for run in runs:
        ns = argparse.Namespace(strategy=run["strategy"], symbols=run.get("symbols"),
                                start=None, end=None)
        cls, params, scfg, data, bret, uni, symbols, bench = _load_run(ns, cfg)
        print(f"running {run['strategy']} / {run['label']} ({len(symbols)} symbols)...",
              flush=True)
        res = evaluate_run(cls, params, scfg, data, cfg, uni, bret, run, seed,
                           register=register)
        results.append(res)
        print(f"  -> {res['classification']}: {'; '.join(res['reasons'])}", flush=True)
        for s in symbols:
            used[s] = str(data.close[s].dropna().index[-1].date())

    # data guards: full stored history and no stored in-progress bars
    st = Storage(resolve_path(cfg["paths"]["data_root"]))
    now = pd.Timestamp.now(tz="UTC")
    long = st.read_market(sorted(used))
    data_checks = []
    for s, g in long.groupby("symbol"):
        data_checks.append({"symbol": s, "first": str(g["ts"].min().date()),
                            "last": str(g["ts"].max().date()), "rows": len(g),
                            "incomplete": int((g["available_at"] > now).sum()),
                            "used_last": used.get(s)})
    # annualization audit: literal 252/365 used as an annualization argument in strategy code
    code_checks = []
    for name, c in STRATEGIES.items():
        src = inspect.getsource(inspect.getmodule(c))
        bad = [ln.strip() for ln in src.splitlines()
               if re.search(r"(ewma_volatility|vol_scale|volatility_regime|sqrt)\(.*\b(252|365)\b", ln)]
        code_checks.append(f"`{name}` ({inspect.getmodule(c).__name__}): hard-coded 252/365 "
                           f"annualization arguments: {bad or 'none'}")
    code_checks.append("Ingest drops in-progress bars before storage (`cqti.data.pipeline`); "
                       "backtests drop any stored in-progress bar (`drop_incomplete_bars`).")
    code_checks.append("Ingest splices new windows onto stored history "
                       "(`cqti.data.storage.merge_history`) instead of overwriting it.")
    note = (f"Generated by `python run_cqti.py compare` at {now:%Y-%m-%d %H:%M} UTC from the "
            f"local market layer (yfinance).")
    out.mkdir(parents=True)
    (out / "report.md").write_text(render_report(results, cfg, data_checks, code_checks, note),
                                   encoding="utf-8")
    write_json(out / "results.json", {"results": results, "data_checks": data_checks,
                                      "code_checks": code_checks})
    write_json(out / "manifest.json", build_manifest(
        "strategy_comparison", runs=runs, config=cfg, seed=seed))
    print(f"comparison report: {out / 'report.md'}")
    return 0


def cmd_paper(args: argparse.Namespace, cfg: dict) -> int:
    """PAPER TRADING (simulation only). Recomputes the strategy on all data ingested so far,
    simulates it from the paper start date through the risk engine with next-open fills and
    costs, and APPENDS today's decision (decided at the latest close, for the next open) to an
    append-only log. No orders are sent anywhere."""
    import csv
    import json

    import pandas as pd
    from backtesting.metrics import compute_metrics
    from backtesting.validation import simulate, utc_ts
    from cqti.data.storage import safe_name
    from cqti.manifest import utc_now, write_json
    from risk.engine import RiskEngine
    from risk.limits import load_limits

    cls, params, _, data, _, uni, symbols, _ = _load_run(args, cfg)
    pdir = resolve_path(cfg["paths"]["reports"]) / "paper" / args.strategy
    pdir.mkdir(parents=True, exist_ok=True)
    meta_p = pdir / "paper_config.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if args.since and args.since != meta["since"]:
            print(f"note: paper account started {meta['since']}; --since ignored "
                  f"(delete {pdir} to restart)")
    else:
        if not args.since:
            raise SystemExit("first paper run needs --since YYYY-MM-DD (paper account start)")
        meta = {"strategy": args.strategy, "symbols": symbols, "params": params,
                "since": args.since, "created_utc": utc_now()}
        write_json(meta_p, meta)
    since = utc_ts(meta["since"])
    if since > data.close.index[-1]:
        raise SystemExit(f"paper start {meta['since']} is after the latest bar")

    w = cls(**meta["params"]).target_weights(data)   # full history for warm-up (causal)
    w.loc[w.index < since] = 0.0                       # account starts flat at `since`
    limits, msg = load_limits()
    eng = RiskEngine(limits, uni.asset_class, msg)
    res = simulate(w, data, cfg, uni, risk_engine=eng)
    nav = res.nav.loc[since:]
    nav = nav / nav.iloc[0] * float(cfg["backtest"]["initial_capital"])
    last = data.close.index[-1]
    dec = eng.decisions[-1]
    snap = {}
    for s in symbols:
        lp = (resolve_path(cfg["paths"]["data_root"]) / "market" / "ohlcv" /
              f"asset_class={uni.asset_class[s]}" / f"{safe_name(s)}.lineage.json")
        snap[s] = json.loads(lp.read_text(encoding="utf-8"))["sha256"][:16] if lp.exists() else None
    row = {"decision_bar": str(last.date()), "logged_utc": utc_now(), "action": dec["action"],
           "reasons": " | ".join(dec["reasons"]),
           "proposed": json.dumps({k: round(v, 6) for k, v in res.proposed.iloc[-1].items()}),
           "approved_for_next_open": json.dumps({k: round(v, 6) for k, v in res.targets.iloc[-1].items()}),
           "held_at_close": json.dumps({k: round(v, 6) for k, v in res.weights.iloc[-1].items()}),
           "paper_nav": round(float(nav.iloc[-1]), 2), "data_snapshot": json.dumps(snap)}
    log_p = pdir / "decisions.csv"
    prev = pd.read_csv(log_p) if log_p.exists() else pd.DataFrame(columns=list(row))
    if len(prev) and str(prev["decision_bar"].iloc[-1]) == row["decision_bar"]:
        print(f"decision for bar {row['decision_bar']} already logged; log unchanged (append-only)")
    else:
        with open(log_p, "a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            if not len(prev):
                wr.writeheader()
            wr.writerow(row)
        print(f"logged decision for bar {row['decision_bar']} -> {log_p}")
    m = compute_metrics(res, start=since) if len(nav) > 2 else {}
    write_json(pdir / "latest.json", {**row, "metrics_since_start": m, "risk_limits": msg})
    print(f"action={dec['action']}  reasons={row['reasons'] or '-'}")
    print(f"approved targets for next open: {row['approved_for_next_open']}")
    print(f"paper NAV since {meta['since']}: {row['paper_nav']:.2f}  (SIMULATED; no orders sent)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_cqti", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to YAML config (default config/cqti.yaml)")
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest", help="download, validate and store market data")
    i.add_argument("--symbols", nargs="*")
    i.add_argument("--start")
    i.add_argument("--end")
    i.set_defaults(func=cmd_ingest)
    s = sub.add_parser("status", help="summarize the market data layer")
    s.set_defaults(func=cmd_status)
    sub.add_parser("strategies", help="list strategies and NO TRADE rules").set_defaults(
        func=cmd_strategies)
    b = sub.add_parser("backtest", help="research backtest + report (simulation only)")
    b.add_argument("--strategy", required=True)
    b.add_argument("--symbols", nargs="*")
    b.add_argument("--start")
    b.add_argument("--end")
    b.add_argument("--no-walk-forward", action="store_true")
    b.set_defaults(func=cmd_backtest)
    d = sub.add_parser("diagnose", help="diagnostic/validation report (vol_managed, one asset)")
    d.add_argument("--strategy", required=True)
    d.add_argument("--symbols", nargs="*")
    d.add_argument("--start")
    d.add_argument("--end")
    d.add_argument("--original", help="folder of the original backtest report to compare with")
    d.set_defaults(func=cmd_diagnose)
    c = sub.add_parser("compare", help="multi-strategy research evaluation report")
    c.add_argument("--only", nargs="*", help="restrict to these strategy names")
    c.set_defaults(func=cmd_compare)
    pp = sub.add_parser("paper", help="paper trading: log today's simulated decision")
    pp.add_argument("--strategy", required=True)
    pp.add_argument("--symbols", nargs="*")
    pp.add_argument("--since", help="paper account start date (first run only)")
    pp.add_argument("--start", help=argparse.SUPPRESS)
    pp.add_argument("--end", help=argparse.SUPPRESS)
    pp.set_defaults(func=cmd_paper)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    configure_logging(args.log_level, resolve_path(cfg["paths"]["logs"]) / "cqti.log")
    return args.func(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
