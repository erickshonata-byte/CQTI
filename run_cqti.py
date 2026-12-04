"""CQTI command-line entry point. Research and simulation only: there are no live-trading commands.

Usage (from the repo root, with .venv active):
    python run_cqti.py ingest [--symbols SPY QQQ] [--start 2010-01-01] [--end 2024-12-31]
    python run_cqti.py status
    python run_cqti.py strategies
    python run_cqti.py backtest --strategy ts_momentum [--symbols ...] [--no-walk-forward]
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


def cmd_backtest(args: argparse.Namespace, cfg: dict) -> int:
    import pandas as pd
    from backtesting.report import write_report
    from backtesting.validation import (Universe, buy_and_hold_returns, evaluate, lookahead_audit,
                                        param_grid, sensitivity, subperiod_table, walk_forward)
    from cqti.data.storage import Storage
    from risk.engine import RiskEngine
    from risk.limits import load_limits
    from strategies.base import MarketData
    from strategies.registry import STRATEGIES

    scfg = (cfg.get("strategies") or {}).get(args.strategy, {})
    symbols = args.symbols or scfg.get("symbols")
    if not symbols:
        raise SystemExit("no symbols: pass --symbols or set strategies.<name>.symbols in config")
    amap = _universe_map(cfg)
    missing = [s for s in symbols if s not in amap]
    if missing:
        raise SystemExit(f"symbols not in config data.universe: {missing}")
    bench = cfg["backtest"].get("benchmark", "SPY")
    st = Storage(resolve_path(cfg["paths"]["data_root"]))
    long = st.read_market(sorted(set(symbols) | {bench}), args.start, args.end)
    if long.empty:
        raise SystemExit("no market data: run `python run_cqti.py ingest` first")
    full = MarketData.from_long(long)
    data = full.subset(list(symbols))
    if data.close.dropna(how="all").empty:
        raise SystemExit("selected symbols have no data")
    first = data.close.dropna(how="all").index[0]
    data = MarketData(*(x.loc[first:] if x is not None else None for x in
                        (data.close, data.open, data.high, data.low, data.volume)))
    bret = buy_and_hold_returns(full.close[bench]).reindex(data.close.index) if bench in full.close else None
    uni = Universe({s: amap[s] for s in symbols})
    cls = STRATEGIES[args.strategy]
    params = dict(scfg.get("params") or {})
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
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    configure_logging(args.log_level, resolve_path(cfg["paths"]["logs"]) / "cqti.log")
    return args.func(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
