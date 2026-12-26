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
    from cqti.data.crosscheck import OFFICIAL
    from cqti.data.pipeline import ingest
    from cqti.data.providers import get_provider
    from cqti.data.storage import Storage

    st = Storage(resolve_path(cfg["paths"]["data_root"]), resolve_path(cfg["paths"]["duckdb"]))
    s = ingest(cfg, get_provider(cfg["data"]["provider"]), st, _universe(cfg, args.symbols),
               args.start or cfg["data"]["start"], args.end, cfg["data"]["interval"], OFFICIAL)
    print(f"ingested: {len(s.ok)}  failed: {len(s.failed)}")
    for sym, rep in s.reports.items():
        print(f"  {sym:8s} valid={rep['rows_valid']:6d} quarantined={rep['rows_quarantined']:4d} "
              f"missing_sessions={len(rep['missing_sessions']):4d} passed={rep['passed']}")
    for sym, err in s.failed.items():
        print(f"  {sym:8s} FAILED: {err}")
    return 0 if not s.failed else 2


def _splits(long, symbol: str):
    """Share splits of one symbol, by session date."""
    g = long[long["symbol"] == symbol].set_index("ts")["splits"].fillna(0)
    return g.set_axis(g.index.tz_localize(None))


def cmd_crosscheck(args: argparse.Namespace, cfg: dict) -> int:
    """Compare the stored Yahoo closes with second sources over the whole history. Changes no data."""
    import yaml
    import pandas as pd
    from backtesting.validation import drop_incomplete_bars
    from cqti.config import REPO_ROOT
    from cqti.data import crosscheck
    from cqti.data.storage import Storage, wide_prices
    from cqti.intelligence import desk_data, official
    from cqti.manifest import build_manifest, write_json

    root, now = resolve_path(cfg["paths"]["data_root"]), pd.Timestamp.now(tz="UTC").tz_localize(None)
    have = drop_incomplete_bars(Storage(root).read_market(list(crosscheck.SECOND)))
    c = wide_prices(have, "close")
    f = official.Fetcher(root / "raw", reuse_minutes=600)
    extra = {s: f.attempt(s, lambda s=s: desk_data.parse_navhist(f.blob(f"{desk_data.SSGA}navhist-us-en-{s.lower()}.xlsx"))["nav"]) for s, v in crosscheck.SECOND.items() if v[0] == "State Street"}
    extra = {s: None if n is None else crosscheck.split_adjust(n, _splits(have, s)) for s, n in extra.items()}
    extra["^TNX"] = f.attempt("^TNX", lambda: official.parse_csv_series(f.text("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd=2010-01-01")))
    rows, errors = crosscheck.run(f.text, {s: c[s] for s in c}, pd.Timestamp(cfg["data"]["start"]), now.normalize(), extra)
    f.save_manifest()
    for r in rows:
        print(f"  {r['symbol']:8s} {r['source']:12s} {r['days']:5d} days from {r['from']}  typical gap {r['typical']:.3f}{r['kind']}  worst {r['worst']:.2f}{r['kind']} on {r['worst_day']}  over {r['tol']}{r['kind']}: {r['over']}")
    for s, e in errors.items():
        print(f"  {s:8s} not checked: {e}")
    out = resolve_path(cfg["paths"]["reports"]) / "logs" / "crosscheck.json"
    write_json(out, {"rows": rows, "not_checked": errors, "manifest": build_manifest("crosscheck", official_data=str(f.dir))})
    print(f"report: {out}")
    return 0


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


def cmd_fundamentals(args: argparse.Namespace, cfg: dict) -> int:
    """Statement analysis, valuation ranges and screening for the configured companies."""
    import pandas as pd
    from cqti.data.providers.base import ProviderError
    from cqti.data.storage import Storage
    from cqti.fundamentals.data import FundamentalsStore, YFinanceFundamentals
    from cqti.fundamentals.edgar import EdgarStore
    from cqti.fundamentals.report import analyse, write_report

    symbols = args.symbols or list(cfg["fundamentals"]["sector"])
    root = resolve_path(cfg["paths"]["data_root"])
    store, failed = FundamentalsStore(root), {}
    if args.ingest:
        prov = YFinanceFundamentals()
        for s in symbols:
            try:
                store.write(prov.fetch_annual(s), prov)
                print(f"  {s:8s} statements stored")
            except ProviderError as e:
                failed[s] = str(e)
                print(f"  {s:8s} FAILED: {e}")
            if s in cfg["fundamentals"]["cik"]:
                try:
                    EdgarStore(root).fetch(s, cfg["fundamentals"]["cik"][s])
                    print(f"  {s:8s} SEC filings stored")
                except ProviderError as e:                 # an older copy or Yahoo is used, and the report says which
                    print(f"  {s:8s} SEC not updated: {e}")
    as_of = pd.Timestamp(args.as_of or pd.Timestamp.now(tz="UTC").date())
    res = analyse(symbols, store, Storage(root), cfg, as_of)
    out = resolve_path(cfg["paths"]["reports"]) / f"{as_of:%Y-%m-%d}_fundamentals"
    path = write_report(out, res, cfg)
    for s, r in res["companies"].items():
        print(f"  {s:8s} {r.get('error') or ', '.join(f'{k} {r['assessment'][k]}' for k in ('quality', 'health', 'valuation', 'margin', 'overall'))}")
    print(f"report: {path}")
    return 2 if failed else 0


def cmd_portfolio(args: argparse.Namespace, cfg: dict) -> int:
    """Multi-strategy portfolio research run (pre-specified in backtesting/portfolio_run.py)."""
    import pandas as pd
    from backtesting.portfolio_run import (evaluate_portfolio, trial_records,
                                           write_portfolio_report)
    from backtesting.validation import Universe, drop_incomplete_bars
    from cqti.data.storage import Storage
    from risk.engine import RiskEngine
    from risk.limits import load_limits
    from strategies.base import MarketData
    from strategies.registry import STRATEGIES

    out = (resolve_path(cfg["paths"]["reports"])
           / f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}_portfolio")
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite a report")
    strats = {}
    for n in cfg["portfolio"]["strategies"]:
        sc = cfg["strategies"][n]
        strats[n] = (STRATEGIES[n](**(sc.get("params") or {})), list(sc["symbols"]))
    syms = list(dict.fromkeys(s for _, ss in strats.values() for s in ss))
    amap = _universe_map(cfg)
    uni = Universe({s: amap[s] for s in syms})
    long = drop_incomplete_bars(
        Storage(resolve_path(cfg["paths"]["data_root"])).read_market(syms))
    if long.empty:
        raise SystemExit("no market data: run `python run_cqti.py ingest` first")
    data = MarketData.from_long(long).subset(syms).trim()
    factors = data.close[[c for c in ("SPY", "TLT", "GLD") if c in syms]].pct_change(
        fill_method=None)
    limits, msg = load_limits()
    res = evaluate_portfolio(strats, data, cfg, uni, factors,
                             RiskEngine(limits, uni.asset_class, msg),
                             int(cfg["research"]["seed"]))
    _trial_register(cfg).append_many(trial_records(res, data, cfg, uni.ppy(cfg)))
    path = write_portfolio_report(out, res, cfg, msg)
    for v, r in res["runs"].items():
        o = r["metrics"]["out_of_sample"]
        print(f"{v:12s} OOS net Sharpe={o['sharpe']:+.3f} 2x={o['stress_sharpe']:+.3f} "
              f"diff vs B&H CI=[{r['sharpe_diff_ci'][1]:+.3f}, {r['sharpe_diff_ci'][2]:+.3f}]")
    print(f"buy-and-hold OOS Sharpe={res['benchmark']['out_of_sample']['sharpe']:+.3f}")
    print(f"conclusion: {res['conclusion']}; risk gate: {res['gated_actions']}; report: {path}")
    return 0


def _held_now(cfg: dict, strategy: str, symbols: list[str] | None) -> dict[str, float] | None:
    """Weights of a strategy on its last finished bar, with the settings of the comparison run. None without data."""
    try:
        cls, params, _, data, *_ = _load_run(argparse.Namespace(strategy=strategy, symbols=symbols, start=None, end=None), cfg)
    except SystemExit as e:
        log.warning("no weights for %s: %s", strategy, e)
        return None
    w = cls(**params).target_weights(data).iloc[-1].fillna(0.0)
    return {s: float(x) for s, x in w[w.abs() > 1e-4].items()}


def _research_view(cfg: dict) -> dict:
    """Saved strategy, portfolio, company and paper results, and what each strategy would hold today."""
    import numpy as np
    import pandas as pd
    from backtesting.validation import drop_incomplete_bars
    from cqti.data.storage import Storage, wide_prices
    from cqti.intelligence import collect
    from risk import measures
    from risk.engine import RiskEngine
    from risk.limits import load_limits
    from risk.stress import correlation_exposure, stress_report

    reports, amap = resolve_path(cfg["paths"]["reports"]), _universe_map(cfg)
    px = wide_prices(drop_incomplete_bars(Storage(resolve_path(cfg["paths"]["data_root"])).read_market()), "adj_close")
    limits, msg = load_limits()
    comp, port = collect.comparison(reports), collect.portfolio(reports)
    signals = []
    for n, sc in cfg["strategies"].items():
        ns = argparse.Namespace(strategy=n, symbols=None, start=None, end=None)
        try:
            cls, params, _, data, _, uni, syms, _ = _load_run(ns, cfg)
        except SystemExit as e:
            signals.append({"strategy": n, "date": "n/a", "status": "", "proposed": str(e),
                            "decision": "NO TRADE"})
            continue
        w = cls(**params).target_weights(data).iloc[-1].fillna(0.0)
        # A zero-history, flat account: what the engine would allow from cash today.
        dec = RiskEngine(limits, uni.asset_class, msg).review(w.name, w, {
            "nav": np.array([float(cfg["backtest"]["initial_capital"])]), "ppy": uni.ppy(cfg),
            "held_weights": w * 0.0,
            "asset_returns": data.close.pct_change(fill_method=None).tail(252)
            .reset_index(drop=True)})
        st = [r["status"] for r in (comp or {"rows": []})["rows"]
              if r["strategy"] == n and r["symbols"] == sorted(syms)]
        signals.append({
            "strategy": n, "date": str(w.name.date()),
            "status": ", ".join(sorted(set(st))) or "not evaluated",
            "proposed": ", ".join(f"{s} {x:.0%}" for s, x in w[w.abs() > 5e-3].items()) or "cash",
            "decision": "NO TRADE" if dec.weights.abs().sum() == 0 else dec.action})
    risk_rows, exposure = [], None
    if port and port["latest"]["targets"]:
        w = pd.Series(port["latest"]["targets"])
        R = px[list(w.index)].dropna().pct_change().tail(252).dropna()
        hv = measures.historical_var_es(measures.portfolio_returns(w, R))
        risk_rows = [{"name": k, "type": "historical, 252 days", "value": v} for k, v in
                     zip(("1-day VaR 95%", "1-day expected shortfall 97.5%"), hv)]
        exposure = correlation_exposure(w, R, 252) | {"date": port["latest"]["date"]}
        for k, v in stress_report(w, R, {s: amap[s] for s in w.index}, 252).items():
            if k != "corr_breakdown_vol_ann":
                risk_rows.append({"name": k.split("_", 1)[1].replace("_", " "), "value": v,
                                  "type": "assumed shock" if k.startswith("hyp_")
                                  else "historical, 252 days"})
    return {"comparison": comp, "portfolio": port, "signals": signals, "risk": risk_rows, "exposure": exposure, "limits": limits is not None,
            "fundamentals": collect.fundamentals(reports), "paper": collect.paper(reports)}


def _cached(root: Path, name: str, parts: list, frames: dict, code: list[Path], make):
    """`make()`, reused from disk while settings, data and code are unchanged. One file is kept per name."""
    import hashlib
    import pickle
    import pandas as pd

    key = hashlib.sha256(repr(parts).encode())
    for k, x in sorted(frames.items()):
        key.update(k.encode() + pd.util.hash_pandas_object(x).to_numpy().tobytes())
    for p in code:
        key.update(p.read_bytes())
    path = root / "processed" / f"{name}_{key.hexdigest()[:16]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    for p in path.parent.glob(f"{name}_*.pkl"):
        p.unlink()
    path.write_bytes(pickle.dumps(out))
    return out


def _workers() -> int:
    import os
    return max(1, min(6, (os.cpu_count() or 2) // 2))


def _signal_study(B: dict, cfg: dict, q: dict, scen: dict, root: Path) -> tuple[dict, str]:
    """`quant_insights.build`, cached."""
    import pandas as pd
    from cqti.config import REPO_ROOT
    from cqti.intelligence import quant_insights
    from cqti.research.trials import frame_hash
    from risk.engine import RiskEngine
    from risk.limits import load_limits

    limits, msg = load_limits()
    code = [p for d in ("python/cqti/research", "backtesting", "risk", "strategies", "execution", "python/cqti/data")
            for p in sorted((REPO_ROOT / d).glob("*.py"))]
    code += [REPO_ROOT / "python/cqti/intelligence" / f"{x}.py" for x in ("quant_insights", "scenarios", "cross_asset")]
    out = _cached(root, "signal_study", [cfg, q, scen, limits], {f"{s}{k}": x for s, b in B.items() for k, x in b.items()}, code,
                  lambda: quant_insights.build(B, cfg, q, RiskEngine(limits, {s: a["class"] for s, a in q["assets"].items()}, msg), [], scen,
                                               workers=_workers()))
    return out, frame_hash(pd.DataFrame({s: b["close"] for s, b in B.items()}))


def _forecast_study(prices: dict, bars: dict, macro, cfg: dict, fcfg: dict, root: Path) -> dict:
    """Every forecast model on every market, cached. Today's forecasts and decisions are made from it each run."""
    import inspect
    from cqti.config import REPO_ROOT
    from cqti.intelligence import forecasts

    frames = {f"p{s}": prices[s] for s in fcfg["assets"] if s in prices} | {f"b{s}{k}": x for s, b in bars.items() for k, x in b.items()} | {"macro": macro}
    code = [REPO_ROOT / "models/forecasting.py", *(REPO_ROOT / f"python/cqti/research/{x}.py" for x in ("features", "regime", "stats", "returns"))]
    made_by = [inspect.getsource(f) for f in (forecasts._asset, forecasts.study, forecasts.regime_table)]
    return _cached(root, "forecast_study", [fcfg, cfg["costs"], made_by], frames, code,
                   lambda: forecasts.study(prices, bars, macro, fcfg, cfg["costs"], workers=_workers()))


def _forecast_intel(st: dict, macro, days: dict, y2, cfg: dict, fcfg: dict, vcfg: dict, root: Path) -> dict:
    """Calibration, barriers, attribution and event reactions of the forecast study, cached. Changes no forecast."""
    from cqti.config import REPO_ROOT
    from cqti.intelligence import forecast_intel

    frames = {f"p{s}": a["m"] for s, a in st["assets"].items()} | {"macro": macro} | {f"b{s}{k}": x for s, a in st["assets"].items() for k, x in a["bars"].items()}
    code = [*(REPO_ROOT / f"models/{x}.py" for x in ("forecasting", "calibration", "first_passage", "attribution", "event_study")),
            REPO_ROOT / "python/cqti/intelligence/forecast_intel.py", REPO_ROOT / "python/cqti/research/signal_lab.py"]
    return _cached(root, "forecast_intel", [vcfg, fcfg, cfg["costs"], days], frames if y2 is None else frames | {"y2": y2}, code,
                   lambda: forecast_intel.study(st, macro, days, y2, fcfg, vcfg, cfg["costs"], workers=_workers()))


def cmd_dashboard(args: argparse.Namespace, cfg: dict) -> int:
    """The one CQTI page: markets, economy, signals, strategies, risk. Research only; sends no orders."""
    import json
    import pandas as pd
    import yaml
    from backtesting.validation import drop_incomplete_bars
    from cqti.config import REPO_ROOT
    from cqti.data.pipeline import ingest
    from cqti.data.providers import get_provider
    from cqti.data.storage import Storage, wide_prices
    from cqti.data import crosscheck
    from cqti.intelligence import alpha_build, dashboard, desk_build, desk_data, forecast_intel, forecasts, implied, lab_build, official, premia_live, quant_insights, report, scenarios, takeaways, trade_plan
    from models.forecasting import cost_per_side
    from cqti.intelligence import market_report as mk
    from cqti.manifest import build_manifest, sha256_file, write_json
    from cqti.research.trials import TrialRegister
    from risk.engine import RiskEngine
    from risk.limits import load_limits
    from strategies.base import MarketData

    now = pd.Timestamp.now(tz="UTC")
    day = now.tz_convert("Asia/Jakarta").date()
    q, mr = yaml.safe_load((REPO_ROOT / "config" / "insights.yaml").read_text(encoding="utf-8")), mk.load_config()
    fcfg, vcfg, rcfg, lcfg = (yaml.safe_load((REPO_ROOT / "config" / n).read_text(encoding="utf-8")) for n in ("forecasting.yaml", "forecast_validation.yaml", "research_desk.yaml", "research_lab.yaml"))
    try:
        analyst = mk.load_analyst(day)
    except SystemExit as e:                                # numbers still build; old words never meet new data
        print(f"no commentary: {e}")
        analyst = {"sources": {}}
    root = resolve_path(cfg["paths"]["data_root"])
    st = Storage(root, resolve_path(cfg["paths"]["duckdb"]))
    if not args.no_ingest:
        uni: dict[str, list[str]] = {}
        for part in (cfg["data"]["universe"], mr["universe"]):
            for c, xs in part.items():
                uni[c] = list(dict.fromkeys([*uni.get(c, []), *xs]))
        limits = cfg["validation"]["extreme_return_threshold"] | mr["validation_thresholds"]
        r = ingest(cfg | {"validation": cfg["validation"] | {"extreme_return_threshold": limits}},
                   get_provider(cfg["data"]["provider"]), st, uni, cfg["data"]["start"], official=crosscheck.OFFICIAL)
        if r.failed:
            print(f"not updated: {', '.join(r.failed)}")
    have = st.read_market()
    lost = {*q["assets"], "^GSPC", "^VIX"} - (set(have["symbol"]) if len(have) else set())
    if lost:
        raise SystemExit(f"no market data for {sorted(lost)}: run `python run_cqti.py dashboard` without --no-ingest")

    f = official.Fetcher(root / "raw", reuse_minutes=180 if args.no_ingest else 0)
    data = official.collect(f, now.tz_localize(None))
    days = forecast_intel.event_dates(f, root / "processed" / "event_dates.json", vcfg["events"]["since"], day.year)
    raw = desk_data.collect(f, rcfg, root / "processed" / "desk", now, 12 if args.no_ingest else 0)
    pc_have = drop_incomplete_bars(have[have["symbol"].isin(list(crosscheck.SECOND))])
    pc_close, pc_nav = wide_prices(pc_have, "close"), {s: raw[f"flow {s}"]["nav"] for s in ("SPY", "XLE", "XLK") if raw.get(f"flow {s}") is not None}
    pc_rows, pc_err = crosscheck.run(f.text, {s: pc_close[s] for s in pc_close}, now.tz_localize(None).normalize() - pd.Timedelta(days=280), now.tz_localize(None).normalize(),
                                     {s: crosscheck.split_adjust(n, _splits(pc_have, s)) for s, n in pc_nav.items()} | {"^TNX": data.get("DGS10")})
    long = have[have["symbol"].isin([x for v in mr["universe"].values() for x in v])]
    m = mk.assemble(cfg, mr, analyst, wide_prices(long, "close"), wide_prices(long, "adj_close"), data, f, now,
                    REPO_ROOT / mr["ledger"], write=not args.no_record)
    f.save_manifest()
    md = MarketData.from_long(drop_incomplete_bars(have[have["symbol"].isin(list(q["assets"]))]))
    B = {s: quant_insights.bars(md, s) for s in q["assets"]}
    for s in ("BTC-USD", "ETH-USD"):                       # the same completed closes as the market section
        B[s] = quant_insights.add_close(B[s], m["prices"][s])
    d, close_hash = _signal_study(B, cfg, q, mr["scenarios"], root)

    trade = {a["trade"]: a["class"] for a in fcfg["assets"].values()}
    tmd = MarketData.from_long(drop_incomplete_bars(have[have["symbol"].isin(list(trade))]))
    tb = {s: quant_insights.bars(tmd, s) for s in trade if s in tmd.close}
    macro = forecasts.macro_features(m["close"], data)
    st_f = _forecast_study(m["prices"], tb, macro, cfg, fcfg, root)
    limits, msg = load_limits()
    V = forecasts.publish(st_f, fcfg, cfg["costs"], RiskEngine(limits, trade, msg), cfg["backtest"]["initial_capital"])
    led, done = REPO_ROOT / fcfg["ledger"], REPO_ROOT / fcfg["outcomes"]
    if not args.no_record:
        forecasts.save(led, V, fcfg["version"], now, fcfg["distribution"]["neutral_band"],
                       {s: 2 * cost_per_side(a["class"], cfg["costs"]) for s, a in fcfg["assets"].items()})
    fx = {"views": V, "study": {k: st_f[k] for k in ("regime_table", "calibration", "version")}, "conclusion": forecasts.conclusion(V),
          "live": forecasts.settle(led, done, m["prices"], now, write=not args.no_record),
          "drivers": forecasts.drivers(m["macro"]["facts"], m["rows"]), "cfg": fcfg, "price_checks": {"rows": pc_rows, "errors": pc_err}}
    icfg = yaml.safe_load((REPO_ROOT / "config" / "implied.yaml").read_text(encoding="utf-8"))
    fx["implied"] = implied.today(f.text, f.reused.get, icfg, now, REPO_ROOT, write=not args.no_record)
    fx["risk"] = {"configured": limits is not None, "message": msg}
    fx["costs"] = {s: 2 * cost_per_side(a["class"], cfg["costs"]) for s, a in fcfg["assets"].items()}
    fx["intel"] = forecast_intel.today(_forecast_intel(st_f, macro, {k: days[k] for k in vcfg["events"]["kinds"]}, data.get("DGS2"), cfg, fcfg, vcfg, root),
                                       st_f, V, m["ahead"], days, led, done, REPO_ROOT / lcfg["theses"]["ledger"], fcfg, vcfg, now)

    out = resolve_path(cfg["paths"]["reports"]) / "dashboard" / str(day)
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_ingest:
        try:                                               # company statements: SEC first, Yahoo for the gaps
            cmd_fundamentals(argparse.Namespace(symbols=None, ingest=True, as_of=None), cfg)
        except Exception as e:                             # the last saved company report stays on the page
            print(f"WARNING: company research not updated: {type(e).__name__}: {e}")
    view = _research_view(cfg)
    R = desk_build.build(raw, data, m, fx, view, rcfg, root, resolve_path(cfg["paths"]["reports"]), now)
    px = desk_build.prices(raw, m, now) if raw.get("long") is not None else None
    if px is not None:
        R["px"] = px
        R["lab"] = lab_build.build(f, raw, data, m, d, fx, R, px, lcfg, rcfg, cfg["costs"], root)
    try:
        R["notes"] = desk_build.notes(day, m, R)
    except KeyError as e:                                  # one missing number must not take the whole page down
        R["notes"], R["errors"]["research desk text"] = {}, str(e.args[0])
        print(f"WARNING: desk.yaml left out, {e.args[0]}")
    pcfg = yaml.safe_load((REPO_ROOT / "config" / "premia.yaml").read_text(encoding="utf-8"))
    acfg = yaml.safe_load((REPO_ROOT / "config" / "alpha.yaml").read_text(encoding="utf-8"))
    cal, capital = dashboard.calendar_days(now), cfg["backtest"]["initial_capital"]
    fx["costs_now"] = {}
    for v in V:
        size = next((c["size"] for c in [trade_plan.side_case(v, "long", fcfg["decision"], 0.0)] if c["size"]), None) if v.get("stop_pct") and v.get("trade_price") else None
        b = tb.get(v["meta"]["trade"])
        if size and b is not None:
            fx["costs_now"][v["symbol"]] = trade_plan.cost_today(size * capital, b, v["meta"]["class"], cfg["costs"], pcfg["costs"], trade_plan.thin_reason(v["meta"]["class"], now, cal))
    study = REPO_ROOT / pcfg["results"]
    study = json.loads(study.read_text(encoding="utf-8")) if study.exists() else None
    ledger, closes = REPO_ROOT / pcfg["live"]["ledger"], {s: x["close"].dropna() for s, x in {s: g.set_index("ts") for s, g in drop_incomplete_bars(have).groupby("symbol")}.items()}
    held = {name: w for name, n, syms in (("Fund momentum (older rule)", "xs_momentum", None), ("Bitcoin trend (older rule)", "ts_momentum", ["BTC-USD"])) if (w := _held_now(cfg, n, syms)) is not None}
    vols = {"Volatility premium, S&P 500": closes.get("^VIX"), "Volatility premium, Bitcoin": raw.get("dvol BTC")}
    missed = {} if args.no_record else premia_live.record(ledger, pcfg, now, f.text, closes, held, vols)
    side = lambda c: sum(cfg["costs"][x][c] for x in ("commission_bps", "half_spread_bps", "slippage_bps"))  # noqa: E731
    bps = {r: pcfg["costs"]["perp_bps"] for r in premia_live.COIN_RULES} | {"Funding carry, BTC and ETH": (side("crypto") + pcfg["costs"]["major_perp_bps"]) / 2, "Oil carry": side("etf"), "Fund momentum (older rule)": side("etf"), "Bitcoin trend (older rule)": side("crypto")}
    fx["premia"] = {"study": study, "forward": {"rows": premia_live.outcomes(scenarios.read_ledger(ledger), pcfg, closes, bps), "weeks": pcfg["live"]["review_weeks"], "errors": missed}}
    mp = REPO_ROOT / "research" / "macro_predictors" / "results.json"
    fx["macro_study"] = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
    fx["alpha"] = alpha_build.build(drop_incomplete_bars(have), (R.get("lab") or {}).get("lab"), study, acfg)
    fx["every"] = premia_live.every_test(d, fx, R, study, pcfg["pass"]["fdr"], fx["macro_study"])
    fx["takeaways"], fx["plans"] = takeaways.build(fx, d, m, now), trade_plan.plans(fx)
    if px is not None:
        lab_build.monitor(m, d, R, data, raw, px, now, write=not args.no_record)
    for k, v in (R["errors"] | fx["alpha"]["errors"]).items():
        print(f"missing: {k}: {v}")
    (out / "index.html").write_text(dashboard.render(d, q, m, view, now, fx, R), encoding="utf-8")
    dashboard.start_page(out.parent, REPO_ROOT)
    write_json(out / "data.json", {"market": mk.snapshot(m), "signals": dashboard.clean(
        {k: d[k] for k in ("findings", "tests", "pooled", "corr")} | {"assets": [
            {k: x for k, x in v.items() if k != "_series"} for v in d["assets"]]}), "forecasts": dashboard.clean({k: fx[k] for k in (
                "views", "study", "conclusion", "live", "drivers", "intel", "implied", "takeaways", "plans", "premia", "every")} | {"alpha": alpha_build.snapshot(fx["alpha"])}), "research": dashboard.clean(desk_build.snapshot(R)), "note_names": sorted(desk_build.note_values(m, R))})
    write_json(out / "manifest.json", build_manifest(
        "dashboard", config={"cqti": cfg, "insights": q, "market_report": mr, "forecasting": fcfg, "forecast_validation": vcfg, "research_desk": rcfg, "research_lab": lcfg, "implied": icfg, "premia": pcfg, "alpha": acfg}, official_data=str(f.dir), close_hash=close_hash,
        last_close={v["symbol"]: v["date"] for v in d["assets"]},
        market_sha256={p.name: sha256_file(p) for p in sorted((root / "market").rglob("*.parquet"))}))
    if args.record_trials:
        from cqti.research.trials import frame_hash
        TrialRegister(resolve_path(cfg["research"]["trial_register"])).append_many(
            quant_insights.trial_records(d, cfg, q, close_hash) + forecasts.trial_records(V, fcfg, frame_hash(pd.DataFrame({v["symbol"]: m["prices"][v["symbol"]] for v in V}))))
    if args.pdf:
        if not analyst.get("headline"):
            raise SystemExit("the PDF needs today's analyst notes")
        page, pdf = out / "print.html", out / f"CQTI_{day}.pdf"
        page.write_text(report.render(m, fx), encoding="utf-8")
        made = report.to_pdf(page, pdf)
        page.unlink()
        print(f"pdf: {pdf}" if made else "no Edge or Chrome found, so no PDF")
        over = report.overfull(pdf) if made else []
        if over:
            print(f"WARNING: text does not fit on page {', '.join(map(str, over))}. Shorten the analyst notes.")
    for k, v in f.errors.items():
        print(f"unavailable: {k}: {v}")
    print(f"dashboard: {out / 'index.html'}")
    try:
        cmd_preview(args, cfg)
    except Exception as e:                       # the start page then keeps opening the full dashboard
        print(f"WARNING: the front page failed, so the start page opens the full dashboard: {type(e).__name__}: {e}")
    return 0


def cmd_preview(args: argparse.Namespace, cfg: dict) -> int:
    """The front page (range board and workbench) of the newest saved dashboard. Computes and records nothing."""
    import json
    from cqti.config import REPO_ROOT
    from cqti.intelligence import dashboard, preview
    reports = resolve_path(cfg["paths"]["reports"])
    day = preview.newest(reports / "dashboard")
    if day is None:
        raise SystemExit("no saved dashboard yet: run `python run_cqti.py dashboard` first")
    out = reports / "preview" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(preview.render(json.loads((day / "data.json").read_text(encoding="utf-8")), day.name), encoding="utf-8")
    dashboard.start_page(reports / "dashboard", REPO_ROOT, out.parent)
    print(f"front page: {out}")
    return 0


def cmd_premia(args: argparse.Namespace, cfg: dict) -> int:
    """The pre-registered tests of risk premia and coin rankings. Downloads about 800 coins once, then uses the stored files."""
    import pandas as pd
    import yaml
    from backtesting.validation import drop_incomplete_bars
    from cqti.config import REPO_ROOT
    from cqti.data.premia_data import Source
    from cqti.data.storage import Storage, wide_prices
    from cqti.intelligence import premia_study
    from cqti.research.trials import frame_hash
    from models import premia

    P = yaml.safe_load((REPO_ROOT / "config" / "premia.yaml").read_text(encoding="utf-8"))
    now = pd.Timestamp.now(tz="UTC")
    end = pd.Timestamp(args.end) if args.end else now.tz_localize(None).normalize()
    root = resolve_path(cfg["paths"]["data_root"])
    have = drop_incomplete_bars(Storage(root).read_market(["^VIX", "^GSPC", "^IRX", P["oil_carry"]["fund"], P["oil_carry"]["front"]]))
    src = Source(root / "raw" / "premia" / str(end.date()))
    S = premia_study.series(wide_prices(have, "close"), wide_prices(have, "adj_close"), src, root / "raw", P, end)
    K = premia_study.coins(src, P, end)
    if K["errors"]:
        print(f"not downloaded: {K['errors']}")
        if len(K["errors"]) > 0.02 * K["listed"]:
            raise SystemExit("too many coins are missing; run the command again, finished files are kept")
    T = premia.judge(premia_study.tests(P, K, S, cfg["costs"]), P["pass"], P["bootstrap"])
    out = premia_study.write(REPO_ROOT / P["results"], T, K, P, S, now)
    if args.record_trials:
        _trial_register(cfg).append_many(premia_study.records(T, P, frame_hash(K["close"])))
    print(f"coins: {K['listed']} listed, {K['used']} used at least once, {len(K['dead'])} of those no longer trade")
    for t in out["tests"]:
        print(f"{t['name']:34s} {t['grade']:15s} Sharpe {t['sharpe']:+.2f}, 2x costs {t['sharpe2']:+.2f} ({t['range'][0]:+.2f} to {t['range'][1]:+.2f}) p={t['p']:.3f} n={t['n']} {t['from']}..{t['to']}")
    print(f"results: {REPO_ROOT / P['results']}")
    return 0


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
    led = _advance_ledger(cfg, pdir / "ledger", meta["since"], symbols, uni, w, data, limits, msg)
    led["tracking_difference"] = led["nav"] / float(nav.iloc[-1]) - 1
    write_json(pdir / "latest.json", {**row, "metrics_since_start": m, "risk_limits": msg,
                                      "ledger": led})
    print(f"action={dec['action']}  reasons={row['reasons'] or '-'}")
    print(f"approved targets for next open: {row['approved_for_next_open']}")
    print(f"paper account NAV since {meta['since']}: {led['nav']:.2f} ({led['new']['orders']} new "
          f"order(s), {led['late_orders']} late in total; recomputed strategy NAV "
          f"{row['paper_nav']:.2f})  (SIMULATED; no orders sent)")
    return 0


def _advance_ledger(cfg, folder, since, symbols, uni, weights, data, limits, msg) -> dict:
    """Advance the persistent SIMULATED account: fills, positions, dividends, trade journal."""
    import pandas as pd
    from backtesting.costs import CostModel
    from backtesting.validation import drop_incomplete_bars
    from cqti.data.calendars import next_open_utc
    from cqti.data.storage import Storage, wide_prices
    from execution.paper import PaperAccount
    from risk.engine import RiskEngine

    pc, bt = cfg["paper"], cfg["backtest"]
    long = drop_incomplete_bars(
        Storage(resolve_path(cfg["paths"]["data_root"])).read_market(symbols))
    bars = {f: wide_prices(long, f).reindex(index=data.close.index, columns=symbols)
            for f in ("open", "close", "volume", "dividends", "splits")}
    eng, ppy = RiskEngine(limits, uni.asset_class, msg), uni.ppy(cfg)
    rets = data.close.pct_change(fill_method=None)
    ac = uni.asset_class[symbols[0]]
    grace = pd.Timedelta(hours=pc["late_grace_hours"][ac])
    acct = PaperAccount(folder)
    if not acct.exists:
        acct.create(float(bt["initial_capital"]), since, symbols)
    new = acct.advance(
        bars, lambda t, s: eng.review(t, weights.loc[t], {
            **s, "ppy": ppy, "asset_returns": rets.loc[:t].tail(252).reset_index(drop=True)}),
        CostModel.from_config(cfg, [uni.asset_class[s] for s in symbols]), ppy,
        pd.Timestamp.now(tz="UTC"), lambda t: next_open_utc(t, ac) + grace,
        adv_window=int(bt["adv_window"]), max_adv=bt["max_adv_participation"],
        min_trade_weight=pc["min_trade_weight"])
    n, o = pd.read_csv(folder / "nav.csv").iloc[-1], pd.read_csv(folder / "orders.csv")
    return {"nav": float(n["nav"]), "cash": float(n["cash"]), "drawdown": float(n["drawdown"]),
            "gross_exposure": float(n["gross_exposure"]), "positions": acct.state["units"],
            "pending_orders": acct.state["pending"], "last_bar": n["bar"], "new": new,
            "late_orders": int(o["late"].sum()), "reconciliation": acct.check() or "OK"}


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
    sub.add_parser("portfolio", help="multi-strategy portfolio research run").set_defaults(
        func=cmd_portfolio)
    da = sub.add_parser("dashboard", help="the one page: markets, economy, signals, strategies, risk")
    da.add_argument("--no-ingest", action="store_true", help="use stored prices, and official data saved in the last three hours")
    da.add_argument("--no-record", action="store_true", help="do not add this week's forecasts to the ledger")
    da.add_argument("--record-trials", action="store_true", help="add the signal tests to the trial register")
    da.add_argument("--pdf", action="store_true", help="also write the weekly market pages as a PDF")
    da.set_defaults(func=cmd_dashboard)
    sub.add_parser("preview", help="rebuild only the front page (range board and workbench) from the newest saved dashboard").set_defaults(func=cmd_preview)
    pr = sub.add_parser("premia", help="tests of risk premia and coin rankings (about 20 minutes the first time)")
    pr.add_argument("--end", help="first UTC day left out, YYYY-MM-DD (default: today)")
    pr.add_argument("--record-trials", action="store_true", help="add every setting to the trial register")
    pr.set_defaults(func=cmd_premia)
    cc = sub.add_parser("crosscheck", help="compare stored closes with second sources (Cboe, Coinbase, US Treasury, State Street)")
    cc.set_defaults(func=cmd_crosscheck)
    fu = sub.add_parser("fundamentals", help="statement analysis, valuation ranges, screening")
    fu.add_argument("--symbols", nargs="*")
    fu.add_argument("--ingest", action="store_true", help="download the latest annual statements")
    fu.add_argument("--as-of", help="use only periods assumed available by this date")
    fu.set_defaults(func=cmd_fundamentals)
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
