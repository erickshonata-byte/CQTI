"""CQTI command-line entry point. Research and simulation only: there are no live-trading commands.

Usage (from the repo root, with .venv active):
    python run_cqti.py ingest [--symbols SPY QQQ] [--start 2010-01-01] [--end 2024-12-31]
    python run_cqti.py status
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
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    configure_logging(args.log_level, resolve_path(cfg["paths"]["logs"]) / "cqti.log")
    return args.func(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
