"""Parquet layers + DuckDB catalog.

Layout (relative to the configured data root):
    raw/<provider>/<symbol>/<retrieved_utc>.parquet (+ .json manifest)  immutable, write-once
    processed/ohlcv/<asset_class>/<symbol>.parquet (+ _validation.json)  validated + flag columns
    processed/quarantine/<symbol>.parquet                                rejected rows + reason
    market/ohlcv/asset_class=<ac>/<symbol>.parquet (+ .lineage.json)     canonical market table
    cqti.duckdb : view `ohlcv` over market/ohlcv/**/*.parquet
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd

from ..manifest import build_manifest, sha256_file, write_json
from .providers.base import RawFetch


def safe_name(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


class Storage:
    def __init__(self, data_root: str | Path, duckdb_path: str | Path | None = None) -> None:
        self.root = Path(data_root)
        self.duckdb_path = Path(duckdb_path) if duckdb_path else self.root / "cqti.duckdb"

    # ---- raw (immutable) -------------------------------------------------------------
    def write_raw(self, raw: RawFetch, license_note: str = "",
                  limitations: Iterable[str] = ()) -> Path:
        d = self.root / "raw" / raw.provider / safe_name(raw.symbol)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{raw.retrieved_utc}.parquet"
        if path.exists():
            raise FileExistsError(f"raw file already exists (raw layer is immutable): {path}")
        raw.frame.to_parquet(path, index=True)
        write_json(path.with_suffix(".json"), build_manifest(
            "raw_extract", provider=raw.provider, symbol=raw.symbol, interval=raw.interval,
            request=raw.request, retrieved_utc=raw.retrieved_utc, rows=len(raw.frame),
            sha256=sha256_file(path), license_note=license_note,
            limitations=list(limitations)))
        return path

    # ---- processed -------------------------------------------------------------------
    def write_processed(self, valid: pd.DataFrame, quarantine: pd.DataFrame, symbol: str,
                        asset_class: str, report: dict[str, Any]) -> Path:
        d = self.root / "processed" / "ohlcv" / asset_class
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{safe_name(symbol)}.parquet"
        valid.to_parquet(path, index=False)
        write_json(d / f"{safe_name(symbol)}_validation.json", report)
        if len(quarantine):
            q = self.root / "processed" / "quarantine"
            q.mkdir(parents=True, exist_ok=True)
            quarantine.to_parquet(q / f"{safe_name(symbol)}.parquet", index=False)
        return path

    # ---- market ----------------------------------------------------------------------
    def write_market(self, df: pd.DataFrame, symbol: str, asset_class: str,
                     lineage: dict[str, Any]) -> Path:
        d = self.root / "market" / "ohlcv" / f"asset_class={asset_class}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{safe_name(symbol)}.parquet"
        df.drop(columns=["asset_class"]).to_parquet(path, index=False)
        write_json(path.with_suffix(".lineage.json"),
                   build_manifest("market_table", symbol=symbol, asset_class=asset_class,
                                  rows=len(df), sha256=sha256_file(path), **lineage))
        return path

    def refresh_catalog(self) -> None:
        glob = (self.root / "market" / "ohlcv" / "**" / "*.parquet").as_posix()
        files = list((self.root / "market" / "ohlcv").glob("**/*.parquet"))
        con = duckdb.connect(str(self.duckdb_path))
        try:
            if files:
                con.execute(f"CREATE OR REPLACE VIEW ohlcv AS SELECT * FROM read_parquet("
                            f"'{glob}', hive_partitioning=true, union_by_name=true)")
        finally:
            con.close()

    def read_market(self, symbols: Iterable[str] | None = None, start: str | None = None,
                    end: str | None = None) -> pd.DataFrame:
        """Long-format canonical bars from the market layer (empty frame if none)."""
        base = self.root / "market" / "ohlcv"
        if not list(base.glob("**/*.parquet")):
            return pd.DataFrame()
        glob = (base / "**" / "*.parquet").as_posix()
        where, params = [], []
        if symbols is not None:
            syms = list(symbols)
            where.append(f"symbol IN ({','.join(['?'] * len(syms))})")
            params += syms
        if start:
            where.append("ts >= ?")
            params.append(pd.Timestamp(start, tz="UTC").to_pydatetime())
        if end:
            where.append("ts <= ?")
            params.append(pd.Timestamp(end, tz="UTC").to_pydatetime())
        sql = (f"SELECT * FROM read_parquet('{glob}', hive_partitioning=true, "
               f"union_by_name=true)" + (f" WHERE {' AND '.join(where)}" if where else "")
               + " ORDER BY symbol, ts")
        con = duckdb.connect()
        try:
            con.execute("SET TimeZone = 'UTC'")  # deterministic regardless of machine locale
            df = con.execute(sql, params).df()
        finally:
            con.close()
        for col in ("ts", "available_at"):
            if col in df.columns:
                s = pd.to_datetime(df[col])
                df[col] = s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")
        return df


def wide_prices(long: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """Pivot long bars to a date x symbol frame. Missing bars stay NaN (never filled)."""
    if long.empty:
        return pd.DataFrame()
    out = long.pivot(index="ts", columns="symbol", values=field).sort_index()
    out.columns.name = None
    return out
