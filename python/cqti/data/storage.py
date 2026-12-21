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


def merge_history(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Splice a newly fetched window onto stored history instead of replacing it.

    Rows of `new` win on overlapping dates. Stored rows dated before the new window are kept;
    their `adj_close` is rescaled by the back-adjustment ratio new/old at the first common
    date (back-adjustment multiplies all earlier history by one factor), so adjusted series
    stay continuous. Raw OHLC are never changed. If the windows share no date the splice is
    refused (ValueError) and the caller keeps the stored file untouched."""
    info: dict[str, Any] = {"kept_rows": 0, "adj_rescale": 1.0}
    if old is None or old.empty or new.empty:
        return new, info
    end = new["ts"].max()
    later = old[old["ts"] > end]
    if not later.empty:
        # A window ending before stored history ends: splice the front first, then put it on
        # the stored (more recent) adjustment basis and keep the later stored rows.
        front, info = merge_history(old[old["ts"] <= end], new)
        common = front.merge(old[["ts", "adj_close"]], on="ts", suffixes=("", "_old"))
        common = common[common["adj_close"].notna() & (common["adj_close"] != 0)
                        & common["adj_close_old"].notna()]
        if common.empty:
            raise ValueError("new window shares no date with stored history; refusing to "
                             "overwrite")
        last = common.sort_values("ts").iloc[-1]
        k2 = float(last["adj_close_old"] / last["adj_close"])
        front = front.copy()
        front["adj_close"] = front["adj_close"] * k2
        cols = [c for c in front.columns if c in later.columns]
        out = pd.concat([front[cols], later[cols]], ignore_index=True).sort_values("ts")
        info.update(kept_later_rows=int(len(later)), later_basis_rescale=k2)
        return out.reset_index(drop=True), info
    start = new["ts"].min()
    keep = old[old["ts"] < start]
    if keep.empty:
        return new, info
    common = new.merge(old[["ts", "adj_close"]], on="ts", suffixes=("", "_old"))
    common = common[common["adj_close_old"].notna() & (common["adj_close_old"] != 0)
                    & common["adj_close"].notna()]
    if common.empty:
        raise ValueError(f"new window starting {start} shares no date with stored history; "
                         "refusing to overwrite (re-run without --start)")
    first = common.sort_values("ts").iloc[0]
    k = float(first["adj_close"] / first["adj_close_old"])
    keep = keep.copy()
    keep["adj_close"] = keep["adj_close"] * k
    cols = [c for c in new.columns if c in keep.columns]
    out = pd.concat([keep[cols], new[cols]], ignore_index=True).sort_values("ts")
    info.update(kept_rows=int(len(keep)), adj_rescale=k, rescale_date=str(first["ts"]))
    return out.reset_index(drop=True), info


def weekend_bars(df: pd.DataFrame, asset_class: str) -> pd.Series:
    """Daily bars dated on a weekend for a market that is closed then. Yahoo dates the first hours of Monday's futures session to
    Sunday, so such a bar is an unfinished session and not a close. Crypto trades every day and keeps them."""
    if asset_class == "crypto":
        return pd.Series(False, index=df.index)
    return pd.to_datetime(df["ts"], utc=True).dt.day_of_week >= 5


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
        old = pd.read_parquet(path) if path.exists() else None
        valid, info = merge_history(old, valid)
        valid.to_parquet(path, index=False)
        write_json(d / f"{safe_name(symbol)}_validation.json", {**report, "merge": info})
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
        new = df.drop(columns=["asset_class"])
        old = pd.read_parquet(path) if path.exists() else None
        out, info = merge_history(old, new)
        out = out.loc[~weekend_bars(out, asset_class)].reset_index(drop=True)
        out.to_parquet(path, index=False)
        write_json(path.with_suffix(".lineage.json"),
                   build_manifest("market_table", symbol=symbol, asset_class=asset_class,
                                  rows=len(out), sha256=sha256_file(path), merge=info,
                                  **lineage))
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
