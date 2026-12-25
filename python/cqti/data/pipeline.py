"""Ingest pipeline: provider -> raw (immutable) -> validate -> processed -> market -> DuckDB."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from ..logging_utils import get_logger
from ..manifest import build_manifest, write_json
from .crosscheck import official_bars
from .providers.base import DataProvider, ProviderError, RawFetch
from .storage import Storage, weekend_bars
from .validation import validate_ohlcv

log = get_logger(__name__)


@dataclass
class IngestSummary:
    ok: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    reports: dict[str, dict[str, Any]] = field(default_factory=dict)


def _vcfg(cfg: dict[str, Any], asset_class: str) -> dict[str, Any]:
    v = cfg["validation"]
    return {"extreme_return_threshold": float(v["extreme_return_threshold"][asset_class]),
            "stale_run_length": int(v["stale_run_length"]),
            "max_missing_session_ratio": float(v["max_missing_session_ratio"])}


def ingest(cfg: dict[str, Any], provider: DataProvider, storage: Storage,
           universe: dict[str, list[str]], start: str, end: str | None = None,
           interval: str = "1d", official: dict[str, Callable[[], RawFetch]] | None = None) -> IngestSummary:
    """Ingest every symbol; a failure on one symbol is recorded and does not stop the others.
    `official`: symbols whose publisher's own bars replace wrong ones (crosscheck.OFFICIAL)."""
    summary = IngestSummary()
    for asset_class, symbols in universe.items():
        for sym in symbols:
            try:
                raw = provider.fetch_ohlcv(sym, start, end, interval)
                raw_path = storage.write_raw(raw, provider.license_note, provider.limitations)
                canon = provider.normalize(raw, asset_class)
                # in-progress bars (not final at retrieval time) are never stored as final
                partial = (canon["available_at"] > pd.Timestamp.now(tz="UTC")) | weekend_bars(canon, asset_class)
                if partial.any():
                    log.info("%s: %d in-progress bar(s) not stored", sym, int(partial.sum()))
                    canon = canon.loc[~partial]
                inputs, fixed = [raw_path.as_posix()], []
                if sym in (official or {}):
                    try:
                        own = official[sym]()
                        canon, fixed = official_bars(canon, own.frame)
                        inputs.append(storage.write_raw(own, "Published by the index owner; personal research use.").as_posix())
                        log.info("%s: %d bar(s) replaced by the publisher's", sym, len(fixed))
                    except (OSError, ValueError, KeyError) as e:      # keep the provider's bars and say so
                        log.warning("%s: publisher's bars not used: %s", sym, e)
                res = validate_ohlcv(canon, asset_class, **_vcfg(cfg, asset_class))
                rep = res.report.to_dict()
                storage.write_processed(res.valid, res.quarantine, sym, asset_class, rep)
                if len(res.valid):
                    storage.write_market(res.valid, sym, asset_class, {
                        "raw_inputs": inputs, "replaced_bars": fixed, "provider": provider.name,
                        "validation_passed": res.report.passed})
                summary.reports[sym] = rep
                summary.ok.append(sym)
                log.info("%s: %d valid, %d quarantined, passed=%s", sym, res.report.rows_valid,
                         res.report.rows_quarantined, res.report.passed)
            except (ProviderError, ValueError, OSError) as e:
                summary.failed[sym] = str(e)
                log.error("%s: ingest failed: %s", sym, e)
    storage.refresh_catalog()
    write_json(storage.root / "processed" / "ingest_manifest.json", build_manifest(
        "ingest_run", provider=provider.name, start=start, end=end, interval=interval,
        universe=universe, ok=summary.ok, failed=summary.failed))
    return summary
