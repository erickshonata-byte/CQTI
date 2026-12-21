"""Project-wide, append-only trial register (CQTI econometrics Phase 1, 2026-12-08).

Every evaluated strategy variant — successful, unsuccessful, rejected or inconclusive — is
appended as one JSON line to a register file (`research.trial_register` in config). The file is
never rewritten: records are only appended, and each line carries the SHA-256 of the previous
line, so editing or deleting an earlier record is detectable (`TrialRegister.verify`).

Record fields (all records):
  trial_id      unique per record, "T<sequence>-<key prefix>"
  trial_key     deterministic hash of (strategy, universe, params, segment). A rerun of the same
                variant on the same segment has the same key, so reruns do not inflate the trial
                count; a different segment (e.g. IS vs OOS) or parameter set is a new trial.
  recorded_utc, source (backtest / walk_forward_variant / sensitivity / compare ...)
  strategy, universe (sorted symbols), params, segment, date_range [start, end], benchmark,
  hypothesis, test_results (dict), classification (or None), metrics (must include
  `sr_per_period`, the non-annualized net Sharpe used for multiple-testing statistics, and
  `ppy`), provenance (git commit, dirty flag, config hash, data hash), prev_hash, hash.

MULTIPLE-TESTING STATUS. `multiple_testing_summary` and `register_deflated_sharpe` make the
deflated Sharpe ratio aware of the full recorded trial history (distinct trial keys) instead
of only the local parameter grid. This is NOT a full correction: recorded trials are strongly
correlated (DSR assumes independent trials, so the count overstates the effective number of
trials while the cross-trial Sharpe variance mixes universes and segments), trials run before
the register existed (before 2026-12-08) are missing, and the methodology has not been
validated. Results must be labelled accordingly.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.manifest import git_commit, git_dirty, utc_now

from .stats import deflated_sharpe_ratio, expected_max_sharpe

SCHEMA_VERSION = 1
GENESIS = "0" * 64
REQUIRED = ("strategy", "universe", "params", "segment", "date_range", "benchmark",
            "hypothesis", "test_results", "metrics", "source")
CAVEAT = ("Register-aware DSR: NOT a full multiple-testing correction. Trials are correlated "
          "(the count overstates independent trials), Sharpe variance mixes universes and "
          "segments, trials before 2026-12-08 are not recorded, and the method is not yet "
          "validated. Descriptive only; the pre-specified screen still uses the local-grid DSR.")


def _canon(obj: Any) -> str:
    """Canonical JSON (sorted keys, no whitespace) used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def _default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


def _clean(obj: Any) -> Any:
    """Round-trip through canonical JSON; non-finite floats become null (JSON has no NaN)."""
    def fix(x):
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, dict):
            return {str(k): fix(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [fix(v) for v in x]
        return x
    return fix(json.loads(json.dumps(obj, default=_default)))


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def trial_key(strategy: str, universe, params: dict[str, Any], segment: str) -> str:
    """Deterministic identity of a trial; independent of dict ordering and of run time."""
    return sha256_text(_canon({"strategy": strategy, "universe": sorted(universe),
                               "params": _clean(params), "segment": segment}))


def config_hash(cfg: dict[str, Any]) -> str:
    return sha256_text(_canon(_clean(cfg)))


def frame_hash(df: pd.DataFrame | pd.Series) -> str:
    """Content hash of a price frame (index + values), for provenance."""
    h = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()


@lru_cache(1)
def _git() -> dict[str, Any]:
    """Repository state, read once per process: one run has one code version."""
    return {"git_commit": git_commit(), "git_dirty": git_dirty()}


def make_trial(*, source: str, strategy: str, universe, params: dict[str, Any], segment: str,
               date_range, benchmark: str | None, hypothesis: str,
               test_results: dict[str, Any] | None, metrics: dict[str, Any],
               classification: str | None = None, cfg: dict[str, Any] | None = None,
               data_hash: str | None = None, note: str | None = None) -> dict[str, Any]:
    """Build a register record (without id/hash fields, which `append` adds)."""
    if "sr_per_period" not in metrics:
        raise ValueError("metrics must include 'sr_per_period' (non-annualized net Sharpe)")
    rec = {"schema": SCHEMA_VERSION, "source": source, "strategy": strategy,
           "universe": sorted(universe), "params": params, "segment": segment,
           "date_range": list(date_range) if date_range else None, "benchmark": benchmark,
           "hypothesis": hypothesis, "test_results": test_results or {},
           "classification": classification, "metrics": metrics, "note": note,
           "provenance": {**_git(),
                          "config_hash": config_hash(cfg) if cfg is not None else None,
                          "data_hash": data_hash}}
    rec = _clean(rec)
    rec["trial_key"] = trial_key(strategy, universe, params, segment)
    return rec


class TrialRegister:
    """Append-only JSONL register with a SHA-256 hash chain."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    # -- reading -------------------------------------------------------------------------
    def _lines(self) -> list[str]:
        if not self.path.exists():
            return []
        return [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def read(self) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in self._lines()]

    def verify(self) -> tuple[bool, list[str]]:
        """Check the hash chain and record hashes. Returns (ok, problems)."""
        problems, prev, ids = [], GENESIS, set()
        for i, ln in enumerate(self._lines(), start=1):
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                problems.append(f"line {i}: not valid JSON")
                prev = sha256_text(ln)
                continue
            body = {k: v for k, v in rec.items() if k != "hash"}
            if rec.get("prev_hash") != prev:
                problems.append(f"line {i}: prev_hash does not match line {i - 1}")
            if rec.get("hash") != sha256_text(_canon(body)):
                problems.append(f"line {i}: record hash mismatch (edited?)")
            if rec.get("trial_id") in ids:
                problems.append(f"line {i}: duplicate trial_id {rec.get('trial_id')}")
            ids.add(rec.get("trial_id"))
            prev = sha256_text(ln)
        return (not problems), problems

    # -- writing (append only) -----------------------------------------------------------
    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        """Append one record. Refuses to write if the existing chain does not verify."""
        missing = [k for k in REQUIRED if k not in record]
        if missing:
            raise ValueError(f"trial record missing fields: {missing}")
        ok, problems = self.verify()
        if not ok:
            raise RuntimeError(f"trial register {self.path} failed verification; not appending: "
                               f"{problems[:3]}")
        lines = self._lines()
        prev = sha256_text(lines[-1]) if lines else GENESIS
        rec = {k: v for k, v in _clean(record).items() if k not in ("hash", "prev_hash",
                                                                     "trial_id", "recorded_utc")}
        rec.setdefault("trial_key", trial_key(rec["strategy"], rec["universe"], rec["params"],
                                              rec["segment"]))
        rec["trial_id"] = f"T{len(lines) + 1:06d}-{rec['trial_key'][:8]}"
        rec["recorded_utc"] = utc_now()
        rec["prev_hash"] = prev
        rec["hash"] = sha256_text(_canon(rec))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(_canon(rec) + "\n")
        return rec

    def append_many(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.append(r) for r in records]

    # -- multiple-testing statistics -----------------------------------------------------
    def distinct(self, strategy: str | None = None, universe=None) -> list[dict[str, Any]]:
        """Latest record per trial_key, optionally filtered by strategy and universe."""
        latest: dict[str, dict[str, Any]] = {}
        uni = sorted(universe) if universe is not None else None
        for r in self.read():
            if strategy is not None and r.get("strategy") != strategy:
                continue
            if uni is not None and r.get("universe") != uni:
                continue
            latest[r["trial_key"]] = r
        return list(latest.values())

    def multiple_testing_summary(self, strategy: str | None = None,
                                 universe=None) -> dict[str, Any]:
        """Distinct-trial count and cross-trial variance of per-period Sharpe for a scope."""
        recs = self.distinct(strategy, universe)
        sr = np.array([r["metrics"].get("sr_per_period") for r in recs
                       if r["metrics"].get("sr_per_period") is not None], dtype=float)
        sr = sr[np.isfinite(sr)]
        return {"scope": {"strategy": strategy, "universe": sorted(universe) if universe else None},
                "n_records": len(self.read()), "n_distinct_trials": len(recs),
                "n_with_sharpe": int(len(sr)),
                "var_sr_per_period": float(np.var(sr, ddof=1)) if len(sr) > 1 else float("nan"),
                "n_rejected": sum(1 for r in recs if r.get("classification") == "REJECTED"),
                "caveat": CAVEAT}


def register_deflated_sharpe(r: pd.Series, register: TrialRegister, strategy: str | None,
                             universe=None) -> dict[str, Any]:
    """DSR of returns `r` deflated by the register's distinct trials in the given scope
    (strategy+universe family, or project-wide with strategy=None). Not a full correction:
    see CAVEAT."""
    s = register.multiple_testing_summary(strategy, universe)
    n, v = s["n_with_sharpe"], s["var_sr_per_period"]
    ok = n > 1 and np.isfinite(v) and len(r.dropna()) > 10
    return {**s, "expected_max_sr_per_period": expected_max_sharpe(n, v) if ok else float("nan"),
            "dsr_prob": deflated_sharpe_ratio(r, n, v) if ok else float("nan")}
