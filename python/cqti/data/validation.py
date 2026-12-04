"""Ingest validation. Bad rows are quarantined with a reason; anomalies are flagged; gaps are
reported. Nothing is ever filled, interpolated or silently dropped (CLAUDE.md §5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .calendars import expected_sessions
from .schema import CANONICAL_COLUMNS, PRICE_COLUMNS


@dataclass
class ValidationReport:
    symbol: str
    rows_in: int = 0
    rows_valid: int = 0
    rows_quarantined: int = 0
    identical_duplicates_dropped: int = 0
    quarantine_reasons: dict[str, int] = field(default_factory=dict)
    flags: dict[str, int] = field(default_factory=dict)
    missing_sessions: list[str] = field(default_factory=list)
    missing_session_ratio: float = 0.0
    passed: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class ValidationResult:
    valid: pd.DataFrame        # rows fit for market layer (with flag columns)
    quarantine: pd.DataFrame   # rejected rows with `quarantine_reason`
    report: ValidationReport


def validate_ohlcv(df: pd.DataFrame, asset_class: str, *, extreme_return_threshold: float,
                   stale_run_length: int, max_missing_session_ratio: float) -> ValidationResult:
    """Validate one symbol's canonical OHLCV frame."""
    symbol = str(df["symbol"].iloc[0]) if len(df) else "?"
    rep = ValidationReport(symbol=symbol, rows_in=len(df))

    # 1. Schema / dtypes
    missing_cols = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing_cols:
        rep.passed = False
        rep.notes.append(f"missing columns {missing_cols}")
        return ValidationResult(df.iloc[0:0], df.assign(quarantine_reason="schema"), rep)
    bad_types = [c for c, t in CANONICAL_COLUMNS.items() if str(df[c].dtype) != t
                 and not (t == "string" and str(df[c].dtype).startswith("string"))]
    if bad_types:
        rep.notes.append(f"unexpected dtypes in {bad_types}")
        rep.passed = False

    d = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    reason = pd.Series("", index=d.index, dtype="object")

    def mark(mask: pd.Series, why: str) -> None:
        mask = mask & (reason == "")
        if mask.any():
            reason[mask] = why
            rep.quarantine_reasons[why] = rep.quarantine_reasons.get(why, 0) + int(mask.sum())

    # 2. Duplicate timestamps: identical copies collapse; conflicting copies are quarantined.
    dup_all = d.duplicated(subset=["symbol", "ts"], keep=False)
    if dup_all.any():
        exact = d.duplicated(keep="first")
        rep.identical_duplicates_dropped = int(exact.sum())
        if exact.any():
            rep.notes.append(f"{int(exact.sum())} byte-identical duplicate rows collapsed")
        d = d[~exact].reset_index(drop=True)
        reason = reason[~exact.values].reset_index(drop=True)
        conflict = d.duplicated(subset=["symbol", "ts"], keep=False)
        mark(conflict, "conflicting_duplicate_ts")

    # 3. Missing values in OHLC
    mark(d[list(PRICE_COLUMNS)].isna().any(axis=1), "missing_ohlc")
    # 4. Non-positive prices / negative volume
    mark((d[list(PRICE_COLUMNS)] <= 0).any(axis=1), "non_positive_price")
    mark(d["volume"] < 0, "negative_volume")
    # 5. OHLC consistency
    hi_bad = d["high"] < d[["open", "close", "low"]].max(axis=1)
    lo_bad = d["low"] > d[["open", "close"]].min(axis=1)
    mark(hi_bad | lo_bad, "invalid_ohlc")

    valid = d[reason == ""].copy()
    quarantine = d[reason != ""].assign(quarantine_reason=reason[reason != ""])

    # 6. Flags (kept, not removed): missing adj_close, extreme returns, stale prints.
    valid["flag_missing_adj_close"] = valid["adj_close"].isna()
    ret = valid["close"].pct_change()
    valid["flag_extreme_return"] = ret.abs() > extreme_return_threshold
    same = valid["close"].diff().eq(0)
    run = same.groupby((~same).cumsum()).cumsum()
    valid["flag_stale"] = run >= (stale_run_length - 1)
    for f in ("flag_missing_adj_close", "flag_extreme_return", "flag_stale"):
        rep.flags[f] = int(valid[f].sum())

    # 7. Missing sessions (reported only)
    if len(valid):
        exp = expected_sessions(asset_class, valid["ts"].min(), valid["ts"].max())
        have = pd.DatetimeIndex(valid["ts"])
        miss = exp.difference(have)
        rep.missing_sessions = [t.strftime("%Y-%m-%d") for t in miss]
        rep.missing_session_ratio = float(len(miss) / max(len(exp), 1))
        extra = have.difference(exp)
        if len(extra):
            rep.notes.append(f"{len(extra)} bars on non-expected sessions "
                             f"(first: {extra[0]:%Y-%m-%d}); kept and flagged")
        valid["flag_unexpected_session"] = ~have.isin(exp)
        rep.flags["flag_unexpected_session"] = int(valid["flag_unexpected_session"].sum())
    else:
        valid["flag_unexpected_session"] = pd.Series(dtype=bool)
        rep.notes.append("no valid rows")
        rep.passed = False

    if rep.missing_session_ratio > max_missing_session_ratio:
        rep.passed = False
        rep.notes.append(f"missing-session ratio {rep.missing_session_ratio:.4f} exceeds "
                         f"{max_missing_session_ratio}")

    rep.rows_valid = len(valid)
    rep.rows_quarantined = len(quarantine)
    return ValidationResult(valid.reset_index(drop=True), quarantine.reset_index(drop=True), rep)

