"""Build trial-register records from backtest / walk-forward / sensitivity / comparison outputs.

Every evaluated variant is recorded, whatever its outcome (CLAUDE.md §2.8: failed experiments
are recorded, not deleted). Segments are labelled so that a rerun of the same variant on the same
window maps to the same trial key:
  IS  window: "IS <first bar>..<last IS bar>"   (fixed once the IS boundary is fixed)
  OOS window: "OOS <oos_start>.."               (open-ended; reruns on newer data = same trial)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cqti.research.trials import TrialRegister, frame_hash, make_trial, register_deflated_sharpe


def _sr_pp(sharpe_ann: float | None, ppy: int) -> float | None:
    if sharpe_ann is None or not np.isfinite(sharpe_ann):
        return None
    return float(sharpe_ann) / float(np.sqrt(ppy))


def is_segment(first: str, is_end: str) -> str:
    return f"IS {first}..{is_end}"


def oos_segment(oos_start: str) -> str:
    return f"OOS {pd.Timestamp(oos_start).date()}.."


def walk_forward_records(wf: dict[str, Any], *, strategy: str, universe: list[str],
                         base_params: dict[str, Any], hypothesis: str, benchmark: str | None,
                         ppy: int, cfg: dict, data_hash: str | None) -> list[dict[str, Any]]:
    """One record per walk-forward grid variant (IS window, per-period net Sharpe)."""
    out = []
    win = wf.get("window")
    for g, sr in zip(wf.get("variant_params", []), wf.get("variant_sharpes", [])):
        sr = None if sr is None or not np.isfinite(sr) else float(sr)
        out.append(make_trial(
            source="walk_forward_variant", strategy=strategy, universe=universe,
            params={**base_params, **g}, segment=is_segment(*win) if win else "IS",
            date_range=win, benchmark=benchmark, hypothesis=hypothesis,
            test_results={}, classification=None, cfg=cfg, data_hash=data_hash,
            metrics={"sr_per_period": sr, "sharpe_ann": sr * np.sqrt(ppy) if sr is not None
                     else None, "ppy": ppy},
            note="net returns over the walk-forward window; selection candidate only"))
    return out


def sensitivity_records(rows: list[dict[str, Any]], *, strategy: str, universe: list[str],
                        base_params: dict[str, Any], hypothesis: str, benchmark: str | None,
                        ppy: int, window: list[str], cfg: dict, data_hash: str | None,
                        param_key: str | None = None) -> list[dict[str, Any]]:
    """One record per sensitivity row. Rows are either `sensitivity_grid` rows (with 'param' and
    'value') or `sensitivity` rows (column named after `param_key`)."""
    out = []
    for r in rows:
        name = r.get("param", param_key)
        val = r.get("value", r.get(param_key)) if param_key else r.get("value")
        if isinstance(val, (np.integer,)):
            val = int(val)
        elif isinstance(val, (np.floating,)):
            val = float(val)
        out.append(make_trial(
            source="sensitivity", strategy=strategy, universe=universe,
            params={**base_params, name: val}, segment=is_segment(*window), date_range=window,
            benchmark=benchmark, hypothesis=hypothesis, test_results={}, classification=None,
            cfg=cfg, data_hash=data_hash,
            metrics={"sr_per_period": _sr_pp(r.get("sharpe"), ppy), "sharpe_ann": r.get("sharpe"),
                     "stress_sharpe_ann": r.get("stress_sharpe"), "ppy": ppy}))
    return out


def main_run_record(*, source: str, strategy: str, universe: list[str], params: dict[str, Any],
                    hypothesis: str, benchmark: str | None, metrics: dict[str, Any], ppy: int,
                    oos_start: str, sample: list[str], cfg: dict, data_hash: str | None,
                    test_results: dict[str, Any] | None = None,
                    classification: str | None = None) -> dict[str, Any]:
    """The default-parameter run, recorded on its OOS segment (IS metrics kept alongside)."""
    o = metrics.get("out_of_sample", {})
    i = metrics.get("in_sample", {})
    return make_trial(
        source=source, strategy=strategy, universe=universe, params=params,
        segment=oos_segment(oos_start), date_range=[str(pd.Timestamp(oos_start).date()), sample[1]],
        benchmark=benchmark, hypothesis=hypothesis, test_results=test_results or {},
        classification=classification, cfg=cfg, data_hash=data_hash,
        metrics={"sr_per_period": _sr_pp(o.get("sharpe"), ppy), "ppy": ppy,
                 "oos_sharpe_ann": o.get("sharpe"), "oos_stress_sharpe_ann": o.get("stress_sharpe"),
                 "oos_cagr": o.get("cagr"), "is_sharpe_ann": i.get("sharpe"),
                 "is_stress_sharpe_ann": i.get("stress_sharpe"), "sample": sample})


def record_and_deflate(register: TrialRegister, records: list[dict[str, Any]],
                       oos_returns: pd.Series | None, strategy: str,
                       universe: list[str]) -> dict[str, Any] | None:
    """Append `records`, then compute register-aware DSR of the walk-forward stitched returns
    for the strategy/universe family and project-wide. Returns None if there are no returns."""
    register.append_many(records)
    if oos_returns is None or len(oos_returns) == 0:
        return None
    fam = register_deflated_sharpe(oos_returns, register, strategy, universe)
    proj = register_deflated_sharpe(oos_returns, register, None, None)
    return {"family": {k: v for k, v in fam.items() if k != "caveat"},
            "project": {k: v for k, v in proj.items() if k != "caveat"},
            "caveat": fam["caveat"]}


def data_hash(close: pd.DataFrame) -> str:
    return frame_hash(close)
