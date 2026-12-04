"""Python -> R / Stata bridges (CLAUDE.md §10). Executable paths come from config `tools`.
Hand-offs use explicit CSV files in a work directory; outputs come back as CSV.
If a tool is not configured or not installed, BridgeUnavailable is raised (callers skip cleanly).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import REPO_ROOT
from ..logging_utils import get_logger

log = get_logger(__name__)


class BridgeUnavailable(RuntimeError):
    pass


def _exe(cfg: dict[str, Any], tool: str) -> Path:
    p = (cfg.get("tools") or {}).get(tool)
    if not p:
        raise BridgeUnavailable(f"{tool} path not configured (config tools.{tool})")
    path = Path(p)
    if not path.exists():
        raise BridgeUnavailable(f"{tool} not found at {path}")
    return path


def run_rscript(cfg: dict[str, Any], script: str | Path, args: list[str],
                timeout: int = 300) -> subprocess.CompletedProcess:
    exe = _exe(cfg, "rscript")
    cmd = [str(exe), "--vanilla", str(script), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO_ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Rscript failed ({res.returncode}): {res.stderr.strip()[-2000:]}")
    return res


def run_stata_do(cfg: dict[str, Any], dofile: str | Path, args: list[str],
                 timeout: int = 600) -> subprocess.CompletedProcess:
    exe = _exe(cfg, "stata")
    cmd = [str(exe), "/e", "do", str(dofile), *args]   # Windows batch mode
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO_ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Stata failed ({res.returncode}): {res.stderr.strip()[-2000:]}")
    return res


def ols_crosscheck_r(cfg: dict[str, Any], y: pd.Series, X: pd.DataFrame,
                     workdir: str | Path) -> pd.DataFrame:
    """Estimate y ~ 1 + X in R (base lm) and return coefficients (term, estimate, std_error)."""
    w = Path(workdir)
    w.mkdir(parents=True, exist_ok=True)
    inp, out = w / "ols_in.csv", w / "ols_out_r.csv"
    pd.concat([y.rename("y"), X], axis=1).dropna().to_csv(inp, index=False)
    run_rscript(cfg, REPO_ROOT / "R" / "ols_crosscheck.R",
                [inp.as_posix(), out.as_posix(), (w / "ols_crosscheck_r.log").as_posix()])
    return pd.read_csv(out)


def ols_crosscheck_stata(cfg: dict[str, Any], y: pd.Series, X: pd.DataFrame,
                         workdir: str | Path) -> pd.DataFrame:
    w = Path(workdir)
    w.mkdir(parents=True, exist_ok=True)
    inp, out = w / "ols_in.csv", w / "ols_out_stata.csv"
    pd.concat([y.rename("y"), X], axis=1).dropna().to_csv(inp, index=False)
    run_stata_do(cfg, REPO_ROOT / "stata" / "ols_crosscheck.do", [inp.as_posix(), out.as_posix()])
    return pd.read_csv(out)
