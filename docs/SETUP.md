# CQTI — Installation and Setup

## Requirements (observed on the development machine)

| Component | Version | Needed for |
|---|---|---|
| Windows 11 + PowerShell | — | commands below (Git Bash also works) |
| Python | 3.12.10 | everything |
| Python packages | numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, duckdb 2.0.1, pyarrow 26.0.1, yfinance 1.8.0, PyYAML 6.0.4 | core |
| R | 4.4.2 with 165 packages (incl. lmtest, zoo, boot, MASS, nlme, Matrix, quadprog, data.table, digest); sandwich, rugarch, urca, tseries, plm, fixest, strucchange, vars, MSwM, arrow, duckdb are NOT installed (approval needed) | optional cross-checks (`R/`) |
| Stata | 18 | optional; bridge skips when not configured |
| Git | any recent | version control |

The dependencies are **not yet pinned in a lock file**. Under CLAUDE.md §4, the owner must approve pinning before any install, upgrade or removal of packages.

## Fresh machine setup

1. **Clone the repository** and open a terminal at the repo root.
2. **Create the environment.** Do this only with owner approval of the package list above.
   ```powershell
   python -m venv .venv
   ```
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   ```powershell
   pip install numpy pandas scipy statsmodels scikit-learn duckdb pyarrow yfinance pyyaml
   ```
3. **Configure tool paths** in `config/cqti.yaml` under `tools`:
   - `rscript`: the full path to `Rscript.exe`. R does not need to be on PATH.
   - `stata`: the path to the Stata executable, or `null` to skip Stata steps.
4. **Verify the installation:**
   ```powershell
   python -m unittest discover -s tests -t .
   ```
   The suite has 86 tests. The R reconciliation test skips if R is not configured.
5. **Ingest data.** This needs network access to Yahoo Finance.
   ```powershell
   python run_cqti.py ingest
   ```
   ```powershell
   python run_cqti.py status
   ```
6. **Risk limits.** These are for the owner only.
   - Until `config/risk_limits.yaml` exists, every risk-gated run and every paper decision is **VETO / NO TRADE**.
   - To enable approvals, the owner copies `config/risk_limits.example.yaml` to `config/risk_limits.yaml`, reviews and calibrates every value, and commits the change with a rationale.
   - Claude and the strategies must never create or edit this file.

## Configuration files

| File | Purpose | Who edits |
|---|---|---|
| `config/cqti.yaml` | paths, tools, universe, validation thresholds, costs, backtest settings, per-strategy runs | researcher, through reviewed commits |
| `config/risk_limits.example.yaml` | template only, never read by the engine | — |
| `config/risk_limits.yaml` | **active** risk limits (absent today) | **human owner only** |

Never put credentials in config files; CQTI needs none.
