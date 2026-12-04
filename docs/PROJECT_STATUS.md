# CQTI — Project Status

Living tracker for development stages. Updated after each completed stage.
Last updated: 2026-12-05.

## Environment (audited)

| Item | State |
|---|---|
| Python | 3.12.10 in `.venv` — pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, duckdb 2.0.1, pyarrow 26.0.1, yfinance 1.8.0, pyyaml 6.0.4 |
| Test runner | `pytest` **not installed** → suite uses stdlib `unittest` (pytest-compatible) to avoid unapproved installs |
| R | 4.4.2 at `C:\Program Files\R\R-4.4.2` (roadmap mentions 4.5.x — not installed), base packages only |
| Stata 18 | not located; Stata steps skip cleanly until a path is set in `config/cqti.yaml` |

## Stage tracker

| Stage | Scope | Status |
|---|---|---|
| 1–16 | Charter, 20 skills (10 CFA + 10 trading), CLAUDE.md orchestration | Done (commits `8546d0e`, `af45c70`) |
| 17–18 | Six research agents verified (frontmatter, skills, no Agent tool, independent risk manager) | Done |
| 19–20 | Market data infrastructure: provider interface + yfinance, raw/processed/market Parquet layers, DuckDB view, validation (schema, duplicates, OHLC, missing sessions, flags), CLI `ingest`/`status`; 13 unit tests pass; live SPY 2024 smoke fetch passed validation (252 sessions) | Done |
| 21 | Research engine (`python/cqti/research/`): returns/vol (close-close, EWMA, Parkinson, Garman–Klass), descriptive stats, HAC mean test, PSR/DSR, stationary bootstrap, BH-FDR, sample/Ledoit–Wolf/EWMA covariance, HAC factor regression, PCA, ADF/KPSS/Ljung–Box/ARCH-LM, variance ratio, half-life, Engle–Granger, vol/trend/Markov-switching (filtered, train-only fit) regimes, trailing features, signal framework (NO TRADE + execution lag), R bridge (OLS reconciled with Python to 1e-8), Stata bridge (skips: not installed); 23 tests | Done |
| 22 | Strategies (`strategies/`, status IMPLEMENTED — not backtested): ts_momentum, xs_momentum, trend_following, mean_reversion, pairs_stat_arb, factor_mom_lowvol, vol_managed. Each has a full spec (hypothesis, data, entry/exit, sizing, stop/take-profit, costs, risk constraints, NO TRADE conditions, per-parameter rationale); shared stop overlay, caps, rebalance holding; 13 tests (spec completeness, warm-up/missing-data NO TRADE, look-ahead perturbation, behaviour) | Done |
| 23 | Backtesting (`backtesting/`): daily event loop, decide at close t → fill at open t+1; costs (commission+spread+slippage+sqrt impact, borrow, cash) from config; gross / net / 2× stress runs; ADV participation cap, missing-open blocking, stale marks, delisting exits, non-tradable indices; metrics (CAGR, total return, vol, Sharpe, Sortino, max DD + duration, Calmar, hit/win rate, profit factor, avg holding, turnover, cost drag, exposure, NO TRADE share, VaR/ES, alpha/beta/TE/IR); IS/OOS split, walk-forward with DSR, sensitivity, sub-periods, look-ahead audit; risk-engine hook; 14 tests | Done |
| 24 | Portfolio (`portfolio/`): inverse-vol, vol targeting, fixed-fractional, fractional Kelly, no-trade bands, mean-variance / min-variance / risk parity (NO TRADE on solver failure or no positive expected return), strategy allocation. Risk (`risk/`): frozen limits loaded only from owner-maintained `config/risk_limits.yaml` (absent ⇒ VETO; example template provided), APPROVE/RESIZE/VETO engine (position/short/liquidity caps, gross/net/asset-class, drawdown resize & halt, vol/VaR/ES, correlation crowding, hypothetical + historical stress), fail-closed, wired into the backtester; simulated-only `execution/`; 18 tests | Done |

| Wrap-up | CLI `backtest` / `strategies`, report writer (§13 sections, manifest, gross/net/stress NAV), real-data ingest of 17 symbols, research backtests for all 7 strategies | Done |

## Last end-to-end run (2026-12-05)

- **Ingest:** `run_cqti.py ingest`, yfinance, 2010-01-01 onwards. 17/17 symbols passed validation and none were quarantined.
- **Missing sessions:** US instruments report only the four known ad-hoc closures (2012-10-29/30, 2018-12-05, 2025-01-09). They were reported, not filled.
- **Flags:** ^VIX has 63 extreme-return flags and 3 bars on exchange holidays; all are flagged and kept.
- **Backtests:** `run_cqti.py backtest --strategy <name>` for each strategy.
  - IS is up to 2020-12-31; OOS is from 2021-01-01.
  - The walk-forward runs on IS only.
  - Figures are printed by the CLI and written to `reports/2026-12-04_<name>/` (the folder names use the run date in UTC).

| strategy | IS net Sharpe | OOS net Sharpe | WF deflated-Sharpe prob. | rule-based conclusion | risk-gated |
|---|---|---|---|---|---|
| ts_momentum | 0.514 | 0.808 | 0.9728 | consistent with hypothesis (not validated) | VETO → NO TRADE |
| xs_momentum | 0.578 | 0.961 | 0.9812 | consistent with hypothesis (not validated) | VETO → NO TRADE |
| trend_following | 0.550 | 0.742 | 0.8925 | no evidence of an edge | VETO → NO TRADE |
| mean_reversion | 0.426 | 0.484 | 0.8849 | no evidence of an edge | VETO → NO TRADE |
| pairs_stat_arb (XOM/XLE) | −0.076 | −0.345 | 0.0000 | no evidence of an edge (≈99% NO TRADE) | VETO → NO TRADE |
| factor_mom_lowvol | 0.952 | 0.931 | 0.9958 | consistent with hypothesis (not validated); **hindsight universe** | VETO → NO TRADE |
| vol_managed (SPY) | 0.921 | 0.821 | 0.9904 | consistent with hypothesis (not validated) | VETO → NO TRADE |

**Caveats that bound these results:**
- **Survivorship bias.** All universes are current constituents.
- **Hindsight bias in the factor strategy.** Its 5-stock universe consists of today's large caps.
- **DSR counts only each strategy's own variants.** It counts 4 per strategy, not the 28 tried across the project.
- **The OOS period (2021+) is not truly unseen.** The designer knows that market history.
- **Costs are assumptions, not calibrated.**
- **Walk-forward ignores the cost of switching variants.**

Status for every strategy is **BACKTESTED, NOT VALIDATED**.

## How to run

```powershell
.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -t .          # 81 tests
python run_cqti.py ingest                          # or: ingest --symbols SPY QQQ --start 2015-01-01
python run_cqti.py status
python run_cqti.py strategies
python run_cqti.py backtest --strategy ts_momentum # add --no-walk-forward for a quick run
```

## Unresolved issues / next steps

1. **No active risk limits.** The owner must write `config/risk_limits.yaml`; the example template is unapproved. Until then every proposal is VETO.
2. **Pre-registration.** Record hypotheses and success criteria in `research/` before any new OOS look, and keep a project-wide trial count for the DSR.
3. **Data.** The data has three gaps:
   - No delisted securities and no point-in-time fundamentals or index membership.
   - Costs are uncalibrated; real bid/ask data is needed.
   - Exchange closures are modelled only approximately; adding a maintained calendar would need an approved dependency.
4. **Validation still to do:**
   - Purged/embargoed CV for overlapping labels.
   - White's Reality Check / SPA across strategies.
   - Block-bootstrap confidence intervals in the reports.
   - Regime-conditional results.
5. **Tooling:**
   - Pin dependencies (requirements/lock file). This needs approval.
   - Stata 18 path is not configured.
   - R `renv` is not set up.
   - `models/` is empty: no forecasting/GARCH model module yet.
   - pytest is not installed; the suite runs under unittest.
6. **Engineering:**
   - The risk engine runs daily in Python; it is slow for large universes and should be vectorized or limited to rebalance days.
   - The walk-forward simulates each variant on the full sample.
