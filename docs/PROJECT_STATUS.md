# CQTI — Project Status

Living tracker for development stages. Updated after each completed stage.
Last updated: 2026-12-04.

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

## Next task

Wrap-up — CLI backtest/report, end-to-end run on real data, docs.
