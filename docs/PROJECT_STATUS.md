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
| Audit | Final system audit and operational readiness (2026-12-05), see below | Done |
| Diagnostics | vol_managed BTC-USD diagnostic (`run_cqti.py diagnose`), annualization and benchmark fixes (commit `954c1c9`) | Done |
| Comparison | Multi-strategy evaluation (`run_cqti.py compare`), ingest overwrite / in-progress-bar fixes (commit `04bf2cd`), see below | Done |

## Multi-strategy comparison (2026-12-05)

Report: `reports/strategy_comparison/2026-12-05/report.md` (generated, git-ignored), produced by
`python run_cqti.py compare`. Rules were fixed in `backtesting/comparison.py` before the run.
- Every run uses the same boundary: IS to 2020-12-31, OOS from 2021-01-01.
- Primary benchmark is buy-and-hold of the run's own universe (BTC for crypto runs) through the
  same engine and costs; SPY is secondary.
- Walk-forward and sensitivity use IS data only; defaults were not changed.
- Each run is tested against the falsification rule written in its strategy's hypothesis.

| rank | run | label | own test | OOS net / 2x Sharpe | B&H OOS Sharpe | WF DSR |
|---|---|---|---|---|---|---|
| 1 | xs_momentum / ETF8 | BACKTESTED (screen passed) | pass (IC t 2.57) | 0.956 / 0.941 | 0.865 | 0.981 |
| 2 | ts_momentum / BTC | BACKTESTED (screen passed) | pass (t 2.11) | 0.480 / 0.448 | 0.417 | 1.000 |
| 3 | factor_mom_lowvol / STOCK5 | REJECTED | falsified (alpha −3.8%, p 0.33) | 0.930 / 0.912 | 1.333 | 0.996 |
| 4 | trend_following / ETF8 | REJECTED | falsified | 0.742 / 0.702 | 0.865 | 0.892 |
| 5 | mean_reversion / ETF8 | REJECTED | falsified (p 0.22) | 0.484 / 0.395 | 0.865 | 0.885 |
| 6 | vol_managed / SPY | REJECTED | falsified | 0.817 / 0.810 | 0.831 | 0.990 |
| 7 | ts_momentum / ETF8 | REJECTED | falsified (t 1.34) | 0.809 / 0.795 | 0.865 | 0.973 |
| 8 | trend_following / BTC | REJECTED | falsified | 0.432 / 0.379 | 0.417 | 1.000 |
| 9 | vol_managed / BTC | REJECTED | falsified | 0.388 / 0.323 | 0.417 | 0.988 |
| 10 | pairs_stat_arb / XOM-XLE | REJECTED | untestable (4 trade days) | −0.345 / −0.425 | 1.107 | 0.000 |

**VALIDATED: none.** That label needs criteria registered before the OOS data were seen, plus an
independent risk review, and the 2021+ OOS was known to the designer. No strategy is approved for
paper trading.

Caveats on the two BACKTESTED runs:
- **Multiple testing.** Neither own-test p-value survives a Benjamini–Hochberg 5% correction
  across the 7 runs that have one. In total, 116 variants were evaluated across the comparison.
- **ts_momentum / BTC** holds BTC only about 7% of the time on average (NO TRADE 62% OOS).
  Its lookbacks are counted in bars, so on BTC's 7-day calendar "12 months" is about 8.3 months.
  This crypto run is a new universe for the strategy.
- **xs_momentum / ETF8** has OOS beta 1.2 to the equal-weight ETF basket and turnover of about
  6.5x a year.

Labels here (REJECTED / BACKTESTED) apply to the evaluated runs, under the rules above.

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

## System audit (2026-12-05)

**Readiness verdict: research- and paper-simulation-ready. NOT production-ready, NOT validated.**
No strategy is VALIDATED, no risk limits are approved, data is research-grade, and costs are uncalibrated.

| Check | Result | Evidence |
|---|---|---|
| Module integration | Pass after fixes | `tests/test_workflow.py`: CLI ingest → validate → store → signals → backtest + risk gate → report → paper log, on synthetic data |
| Test suite | 86/86 pass at audit; **107/107** after the diagnostic and comparison work | `python -m unittest discover -s tests -t .` |
| Data integrity (real data) | Pass | 71,633 rows / 17 symbols. No duplicates, no invalid OHLC and no missing adj_close. All 17 raw sha256 values match their manifests, and the DuckDB view row count equals the Parquet rows. Splits (AAPL 2014/2020, XLE/XLK 2025) give smooth adjustment factors. Only the 4 known ad-hoc closures are reported as missing sessions. |
| Look-ahead | Pass | Perturbation audit passes for all 7 strategies on real data, plus unit tests |
| Survivorship | **Not fixable with the current source** | Every universe is current constituents; the factor universe is also hindsight-biased. The engine does exit positions when data ends (tested). Disclosed in every report. |
| Costs and slippage | Pass | All 7 reports show gross > net > 2× stress CAGR, and hand-checked cost unit tests pass |
| Portfolio allocation | Pass after fix | Inverse-vol and risk parity gave 76–83% to the idle pairs stream; idle streams are now excluded |
| Risk veto | Pass | No limits ⇒ VETO on every bar. With example limits held in memory, real-data runs give RESIZE/VETO and approved gross ≤ proposed. Drawdown halt, missing-data, fail-closed and frozen-limit tests pass. |
| NO TRADE | Pass | Warm-up, missing data, weak evidence, empty proposal (APPROVE), VETO ⇒ flat; `no_trade_share` is reported |

**Defects found and fixed (essential only):**
1. **Mixed trading calendars.** In a crypto + ETF universe, weekend rows forced equity exits and broke trailing windows: SPY's active share fell from 0.557 to 0.115. Such universes are now rejected, and `MarketData.trim()` drops rows that exist only because another instrument printed on a holiday.
2. **Allocation favoured near-idle strategies.** Their low volatility attracted capital. Streams active on fewer than 25% of days now get weight 0.
3. **Slow risk-gated backtests.** The risk engine took 73 ms per review, so a gated run took 199 s. A single NumPy context now gives identical vol, VaR, ES and stress results at 14 ms per review, and a gated run takes 38 s. Equivalence is tested.
4. **No paper-trading tool.** Added `run_cqti.py paper`: forward simulation through the risk engine with an append-only decision log and data snapshot hashes. It sends no orders.

Documentation: [ARCHITECTURE](ARCHITECTURE.md), [SETUP](SETUP.md), [OPERATIONS](OPERATIONS.md) (daily ops, research/backtesting, paper-trading SOP), [LIMITATIONS](LIMITATIONS.md).

## How to run

```powershell
.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -t .          # 107 tests
python run_cqti.py ingest                          # or: ingest --symbols SPY QQQ --start 2015-01-01
python run_cqti.py status
python run_cqti.py strategies
python run_cqti.py backtest --strategy ts_momentum # add --no-walk-forward for a quick run
python run_cqti.py paper --strategy ts_momentum --since 2026-12-07   # first run; then daily without --since
```

## Fixed after the audit (2026-12-05)
1. **Crypto annualization.** Strategies sized crypto positions with 252 instead of 365 days a
   year (about 1.2x oversized). They now infer the year length from the calendar; vol_managed
   accepts `ppy=252` to reproduce the old behaviour.
2. **Secondary benchmark on crypto calendars.** It dropped Monday returns and annualized with
   365. It is now aligned to the run calendar.
3. **Partial calendar years** were shown as full years; they are now labelled.
4. **"Variants tried: 0"** was printed when walk-forward did not run; the report now says it was
   not run.
5. **Ingest overwrote stored history** with a partial window. New windows are now spliced on,
   with adjusted closes rescaled, and a window that shares no date with stored history is
   refused.
6. **In-progress bars.** Ingest no longer stores them, and backtests and paper runs skip any that
   were stored earlier. One BTC bar for 2026-12-05 is still stored from before the fix; it is
   excluded at read time and will be replaced by the final bar on the next ingest.

## Unresolved issues / next steps

See [LIMITATIONS.md](LIMITATIONS.md) for the full list and priorities. The top items:
1. **Approve risk limits.** The owner reviews and approves `config/risk_limits.yaml`. Until then every proposal is VETO.
2. **Pre-register hypotheses.** Add pre-registration and a project-wide trial register (deflated Sharpe, SPA).
3. **Start paper accounts.** Run them for candidate strategies over an evaluation period defined in advance; this is the first truly unseen test.
4. **Improve the data.** Get a licensed, survivorship-free, point-in-time source and calibrate costs.
5. **Build a portfolio backtest.** Multi-strategy, gated by the risk engine. Allocation functions exist but are not wired in.
6. **Environment.** Pin dependencies (needs approval), configure Stata, add `renv`, and populate `models/`.
