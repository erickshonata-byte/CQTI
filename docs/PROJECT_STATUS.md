# CQTI — Project Status

Living tracker for development stages. Updated after each completed stage.
Last updated: 2026-12-17.

## Development phases (master directive, 2026-12-17)

"Built" means implemented and tested. It does not mean any strategy works: none is VALIDATED.

| Phase | State | Where | Still open |
|---|---|---|---|
| 1 Environment | Built | `.venv`, `config/`, `docs/SETUP.md` | dependencies not pinned; Stata not located |
| 2 Knowledge | Built | 20 skills in `.claude/skills/` | — |
| 3 Agents | Built | 6 agents in `.claude/agents/` | — |
| 4 Market data | Built | `python/cqti/data/`, 23 symbols | one free source, survivorship bias |
| 5 Quant research | Built | `python/cqti/research/` | see `ECONOMETRICS_ARCHITECTURE.md` |
| 6 Fundamental research | Built 2026-12-17 | `python/cqti/fundamentals/`, CLI `fundamentals` | filing dates are assumed (period end + 90 days); about 4 annual periods |
| 7 Strategies | Built | `strategies/` (7) | 8 of 10 runs REJECTED |
| 8 Backtesting | Built; attribution added 2026-12-17 | `backtesting/`, `attribution.py` | purged CV, SPA |
| 9 Portfolio | Built 2026-12-17 | `portfolio/`, `backtesting/portfolio_run.py`, CLI `portfolio` | result: NO EVIDENCE |
| 10 Risk | Built | `risk/` | **no approved limits: everything is VETO** |
| 11 Paper trading | Built 2026-12-17 | `execution/paper.py`, CLI `paper` | no account started; needs approved limits to hold positions |
| 12 Dashboard | Built 2026-12-17 | `python/cqti/intelligence/`, CLI `dashboard` | macro regime uses market proxies only |
| 12c Forecasting and decisions | Built 2026-12-18 | `models/forecasting.py`, `python/cqti/intelligence/forecasts.py`, CLI `dashboard` | two runs, 0 of 36 tests passed each time; WAIT on all 9 markets; live record just started |
| 12d Decision views and data checks | Built 2026-12-18 | `python/cqti/intelligence/brief.py`, `quality.py` | executive brief, decision matrix, risk ladder, company verdicts, forecast record. 0 approved positions |
| 12e Research desk | Built 2026-12-19 | `desk_data.py`, `desk.py`, `desk_build.py`, `desk_view.py` in `python/cqti/intelligence/`; `models/market_regimes.py`, `monte_carlo.py`, `macro_stress.py`; `config/research_desk.yaml` | breadth, cross-asset links, flows, volatility, sectors, styles, earnings, geopolitics, regimes, simulations, stress, theses, attribution. Four regime rules tested, none helps (`research/market_regimes/RESULTS.md`). ETF flows cover one fund family |
| 12f Research lab and new design | Built 2026-12-21 | `lab_build.py`, `lab_view.py`, `overview.py`, `assets/` in `python/cqti/intelligence/`; `models/strategy_lab.py`, `allocation.py`, `contagion.py`, `valuation.py`; `config/research_lab.yaml` | allocation, valuation, contagion, catalysts, strategy lab, thesis changes, model disagreement, liquidity; 12-part menu, asset pages, search, comparison. Nothing is supported (`research/strategy_lab/RESULTS.md`) |
| 12g Forecast validation | Built 2026-12-21 | `models/calibration.py`, `first_passage.py`, `attribution.py`, `event_study.py`; `forecast_intel.py`, `intel_view.py` in `python/cqti/intelligence/`; `config/forecast_validation.yaml` | five forecast chapters: overview, explorer, model laboratory, scenarios and simulations, validation. Measures `fc-1.1`, changes no forecast (`research/forecasting/RESULTS.md`) |
| 12b Market report | Built 2026-12-18 | `python/cqti/intelligence/`, CLI `report` | no live forecast track record yet; consensus, ISM, CME and ETF-flow data have no free automatic source |

**Next task:** the owner reviews `config/risk_limits.example.yaml` and creates
`config/risk_limits.yaml`. Paper accounts only become informative after that. After it, in order:
start pre-registered paper accounts; add White's Reality Check / SPA; pin dependencies.

### Multi-strategy portfolio run (2026-12-17)

`run_cqti.py portfolio`, 8 ETFs, 5 strategies including rejected ones, data to 2026-12-16. The
criterion was fixed in code before the first run. Conclusion: **NO EVIDENCE**.

| run | OOS net Sharpe | 2x costs | Sharpe minus buy-and-hold, 95% CI |
|---|---|---|---|
| inverse_vol (primary) | 0.833 | 0.796 | 0.014 [−0.427, 0.436] |
| equal | 0.908 | 0.882 | 0.090 [−0.272, 0.417] |
| risk_parity | 0.759 | 0.714 | −0.060 [−0.536, 0.370] |
| buy-and-hold | 0.819 | — | — |

The portfolio held 31% gross on average, so its return was far lower (3.8% vs 10.3% a year) with
lower volatility (4.6% vs 13.0%). Risk gate: VETO on all 4,265 bars. The three runs are in the
trial register (119 records; hash chain verified).

### Fundamental run (2026-12-17)

AAPL, MSFT, JPM, XOM, JNJ; report in `reports/2026-12-17_fundamentals/`. Values are model
estimates that depend strongly on the growth and discount-rate assumptions.

## Environment (audited)

| Item | State |
|---|---|
| Python | 3.12.10 in `.venv` — pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, duckdb 2.0.1, pyarrow 26.0.1, yfinance 1.8.0, pyyaml 6.0.4 |
| Test runner | `pytest` **not installed** → suite uses stdlib `unittest` (pytest-compatible) to avoid unapproved installs |
| R | 4.4.2 at `C:\Program Files\R\R-4.4.2` (roadmap mentions 4.5.x — not installed), 165 packages incl. lmtest, zoo, boot, MASS, nlme, quadprog; sandwich, rugarch, urca, tseries, plm, fixest, strucchange, vars, MSwM, arrow, duckdb NOT installed (need approval) |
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
| Econometrics Phase 1 | Foundation standardization (2026-12-08): one HAC policy, consolidated IC / forward returns / HAC alpha, append-only trial register, known-answer / size / power / reproducibility tests, doc corrections; see below | Done (uncommitted) |

## Econometrics Phase 1 — foundation standardization (2026-12-08)

Scope fixed by `docs/ECONOMETRICS_ARCHITECTURE.md` (Phase 0/1). No new econometric models; no
strategy parameter, success criterion or status changed; paper trading not enabled.

- **HAC policy.** `cqti.research.stats.hac_ols` / `hac_lags` is the single Newey–West
  implementation: Bartlett kernel, lag = floor(4 (n/100)^(2/9)) unless a test passes an explicit
  lag, no small-sample scaling (the statsmodels default every earlier result used).
  `hac_mean_test`, `factors.factor_regression` and `backtesting.diagnostics.hac_alpha` use it.
  Behaviour change: `factor_regression` defaulted to a fixed lag of 5; it now follows the rule
  (pass `lags=5` to reproduce older numbers). No report used that default.
- **Consolidated duplicates.** `comparison._fwd` → `signals.forward_returns`;
  `comparison._rank_ic` → `signals.information_coefficient(..., dates=, skip_constant=True)`;
  `hac_alpha` → one-factor `factor_regression`. Equivalence with the old code is tested exactly.
- **Trial register.** `cqti.research.trials` + `backtesting.trial_log`: append-only JSONL
  (`research/trials/register.jsonl`, path in `research.trial_register`). Each line carries a
  SHA-256 chain, so edits and deletions are detected, and appends are refused if the chain is
  broken. The fields are trial id, trial key, strategy, universe, parameters, segment, date
  range, benchmark, hypothesis, test results, classification, metrics and provenance. `backtest`
  and `compare` record every walk-forward variant, sensitivity row and default run, including
  rejected ones. Reports add a register-aware DSR (strategy/universe family and project-wide) as
  **descriptive information only — not a full multiple-testing correction**. The pre-specified
  classification still uses the local-grid DSR.
- **Bug found by the new tests.** `timeseries.variance_ratio` omitted the √T factor in the
  Lo–MacKinlay z*. It could essentially never reject: 0% under the null and 0% under a clear
  alternative. Fixed; size is now 6.6% and power 100% in the tests. It was not used by any
  strategy, comparison or report.
- **Regression check on real data** (`compare`, `reports/strategy_comparison/2026-12-08/`):
  - All 10 runs have the same classification as 2026-12-05.
  - For the 7 equity/ETF runs, every own-test statistic and the walk-forward DSR are identical
    (to 1e-12).
  - The 3 BTC runs differ slightly only because the 2026-12-05 BTC bar is now final (n +1).
- **Register after that run** (`research/trials/register.jsonl`):
  - 116 records (40 walk-forward variants, 66 sensitivity rows, 10 default runs). That equals
    the 116 variants counted on 2026-12-05.
  - 88 distinct trials; 8 REJECTED default runs; the chain verifies.
  - Register-aware DSR for the two BACKTESTED runs (local-grid DSR in brackets):
    - xs_momentum/ETF8: family 0.974 [0.981], project-wide 0.906 at 21 trials recorded so far.
    - ts_momentum/BTC: family 0.997 [1.000], project-wide 0.995 at 14 trials.
  - The project-wide value depends on run order, because earlier runs in a batch see fewer
    trials. It is descriptive only; labels are unchanged.
- **Incident (fixed).** The first comparison run shared the register with a concurrent unit-test
  run, and `tests/test_workflow.py` appended 10 SYNTHETIC records to it. That register is kept
  under `research/trials/quarantine/` (see its README); the affected report is kept under
  `reports/strategy_comparison/_superseded/`. The test now uses a temporary register and asserts
  the CLI `backtest` recording. The live register was regenerated by a clean run.

Synthetic size/power (seeded; acceptance bands fixed before the first run;
`tests/test_econometrics_foundation.py`):

| test (replications) | band | observed |
|---|---|---|
| size HAC mean, iid n=500 (1000) | [0.03, 0.08] | 0.049 |
| size HAC mean, AR(1) φ=0.5 n=500 (1000) | [0.02, 0.12] | 0.088 |
| size HAC alpha, AR(0.3) errors (500) | [0.02, 0.10] | 0.084 |
| size mean rank IC (100) | ≤ 0.12 | 0.010 |
| size ADF, random walk (300) | [0.02, 0.09] | 0.040 |
| size Engle–Granger, independent walks (200) | [0.01, 0.10] | 0.020 |
| size variance ratio q=5, iid (500) | [0.02, 0.09] | 0.066 |
| BH q=0.10, m=20, any discovery under global null (2000) | [0.07, 0.13] | 0.104 |
| power HAC mean, iid μ=0.15σ (300) | ≥ 0.80 | 0.937 |
| power HAC mean, AR(1) (300) | ≥ 0.75 | 0.940 |
| power HAC alpha (300) | ≥ 0.60 | 0.853 |
| power rank IC (100) | ≥ 0.90 | 1.000 |
| power ADF, AR(0.9) (200) | ≥ 0.80 | 1.000 |
| power Engle–Granger, cointegrated (100) | ≥ 0.90 | 1.000 |
| power variance ratio, AR(0.2) (200) | ≥ 0.80 | 1.000 |

Reading: HAC is close to nominal for iid data but over-rejects (≈8–9% at nominal 5%) under
moderate autocorrelation at n=500. Borderline HAC p-values should be read as weaker.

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
| Test suite | 86/86 pass at audit; 107/107 after the diagnostic and comparison work; **143/143** after econometrics Phase 1 (0 skipped) | `python -m unittest discover -s tests -t .` |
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
python -m unittest discover -s tests -t .          # 444 tests
python run_cqti.py ingest                          # or: ingest --symbols SPY QQQ --start 2015-01-01
python run_cqti.py status
python run_cqti.py strategies
python run_cqti.py backtest --strategy ts_momentum # add --no-walk-forward for a quick run
python run_cqti.py portfolio                       # multi-strategy portfolio report
python run_cqti.py fundamentals --ingest           # company statements, valuation, screening
python run_cqti.py dashboard                       # the one page: reports/dashboard/<date>/index.html
python run_cqti.py preview                         # optional other look of the saved page: reports/preview/index.html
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
2. **Pre-register hypotheses.** Add pre-registration. A project-wide trial register now exists (Phase 1); still missing: effective-number-of-trials estimation, White's Reality Check / SPA, and recording `diagnose` runs.
3. **Start paper accounts.** Run them for candidate strategies over an evaluation period defined in advance; this is the first truly unseen test.
4. **Improve the data.** Get a licensed, survivorship-free, point-in-time source and calibrate costs.
5. **Portfolio backtest.** Done 2026-12-17; see the top of this file.
6. **Environment.** Pin dependencies (needs approval), configure Stata, add `renv`, and extend `models/`.
