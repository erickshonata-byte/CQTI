# CQTI — Econometrics Architecture Audit

**Date:** 2026-12-08 · **Scope:** read-only audit of the existing code, tests and toolchain ·
**Status:** for owner review. Nothing in this document has been implemented yet.

Evidence for every statement below comes from inspecting the repository at commit `7845372` and from these commands:
- `.venv` package list: `pip list` and `importlib.util.find_spec`
- R package inventory: `Rscript -e installed.packages()`
- `tests/test_research.py -v` for bridge status
- `grep` for usage of each function

No statistical result is quoted in this audit, so no backtest or test result is asserted.

---

## 0. Summary

- **Inventory.** The econometric core lives in `python/cqti/research/` (611 lines, 10 modules), plus test helpers added later in `backtesting/diagnostics.py` and `backtesting/comparison.py`.
- **What is solid.** Stationarity diagnostics, Engle–Granger cointegration, HAC mean tests, the stationary bootstrap, PSR/DSR, BH-FDR and a train-only, causally filtered Markov-switching model are implemented and unit-tested.
- **What is missing.**
  - GARCH-family models
  - Johansen cointegration
  - Fama–MacBeth and panel regression
  - Forecast-evaluation tests (Diebold–Mariano, Mincer–Zarnowitz, QLIKE)
  - Data-snooping tests (White's Reality Check / Hansen SPA, Romano–Wolf)
  - A project-wide trial register
- **R.** R works through the bridge, and the OLS reconciliation test runs and passes. It is the only cross-language check that exists. The R library has **no** econometrics packages for HAC, GARCH, unit roots or panels: `sandwich`, `rugarch`, `urca`, `tseries`, `plm`, `strucchange`, `vars` and `MSwM` are all absent.
- **Stata 18.** It is not located (`tools.stata: null`), so the "independent regression validation" layer currently does nothing. Its only test checks that it skips cleanly.
- **Reports.** The standard `backtest` report contains no econometric section. HAC alpha, the Sharpe-difference bootstrap and IC tests appear only in the `diagnose` and `compare` outputs.
- **Duplicate code.** There is small duplication to consolidate (see §3.4).

---

## 1. Already implemented capabilities

| Area | Capability | Location | Implementation | Tests |
|---|---|---|---|---|
| Time series | ADF (AIC lag), KPSS | `research/timeseries.py` `adf_test`, `kpss_test` | statsmodels | `test_stationarity` |
| Time series | Ljung–Box, ARCH-LM | `timeseries.py` `ljung_box`, `arch_lm` | statsmodels | `test_cointegration_and_lb` |
| Time series | Lo–MacKinlay variance ratio with heteroskedasticity-robust z* | `timeseries.variance_ratio` | hand-coded | `test_variance_ratio` |
| Time series | OU half-life | `timeseries.half_life` | OLS | `test_half_life` |
| Cointegration | Engle–Granger (MacKinnon p-values) and OLS hedge ratio | `timeseries.engle_granger`; used on trailing windows in `strategies/stat_arb.py` | statsmodels `coint` | `test_cointegration_and_lb`, strategy tests |
| Regression / HAC | Mean test with Newey–West (NW94 lag rule) | `research/stats.hac_mean_test` | statsmodels OLS HAC | `test_sharpe_and_hac` |
| Regression / HAC | Time-series factor regression (HAC) | `research/factors.factor_regression` | statsmodels | `test_factor_regression_recovers_beta` |
| Regression / HAC | Single-benchmark HAC alpha | `backtesting/diagnostics.hac_alpha` | statsmodels | `test_sharpe_difference_and_hac_alpha` |
| Bootstrap | Politis–Romano stationary bootstrap CI (seeded) | `stats.stationary_bootstrap_ci` | hand-coded | `test_bootstrap_reproducible` |
| Bootstrap | Paired Sharpe-difference CI | `diagnostics.sharpe_difference_ci` | uses the above | `test_diagnostics` |
| Inference on performance | Sharpe, PSR, expected max Sharpe, DSR | `stats.py` | hand-coded | `test_psr_dsr` |
| Walk-forward | Rolling-origin selection and DSR over the grid | `backtesting/validation.walk_forward` | — | `test_walk_forward_and_sensitivity` |
| Volatility | Close-to-close, EWMA, Parkinson, Garman–Klass | `research/returns.py` | hand-coded | `test_vol_estimators` |
| Covariance | Sample, Ledoit–Wolf, EWMA, nearest-PSD | `research/covariance.py` | sklearn / hand | `test_cov` |
| Factor models | PCA statistical factors; rolling beta | `factors.pca_factors`, `rolling_beta` | numpy | `test_pca` |
| Regime | Vol-percentile and trend regimes; 2-state Markov switching (switching variance), fit on train only, Hamilton **filter** (not smoother), states ordered by variance | `research/regime.py` | statsmodels `MarkovRegression` | `test_vol_regime_labels`, `test_markov_filtered_causal` |
| Cross-section | Per-date Spearman rank IC | `research/signals.information_coefficient` | pandas | `test_rank_and_ic` |
| Multiple testing | Benjamini–Hochberg FDR | `stats.benjamini_hochberg` | hand-coded | `test_bh` |
| R integration | OLS cross-check; Python reconciles with R to 1e-8 on coefficients and SEs | `research/bridges.py`, `R/ols_crosscheck.R` | base R `lm` | `test_r_ols_reconciles_with_python` (**runs and passes**) |
| Stata integration | OLS do-file and bridge | `bridges.ols_crosscheck_stata`, `stata/ols_crosscheck.do` | `regress` | `test_stata_skips_when_unconfigured` (skips only) |

---

## 2. Partially implemented capabilities

| Area | What exists | What is missing or wrong |
|---|---|---|
| **HAC inference** | Three HAC call sites | **No single lag policy.** `factor_regression` defaults to `lags=5`, while `hac_mean_test` and `hac_alpha` use the NW94 rule. There are no HAC options (kernel, prewhitening), no HAC in R (no `sandwich`), and no cross-language HAC reconciliation. |
| **Cointegration and pairs** | Engle–Granger on trailing windows; half-life; z-score signals | No Johansen, although `statsmodels.tsa.vector_ar.vecm.coint_johansen` is installed. Also missing: stability tests (rolling EG and break tests on the spread), any correction for re-running the EG test every `refit` bars (repeated testing), Phillips–Ouliaris and Kalman hedge ratios. |
| **Factor models** | Time-series regression on given factors; PCA | No factor-return construction, no GRS test, no Fama–MacBeth, no Shanken correction. No fundamental or market-cap data exists, so only price-based characteristics are possible. |
| **Regime detection** | 2-state Gaussian switching-variance model, filtered | No choice of K (BIC on training data). None of the regime-validation metrics from the `market-regime-analysis` skill (persistence, expected durations, label revision rate, detection delay). No regime-conditional performance in reports. No switching-mean option. |
| **Bootstrap** | Stationary bootstrap | The mean block length is fixed at 20, with no data-driven choice (e.g. Politis–White). The pure-Python resampling loop is slow, at O(n·B) interpreter steps. No circular/moving-block alternative and no bootstrap in the standard backtest report. |
| **Multiple testing** | BH-FDR; DSR within one strategy's grid; descriptive cross-run BH in `compare` | No project-wide trial register: the DSR `n_trials` counts only the local grid. No White Reality Check / Hansen SPA, no Romano–Wolf stepdown. |
| **Forecast evaluation** | Rank IC and hit rate only | Nothing for volatility or return forecasts (see §3). |
| **Report integration** | `diagnose` and `compare` show HAC alpha, the Sharpe-difference CI and own-tests | `backtest` reports show no econometric evidence. There is no "statistical vs economic significance" table anywhere. |
| **R integration** | Generic `run_rscript` and one OLS task | No task contract beyond OLS. R reads CSV only (no `arrow`/`duckdb` in R). Logs are written, but no version or package manifest comes back to Python. |

---

## 3. Missing capabilities

### 3.1 Missing in every language
1. **GARCH family:** GARCH(1,1), GJR/EGARCH, Student-t innovations, forecast paths. Only EWMA exists. `arch` (Python) and `rugarch` (R) are not installed, and Stata is not available.
2. **Johansen cointegration and VECM.** Available in statsmodels but unused.
3. **Fama–MacBeth cross-sectional regression** with Shanken / Newey–West-adjusted standard errors.
4. **Panel regression:** FE/RE, clustered and Driscoll–Kraay standard errors, dynamic-panel GMM.
5. **Forecast evaluation:**
   - Diebold–Mariano (with the Harvey–Leybourne–Newbold correction)
   - Mincer–Zarnowitz regressions
   - QLIKE and MSE losses for volatility forecasts
   - Giacomini–White conditional predictive ability
6. **Data-snooping control:** White's Reality Check, Hansen SPA, Romano–Wolf. Also a persistent trial register.
7. **Structural breaks:** Chow, CUSUM, Bai–Perron, Zivot–Andrews.
8. **GMM estimation** (statsmodels sandbox GMM is present but unused).

### 3.2 Missing in R (for the proposed roles)
- **Present:** `stats` (`lm`, `optim`, `arima`, `PP.test`), `boot`, `MASS`, `nlme`, `zoo`, `lmtest`, plus `Matrix`, `data.table`, `dplyr` and `DescTools`.
  - `CLAUDE.md` §4/§16 says "R base only". That is **inaccurate**: the user library holds 165 packages, mostly general-purpose.
- **Absent:** `sandwich` (HAC/cluster), `rugarch`/`fGarch` (GARCH), `urca`/`tseries` (unit roots, Johansen), `vars`, `strucchange`, `plm`, `MSwM`/`depmixS4`, `arrow`/`duckdb`.

### 3.3 Missing in Stata
- The executable is not configured, so nothing runs.
- The built-ins needed are `newey`, `xtreg`, `gmm`, `xtabond`, `arch`, `mswitch`, `dfuller`, `vec` and `statsby`. No community (`ssc`) packages would be required.

### 3.4 Duplication to consolidate (no new functionality)
- `backtesting/comparison._rank_ic` duplicates `research/signals.information_coefficient`.
- `backtesting/diagnostics.hac_alpha` is a one-factor case of `research/factors.factor_regression`; only the lag policy differs.
- Forward-return helpers exist in both `signals.forward_returns` and `comparison._fwd`.

---

## 4. Existing tests and validation

| Test file | Tests | Econometric coverage |
|---|---|---|
| `tests/test_research.py` | 23 | Hand-value statistics, HAC, PSR/DSR, bootstrap reproducibility, BH, covariance, factor regression, PCA, ADF/KPSS, half-life, variance ratio, EG and Ljung–Box, Markov causality, R reconciliation, Stata skip |
| `tests/test_diagnostics.py` | 12 | Annualization, benchmark alignment, Sharpe-difference CI and HAC alpha known answers |
| `tests/test_comparison.py` | 9 | Classification rules, own-tests run for all 7 strategies (smoke), data guards |
| `tests/test_backtesting.py` | 14 | Walk-forward / DSR bookkeeping, look-ahead audit |
| Others (`data`, `strategies`, `portfolio_risk`, `workflow`) | 49 | Not econometric |

Total: **107 tests**, all passing at the last full run on 2026-12-05.

Gaps in validation:
- **Weak known-answer tests.** Several tests only check direction or bounds, not exact values. Examples: the stationarity test checks p < 0.05 on simulated AR data, and the variance-ratio test checks the sign of VR − 1.
- **Cross-language reconciliation** exists for OLS only.
- **No reproducibility tests** for the Markov fit across refits or for bootstrap CIs across platforms.
- **No size and power checks.** Nothing confirms a test rejects about 5% of the time under the null on SYNTHETIC data.

---

## 5. Dependencies and integration requirements

| Need | Without new packages | With an approved package (owner decision) |
|---|---|---|
| GARCH / GJR / t-GARCH | scipy MLE implementation in Python. Independent R check with base `optim` on the same likelihood. | Python `arch` (GARCH, SPA, optimal block length, Phillips–Perron / Zivot–Andrews). R `rugarch`. |
| Johansen / VECM | statsmodels (installed) | R `urca` for the cross-check |
| HAC in R | Hand-coded Newey–West in base R, used as a check | R `sandwich` |
| Fama–MacBeth / panel | numpy/statsmodels implementation; clustered SEs via statsmodels | Python `linearmodels`; R `plm` |
| SPA / Reality Check / Romano–Wolf | Implement on the existing stationary bootstrap | `arch.bootstrap.SPA` |
| Markov switching | statsmodels (installed); base-R Hamilton filter check | R `MSwM` |
| Structural breaks | Chow / CUSUM by hand; statsmodels `breaks_cusumolsresid` | R `strucchange` |
| Stata layer | — | Install or locate Stata 18 and set `tools.stata`. Built-ins suffice. |

Integration requirements:
- CSV hand-offs, since R has no `arrow`.
- Every task writes a log and a version manifest.
- Seeds are passed explicitly.
- Tolerances are set in config.
- A task that cannot run (tool or package missing) reports SKIPPED in the report. It never silently passes.

**Recommendation.** At most one optional Python package (`arch`) is worth requesting. Everything else in priorities 1–6 can be built on installed packages. The owner decides on `arch`, `sandwich`, `rugarch` and `urca`; none is installed by this audit.

---

## 6. Proposed architecture and roadmap

See [`docs/ECONOMETRICS_ARCHITECTURE.md`](../docs/ECONOMETRICS_ARCHITECTURE.md). It covers:
- module layout per language
- the task contract
- the statistical-vs-economic significance gate
- report integration
- the phased roadmap following the requested priorities

---

## 7. Corrections to existing documentation found by this audit

- **`CLAUDE.md` §4/§16 and `docs/SETUP.md`** describe R as "base packages only". In fact R 4.4.2 has a user library (`C:/Users/erick/AppData/Local/R/win-library/4.4`) with 165 packages, including `lmtest`, `zoo` and `boot`. None of the core econometrics packages listed in §3.2 is present. This should be corrected when the roadmap is approved.
- **`config/cqti.yaml`** comments describe the walk-forward window (`train_bars: 756`) as 3 years. On the 7-day crypto calendar it is about 2.07 years (already noted in the diagnostic report).

---
*Audit only: no capability was implemented, no package was installed, and no strategy status was changed.*
