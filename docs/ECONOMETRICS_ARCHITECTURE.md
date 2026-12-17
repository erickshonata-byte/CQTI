# CQTI — Econometrics Research Engine: Proposed Architecture

**Status: PROPOSAL for owner review (2026-12-08). Not implemented.**
Based on the gap analysis in [`reports/econometrics_audit.md`](../reports/econometrics_audit.md).

## 1. Design principles

1. **Extend, don't duplicate.**
   - The engine grows inside the existing `python/cqti/research/` package; there is no parallel package.
   - The existing functions (`adf_test`, `engle_granger`, `hac_mean_test`, `factor_regression`, `stationary_bootstrap_ci`, `markov_switching_filtered`, `deflated_sharpe_ratio`, `benjamini_hochberg`) stay the public entry points.
   - The duplicates listed in audit §3.4 are folded into them.
2. **Python is the source of truth. R and Stata independently re-estimate the same model on the same exported data.**
   - Results are reconciled within tolerances set in config.
   - Discrepancies are investigated, never averaged (CLAUDE.md §10).
3. **No look-ahead in estimation.**
   - Any model whose output feeds a signal, sizing rule or report figure tied to the out-of-sample (OOS) period is estimated on training data only.
   - OOS output then comes from filtering or forecasting forward with fixed parameters, or from expanding-window refits.
4. **Reproducibility.** Every estimation records:
   - the data snapshot hash
   - the seed, the start values and the optimizer settings
   - package versions
   - a log, for each language
5. **No new dependencies by default.** Everything in priorities 1–6 can be built on installed packages. Optional packages are listed in §8 as owner decisions.
6. **Evidence never approves trading.**
   - Econometric outputs feed the evidence classification (`backtesting/comparison.py`) and the reports.
   - A statistically significant result is necessary, not sufficient.
   - Status labels and the risk-engine veto are unchanged.

## 2. Layered architecture

```
data/market (Parquet, point-in-time, in-progress bars excluded)
        │
        ▼
python/cqti/research            ← estimation + inference (single source of truth)
  timeseries.py     unit roots, cointegration (EG + Johansen), stability, breaks
  stats.py          HAC policy, bootstrap, PSR/DSR, multiple testing (BH, RC/SPA, Romano–Wolf)
  factors.py        TS factor regression (HAC), GRS, PCA, Fama–MacBeth, panel FE + clustered SE
  volmodels.py      NEW: GARCH(1,1), GJR, Student-t; train-only fit, causal forecast
  regime.py         Markov switching (+ K selection, validation metrics)
  forecast_eval.py  NEW: losses (MSE, QLIKE), Diebold–Mariano (HLN), Mincer–Zarnowitz
  significance.py   NEW: statistical vs economic significance gate
  trials.py         NEW: project-wide trial register (append-only)
  bridges.py        generic task runner for R / Stata + reconciliation
        │                                   │
        ▼                                   ▼
backtesting/ (diagnostics, comparison,   R/tasks/*.R, R/lib/*.R      (time-series, GARCH,
 report) ← econometric evidence section  stata/tasks/*.do             inference, diagnostics;
        │                                                             regression, panel, GMM)
        ▼
reports/  (econometric evidence tables + cross-language reconciliation status)
```

### 2.1 Python (primary): orchestration, strategy testing, backtesting integration
- **Data pipeline and orchestration**
  - Estimation inputs are built from the market layer through `_load_run` / `MarketData`.
  - Each estimation request is an `EconTask`: model name, data frame, train window, parameters, seed.
  - Python runs the task natively, then optionally dispatches it to R and Stata through `bridges.run_task`.
- **Strategy-related statistical testing** (a single module per concern, reused by `diagnose`, `compare` and `backtest`):
  - the strategy's own falsification test (already in `comparison.own_test`)
  - HAC alpha against benchmark factors
  - IC with HAC
  - the Sharpe-difference bootstrap
  - SPA across all trial variants
  - DSR with the project-wide trial count
- **Backtesting integration**
  - A new "Econometric evidence" section in `backtesting/report.py` (§5).
  - Walk-forward reads `n_trials` from the trial register, so the DSR deflates by every variant ever tried on the strategy/universe, not just the local grid.

### 2.2 R: time-series econometrics, GARCH, inference, diagnostics
- Layout:
  - `R/lib/` holds functions only.
  - `R/tasks/<task>.R` holds entry points with the CLI contract `<input.csv> <spec.json> <output.csv> <log>`.
  - Every task calls `set.seed`, writes `sessionInfo()` to its log, and uses base R plus packages already present where possible.
- Planned tasks (independent re-implementations):

| Task | What it computes |
|---|---|
| `adf_check.R` | ADF regression statistic in base `lm` |
| `johansen_check.R` | Trace and max-eigen statistics from base eigen-decomposition (or `urca`, if approved) |
| `nw_ols.R` | OLS with hand-coded Newey–West (or `sandwich`, if approved) |
| `garch_mle.R` | GARCH(1,1) / GJR Gaussian and Student-t likelihood with `optim` (or `rugarch`, if approved) |
| `hamilton_filter.R` | Filtered probabilities given fixed parameters (base R, as in the `market-regime-analysis` skill) |
| `dm_test.R` | Diebold–Mariano statistic from loss differentials |
| `ols_crosscheck.R` | Existing |

### 2.3 Stata 18: independent regression validation, panel, GMM, robustness
- **Prerequisite:** the owner locates or installs Stata 18 and sets `tools.stata`. Until then every Stata task reports **SKIPPED** in reports.
- Each `stata/tasks/<task>.do` starts with `version 18`, `clear all`, `set more off`, `log using` and `set seed`, and uses built-ins only:

| Task | Built-ins |
|---|---|
| `newey_check.do` | `newey` |
| `fmb_check.do` | Fama–MacBeth by `statsby` plus NW-corrected mean of coefficients |
| `panel_fe.do` | `xtreg, fe vce(cluster)`, Driscoll–Kraay via `xtscc` only if approved; otherwise a documented omission |
| `gmm_check.do` | `gmm` |
| `arch_check.do` | `arch` |
| `mswitch_check.do` | `mswitch` |
| `dfuller_check.do` | `dfuller` |
| `vec_check.do` | `vecrank` |

### 2.4 Cross-language task contract and reconciliation
- **Inputs.** Python writes `input.csv` (data) and `spec.json` with:
  - the model and its options
  - the train window
  - the seed
  - the expected output schema
- **Outputs.** Each language writes `output.csv` with columns `term, estimate, std_error, stat, p_value` plus a log.
- **Reconciliation.** `bridges.reconcile(py, other, tolerances)` compares the outputs. Default tolerances (to be set in `config/cqti.yaml` under `econometrics.reconcile`):

| Model type | Tolerance |
|---|---|
| Closed-form (OLS, HAC, FMB, DM, ADF statistic) | 1e-6 relative |
| Optimizer-based (GARCH, Markov switching) | 1e-3 relative on parameters, 1e-2 on log-likelihood. Different optimizers may also stop at different local optima, so each language reports its log-likelihood and the best one is flagged. |

- **Report status values.** Each reconciliation is reported as one of:
  - `RECONCILED`
  - `MISMATCH (investigate)`
  - `SKIPPED (tool/package unavailable)`

  A mismatch blocks the result from being cited as evidence until it is resolved.

## 3. Statistical vs economic significance

`research/significance.py` produces, for every tested effect, one row:

| effect | estimate | 95% CI (HAC / bootstrap) | p-value (raw) | p-value (multiple-testing adjusted) | economic magnitude | economically significant? |
|---|---|---|---|---|---|---|

**Economic magnitude** is expressed in decision units:
- net annualized alpha after 2x costs
- the Sharpe difference against the benchmark
- for an IC, the implied gross spread minus round-trip cost
- turnover-adjusted break-even cost

**Economic thresholds** live in config under `econometrics.economic_thresholds`, for example the minimum net alpha after 2x costs and the minimum Sharpe improvement. The owner sets them, before results are seen, and they are recorded in the trial register.

**Gate.** A result is "evidence for the hypothesis" only if it is significant after the multiple-testing adjustment **and** economically significant **and** survives 2x costs. Even then:
- the status label stays at most BACKTESTED until a pre-registered OOS / paper evaluation and an independent `risk-manager` review are done
- the risk engine keeps veto authority
- econometric significance alone never approves a strategy

## 4. Multiple-testing control (project-wide)

- **Trial register.** `research/trials/register.csv` is append-only. It holds one row per variant ever evaluated:
  - strategy, universe, parameters, date and code commit
  - the window used
  - net Sharpe and return path hash
- `diagnose`, `compare`, `backtest` and the walk-forward all append to it.
- **DSR** takes `n_trials` and the cross-trial Sharpe variance from the register.
- **White Reality Check / Hansen SPA** run on the matrix of OOS net return series of all registered variants for a universe. They use the existing stationary bootstrap, vectorized (the bootstrap rewrite is a prerequisite, §6).
- **Romano–Wolf stepdown** gives family-wise-adjusted p-values for multiple strategies. BH stays for exploratory screens.

## 5. Report integration

`backtesting/report.py` gains an **Econometric evidence** section, also used by `diagnose` and `compare`:
1. **Return-series diagnostics**
   - Ljung–Box and ARCH-LM on net returns
   - the HAC lag used
2. **Alpha and exposures**
   - HAC regression on benchmark factors (primary buy-and-hold, SPY, and price-based factors when available)
   - GRS test when there are several test assets
3. **Forecast-based tests**, where the strategy forecasts something: IC with HAC, Diebold–Mariano against the benchmark forecast, and Mincer–Zarnowitz regressions.
4. **The significance table** from §3, with raw and adjusted p-values and the trial count.
5. **Cross-language reconciliation status** per estimate.

Every row states which data window it uses, and OOS rows are marked.

## 6. Implementation roadmap (in the requested priority order)

Each phase ends with:
- SYNTHETIC known-answer tests (parameter recovery within tolerance)
- size checks (rejection rate under the null on seeded simulations)
- look-ahead tests where outputs feed signals
- R reconciliation where R can run, and a Stata task that SKIPS until Stata is configured
- a docs update

| Phase | Scope | Python | R (independent check) | Stata 18 | Done when |
|---|---|---|---|---|---|
| **0. Foundations** | Make the base consistent before adding models | One HAC lag policy in config, applied to all HAC call sites. Fold `hac_alpha` into `factor_regression` and `_rank_ic` / `_fwd` into `signals`. Vectorize the stationary bootstrap and add the Politis–White block length. `bridges.run_task` / `reconcile` contract. Trial register. | Task contract plus `sessionInfo` logging | Task contract; SKIPPED reporting | Existing 107 tests unchanged and passing; bootstrap equivalence test against the old implementation (same seed ⇒ same CI) |
| **1. Stationarity and cointegration** | Unit roots, Johansen, spread stability | `johansen_test` (statsmodels); rolling EG with the share of windows rejecting; CUSUM on spread residuals; record the number of EG tests run in the pairs strategy | `adf_check.R`, `johansen_check.R` (base) | `dfuller_check.do`, `vec_check.do` | Statistics reconcile at 1e-6; pairs report shows Johansen plus stability |
| **2. HAC regression and factor models** | Strategy alpha against several factors | Price-based factor construction from available data (market, term, gold, energy, tech ETF spreads); GRS test; significance table | `nw_ols.R` (hand NW) | `newey_check.do` | HAC SEs reconcile at 1e-6; backtest report shows the econometric evidence section |
| **3. GARCH volatility** | Conditional vol forecasts | `volmodels.py`: GARCH(1,1), GJR, Gaussian/t via scipy MLE with several fixed starting points; train-only fit; 1-step and h-step forecasts; stationarity constraints checked | `garch_mle.R` (`optim`) | `arch_check.do` | Parameter recovery on SYNTHETIC GARCH; log-likelihood reconciles. **vol_managed with a GARCH forecast is a new, registered variant, not a change to the defaults.** |
| **4. Markov regime switching** | Better regime evidence | K selection by BIC on training data; switching mean option; persistence, durations, revision rate (real-time vs smoothed) and detection delay | `hamilton_filter.R` | `mswitch_check.do` | Filtered probabilities reconcile at 1e-6 given the same parameters; regime-conditional performance in reports |
| **5. Fama–MacBeth** | Cross-sectional pricing of characteristics | `fama_macbeth` (per-period OLS, NW-adjusted time-series mean, Shanken correction when factors are estimated); panel FE with clustered SEs via statsmodels | per-period `lm` + NW mean | `fmb_check.do`, `panel_fe.do` | Coefficients and SEs reconcile. **Results on 5–8 assets are labelled LOW POWER**; a meaningful cross-section needs a larger, survivorship-free universe (owner decision on a data source). |
| **6. Forecast evaluation and multiple testing** | Out-of-sample forecast comparison; data snooping | `forecast_eval.py`: MSE / QLIKE, DM with HLN, MZ with HAC; Reality Check / SPA / Romano–Wolf on the trial register | `dm_test.R` | — | `compare` reports SPA p-values across all registered variants; DSR uses the register count |

Estimated size is roughly 1,200–1,800 lines of Python, 300–500 lines of R and 200–300 lines of Stata, plus tests. This is a sizing guess for planning, not a measured figure.

## 7. Invariants that every phase keeps

- No OOS data in parameter selection. Estimation windows are recorded in every output.
- In-progress bars are excluded and history is never silently overwritten (already enforced in the data layer).
- Results that rely on a SKIPPED or MISMATCHED cross-check are labelled as such.
- No strategy default changes without a registered variant and a pre-specified test.
- `config/risk_limits.yaml` is owner-only; the risk engine's veto is unchanged.

## 8. Decisions needed from the owner

1. **Optional packages** (none required for phases 0–6):
   - Python `arch`
   - R `sandwich`, `rugarch` and `urca`

   Each would replace a hand-coded check with a reference implementation.
2. **Stata 18.** Locate or install it and set `tools.stata`. Otherwise the Stata layer stays SKIPPED.
3. **Economic significance thresholds** (§3), set before any new results.
4. **Data.** Phase 5 is low-power on the current 17 symbols. Decide whether to approve a larger, survivorship-free data source.
5. **Approval to start Phase 0**, which changes no results except speed and lag-policy consistency (documented).
