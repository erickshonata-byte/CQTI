# CQTI — Known Limitations and Future Improvements

CQTI is **not production-ready**. It is a tested research and simulation platform. No strategy is VALIDATED, and no risk limits are approved.

## Data
- **Single source.** yfinance is unofficial, has no service guarantee, and is licensed for personal research only.
- **Survivorship bias.** Universes contain only symbols listed today, and delisted securities are unavailable. The 5-stock factor universe also has **hindsight bias**: its names were chosen knowing their success.
- **No point-in-time data.** There are no vintages, fundamentals or index-membership history. Adjusted closes are back-adjusted with Yahoo's undocumented method.
  - Price-ratio signals are unaffected, but adjusted price *levels* embed later dividends.
- **Approximate calendar.** The exchange calendar is built from pandas rules and does not model ad-hoc closures or early closes.
- **Daily bars only.** No intraday data and no quotes.

## Costs and execution
- **Cost parameters are assumptions** (bps, impact k = 0.1, 50 bps/yr borrow, 0 cash rate). They are not calibrated against real spreads or fills.
- **Fills at the open price** are assumed achievable, apart from the ADV cap and the cost model. There is no queue or auction modelling, and partial fills are applied only through the ADV cap.
- **Weights drift intraday.** Limits are enforced on targets at decision and execution time, so held weights can drift slightly above caps within a day. The audit observed 0.262 against a 0.25 cap.

## Validation
- **Multiple testing is only partly addressed.** Since 2026-12-08 `backtest` and `compare` append every evaluated variant to an append-only trial register (`research/trials/register.jsonl`), and reports show a register-aware deflated Sharpe next to the pre-specified local-grid one. This is NOT a full correction: trials are correlated, Sharpe variance mixes universes and segments, trials before 2026-12-08 and `diagnose` runs are not recorded, the method is not validated, and there is no White's Reality Check / SPA or effective-number-of-trials estimate.
- **HAC over-rejects under autocorrelation in small samples.** With the Newey–West 1994 lag rule (Bartlett), seeded simulations at n=500 reject a true null 8.8% of the time for AR(1) φ=0.5 data and 8.4% for a regression alpha with AR(0.3) errors (nominal 5%; `tests/test_econometrics_foundation.py`). Borderline HAC p-values (≈0.02–0.05) should be read as weaker than stated.
- **Walk-forward windows are in bars.** `train_bars: 756` / `test_bars: 126` are ≈3 years / 6 months on the 252-day equity calendar but ≈2.07 years / 4.1 months on the 7-day crypto calendar.
- **The OOS period (2021+) was known to the designer.** It is not a genuinely blind holdout. Paper trading forward from today is the first truly unseen test.
- **Walk-forward ignores variant-switching costs**, and simulates each variant on the full sample.
- **Missing validation methods:** no purged/embargoed cross-validation and no block-bootstrap confidence intervals in reports.
- **No pre-registered criteria.** Hypotheses in `research/` do not yet record success criteria before testing.

## Risk and portfolio
- **No approved risk limits.** All gated outcomes are VETO. The example template values are uncalibrated.
- **Hypothetical stress shocks** are fixed assumptions in `risk/stress.py`, and the historical stress uses only the trailing risk window.
- **No portfolio-level backtest.** There is no multi-strategy backtest combining strategy targets with an allocation; allocation functions exist and are tested, but are not wired into the CLI.
- **The risk engine reviews every bar.** After the audit optimization a gated run takes about 38 s on 8 ETFs over 17 years; large universes will need vectorization.
- **No forecasting module.** `models/` is empty: there is no GARCH or forecasting module beyond EWMA.

## Environment
- **Dependencies are not pinned.** `pytest` is absent; the suite uses `unittest`. R 4.4.2 has 165 packages but not the econometrics ones (sandwich, rugarch, urca, tseries, plm, fixest, vars, MSwM, arrow, duckdb), and is not on PATH. Stata 18 is not configured.

## Recommended improvements (priority order)
1. **Owner tasks.** The owner reviews and approves `config/risk_limits.yaml` and pins the dependencies.
2. **Pre-registration.** A pre-registration template in `research/` and a project-wide trial register feeding the deflated Sharpe and SPA.
3. **Paper-trading evaluation.** Start paper accounts now for the candidate strategies, with an evaluation period defined in advance.
4. **Better data.** A licensed, survivorship-free, point-in-time data source with quotes, to calibrate costs.
5. **Portfolio backtest.** A multi-strategy portfolio backtest using trailing allocation, gated by the risk engine.
6. **More validation methods.** Purged cross-validation, block-bootstrap CIs in reports, and regime-conditional analysis.
7. **A maintained exchange calendar.** This is a dependency and needs approval.
