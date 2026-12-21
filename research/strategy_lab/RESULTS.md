# Do simple rules or other asset mixes beat holding? First run, 2026-12-21

**Status: PROTOTYPE. Result: no evidence for any rule or mix.** CFA areas: Quantitative Methods, Portfolio Management, Alternative Investments.

- **Question:** does a rule, or another mix of assets, give a better Sharpe ratio than the simple alternative, after costs?
- **Rules fixed before the first run**, in `config/research_lab.yaml` (rl-1.0). A strategy is Supported only if all four hold:
  the 95% range of the Sharpe difference at double costs lies above zero, the deflated Sharpe ratio is at least 0.95, it was better both before
  and after 2017, and every nearby setting beats the benchmark. A mix needs the first and the third.
- **Data:** Yahoo adjusted closes to 2026-12-18, from June 2008 (styles from September 2014). Fund lists were chosen today, so failed funds are missing.
- **Timing and cost:** decided at one close, traded at the next, first return the day after. Cost 0.04% a side, 0.08% in the test. Long only, no leverage. Cash earns
  nothing, which is slightly unfair to rules that hold cash. The Sharpe ratio subtracts no cash return.
- **Not charged:** the small trades that keep weights at target between signals. This flatters every row, including the benchmarks.
- **Uncertainty:** paired block bootstrap, 2,000 draws of 21 days, seed 20261221. **Variants tried:** 29 strategy settings and 8 mixes. All are listed or on the page.

## Strategies against holding the same funds

| Strategy | Return a year | Sharpe | Holding | Difference at 2x cost, 95% range | Deepest fall, rule / hold | Invested | Turnover a year | Deflated Sharpe | Settings that beat holding | Better in both halves |
|---|---|---|---|---|---|---|---|---|---|---|
| Momentum | 6.4% | 0.51 | 0.55 | −0.05 (−0.40 to +0.31) | −25% / −36% | 94% | 4.6 | 0.84 | 25% | no |
| Trend following | 4.2% | 0.64 | 0.55 | +0.04 (−0.31 to +0.37) | −11% / −36% | 67% | 8.5 | 0.93 | 100% | yes |
| Breakout | 3.2% | 0.59 | 0.55 | +0.00 (−0.40 to +0.43) | −8% / −36% | 48% | 4.4 | 0.90 | 75% | no |
| Mean reversion | 0.7% | 0.25 | 0.55 | −0.37 (−0.82 to +0.10) | −9% / −36% | 8% | 5.0 | 0.46 | 0% | no |
| Volatility targeting | 5.3% | 0.61 | 0.55 | +0.05 (−0.14 to +0.26) | −21% / −36% | 89% | 2.5 | 0.92 | 50% | yes |
| Factor rotation | 8.4% | 0.57 | 0.74 | −0.18 (−0.44 to +0.09) | −34% / −35% | 90% | 5.2 | 0.85 | 0% | no |
| Regime-conditioned | 5.2% | 0.57 | 0.55 | +0.01 (−0.30 to +0.36) | −24% / −36% | 86% | 2.1 | 0.89 | 100% | no |
| Combination of four | 3.8% | 0.64 | 0.55 | +0.06 (−0.27 to +0.36) | −9% / −36% | 54% | 5.2 | 0.94 | 100% | yes |

Every range includes zero, so nothing is supported. Trend rules had much smaller falls, mostly because they held cash. The combination was no better than its best
member (difference 0.01, −0.18 to 0.20).

## Asset mixes against 60/40

| Mix | Return a year | Volatility | Sharpe | Difference at 2x cost, 95% range | Deepest fall | Turnover a year |
|---|---|---|---|---|---|---|
| 60/40 (benchmark) | 8.5% | 11.4% | 0.77 | – | −30% | 0.0 |
| Equal weight | 6.1% | 10.3% | 0.63 | −0.14 (−0.37 to +0.06) | −27% | 0.0 |
| All-weather style | 6.9% | 8.8% | 0.80 | +0.03 (−0.33 to +0.38) | −25% | 0.0 |
| Inverse volatility | 5.2% | 7.6% | 0.70 | −0.07 (−0.37 to +0.20) | −21% | 0.3 |
| Risk parity | 5.1% | 7.4% | 0.71 | −0.06 (−0.39 to +0.24) | −22% | 0.6 |
| Minimum variance | 4.1% | 6.1% | 0.69 | −0.08 (−0.45 to +0.28) | −20% | 0.7 |
| Trend-filtered risk parity | 4.0% | 5.1% | 0.80 | +0.01 (−0.41 to +0.43) | −11% | 2.0 |
| Regime switch | 7.8% | 9.3% | 0.85 | +0.08 (−0.13 to +0.31) | −19% | 0.6 |

The two risk-parity rows moved by up to 0.02 between two builds on the same day, because Yahoo revised adjusted closes slightly. No mix is supported. Several lowered risk, at the price of a lower return.

## Two questions about the signals

Test from 2021, 21-day holding, nine markets.

- **Does averaging conflicting signals help?** No evidence (t = 0.8). The page therefore shows models side by side and does not average them.
- **Are moves larger when signals disagree?** No evidence (t = −0.1).

These periods have now been seen. Do not tune the rules on them. A new idea needs a new version of the settings, written down before its run, and new data.

Code: `models/strategy_lab.py`, `models/allocation.py`, `python/cqti/intelligence/lab_build.py`. Tests: `tests/test_research_lab.py`. The dashboard shows the latest figures.
Historical simulation, not investment advice.
