# Do market regimes improve results? First run, 2026-12-19

**Status: PROTOTYPE. Result: no evidence.** CFA areas: Quantitative Methods, Portfolio Management.

- **Question:** does staying out of US stocks in a bad regime give a better Sharpe ratio than always holding them?
- **Rule set before the test:** a rule helps only if the 95% range of the Sharpe difference, at double costs, lies above zero.
- **Data:** SPY with dividends, Yahoo, to 2026-12-18. Models were fitted on data to 2018-12-31 and then kept fixed. Test from 2019, 2,003 days.
- **Timing and cost:** the regime at one close sets the position for the next day. Cost is 0.05% per side, and 0.10% in the stress case. Cash earns nothing, and the Sharpe ratio subtracts no cash return. This is slightly unfair to the rules.
- **Uncertainty:** block bootstrap, 2,000 draws of 21-day blocks, seed 20261219.
- **Variants tried:** four. All are listed.

| Stay out when | Sharpe, rule | Sharpe, hold | Difference at 2x cost, 95% range | Invested | Switches | Deepest fall, rule / hold |
|---|---|---|---|---|---|---|
| the trend rule says bear | 0.57 | 0.87 | −0.64 to 0.08 | 87% | 15 | −34% / −34% |
| volatility ranks high | 0.99 | 0.87 | −0.46 to 0.72 | 80% | 30 | −13% / −34% |
| the Markov model says turbulent | 0.93 | 0.87 | −0.34 to 0.47 | 93% | 37 | −21% / −34% |
| the mixture model says turbulent | 0.68 | 0.87 | −0.53 to 0.00 | 99% | 14 | −40% / −34% |

Every range includes zero, so no rule is used for decisions. The volatility rule had a smaller deepest fall, which is worth a separate
test that is written down first. Do not tune these rules on the period from 2019, because it has now been seen.

Code: `models/market_regimes.py`. Settings: `regimes` in `config/research_desk.yaml` (rd-1.0). The dashboard shows the latest figures.
Historical simulation, not investment advice.
