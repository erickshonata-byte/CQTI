# Signal insights: rules written before the first run

- Status: PROTOTYPE (first run 2026-12-18). Nothing here is VALIDATED.
- Written: 2026-12-18. Parameters: `config/insights.yaml`.
- CFA areas: Quantitative Methods, Equity Investments, Alternative Investments, Portfolio Management.
- Skills: technical-analysis, momentum-strategies, mean-reversion, market-regime-analysis,
  volatility-modelling, quantitative-risk-management, quantitative-backtesting.

## Hypotheses

| Signal | State (+1 / 0 / -1), known at the close | Why it might work | Prediction |
|---|---|---|---|
| Trend | price and 50-bar average both above / mixed / both below the 200-bar average | slow reaction to news | +1 is followed by better returns than -1 |
| Momentum | 12-1 month return above 1 / within 1 / below -1 of its own volatility | under-reaction, hedging flows | same |
| Breakout | long after a 55-bar high until a 20-bar low; mirrored for short | herding, position limits | same |
| Stretch | -1 when 2 sd above the 20-bar mean, +1 when 2 sd below, until within 0.5 sd or 10 bars; off when volatility was high the day before | liquidity provision | price moves back |
| Relative | top / middle / bottom third of risk-adjusted 12-1 momentum across the nine assets | flows between assets | leaders stay ahead |

## Test

1. Outcome: return from the next open to the close `horizon` bars later. The signal bar is never traded.
2. Statistic: slope of that return on the state, with HAC errors and lag at least horizon - 1. The slope
   removes the asset's own average drift, so "stocks went up" does not count as skill.
3. Development period: before 2021-01-01. Test period: from 2021-01-01. Labels that cross the boundary are dropped.
4. Rule return: hold the asset only while the state is +1, otherwise cash. CQTI engine, next-open fills, costs
   at 1x and 2x. Compared with buy-and-hold in the same engine.
5. 45 tests (5 signals x 9 assets). Benjamini-Hochberg at 10% on one-sided test-period p-values.
6. The five signals pooled across assets are a separate family, also at 10%.

## Grades

- **Supported**: slope > 0 in both periods, passes Benjamini-Hochberg, and the rule's test-period Sharpe at 2x
  costs is above buy-and-hold.
- **Weak**: slope > 0 in both periods and one-sided test-period p < 0.10, but not all of the above.
- **No evidence**: anything else.
- **Too few cases**: fewer than 10 separate non-zero episodes in the test period.

The dashboard says NO TRADE unless the current state is +1 on a Supported signal AND the risk engine approves.
A -1 state on a Supported signal says avoid. No grade can override the risk engine.

## Known limits, stated in advance

- 2021 onwards has been used in earlier CQTI work on some of these assets and similar rules, so it is not untouched.
- The nine assets were chosen today. SMH, BTC and ETH are known winners (hindsight).
- Tests on related assets and signals are correlated. Ethereum has about three years before the test period.

## Changes after the first run (2026-12-18)

- Pooled test: the first version averaged over all calendar dates. Weekend dates hold only crypto, so crypto
  counted too much. The average now uses Monday to Friday. No parameter, threshold or grade changed.

## First-run results (2026-12-18, closes of 17 December 2026)

Generated from `reports/insights/2026-12-18/data.json`. All 45 tests are in the trial register.

- Grades: No evidence 43, Weak 2 (Supported 0).
- One-sided test-period p below 0.10: Energy stocks stretch p 0.038 (No evidence, t before 2021 -0.4); Gold momentum p 0.052 (Weak, t before 2021 0.9); Gold relative p 0.046 (Weak, t before 2021 1.5).
- Pooled test-period t: trend 0.23, momentum -0.15, breakout -0.02, relative 0.29, stretch 0.22. None supported.
- 95% one-day VaR breach rates: S&P 500 5.3%, Nasdaq 100 5.3%, Semiconductors 5.6%, Energy stocks 4.7%, US Treasuries 7-10y 5.5%, Gold 5.3%, US dollar 5.3%, Bitcoin 5.1%, Ethereum 5.2%.
- Conclusion: no evidence that these signals predict direction. NO TRADE on all nine assets.
