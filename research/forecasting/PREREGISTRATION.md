# Forecasting and decision engine: rules written before the first run

- Status: PROTOTYPE since the first run on 2026-12-18 (0 of 36 tests passed, see `RESULTS.md`). Nothing here is VALIDATED.
- Written 2026-12-18, before any model below was run on real prices. Parameters: `config/forecasting.yaml`.
- CFA areas: Quantitative Methods, Economics, Portfolio Management, Ethical and Professional Standards.

## Question

Can any model tell, better than the long-run share of rising periods, whether a market will be higher after 1 day,
1 week, 2 weeks or 1 month? If so, is the edge large enough to trade after costs?

Economic case for an edge: slow reaction to news (trend), paid liquidity (reversal), and compensation for macro risk.
Case against: these are the most watched markets in the world and the rules are public.

## Models (13), each tested alone

| Group | Models |
|---|---|
| Trend | 12-1 month momentum; price and 50-day against the 200-day average; place in the 55-day range; 3-month persistence |
| Mean reversion | 20-day z-score; outside the 2 sd Bollinger band; RSI 14; 5-day reversal |
| Statistical | logistic regression on all price features; ridge regression; gradient boosting (price and macro); two-state Markov volatility regime |
| Macro | logistic regression on rate expectations, curve, yields, breakeven inflation, dollar, VIX, credit, core CPI, unemployment, claims, net liquidity |

A single indicator becomes a probability through a one-variable logistic
regression, so the data decide its sign. A Bollinger %B is a rescaled z-score, so the Bollinger model uses the band state.

Ensembles (4): equal weight; weights from past log-loss gains over the base rate; the same within the current trend
regime; equal weight recalibrated by logistic regression. All weights use matured outcomes only.

Benchmarks: the base rate (share of rising periods so far), volatility-scaled history, a 50% forecast, and buy-and-hold.

## Data splits

1. Expanding training window, refit every 126 bars. Training labels must end before the block they are used for (purge = horizon).
2. Validation: out-of-sample forecasts before 2021-01-01. Test: from 2021-01-01; validation labels must end before it.
3. For each market and horizon, the candidate with the lowest validation log loss is selected. It gets one test.
   That makes at most 36 primary tests. All other results are exploratory and shown as such.
4. Overlapping labels: HAC standard errors with at least horizon - 1 lags.

## A selected model is Supported only if all of these hold

1. Lower log loss than the base rate in validation and in test.
2. The one-sided HAC test of that gain in the test period passes Benjamini-Hochberg at 10% over all primary tests.
3. Its rule has a positive Sharpe ratio at double costs, above buy-and-hold of the same instrument.
4. Deflated Sharpe ratio of at least 0.95, counting every candidate and horizon for that market.
5. Probability of backtest overfitting below 0.50 (CSCV, 10 blocks).
6. Calibration error of at most 0.05 in the test period.

Weak: rule 1 holds and p < 0.10. Too little data: fewer than 200 validation forecasts. Otherwise: no evidence.

The rule: long when the expected move (from the probability and the average past rise and fall) is above the round-trip
cost, short when below minus that cost, else flat. Entry at the next open. Each signal is held for the horizon.

## What is published

- If the selected model is Supported, its probability. Otherwise the volatility-scaled history, which has no view on
  direction beyond past drift. An unsupported model never sets a published probability or a decision.
- 50%, 80% and 95% intervals only where test coverage lies inside the bands in the config.

## Decisions

- **WAIT**: no Supported model, or the risk engine blocks the position. WAIT is the charter's NO TRADE.
- **HOLD**: a Supported model, but the expected payoff does not cover double costs. Keep what you have, add nothing.
- **BUY / SELL**: Supported, payoff after double costs positive both at the horizon and with the stop and target, and the risk engine approves a size.

## Limits stated in advance

- 2021 onwards was already used in other CQTI work, so the test period is not untouched. Only the live ledger is.
- Macro series are the latest vintage, shifted by a typical publication delay. Revisions are a small look-ahead. Payrolls are left out for that reason.
- There is no point-in-time history of consensus, so economic surprises cannot be tested and are not a model input. Upcoming events are shown, not modelled.
- Markets were chosen today. Bitcoin and Ethereum are known winners. Crude futures jump when the contract rolls.
- Yahoo closes for futures and the dollar index are research grade.

## Amendment fc-1.1, written 2026-12-18 before its first run

The fc-1.0 results were known when this was written, so the new candidate below is a further trial on a test period
that is already used. It is counted in the overfitting probability and the deflated Sharpe ratio. All pass marks stay the same.

1. **One more candidate, the volatility-adjusted ensemble.** Average the log odds of four simple models: 12-month momentum, 20-day z-score,
   logistic regression and the Markov volatility state. Then shrink the distance from the base rate by
   min(1, 1-year volatility / current volatility). Idea: signals are noisier when volatility is above normal. No parameter is fitted.
   The other ensembles keep their 13 inputs.
2. **Three direction outcomes.** Rise, flat and fall. Flat is a move smaller than 0.25 times the volatility of the horizon.
   Reported with observed frequencies since 2021.
3. **Barrier probabilities.** Chance that closes reach a target before a stop within the horizon. Stop: 2.5 times the 14-day average range.
   Target: 1.5 times the stop distance. Both were already the rules of fc-1.0. Forecast and observed frequencies since 2021 are shown.
   They use daily closes, so touches within the day are missed.
4. **Clearer decisions.** New position: BUY, SELL, WAIT or NO TRADE. Existing position: HOLD or SELL.
   WAIT: no tested edge, or an edge that does not cover double costs. NO TRADE: too little data, or the risk engine blocks the position.
   HOLD now refers only to existing positions and means that no tested model argues for selling.

Forecasts already recorded under fc-1.0 stay as they are. New fields start with the next forecast date.
