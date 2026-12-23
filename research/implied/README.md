# Market-implied outlook (im-1.0)

**Status: PROTOTYPE.** First snapshot recorded 2026-12-23. No result yet: too few settled forecasts.
CFA areas: Derivatives (implied distributions, Black-76), Economics (policy and inflation expectations), Quantitative Methods (scoring).

## What it is

CQTI's own forecasts use only past prices and past economic data. This chapter adds prices that are themselves bets on
the future, and shows them next to CQTI's numbers:

| Source | What is computed | Code |
|---|---|---|
| Deribit options, BTC and ETH (public API) | For the listed expiry closest to 1 day, 1 week, 2 weeks and 1 month: chance the price at expiry is above today's index price, middle, 80% range, at-the-money volatility | `python/cqti/intelligence/implied.py` |
| Kalshi Fed decision market | Chance of each outcome at the next three meetings | same |
| Kalshi Fed rate ladder | Middle and 80% range of the target upper bound after each meeting | same |
| Kalshi CPI ladders, month and year | Chance of each reported value at the next release | same |

Config: `config/implied.yaml`. Page: `implied_view.py`, chapter "Market-implied outlook" under Quantitative Forecasts.

## Method

- Options: out-of-the-money implied volatility per strike, interpolated linearly in log-moneyness, gives undiscounted
  Black-76 call prices on the expiry's forward. Minus their slope in the strike is the chance of ending above that strike
  (Breeden-Litzenberger). The chance is clipped to [0, 1] and made non-increasing. Only listed strikes are used.
- Events: middle of the best bid and ask. A contract whose gap is wider than 10 cents has no price. Fed outcomes are
  rescaled to add to one; the raw total is shown. Ladders are turned into chances of each reported value.
- Nothing is estimated for a source that fails. An old copy (the fetcher's fallback) is shown with its time and never
  recorded as a new snapshot.

## Known biases, stated before any scoring

- Option chances are **risk-neutral**: they include the price of protection, so falls should look somewhat likelier than
  they turn out, and ranges somewhat wider.
- Event prices include the bid-ask spread and fee, and some contracts trade thinly.
- Expiries do not match CQTI's horizons exactly; the dates are shown, nothing is interpolated.

## Scoring, fixed before any outcome is known

- Ledger: `research/implied/ledger.jsonl`, one row per item and day, append-only and hash-chained. Never edited.
- Outcomes: `research/implied/outcomes.jsonl`, append-only. Options are settled with the Deribit delivery price on the
  expiry day (price above the index price when recorded = higher). Events with the market's final result.
- Measures: Brier score (options against 0.25 for a 50:50 guess), direction hit rate, share inside the 80% range
  (should be near 80%), Brier score of event prices.
- No judgement before 20 settled forecasts of a kind. Consecutive daily snapshots overlap, so the effective sample is
  smaller than the count.
- Planned comparison, once enough rows exist: Brier score of option chances against CQTI's forecasts for the same market
  and nearest horizon. The question is whether market prices are better calibrated than CQTI; no strategy is built on it
  without its own pre-registered test.

## Limits

Research only. Nothing here feeds a CQTI model, proposes a position or sends an order. Only BTC and ETH options in im-1.0;
stock-index options (SPY, QQQ) and Fed funds futures are not included yet.
