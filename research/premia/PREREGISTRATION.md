# Risk premia and coin rankings: rules written before the first run

- Status: HYPOTHESIS until the first run. Written 2026-12-24. Parameters: `config/premia.yaml` (pr-1.0).
- CFA areas: Derivatives, Alternative Investments, Quantitative Methods, Portfolio Management.

## Why these tests

CQTI's earlier work asked one hard question: which way will a well-known market move next? No model passed. These tests ask a different
question: is anybody paid for carrying a risk that others want to get rid of? And is it easier to say which coin does better than another
than to say where the market goes?

| Test | Who pays, and why it could last | It is wrong if |
|---|---|---|
| Funding carry, BTC and ETH | Buyers with borrowed money pay the holder of the short future | funding, after costs, does not beat a Treasury bill |
| Volatility premium, S&P 500 | Investors pay for protection against a fall | implied volatility does not exceed what follows by more than the cost |
| Volatility premium, BTC and ETH | The same, in a younger market | the same |
| Oil carry | Producers sell futures ahead of time. When stocks are low, near contracts cost more | the direction of the roll result does not predict the fund's return |
| Coin momentum | Slow reaction in small, thinly followed markets | last month's winners do not beat last month's losers |
| Coin carry | Crowded buyers overpay through funding | coins with low funding do not beat coins with high funding |
| Coin momentum and carry | Average of the two ranks | the average does not earn a return |

## Data

- Binance perpetual futures, daily prices, dollar volume and funding. **Coins that later died are included** (for example LUNA, FTT, SRM):
  the list of names comes from Binance's file archive, not from what trades today. A coin leaves when its volume stops. The position is then closed at
  the last price with an extra loss of 20%, whether it was long or short.
- Still biased: only coins that Binance listed. Coins that failed before a listing were never available to us.
- Binance spot prices for the coin side of the funding carry. Yahoo for the S&P 500, VIX, 13-week bill, USO and the front oil contract.
- Deribit's volatility index. On 2026-12-24 Deribit had switched off the history method, so only our saved copies are used (from July 2024). That is
  about 29 months, below the minimum of 36. The rule in the settings therefore gives "Too little data" whatever the result looks like.
- Oil: free data have no history of single contracts. The roll result is measured as the return of USO minus the change of the front contract. This is a proxy.
- Gold: no test. Its curve follows interest rates, and free history is missing.

## Method

- Decided at one close, traded at the next, first return the day after. Costs at normal and double size. Market impact grows with the square root of our share of
  the day's volume and with volatility, on US$1 million of capital.
- Every result is measured above cash. The funding carry must beat the Treasury bill, because it ties up all the capital. The other tests need little capital and are measured against zero.
- Variance is sold in one-month steps that do not overlap. The result is in volatility points: (implied² − later²) / (2 × implied). A small account cannot trade
  this directly. It measures whether the premium exists.
- Uncertainty: block bootstrap, 2,000 draws. Seven tests, 25 variants, all counted.

## A test is Supported only if all of these hold

1. The 95% range of the Sharpe ratio at double costs lies above zero.
2. The deflated Sharpe ratio is at least 0.95, counting all 25 variants.
3. Above zero in both halves of the sample.
4. Every listed setting is above zero at double costs.
5. It survives a 10% false discovery rate across the seven tests.

The first setting in each list is the headline. The others check robustness and can never replace it.

## What a pass would and would not mean

These premia are described in published work, including the years tested here. No part of this history is untouched. A pass would mean "worth recording forward", status BACKTESTED.
It would not be a signal, and nothing is approved for trading. The forward record in `ledger.jsonl` is the only clean test. It gets no verdict before 52 weeks.

## Forward record

Once a week the daily build writes down what each rule would hold, with prices at that moment, before the outcome is known. The two older rules that
passed the first screen (momentum across eight funds, trend in Bitcoin) are recorded the same way. The daily build runs on GitHub, where
Binance futures do not answer, so the coin rules are recorded on OKX with the same settings. Every row is hypothetical: the risk engine blocks all positions until the owner writes limits.
