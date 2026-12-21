# BTC-USD analysis, 17 December 2026

**Status: PROTOTYPE** (descriptive, in-sample). CFA areas: Alternative Investments, Quantitative Methods.
Historical data only. Not investment advice.

## Conclusion

**NO TRADE.** BTC is in a strong downtrend with very high volatility. There is no statistical evidence that this is a good time to buy or short. All four CQTI rules run on BTC hold cash, and no risk limits are approved.

## Where it stands (FACT and calculations from stored daily bars, close of 16 December: $43,989)

| Measure | Reading |
|---|---|
| Return over 7 / 30 / 90 / 365 days | −12.8% / −32.2% / −42.4% / −49.9% |
| Below the peak close ($124,753, 6 Oct 2025) | −64.7% |
| Versus 50-day / 200-day average | −29.3% / −36.5%, both averages falling |
| 30-day volatility, annualized | 85%, higher than 98% of the past 5 years |
| RSI (14-day) | 27 |
| 90-day correlation with SPY | 0.48 |
| 1-day 95% VaR / 97.5% expected shortfall (365 days) | 3.9% / 8.1% |

## Levels

- **$40,864:** 5 December low, the lowest price in a year. A daily close below it means the downtrend is continuing.
- **About $50,400–50,600:** recent high close and 20-day average. A close above is the first sign of stabilizing.
- **About $62,000 and $69,000:** 50-day and 200-day averages.

## After similar falls

Cases below the 200-day average with a 30-day fall of at least 25%, spaced at least one horizon apart:

| Horizon | Cases | Median return | 95% range for the median | Share that rose |
|---|---|---|---|---|
| 30 days | 13 | +4.3% | −3.3% to +9.4% | 54% |
| 90 days | 10 | +25.3% | −12.0% to +43.8% | 60% |

Both ranges include losses, so this is not evidence of a rebound. The thresholds were chosen after seeing the current fall.

## Reported drivers (secondary sources, read as search summaries, not verified)

- Encryption fears after a 2 December US government statement: [Bitcoin Foundation](https://bitcoinfoundation.org/news/bitcoin/encryption-fears-drive-bitcoin-down-12-as-rebound-above-44k-fades/)
- Heavy liquidations around 5 December: [The Quantum Solutions](https://thequantumsolutions.com/bitcoin-crash-december-2026/)
- ETF outflows of about $282 million on 16 December: [TokenPost](https://tokenpost.com/news/investing/77123)
- Fed rate rise on 9 December: [Diverzeent](https://www.diverzeent.com/bitcoin-etf-outflows-december-11-2026-fidelity-fbtc-blackrock-ibit-fed/)
- Strong dollar: [TMGM](https://www.tmgm.com/en/analysis/market-news/article/bitcoin-price-forecast-etf-outflows-and-usd-strength-keep-btc-bulls-on-the-defensive-202612171111)

## Limitations

- One free source (Yahoo), aggregated across venues. Volume is unreliable.
- Few comparable cases, and BTC's market has changed a lot since 2014.
- No on-chain, futures-funding or options data.
- Only momentum passed the earlier BTC screen. Trend-following and volatility-managed were rejected, and mean-reversion was never evaluated on BTC.

## Full script output

Produced by `btc_analysis.py` in this folder.

```
sample 2014-09-17 to 2026-12-16, 4474 bars; close 43,989
returns: {1: '-0.6%', 7: '-12.8%', 30: '-32.2%', 90: '-42.4%', 180: '-30.8%', 365: '-49.9%'}
peak close 124,753 on 2025-10-06, drawdown -64.7%
SMA20 50,638 price -13.1%, SMA slope 20d -23.2%
SMA50 62,192 price -29.3%, SMA slope 20d -16.7%
SMA100 72,012 price -38.9%, SMA slope 20d -7.1%
SMA200 69,268 price -36.5%, SMA slope 20d -3.7%
vol30 85%, 5y percentile 98%
vol90 60%, 5y percentile 80%
RSI14 27.3; worst day in 30: -14.0% on 2026-12-04
volume 7d avg / 90d avg 0.78 (vendor aggregate)
range 30d: low 40,864 (2026-12-05) high 65,365 (2026-11-17)
range 90d: low 40,864 (2026-12-05) high 87,364 (2026-09-21)
range 365d: low 40,864 (2026-12-05) high 97,861 (2026-01-14)
corr with BTC, 90 / 365 common sessions: {'ETH-USD': (np.float64(0.86), np.float64(0.86)), 'GLD': (np.float64(0.37), np.float64(0.29)), 'SPY': (np.float64(0.48), np.float64(0.49)), 'UUP': (np.float64(-0.24), np.float64(-0.16))}
1-day 95% VaR 3.9%, 97.5% ES 8.1%
last 10 closes: ['47,403', '47,298', '50,420', '46,877', '46,930', '47,602', '47,586', '45,697', '44,234', '43,989']

forward returns by state (overlap removed: episodes at least h days apart)
h=30 all days                       n=142 median +2.9% [+1.0%, +4.3%] share up 61% worst -43.5% best +121.2%
h=30 below SMA200                   n= 65 median -1.1% [-3.5%, +6.0%] share up 45% worst -41.5% best +54.0%
h=30 above SMA200                   n= 95 median +4.8% [-0.7%, +9.5%] share up 58% worst -25.5% best +68.7%
h=30 30d return <= -25%             n= 15 median -1.8% [-14.0%, +7.3%] share up 40% worst -31.3% best +38.0%
h=30 drawdown >= 45%                n= 71 median +3.0% [-1.8%, +7.3%] share up 58% worst -35.2% best +58.7%
h=30 below SMA200 and 30d <= -25%   n= 13 median +4.3% [-3.3%, +9.4%] share up 54% worst -10.1% best +43.3%
h=90 all days                       n= 47 median +9.9% [+0.7%, +24.2%] share up 64% worst -51.4% best +355.1%
h=90 below SMA200                   n= 25 median +1.0% [-10.4%, +31.0%] share up 52% worst -45.9% best +56.7%
h=90 above SMA200                   n= 35 median +6.8% [-7.5%, +46.6%] share up 54% worst -37.8% best +254.7%
h=90 30d return <= -25%             n= 11 median -0.5% [-23.3%, +33.4%] share up 45% worst -39.7% best +98.6%
h=90 drawdown >= 45%                n= 25 median +11.5% [-8.6%, +27.4%] share up 64% worst -44.5% best +88.3%
h=90 below SMA200 and 30d <= -25%   n= 10 median +25.3% [-12.0%, +43.8%] share up 60% worst -23.5% best +98.6%

strategy weights at last close (before risk review)
ts_momentum      weight 0.0%; state since 2025-07-30
trend_following  weight 0.0%; state since 2026-10-14
vol_managed      weight 0.0%; state since 2026-12-04
mean_reversion   weight 0.0%; state since 2026-11-14
```
