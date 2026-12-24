# Volatility regression, price line and alpha: first run (2026-12-24)

Status: **PROTOTYPE.** Rules: `PLAN.md`, `config/alpha.yaml` (al-1.0). Recomputed at every dashboard build; the numbers of each build are in its `data.json` under `alpha`. Data to 2026-12-23.

**Volatility: 12 of 14 tests passed.** Out-of-sample R2 from 35% (Bitcoin, month) to 63% (S&P 500 fund, week). Not passed: gold and Ethereum over a month, where a weighted average of recent days does about as well.
- Typical error 16% to 25% of the volatility level. The 80% ranges held 73% to 77% of the time for funds (slightly too narrow) and 82% to 91% for coins (too wide).
- The same regression on returns: R2 from -2% to +2%. It did not beat "always up" on direction in a useful way in any market.
- This is a risk tool. It is not a trading edge.

**Straight line, S&P 500.** It fits the past (R2 92% now, 77% in a typical window), but one month ahead it did worse than "no change" (R2 -3.8 over 167 months) and named the direction 49% of the time. Always saying up: 66%.

**Alpha: found in 3 of 13 rules, none of which passed its own main test.**

| Rule | Alpha a year (95% range) | Last 3 years | p |
|---|---|---|---|
| Funding carry, BTC and ETH | 4.8% (2.2 to 7.4) | 0.4% | 0.000 |
| Coin momentum | 42.9% (9.5 to 76.3) | 49.0% | 0.006 |
| Coin momentum and carry | 31.7% (5.6 to 57.9) | 28.8% | 0.009 |

- All 8 fund strategies have negative alpha: holding their market exposure directly paid more.
- Coin momentum rests on few days and on extreme funding payments (`research/premia/RESULTS.md`). The two momentum rules are nearly the same bet.
- None of 23 markets and companies has a three-year alpha that is clearly different from zero.
- Sector alpha does not last: rank correlation 0.02 with the next quarter (64 quarters, p 0.32).
