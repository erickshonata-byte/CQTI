# Risk premia and coin rankings: results of the first run (2026-12-24)

Status: **PROTOTYPE, 0 of 7 supported.** Rules: `PREREGISTRATION.md`, `config/premia.yaml` (pr-1.0). Numbers: `results.json`. Run: `python run_cqti.py premia --end 2026-12-24`.
Data: 678 coin futures listed since 2019, 371 used at least once, 71 of those no longer trade.

| Premium | Sharpe | At 2x costs (95% range) | p | Failed on |
|---|---|---|---|---|
| Funding carry, BTC and ETH | 5.31 | 5.31 (3.48 to 7.23) | 0.000 | one of four settings (7-day filter) loses money |
| Coin momentum | 0.83 | 0.69 (0.05 to 1.33) | 0.029 | deflated Sharpe; false discovery rate |
| Coin momentum and carry | 0.83 | 0.64 (-0.06 to 1.36) | 0.047 | range; deflated Sharpe; false discovery rate |
| Coin carry | 0.25 | 0.08 (-0.69 to 0.90) | 0.421 | four checks |
| Volatility premium, S&P 500 | 0.43 | 0.08 (-0.37 to 0.91) | 0.390 | all five checks |
| Oil carry | -0.05 | -0.09 (-0.56 to 0.37) | 0.648 | all five checks |
| Volatility premium, BTC and ETH | -0.94 | -1.28 (-2.21 to -0.40) | 0.998 | too little data: 30 of 36 months needed |

What to keep in mind
- **Funding carry has faded.** Above a Treasury bill it made 13.9% in 2020 and 22.6% in 2021, but -0.7% in 2025 and -1.8% in 2026 so far. The high Sharpe ratio comes from the early years,
  and exchange failure and liquidation are not modelled.
- **Coin momentum just missed the false discovery rate** (p 0.029 against a limit of 0.0286). It stays a miss. Its deepest fall was 56% of capital, and much of its gain came in 2026.
- **The deflated Sharpe ratio is harsh here.** It uses the spread of Sharpe ratios over all 25 settings, and the funding carry widens that spread. The rule was fixed in advance, so it was not changed.
- **S&P 500 volatility** was priced above what followed in 83% of months (18.4 against 14.7 on average), but one month lost 72 points. Doubling the cost removes the gain.
- **Coin momentum rests on few days** (checked after the run; it changes no verdict). Without the ten best of 2,362 days, the summed gain falls from 251% to 100% of capital. About half of the gain is funding, mostly from
  holding coins in a squeeze, where short sellers pay extreme rates. Such trades may not be possible at the size and cost assumed.
