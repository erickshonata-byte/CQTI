---
name: carry-strategies
description: CQTI skill for carry research across currencies, futures, bonds, crypto funding, dividends and volatility. Use when asked about carry trades, roll yield, contango and backwardation, funding rates, cash-and-carry, basis trades, yen carry, or income that is earned if prices do not move. Separates carry from price change, charges financing and margin, stresses crashes, and returns NO TRADE when carry does not cover costs and tail risk.
---

# Carry Strategies

CFA areas: Derivatives, Fixed Income, Economics, Alternative Investments. Status: guidance.
Related: `economics` §7 (currency parity), `derivatives` §1 (futures), `fixed-income` §2 (roll-down), `options-volatility-strategies` (volatility carry).

## 1. What CQTI already found (pr-1.0, 2026-12-24: 0 of 7 supported)

| Test | Sharpe after normal costs | Verdict |
|---|---|---|
| Funding carry, BTC and ETH | 5.31 | not supported: the 7-day filter loses money. Above a Treasury bill: 22.6% in 2021, -1.8% in 2026 to 24 December |
| Coin carry ranking | 0.25 | not supported |
| Oil carry | -0.05 | not supported |

The high Sharpe ratio comes from the early years and leaves out exchange failure and liquidation. **Never quote 5.31 without that.**
Rules are frozen (`config/premia.yaml`). The weekly forward record gets no verdict before 52 weeks. Code: `models/premia.py`, `python run_cqti.py premia`.
Not tested: currency carry and bond carry, since CQTI has no forward rates or futures chains.

## 2. Definition

**Carry is what you earn if prices stay where they are.** Total return = carry + price change. A strategy pays only if price change does not take the carry back.
**Who pays:** hedgers, and traders who want leverage. **What you are paid for:** often crash risk.

| Market | Carry, per year |
|---|---|
| Currency | foreign rate - home rate, better taken from forwards |
| Commodity future | (near / far - 1) x 365 / days between them. Positive in backwardation, negative in contango |
| Bond | yield - financing rate + roll-down along the curve |
| Stock index | dividend yield - financing rate |
| Crypto perpetual | funding received by the short, minus the Treasury bill you give up |
| Volatility | implied - expected realized |

```python
import numpy as np
import pandas as pd

def futures_carry(near, far, days_between):
    """Yearly carry of a long position. Positive: backwardation."""
    return (near / far - 1) * 365 / days_between

def fx_carry(spot, forward, days):
    """Yearly carry of holding the foreign currency. Quotes: home currency per unit of foreign."""
    return (spot / forward - 1) * 365 / days

def bond_carry(y, y_shorter, financing, duration, years_held=0.25):
    """Yearly carry plus roll-down if the curve does not move. y_shorter: yield today at maturity minus years_held."""
    return y - financing + duration * (y - y_shorter) / years_held

def split_return(total, carry_per_period):
    """How much was carry and how much was price. Both columns are sums."""
    d = pd.concat([total, carry_per_period], axis=1, keys=["total", "carry"]).dropna()
    return {"total": float(d.total.sum()), "carry": float(d.carry.sum()), "price": float((d.total - d.carry).sum())}
```

## 3. Two designs

- **Across a group:** long the highest carry, short the lowest, equal risk per position. Ranks travel better than raw levels.
- **One market:** hold only while carry exceeds costs plus a buffer. Doing nothing earns the bill rate, so subtract it.

Use the carry known at the decision. Funding is set through the day: the rate paid *after* the decision may not be used.

## 4. Crash risk

- Test the days when carry breaks: yen moves, stock falls, funding turning negative, exchange failure.
- Report skew, worst day, worst month and expected shortfall beside the Sharpe ratio. A high Sharpe ratio with negative skew is a warning.
- Hedged does not mean safe. In cash-and-carry the short future can be liquidated while the coin sits elsewhere.

```python
def liquidation_move(margin, notional, maintenance):
    """Rise in price that liquidates the short leg if no margin is added, as a share of the entry price.
    margin and notional in money at entry; maintenance as a share of current notional."""
    return (margin / notional - maintenance) / (1 + maintenance)
```

- Carry trades unwind together. Count currency, funding and volatility carry as one risk group until correlations in stress say otherwise.

## Checklist

- [ ] Carry and price change reported separately, both after financing
- [ ] Roll, borrow, margin and conversion costs included, at 1x and 2x
- [ ] Results by year, to show fading; not only the full period
- [ ] Liquidation, exchange failure and worst month stated
- [ ] Existing pr-1.0 verdicts shown first; new ideas go through `research-test`
- [ ] Carry below costs plus buffer: NO TRADE
