---
name: execution-algorithms
description: CQTI skill for simulated trade execution - TWAP, VWAP, participation (POV), Almgren-Chriss schedules, market impact, implementation shortfall and capacity. Use when asked how to split or schedule a large order, how much trading costs or slips, how big a strategy can get, or how to measure execution quality. Simulation only; contains no order routing and may never submit an order.
---

# Execution Algorithms (simulated only)

CFA areas: Portfolio Management (trade execution), Equity Investments. Status: guidance, no results.
Existing code: `backtesting/costs.py` (`CostModel`: fee, spread, slippage, square-root impact), `backtesting/engine.py` (next-open fills, volume cap),
`execution/simulator.py`. Use these for backtests. **No broker, exchange or API code may be added** (CLAUDE.md §1).

## 1. Choose a schedule

| Schedule | How it trades | Use when | Weakness |
|---|---|---|---|
| All at once | one trade | order is tiny against volume | full impact |
| TWAP | equal amounts over time | no volume data | ignores busy hours; predictable |
| VWAP | follows the usual volume curve | benchmark is the day's average price | the curve must come from *earlier* days |
| POV | fixed share of actual volume | volume is uncertain | finish time unknown |
| Almgren-Chriss | faster start when risk matters more | price risk against impact | needs impact and volatility estimates |

CQTI trades daily bars, usually well under 1% of volume. There, turnover matters far more than the schedule. Say this before building anything.

```python
import numpy as np
import pandas as pd

def twap(quantity, n):
    return np.full(n, quantity / n)

def vwap_schedule(quantity, past_volume):
    """past_volume: rows are EARLIER days, columns are intervals. Today's volume must not be in it."""
    share = past_volume.div(past_volume.sum(axis=1), axis=0).mean()
    return (quantity * share / share.sum()).to_numpy()

def pov(quantity, volume, rate):
    """Trade `rate` of each interval's volume until done. Returns fills; the sum can be below quantity."""
    want = rate * np.asarray(volume, dtype=float)
    before = np.concatenate([[0.0], np.cumsum(want)[:-1]])
    return np.clip(quantity - before, 0.0, want)

def almgren_chriss(quantity, n, sigma, eta, risk):
    """Trades per interval (length 1). sigma: price volatility per interval; eta: temporary impact in price per unit traded per interval;
    risk: penalty on variance. risk = 0 gives TWAP. Continuous-time approximation, good when kappa is well below 1."""
    kappa = np.sqrt(risk * sigma ** 2 / eta)
    if kappa * n < 1e-6:
        return twap(quantity, n)
    left = np.sinh(kappa * (n - np.arange(n + 1))) / np.sinh(kappa * n)
    return -quantity * np.diff(left)
```

## 2. Measure the cost: implementation shortfall

Compare with the price at the moment of the **decision**, and include what was never bought.

```python
def shortfall(side, quantity, decision, arrival, fills, end_price, fees=0.0):
    """Cost in money, positive = worse. side: +1 buy, -1 sell. fills: list of (quantity, price). The parts add up to the total."""
    done = sum(q for q, _ in fills)
    paid = sum(q * p for q, p in fills)
    out = {"delay": side * done * (arrival - decision), "trading": side * (paid - done * arrival),
           "missed": side * (quantity - done) * (end_price - decision), "fees": fees}
    return {**out, "total": sum(out.values())}
```

- **Delay** is usually ignored and often the largest part for fast signals.
- **Missed** punishes algorithms that look cheap because they did not finish.
- Beating VWAP is not proof of skill: a large order moves the VWAP it is compared with.

## 3. Impact and capacity

Square-root rule: impact = k x daily volatility x sqrt(order / daily volume). CQTI uses k = 0.1 as an **assumption**, never fitted to own trades.
Capacity is the size at which impact eats the edge.

```python
def capacity(edge, fixed_cost, k, sigma, daily_volume):
    """Order value at which edge per trade equals fixed cost plus square-root impact, one way. 0 if fixed costs alone eat the edge."""
    spare = edge - fixed_cost
    return 0.0 if spare <= 0 else daily_volume * (spare / (k * sigma)) ** 2
```

Report capacity at 1x and 2x costs. Small coins and shortened holiday sessions need thinner volume (`config/premia.yaml`, `thin_day`).

## 4. Traps

- Today's total volume used to plan today's trades (look-ahead).
- Filling at the high or low of the bar, or at the close that created the signal.
- Tuning the schedule on the same days used to judge it.
- Reporting savings without the unfilled part.

## Checklist

- [ ] Decision, arrival and fill times are separate
- [ ] Volume curve from earlier days; participation cap set
- [ ] Shortfall split into delay, trading, missed and fees
- [ ] Impact parameter labelled as an assumption and doubled in a stress run
- [ ] Output marked simulated; the risk engine reviewed the target first; NO TRADE if the edge is below cost
