---
name: market-microstructure
description: CQTI skill for short-horizon trading research - market making, order-flow signals and intraday reversal. Use when the question involves bid-ask spreads, quoting, inventory risk, adverse selection, order books, order-flow imbalance, taker buy and sell volume, microprice, intraday or overnight reversal, or any strategy that holds for minutes to hours. Simulation only; never places quotes. States which data are needed, since CQTI stores daily bars only, and returns NO TRADE when they are missing.
---

# Market Microstructure: market making, order flow, intraday reversal

CFA areas: Equity Investments (market structure), Quantitative Methods. Status: guidance, no results. Not yet tested in CQTI.
Related: `execution-algorithms` (trading a decision cheaply), `mean-reversion` (slower reversal), `ethics-professional-standards` §3 (spoofing, wash trading).

## 0. First check: do we have the data?

| Question | Needs | In CQTI |
|---|---|---|
| Market making, queue position | full order book with timestamps, own fills | no |
| Order-flow imbalance | best bid and ask with sizes, every change | no |
| Taker imbalance (rough order flow) | bars with taker buy volume; Binance's public candles have this field | not stored |
| Intraday reversal | bars of 1 hour or less, ideally mid prices | not stored |

Daily bars cannot answer these questions. Say so and stop, or propose collecting data under `research-test`. Never rebuild
an order book, a spread or fills from daily bars. Live prices on the dashboard are display only and may not be stored.

## 1. Market making

**Idea.** Quote a buy and a sell price and earn the spread. **Who pays:** traders who want to trade now.
**What goes wrong:** better-informed traders pick off old quotes (adverse selection), and the position grows in a falling market (inventory risk).

- Effective spread = 2 x side x (price - mid). It splits into **realized spread** (what the maker keeps after the price settles) plus **price impact** (what informed traders took).
  A maker earns only if realized spread + rebate - fees > 0.
- Avellaneda-Stoikov quotes: centre = mid - q g s² T, total width = g s² T + (2/g) ln(1 + g/k).
  q inventory, g risk aversion, s price volatility, T time left, k how fast fills drop with distance. Long inventory lowers both quotes.

```python
import numpy as np
import pandas as pd

def spread_split(price, side, mid, mid_later):
    """Effective spread = realized spread + price impact, per trade. side: +1 buyer started it, -1 seller."""
    price, side, mid, later = (np.asarray(x, dtype=float) for x in (price, side, mid, mid_later))
    return pd.DataFrame({"effective": 2 * side * (price - mid), "realized": 2 * side * (price - later), "impact": 2 * side * (later - mid)})

def quotes(mid, inventory, risk, sigma, time_left, k):
    """Avellaneda-Stoikov bid and ask. Units must match: sigma in price per square root of the time unit."""
    centre = mid - inventory * risk * sigma ** 2 * time_left
    half = (risk * sigma ** 2 * time_left + 2 / risk * np.log(1 + risk / k)) / 2
    return centre - half, centre + half
```

**A simulation is too kind if** it fills every quote the price touches (the queue in front fills first), ignores delay, or assumes
your orders change nothing. Count a fill only when price trades *through* the quote, then stress the delay. If profit depends on touch fills, there is no evidence.

## 2. Order-flow signals

**Idea.** More aggressive buying than selling moves price. **Caution:** the link *within* the same interval is strong and is not a forecast. Only the *next* interval counts.

- Order-flow imbalance adds up changes in size at the best bid and ask.
- Microprice = (ask x bid size + bid x ask size) / (bid size + ask size). It leans to the side about to be used up.
- Taker imbalance = 2 x taker buy volume / volume - 1, from -1 to +1.

```python
def order_flow_imbalance(bid, bid_size, ask, ask_size):
    """Cont, Kukanov and Stoikov measure, one value per quote update; the first is NaN. Sum it over an interval."""
    b, B, a, A = (np.asarray(x, dtype=float) for x in (bid, bid_size, ask, ask_size))
    e = np.full(len(b), np.nan)
    e[1:] = ((b[1:] >= b[:-1]) * B[1:] - (b[1:] <= b[:-1]) * B[:-1] - (a[1:] <= a[:-1]) * A[1:] + (a[1:] >= a[:-1]) * A[:-1])
    return e

def microprice(bid, bid_size, ask, ask_size):
    return (ask * bid_size + bid * ask_size) / (bid_size + ask_size)

def taker_imbalance(taker_buy, volume):
    v = pd.Series(volume, dtype=float)
    return 2 * pd.Series(taker_buy, dtype=float) / v.where(v > 0) - 1
```

Test: regress the next interval's mid return on this interval's imbalance, HAC errors, out of sample. Then compare the predicted move with
the full cost of crossing the spread. Real predictability smaller than the spread is common and is not an edge.

## 3. Intraday reversal

**Idea.** A sharp move without news pushes price too far because someone needed to trade; it partly comes back. **Who pays:** the impatient trader.
**When it fails:** the move was news. Then it is momentum.

```python
def reversal_weights(past_returns, min_move=0.0):
    """Market-neutral: buy what fell most against the group, sell what rose most. Rows: time. Gross 1, or 0 when nothing moved enough."""
    x = past_returns.sub(past_returns.mean(axis=1), axis=0)
    x = -x.where(x.abs() >= min_move, 0.0)
    x = x.sub(x.mean(axis=1), axis=0)
    gross = x.abs().sum(axis=1)
    return x.div(gross.where(gross > 0), axis=0).fillna(0.0)
```

Traps
- **Bid-ask bounce:** trade prices flip between bid and ask, which looks like reversal. Use mid prices, or skip one bar between signal and entry. If the profit vanishes, it was bounce.
- Opening and closing auctions, lunch breaks and time zones: fix the session clock first.
- Turnover is huge. Report the break-even cost per trade next to the cost assumed.
- Exclude or separate scheduled news and earnings (`event-driven`).

## Before any claim

- [ ] Data listed in §0 exist, with timestamps in UTC and a delay assumption
- [ ] Signal known before entry; same-interval links not called forecasts
- [ ] Costs: fees, spread crossed, impact, at normal and double size
- [ ] Break-even cost and turnover reported
- [ ] Tested through `research-test`; quoting code stays in simulation
- [ ] Missing data or an edge below costs: NO TRADE
