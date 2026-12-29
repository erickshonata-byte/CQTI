---
name: event-driven
description: CQTI skill for event studies and event-driven strategies - earnings drift, central-bank and data releases, mergers, index changes, spin-offs, token unlocks, listings and option expiries. Use when asked how an event affects a price, whether to trade before or after an announcement, whether surprises matter, or to test any "after X happens, price does Y" idea. Enforces exact announcement times, abnormal returns, clustered inference and NO TRADE when events are few.
---

# Event-Driven Research

CFA areas: Corporate Issuers, Equity Investments, Economics, Quantitative Methods. Status: guidance.
Related: `corporate-issuers` §7-8 (restructuring, mergers), `economics` (surprises), `research-test` (procedure), `market-notes` (daily commentary, which is not a test).

## 1. What CQTI already found

- Only 5 of 36 market and event pairs showed clearly larger moves. Largest: gold after a Fed decision, 1.9 times a normal move (1.6 to 2.2).
- Widening price ranges on event days was not clearly better, so it was not adopted (`research/forecasting/RESULTS.md`).
- S&P 500 on Fed days: +0.29% on average in 2012-2015, +0.02% from 2016. A known pattern can fade (`research/macro_predictors/RESULTS.md`).
- So: events often change the **size** of moves, and rarely give a usable **direction**.

Existing code: `models/event_study.py`, `python/cqti/intelligence/events.py`, SEC filing dates in `python/cqti/fundamentals/edgar.py`.

## 2. Types and who pays

| Event | Possible reason for an edge | Main danger |
|---|---|---|
| Earnings drift | investors react slowly to surprises | strongest in small, costly stocks; needs consensus data CQTI lacks |
| Fed, CPI, jobs | reward for holding risk | few events; priced in before |
| Merger arbitrage | reward for deal-break risk | many small gains, rare large loss |
| Index changes | funds must trade | known early, crowded |
| Spin-offs, buybacks | neglected or forced sellers | small samples |
| Token unlocks, listings | forced supply or attention | dates revised; dead coins missing |
| Option expiry | hedging flows | the pin and sweep test in `research/implied/` is pre-registered; wait for it |

## 3. Timing decides everything

Use the minute of the announcement, in UTC. News after the close can be traded only the next session. A date without a time counts as after the close.

```python
import numpy as np
import pandas as pd

def first_tradable(announced, closes, lag_minutes=5):
    """Position of the first session close that comes after the news. announced and closes: UTC timestamps. -1: none yet."""
    t = pd.DatetimeIndex(announced) + pd.Timedelta(minutes=lag_minutes)
    i = np.asarray(pd.DatetimeIndex(closes).searchsorted(t, side="left"))
    return np.where(i < len(closes), i, -1)
```

This finds the first close at which a trade is possible. The first return you may count is the one **after** that close.

## 4. Abnormal return

Subtract what the market explains, with alpha and beta fitted **before** the event.

```python
def abnormal(ret, market, day, estimate=120, gap=10, pre=5, post=20):
    """Abnormal returns from day-pre to day+post, scaled by the estimation error. None when history is too short."""
    a, b = day - gap - estimate, day - gap
    if a < 0 or day + post >= len(ret) or day - pre < b:
        return None
    y, x = np.asarray(ret, dtype=float), np.asarray(market, dtype=float)
    if not (np.isfinite(y[a:day + post + 1]).all() and np.isfinite(x[a:day + post + 1]).all()):
        return None
    beta, alpha = np.polyfit(x[a:b], y[a:b], 1)
    sd = np.std(y[a:b] - alpha - beta * x[a:b], ddof=2)
    w = slice(day - pre, day + post + 1)
    ar = y[w] - alpha - beta * x[w]
    return pd.DataFrame({"ar": ar, "z": ar / sd}, index=range(-pre, post + 1))

def event_test(values, dates):
    """Mean effect and t value with one observation per date, because events on the same day share the same news."""
    m = pd.Series(np.asarray(values, dtype=float)).groupby(pd.Index(dates)).mean()
    if len(m) < 10:
        return {"mean": float(m.mean()), "t": np.nan, "dates": len(m)}
    return {"mean": float(m.mean()), "t": float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))), "dates": len(m)}
```

- If holding windows overlap across dates, build one calendar-time portfolio and use HAC errors instead.
- Compare with matched non-event days, not with zero.
- A drift *before* the event may be a leak in the dates, not foresight.

## 5. Surprises and deals

- **Surprise** = actual - expected, divided by its past standard deviation. Without a consensus recorded **before** the release there is no surprise figure. Never invent one. Kalshi odds in `research/implied/ledger.jsonl` are real recorded expectations, from 2026-12-23 on.
- **Merger spread:** the price implies a chance that the deal closes. It needs a guess of the price if it fails, so show a range.

```python
def deal_chance(price, offer, fail_price):
    """Chance of completion implied by the price, ignoring time value and the premium for risk."""
    return (price - fail_price) / (offer - fail_price)
```

## Checklist

- [ ] Announcement times checked at the source; revised dates kept as first known
- [ ] Event list complete, including failed deals and dead companies or coins
- [ ] Window, direction and pass rules written first; every event type counted as a variant
- [ ] One observation per date; at least 30 separate dates, otherwise "Too little data"
- [ ] Costs doubled on event days, when spreads widen
- [ ] No consensus or no exact time: NO TRADE
