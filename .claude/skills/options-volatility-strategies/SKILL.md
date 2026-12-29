---
name: options-volatility-strategies
description: CQTI skill for option strategies and volatility arbitrage. Use when asked about covered calls, protective puts, spreads, straddles, strangles, iron condors, calendars, break-evens, implied against realized volatility, delta hedging, selling premium, skew, term structure or the variance risk premium. Covers payoffs, choosing a structure, hedged profit, early exercise, tail risk and data limits. Research and simulation only; NO TRADE when quotes or history are missing.
---

# Options and Volatility Strategies

CFA areas: Derivatives, Alternative Investments. Status: guidance.
Related: `derivatives` §2-6 (pricing, parity, Greeks), `volatility-modelling` (forecasts), `quantitative-risk-management` (limits, stress).

## 1. What CQTI already found

- Selling S&P 500 variance: priced above what followed in 83% of months (18.4 against 14.7 on average), but one month lost 72 points. Sharpe 0.43, and 0.08 at double costs. **Not supported.**
- The same on Bitcoin and Ethereum: Sharpe -0.94, too little data (`research/premia/RESULTS.md`).
- Volatility itself can be forecast (12 of 14 tests, `research/alpha/RESULTS.md`). That helps with sizing. It is not proof of an option edge, because option prices already contain a forecast.
- **Data:** only Bitcoin and Ethereum snapshots since 2026-12-23. No option history for stocks. No option strategy can be backtested here yet, only simulated or approximated through variance.

## 2. Pick a structure from a view

A price view alone is not enough: every option trade is also a view on volatility.

| View | Structure | Most you lose | What hurts |
|---|---|---|---|
| Up, insured | stock + put | stock - strike + premium | paying for calm |
| Mildly up | covered call | nearly the whole stock | a crash; missing a rally |
| Up, limited cost | call spread | premium paid | being early |
| Large move, direction unknown | straddle or strangle | premium paid | calm; volatility falling after the event |
| Quiet market | iron condor | wing width - premium | one large move |
| Quiet now, active later | calendar | about the premium paid | a large move now |
| Short straddle, naked call | not allowed without a stated tail limit | **unlimited** | a jump |

Call and put prices are linked by parity, so a covered call has the same payoff as a short put plus cash. It is not a safe income product.

```python
import numpy as np
from scipy.stats import norm

def bs(kind, S, K, T, vol, r=0.0):
    """European option without dividends: price and delta."""
    d1 = (np.log(S / K) + (r + vol ** 2 / 2) * T) / (vol * np.sqrt(T))
    s = 1 if kind == "call" else -1
    return s * (S * norm.cdf(s * d1) - K * np.exp(-r * T) * norm.cdf(s * (d1 - vol * np.sqrt(T)))), s * norm.cdf(s * d1)

def profit_at_expiry(S, legs):
    """legs: (quantity, kind, strike, premium), kind call, put or stock (strike 0, premium = price paid). Quantity below 0: sold."""
    S = np.asarray(S, dtype=float)
    pay = {"call": lambda K: np.maximum(S - K, 0), "put": lambda K: np.maximum(K - S, 0), "stock": lambda K: S}
    return sum(q * (pay[kind](K) - premium) for q, kind, K, premium in legs)

def break_evens(legs, low, high, n=200001):
    """Prices where profit changes sign, on a grid."""
    S = np.linspace(low, high, n)
    p = profit_at_expiry(S, legs)
    i = np.flatnonzero((p[:-1] >= 0) != (p[1:] >= 0))
    return S[i] - p[i] * (S[i + 1] - S[i]) / (p[i + 1] - p[i])
```

Buy at the ask and sell at the bid, on every leg. Four legs mean four spreads.

## 3. Volatility arbitrage

**Trade:** sell an option when implied volatility is above your forecast of realized, hedge the price risk, and keep the difference (or the reverse).
Profit per step is about 0.5 x gamma x S² x (implied² - realized²) x dt for the seller. It depends on the path: a move near the strike close to expiry costs most.

```python
def hedged_short(path, K, T, implied, kind="call", cost=0.0):
    """Sell one option at `implied`, hedge at every step of `path` (first price = sale, last = expiry). Zero rates.
    Profit in money. Columns of a 2-D `path` are separate price histories."""
    path = np.asarray(path, dtype=float)
    n = len(path) - 1
    cash, held = bs(kind, path[0], K, T, implied)[0], 0.0
    for i in range(n):
        delta = bs(kind, path[i], K, T * (1 - i / n), implied)[1]
        cash -= (delta - held) * path[i] + cost * np.abs(delta - held) * path[i]
        held = delta
    owed = np.maximum(path[-1] - K, 0) if kind == "call" else np.maximum(K - path[-1], 0)
    return cash + held * path[-1] - cost * np.abs(held) * path[-1] - owed
```

- Compare implied volatility with a **forecast made at that time**, not with what happened later.
- The gap is mostly a **risk premium**, so "implied is higher" is normal and is not mispricing.
- Skew and term-structure trades swap one risk for another. Name the risk that remains.
- Event options: volatility falls right after the event. A straddle can lose even when direction and timing are right.

## 4. Tail risk

- Size by the loss in a stress move, not by margin or by past volatility. Grid: price -30% to +30% (wider for crypto), implied volatility x0.5 to x3, at once.
- One bad month can take back years of premium. Report the worst month and results without the best and worst months.
- US stock options can be exercised early, most often calls just before a dividend. Deribit's Bitcoin and Ethereum options are European.
- Naked short options stay outside any proposal while no risk limits exist. Without `config/risk_limits.yaml` the risk engine vetoes everything.

## Checklist

- [ ] Payoff, break-evens, largest loss and all four Greeks shown
- [ ] Bid and ask used; volume and open interest checked
- [ ] Forecast volatility made before the trade and compared with implied
- [ ] Stress grid and worst month reported
- [ ] Simulated prices labelled SYNTHETIC; no invented quotes or volatilities
- [ ] No option history or no tail limit: NO TRADE
