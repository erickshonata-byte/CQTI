---
name: technical-analysis
description: CQTI quantitative trading framework skill for technical analysis as testable, rule-based features. Use when defining or testing market structure (swing highs/lows, higher-highs/lower-lows), trend analysis, moving averages and EMAs, RSI and stochastic oscillators, volume analysis (OBV, VWAP, volume z-scores), support and resistance, price-action patterns, and multi-timeframe analysis — in Python, R or Stata 18. Converts chart concepts into unambiguous, look-ahead-free code; treats every indicator as a hypothesis requiring statistical and economic validation. Research and simulation only; no fabricated results; NO TRADE when evidence is insufficient.
---

# Technical Analysis — CQTI Quantitative Trading Framework

**Framework layer:** feature engineering (`models/`) and signal rules (`strategies/`).
**CFA foundations:** `quantitative-methods` (§4 hypothesis testing, §9 autocorrelation),
`equity-investments` (§1 market structure and microstructure), `ethics-professional-standards`
(§5 research objectivity — technical rules are prone to data mining).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

CQTI treats technical analysis (TA) as a **library of candidate features**, not as established
predictive truth. Evidence on TA profitability is mixed and highly sensitive to data-snooping;
rules must survive the same validation as any quantitative signal.

1. Translate each visual concept into an exact algorithm (no discretionary interpretation).
2. Confirm every computation uses only bars closed at or before decision time.
3. State the hypothesis (e.g. "RSI below threshold predicts positive next-5-day returns in
   uptrends") and register thresholds before OOS testing.
4. Test predictive value (IC, conditional returns) and trading value (net of costs) with
   multiple-testing control.
5. Signals become target weights only via strategies, the risk engine and simulated execution;
   inconclusive evidence ⇒ NO TRADE.

### Hard rules (CLAUDE.md §2)

No invented indicator win rates or performance. No pattern "works" until CQTI code shows it
out-of-sample net of costs. No live orders. Examples are procedures only.

### Notation

| Symbol | Meaning |
|---|---|
| \(O_t,H_t,L_t,C_t,V_t\) | open, high, low, close, volume of bar \(t\) |
| \(SMA_n, EMA_n\) | simple / exponential moving average of length \(n\) |
| \(ATR_n\) | average true range |
| \(TF\) | timeframe (e.g. 1h, 1d, 1w) |

**Timing convention.** An indicator value labelled \(t\) uses bar \(t\)'s final values; it can be acted
on no earlier than the open of bar \(t+1\) (or a later realistic time).

---

## 1. Market Structure

**Concept.** Market structure describes the sequence of swing highs and lows. Uptrend: higher
highs (HH) and higher lows (HL); downtrend: lower highs (LH) and lower lows (LL); range:
overlapping swings. A "break of structure" occurs when price crosses the most recent confirmed
swing level.

**Algorithmic definition (fractal swings)**
A swing high at bar \(j\) is confirmed when \(H_j=\max(H_{j-k},\dots,H_{j+k})\). **Confirmation
requires \(k\) future bars** — the swing is known only at \(j+k\). Code must timestamp each swing at
its confirmation bar, not at \(j\). This is the single most common look-ahead error in TA backtests.

**Python**
```python
def confirmed_swings(high: pd.Series, low: pd.Series, k: int) -> pd.DataFrame:
    w = 2 * k + 1
    is_sh = high.eq(high.rolling(w, center=True).max())
    is_sl = low.eq(low.rolling(w, center=True).min())
    # center=True looks ahead; shift by k so each swing appears only when confirmed
    sh = high.where(is_sh).shift(k); sl = low.where(is_sl).shift(k)
    return pd.DataFrame({"swing_high": sh, "swing_low": sl})   # values available at confirmation bar
def structure_state(sw: pd.DataFrame) -> pd.Series:
    last_hi = sw.swing_high.ffill(); prev_hi = sw.swing_high.dropna().shift(1).reindex(sw.index).ffill()
    last_lo = sw.swing_low.ffill();  prev_lo = sw.swing_low.dropna().shift(1).reindex(sw.index).ffill()
    up = (last_hi > prev_hi) & (last_lo > prev_lo); dn = (last_hi < prev_hi) & (last_lo < prev_lo)
    return pd.Series(np.select([up, dn], [1, -1], 0), index=sw.index)
```
Unit test: appending future bars must not change any earlier structure value.

**R / Stata 18.** Same logic with explicit loops; Stata via `tsset` and `max()` over explicit lags
(`L1.high`…`Lk.high`) on the **confirmation** bar.

**Failure conditions.** Unconfirmed swings; \(k\) tuned to past charts; ambiguous equal highs.

---

## 2. Trend Analysis

**Measures**
- Price relative to MA: \(C_t>SMA_n\).
- MA slope: \(\frac{SMA_n(t)-SMA_n(t-m)}{m\cdot ATR_n}\) (volatility-normalized).
- Linear-regression slope over \(n\) bars of \(\ln C\) with its t-stat (serial correlation ⇒ use as a
  descriptor, not an inference test).
- ADX (directional movement): \(+DM=\max(H_t-H_{t-1},0)\) if larger than \(-DM\), etc.;
  \(DX=100\frac{|+DI-(-DI)|}{+DI+(-DI)}\), \(ADX=\) Wilder-smoothed DX. Measures trend strength,
  not direction.
- Time-series momentum sign (`momentum-strategies` §1).

**Python**
```python
def wilder(x, n): return x.ewm(alpha=1/n, adjust=False).mean()
def atr(h, l, c, n):
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return wilder(tr, n)
```

---

## 3. EMA and Moving Averages

**Formulas**
- \(SMA_n(t)=\frac1n\sum_{j=0}^{n-1}C_{t-j}\).
- \(EMA_n(t)=\alpha C_t+(1-\alpha)EMA_n(t-1)\), \(\alpha=2/(n+1)\); Wilder smoothing \(\alpha=1/n\).
- Lag of SMA ≈ \((n-1)/2\) bars; EMA effective lag ≈ \((1-\alpha)/\alpha\).
- Crossover signal \(\operatorname{sign}(EMA_f-EMA_s)\); MACD \(=EMA_{12}-EMA_{26}\), signal line
  \(=EMA_9(MACD)\), histogram = difference (parameters conventional, not optimal).
- Initialization: EMA depends on the seed; discard a warm-up of several multiples of \(n\).

**Python / R / Stata 18**
```python
ema = c.ewm(span=n, adjust=False, min_periods=n).mean()
```
```r
ema <- stats::filter(alpha * c, 1 - alpha, method = "recursive", init = c[1])
```
```stata
tssmooth exponential ema = c, parms(`=2/(n+1)')
tssmooth ma sma = c, window(`=n-1' 1 0)
```
Note Stata `tssmooth ma` with `window(a 1 0)` includes the current value; no future values.

**Failure conditions.** Crossovers whipsaw in ranges; optimizing \((f,s)\) on history.

---

## 4. RSI and Stochastic Indicators

**RSI (Wilder)**
\(U_t=\max(C_t-C_{t-1},0)\), \(D_t=\max(C_{t-1}-C_t,0)\);
\(RS=\frac{\text{Wilder}_n(U)}{\text{Wilder}_n(D)}\); \(RSI=100-\frac{100}{1+RS}\).

**Stochastic oscillator**
\(\%K_t=100\frac{C_t-\min(L_{t-n+1:t})}{\max(H_{t-n+1:t})-\min(L_{t-n+1:t})}\); \(\%D=SMA_3(\%K)\).

**Williams %R**, CCI and similar oscillators are bounded or normalized transforms of recent
range or deviation — strongly collinear with each other and with short-horizon returns. Test
them jointly, not as independent discoveries.

**Python**
```python
def rsi(c, n=14):
    d = c.diff(); up, dn = d.clip(lower=0), (-d).clip(lower=0)
    rs = wilder(up, n) / wilder(dn, n)
    return 100 - 100 / (1 + rs)
def stoch_k(h, l, c, n=14):
    lo, hi = l.rolling(n).min(), h.rolling(n).max()
    return 100 * (c - lo) / (hi - lo).where(hi > lo)
```

**R / Stata 18.** Same arithmetic; Stata uses `tssmooth exponential` with \(\alpha=1/n\) for Wilder
smoothing (verify initialization matches Python in a reconciliation test).

**Typical hypotheses.** Oscillator extremes as short-horizon mean-reversion signals
(`mean-reversion`), possibly conditioned on the longer trend. Thresholds (e.g. 30/70) are
conventions, not evidence.

---

## 5. Volume Analysis

**Measures**
- Volume z-score \(\frac{V_t-\bar V_{t-n:t-1}}{s_V}\) (log volume preferred).
- On-balance volume \(OBV_t=OBV_{t-1}+\operatorname{sign}(C_t-C_{t-1})V_t\).
- VWAP (intraday) \(=\sum p_jv_j/\sum v_j\) from session start; deviation from VWAP.
- Accumulation/distribution \(\frac{(C-L)-(H-C)}{H-L}V\).
- Dollar volume, turnover, Amihud illiquidity (`equity-investments` §1).
- Volume–return interaction: price moves on high relative volume vs low volume.

**Data cautions.** Consolidated vs primary-exchange volume differ; crypto venue volume may be
inflated (`ethics-professional-standards` §3); volume around index rebalances and option expiries
is mechanical; split-adjust volume when prices are split-adjusted.

**Python**
```python
lv = np.log(v.replace(0, np.nan))
vol_z = (lv - lv.shift(1).rolling(n).mean()) / lv.shift(1).rolling(n).std()
obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
```

---

## 6. Support and Resistance

**Algorithmic definitions (choose one, fix ex ante)**
- Confirmed swing levels (§1) still unbroken.
- Rolling extremes: \(R_t=\max(H_{t-n:t-1})\), \(S_t=\min(L_{t-n:t-1})\) (Donchian).
- Price-density clusters: histogram/KDE of past closes or volume-at-price over a trailing window;
  levels = local maxima of density.
- Round-number levels (psychological levels) for hypothesis tests.

**Testable hypotheses.** Probability of reversal vs breakout when price approaches a level; returns
after confirmed breaks; compare with matched random levels (placebo) to see whether "levels" differ
from arbitrary prices.

**Python (placebo comparison skeleton)**
```python
def touch_outcomes(c, levels, tol, horizon):
    """Forward returns after price comes within tol of a level known at that time."""
    near = (c.sub(levels).abs() / c) < tol
    fwd = c.shift(-horizon) / c - 1          # forward return used ONLY as the evaluation label
    return fwd[near]
```
Compare with outcomes at random placebo levels drawn from the same price range (seeded).

**Failure conditions.** Levels drawn by eye after the fact; tolerance and window chosen to fit;
ignoring that many levels exist at any time (multiple comparisons).

---

## 7. Price Action

**Concept.** Bar/candle patterns (inside bars, outside/engulfing bars, pin bars/long wicks, gaps,
range expansion) and breakout/failure sequences. Each must be an exact boolean on OHLC values.

**Formal examples**
- Inside bar: \(H_t<H_{t-1}\) and \(L_t>L_{t-1}\).
- Bullish engulfing: \(C_{t-1}<O_{t-1}\), \(C_t>O_t\), \(O_t\le C_{t-1}\), \(C_t\ge O_{t-1}\).
- Long lower wick: \(\frac{\min(O_t,C_t)-L_t}{H_t-L_t}\ge\phi\) with \(H_t>L_t\).
- Gap: \(O_t/C_{t-1}-1\) beyond \(\pm g\cdot ATR/C\).
- Range expansion: \((H_t-L_t)/ATR_n(t-1)\ge\rho\).

**Evaluation.** Event study of forward returns after each pattern vs unconditional returns and vs
volatility-matched random bars; count all patterns tested (multiple testing); require net-of-cost
edge after realistic entry (next bar open, not the pattern bar's close if the pattern needs that
close to exist).

**Stata 18**
```stata
tsset date
gen byte inside = high < L.high & low > L.low
gen double fwd5 = F5.c/c - 1          // label only — never used as a feature
ttest fwd5, by(inside)
newey fwd5 inside, lag(5)             // overlapping horizons -> HAC
```

**Failure conditions.** Patterns defined with tolerance knobs tuned to history; ignoring
overlapping forward windows; survivorship in pattern universes.

---

## 8. Multi-Timeframe Analysis

**Concept.** Combine a higher timeframe (HTF) context (e.g. weekly trend) with lower timeframe
(LTF) entries (e.g. daily oscillator). The main technical risk is **HTF look-ahead**: using a
weekly bar that has not closed yet.

**Rules**
- Resample with explicit bar labelling and closing conventions; an HTF bar is available only after
  its final LTF bar closes.
- Join HTF features to LTF bars via as-of joins on the HTF **close timestamp**, then shift so the
  current incomplete HTF bar is never used.
- Session/time-zone handling: define daily bars by exchange session; crypto in UTC with stated
  daily cut.

**Python**
```python
w = daily.resample("W-FRI", label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"})
w["htf_trend"] = np.sign(w.close - w.close.ewm(span=cfg["htf_span"], adjust=False).mean())
w["available_at"] = w.index                       # weekly bar known after Friday close
feat = pd.merge_asof(daily.reset_index(), w[["htf_trend", "available_at"]].reset_index(drop=True),
                     left_on="date", right_on="available_at", direction="backward",
                     allow_exact_matches=True)    # Friday's daily bar sees the week it closes
# then act on features at the NEXT daily bar
```
Unit test: changing the last unclosed week's data must not change daily features before that
week's close.

**R / Stata 18.** R: aggregate by week id from base `format(date, "%G-%V")`; join on week-close date.
Stata: `gen wk = wofd(date)`; `collapse` to weekly; `merge` back on the **previous completed** week.

---

## 9. Theoretical Model vs. Executable Trading Logic

| Layer | TA concept | CQTI executable logic |
|---|---|---|
| Feature | Visual pattern / indicator | Deterministic function of past OHLCV with confirmation timestamps |
| Hypothesis | "Signals reversal/continuation" | Pre-registered rule + IC/event-study test with placebo |
| Signal | Discretionary entry | Rule → score → target weight; weak or conflicting signals ⇒ 0 |
| Execution | Price at the pattern | Next-bar open/VWAP with spread and slippage |
| Control | Stop below swing | Stops defined in config; risk engine overrides |

---

## 10. Validation and Reproducibility

- Reconciliation tests: indicator values vs independent implementation (Python vs R) on `SYNTHETIC`
  OHLCV with known answers (e.g. RSI of strictly rising series = 100).
- Look-ahead tests for swings, multi-timeframe joins, and rolling windows (append-future-bars test).
- Multiple testing: count every indicator × parameter × threshold; White's Reality Check / SPA or
  deflated Sharpe on the selected rule.
- Placebo/random-entry benchmarks with matched holding periods and costs.
- Robustness across assets, timeframes, sub-periods; 2× costs.
- Manifest: indicator definitions/versions, parameters, bar construction rules, time zones.

## 11. Integration with Other CQTI Skills

`momentum-strategies` (MA/breakout trend rules) · `mean-reversion` (oscillators, Bollinger) ·
`market-regime-analysis` (trend/structure as regime inputs) · `volatility-modelling` (ATR, ranges) ·
`quantitative-backtesting` (bar timing, intraday costs) · `quantitative-risk-management` (stop and
gap risk) · `ethics-professional-standards` (data-snooping controls).

## 12. Tool Availability (checked 2026-12-04)

Python: pandas, numpy, vectorbt (for quick prototyping; final results from CQTI's tested engine).
`TA-Lib`, `pandas-ta` not installed (approval required) — CQTI implements indicators itself with
tests. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); `TTR`, `quantmod` not installed (need approval). Stata 18 not located.

## 13. Checklist

- [ ] Every concept expressed as exact, deterministic code
- [ ] Swing/pattern confirmation timestamps respected; HTF bars only after close
- [ ] Next-bar execution; costs and slippage included
- [ ] Placebo and random-entry comparisons run
- [ ] All indicator/parameter variants counted; data-snooping adjustment applied
- [ ] Inconclusive or conflicting signals ⇒ NO TRADE
