---
name: momentum-strategies
description: CQTI quantitative trading framework skill for momentum research. Use when designing, implementing or validating time-series momentum, cross-sectional momentum, relative-strength rankings, trend-following (moving-average, volatility-scaled), breakout trading and false breakouts, and momentum crash risk controls (volatility scaling, dynamic exposure, stop rules) across equities, futures, FX or crypto, in Python, R or Stata 18. Research and simulation only. Enforces skip-month and lag discipline, realistic turnover costs, no fabricated performance, and NO TRADE when signals are weak.
---

# Momentum Strategies — CQTI Quantitative Trading Framework

**Framework layer:** signal generation (`strategies/`).
**CFA foundations:** `equity-investments` (§8 risk and return, §9 strategies), `derivatives`
(§1 futures and rolls), `alternative-investments` (§4 managed futures, §5 commodities),
`quantitative-methods` (§3–4 inference, §13 metrics).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. State the hypothesis and mechanism: behavioural under-reaction/over-reaction, slow
   information diffusion, hedging pressure, or risk compensation. Momentum is documented in the
   literature across many asset classes — that is a reason to test, not a result.
2. Fix lookback, skip period, holding period, universe and rebalance schedule **before**
   out-of-sample testing; every alternative is a logged variant.
3. Compute signals with strictly trailing data; trade at the next available price.
4. Scale by volatility, apply costs, pass targets through the risk engine.
5. NO TRADE when signal magnitude is below a threshold, data are stale, or the risk engine vetoes.

### Hard rules (CLAUDE.md §2)

No invented returns, Sharpe ratios, crash statistics or "typical" parameter performance. Examples
are procedures only. No live order execution.

### Notation

| Symbol | Meaning |
|---|---|
| \(r_{i,t}\) | return of asset \(i\) in period \(t\) (log unless stated) |
| \(MOM^{(L,s)}_{i,t}=\sum_{k=s+1}^{L}r_{i,t-k+1}\) | lookback \(L\), skip \(s\) momentum |
| \(\hat\sigma_{i,t}\) | ex-ante volatility (EWMA or rolling) |
| \(\sigma^*\) | volatility target |
| \(H\) | holding period |

---

## 1. Time-Series Momentum (TSMOM)

**Concept.** Each asset is traded on its **own** past return: long if trailing return is positive,
short if negative. Positions are scaled to equal ex-ante risk.

**Formulas**
- Signal: \(s_{i,t}=\operatorname{sign}(MOM^{(L,s)}_{i,t})\) or continuous
  \(s_{i,t}=\operatorname{clip}\big(MOM_{i,t}/(\hat\sigma_{i,t}\sqrt L),-c,c\big)\).
- Position: \(w_{i,t}=s_{i,t}\frac{\sigma^*/\sqrt N}{\hat\sigma_{i,t}}\).
- Strategy return (decision at \(t\), earned \(t\to t+1\)):
  \(R_{t+1}=\sum_iw_{i,t}r^{ex}_{i,t+1}-\text{costs}_{t+1}\).
- Predictive regression test: \(\frac{r_{i,t+1}}{\hat\sigma_{i,t}}=\alpha+\beta_h\frac{r_{i,t-h}}{\hat\sigma_{i,t-h-1}}+\varepsilon\)
  pooled across assets, SEs clustered by time.

**Practical example (procedure).** Diversified futures universe (equity indices, bonds, FX,
commodities) with continuous contracts built per `derivatives` §1; monthly rebalance; 12-month
lookback; EWMA volatility with documented half-life; include roll and spread costs; evaluate
out-of-sample and in historical stress episodes.

**Python**
```python
import numpy as np, pandas as pd
def tsmom_weights(logret: pd.DataFrame, cfg) -> pd.DataFrame:
    L, s = cfg["lookback"], cfg["skip"]
    mom = logret.shift(s).rolling(L - s).sum()                  # strictly trailing
    vol = np.sqrt((logret**2).ewm(halflife=cfg["vol_halflife"]).mean() * cfg["ann"])
    sig = np.sign(mom).where(mom.abs() >= cfg["min_signal"], 0.0)   # weak signal -> 0 (NO TRADE)
    w = sig * (cfg["target_vol"] / np.sqrt(logret.shape[1])) / vol
    return w.clip(-cfg["max_w"], cfg["max_w"])
# returns earned on weights decided one period earlier:
# strat = (w.shift(1) * simple_ret).sum(axis=1) - costs
```

**R**
```r
mom <- apply(R, 2, function(x) stats::filter(x, rep(1, L), sides = 1))   # then lag by 1 period
w <- sign(mom) * (tv / sqrt(ncol(R))) / vol
```

**Stata 18**
```stata
xtset asset month
gen double mom12 = L1.r + L2.r + L3.r + L4.r + L5.r + L6.r + L7.r + L8.r + L9.r + L10.r + L11.r + L12.r
gen double y = r / L.vol
gen double x = L12.r / L13.vol
regress y x, vce(cluster month)
```

**Assumptions and limitations.** Futures-based implementation; continuous-contract construction
affects returns; volatility estimates lag sudden regime changes.

---

## 2. Cross-Sectional Momentum (CSMOM)

**Concept.** Rank assets on past returns relative to each other; long winners, short losers.
Equity version typically uses 12-month return skipping the most recent month (short-term
reversal).

**Formulas**
- Score: \(MOM^{(12,1)}_{i,t}\); cross-sectional rank \(u_{i,t}\in[0,1]\).
- Rank weights: \(w_{i,t}\propto u_{i,t}-\bar u_t\), scaled to unit gross.
- Decile spread: \(R^{WML}_{t+1}=R^{D10}_{t+1}-R^{D1}_{t+1}\).
- Residual (idiosyncratic) momentum: rank on cumulative residuals from a factor regression,
  scaled by residual volatility — reduces factor-driven crash exposure.
- Industry momentum: rank industries; within-industry momentum: rank stocks inside industries.

**Practical example (procedure).** Survivorship-free equity universe (or limitation disclosed),
monthly rebalance, value-weighted deciles with NYSE-style breakpoints where data allow; include
spread, impact and borrow costs; report long and short leg separately.

**Python**
```python
mom = np.log1p(ret_m).shift(1).rolling(11).sum()      # months t-11..t-1; skips most recent month t
rank = mom.rank(axis=1, pct=True)
w = rank.sub(rank.mean(axis=1), axis=0)
w = w.div(w.abs().sum(axis=1), axis=0)                 # unit gross, dollar neutral
```

**R**
```r
rk <- t(apply(mom, 1, function(x) rank(x, na.last = "keep") / sum(!is.na(x))))
```

**Stata 18**
```stata
xtset permno month
gen double mom = exp(L1.lr + L2.lr + L3.lr + L4.lr + L5.lr + L6.lr + L7.lr + L8.lr + L9.lr + L10.lr + L11.lr) - 1   // same window as Python
bysort month: egen n_ok = count(mom)
bysort month (mom): gen dec = ceil(10*_n/n_ok) if !missing(mom)     // built-in decile assignment
```

**Failure conditions.** Microcap dominance in equal-weighted sorts; illiquid losers on the short
side; delisting returns omitted.

---

## 3. Relative Strength

**Concept.** Relative strength (RS) compares an asset's performance with a benchmark or peer
group; used for sector/country rotation and as a filter.

**Formulas**
- Ratio line: \(RS_t=P_{i,t}/P_{b,t}\); RS momentum: \(\ln RS_t-\ln RS_{t-L}\).
- Risk-adjusted RS: \((MOM_i-MOM_b)/\hat\sigma_{i-b}\).
- Dual momentum (filter): hold top-RS assets only if their absolute (time-series) momentum is
  positive; else cash — an explicit NO TRADE state.

**Implementation.** Python vectorized ratios; R `apply`; Stata `gen` with lags. Note that
"relative strength" here is distinct from the RSI oscillator (`technical-analysis`).

**Failure conditions.** Benchmark choice drives results; concentrated sector bets; turnover in
noisy rankings — use rank buffers (hysteresis) to reduce churn.

---

## 4. Trend Following

**Concept.** Systematic rules that hold positions in the direction of established price trends.
Variants: moving-average crossovers, breakouts (Donchian channels), regression-slope trends,
multi-horizon blends. Trend following is often described as having option-like (convex) payoffs
in prolonged moves — a hypothesis to measure (e.g. via returns conditional on large market moves).

**Formulas**
- MA crossover: \(s_t=\operatorname{sign}(MA^{fast}_t-MA^{slow}_t)\); EMA \(E_t=\alpha P_t+(1-\alpha)E_{t-1}\), \(\alpha=2/(n+1)\).
- Breakout: long if \(P_t>\max(P_{t-n:t-1})\), exit if \(P_t<\min(P_{t-m:t-1})\), \(m<n\).
- Normalized trend: \(\frac{E^{fast}_t-E^{slow}_t}{\hat\sigma^{price}_t}\), squashed by \(\tanh\) or
  a capped linear response.
- Multi-horizon blend: average signals over horizons \(\{L_1,\dots,L_k\}\) fixed ex ante —
  reduces parameter-selection risk.
- Convexity check: regress strategy returns on market return and its square (Treynor–Mazuy).

**Python**
```python
def ewma_trend(px, fast, slow, vol_len):
    f, s_ = px.ewm(span=fast).mean(), px.ewm(span=slow).mean()
    vol_px = px.diff().rolling(vol_len).std()
    return np.tanh((f - s_) / vol_px)              # in [-1, 1]
def donchian(px, n_entry, n_exit):
    hi, lo = px.shift(1).rolling(n_entry).max(), px.shift(1).rolling(n_exit).min()
    pos = pd.Series(np.nan, index=px.index)
    pos[px > hi] = 1; pos[px < lo] = 0
    return pos.ffill().fillna(0)                   # long-only example; position acted on next bar
```

**R / Stata 18.** EMA via `stats::filter(..., method = "recursive")` (R) or `tssmooth exponential`
(Stata); Treynor–Mazuy via `lm` / `newey y mkt mkt2`.

**Failure conditions.** Range-bound markets (whipsaw); sharp reversals (V-shaped); parameter
choice tuned to past crises.

---

## 5. Momentum Crashes and Risk Controls

**Concept.** Cross-sectional equity momentum has historically experienced rare, severe losses,
typically in sharp market rebounds after bear markets when the short (loser) leg rallies — a
pattern documented in the literature that CQTI must measure in its own data. TSMOM suffers at
trend reversals.

**Controls (each is a variant to test)**
- **Constant volatility scaling:** \(w_t\propto\sigma^*/\hat\sigma^{strat}_t\).
- **Dynamic exposure:** scale by forecast mean/variance, \(w_t\propto\hat\mu_t/\hat\sigma^2_t\), with
  \(\hat\mu_t\) reduced in post-bear "panic" states (indicator from `market-regime-analysis`).
- **Residual momentum** (§2) to limit factor beta.
- **Beta hedging:** neutralize time-varying market beta of the long–short book (losers often carry
  high beta after bear markets).
- **Exposure caps and stop rules:** max drawdown triggers that move to reduced risk/NO TRADE —
  test for whipsaw cost.
- **Diversification across asset classes and horizons.**

**Formulas**
- Strategy beta: \(\beta^{WML}_t\) from rolling regression on market; hedge
  \(w^{mkt}_t=-\beta^{WML}_t\).
- Crash diagnostics: return skewness, worst \(k\) periods, conditional returns in market rebounds:
  \(E[R^{WML}\mid \text{bear}_{t-1}, R^m_t>0]\).

**Python**
```python
strat_vol = strat_ret.ewm(halflife=cfg["strat_vol_hl"]).std() * np.sqrt(cfg["ann"])
scale = (cfg["target_vol"] / strat_vol.shift(1)).clip(upper=cfg["max_leverage"])
```

**Stata 18**
```stata
regress wml mkt c.mkt#i.bear_lag, vce(robust)     // beta asymmetry after bear markets
```

---

## 6. Theoretical Model vs. Executable Trading Logic

| Layer | Theory | CQTI executable logic |
|---|---|---|
| Premise | Return autocorrelation / cross-serial predictability | Pre-registered signal definition with fixed \(L,s,H\) |
| Signal | Expected return ∝ past return | `strategies/momentum`: trailing returns → score → capped weights; weak score ⇒ 0 |
| Sizing | Mean–variance optimal \(\mu/\sigma^2\) | Volatility-targeted weights; leverage cap from mandate |
| Timing | Continuous | Close-to-next-open or next-close execution; rebalance calendar in config |
| Control | — | Risk engine: gross/net, concentration, liquidity, drawdown triggers; can RESIZE/VETO |
| Output | — | Target weights only; simulated execution; never live orders |

---

## 7. Validation and Reproducibility

- Look-ahead test: changing \(r_{t+1}\) must not change \(w_t\).
- Lag audit: unit test that momentum at \(t\) equals the hand-computed sum over the specified window.
- Robustness grid (logged variants): lookbacks, skip, holding period, vol estimator, rebalance day
  (avoid rebalance-timing luck — stagger portfolios), universe subsets, 2× costs.
- Statistics: HAC t-stats, bootstrap CIs on Sharpe, deflated Sharpe given trial count, crash
  diagnostics, performance by regime.
- Capacity: turnover × impact model at assumed AUM.
- Manifest: universe snapshot, contract roll rules, parameters, seed (if any), versions.

## 8. Integration with Other CQTI Skills

`market-regime-analysis` (crash-state conditioning) · `volatility-modelling` (ex-ante vol) ·
`factor-investing` (momentum as a factor; residual momentum) · `technical-analysis` (MA/breakout
definitions) · `quantitative-backtesting` (walk-forward, costs) · `portfolio-optimization`
(combining with other signals) · `quantitative-risk-management` (crash stress tests, limits).

## 9. Tool Availability (checked 2026-12-26)

Python: pandas, numpy, statsmodels, vectorbt (vectorized prototyping only — final results via
CQTI's tested engine). R 4.4.2 (165 packages; inventory in `docs/SETUP.md`). Stata 18 not located. Stored: Binance perpetual
futures with coins that later died (`data/raw/premia`, tested in `research/premia/RESULTS.md`). No other futures chains and
no survivorship-free equity prices (`research/survivorship/README.md` measures that bias).

## 10. Checklist

- [ ] Mechanism and parameters pre-registered; variants logged
- [ ] Skip period and trailing windows verified; next-bar execution
- [ ] Volatility scaling uses lagged estimates
- [ ] Costs, borrow, rolls included; long and short legs reported
- [ ] Crash diagnostics and regime-conditional results reported
- [ ] Weak signal / stale data ⇒ zero position (NO TRADE)

## 11. Breakout Trading

**Idea.** A close beyond the old range shows new demand, and stops and trend followers add to it. **Who pays:** those who sell into the move too early.
**Main danger:** false breakouts. Many small losses, few large gains, so the median trade is usually a loss.

- Level: highest high of the last n bars, **not counting today**. Use a close beyond it, not a touch.
- Margin: ask for a move of a fraction of average true range, to skip noise.
- Filters (each one is another variant): narrow range before, higher volume, direction of the longer trend.
- Exit: opposite extreme over a shorter window, or a trailing stop in volatility units.

```python
import numpy as np
import pandas as pd

def breakout_position(high, low, close, enter=55, leave=20, margin=0.0):
    """Long 1 or flat 0, decided at the close; trade at the next bar. margin: share of average true range beyond the level."""
    before = close.shift(1)
    atr = pd.concat([high - low, (high - before).abs(), (low - before).abs()], axis=1).max(axis=1).rolling(20).mean()
    up = close > high.shift(1).rolling(enter).max() + margin * atr.shift(1)
    out = close < low.shift(1).rolling(leave).min()
    pos = pd.Series(np.nan, index=close.index)
    pos[up], pos[out] = 1.0, 0.0
    return pos.ffill().fillna(0.0)

def false_breakout_rate(high, close, enter=55, within=5):
    """Share of fresh breakouts whose close falls back below the broken level within some bars. Evaluation only, it looks ahead."""
    level = high.shift(1).rolling(enter).max()
    new = (close > level) & ~(close > level).shift(1, fill_value=False)
    rows = [i for i in np.flatnonzero(new) if i + within < len(close)]
    back = [bool((close.iloc[i + 1:i + 1 + within] < level.iloc[i]).any()) for i in rows]
    return (float(np.mean(back)) if back else float("nan")), len(back)
```

Compare with random entries that have the same holding time. If those do as well, the profit came from the market, not from the breakout.

## 12. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

| Test | Sharpe | Holding | Verdict |
|---|---|---|---|
| Time-series momentum, BTC, out of sample | 0.48 (0.45 at 2x costs) | 0.42 | passed a screen, BACKTESTED, **not validated** |
| Cross-sectional momentum, 8 ETFs, out of sample | 0.96 (0.94) | 0.87 | passed a screen, BACKTESTED, **not validated**; beta 1.2 |
| Time-series momentum, 8 ETFs | 0.81 (0.80) | 0.87 | REJECTED |
| Trend following, 8 ETFs / BTC | 0.74 / 0.43 | 0.87 / 0.42 | REJECTED |
| Breakout, funds from 2008 | 0.59 | 0.55 | no evidence: gap at double costs 0.00 (-0.40 to +0.43) |
| Coin momentum | 0.83 (0.69) | - | not supported: fails the deflated Sharpe and false discovery checks; deepest fall 56% |

Pattern: trend rules lowered the deepest fall, mostly because they held cash. They did not clearly raise the Sharpe ratio.
Sources: `docs/PROJECT_STATUS.md`, `research/strategy_lab/RESULTS.md`, `research/premia/RESULTS.md`. Code: `strategies/momentum.py`, `strategies/trend.py`, `models/strategy_lab.py`.
