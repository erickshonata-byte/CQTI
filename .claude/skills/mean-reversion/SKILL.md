---
name: mean-reversion
description: CQTI quantitative trading framework skill for mean-reversion research. Use when testing or implementing statistical mean reversion in prices, spreads or indicators — z-score signals, Bollinger Bands, Ornstein–Uhlenbeck (OU) process estimation, half-life estimation, variance-ratio and unit-root evidence, and entry/exit/stop/time-stop rules — in Python, R or Stata 18. Research and simulation only. Enforces stationarity evidence before trading, trailing-window statistics, realistic costs for high-turnover signals, no fabricated results, and NO TRADE when reversion evidence is weak.
---

# Mean Reversion — CQTI Quantitative Trading Framework

**Framework layer:** signal generation (`strategies/`), model estimation (`models/`).
**CFA foundations:** `quantitative-methods` (§7 time series, §8 unit roots, §9 autocorrelation),
`derivatives` (§1 basis), `equity-investments` (§1 microstructure costs).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. State what is expected to revert and why (liquidity provision, overreaction, temporary
   order-flow imbalance, economic linkage). Prices of single assets are usually close to random
   walks; reversion is more plausible in spreads, residuals, valuations or very short horizons.
2. Test for reversion **on training data** (unit root, variance ratio, OU fit).
3. Define entry, exit, stop and time-stop rules in config before OOS testing.
4. Backtest with realistic costs (mean reversion is usually high turnover and cost-sensitive).
5. NO TRADE when stationarity evidence fails, the half-life is too long for the holding budget,
   or the risk engine vetoes.

### Hard rules (CLAUDE.md §2)

No invented half-lives, hit rates or returns. Statistics in trading must use trailing windows.
Examples are procedures only. No live orders.

### Notation

| Symbol | Meaning |
|---|---|
| \(x_t\) | series assumed to revert (price, log price, spread, residual) |
| \(\mu_t,\sigma_t\) | trailing mean and st. dev. over window \(n\) |
| \(z_t=(x_t-\mu_t)/\sigma_t\) | z-score |
| \(\kappa,\theta,\sigma\) | OU speed, long-run mean, diffusion |
| \(HL\) | half-life |

---

## 1. Statistical Mean Reversion

**Concept.** A mean-reverting series has a tendency to return to a (possibly time-varying)
equilibrium; deviations are temporary. Evidence: stationarity (reject unit root), negative
autocorrelation of changes, variance ratio below one, significant OU speed.

**Tests (see `quantitative-methods` §8–9)**
- ADF: \(\Delta x_t=\alpha+\gamma x_{t-1}+\sum\phi_j\Delta x_{t-j}+\varepsilon_t\), reversion ⇒ \(\gamma<0\) significant (DF critical values).
- KPSS (null = stationary) as a complement.
- Variance ratio \(VR(q)=\frac{\operatorname{Var}(x_t-x_{t-q})}{q\operatorname{Var}(x_t-x_{t-1})}<1\); Lo–MacKinlay heteroskedasticity-robust z-statistic.
- Hurst exponent \(H<0.5\) (estimator-dependent and noisy; corroborating only).
- Short-horizon reversal (cross-sectional): \(\operatorname{corr}(r_{i,t},r_{i,t+1})<0\) across assets.

**Python**
```python
from statsmodels.tsa.stattools import adfuller, kpss
def vr_stat(x, q):
    d1 = np.diff(x); dq = x[q:] - x[:-q]
    return np.var(dq, ddof=1) / (q * np.var(d1, ddof=1))
adf_p = adfuller(x_train, regression="c", autolag="AIC")[1]
kpss_p = kpss(x_train, regression="c", nlags="auto")[1]
```

**R**
```r
PP.test(x_train)                                     # ADF/KPSS need 'tseries'/'urca' (approval)
vr <- function(x, q) var(diff(x, lag = q)) / (q * var(diff(x)))
```

**Stata 18**
```stata
tsset t
dfuller x if train, lags(`k')
pperron x if train
```

**Failure conditions.** Structural breaks (the mean shifts — "reversion" to an old level loses
money); trending series misclassified; microstructure noise (bid–ask bounce) creating spurious
reversal that is not tradable after spreads.

---

## 2. Z-Scores

**Formulas**
- Rolling: \(z_t=\frac{x_t-\bar x_{t-n+1:t}}{s_{t-n+1:t}}\); EWMA variant with half-life \(h\).
- Robust: \(z^{rob}_t=\frac{x_t-\operatorname{median}}{1.4826\cdot MAD}\).
- Residual z-score from a model: \(z_t=\hat\varepsilon_t/\hat\sigma_\varepsilon\) (e.g. cointegration
  residual, factor residual).
- Under OU stationarity, \(x\sim N(\theta,\sigma^2/(2\kappa))\) ⇒ model-based
  \(z_t=(x_t-\theta)\sqrt{2\kappa}/\sigma\).

**Python**
```python
def rolling_z(x: pd.Series, n: int, min_periods=None) -> pd.Series:
    m = x.rolling(n, min_periods=min_periods or n).mean()
    s = x.rolling(n, min_periods=min_periods or n).std(ddof=1)
    return (x - m) / s.where(s > 0)
```
Including \(x_t\) in its own window is acceptable (known at \(t\)); acting on \(z_t\) occurs at \(t+1\).

**R / Stata 18**
```r
m <- stats::filter(x, rep(1/n, n), sides = 1)                       # trailing mean (base R)
s <- sapply(seq_along(x), function(t) if (t < n) NA else sd(x[(t-n+1):t]))
z <- (x - m) / s
```
```stata
tsset t
rangestat (mean) m=x (sd) s=x, interval(t -`=n-1' 0)   // user-written (approval); alternative: tssmooth ma for mean
gen double z = (x - m)/s
```

**Failure conditions.** Window length chosen to maximize backtest; z-scores on trending series
grow without bound; volatility spikes shrink z (denominator) and delay signals.

---

## 3. Bollinger Bands

**Concept.** Bands at \(\mu_t\pm k\sigma_t\) around a moving average. As a mean-reversion rule:
fade moves outside the bands; as a breakout rule (opposite logic): follow them. Which works, if
either, is empirical and regime-dependent.

**Formulas**
- Middle \(MB_t=SMA_n(P)\); bands \(MB_t\pm k\,s_n(P)\) (population vs sample st. dev. — state it).
- %B \(=\frac{P_t-LB_t}{UB_t-LB_t}\) (equivalently a rescaled z-score: \(\%B=\tfrac12+z_t/(2k)\)).
- Bandwidth \(=(UB-LB)/MB\) (volatility-regime proxy; "squeeze").

**Python**
```python
mb = px.rolling(n).mean(); sd = px.rolling(n).std(ddof=0)
ub, lb = mb + k * sd, mb - k * sd
pct_b = (px - lb) / (ub - lb)
```

**R / Stata 18.** Same arithmetic (`stats::filter`; `tssmooth ma` + rolling sd).

**Failure conditions.** Bands on price levels assume local stationarity that trending assets
lack; strong trends "walk the band" producing repeated losses for faders.

---

## 4. Ornstein–Uhlenbeck Processes

**Model.** \(dx_t=\kappa(\theta-x_t)dt+\sigma dW_t\), \(\kappa>0\).
- Exact discretization with step \(\Delta\): \(x_{t+\Delta}=\theta(1-e^{-\kappa\Delta})+e^{-\kappa\Delta}x_t+\eta_t\),
  \(\eta_t\sim N\!\left(0,\frac{\sigma^2}{2\kappa}(1-e^{-2\kappa\Delta})\right)\).
- Equivalent AR(1): \(x_{t+1}=a+bx_t+\eta_t\) ⇒ \(\kappa=-\ln b/\Delta\),
  \(\theta=a/(1-b)\), \(\sigma=\operatorname{sd}(\eta)\sqrt{\frac{-2\ln b}{\Delta(1-b^2)}}\).
- Stationary variance \(\sigma^2/(2\kappa)\); conditional mean \(E[x_{t+h}\mid x_t]=\theta+(x_t-\theta)e^{-\kappa h}\).
- Optimal-stopping / band-optimization frameworks exist (e.g. maximizing expected return per unit
  time net of costs) — implement and test; do not assume optimal thresholds.

**Python**
```python
import statsmodels.api as sm
def fit_ou(x, dt):
    X = sm.add_constant(x[:-1]); m = sm.OLS(x[1:], X).fit()
    a, b = m.params
    if not (0 < b < 1): return None                  # no mean reversion: NO TRADE
    kappa = -np.log(b) / dt; theta = a / (1 - b)
    sigma = np.std(m.resid, ddof=2) * np.sqrt(-2 * np.log(b) / (dt * (1 - b**2)))
    return {"kappa": kappa, "theta": theta, "sigma": sigma, "b_se": m.bse[1]}
```

**R**
```r
m <- lm(x[-1] ~ x[-length(x)]); b <- coef(m)[2]; kappa <- -log(b)/dt
```

**Stata 18**
```stata
tsset t
regress x L.x if train
scalar b = _b[L.x]
scalar kappa = -ln(b)/`dt'
scalar theta = _b[_cons]/(1 - b)
```

**Assumptions and limitations.** Constant parameters; Gaussian innovations; the OLS estimate of
\(b\) is biased downward in small samples (overstating reversion speed) — consider bias
correction or bootstrap CIs.

---

## 5. Half-Life Estimation

**Formula.** \(HL=\frac{\ln 2}{\kappa}=-\frac{\ln 2}{\ln b}\Delta\) (time for the expected deviation
to halve).

**Uncertainty.** Delta method: \(SE(HL)\approx\frac{\ln 2}{b(\ln b)^2}SE(b)\Delta\); prefer
bootstrap CIs (block bootstrap of residuals, refit). When the CI includes \(b=1\), the half-life
is unbounded — treat as no evidence of reversion.

**Uses.** Lookback window ≈ a small multiple of HL; time stop ≈ a multiple of HL (fixed ex ante);
reject candidates whose HL exceeds the holding-period budget or is shorter than what costs allow.

**Python**
```python
def half_life(b, dt=1.0): return -np.log(2) / np.log(b) * dt if 0 < b < 1 else np.inf
```

**Failure conditions.** HL drifting over time (re-estimate on rolling windows and report
stability); spurious short HLs from bid–ask bounce.

---

## 6. Entry and Exit Conditions

**Rule template (all thresholds in config, fixed before OOS)**
- Entry short when \(z_t\ge z_{in}\); entry long when \(z_t\le -z_{in}\).
- Exit when \(|z_t|\le z_{out}\) (\(z_{out}<z_{in}\), hysteresis prevents churn).
- Stop loss when \(|z_t|\ge z_{stop}\) (possible regime break) — then cool-down period.
- Time stop after \(c\times HL\) periods.
- Filters: stationarity re-test passes on trailing window; volatility regime not "high"
  (`market-regime-analysis`); liquidity adequate; no scheduled event (earnings) inside holding window
  if the hypothesis excludes event risk.
- Sizing: \(w\propto -z_t\) capped, or fixed risk units; scale by inverse spread volatility.
- Expected gain must exceed round-trip cost: \(E[\Delta x]\approx(z_t-z_{out})\sigma_t>c_{rt}\cdot k\).

**Python (state machine, signal at t applied at t+1)**
```python
def mr_positions(z, z_in, z_out, z_stop, max_hold):
    pos, held, out = 0, 0, []
    for zt in z:
        if np.isnan(zt): pos, held = 0, 0                 # missing data -> flat
        elif pos == 0:
            pos = -1 if zt >= z_in else (1 if zt <= -z_in else 0); held = 0
        else:
            held += 1
            if abs(zt) <= z_out or abs(zt) >= z_stop or held >= max_hold: pos, held = 0, 0
        out.append(pos)
    return pd.Series(out, index=z.index).shift(1).fillna(0)   # act next bar
```

**Failure conditions.** Averaging down into a broken relationship; stops placed inside normal
noise; ignoring that entry/exit at extreme z coincides with wide spreads.

---

## 7. Theoretical Model vs. Executable Trading Logic

| Layer | Theory | CQTI executable logic |
|---|---|---|
| Process | OU / AR(1) with constant \(\theta,\kappa\) | Rolling re-estimation with fixed schedule; parameter stability monitored |
| Evidence | Stationarity | Training-window tests; failed test ⇒ instrument ineligible (NO TRADE) |
| Signal | Expected reversion \(\propto x_t-\theta\) | z-score state machine with hysteresis, stops, time stops |
| Costs | Frictionless | Round-trip cost hurdle; spread and impact from cost model |
| Control | — | Risk engine: gross, concentration, stop-loss limits; veto authority |

---

## 8. Validation and Reproducibility

- Known-answer: simulate OU with known \(\kappa,\theta,\sigma\) (seeded, `SYNTHETIC`); assert recovery
  within tolerance; half-life recovered.
- Placebo: apply rules to simulated random walks — should not profit after costs.
- Look-ahead test on z-scores and state machine.
- Sensitivity grid (logged): window, \(z_{in}/z_{out}/z_{stop}\), time stop; heatmaps of net Sharpe
  should be smooth — isolated peaks indicate overfitting.
- OOS / walk-forward; cost stress 2×; turnover and holding-time distribution reported.
- Manifest: parameters, estimation windows, seeds, data snapshot.

## 9. Integration with Other CQTI Skills

`statistical-arbitrage` (spreads to which these rules apply) · `technical-analysis` (Bollinger, RSI
oscillators) · `market-regime-analysis` (sideways/low-vol activation) · `volatility-modelling`
(denominators, vol filters) · `quantitative-backtesting` (intraday timing, costs) ·
`quantitative-risk-management` (stop and gap risk) · `quantitative-methods` (unit roots, bootstrap).

## 10. Tool Availability (checked 2026-12-04)

Python: statsmodels (adfuller, kpss, OLS), numpy, pandas. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`): `zoo` installed;
`tseries`, `urca` not installed (need approval). Stata 18 not located (`dfuller`, `pperron` built in; `rangestat` user-written).

## 11. Checklist

- [ ] Economic reason for reversion stated
- [ ] Stationarity/OU evidence on training data with CIs on half-life
- [ ] Trailing statistics; next-bar execution
- [ ] Hysteresis, stop and time-stop defined ex ante
- [ ] Cost hurdle enforced; turnover reported
- [ ] Placebo on random walks; sensitivity surface smooth
- [ ] Failed evidence or broken relationship ⇒ NO TRADE

## 12. Which Reversion Is It?

| Kind | Holds for | Needs | Skill |
|---|---|---|---|
| Intraday reversal | minutes to hours | intraday mid prices | `market-microstructure` §3 |
| Short-term, one asset | days | calm market, no news | this skill |
| Spread between assets | days to weeks | a stable economic link | `statistical-arbitrage` |
| Valuation | years | fundamentals, patience | `equity-investments` |

First question: **was there news?** Moves with news tend to continue, moves without news tend to come back. Without a news filter the two mix and cancel out.
Second: average gain per trade must be well above the round-trip cost, since the rule trades often.

## 13. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- Z-score rule, 8 ETFs, out of sample: Sharpe 0.48 (0.40 at double costs) against 0.87 for holding. REJECTED (`docs/PROJECT_STATUS.md`).
- Buying dips in funds from 2008: Sharpe 0.25 against 0.55. No setting beat holding, and it was invested only 8% of the time (`research/strategy_lab/RESULTS.md`).
- A new test needs a new reason or new data, not another threshold. Code: `strategies/mean_reversion.py`.
