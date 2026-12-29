---
name: volatility-modelling
description: CQTI quantitative trading framework skill for volatility modelling. Use when estimating, forecasting or evaluating volatility — historical/realized volatility (close-to-close and range-based estimators), EWMA, ARCH/GARCH family models (GARCH, GJR, EGARCH, Student-t innovations), implied volatility and volatility surfaces, volatility forecasting and forecast evaluation (QLIKE, MSE, Mincer–Zarnowitz), and volatility clustering diagnostics — in Python, R or Stata 18, for position sizing, risk limits, regime detection and volatility strategies. Enforces training-only estimation, correct annualization, no fabricated volatility figures, and conservative fallbacks when models fail.
---

# Volatility Modelling — CQTI Quantitative Trading Framework

**Framework layer:** models (`models/`) feeding sizing (`portfolio/`), limits (`risk/`) and signals.
**CFA foundations:** `quantitative-methods` (§7 GARCH, §9 heteroskedasticity, §11 Monte Carlo),
`derivatives` (§2 implied volatility, §7 surfaces), `alternative-investments` (§8 desmoothing).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. Decide the purpose: risk scaling (needs responsive, unbiased forecasts), VaR (needs tails),
   option/vol strategies (needs implied vs realized comparison), regimes (needs persistence).
2. Choose horizon and frequency; state annualization (\(\sqrt{252}\) trading days, \(\sqrt{365}\) crypto,
   \(\sqrt{12}\) monthly).
3. Estimate on training/expanding windows only; produce one-step (or \(h\)-step) **ex-ante**
   forecasts at each decision time.
4. Evaluate forecasts with robust loss functions against realized proxies; compare with simple
   benchmarks (rolling std, EWMA).
5. When a model fails to converge or produces implausible values, fall back to a documented
   conservative estimator — never silently to a stale or optimistic number.

### Hard rules (CLAUDE.md §2)

No invented volatility levels, VIX-type values, GARCH parameters or forecast accuracy figures.
Examples are procedures only.

### Notation

| Symbol | Meaning |
|---|---|
| \(r_t\) | log return (demeaned where stated) |
| \(\sigma_t^2\) | conditional variance for period \(t\) given info to \(t-1\) |
| \(RV_t\) | realized variance (sum of squared intraday returns) |
| \(h_{t+1\mid t}\) | one-step variance forecast |
| \(A\) | annualization periods |

---

## 1. Historical Volatility

**Estimators**
- Close-to-close: \(\hat\sigma=\sqrt{\frac{A}{n-1}\sum(r_t-\bar r)^2}\) (or zero-mean version for daily data).
- Parkinson (high–low): \(\hat\sigma^2=\frac{A}{4n\ln2}\sum\ln^2(H_t/L_t)\).
- Garman–Klass: \(\hat\sigma^2=\frac An\sum\left[\tfrac12\ln^2\frac{H_t}{L_t}-(2\ln2-1)\ln^2\frac{C_t}{O_t}\right]\).
- Rogers–Satchell (drift-robust): \(\frac An\sum[\ln\frac HC\ln\frac HO+\ln\frac LC\ln\frac LO]\).
- Yang–Zhang: combines overnight, open-to-close and Rogers–Satchell components (handles opening jumps).
- Realized variance from intraday returns: \(RV_t=\sum_jr_{t,j}^2\); microstructure noise biases RV
  at very high frequency (use 5-minute sampling or realized kernels).

**Python**
```python
def cc_vol(r, n, ann): return r.rolling(n).std(ddof=1) * np.sqrt(ann)
def parkinson(h, l, n, ann):
    return np.sqrt((np.log(h / l)**2).rolling(n).mean() / (4 * np.log(2)) * ann)
def garman_klass(o, h, l, c, n, ann):
    x = 0.5 * np.log(h / l)**2 - (2 * np.log(2) - 1) * np.log(c / o)**2
    return np.sqrt(x.rolling(n).mean() * ann)
```

**R**
```r
cc <- sapply(seq_along(r), function(t) if (t < n) NA else sd(r[(t-n+1):t])) * sqrt(A)
```

**Stata 18**
```stata
tsset date
rangestat (sd) sd_r = r, interval(date -`=n-1' 0)     // user-written; or Mata loop
gen double vol = sd_r*sqrt(252)
```

**Failure conditions.** Range estimators assume continuous trading (bias with gaps); window length
trade-off (noise vs lag); mixing calendar and trading-day annualization.

---

## 2. EWMA

**Model.** \(\sigma^2_t=\lambda\sigma^2_{t-1}+(1-\lambda)r^2_{t-1}\); half-life \(h=\ln0.5/\ln\lambda\).
EWMA is IGARCH(1,1) without a constant: no mean reversion in forecasts
(\(h_{t+k\mid t}=\sigma^2_{t+1}\) for all \(k\)). Covariance version:
\(\Sigma_t=\lambda\Sigma_{t-1}+(1-\lambda)r_{t-1}r_{t-1}^\top\).

**Choice of \(\lambda\).** Fixed by convention or chosen by minimizing out-of-sample QLIKE on
training data (record as variant). Initialize with a sample variance from a burn-in window.

**Python**
```python
def ewma_var(r: pd.Series, lam: float, init_n: int) -> pd.Series:
    """sigma^2_t uses returns up to t-1 (ex-ante)."""
    v = np.full(len(r), np.nan); v[init_n] = np.var(r.iloc[:init_n], ddof=1)
    for t in range(init_n + 1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r.iloc[t - 1]**2
    return pd.Series(v, index=r.index)
```

**R / Stata 18**
```r
v <- numeric(length(r)); v[n0] <- var(r[1:n0]); for (t in (n0+1):length(r)) v[t] <- lam*v[t-1] + (1-lam)*r[t-1]^2
```
```stata
gen double v = .
replace v = `v0' in `n0'
replace v = `lam'*v[_n-1] + (1-`lam')*r[_n-1]^2 in `=`n0'+1'/l
```

---

## 3. ARCH and GARCH

**Models**
- ARCH(q): \(\sigma^2_t=\omega+\sum_{i=1}^q\alpha_i\varepsilon^2_{t-i}\).
- GARCH(1,1): \(\sigma^2_t=\omega+\alpha\varepsilon^2_{t-1}+\beta\sigma^2_{t-1}\); constraints
  \(\omega>0,\alpha,\beta\ge0,\alpha+\beta<1\); unconditional variance \(\bar\sigma^2=\omega/(1-\alpha-\beta)\);
  persistence \(\alpha+\beta\); variance half-life \(\ln0.5/\ln(\alpha+\beta)\).
- GJR-GARCH: \(+\gamma\varepsilon^2_{t-1}\mathbf 1[\varepsilon_{t-1}<0]\) (leverage effect).
- EGARCH: \(\ln\sigma^2_t=\omega+\beta\ln\sigma^2_{t-1}+\alpha(|z_{t-1}|-E|z|)+\gamma z_{t-1}\).
- Innovations: normal, Student-t, skewed-t; QMLE gives consistent parameters under misspecified
  normal innovations (robust SEs required).
- Multivariate: CCC/DCC-GARCH for time-varying correlations.
- \(h\)-step forecast (GARCH(1,1)): \(h_{t+k\mid t}=\bar\sigma^2+(\alpha+\beta)^{k-1}(h_{t+1\mid t}-\bar\sigma^2)\).

**Python** (`arch` package not installed — approval required; minimal MLE fallback for research)
```python
from scipy.optimize import minimize
def garch11_nll(p, e):
    w, a, b = p
    if w <= 0 or a < 0 or b < 0 or a + b >= 1: return 1e12
    v = np.empty_like(e); v[0] = e.var()
    for t in range(1, len(e)): v[t] = w + a * e[t-1]**2 + b * v[t-1]
    return 0.5 * np.sum(np.log(2 * np.pi) + np.log(v) + e**2 / v)
def fit_garch11(e_train, x0=(1e-6, 0.05, 0.9)):
    res = minimize(garch11_nll, x0, args=(e_train,), method="Nelder-Mead",
                   options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10})
    if not res.success: return None              # caller falls back to EWMA and logs it
    return dict(zip(["omega", "alpha", "beta"], res.x))
```
Scale returns (e.g. percent) for numerical stability; record the scaling.

**R** (`rugarch`/`fGarch`/`tseries::garch` need approval; base-R MLE via `optim` mirrors the Python code)

**Stata 18**
```stata
tsset date
arch r if train, arch(1) garch(1)                         // normal QMLE
arch r if train, arch(1) garch(1) distribution(t) vce(robust)
arch r if train, arch(1) garch(1) tarch(1)                // GJR-type
arch r if train, earch(1) egarch(1)                       // EGARCH
predict double h_hat, variance                             // one-step conditional variance with training parameters
mgarch dcc (r1 r2 = ) if train, arch(1) garch(1)
```

**Failure conditions.** Non-convergence; parameters at boundaries (\(\alpha+\beta\to1\)); structural
breaks inflate persistence; fat tails beyond Student-t; estimation on short samples.

---

## 4. Implied Volatility

**Concept.** The volatility input that equates a model price to the market price
(`derivatives` §2). Implied volatility (IV) reflects expected future volatility **plus** a variance
risk premium and jump/skew premia; it is not an unbiased forecast.

**Measures**
- ATM IV per maturity; term structure slope \(IV_{long}-IV_{short}\).
- Skew: \(IV_{25\Delta put}-IV_{25\Delta call}\) or slope in log-moneyness.
- Model-free implied variance (variance-swap replication; VIX-style methodology).
- Variance risk premium (ex post): \(VRP_t=IV^2_t-RV_{t\to t+h}\); ex-ante proxy uses a forecast of RV.

**Implementation.** IV solver and surface fitting from `derivatives` §2, §7 with quote filters;
CQTI has recorded Bitcoin and Ethereum option snapshots since 2026-12-23 (`research/implied/`); there is no stock or index chain history.

**Failure conditions.** Stale or wide quotes; dividend/borrow mis-specification distorting puts vs
calls; mixing calendar and trading-day time.

---

## 5. Volatility Forecasting and Evaluation

**Candidate forecasts.** Rolling std, EWMA, GARCH variants, HAR-RV, implied volatility, and
combinations.

**HAR-RV (Corsi):** \(RV_{t+1}=\beta_0+\beta_dRV_t+\beta_w\overline{RV}_{t-4:t}+\beta_m\overline{RV}_{t-21:t}+\varepsilon_{t+1}\)
(often in logs; requires intraday data or a daily proxy).

**Loss functions (robust to noisy proxies, Patton 2011)**
- MSE on variance: \((\hat h_t-\tilde\sigma^2_t)^2\).
- QLIKE: \(\frac{\tilde\sigma^2_t}{\hat h_t}-\ln\frac{\tilde\sigma^2_t}{\hat h_t}-1\) (penalizes under-prediction —
  appropriate for risk control).
- Mincer–Zarnowitz: \(\tilde\sigma^2_t=a+b\hat h_t+u_t\); unbiased ⇒ \(a=0,b=1\) (HAC SEs).
- Diebold–Mariano test for equal predictive accuracy.
- Risk-control usefulness: realized volatility of a vol-targeted strategy vs target (should be close).

**Python**
```python
def qlike(h_hat, proxy): x = proxy / h_hat; return np.mean(x - np.log(x) - 1)
mz = smf.ols("proxy ~ h_hat", data=fc).fit(cov_type="HAC", cov_kwds={"maxlags": cfg["nw_lags"]})
```

**R / Stata 18.** `lm(proxy ~ h_hat)` (HAC via Python/Stata); Stata `newey proxy h_hat, lag(L)`
then `test (_cons=0) (h_hat=1)`.

**Failure conditions.** Squared daily returns are a very noisy proxy — conclusions need long OOS
samples; overlapping multi-day horizons need HAC.

---

## 6. Volatility Clustering

**Diagnostics** (`quantitative-methods` §9)
- Ljung–Box on \(r_t^2\) and \(|r_t|\); ARCH-LM test.
- ACF of \(|r_t|\) decays slowly (long memory).
- Volatility of volatility; leverage effect \(\operatorname{corr}(r_t,\sigma^2_{t+1})<0\) (asset-dependent).
- Standardized residuals \(z_t=r_t/\hat\sigma_t\) should show no remaining ARCH effects and
  near-unit variance.

**Stata 18**
```stata
regress r
estat archlm, lags(1/10)
wntestq r2, lags(20)
```

**Implications.** Risk forecasts should be conditional; position sizing via \(1/\hat\sigma_t\) targets
constant risk; static historical VaR understates risk after calm periods.

---

## 7. Theoretical Model vs. Executable Trading Logic

| Layer | Model | CQTI executable logic |
|---|---|---|
| Estimation | MLE on full sample | Expanding/rolling estimation on schedule; parameters stored per date |
| Forecast | \(h_{t+1\mid t}\) | Computed with data to \(t\); used for sizing at \(t+1\) |
| Failure | — | Non-convergence or out-of-bounds ⇒ EWMA fallback + log entry; missing data ⇒ conservative (higher) vol or NO TRADE |
| Use | Variance forecast | Vol targeting (`portfolio-optimization` §6), VaR (`quantitative-risk-management` §1), regimes |
| Vol strategies | VRP theory | Simulated option/variance positions with full tail-risk controls (`derivatives` §8) |

---

## 8. Validation and Reproducibility

- Known-answer: simulate GARCH(1,1) with known parameters (seeded `SYNTHETIC`); recover within
  tolerance; EWMA recursion matches hand calculation; annualization tests.
- Look-ahead: \(\sigma^2_t\) must not depend on \(r_t\) when labelled ex-ante.
- Cross-language: Python MLE vs Stata `arch` parameters on the same data within tolerance.
- OOS forecast evaluation vs benchmarks with DM tests; report by regime.
- Manifest: model spec, distribution, estimation windows, scaling, starting values, optimizer
  settings, convergence flags.

## 9. Integration with Other CQTI Skills

`market-regime-analysis` (vol regimes) · `momentum-strategies` (vol scaling) · `mean-reversion` /
`statistical-arbitrage` (z-score denominators) · `portfolio-optimization` (covariance, vol targeting,
risk parity) · `quantitative-risk-management` (VaR/ES, stress) · `quantitative-backtesting`
(walk-forward refits) · `derivatives` (IV, surfaces).

## 10. Tool Availability (checked 2026-12-26)

Python: numpy, scipy, pandas, statsmodels (no GARCH). `arch` not installed (approval) — minimal
MLE above is a research fallback, not a substitute for a validated library. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); `rugarch` not installed. Stata 18
not located (`arch`, `mgarch` built in). No intraday data ingested.
Already built: a GARCH(1,1) fit and forecast comparison (`python/cqti/research/signal_lab.py`) and a volatility regression
(`models/alpha.py`, results in `research/alpha/RESULTS.md`).

## 11. Checklist

- [ ] Purpose, horizon and annualization stated
- [ ] Ex-ante forecasts only; estimation windows recorded
- [ ] Convergence and constraint checks; fallback logged
- [ ] Evaluated with QLIKE/MZ/DM vs simple benchmarks
- [ ] Residual diagnostics show no remaining clustering
- [ ] Missing/failed estimates ⇒ conservative risk or NO TRADE

## 12. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- A volatility regression passed 12 of 14 tests, with out-of-sample R2 from 35% (Bitcoin, month) to 63% (S&P 500 fund, week). Its 80% ranges were slightly narrow for funds and wide for coins (`research/alpha/RESULTS.md`, `models/alpha.py`).
- One-week 80% ranges of fc-1.1 held 73% in calm and 87% in turbulent markets (`research/forecasting/RESULTS.md`).
- Knowing volatility helps to size risk. It does not give direction. For trading volatility see `options-volatility-strategies`.
