---
name: quantitative-methods
description: CQTI's quantitative research framework (CFA topic area: Quantitative Methods). Use when designing, implementing, reviewing or validating any statistical or mathematical analysis of financial data — probability and distributions, descriptive statistics, inference and hypothesis testing, correlation/covariance, regression, time series, stationarity and unit roots, autocorrelation and heteroskedasticity, model diagnostics, Monte Carlo simulation, portfolio mathematics, risk/return measurement, and optimization — in Python, R or Stata 18. Enforces the CLAUDE.md rules: compute every number in code, never fabricate data or results, separate statistical from economic significance, and default to NO TRADE when evidence is insufficient.
---

# Quantitative Methods — CQTI Research Framework

**CFA topic area:** Quantitative Methods (with links to Portfolio Management, Derivatives and
Fixed Income where noted).
**Status of this document:** methodology guidance. It contains no market data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

Apply this skill whenever a task involves estimating, testing, simulating or optimizing
anything from financial data. Work through it in this order:

1. **State the question** as a hypothesis with a falsifiable prediction (CLAUDE.md §6).
2. **Pick the method** from the sections below; read its *assumptions* and *common mistakes*
   before writing code.
3. **Implement in code** (Python primary; R/Stata for econometric cross-checks). Never compute
   or "estimate" a number in prose.
4. **Run diagnostics** (§10) and **validation** (§16) before interpreting anything.
5. **Judge economic significance** (§15), not just p-values.
6. **Record provenance** (§17) so the result is reproducible.
7. If evidence is weak, the conclusion is **"insufficient evidence" / NO TRADE**.

### Hard rules (inherited from CLAUDE.md §2)

- Every number in an output comes from executed code on a documented data snapshot.
- Worked examples in this skill describe **procedures**, not results. Never fill in example
  numbers and present them as findings. Test fixtures use seeded data labeled `SYNTHETIC`.
- Do not install packages without approval. Section 18 lists which tools are available today
  and which would need approval.

### Notation used throughout

| Symbol | Meaning |
|---|---|
| \(P_t\) | price at end of period \(t\) (adjusted for splits/dividends unless stated) |
| \(R_t = P_t/P_{t-1} - 1\) | simple (arithmetic) return |
| \(r_t = \ln(P_t/P_{t-1})\) | log (continuously compounded) return |
| \(R_f\) | risk-free rate for the same period |
| \(\mathbf{w}\) | vector of portfolio weights |
| \(\boldsymbol{\mu}, \boldsymbol{\Sigma}\) | expected-return vector, covariance matrix |
| \(A\) | periods per year (252 trading days, 52 weeks, 12 months) |
| \(T\) | number of observations; \(N\) number of assets |

Always state in code docstrings: return type (simple vs log), frequency, annualization factor
and sign conventions.

---

## 1. Probability Theory and Probability Distributions

**Financial application.** Every risk number (VaR, ES, probability of drawdown, option
value) is a statement about a distribution. Choosing the wrong distribution understates tail
risk; choosing the right one makes risk limits meaningful.

**Key formulas**
- Expectation and variance: \(E[X]=\sum_i x_i p_i\) or \(\int x f(x)dx\);
  \(\operatorname{Var}(X)=E[(X-E[X])^2]\).
- Conditional probability and Bayes:
  \(P(A\mid B)=\dfrac{P(B\mid A)P(A)}{P(B)}\). Use for signal reliability: the probability a
  regime really is "bear" given the signal fired depends heavily on the base rate.
- Total probability: \(P(B)=\sum_i P(B\mid A_i)P(A_i)\).
- Normal: \(f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/(2\sigma^2)}\).
- Lognormal prices: if \(r_t\sim N(\mu,\sigma^2)\) then \(P_t=P_0e^{\sum r}\) is lognormal and
  cannot go negative.
- Student-t (scaled) for fat tails: degrees of freedom \(\nu\) control tail thickness;
  variance \(=\sigma^2\nu/(\nu-2)\) for \(\nu>2\).
- Binomial (hit counts): \(P(K=k)=\binom{n}{k}p^k(1-p)^{n-k}\). Poisson for jump/event counts.
- Moments of returns: skewness \(E[(X-\mu)^3]/\sigma^3\); excess kurtosis
  \(E[(X-\mu)^4]/\sigma^4-3\).

**Python**
```python
import numpy as np
from scipy import stats
# r: 1-D numpy array of log returns loaded via the data-access layer (never hand-typed)
nu, loc, scale = stats.t.fit(r)                 # MLE fit of a Student-t
mu, sigma = stats.norm.fit(r)
ks_norm = stats.kstest(r, "norm", args=(mu, sigma))
jb = stats.jarque_bera(r)                       # normality via skewness/kurtosis
q01_emp = np.quantile(r, 0.01)                  # empirical 1% quantile
q01_t = stats.t.ppf(0.01, nu, loc, scale)       # model-implied 1% quantile
```

**R** (base + MASS, both installed)
```r
library(MASS)
fit_t <- fitdistr(r, "t")           # may need starting values / lower bounds for df
shapiro.test(sample(r, min(5000, length(r))))  # n <= 5000 limit
qqnorm(r); qqline(r)
```

**Stata 18**
```stata
summarize r, detail            // skewness and kurtosis
sktest r                       // skewness/kurtosis normality test
swilk r
qnorm r                        // normal quantile plot
```

**Assumptions and limitations.** Fitted distributions assume the data are identically
distributed over the sample; financial returns are not (volatility clusters). Unconditional
fits blend calm and crisis regimes. Tail parameters are estimated from very few observations.

**Common mistakes**
- Assuming normality for daily equity, credit or crypto returns without testing.
- Using a KS test with parameters estimated from the same sample (p-values are too lenient;
  use Lilliefors or a parametric bootstrap).
- Ignoring the base rate in Bayesian reasoning about signals.
- Treating lognormal prices and normal log-returns as interchangeable with simple returns.

**Practical example (procedure).** Load daily adjusted closes for a broad equity index ETF from
`data/market/`; compute log returns; fit normal and Student-t; compare the empirical 1% and
0.1% quantiles to each model's quantiles; plot a QQ chart. Report which model understates the
tail and by how much, with all figures produced by the script.

---

## 2. Descriptive Statistics

**Financial application.** First look at any return series or factor: location, dispersion,
asymmetry, tail weight, and data-quality red flags (outliers, stale prices, zero-volume days).

**Key formulas**
- Arithmetic mean \(\bar R=\frac1T\sum R_t\); geometric mean
  \(\bar R_G=\left(\prod(1+R_t)\right)^{1/T}-1\). Approximation:
  \(\bar R_G\approx\bar R-\tfrac12\sigma^2\) (volatility drag).
- Sample variance \(s^2=\frac{1}{T-1}\sum(R_t-\bar R)^2\).
- Downside semideviation relative to target \(\tau\):
  \(\sqrt{\frac{1}{T}\sum\min(R_t-\tau,0)^2}\).
- Robust location/scale: median, MAD \(=\operatorname{median}|R_t-\operatorname{median}(R)|\),
  interquartile range, trimmed and winsorized means.

**Python**
```python
import pandas as pd
desc = ret.describe(percentiles=[.01, .05, .5, .95, .99])
skew, kurt = ret.skew(), ret.kurt()            # pandas kurt() is EXCESS kurtosis
geo = (1 + ret).prod() ** (1 / ret.count()) - 1
mad = (ret - ret.median()).abs().median()
```

**R**
```r
summary(r); quantile(r, c(.01,.05,.5,.95,.99)); mad(r, constant = 1)
```

**Stata 18**
```stata
tabstat r, statistics(n mean sd p1 p5 p50 p95 p99 skewness kurtosis) columns(statistics)
```
Note: Stata's `kurtosis` is raw (normal = 3); pandas reports excess (normal = 0). State which
one in every table.

**Assumptions and limitations.** Summary statistics hide time variation and dependence;
always pair them with a time plot and rolling statistics.

**Common mistakes**
- Reporting arithmetic mean returns as achievable compound growth.
- Mixing simple and log returns in one table.
- Winsorizing or trimming without saying so, or winsorizing using full-sample quantiles
  (look-ahead) inside a backtest.
- Confusing raw and excess kurtosis across tools.

**Practical example (procedure).** For each sector ETF in a defined universe, build a table of
count, arithmetic and geometric annualized return, annualized volatility, skewness, excess
kurtosis, 1%/99% quantiles and longest stale-price run. Flag any series failing data-quality
checks before further analysis.

---

## 3. Sampling and Statistical Inference

**Financial application.** A backtest is one sample path. Inference tells us how much of an
observed mean return or Sharpe ratio could be noise.

**Key formulas**
- Standard error of the mean (i.i.d.): \(SE(\bar R)=s/\sqrt T\).
- Central limit theorem: \(\sqrt T(\bar R-\mu)\xrightarrow{d}N(0,\sigma^2)\) under weak
  dependence and finite variance.
- Confidence interval: \(\bar R\pm t_{1-\alpha/2,T-1}\,SE\).
- Sharpe ratio standard error (i.i.d. normal approximation, Lo 2002):
  \(SE(\widehat{SR})\approx\sqrt{(1+\tfrac12\widehat{SR}^2)/T}\) per-period; with
  non-normality, add skew/kurtosis terms:
  \(\sqrt{(1-\gamma_3\widehat{SR}+\tfrac{\gamma_4-1}{4}\widehat{SR}^2)/T}\), where
  \(\gamma_3\) is skewness and \(\gamma_4\) is **raw** kurtosis (normal = 3), per Mertens (2002).
- Bootstrap: resample to approximate the sampling distribution. For dependent returns use the
  **block** or **stationary** bootstrap, not the i.i.d. bootstrap.

**Python**
```python
import numpy as np
rng = np.random.default_rng(seed)               # seed from run config
def stationary_bootstrap_idx(T, mean_block, rng):
    idx = np.empty(T, dtype=int); idx[0] = rng.integers(T)
    for t in range(1, T):
        idx[t] = rng.integers(T) if rng.random() < 1/mean_block else (idx[t-1] + 1) % T
    return idx
boot = np.array([sharpe(r[stationary_bootstrap_idx(len(r), L, rng)]) for _ in range(B)])
ci = np.quantile(boot, [0.025, 0.975])
```
(`arch.bootstrap.StationaryBootstrap` is cleaner but `arch` is not installed — needs approval.)

**R**
```r
library(boot)                                   # installed with base R
tsboot(r, statistic = function(x) mean(x)/sd(x), R = B, l = L, sim = "geom")
```

**Stata 18**
```stata
bootstrap sr = (r(mean)/r(sd)), reps(2000) seed(20261204): summarize r
* Note: Stata's bootstrap is i.i.d. by default; for time series use block resampling via
* cluster() on constructed block ids, and document the block length.
```

**Assumptions and limitations.** The i.i.d. SE understates uncertainty when returns are
autocorrelated or volatility clusters. Small samples and fat tails slow CLT convergence.
Overlapping observations (e.g. rolling 12-month returns sampled monthly) are not independent.

**Common mistakes**
- Treating a Sharpe ratio from a few years of data as precisely estimated.
- Using overlapping returns without adjusting standard errors.
- Selection bias: the "sample" is the best of many backtests (see §4 multiple testing).
- Survivorship bias in the sampled universe (CLAUDE.md §5).

**Practical example (procedure).** For a candidate strategy's net daily returns, compute the
Sharpe ratio, its analytical SE (with skew/kurtosis adjustment), and a stationary-bootstrap
95% CI with a documented mean block length and seed. Report all three.

---

## 4. Hypothesis Testing

**Financial application.** Does a factor earn a premium? Is alpha non-zero? Did a strategy's
performance change after a structural event? Hypothesis testing structures these questions and
controls false discoveries.

**Framework**
1. State \(H_0\) and \(H_1\) *before* looking at out-of-sample data.
2. Choose test, significance level \(\alpha\), and sidedness in advance.
3. Compute statistic, p-value and CI in code.
4. Interpret alongside effect size and economic significance (§15).

**Key formulas**
- One-sample t-test of mean return: \(t=\bar R/(s/\sqrt T)\).
- Difference in means (Welch): \(t=(\bar X-\bar Y)/\sqrt{s_X^2/n_X+s_Y^2/n_Y}\).
- Test of variance ratio: \(F=s_1^2/s_2^2\).
- Type I error = \(\alpha\); Type II = \(\beta\); power \(=1-\beta\).
- **Multiple testing.**
  - Bonferroni: reject if \(p_i<\alpha/m\).
  - Holm step-down; Benjamini–Hochberg controls false discovery rate.
  - Harvey–Liu–Zhu style guidance: with many factors tested, require \(|t|\) well above 2
    (commonly cited hurdle ≈ 3).
  - Deflated Sharpe ratio (Bailey & López de Prado): adjusts the observed Sharpe for number
    of trials, skewness, kurtosis and sample length.
- Data-snooping tests across a family of strategies: White's Reality Check, Hansen's SPA.

**Python**
```python
from scipy import stats
from statsmodels.stats.multitest import multipletests
t, p = stats.ttest_1samp(excess, 0.0)                 # i.i.d. assumption!
rej, p_adj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
# HAC-robust test of mean: regress returns on a constant with Newey-West SEs (see §6/§9)
```

**R**
```r
t.test(excess, mu = 0)
p.adjust(pvals, method = "BH")
```

**Stata 18**
```stata
ttest excess == 0
newey excess, lag(`L')        // HAC test of the mean
* Multiple testing: compute adjusted p-values in Python/R or with user-written commands
* (e.g. qqvalue) — requires approval to install.
```

**Assumptions and limitations.** Standard t-tests assume independence and approximate
normality of the mean. p-values are not the probability that \(H_0\) is true. Non-rejection is
not evidence of no effect when power is low.

**Common mistakes**
- p-hacking: trying specifications until \(p<0.05\) and reporting only the winner.
- Not counting all variants tried (CLAUDE.md §7 requires recording the count).
- Ignoring power: tests on short samples rarely detect realistic premia.
- Choosing one-sided tests after seeing the sign.

**Practical example (procedure).** Test whether a long–short value factor's monthly excess
return has mean zero using Newey–West SEs; then, for a family of 20 factor variants, report
raw and BH-adjusted p-values and the deflated Sharpe ratio for the best variant, given the
recorded number of trials.

---

## 5. Correlation and Covariance

**Financial application.** Diversification, hedging ratios, pairs selection, risk models and
portfolio optimization all depend on co-movement estimates.

**Key formulas**
- Covariance \(\operatorname{Cov}(X,Y)=E[(X-\mu_X)(Y-\mu_Y)]\); sample version uses \(T-1\).
- Pearson \(\rho=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)\).
- Spearman (rank) and Kendall \(\tau\): robust to outliers and monotonic non-linearity.
- Significance of \(\rho\) (i.i.d.): \(t=\rho\sqrt{(T-2)/(1-\rho^2)}\).
- Fisher z for CI: \(z=\operatorname{atanh}(\rho)\), \(SE=1/\sqrt{T-3}\).
- EWMA covariance: \(\Sigma_t=\lambda\Sigma_{t-1}+(1-\lambda)r_{t-1}r_{t-1}^\top\).
- Shrinkage (Ledoit–Wolf): \(\hat\Sigma=\delta F+(1-\delta)S\), with target \(F\) (e.g. constant
  correlation) and data-driven \(\delta\).

**Python**
```python
corr_p = rets.corr(method="pearson"); corr_s = rets.corr(method="spearman")
from sklearn.covariance import LedoitWolf
lw = LedoitWolf().fit(rets.dropna().values); Sigma = lw.covariance_; delta = lw.shrinkage_
roll = rets["A"].rolling(63).corr(rets["B"])        # rolling correlation
```

**R**
```r
cor(R, method = "spearman", use = "pairwise.complete.obs")
cor.test(x, y, method = "kendall")
```

**Stata 18**
```stata
correlate ra rb rc, covariance
pwcorr ra rb rc, sig obs
spearman ra rb
```

**Assumptions and limitations.** Correlation captures only linear (Pearson) or monotonic (rank)
dependence. Correlations are unstable and tend to rise in sell-offs. With \(N\) close to \(T\),
the sample covariance matrix is noisy or singular.

**Common mistakes**
- Correlating price levels instead of returns (spurious correlation).
- Using asynchronous closes (different exchanges/time zones) — understates correlation;
  use weekly data or lead–lag adjustments.
- Pairwise-complete correlations that produce a non-positive-semidefinite matrix.
- Inverting an unshrunk sample covariance in an optimizer.

**Practical example (procedure).** Compute rolling 63-day correlations between an equity
index ETF and a long-duration Treasury ETF; plot over time; compare full-sample, calm-regime
and stress-regime correlations (regimes defined ex ante by a volatility threshold).

---

## 6. Linear and Multiple Regression

**Financial application.** Beta estimation, factor-model alphas, return attribution, hedge
ratios, cross-sectional return prediction (Fama–MacBeth), and event studies.

**Key formulas**
- Model: \(y=X\beta+\varepsilon\); OLS \(\hat\beta=(X^\top X)^{-1}X^\top y\).
- Classical variance \(\widehat{\operatorname{Var}}(\hat\beta)=\hat\sigma^2(X^\top X)^{-1}\).
- Heteroskedasticity-robust (White/HC):
  \((X^\top X)^{-1}\left(\sum\hat\varepsilon_t^2x_tx_t^\top\right)(X^\top X)^{-1}\).
- HAC (Newey–West) with Bartlett weights \(1-\ell/(L+1)\).
- \(R^2=1-SSR/SST\); adjusted \(\bar R^2=1-(1-R^2)\frac{T-1}{T-k-1}\).
- F-test of joint restrictions; t-test per coefficient.
- CAPM / factor regression: \(R_{i,t}-R_{f,t}=\alpha_i+\beta_i^\top f_t+\varepsilon_{i,t}\).
- Fama–MacBeth: cross-sectional regression each period, then average coefficients and use
  the time-series SE of the coefficient series (HAC-adjusted).
- Multicollinearity: \(VIF_j=1/(1-R_j^2)\).

**Python**
```python
import statsmodels.formula.api as smf
m = smf.ols("excess_ret ~ mkt_rf + smb + hml", data=df).fit(
        cov_type="HAC", cov_kwds={"maxlags": L})
print(m.summary())
from statsmodels.stats.outliers_influence import variance_inflation_factor
```

**R**
```r
m <- lm(excess_ret ~ mkt_rf + smb + hml, data = df)
summary(m)
# HAC SEs need 'sandwich' + 'lmtest' (not installed — requires approval). Base-R fallback:
# compute Newey-West manually or cross-check against Python/Stata output.
```

**Stata 18**
```stata
tsset date
regress excess_ret mkt_rf smb hml, vce(robust)
newey excess_ret mkt_rf smb hml, lag(`L')
estat vif
test smb hml                   // joint F-test
```

**Assumptions (Gauss–Markov + inference).** Linearity, exogeneity \(E[\varepsilon\mid X]=0\),
no perfect multicollinearity, homoskedastic and uncorrelated errors (or robust SEs), and for
small-sample t/F, normal errors.

**Limitations.** Betas vary over time; regressions estimate averages. High \(R^2\) does not
mean predictive power; low \(R^2\) is normal for return prediction and can still be
economically meaningful.

**Common mistakes**
- Using future information in regressors (e.g. full-sample-standardized factors).
- Regressing on non-stationary levels (§8 spurious regression).
- Reporting classical SEs with autocorrelated/heteroskedastic errors.
- Overlapping-horizon predictive regressions without HAC/Hodrick SEs.
- Interpreting \(\alpha\) as skill without accounting for omitted factors and costs.
- Stambaugh bias: predictive regressions with persistent predictors (e.g. dividend yield)
  produce biased slopes in small samples.

**Practical example (procedure).** Regress a fund-like strategy's monthly net excess returns
on market, size, value and momentum factor returns (from a documented factor-data source);
report alpha, betas, HAC t-stats, adjusted \(R^2\); then rerun on sub-periods and compare.

---

## 7. Time-Series Analysis

**Financial application.** Forecasting returns, volatility, spreads and macro variables;
modeling persistence; building mean-reversion and trend signals; volatility targeting.

**Key models and formulas**
- AR(p): \(y_t=c+\sum_{i=1}^p\phi_iy_{t-i}+\varepsilon_t\). AR(1) half-life of a shock:
  \(\ln(0.5)/\ln(\phi)\).
- MA(q), ARMA(p,q); model selection via AIC/BIC on the training window only.
- Random walk with drift: \(P_t=\mu+P_{t-1}+\varepsilon_t\).
- ARCH/GARCH(1,1): \(\sigma_t^2=\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2\),
  persistence \(\alpha+\beta<1\), long-run variance \(\omega/(1-\alpha-\beta)\).
  Asymmetric variants: GJR-GARCH, EGARCH.
- VAR for multiple series; Granger causality tests lead–lag predictability (not true causality).
- Cointegration (Engle–Granger, Johansen) for spreads; Ornstein–Uhlenbeck for mean reversion:
  \(dx_t=\kappa(\theta-x_t)dt+\sigma dW_t\).
- Realized volatility: \(RV_t=\sum_j r_{t,j}^2\) from intraday returns.

**Python**
```python
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import coint
res = ARIMA(y_train, order=(1, 0, 0)).fit()
fc = res.get_forecast(steps=h)                  # forecast only beyond training window
# GARCH: the 'arch' package is the standard tool but is NOT installed (requires approval).
# Until approved, run GARCH in R or Stata, or use statsmodels for ARMA mean models only.
```

**R**
```r
fit <- arima(y_train, order = c(1, 0, 0))
predict(fit, n.ahead = h)
# GARCH via 'rugarch' or 'fGarch'; VAR via 'vars'; cointegration via 'urca' — none are
# installed. Request approval before use; record versions with renv once approved.
```

**Stata 18**
```stata
tsset date
arima y if train, ar(1)
arch r if train, arch(1) garch(1)              // GARCH(1,1)
arch r if train, arch(1) garch(1) tarch(1)     // GJR-type asymmetry
var y1 y2 if train, lags(1/2)
vargranger
vecrank y1 y2, trend(constant)                 // Johansen
```

**Assumptions and limitations.** Parameter stability over the sample; correct lag order;
innovations with finite variance. Return predictability is weak and unstable; forecasts
degrade fast out of sample.

**Common mistakes**
- Fitting on the full sample, then "forecasting" inside it (look-ahead).
- Choosing model order with the test set.
- Ignoring estimation error when converting a GARCH forecast into position sizes.
- Treating Granger causality as economic causality.
- Hedging a pair as cointegrated based on one in-sample test without out-of-sample stability.

**Practical example (procedure).** Using an expanding window, fit GARCH(1,1) to daily index
log returns each month on data up to that month; produce one-step-ahead volatility forecasts;
evaluate against realized volatility with a QLIKE loss vs. a 21-day rolling-std benchmark.

---

## 8. Stationarity and Unit Roots

**Financial application.** Prices, yields and many macro series are non-stationary;
regressions on them are spurious unless cointegrated. Mean-reversion strategies require a
stationary spread.

**Concepts and formulas**
- Weak stationarity: constant mean, constant variance, autocovariance depends only on lag.
- Unit root: \(y_t=\rho y_{t-1}+\varepsilon_t\) with \(\rho=1\).
- ADF regression: \(\Delta y_t=\alpha+\delta t+\gamma y_{t-1}+\sum_{i=1}^k\theta_i\Delta
  y_{t-i}+\varepsilon_t\); \(H_0:\gamma=0\) (unit root). Uses Dickey–Fuller, not t, critical
  values.
- KPSS: \(H_0\) = stationarity. Use **both** ADF and KPSS; they have opposite nulls.
- Phillips–Perron: non-parametric correction for serial correlation.
- Structural breaks bias tests toward non-rejection (Zivot–Andrews allows one break).
- Spurious regression: two independent random walks often give high \(R^2\) and large t-stats.

**Python**
```python
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
adf_stat, adf_p, *_ = adfuller(y, regression="c", autolag="AIC")
kpss_stat, kpss_p, *_ = kpss(y, regression="c", nlags="auto")
za = zivot_andrews(y)
```

**R**
```r
PP.test(y)                      # base stats
# ADF/KPSS via 'tseries' or 'urca' — not installed; request approval.
```

**Stata 18**
```stata
dfuller y, lags(`k') trend
pperron y
dfgls y                         // more powerful ADF variant
* KPSS: user-written 'kpss' (ssc) — requires approval to install.
```

**Assumptions and limitations.** Low power in short samples and near-unit-root processes;
results depend on deterministic terms (constant/trend) and lag choice.

**Common mistakes**
- Concluding "stationary" from failure to reject in KPSS alone, or "unit root" from failure to
  reject in ADF alone, without considering power.
- Testing a spread built with a hedge ratio estimated on the same data and using standard
  ADF critical values (use Engle–Granger critical values).
- Differencing a cointegrated system and losing the long-run relationship.

**Practical example (procedure).** For two related commodity futures (continuous, roll-adjusted
series built by documented code), test each log price for a unit root; estimate the hedge
ratio on the training window; test the spread with Engle–Granger critical values; re-check on
the out-of-sample window.

---

## 9. Autocorrelation and Heteroskedasticity

**Financial application.** Autocorrelated returns suggest predictability or microstructure
effects (stale prices, bid–ask bounce); heteroskedasticity (volatility clustering) is the
norm and invalidates classical SEs and naive VaR.

**Key formulas**
- Sample autocorrelation \(\hat\rho_k=\frac{\sum(y_t-\bar y)(y_{t-k}-\bar y)}{\sum(y_t-\bar y)^2}\);
  approx. SE \(1/\sqrt T\) under white noise.
- Ljung–Box \(Q=T(T+2)\sum_{k=1}^m\hat\rho_k^2/(T-k)\sim\chi^2_m\).
- Durbin–Watson (first order, regression residuals); Breusch–Godfrey (higher order).
- Breusch–Pagan / White tests for heteroskedasticity; Engle ARCH-LM test for volatility
  clustering (Ljung–Box on squared residuals is a related check).
- Variance ratio \(VR(q)=\operatorname{Var}(r_t+\dots+r_{t-q+1})/(q\operatorname{Var}(r_t))\):
  \(>1\) momentum-like, \(<1\) mean-reversion-like.
- Remedies: HAC (Newey–West) SEs; WLS/GLS; GARCH models; volatility scaling of returns.
- Newey–West lag rule of thumb: \(L=\lfloor4(T/100)^{2/9}\rfloor\) — state the rule used.
- Smoothed returns (illiquid assets): unsmoothing (Geltner) before computing volatility.

**Python**
```python
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan, het_arch, acorr_breusch_godfrey
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
lb = acorr_ljungbox(r, lags=[5, 10, 20], return_df=True)
arch_lm = het_arch(r, nlags=5)
bp = het_breuschpagan(m.resid, m.model.exog)
```

**R**
```r
Box.test(r, lag = 10, type = "Ljung-Box")
Box.test(r^2, lag = 10, type = "Ljung-Box")
acf(r); pacf(r)
```

**Stata 18**
```stata
corrgram r, lags(20)
wntestq r, lags(10)
regress y x
estat bgodfrey, lags(1/5)
estat hettest
estat archlm, lags(1/5)
```

**Common mistakes**
- Interpreting autocorrelation in index returns as tradable when it arises from stale
  component prices.
- Computing volatility of smoothed (appraisal-based or illiquid) returns without unsmoothing.
- Applying \(\sqrt{T}\) time-scaling of volatility when returns are autocorrelated.
- Using HAC with an arbitrary lag and not reporting it.

---

## 10. Econometric Model Diagnostics

**Financial application.** A model is only as good as its residuals. Diagnostics separate
real effects from artifacts of misspecification, outliers or leakage.

**Diagnostic checklist (run every time; save outputs)**

| Check | Question | Python | R | Stata 18 |
|---|---|---|---|---|
| Residual autocorrelation | Is dynamics left in errors? | `acorr_ljungbox`, `acorr_breusch_godfrey` | `Box.test` | `estat bgodfrey`, `wntestq` |
| Heteroskedasticity | Constant error variance? | `het_breuschpagan`, `het_white`, `het_arch` | manual BP via `lm` on squared residuals | `estat hettest`, `estat imtest`, `estat archlm` |
| Normality of residuals | Valid small-sample t/F? | `jarque_bera` | `shapiro.test` | `sktest`, `swilk` on residuals |
| Functional form | Missing non-linearity? | `linear_reset` | manual RESET | `estat ovtest` |
| Multicollinearity | Unstable coefficients? | `variance_inflation_factor` | `car::vif` (needs approval) or manual | `estat vif` |
| Influence/outliers | Results driven by few points? | `OLSInfluence` (Cook's D, leverage) | `cooks.distance`, `hatvalues` | `predict, cooksd`; `lvr2plot` |
| Parameter stability | Same model in all periods? | rolling/recursive estimation, `breaks_cusumolsresid` | `strucchange` (needs approval) or rolling `lm` | `estat sbsingle`, `estat sbknown`, `rolling` |
| Endogeneity | Is \(E[\varepsilon\mid X]=0\) plausible? | IV via `linearmodels` (needs approval) | `AER::ivreg` (needs approval) | `ivregress 2sls`, `estat endogenous`, `estat overid` |
| Stationarity of variables | Spurious regression? | `adfuller`, `kpss` | `PP.test` | `dfuller`, `pperron` |
| Out-of-sample fit | Does it predict? | OOS \(R^2\), forecast loss vs benchmark | same | same |

**Out-of-sample \(R^2\)** (Campbell–Thompson):
\(R^2_{OS}=1-\sum(r_t-\hat r_t)^2/\sum(r_t-\bar r_t)^2\), where \(\bar r_t\) is the historical
mean known at \(t-1\). Compare forecasts with Diebold–Mariano (non-nested) or Clark–West
(nested models) tests.

**Common mistakes**
- Running diagnostics only on the final, selected specification.
- Removing outliers after seeing they hurt the result.
- Treating a passing diagnostic as proof the model is right (absence of evidence).

---

## 11. Monte Carlo Simulation

**Financial application.** Pricing path-dependent derivatives, scenario and stress analysis,
VaR/ES under complex portfolios, retirement/drawdown probabilities, and testing whether a
backtest result could arise by chance (strategy null distributions).

**Key formulas**
- Geometric Brownian motion:
  \(S_{t+\Delta}=S_t\exp\big((\mu-\tfrac12\sigma^2)\Delta+\sigma\sqrt\Delta Z\big)\).
- Correlated shocks: \(Z=Lz\), \(LL^\top=\Sigma\) (Cholesky), \(z\sim N(0,I)\).
- Monte Carlo estimator \(\hat\theta=\frac1M\sum g(X_m)\), \(SE=s_g/\sqrt M\) — always report it.
- Variance reduction: antithetic variates, control variates, importance sampling (tails),
  quasi-random (Sobol) sequences.
- Historical simulation / filtered historical simulation: resample standardized residuals
  from a GARCH model and rescale by forecast volatility.

**Python**
```python
import numpy as np
rng = np.random.default_rng(cfg["seed"])        # seed from config, recorded in manifest
L = np.linalg.cholesky(Sigma)                   # Sigma from training data only
z = rng.standard_normal((M, H, N))
shocks = z @ L.T
pnl = simulate_portfolio(shocks, w, params)     # project function, unit-tested
var99, es99 = np.quantile(-pnl, 0.99), (-pnl)[-pnl >= np.quantile(-pnl, 0.99)].mean()
mc_se = pnl.std(ddof=1) / np.sqrt(M)
from scipy.stats import qmc                     # Sobol sequences
```

**R**
```r
set.seed(cfg_seed)
L <- chol(Sigma)                                 # upper triangular in R: Z %*% L
Z <- matrix(rnorm(M * N), M, N) %*% L
```

**Stata 18**
```stata
set seed 20261204
simulate mean=r(mean) sd=r(sd), reps(10000): mysim_program
drawnorm z1 z2, n(10000) corr(C) cstorage(full) seed(20261204)
```

**Assumptions and limitations.** Output is only as good as the generating model; normal-shock
GBM ignores jumps, fat tails, volatility clustering and correlation breakdowns. Parameters
estimated with error should themselves be sampled (parameter uncertainty).

**Common mistakes**
- Not fixing or recording the seed (irreproducible).
- Too few paths for tail quantiles; not reporting Monte Carlo SE.
- Using full-sample parameters to simulate "out-of-sample" risk.
- Presenting simulated paths as forecasts or as real historical data — label them `SYNTHETIC`.

**Practical example (procedure).** Estimate a covariance matrix for a multi-asset ETF
portfolio from a training window; simulate 10-day P&L with Student-t shocks; compute 99% VaR
and ES with Monte Carlo SEs; compare with historical-simulation VaR; backtest the VaR on the
holdout with Kupiec and Christoffersen tests (§13).

---

## 12. Portfolio Mathematics

**Financial application.** Converting asset-level estimates into portfolio return, risk and
risk contributions; the core of `portfolio/` and `risk/`.

**Key formulas**
- Portfolio return \(R_p=\mathbf w^\top\mathbf R\); expected return \(\mu_p=\mathbf w^\top\boldsymbol\mu\).
- Variance \(\sigma_p^2=\mathbf w^\top\boldsymbol\Sigma\mathbf w\); two-asset case
  \(w_1^2\sigma_1^2+w_2^2\sigma_2^2+2w_1w_2\rho\sigma_1\sigma_2\).
- Marginal contribution to risk \(MCR=\boldsymbol\Sigma\mathbf w/\sigma_p\); component
  contribution \(CR_i=w_i\,MCR_i\), with \(\sum_iCR_i=\sigma_p\) (Euler decomposition).
- Global minimum variance: \(\mathbf w=\boldsymbol\Sigma^{-1}\mathbf 1/(\mathbf 1^\top\boldsymbol\Sigma^{-1}\mathbf 1)\).
- Tangency (max Sharpe, unconstrained):
  \(\mathbf w\propto\boldsymbol\Sigma^{-1}(\boldsymbol\mu-R_f\mathbf 1)\).
- Equally weighted portfolio variance:
  \(\sigma_p^2=\tfrac1N\bar\sigma^2+\tfrac{N-1}{N}\overline{\operatorname{Cov}}\) — the
  covariance term sets the diversification floor.
- Beta of a portfolio \(\beta_p=\sum w_i\beta_i\); hedge to zero beta with index futures:
  \(n=-\beta_pV_p/(F\cdot\text{multiplier})\).
- Leverage and gross/net exposure: gross \(=\sum|w_i|\), net \(=\sum w_i\).
- Rebalancing drift: \(w_{i,t+1}=w_{i,t}(1+R_{i,t+1})/(1+R_{p,t+1})\).

**Python**
```python
import numpy as np
sig_p = np.sqrt(w @ Sigma @ w)
mcr = Sigma @ w / sig_p; cr = w * mcr               # sums to sig_p (assert in tests)
w_gmv = np.linalg.solve(Sigma, np.ones(N)); w_gmv /= w_gmv.sum()
```

**R**
```r
sig_p <- sqrt(drop(t(w) %*% Sigma %*% w))
w_gmv <- solve(Sigma, rep(1, N)); w_gmv <- w_gmv / sum(w_gmv)
```

**Stata 18**
```stata
mata:
    S = st_matrix("Sigma"); w = st_matrix("w")'
    sigp = sqrt(w' * S * w)
    wg = cholsolve(S, J(rows(S),1,1)); wg = wg / sum(wg)
end
```

**Common mistakes**
- Mixing return frequencies between \(\boldsymbol\mu\) and \(\boldsymbol\Sigma\).
- Forgetting that weights drift between rebalances (and costs are incurred to restore them).
- Treating risk contributions of long–short books as if all weights were positive.
- Using log returns to aggregate across assets (log returns aggregate over time; simple
  returns aggregate across assets).

---

## 13. Risk and Return Measurement

**Financial application.** Every report's metrics table (CLAUDE.md §7) and every risk-engine
limit (CLAUDE.md §8).

**Return measurement**
- Holding-period return; time-weighted return (geometric linking of sub-period returns) for
  strategy evaluation; money-weighted (IRR) when cash flows are investor-driven.
- Annualization: geometric \((1+R_{HP})^{A/T}-1\); log returns sum: \(A\bar r\).

**Risk and risk-adjusted metrics**

| Metric | Formula | Note |
|---|---|---|
| Volatility | \(\sigma\sqrt A\) | assumes no autocorrelation |
| Sharpe | \((\bar R-\bar R_f)/\sigma\cdot\sqrt A\) | use excess returns |
| Sortino | \((\bar R-\tau)/\sigma_{down}\cdot\sqrt A\) | state target \(\tau\) |
| Max drawdown | \(\max_t\big(1-V_t/\max_{s\le t}V_s\big)\) | plus duration & recovery |
| Calmar | annualized return / max drawdown | sample-length dependent |
| Beta | \(\operatorname{Cov}(R_p,R_m)/\operatorname{Var}(R_m)\) | HAC SEs |
| Jensen's alpha | intercept of excess-return regression | net of costs |
| Tracking error | \(\sigma(R_p-R_b)\sqrt A\) | |
| Information ratio | annualized active return / tracking error | |
| Treynor | \((\bar R_p-R_f)/\beta_p\) | |
| M² | \(R_f+SR_p\sigma_m\) | |
| Omega | \(\int_\tau^\infty(1-F)/\int_{-\infty}^\tau F\) | full distribution |
| Turnover | \(\tfrac12\sum_i|w_{i,t}-w_{i,t^-}|\) per rebalance | drives cost |

**Tail risk**
- Historical VaR\(_\alpha\): negative of the \((1-\alpha)\) empirical quantile of P&L.
- Parametric (normal) VaR: \(-(\mu+z_{1-\alpha}\sigma)V\); Cornish–Fisher adjusts \(z\) for
  skew and kurtosis.
- Expected Shortfall: \(ES_\alpha=-E[L\mid L\ \text{beyond}\ VaR_\alpha]\) — coherent
  (sub-additive); VaR is not.
- VaR backtesting: Kupiec proportion-of-failures (unconditional coverage), Christoffersen
  (independence of exceptions), and conditional coverage; ES backtests (e.g. Acerbi–Székely).

**Python** — implement all metrics once, in a tested module (e.g. `python/` metrics), with
explicit `periods_per_year` and `return_type` arguments. Each metric gets a unit test against a
hand-computable `SYNTHETIC` series.

**R**
```r
dd <- 1 - cumprod(1 + r) / cummax(cumprod(1 + r)); max(dd)
quantile(pnl, 0.01)            # historical 99% VaR is -this value
# PerformanceAnalytics would cover most metrics but is not installed (needs approval).
```

**Stata 18**
```stata
gen double V = exp(sum(ln(1 + r)))
gen double peak = V in 1
replace peak = max(peak[_n-1], V) in 2/l
gen double dd = 1 - V/peak
summarize dd
_pctile pnl, p(1)
```

**Common mistakes**
- Annualizing with \(\sqrt{A}\) when returns are serially correlated (use Lo's adjustment or
  compute from lower-frequency returns).
- Comparing Sharpe ratios across different sample periods or frequencies.
- Max drawdown from monthly data understates intramonth drawdowns.
- Reporting gross metrics alone (forbidden by CLAUDE.md §2.5).
- Excluding NO TRADE periods from the denominator (report share of time in NO TRADE).

---

## 14. Optimization Methods

**Financial application.** Portfolio construction, risk budgeting, parameter estimation (MLE),
calibration and execution scheduling.

**Problems and formulas**
- Mean–variance: \(\max_{\mathbf w}\ \mathbf w^\top\boldsymbol\mu-\tfrac\lambda2\mathbf w^\top
  \boldsymbol\Sigma\mathbf w\) subject to budget, long-only, position, sector, turnover and
  leverage constraints.
- With transaction costs: subtract \(\sum_i c_i|w_i-w_i^{prev}|\) (linear) and/or market-impact
  terms \(\propto|\Delta w_i|^{3/2}\).
- Risk parity: choose \(\mathbf w\) so \(CR_i=\sigma_p/N\) for all \(i\); solve
  \(\min\sum_i(w_i(\boldsymbol\Sigma\mathbf w)_i-\sigma_p^2/N)^2\) or the log-barrier form.
- Minimum CVaR (Rockafellar–Uryasev) as a linear program over scenarios.
- Black–Litterman: blend equilibrium returns \(\boldsymbol\Pi=\lambda\boldsymbol\Sigma\mathbf
  w_{mkt}\) with views \(P\boldsymbol\mu=Q+\varepsilon\) to stabilize inputs.
- Maximum likelihood: \(\hat\theta=\arg\max\sum_t\ln f(x_t;\theta)\) (e.g. GARCH, t-fit).
- Robust approaches: shrinkage of \(\boldsymbol\mu\) and \(\boldsymbol\Sigma\), resampled
  efficiency, constraints as regularization, hierarchical risk parity.
- **NO TRADE as a feasible solution:** the optimizer must allow \(\mathbf w=\mathbf w^{prev}\)
  (no change) or cash, and should pick it when expected improvement net of cost is not
  significant or the risk engine vetoes.

**Python**
```python
from scipy.optimize import minimize
cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
bounds = [(0, cfg["max_weight"])] * N
obj = lambda w: -(w @ mu - 0.5 * lam * w @ Sigma @ w - cost(w, w_prev))
res = minimize(obj, w_prev, method="SLSQP", bounds=bounds, constraints=cons)
assert res.success, res.message                 # never use an unconverged solution
# cvxpy (convex modelling) is not installed — requires approval.
```

**R**
```r
optim(par = w0, fn = obj, method = "L-BFGS-B", lower = 0, upper = max_w)
# quadprog / ROI / nloptr are not installed — require approval.
```

**Stata 18**
```stata
mata:
    void obj(todo, w, S, mu, lam, f, g, H) { f = w*mu - 0.5*lam*w*S*w' }
    o = optimize_init(); optimize_init_evaluator(o, &obj())
    optimize_init_argument(o, 1, S); optimize_init_argument(o, 2, mu); optimize_init_argument(o, 3, lam)
    optimize_init_params(o, w0); w = optimize(o)
end
* Stata's optimize() is unconstrained; impose constraints by reparameterization or penalties.
```

**Assumptions and limitations.** Mean–variance optimization is an "error maximizer": it
overweights assets whose expected returns are overestimated. Results are highly sensitive to
\(\boldsymbol\mu\); \(\boldsymbol\Sigma\) is easier to estimate but still noisy.

**Common mistakes**
- Using sample means as \(\boldsymbol\mu\) without shrinkage or views.
- Not checking convergence, constraint satisfaction, or sensitivity to starting values.
- Optimizing on the full sample, then backtesting on the same sample.
- Ignoring turnover and costs in the objective, producing untradable churn.
- Non-convex problems reported as global optima.

---

## 15. Statistical vs. Economic Significance

A result must pass **both** tests before it informs a strategy.

| | Statistical significance | Economic significance |
|---|---|---|
| Question | Is the effect distinguishable from zero given noise? | Is it large enough to matter after costs, risk and capacity? |
| Evidence | t-stat, p-value, CI, multiple-testing adjustment | Net return, net Sharpe, cost drag, capacity, drawdown, implementation feasibility |
| Failure mode | Large samples make trivial effects "significant" | Small samples hide real effects; big gross effects vanish after costs |

**Procedure**
1. Report effect size with a CI, not just a p-value.
2. Translate the effect into money: annualized net return per unit of risk after the cost
   model in `config/`, at realistic size (ADV participation).
3. Compare with a simple benchmark (buy-and-hold, equal weight, 1/N, cash).
4. Check the break-even cost: the per-trade cost at which net alpha reaches zero.
5. State the decision rule in advance; if statistically significant but economically trivial,
   or economically large but statistically fragile, the default is **NO TRADE / further
   research**, not deployment.

Examples of the distinction (described qualitatively — no numbers implied):
- A predictive regression with a highly significant but tiny slope on a very large intraday
  sample may be unexploitable once spreads are paid.
- A factor with an attractive gross Sharpe but very high turnover may be negative net of costs.
- A large average return driven by a handful of extreme days is fragile; check results
  excluding the top/bottom observations.

---

## 16. Validation Procedures

Applies to every model and estimate before it is labeled `VALIDATED` (CLAUDE.md §6–7).

1. **Pre-registration.** Hypothesis, test, metric, \(\alpha\), and success criteria written in
   `research/` before the out-of-sample (OOS) data is examined.
2. **Data split.** Training / validation / untouched holdout, in time order. Walk-forward or
   expanding-window re-estimation. Use purging and embargo when labels overlap.
3. **No look-ahead.** Every transformation (scaling, winsorizing, PCA, model selection) is fit
   on training data only and applied forward. A unit test perturbs future data and asserts past
   outputs are unchanged.
4. **Correct inference.** HAC/robust SEs where appropriate; bootstrap CIs for non-standard
   statistics; multiple-testing adjustment using the recorded number of trials.
5. **Diagnostics.** The §10 checklist on the final *and* rejected specifications.
6. **Robustness.** Sub-periods, regimes, alternative universes, parameter perturbations,
   alternative estimators (OLS vs robust; sample vs shrunk covariance), cost stress (≥2×).
7. **Cross-language reconciliation.** Key estimates replicated in R and/or Stata from the same
   Parquet snapshot; differences within a documented tolerance (e.g. coefficients agree to a
   relative tolerance stated in the test; SEs may differ by small-sample corrections — document
   which corrections each tool applies).
8. **Benchmark comparison.** Against naive forecasts (historical mean, random walk) and simple
   portfolios; formal forecast comparison (Diebold–Mariano / Clark–West).
9. **Known-answer tests.** Each estimator recovers parameters from seeded `SYNTHETIC` data
   generated with known truth (e.g. simulate AR(1) with known \(\phi\); assert the estimate lies
   within tolerance).
10. **Decision.** Pass ⇒ `VALIDATED`; fail ⇒ `REJECTED` with reasons recorded; ambiguous ⇒
    remain at current status, conclusion "insufficient evidence".

---

## 17. Reproducibility Requirements

- **Code, not prose.** Each figure in a report traces to a function/script path and commit.
- **Data snapshot.** Inputs read from `data/processed/` or `data/market/` Parquet with recorded
  file hashes; never from ad-hoc downloads inside an analysis script.
- **Seeds.** One seed in the run config, passed explicitly to `numpy.random.default_rng`,
  `set.seed()` and Stata `set seed`; recorded in the run manifest.
- **Configuration.** Window lengths, lags, \(\alpha\), cost assumptions, annualization factors
  and bootstrap settings live in `config/` YAML, not in code.
- **Environment.** Record Python, R and Stata versions and package versions in the manifest.
- **Logs.** R scripts and Stata do-files run non-interactively and write logs
  (`log using ..., replace text` in Stata; `sink()` or `Rscript ... > log` in R).
- **Determinism checks.** A test reruns the analysis and asserts identical outputs.
- **Failed runs kept.** Rejected specifications and their results are retained with the reason.

Run manifest minimum fields: `run_id`, `timestamp_utc`, `git_commit`, `config_path` + hash,
`data_inputs` (path + hash), `seed`, `software_versions`, `status_label`, `n_variants_tried`.

---

## 18. Tool Availability in CQTI (checked 2026-12-04; re-check before relying on it)

| Need | Available now | Would need approval to install |
|---|---|---|
| Python core stats | numpy, scipy, pandas, statsmodels, scikit-learn, numba | — |
| Python GARCH / bootstrap | statsmodels (mean models only) | `arch` |
| Python convex optimization | `scipy.optimize` | `cvxpy` |
| Python panel / IV | statsmodels (basic) | `linearmodels` |
| R | base R 4.4.2 incl. `stats`, `MASS`, `boot`, `nlme`, `mgcv` (not on PATH) | `sandwich`, `lmtest`, `rugarch`, `urca`, `tseries`, `vars`, `strucchange`, `PerformanceAnalytics`, `quadprog`, `arrow`, `duckdb`, `renv` |
| Stata 18 | installation not located on this machine | user-written commands (e.g. `kpss`) via `ssc` |

If a needed tool is unavailable: propose it with a reason and wait for approval (CLAUDE.md §4),
or use an available alternative and note the substitution in the report.

---

## 19. Analyst Checklist (copy into each analysis)

- [ ] Hypothesis and success criteria pre-registered; status label set
- [ ] Data snapshot path and hash recorded; survivorship and point-in-time issues stated
- [ ] Return type, frequency and annualization stated
- [ ] Assumptions of the chosen method listed and tested
- [ ] Diagnostics run (§10) and saved
- [ ] Robust/HAC inference used where needed; number of trials recorded; multiple-testing adjusted
- [ ] Out-of-sample evaluation done on untouched data
- [ ] Economic significance assessed net of costs (§15)
- [ ] Cross-language reconciliation for key estimates (where tools are available)
- [ ] Seeds, config and manifest saved; reproducibility test passes
- [ ] Conclusion states uncertainty and allows "insufficient evidence" / NO TRADE
- [ ] No number in the write-up that was not produced by executed code
