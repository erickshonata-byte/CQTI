---
name: market-regime-analysis
description: CQTI quantitative trading framework skill for market regime analysis. Use when classifying or forecasting market states — bull, bear, sideways and transitional regimes, volatility regimes, trend and macro-indicator regimes — with rule-based classifiers, Hidden Markov Models / Markov-switching models, clustering or change-point methods, and when validating regime labels or conditioning strategies and risk limits on regimes, in Python, R or Stata 18. Enforces filtered (real-time) probabilities only, no look-ahead labels, no fabricated regime statistics, and NO TRADE when the regime is ambiguous.
---

# Market Regime Analysis — CQTI Quantitative Trading Framework

**Framework layer:** state estimation (feeds strategies, portfolio construction and the risk engine).
**CFA foundations:** `quantitative-methods` (§7 time series, §9 heteroskedasticity),
`economics` (§2 business cycles, §10 regimes and nowcasting), `portfolio-management` (§5 allocation).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. Define *why* a regime matters for the hypothesis (e.g. "momentum is less profitable after
   high-volatility bear states") before building a classifier.
2. Choose the simplest classifier that answers the question (rules → HMM → richer models).
3. Estimate on training data only; produce **filtered** regime probabilities at each decision
   time using information up to that time.
4. Validate regime labels (stability, persistence, economic distinctness) and the *usefulness*
   of conditioning (out-of-sample, net of costs).
5. Regime outputs are inputs to strategies and the risk engine; an ambiguous regime maps to a
   defined conservative action (reduce risk or NO TRADE).

### Hard rules (CLAUDE.md §2)

- Never quote regime durations, transition probabilities or "regime returns" not computed by
  code on documented data.
- Regime labels used for trading must be computable in real time. Labels drawn with hindsight
  (e.g. "the 20% drawdown that defines a bear market" known only after the trough) are
  descriptive only.
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(S_t\in\{1,\dots,K\}\) | latent regime at \(t\) |
| \(P=[p_{ij}]\) | transition matrix, \(p_{ij}=P(S_t=j\mid S_{t-1}=i)\) |
| \(\xi_{t\mid t}\) | filtered probabilities (info up to \(t\)) |
| \(\xi_{t\mid T}\) | smoothed probabilities (full sample — **never** for signals) |
| \(\sigma_t\) | conditional volatility estimate |
| \(DD_t\) | drawdown from running peak |

---

## 1. Bull, Bear, Sideways and Transitional Regimes

**Concept.** Regimes are persistent states in which return distributions (mean, volatility,
correlation, trend persistence) differ. Common labels:
- **Bull:** positive drift, moderate volatility, positive trend persistence.
- **Bear:** negative drift, elevated volatility, rising correlations.
- **Sideways (range-bound):** drift near zero relative to volatility; mean-reverting behaviour.
- **Transitional:** classifier probabilities are split (no state dominates) or rules disagree —
  the honest label is "uncertain".

**Rule-based real-time classifiers (transparent baselines)**
- Trend + drawdown rule: bull if \(P_t>MA_{200}\) and \(DD_t>-d_1\); bear if \(P_t<MA_{200}\)
  and \(DD_t<-d_2\); otherwise sideways/transitional (thresholds in config, fixed ex ante).
- Trend-strength rule: \(TS_t=\frac{\ln P_t-\ln P_{t-n}}{\sigma_t\sqrt n}\); \(|TS_t|<c\) ⇒ sideways.
- Directional-turning-point dating (Pagan–Sossounov / Bry–Boschan style) identifies peaks and
  troughs **ex post** — useful for describing history, not for signals, because a turning
  point is confirmed only after the fact.

**Python**
```python
import numpy as np, pandas as pd
def rule_regime(px: pd.Series, cfg) -> pd.Series:
    ma = px.rolling(cfg["ma_len"]).mean()
    dd = px / px.cummax() - 1
    r = np.log(px).diff(); vol = r.rolling(cfg["vol_len"]).std()
    ts = (np.log(px) - np.log(px.shift(cfg["ts_len"]))) / (vol * np.sqrt(cfg["ts_len"]))
    lab = pd.Series("transitional", index=px.index)
    lab[(px > ma) & (dd > -cfg["bull_dd"]) & (ts > cfg["ts_c"])] = "bull"
    lab[(px < ma) & (dd < -cfg["bear_dd"]) & (ts < -cfg["ts_c"])] = "bear"
    lab[ts.abs() <= cfg["ts_c"]] = "sideways"
    return lab.where(ma.notna())          # undefined during warm-up
```
All inputs are trailing; the label at \(t\) uses closes up to \(t\) and is acted on at \(t+1\).

**R**
```r
ma <- stats::filter(px, rep(1/n, n), sides = 1); dd <- px / cummax(px) - 1
```

**Stata 18**
```stata
tsset date
tssmooth ma ma200 = px, window(199 1 0)
gen double peak = px in 1
replace peak = max(peak[_n-1], px) in 2/l
gen double dd = px/peak - 1
```

**Failure conditions.** Rules lag turning points by construction; whipsaw near thresholds;
thresholds tuned on history overfit.

---

## 2. Hidden Markov Models and Markov-Switching Models

**Concept.** Returns are generated by a latent Markov chain: \(r_t\mid S_t=k\sim N(\mu_k,\sigma_k^2)\)
(or Student-t), with transition matrix \(P\). Estimation by maximum likelihood via the
EM (Baum–Welch) algorithm or direct optimization; the Hamilton filter gives
\(\xi_{t\mid t}\). Expected duration of state \(k\): \(1/(1-p_{kk})\).

**Hamilton filter (one step)**
\(\xi_{t\mid t-1}=P^\top\xi_{t-1\mid t-1}\);
\(\xi_{t\mid t}=\frac{\xi_{t\mid t-1}\odot\eta_t}{\mathbf 1^\top(\xi_{t\mid t-1}\odot\eta_t)}\),
\(\eta_{t,k}=f(r_t\mid S_t=k)\).

**Model choices**
- \(K\) (2–3 typical) chosen by BIC **and** interpretability on training data.
- Switching mean, variance, or both; multivariate HMMs (returns + volatility + credit spread).
- Time-varying transition probabilities (TVTP) driven by observable covariates.

**Python** (statsmodels; `hmmlearn` not installed — approval required)
```python
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
def fit_ms(r_train, k=2, seed_starts=10):
    best = None
    for s in range(seed_starts):                 # multiple starts: likelihood is multimodal
        np.random.seed(cfg["seed"] + s)
        m = MarkovRegression(r_train, k_regimes=k, trend="c", switching_variance=True)
        res = m.fit(search_reps=20, disp=False)
        if best is None or res.llf > best.llf: best = res
    return best
res = fit_ms(r_train)
p_filt = res.filtered_marginal_probabilities    # usable in real time
# res.smoothed_marginal_probabilities uses future data: descriptive only
```
To produce out-of-sample filtered probabilities, run the filter forward with **fixed training
parameters** (or refit on an expanding window at each re-estimation date).

**R** (base-R Hamilton filter; `depmixS4`, `MSwM` need approval)
```r
ham_filter <- function(r, mu, sig, P, xi0) {
  K <- length(mu); xi <- matrix(NA, length(r), K); prev <- xi0
  for (t in seq_along(r)) { pred <- drop(t(P) %*% prev); eta <- dnorm(r[t], mu, sig)
    post <- pred * eta; xi[t, ] <- post / sum(post); prev <- xi[t, ] }
  xi }
```

**Stata 18**
```stata
tsset date
mswitch dr r if train, states(2) switchvar(sigma)
estat transition
estat duration
predict double pf1 pf2, pr          // filtered (default); do not use smoothed for signals
```

**Assumptions and limitations.** Markov (memoryless) switching; distribution within each state
correctly specified; parameters stable across the sample. **Label switching:** state numbering
is arbitrary — order states by fitted variance or mean and assert the ordering in tests.

**Failure conditions.** Degenerate solutions (one state captures a few outliers); probabilities
that flip daily (low persistence); refits that reassign meaning to states.

---

## 3. Volatility Regimes

**Concept.** Volatility is persistent and clusters; volatility level is the most robust regime
dimension and drives risk scaling. Measures: realized volatility, GARCH conditional volatility
(`volatility-modelling`), implied volatility indices, cross-sectional dispersion.

**Classifiers**
- Expanding-window percentile: \(q_t=\hat F_{t-1}(\sigma_t)\); low/normal/high via fixed cut-offs.
- Two-state switching-variance model (§2).
- Implied–realized spread regimes (stress when implied ≫ realized or term structure inverts).

**Python**
```python
vol = r.rolling(21).std() * np.sqrt(252)
pct = vol.expanding(min_periods=cfg["min_hist"]).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
vol_regime = pd.cut(pct, [-0.01, cfg["low_q"], cfg["high_q"], 1.01], labels=["low", "normal", "high"])
```

**R / Stata 18.** Expanding percentiles via loops (`sapply(seq_along(v), ...)`) / `rangestat`
(user-written, approval) or a Mata loop; switching-variance via `mswitch dr r, switchvar(sigma)`.

**Failure conditions.** Full-sample percentiles (look-ahead); vol regimes that change only after
the damage is done (use faster estimators — EWMA — for risk control).

---

## 4. Trend and Macroeconomic Indicators

**Concept.** Regimes can be defined from observables: trend (price vs moving averages, time-series
momentum sign), credit (spread level/change), rates (curve slope), macro (growth and inflation
direction, see `economics` §2–3, §10), liquidity (funding spreads), breadth (share of stocks above
their moving average).

**Composite regime score**
\(Z_t=\sum_jw_j\,z_{j,t}\), \(z_{j,t}=\frac{x_{j,t}-\bar x_{j,1:t-1}}{s_{j,1:t-1}}\) (expanding
standardization), weights fixed ex ante (equal weights are a defensible default).

**Growth × inflation quadrants:** sign of 6-month change in a growth composite × sign of change in
an inflation composite → four macro regimes; macro inputs aligned by **release date** with
vintage data.

**Implementation.** Python as-of joins (`economics` §11); Stata/R used for descriptive regime
statistics and conditional regressions: \(r_{t+1}=a+\sum_kb_k\mathbf 1[S_t=k]+\varepsilon\) with HAC SEs.

**Failure conditions.** Revised macro data; too many indicators (overfit); regime definitions
chosen after inspecting returns.

---

## 5. Regime Classification and Validation

**Is the regime real and useful?**
1. **Distinctness:** do return distributions differ across regimes? Test means/variances with
   HAC/bootstrapped inference; regimes that differ only in-sample are not regimes.
2. **Persistence:** average duration ≫ rebalance interval; otherwise regime-conditioned trading
   becomes churn.
3. **Real-time stability:** compare labels from the expanding-window (real-time) classifier with
   full-sample labels — the **revision rate** of labels quantifies hindsight dependence.
4. **Detection delay:** lag between ex-post turning points and real-time regime switches.
5. **Out-of-sample usefulness:** does conditioning improve a strategy's risk-adjusted net
   performance vs the unconditioned version? Use the same costs and the same untouched holdout.
6. **Multiple testing:** every regime definition and threshold tried is a variant (trial log).

**Metrics**
- Classification agreement vs a reference (Cohen's \(\kappa\)); confusion matrix.
- Probabilistic forecasts of next-period state: Brier score, log score.
- Regime-conditional Sharpe with bootstrap CIs (block bootstrap within regimes is tricky:
  bootstrap the whole series and recompute labels).

**Python**
```python
from sklearn.metrics import cohen_kappa_score, brier_score_loss
revision_rate = (labels_realtime != labels_fullsample).mean()
```

**Stata 18**
```stata
kap label_rt label_full
tabulate label_rt label_full
```

---

## 6. Theoretical Model vs. Executable Trading Logic

| Layer | Theoretical model | Executable logic in CQTI |
|---|---|---|
| State | Latent \(S_t\), parameters \(\theta\) | Filtered \(\xi_{t\mid t}\) from training-fixed or expanding-window parameters |
| Decision | Optimal policy given state | Mapping table in `config/`: regime → exposure multiplier / strategy on-off |
| Ambiguity | Probabilities | If \(\max_k\xi_{t\mid t,k}<\text{conf\_min}\) ⇒ "transitional" ⇒ conservative action / NO TRADE |
| Timing | Instantaneous | Label at close \(t\) acted on at \(t+1\) open or later |
| Authority | — | Risk engine may tighten limits in stress regimes; regimes never loosen limits beyond the mandate |

Regime logic never places orders; it changes target exposures that pass through `risk/` and
simulated `execution/`.

---

## 7. Validation and Reproducibility

- Known-answer tests: simulate a two-state Markov chain with known \(P,\mu,\sigma\) (seeded,
  `SYNTHETIC`); assert parameter recovery within tolerance and filter correctness.
- Look-ahead test: perturb future returns; past filtered probabilities and rule labels unchanged.
- Label-ordering test (no label switching across refits).
- Record: model spec, \(K\), starting values/seeds, estimation windows, thresholds, refit schedule,
  software versions (run manifest, CLAUDE.md §11).

## 8. Integration with Other CQTI Skills

- `momentum-strategies` / `mean-reversion`: regime-conditioned activation (trend in persistent
  regimes; mean reversion in sideways/low-vol regimes) — tested, not assumed.
- `volatility-modelling`: supplies conditional volatility for vol regimes.
- `portfolio-optimization`: regime-dependent covariance / exposure scaling.
- `quantitative-risk-management`: stress-regime limit tightening, scenario selection.
- `quantitative-backtesting`: walk-forward refits; regime-split performance reporting.
- `economics`, `quantitative-methods`: macro data discipline, inference.

## 9. Tool Availability (checked 2026-12-04)

Python: statsmodels (`MarkovRegression`, `MarkovAutoregression`), scikit-learn (GaussianMixture,
KMeans — note clustering ignores time ordering), numpy/pandas. Not installed (approval):
`hmmlearn`, `ruptures` (change points). R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); `MSwM` not installed. Stata 18 (not located): `mswitch` built in.

## 10. Checklist

- [ ] Purpose of regime conditioning stated before modelling
- [ ] Only filtered/real-time labels used in signals; smoothed labelled descriptive
- [ ] States ordered/identified consistently across refits
- [ ] Persistence and detection delay measured
- [ ] Usefulness tested out-of-sample net of costs; variants logged
- [ ] Transitional/ambiguous state mapped to conservative action or NO TRADE

## 11. Regime Switching as a Strategy

A regime can be real and still be useless for trading, because it is recognized late and few switches happen. Before building one:

1. Choose the action per regime first (full, half, cash). 2. Count switches: under about 20 there is too little evidence, whatever the Sharpe ratio.
3. Ask for a confirmation of a few days, and count it as a variant. 4. Compare with a constant position of the **same average size**. A rule that is 80% invested must beat 80% held all the time.

```python
import pandas as pd

def confirmed(label, days=3):
    """Change regime only after `days` equal labels in a row. Uses past labels only."""
    run = label.groupby((label != label.shift()).cumsum()).cumcount() + 1
    return label.where(run >= days).ffill()

def against_same_size(returns, exposure, cost):
    """Rule against a constant position of the same average size. exposure is decided at t and earns from t+1.
    The average is known only afterwards, so this is a fair comparison and not a strategy."""
    x = exposure.shift(1).fillna(0.0)
    return pd.DataFrame({"rule": x * returns - cost * x.diff().abs().fillna(x.abs()), "constant": x.mean() * returns})
```

## 12. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- Four rules for leaving US stocks in a bad regime, from 2019: none helps. Best: volatility rule, Sharpe 0.99 against 0.87, range of the gap -0.46 to +0.72, deepest fall -13% against -34% (`research/market_regimes/RESULTS.md`).
- Regime-conditioned funds 0.57 against 0.55; regime-switched mix 0.85 against 0.77 for 60/40. Not supported (`research/strategy_lab/RESULTS.md`).
- Use regimes to describe conditions and to choose stress tests. Code: `models/market_regimes.py`, `python/cqti/research/regime.py`.
