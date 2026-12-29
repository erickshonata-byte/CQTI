---
name: statistical-arbitrage
description: CQTI quantitative trading framework skill for statistical arbitrage. Use when researching or implementing cointegration (Engle–Granger, Johansen), pairs trading (distance, cointegration, copula approaches), spread construction, hedge-ratio estimation (OLS, total least squares, rolling, Kalman filter), stationarity testing of spreads, and market-neutral / factor-neutral long–short portfolios, in Python, R or Stata 18. Research and simulation only. Enforces out-of-sample pair selection, correct critical values, borrow and cost modelling, no fabricated results, and NO TRADE when relationships break.
---

# Statistical Arbitrage — CQTI Quantitative Trading Framework

**Framework layer:** models (`models/`) + signals (`strategies/`) + neutral construction (`portfolio/`).
**CFA foundations:** `quantitative-methods` (§5 covariance, §6 regression, §8 unit roots),
`equity-investments` (§1 microstructure, §9 long–short), `portfolio-management` (§4 factor models).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

"Arbitrage" here is a misnomer: statistical arbitrage bears real risk (relationship breakdown,
crowding, liquidity). It is never risk-free.

---

## 0. How to Use This Skill

1. Define the economic link (same industry and drivers, dual listings, ETF vs basket, share
   classes, futures calendar spreads). Purely data-mined pairs need much stronger evidence.
2. **Formation period:** select pairs and estimate hedge ratios on training data only.
3. **Trading period:** apply fixed (or rolling, pre-specified) parameters forward.
4. Model costs for both legs, borrow fees and availability, and execution non-simultaneity.
5. Construct market/factor-neutral books; risk engine applies; NO TRADE when spreads lose
   stationarity or borrow is unavailable.

### Hard rules (CLAUDE.md §2)

No invented pair statistics or returns. Selection must not use trading-period data. Examples are
procedures only. No live orders.

### Notation

| Symbol | Meaning |
|---|---|
| \(y_t, x_t\) | log prices of the two legs |
| \(\beta\) | hedge ratio; \(\alpha\) intercept |
| \(s_t=y_t-\beta x_t-\alpha\) | spread |
| \(z_t\) | spread z-score (see `mean-reversion`) |
| \(\mathbf p_t\) | vector of log prices; \(\Pi=\alpha\beta^\top\) VECM matrix |

---

## 1. Cointegration

**Concept.** Non-stationary series \(y_t,x_t\sim I(1)\) are cointegrated if some combination
\(y_t-\beta x_t\) is \(I(0)\). They share a common stochastic trend; deviations revert.
Correlation ≠ cointegration: highly correlated returns can produce diverging prices, and
cointegrated prices can have modest return correlation.

**Tests**
- **Engle–Granger (two-step):** (1) OLS \(y_t=\alpha+\beta x_t+u_t\); (2) ADF on \(\hat u_t\) using
  **Engle–Granger / MacKinnon cointegration critical values** (more negative than standard DF
  values because \(\beta\) is estimated). Result depends on which variable is dependent.
- **Johansen:** VECM \(\Delta\mathbf p_t=\Pi\mathbf p_{t-1}+\sum_{j}\Gamma_j\Delta\mathbf p_{t-j}+\varepsilon_t\);
  rank of \(\Pi\) = number of cointegrating vectors (trace and max-eigenvalue tests). Handles
  baskets (> 2 assets) and is symmetric in variables.
- Error-correction speeds (\(\alpha\) loadings) indicate which leg adjusts.

**Python**
```python
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
t_stat, p_eg, crit = coint(y_train, x_train, trend="c", autolag="AIC")   # EG with MacKinnon p-values
joh = coint_johansen(P_train, det_order=0, k_ar_diff=cfg["k"])
trace_stats, trace_crit = joh.lr1, joh.cvt          # compare rank by rank
```

**R** (`urca::ca.jo` needs approval; base-R Engle–Granger step 1 only)
```r
u <- resid(lm(y ~ x)); PP.test(u)   # NOTE: PP.test uses standard critical values — not valid for EG; use Python/Stata p-values
```

**Stata 18**
```stata
tsset t
varsoc y x if train
vecrank y x if train, trend(constant) lags(`p')
vec y x if train, rank(1) lags(`p')
* Engle–Granger with correct critical values: user-written 'egranger' (approval)
```

**Failure conditions.** Structural breaks (mergers, index changes, business-model shifts);
low power on short windows; multiple-testing explosion when screening thousands of pairs.

---

## 2. Pairs Trading

**Approaches**
- **Distance method:** normalize prices to 1 at formation start; choose pairs minimizing sum of
  squared deviations \(SSD=\sum_t(\tilde P^A_t-\tilde P^B_t)^2\); trade when normalized spread
  exceeds \(k\) formation-period st. devs.
- **Cointegration method:** pairs passing EG/Johansen on formation data; trade z-score of the
  cointegrating spread.
- **Copula method:** model dependence of returns with a copula; trade when conditional
  probabilities \(P(U\le u\mid V=v)\) are extreme.
- **Factor-residual method:** regress returns on factors; trade mean reversion of cumulative
  residuals (Avellaneda–Lee style s-scores) — generalizes pairs to baskets.

**Pair-selection multiple testing.** Screening \(M\) candidate pairs at \(\alpha\) yields about
\(\alpha M\) false positives. Controls: restrict to economically linked candidates; FDR control;
require stability across sub-windows; validate on a later formation period.

**Python**
```python
def ssd_pairs(norm_px: pd.DataFrame, top_k: int):
    cols = norm_px.columns; out = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            out.append((((norm_px[cols[i]] - norm_px[cols[j]])**2).sum(), cols[i], cols[j]))
    return sorted(out)[:top_k]
```
For large universes, restrict candidates within industry to keep \(M\) small and meaningful.

**R / Stata 18.** Distance computations via matrix operations (R `dist()` on normalized prices);
Stata loops over candidate pairs with `regress` + residual tests (log every test run).

---

## 3. Spread Construction

**Choices (state them in config)**
- Log-price spread \(s_t=\ln P^A_t-\beta\ln P^B_t-\alpha\) (hedge in value terms; ratio of
  dollar exposures \(\beta\)).
- Price-level spread \(P^A_t-\beta P^B_t\) (hedge in share terms).
- Ratio spread \(\ln(P^A_t/P^B_t)\) (\(\beta=1\) imposed).
- Basket spread from Johansen eigenvector \(\mathbf v^\top\mathbf p_t\).
- Dividend/corporate-action adjusted prices for both legs; currency-converted at synchronous times
  for cross-listed pairs.

**Dollar implementation of a log spread.** Long 1 unit of spread ⇒ long \(V\) dollars of A, short
\(\beta V\) dollars of B (rebalance as prices move; that rebalancing has costs).

**Failure conditions.** Asynchronous closes (different exchanges) create spurious reversion;
splits/dividends unadjusted in one leg; using adjusted prices whose adjustments were made later
(re-adjusted history) without recording vintage.

---

## 4. Hedge Ratios

**Estimators**
- OLS \(\hat\beta=\frac{\operatorname{Cov}(y,x)}{\operatorname{Var}(x)}\) — asymmetric; attenuated if \(x\) is noisy.
- Total least squares / orthogonal regression — symmetric in the two legs.
- Rolling OLS (window \(n\)) — adaptive, noisy.
- Return-based (minimum variance) \(h^*=\operatorname{Cov}(\Delta y,\Delta x)/\operatorname{Var}(\Delta x)\).
- **Kalman filter** (time-varying \(\beta_t\)):
  observation \(y_t=\alpha_t+\beta_tx_t+\varepsilon_t\), \(\varepsilon_t\sim N(0,R)\);
  state \([\alpha_t,\beta_t]^\top=[\alpha_{t-1},\beta_{t-1}]^\top+\eta_t\), \(\eta_t\sim N(0,Q)\).
  The one-step prediction error \(e_t\) and its variance \(F_t\) give a natural z-score
  \(e_t/\sqrt{F_t}\). \(Q,R\) estimated on training data (MLE) or fixed in config.

**Python (Kalman filter, predict-then-update; uses only past info for \(e_t\))**
```python
def kalman_hedge(y, x, q, r, beta0=(0.0, 1.0), P0=1.0):
    th = np.array(beta0, float); P = np.eye(2) * P0; Q = np.eye(2) * q
    e_out, F_out, b_out = [], [], []
    for yt, xt in zip(y, x):
        P = P + Q                                    # predict
        H = np.array([1.0, xt]); e = yt - H @ th; F = H @ P @ H + r
        K = P @ H / F; th = th + K * e; P = P - np.outer(K, H) @ P   # update
        e_out.append(e); F_out.append(F); b_out.append(th[1])
    return np.array(e_out), np.array(F_out), np.array(b_out)
```
\(e_t\) uses the state **before** observing \(y_t\); trading decisions on \(e_t\) execute at \(t+1\).

**R**
```r
b_ols <- coef(lm(y ~ x))[2]
tls <- prcomp(cbind(x, y)); b_tls <- tls$rotation[2,1] / tls$rotation[1,1]
```

**Stata 18**
```stata
regress y x if train
rolling _b, window(`n') saving(roll_beta, replace): regress y x
```
Time-varying \(\beta\) in Stata: `sspace` can express a time-varying-parameter regression, but the
specification is non-trivial and untested here. Use the Python Kalman filter as primary and
cross-check against `rolling` OLS betas.

**Failure conditions.** Overly adaptive hedge ratios absorb the very deviations you want to
trade (spread looks stationary by construction); unstable \(\beta\) implies large rebalancing
costs.

---

## 5. Stationarity Testing of Spreads

- Formation: EG/Johansen with correct critical values; ADF + KPSS on the spread; half-life within
  budget (`mean-reversion` §5).
- Trading period monitoring (pre-specified): rolling ADF p-value, rolling half-life, spread
  volatility vs formation; breaching thresholds ⇒ close and suspend pair (NO TRADE).
- Structural-break checks (Zivot–Andrews / Chow at known events).
- Note: rolling re-tests on overlapping windows are not independent; use them as monitors, not
  as fresh hypothesis tests.

---

## 6. Market-Neutral Strategies

**Neutrality types**
- Dollar neutral: \(\sum_iw_i=0\).
- Beta neutral: \(\sum_iw_i\beta_i=0\).
- Sector/industry neutral: \(\sum_{i\in g}w_i=0\) for each group \(g\).
- Factor neutral: \(\mathbf B^\top\mathbf w=\mathbf 0\) for style factors (risk model from
  `portfolio-management` §4).

**Construction.** Aggregate many pair/basket signals into one book; solve for weights closest to
the raw signal subject to neutrality, gross, position and liquidity limits:
\(\min_{\mathbf w}\|\mathbf w-\mathbf w^{sig}\|^2\) s.t. \(\mathbf B^\top\mathbf w=0\) (closed form:
project out factor exposures \(\mathbf w=(I-\mathbf B(\mathbf B^\top\mathbf B)^{-1}\mathbf B^\top)\mathbf w^{sig}\)).

**Python**
```python
def neutralize(w_sig, B):
    """Remove exposures to columns of B (e.g. market beta, sectors) by projection."""
    return w_sig - B @ np.linalg.lstsq(B, w_sig, rcond=None)[0]
```

**R / Stata 18.** `resid(lm(w_sig ~ B - 1))` in R; Stata `regress w_sig b1 b2 ..., noconstant` then
`predict, resid` per date.

**Risks.** Crowding (many funds hold similar spreads → correlated unwinds); short squeezes and
recalls; leverage; liquidity evaporation; residual factor exposures (e.g. hidden value/momentum).

---

## 7. Theoretical Model vs. Executable Trading Logic

| Layer | Theory | CQTI executable logic |
|---|---|---|
| Relationship | Cointegration / common trend | Formation-period tests with correct critical values + economic link |
| Hedge | Known \(\beta\) | Estimated \(\hat\beta\) (fixed or filtered), rebalancing costs modelled |
| Signal | Spread reverts to mean | z-score/Kalman innovation state machine (`mean-reversion` §6) |
| Portfolio | Riskless combination | Neutralized book with residual risk; borrow constraints |
| Monitoring | Stable parameters | Pre-specified break monitors ⇒ suspend pair (NO TRADE) |
| Authority | — | Risk engine: gross/net, sector, crowding, liquidity, short-availability; veto |

---

## 8. Validation and Reproducibility

- Known-answer: simulate cointegrated pairs (common random walk + OU spread, seeded `SYNTHETIC`);
  tests recover \(\beta\) and detect cointegration; simulate independent random walks to measure
  false-positive rate of the selection pipeline (should match nominal \(\alpha\) per test).
- Strict formation/trading separation; rolling formation windows; no pair selected using future data.
- Survivorship: include delisted stocks; delisting in a pair is a loss event to model.
- Costs: both legs, spread, impact, borrow fee (time-varying), financing; non-simultaneous fill
  slippage.
- Robustness: entry thresholds, formation length, hedge estimator, universe restrictions; 2× costs;
  sub-periods. Deflated Sharpe with full count of pairs/variants tested.
- Manifest: candidate list, tests run (with p-values), selection rules, parameters, seeds.

## 9. Integration with Other CQTI Skills

`mean-reversion` (spread trading rules, OU, half-life) · `factor-investing` (residual construction,
neutrality) · `portfolio-optimization` (neutral book construction) · `quantitative-backtesting`
(formation/trading split, borrow) · `quantitative-risk-management` (crowding, gap, liquidity risk) ·
`market-regime-analysis` (suspend in stress regimes if tested) · `quantitative-methods` (§8 tests).

## 10. Tool Availability (checked 2026-12-04)

Python: statsmodels (`coint`, `coint_johansen`, VECM, state space), numpy, pandas. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`)
(`urca`, `tseries`, `egcm`, `copula` not installed, need approval; without them R lacks correct EG critical values).
Stata 18 not located (`vecrank`, `vec`, `sspace` built in; `egranger` user-written). No
borrow-fee dataset ingested — borrow costs must be modelled conservatively and disclosed.

## 11. Checklist

- [ ] Economic link documented; candidate set restricted ex ante
- [ ] Formation and trading periods strictly separated
- [ ] Cointegration tested with correct critical values; multiple testing controlled
- [ ] Hedge-ratio method and rebalancing costs specified
- [ ] Neutrality constraints verified; residual factor exposures reported
- [ ] Borrow, financing, both-leg costs included
- [ ] Break monitors defined; broken pair ⇒ NO TRADE

## 12. From Pairs to a Portfolio

One pair rarely trades often enough to prove anything. Statistical arbitrage works, if at all, through **many small, unrelated bets**.

1. Group by a real link (same product, same input, parent and subsidiary). 2. Choose pairs on the formation window only. 3. Correct for every pair screened.
4. Trade the next window. 5. Give each spread equal risk and cap each shared name. 6. Drop a pair when its link breaks, by a rule written beforehand.

```python
import numpy as np

def independent_bets(spread_returns):
    """Effective number of separate bets, from eigenvalues of the correlation matrix. 20 pairs can be 4 bets."""
    ev = np.linalg.eigvalsh(np.corrcoef(np.asarray(spread_returns, dtype=float), rowvar=False))
    return float(ev.sum() ** 2 / (ev ** 2).sum())

def trades_needed(mean, sd, t=3.0):
    """Independent trades needed before an average result of `mean` with spread `sd` reaches a t value of `t`."""
    return int(np.ceil((t * sd / mean) ** 2))
```

Causes of a broken pair: takeover, new regulation, index change, different debt. A wide spread may be information, not an opportunity.

## 13. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- XOM against XLE: out-of-sample Sharpe -0.35 (-0.43 at double costs), only 4 trading days. REJECTED, too little activity to test (`docs/PROJECT_STATUS.md`).
- XLE holds XOM, so this pair compares a stock partly with itself. Choose separate companies next time.
- A fair test needs many stocks including dead ones, and borrowing fees. CQTI has neither. Code: `strategies/stat_arb.py`.
