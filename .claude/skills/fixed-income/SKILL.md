---
name: fixed-income
description: CQTI's fixed income framework (CFA topic area: Fixed Income). Use when research involves bond characteristics and pricing, yield measures, yield curves and term-structure models (bootstrapping, Nelson–Siegel, PCA, short-rate models), duration and convexity, interest-rate risk (key-rate DV01, scenario analysis), credit analysis, default risk (structural and reduced-form models, spreads, recovery), fixed-income portfolio management, or bond strategies (carry, roll-down, curve trades, immunization) — in Python, R or Stata 18. Enforces correct day-count/accrual conventions, no fabricated yields or spreads, and NO TRADE when evidence is insufficient.
---

# Fixed Income — CQTI Research Framework

**CFA topic area:** Fixed Income (links: Economics, Derivatives, Corporate Issuers, Portfolio
Management, Quantitative Methods).
**Status of this document:** methodology guidance. It contains no market data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

1. State the hypothesis (e.g. "curve carry predicts excess bond returns net of costs").
2. Identify instruments, conventions (day count, compounding, settlement), and data sources.
3. Price and compute risk with tested functions that reproduce known textbook-style cases on
   `SYNTHETIC` bonds before touching real data.
4. Backtest with bond/futures cost models (bid–ask by sector/maturity, roll costs, financing).
5. Pass positions through the risk engine (DV01, spread duration, liquidity limits).

### Hard rules (inherited from CLAUDE.md §2)

- Never invent yields, prices, spreads, ratings, default rates or recovery rates.
- State day-count and compounding conventions for every rate; never compare rates with
  different conventions without conversion.
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(c, F, m\) | annual coupon rate, face value, coupons per year |
| \(y\) | yield to maturity (stated annual, \(m\)-period compounding) |
| \(z(t)\) | spot (zero) rate for maturity \(t\); \(d(t)\) discount factor |
| \(f(t_1,t_2)\) | forward rate between \(t_1\) and \(t_2\) |
| \(D_{mac}, D_{mod}, C\) | Macaulay duration, modified duration, convexity |
| \(PD, LGD, RR\) | probability of default, loss given default, recovery rate |
| \(s\) | credit spread |

---

## 1. Bond Characteristics and Valuation

**Theory and financial application.** A bond's value is the PV of its promised cash flows
discounted by the appropriate rates. Features (callable, putable, sinking fund, floating,
inflation-linked, convertible, seniority, covenants) change cash flows and risk. Correct
pricing underlies every return series CQTI computes for bonds.

**Key formulas**
- Price (on coupon date): \(P=\sum_{k=1}^{N}\frac{cF/m}{(1+y/m)^k}+\frac{F}{(1+y/m)^N}\).
- With spot rates: \(P=\sum_kCF_k\,d(t_k)\), \(d(t)=(1+z(t)/m)^{-mt}\) or \(e^{-z(t)t}\).
- Between coupons: full (dirty) price \(=PV\) at settlement; clean price \(=\) full − accrued
  interest, \(AI=\frac{cF}{m}\cdot\frac{\text{days since last coupon}}{\text{days in period}}\)
  under the stated day count (Actual/Actual, 30/360, Actual/360, Actual/365F).
- Current yield \(=cF/P\); yield to call/worst; floater discount margin; real yield on
  inflation-linked bonds.
- Total return over horizon \(h\): coupon + reinvestment + price change (including roll-down).
- Callable bond value \(=\) straight bond − call option (value with a lattice; see
  `derivatives`); option-adjusted spread (OAS) is the spread making model value = price.

**Practical example (procedure).** Price a set of `SYNTHETIC` bonds with known answers to test
the pricer; then, for a government bond dataset with documented conventions, compute clean/dirty
prices from quoted yields and reconcile against quoted prices; report reconciliation errors.

**Python**
```python
import numpy as np
from scipy.optimize import brentq
def bond_price(y, c, F, m, n_periods, accrual_frac=0.0):
    """Full price at settlement; accrual_frac = fraction of current period elapsed."""
    k = np.arange(1, n_periods + 1) - accrual_frac
    cf = np.full(n_periods, c * F / m); cf[-1] += F
    return np.sum(cf / (1 + y / m) ** k)
def ytm(price_full, c, F, m, n_periods, accrual_frac=0.0):
    return brentq(lambda y: bond_price(y, c, F, m, n_periods, accrual_frac) - price_full, -0.05, 1.0)
```
Day-count calendars should be implemented once in `python/` and unit-tested per convention.
(`QuantLib` would provide conventions and calendars but is not installed — requires approval.)

**R**
```r
bond_price <- function(y, c, F, m, n, a = 0) { k <- 1:n - a; cf <- rep(c*F/m, n); cf[n] <- cf[n] + F; sum(cf/(1+y/m)^k) }
uniroot(function(y) bond_price(y, c, F, m, n) - p, c(-0.05, 1))$root
```

**Stata 18.** Pricing mechanics belong in Python/R. Stata is appropriate for panel analysis of
bond returns/spreads (e.g. spread determinants regressions); Mata can replicate a pricer for
cross-checks.

**Assumptions and limitations.** YTM assumes reinvestment at the same yield and holding to
maturity; it is a summary of the price, not an expected return. Quoted corporate bond prices
may be stale or matrix-priced.

**Common mistakes**
- Mixing clean and dirty prices.
- Wrong day count or settlement lag.
- Treating YTM of a defaultable bond as its expected return.
- Ignoring embedded options when computing duration.

---

## 2. Yield Curves and Term Structure

**Theory and financial application.** The term structure maps maturity to yield. Spot curves
discount cash flows; forward curves embed market expectations plus term premia. Theories:
pure expectations, liquidity preference, preferred habitat/segmentation. Level, slope and
curvature (first three principal components) explain most curve variation. Curve shape is an
input to macro regimes (see the economics domain) and to carry/roll-down strategies.

**Key formulas**
- Bootstrapping: solve sequentially \(P_n=\sum_{k<n}CF_kd(t_k)+CF_nd(t_n)\) for \(d(t_n)\).
- Forward rate (annual compounding): \((1+z_2)^{t_2}=(1+z_1)^{t_1}(1+f(t_1,t_2))^{t_2-t_1}\);
  continuous: \(f=\frac{z_2t_2-z_1t_1}{t_2-t_1}\).
- Par yield: coupon that prices the bond at par: \(c_n=\frac{m(1-d(t_n))}{\sum_kd(t_k)}\).
- Nelson–Siegel: \(z(t)=\beta_0+\beta_1\frac{1-e^{-t/\lambda}}{t/\lambda}+\beta_2\left(\frac{1-e^{-t/\lambda}}{t/\lambda}-e^{-t/\lambda}\right)\);
  Svensson adds a second hump term.
- Short-rate models: Vasicek \(dr=\kappa(\theta-r)dt+\sigma dW\) (closed-form zero prices,
  rates can be negative); CIR \(dr=\kappa(\theta-r)dt+\sigma\sqrt rdW\); Hull–White (fits the
  initial curve).
- Term premium: yield − expected average short rate (model-dependent, not observable).

**Practical example (procedure).** Fit Nelson–Siegel daily to government par yields from a
documented source (e.g. official central-bank/treasury publications); extract level/slope/
curvature; compare with PCA factors from yield changes; test whether slope predicts next-period
excess returns of a duration-matched bond portfolio, out-of-sample.

**Python**
```python
import numpy as np
from scipy.optimize import least_squares
def ns(t, b0, b1, b2, lam):
    x = t / lam; h = (1 - np.exp(-x)) / x
    return b0 + b1 * h + b2 * (h - np.exp(-x))
fit = least_squares(lambda p: ns(tenors, *p) - yields, x0=cfg["ns_x0"],
                    bounds=([-1, -1, -1, 0.05], [1, 1, 1, 30]))
from sklearn.decomposition import PCA
pca = PCA(n_components=3).fit(dy_train)          # fit on training window only
```

**R**
```r
ns <- function(t, b) { x <- t/b[4]; h <- (1-exp(-x))/x; b[1] + b[2]*h + b[3]*(h-exp(-x)) }
fit <- optim(x0, function(b) sum((ns(tenors, b) - y)^2), method = "L-BFGS-B", lower = c(-1,-1,-1,0.05), upper = c(1,1,1,30))
prcomp(dy_train, scale. = FALSE)
```

**Stata 18**
```stata
nl (y = {b0} + {b1}*((1-exp(-t/{lam}))/(t/{lam})) + {b2}*((1-exp(-t/{lam}))/(t/{lam}) - exp(-t/{lam}))), initial(b0 0.03 b1 -0.01 b2 0.01 lam 2)
pca dy_*  if train
```

**Assumptions and limitations.** Fitted curves smooth through idiosyncratic bonds (on-the-run
premia, specialness); NS can be unstable when \(\lambda\) is free — fix or constrain it and
document. Forward rates are not unbiased forecasts when term premia vary.

**Common mistakes**
- Treating forwards as forecasts of future spot rates.
- Fitting PCA on the full sample including the test period.
- Mixing par, spot and forward rates in one regression without labelling.

---

## 3. Duration and Convexity

**Theory and financial application.** Duration measures first-order price sensitivity to
yield changes; convexity the second-order effect. Used for hedging, risk limits (DV01) and
attributing returns.

**Key formulas**
- Macaulay: \(D_{mac}=\frac{1}{P}\sum_kt_k\frac{CF_k}{(1+y/m)^{mt_k}}\).
- Modified: \(D_{mod}=D_{mac}/(1+y/m)\); \(\frac{\Delta P}{P}\approx-D_{mod}\Delta y+\tfrac12C(\Delta y)^2\).
- Effective (for embedded options / curve shifts):
  \(D_{eff}=\frac{P_--P_+}{2P_0\Delta y}\), \(C_{eff}=\frac{P_-+P_+-2P_0}{P_0(\Delta y)^2}\).
- DV01 (PVBP) \(=D_{mod}\times P\times0.0001\) (per unit of face as defined).
- Key-rate durations: bump individual curve points; sum ≈ effective duration.
- Portfolio duration \(\approx\sum_iw_iD_i\) (market-value weights; exact only for parallel
  shifts of a flat curve).
- Money duration hedge ratio: \(h=-DV01_{position}/DV01_{hedge}\).

**Practical example (procedure).** Compute analytical and effective durations for a `SYNTHETIC`
bond set (unit tests); then compute key-rate DV01s of a portfolio of government bonds and the
futures hedge ratios that neutralize each bucket; evaluate hedge effectiveness out-of-sample
(variance reduction of hedged P&L).

**Python**
```python
def eff_duration_convexity(price_fn, y0, dy=1e-4):
    p0, pm, pp = price_fn(y0), price_fn(y0 - dy), price_fn(y0 + dy)
    return (pm - pp) / (2 * p0 * dy), (pm + pp - 2 * p0) / (p0 * dy ** 2)
```

**R**
```r
eff <- function(f, y0, dy = 1e-4) { p0 <- f(y0); pm <- f(y0-dy); pp <- f(y0+dy)
  c(dur = (pm-pp)/(2*p0*dy), conv = (pm+pp-2*p0)/(p0*dy^2)) }
```

**Stata 18.** Not the natural tool for pricing; use it to regress realized bond returns on
\(-D\Delta y\) and \(\tfrac12C\Delta y^2\) to test the approximation empirically.

**Common mistakes**
- Using modified duration for callable bonds or MBS (use effective/OAS duration).
- Sign errors and unit confusion (per 100 face vs per position; bp vs %).
- Assuming parallel shifts when hedging curve risk.

---

## 4. Credit Analysis

**Theory and financial application.** Credit analysis judges an issuer's ability and
willingness to pay: capacity (cash flow, leverage, coverage), collateral, covenants, character
(governance), and conditions (industry/macro). In CQTI, credit metrics inform corporate bond
and equity strategies (distress risk), and spreads are an input to risk regimes.

**Key formulas**
- Leverage: Debt/EBITDA, net debt/EBITDA, FFO/debt; coverage EBIT/interest, EBITDA/interest.
- Spread decomposition: \(s\approx PD\times LGD+\text{liquidity premium}+\text{risk premium}\).
- Expected loss \(EL=PD\times LGD\times EAD\).
- Credit spread duration: \(\Delta P/P\approx-D_{spread}\Delta s\).
- Rating transition matrices \(M\); multi-period \(M^n\) (Markov assumption).

**Practical example (procedure).** Build issuer-level leverage and coverage from point-in-time
fundamentals (`financial-statement-analysis`), map to bond spreads by date, and test whether
model-implied credit quality relative to spread (cheap/rich) predicts excess returns over
duration-matched Treasuries, net of bond trading costs.

**Implementation.** Python for data merging and models; Stata/R for spread-determinant panel
regressions:
```stata
xtset issuer_id month
xtreg spread lev cov vol_eq size i.rating i.month, fe vce(cluster issuer_id)
```

**Assumptions and limitations.** Ratings are lagging and through-the-cycle; spreads include
liquidity and risk premia, not only expected loss. Corporate bond price data are often sparse
and stale.

**Common mistakes**
- Treating ratings as point-in-time PDs.
- Using equity-level leverage ratios for issuers with complex group structures without
  adjustment (subsidiary vs holdco debt, structural subordination).
- Ignoring that bond liquidity collapses in stress.

---

## 5. Default Risk

**Theory and financial application.** Two model families. **Structural** (Merton): default when
asset value falls below debt; equity is a call on assets. **Reduced-form**: default is a random
event with hazard intensity \(\lambda(t)\) calibrated to spreads. Used to estimate PDs, price
credit-risky instruments, and build distress signals.

**Key formulas**
- Merton: \(E=V N(d_1)-De^{-rT}N(d_2)\), \(d_{1,2}=\frac{\ln(V/D)+(r\pm\tfrac12\sigma_V^2)T}{\sigma_V\sqrt T}\);
  \(\sigma_E E=N(d_1)\sigma_VV\). Distance to default \(DD=\frac{\ln(V/D)+(\mu-\tfrac12\sigma_V^2)T}{\sigma_V\sqrt T}\);
  \(PD=N(-DD)\) (risk-neutral if \(\mu=r\)).
- Hazard rate: survival \(S(t)=e^{-\int_0^t\lambda(u)du}\); constant \(\lambda\):
  \(s\approx\lambda(1-RR)\) (credit triangle).
- CDS par spread equates PV of premium leg and protection leg.
- Cumulative PD from annual \(PD\): \(1-(1-PD)^n\).
- Hazard models for default prediction (Shumway): discrete-time logit with time-varying
  covariates.

**Practical example (procedure).** Solve the Merton system (two equations, two unknowns \(V\),
\(\sigma_V\)) monthly for each firm using equity market cap, equity volatility and a default point
(e.g. short-term debt + ½ long-term debt, documented); compute DD; test DD-sorted equity
portfolios and DD as a predictor of defaults in a hazard logit.

**Python**
```python
from scipy.stats import norm
from scipy.optimize import fsolve
def merton_solve(E, sE, D, r, T):
    def eqs(x):
        V, sV = x
        d1 = (np.log(V / D) + (r + 0.5 * sV**2) * T) / (sV * np.sqrt(T)); d2 = d1 - sV * np.sqrt(T)
        return [V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2) - E, norm.cdf(d1) * sV * V - sE * E]
    sol, info, ier, msg = fsolve(eqs, [E + D, sE * E / (E + D)], full_output=True)
    if ier != 1: return (np.nan, np.nan)          # never use an unconverged solution
    return tuple(sol)
```

**R**
```r
library(stats)
merton <- function(E, sE, D, r, T) optim(c(E+D, sE*E/(E+D)), function(x) { V <- x[1]; s <- x[2]
  d1 <- (log(V/D)+(r+s^2/2)*T)/(s*sqrt(T)); d2 <- d1 - s*sqrt(T)
  (V*pnorm(d1)-D*exp(-r*T)*pnorm(d2)-E)^2 + (pnorm(d1)*s*V-sE*E)^2 })$par
```

**Stata 18**
```stata
logit default_next12 dd lev ni_ta exret sigma rsize i.year if train, vce(cluster firm_id)
predict double pd_hat if test, pr
lroc if test
```

**Assumptions and limitations.** Merton assumes lognormal assets, a single debt maturity and
default only at maturity; default point choice is ad hoc. Default events are rare — class
imbalance and few events make estimates noisy.

**Common mistakes**
- Defining default from delisting without distinguishing mergers from failures.
- Evaluating classifiers with accuracy on imbalanced data (use AUC, Brier, calibration).
- Using risk-neutral PDs as real-world PDs.

---

## 6. Interest Rate Risk

**Theory and financial application.** Rate risk includes level, slope and curvature risk,
reinvestment risk, basis risk (hedge vs position), and volatility risk for optionable bonds.
Measured with DV01/key-rate DV01, scenario analysis, and rate VaR.

**Key formulas**
- Scenario P&L: full revaluation \(P(z+\Delta z)-P(z)\) for curve scenarios (parallel ±,
  steepener, flattener, twist, historical episodes).
- Rate VaR via PCA: simulate factor shocks \(\Delta z=Q\,\Delta F\), revalue.
- Duration gap (asset–liability): \(D_A-\frac{L}{A}D_L\).
- Horizon matching: Macaulay duration = investment horizon immunizes against a parallel shift.

**Practical example (procedure).** For a model bond portfolio, compute key-rate DV01s and P&L
under predefined scenarios stored in `config/` (including historical shocks recomputed from
data, not typed in); compare parametric PCA VaR with historical-simulation VaR; backtest
exceedances.

**Implementation.** Full revaluation in Python using the curve and pricer functions; R/Stata
cross-check VaR backtests (Kupiec) per `quantitative-methods` §13.

**Common mistakes**
- Linear (duration-only) approximation for large shocks.
- Scenario sets that omit non-parallel shifts.
- Ignoring negative/low-rate floors in rate models.

---

## 7. Fixed-Income Portfolio Management

**Theory and financial application.** Mandates range from liability-driven (immunization, cash
flow matching, LDI) to benchmark-relative total return (index replication, enhanced indexing,
active). Return decomposition: carry (coupon + roll-down), rate changes, spread changes,
currency, and residual.

**Key formulas**
- Return decomposition: \(R\approx\underbrace{y\,\Delta t}_{\text{carry}}+\underbrace{(-D\Delta y_{roll})}_{\text{roll-down}}-D\Delta y_{mkt}-D_s\Delta s+\tfrac12C\Delta y^2\).
- Immunization conditions: PV(assets) ≥ PV(liabilities), matched money duration, asset
  convexity ≥ liability convexity (single liability).
- Contribution to duration \(=w_iD_i\); spread duration contribution analogous.
- Tracking: match key-rate durations, sector/quality weights, issuer concentration.

**Practical example (procedure).** Decompose historical returns of a Treasury index-like
portfolio (built from data) into carry, roll-down, curve and convexity components each month;
verify components sum to total return within tolerance; report residuals.

**Implementation.** Python attribution module with a reconciliation test (components sum to
total); R/Stata regressions of returns on component proxies.

**Common mistakes**
- Ignoring financing (repo) cost when measuring carry of levered positions.
- Attribution components that don't reconcile.
- Index replication that ignores bond liquidity and minimum lot sizes.

---

## 8. Bond Portfolio Strategies

**Theory and financial application.** Systematic fixed-income strategies: duration timing,
curve trades (steepener/flattener, butterflies), carry and roll-down, value (real yield vs
inflation expectations), cross-country bond momentum, credit-quality factors, and futures-based
implementations. Bond futures are cheaper to trade; cheapest-to-deliver (CTD) dynamics and
roll matter (see `derivatives`).

**Key formulas**
- Duration-neutral steepener: \(w_{2y}DV01_{2y}=w_{10y}DV01_{10y}\).
- Butterfly: long wings, short body with DV01-neutral and (optionally) cash-neutral weights.
- Carry of a futures position ≈ (bond yield − repo rate) adjusted for CTD; roll-down from the
  fitted curve.
- Signal example: \(carry_t+\text{rolldown}_t\) ranked across maturities or countries.

**Practical example (procedure).** Construct a cross-country government bond futures strategy
ranking on carry + roll-down computed from each market's fitted curve; DV01-weight positions;
include futures roll costs and bid–ask; test out-of-sample and examine behavior in rate-shock
episodes.

**Implementation.** Python strategies module; continuous futures built with documented roll rules
(no back-adjustment look-ahead); risk engine limits DV01 per country and total.

**Common mistakes**
- Back-adjusted futures series built using future roll gaps without care (affects levels-based
  signals).
- Ignoring that carry strategies are short volatility / crash-prone.
- Comparing cash bond and futures returns without financing adjustment.

---

## 9. Theoretical Frameworks vs. Empirical Evidence

| Framework | Empirical claim to re-test |
|---|---|
| Expectations hypothesis | Forward rates contain time-varying term premia (Fama–Bliss, Cochrane–Piazzesi evidence) |
| Merton structural model | DD-based distress predictors; "distress puzzle" in equity returns |
| Credit triangle / reduced form | Credit spread puzzle: spreads exceed expected losses |
| Immunization | Exact only for parallel shifts; effectiveness is empirical |
| Carry | Carry premia across asset classes; crash risk |

---

## 10. Integration with CQTI Architecture

| Component | Role |
|---|---|
| `data/market/` | Yield curves, bond and futures prices with conventions, roll calendars |
| `models/` | Pricers, curve fitting, duration/convexity, Merton/hazard models, OAS (lattice) |
| `strategies/` | Curve, carry, credit signals; NO TRADE when curve fit fails or data stale |
| `portfolio/` | DV01-neutral construction, immunization, LDI optimization |
| `risk/` | Key-rate DV01, spread-duration, scenario and VaR limits; veto authority |
| `backtesting/` | Accrued interest, coupons, financing, roll, bond/futures costs |
| `R/`, `stata/` | Curve-fit cross-checks, panel spread regressions, hazard models |

---

## 11. Validation Procedures

1. **Known-answer pricing tests** on `SYNTHETIC` bonds (par bond prices at par; zero-coupon
   duration = maturity; convexity positive for option-free bonds).
2. **Convention tests** per day-count and settlement rule.
3. **Curve-fit diagnostics:** pricing errors by maturity; parameter stability; no-arbitrage
   checks (positive discount factors, decreasing \(d(t)\)).
4. **Attribution reconciliation:** components sum to total within tolerance.
5. **Hedge effectiveness out-of-sample.**
6. **Default model validation:** out-of-time AUC, Brier score, calibration plots.
7. **Cross-language** reconciliation of pricers and fits.

## 12. Reproducibility Requirements

Curve snapshots and fit parameters stored per date; conventions and roll rules versioned;
solver tolerances and starting values in config; run manifest per CLAUDE.md §11.

## 13. Tool and Data Availability (checked 2026-12-26)

- Python: numpy, scipy, pandas, statsmodels, scikit-learn available; `QuantLib` not installed
  (approval required for conventions/calendars).
- Stored: US Treasury and FRED yields and credit spreads (`python/cqti/intelligence/official.py`). No bond-level or CDS
  dataset; licensed vendors must be approved. `yfinance` bond ETF prices are not a
  substitute for bond-level data.
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); `termstrc`, `YieldCurve`, `RQuantLib` not installed (need approval); Stata 18 not located.

## 14. Analyst Checklist

- [ ] Conventions (day count, compounding, settlement) documented and tested
- [ ] Clean vs dirty prices handled; accrued interest correct
- [ ] Embedded options use effective/OAS measures
- [ ] Curve fits validated; forwards not treated as forecasts
- [ ] Financing, roll and bid–ask costs included
- [ ] Risk measured by key rates and scenarios, not parallel duration alone
- [ ] Default models validated out-of-time with calibration
- [ ] Conclusion allows "insufficient evidence" / NO TRADE
