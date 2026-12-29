---
name: derivatives
description: CQTI's derivatives framework (CFA topic area: Derivatives). Use when research involves forwards and futures (cost-of-carry, basis, roll, continuous contracts), options and option pricing (binomial, Black–Scholes–Merton, Black-76, implied volatility, volatility surfaces), put–call parity and no-arbitrage checks, swaps (interest rate, currency, equity, credit default), hedging strategies, Greeks and risk sensitivities, derivatives valuation, or derivatives risk management (margin, counterparty, model risk) — in Python, R or Stata 18. Simulation and research only: no live order submission. Enforces no fabricated prices or volatilities, explicit model assumptions, and NO TRADE when evidence is insufficient.
---

# Derivatives — CQTI Research Framework

**CFA topic area:** Derivatives (links: Fixed Income, Equity Investments, Alternative
Investments, Portfolio Management, Quantitative Methods).
**Status of this document:** methodology guidance. It contains no market data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

1. State the hypothesis (e.g. "the variance risk premium is positive after costs, with
   controllable tail risk") and the economic rationale (who pays for insurance and why).
2. Specify contract terms precisely: underlying, multiplier, expiry, settlement, exercise
   style, margining.
3. Implement pricing/Greeks in tested functions validated against no-arbitrage identities and
   known closed-form cases on `SYNTHETIC` inputs.
4. Backtest with option/futures-specific frictions (wide spreads, roll, margin, early exercise,
   assignment) — simulation only.
5. Risk engine evaluates Greeks, scenario losses and margin; NO TRADE is valid.

### Hard rules (inherited from CLAUDE.md §1–2)

- No live trading, no broker connections, no live credentials. `execution/` is simulated only.
- Never invent option prices, implied volatilities, futures prices or Greeks; compute them from
  documented data with tested code.
- Model prices are model outputs under stated assumptions, not observed prices.
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(S, K, T\) | spot, strike, time to expiry (years) |
| \(r, q\) | continuously compounded risk-free rate, dividend/convenience yield |
| \(\sigma\) | volatility; \(\sigma_{imp}\) implied volatility |
| \(F_{0,T}\) | forward/futures price for delivery at \(T\) |
| \(c, p\) (\(C,P\)) | European (American) call and put |
| \(N(\cdot)\) | standard normal CDF |

---

## 1. Forward and Futures Contracts

**Theory and financial application.** Forwards are bilateral agreements; futures are
exchange-traded, standardized and marked to market daily with margin. No-arbitrage
(cost-of-carry) links forward prices to spot, financing, income and storage. For CQTI, futures
are efficient instruments for systematic strategies (trend, carry, hedging) and their basis
contains information (carry, convenience yield, funding stress).

**Key formulas**
- Cost of carry: \(F_{0,T}=S_0e^{(r-q)T}\) (continuous income/convenience yield \(q\));
  with storage cost \(u\): \(F_{0,T}=S_0e^{(r+u-y)T}\).
- Discrete dividends: \(F_{0,T}=(S_0-PV(D))e^{rT}\).
- Value of a long forward at \(t\): \(V_t=(F_{t,T}-F_{0,T})e^{-r(T-t)}\).
- Basis \(=S_t-F_{t,T}\); annualized carry/roll yield \(\approx\ln(F_{near}/F_{far})/(T_{far}-T_{near})\).
- FX forward (covered interest parity): \(F=S\,e^{(r_d-r_f)T}\); deviations = cross-currency basis.
- Futures vs forwards: equal under deterministic rates; differ when rates correlate with the
  underlying (convexity adjustment, e.g. Eurodollar/SOFR futures vs FRAs).
- Optimal hedge ratio (minimum variance): \(h^*=\rho\,\sigma_S/\sigma_F\); contracts
  \(N=h^*Q_S/(Q_F)\).

**Practical example (procedure).** Construct continuous futures series for a set of commodity and
index contracts with documented roll rules (e.g. roll N days before expiry, ratio vs difference
adjustment); compute annualized roll yield from the front two contracts on each date; test
whether roll yield predicts next-month excess returns cross-sectionally, net of roll costs.

**Python**
```python
import numpy as np
def roll_yield(f_near, f_far, t_near, t_far):
    """Annualized log carry from two contract prices; positive = backwardation."""
    return np.log(f_near / f_far) / (t_far - t_near)
def mv_hedge_ratio(ds, df_):          # changes, training window only
    c = np.cov(ds, df_); return c[0, 1] / c[1, 1]
```
Continuous-contract builder belongs in `python/` with tests: roll dates deterministic, returns
computed within the same contract on roll days (no artificial jumps).

**R**
```r
ry <- log(f_near / f_far) / (t_far - t_near)
h <- coef(lm(ds ~ df_))[2]
```

**Stata 18**
```stata
tsset date
regress ds dfut if train
newey ret_fwd roll_yield if train, lag(`L')
```

**Assumptions and limitations.** Carry pricing assumes frictionless borrowing/shorting; storage
constraints make commodity forwards deviate. Continuous-contract construction choices change
measured returns.

**Common mistakes**
- Computing returns across a roll as if the contract were continuous (fake jumps).
- Using back-adjusted price **levels** as inputs to level-based signals.
- Ignoring margin cash yield when computing futures total return (collateral return).
- Forgetting contract multiplier and FX conversion.

---

## 2. Options and Option Pricing

**Theory and financial application.** Options give the right, not obligation, to buy (call) or
sell (put). Value is derived by replication or risk-neutral expectation. Pricing models allow
implied volatility extraction, Greeks for hedging, and relative-value research (rich/cheap
volatility, skew, term structure).

**Key formulas**
- Payoffs: \(c_T=\max(S_T-K,0)\), \(p_T=\max(K-S_T,0)\).
- Bounds: \(\max(S_0e^{-qT}-Ke^{-rT},0)\le c\le S_0e^{-qT}\); \(C\ge c\); \(P\ge p\).
- Binomial (CRR): \(u=e^{\sigma\sqrt{\Delta t}}\), \(d=1/u\), \(\pi=\frac{e^{(r-q)\Delta t}-d}{u-d}\);
  value by backward induction; American: \(V=\max(\text{exercise},\ e^{-r\Delta t}[\pi V_u+(1-\pi)V_d])\).
- Black–Scholes–Merton: \(c=S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2)\),
  \(p=Ke^{-rT}N(-d_2)-S_0e^{-qT}N(-d_1)\),
  \(d_1=\frac{\ln(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt T}\), \(d_2=d_1-\sigma\sqrt T\).
- Black-76 (options on futures): \(c=e^{-rT}[F N(d_1)-K N(d_2)]\), \(d_1=\frac{\ln(F/K)+\sigma^2T/2}{\sigma\sqrt T}\).
- Implied volatility: \(\sigma_{imp}\) solving \(\text{Model}(\sigma)=\text{Market price}\)
  (monotone in \(\sigma\); use bracketing root-finder).
- Monte Carlo for path-dependent payoffs (see `quantitative-methods` §11); Longstaff–Schwartz
  for American features.
- Variance swap fair strike (replication): \(K_{var}\approx\frac{2e^{rT}}{T}\left[\int_0^{F}\frac{P(K)}{K^2}dK+\int_F^\infty\frac{C(K)}{K^2}dK\right]\).

**Practical example (procedure).** From end-of-day option chains (documented source), filter
quotes (non-zero bid, spread limits, no-arbitrage violations removed and counted), compute
implied volatilities using mid prices and forward-implied rates/dividends from put–call parity,
build a surface per date, and track ATM IV, 25-delta skew and term slope.

**Python**
```python
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
def bsm(S, K, T, r, q, sigma, call=True):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T)); d2 = d1 - sigma * np.sqrt(T)
    if call: return S * np.exp(-q*T) * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    return K * np.exp(-r*T) * norm.cdf(-d2) - S * np.exp(-q*T) * norm.cdf(-d1)
def implied_vol(price, S, K, T, r, q, call=True, lo=1e-4, hi=5.0):
    lb = max(S*np.exp(-q*T) - K*np.exp(-r*T), 0) if call else max(K*np.exp(-r*T) - S*np.exp(-q*T), 0)
    if price <= lb: return np.nan                   # below intrinsic: no IV, flag the quote
    return brentq(lambda s: bsm(S, K, T, r, q, s, call) - price, lo, hi)
def crr_american(S, K, T, r, q, sigma, n, call=False):
    dt = T / n; u = np.exp(sigma*np.sqrt(dt)); d = 1/u; p = (np.exp((r-q)*dt) - d) / (u - d)
    ST = S * u**np.arange(n, -1, -1) * d**np.arange(0, n+1)
    V = np.maximum(ST - K, 0) if call else np.maximum(K - ST, 0)
    for i in range(n - 1, -1, -1):
        ST = ST[:-1] / u
        V = np.maximum(np.exp(-r*dt) * (p*V[:-1] + (1-p)*V[1:]), (ST - K) if call else (K - ST))
    return V[0]
```

**R**
```r
bsm <- function(S,K,T,r,q,s,call=TRUE){ d1 <- (log(S/K)+(r-q+s^2/2)*T)/(s*sqrt(T)); d2 <- d1-s*sqrt(T)
  if (call) S*exp(-q*T)*pnorm(d1)-K*exp(-r*T)*pnorm(d2) else K*exp(-r*T)*pnorm(-d2)-S*exp(-q*T)*pnorm(-d1) }
iv <- function(p, S, K, T, r, q, call = TRUE)
  uniroot(function(s) bsm(S, K, T, r, q, s, call) - p, c(1e-4, 5))$root   # check p > intrinsic first
```

**Stata 18.** Option pricing is not a natural Stata task; Mata can replicate BSM for
cross-checks. Stata is appropriate for panel regressions of option returns or IV changes on
characteristics.

**Assumptions and limitations.** BSM assumes constant volatility, lognormal prices, continuous
hedging, no transaction costs — contradicted by observed smiles and jumps. American options
require numerical methods. End-of-day option quotes are often non-synchronous with the
underlying close.

**Common mistakes**
- Using last-trade prices instead of bid/ask mid (or ignoring the spread entirely).
- Ignoring dividends and early exercise for American equity options.
- Using a single volatility across strikes and maturities.
- Annualization errors in \(T\) (calendar vs trading days — state the convention).

---

## 3. Put–Call Parity

**Theory and financial application.** For European options on the same underlying, strike and
expiry: \(c-p=S_0e^{-qT}-Ke^{-rT}\) (or \(e^{-rT}(F-K)\)). It is a model-free no-arbitrage
relation. Uses: data-quality checks; extracting implied forwards, dividends and borrow costs;
synthetic positions (synthetic long stock = long call + short put + bond).

**Key formulas**
- Implied forward: \(F=K+e^{rT}(c-p)\) at the strike minimizing \(|c-p|\).
- American bounds: \(S_0-K\le C-P\le S_0-Ke^{-rT}\) (no dividends).
- Parity deviation \(\epsilon=c-p-(S_0e^{-qT}-Ke^{-rT})\) — compare to bid–ask width before
  calling it mispricing.
- Implied borrow rate from parity on hard-to-borrow stocks.

**Practical example (procedure).** For each date and expiry, estimate the implied forward from
near-ATM put–call pairs; derive the implied dividend/borrow yield; flag strikes violating parity
by more than the combined bid–ask spread as data errors (quarantine, count, report).

**Implementation.** Python vectorized over chains; R/Stata used only for statistical analysis of
deviations (e.g. regress deviations on borrow-fee proxies).

**Common mistakes**
- Applying European parity to American options without bounds.
- Treating deviations inside the bid–ask spread as arbitrage.
- Non-synchronous prices creating spurious violations.

---

## 4. Swaps

**Theory and financial application.** A swap exchanges cash-flow streams. Interest rate swaps
(fixed vs floating), currency swaps (exchange principal and coupons), equity and total return
swaps, and credit default swaps. Valued as a portfolio of bonds or a strip of forwards. Swap
rates form a benchmark curve; swap spreads carry funding/credit information.

**Key formulas**
- Par swap rate (single curve): \(s=\frac{1-d(T_n)}{\sum_{i=1}^n\alpha_id(T_i)}\), accrual
  fraction \(\alpha_i\).
- Multi-curve: discount with OIS curve \(d^{OIS}\), project floating with forward curve:
  \(s=\frac{\sum_j\alpha_jf_jd^{OIS}(T_j)}{\sum_i\alpha_id^{OIS}(T_i)}\).
- Value to fixed payer: \(V=PV_{float}-PV_{fixed}\); annuity/PV01 \(A=\sum\alpha_id(T_i)\);
  \(\Delta V\approx A\,(s_{new}-s_{old})\cdot N\).
- Currency swap: \(V=B_{dom}-S\cdot B_{for}\) (domestic currency).
- CDS: premium leg \(=s\sum\alpha_iS(T_i)d(T_i)\) (+ accrued on default); protection leg
  \(=(1-RR)\int d(t)\,dQ(t)\). Par spread equates them.

**Practical example (procedure).** Bootstrap a discount curve from OIS quotes and a projection
curve from term-rate instruments (documented source); price a `SYNTHETIC` swap to verify it is at
par at inception; compute PV01 and key-rate sensitivities; evaluate swap-spread mean reversion as
a hypothesis.

**Implementation.** Python with curve and pricer modules (shared with `fixed-income`). `QuantLib`
would supply calendars/conventions but is not installed (approval required).

**Common mistakes**
- Single-curve pricing in a post-2008 multi-curve world.
- Ignoring payment calendars, stubs and day counts.
- Treating swap spreads as pure credit spreads.
- Ignoring counterparty/collateral terms (CSA) in valuation.

---

## 5. Hedging Strategies

**Theory and financial application.** Hedging reduces exposure to unwanted risks: beta hedges
with index futures, duration hedges with bond futures, FX hedges with forwards, delta/gamma/vega
hedges with options, tail hedges with OTM puts or variance products, and protective structures
(protective put, collar, covered call). Hedging has costs (premium, carry, basis risk) that must
be measured.

**Key formulas**
- Beta hedge: \(N=(\beta_{target}-\beta_p)\frac{V_p}{F\cdot mult}\).
- Duration hedge: \(N=\frac{(D_{target}-D_p)V_p}{D_{CTD}\,P_{CTD}\cdot mult/CF_{CTD}}\) (conversion
  factor \(CF\)).
- Delta-neutral: hold \(-\Delta\) units of underlying per option; gamma-neutral requires a second
  option.
- Hedge effectiveness \(=1-\operatorname{Var}(\text{hedged})/\operatorname{Var}(\text{unhedged})\).
- Collar payoff: long stock + long put \(K_1\) + short call \(K_2\).
- Discrete delta-hedging P&L ≈ \(\tfrac12\Gamma S^2(\sigma_{realized}^2-\sigma_{imp}^2)\Delta t\)
  summed over rebalances (gamma P&L), plus costs.

**Practical example (procedure).** Simulate a delta-hedged short ATM option position on historical
data: price with the observed IV at each rebalance, hedge daily at the close-to-next-open price,
include option and underlying spreads; compare realized P&L with the gamma P&L approximation; study
sensitivity to rebalance frequency.

**Implementation.** Python event loop in `backtesting/`; R/Stata for regression of hedged P&L on
realized–implied variance spread.

**Common mistakes**
- Hedging with in-sample hedge ratios evaluated in-sample.
- Ignoring basis risk (hedge instrument ≠ exposure).
- Ignoring that tail hedges have negative carry most of the time — evaluate over full cycles.

---

## 6. Greeks and Risk Sensitivities

**Key formulas (BSM, with dividend yield \(q\))**
- Delta: \(\Delta_c=e^{-qT}N(d_1)\), \(\Delta_p=e^{-qT}(N(d_1)-1)\).
- Gamma: \(\Gamma=\frac{e^{-qT}n(d_1)}{S\sigma\sqrt T}\) (same for calls and puts).
- Vega: \(\nu=Se^{-qT}n(d_1)\sqrt T\) (per 1.00 vol; divide by 100 per vol point).
- Theta (call): \(-\frac{Se^{-qT}n(d_1)\sigma}{2\sqrt T}-rKe^{-rT}N(d_2)+qSe^{-qT}N(d_1)\) (per year).
- Rho (call): \(KTe^{-rT}N(d_2)\).
- Second order: vanna \(\partial\Delta/\partial\sigma\), volga \(\partial\nu/\partial\sigma\), charm.
- Taylor P&L: \(dV\approx\Delta dS+\tfrac12\Gamma dS^2+\nu d\sigma+\Theta dt\).
- Portfolio Greeks add linearly (same underlying); cross-underlying aggregation requires beta
  or scenario methods.

**Financial application.** Greeks drive hedging, risk limits (net delta, gamma, vega by
expiry bucket), and P&L attribution.

**Practical example (procedure).** For a model option book, compute Greeks analytically and by
finite differences (unit test agreement); attribute daily P&L into delta, gamma, vega, theta and
residual; investigate large residuals (model or data issues).

**Python**
```python
def greeks_fd(price_fn, S, sigma, h_s=None, h_v=1e-4):
    h_s = h_s or 1e-4 * S
    p0 = price_fn(S, sigma)
    delta = (price_fn(S + h_s, sigma) - price_fn(S - h_s, sigma)) / (2 * h_s)
    gamma = (price_fn(S + h_s, sigma) - 2 * p0 + price_fn(S - h_s, sigma)) / h_s**2
    vega  = (price_fn(S, sigma + h_v) - price_fn(S, sigma - h_v)) / (2 * h_v)
    return delta, gamma, vega
```

**R / Stata 18.** R analytical Greeks via `dnorm`/`pnorm`; Stata not appropriate except via Mata
cross-checks.

**Common mistakes**
- Unit inconsistencies (vega per 1% vs per 1.00; theta per day vs per year).
- Using BSM Greeks for a sticky-strike vs sticky-delta surface without stating the assumption.
- Adding deltas across different underlyings without conversion.

---

## 7. Derivatives Valuation

**Theory and financial application.** Valuation methods by product: closed form (European
vanilla), lattices (American, callable bonds), finite differences (PDEs), Monte Carlo
(path-dependent, multi-asset), and stochastic/local volatility models (Heston, SABR, Dupire)
for smile-consistent pricing. Calibration fits model parameters to market quotes.

**Key formulas**
- Risk-neutral valuation: \(V_0=e^{-rT}E^Q[\text{payoff}]\).
- Heston variance: \(dv=\kappa(\theta-v)dt+\xi\sqrt vdW_2\), \(\operatorname{corr}(dW_1,dW_2)=\rho\).
- SABR (rates/FX smiles): Hagan approximation for implied vol.
- Calibration objective: \(\min_\theta\sum_iw_i(\sigma^{model}_i(\theta)-\sigma^{mkt}_i)^2\) with
  vega or bid–ask weights.
- Static arbitrage checks on a surface: call prices decreasing and convex in strike; calendar
  monotonicity of total variance \(w(k,T)=\sigma^2T\).

**Practical example (procedure).** Fit an SVI or SABR parameterization to each date's smile,
enforce static no-arbitrage checks, and compare out-of-sample (next-day) pricing errors versus a
simple sticky-strike interpolation.

**Implementation.** Python `scipy.optimize` for calibration with bounds; record convergence
status. R `optim` for cross-checks.

**Common mistakes**
- Accepting calibrations that hit parameter bounds or did not converge.
- Overfitting the smile with too many parameters.
- Interpolating total variance in ways that create calendar arbitrage.

---

## 8. Derivatives Risk Management

**Theory and financial application.** Derivatives add leverage, non-linearity, liquidity risk,
margin/funding risk, counterparty risk (OTC), and model risk. CQTI's risk engine must handle
them explicitly.

**Key measures**
- Scenario grid: revalue the book across \(S\) shocks × vol shocks × time decay (full
  revaluation, not just Greeks).
- Initial margin approximations (SPAN-like scenarios); variation margin = daily P&L.
- Counterparty exposure: \(EE(t)=E[\max(V_t,0)]\); potential future exposure (PFE) quantile;
  CVA \(\approx(1-RR)\sum EE(t_i)\,PD(t_{i-1},t_i)\,d(t_i)\).
- Liquidity: open interest and option spread as a % of premium; position limits vs OI.
- Model risk: compare prices/Greeks across models; reserve for uncertainty.

**Practical example (procedure).** For a simulated short-volatility strategy, compute daily
scenario losses including a gap-down plus vol-spike scenario and historical stress episodes
reconstructed from data; enforce risk-engine limits (max scenario loss, max vega, margin
utilization); report how often the risk engine resized or vetoed positions.

**Implementation.** Python `risk/` module; scenario definitions in `config/`; tests that a
breached limit produces RESIZE/VETO (CLAUDE.md §8, §12).

**Common mistakes**
- Using delta-normal VaR for option books.
- Ignoring margin calls that force liquidation at the worst time.
- Treating short-option premium as income without tail-risk accounting.

---

## 9. Theoretical Frameworks vs. Empirical Evidence

| Framework | Empirical question for CQTI |
|---|---|
| No-arbitrage pricing (parity, carry) | Deviations net of frictions (funding, borrow, CIP basis) |
| BSM constant volatility | Observed smiles/skews and jumps contradict it; measure surface dynamics |
| Risk-neutral vs physical measures | Variance risk premium: implied vs realized variance difference — sign and size must be measured |
| Hedging pressure / storage theories | Commodity roll-yield and basis predictive power |

---

## 10. Integration with CQTI Architecture

Option structures, break-evens and volatility arbitrage: `options-volatility-strategies`. Roll yield, basis and funding: `carry-strategies`.

| Component | Role |
|---|---|
| `data/market/` | Futures chains, roll calendars, option chains (bid/ask, OI), rate curves |
| `models/` | Pricers, IV solver, surface fitting, Greeks, swap/CDS valuation |
| `strategies/` | Carry, trend, volatility, hedging overlays; NO TRADE when quotes unreliable or surface fit fails |
| `risk/` | Greek limits, scenario grid, margin, counterparty, liquidity; veto authority |
| `backtesting/` | Contract-level P&L, roll handling, expiry/exercise/assignment, option spreads |
| `execution/` | Simulated fills only; never live orders |

---

## 11. Validation Procedures

1. **Known-answer tests:** BSM vs CRR convergence for European options; put–call parity holds
   to numerical tolerance; American put ≥ European put; Greeks analytic = finite difference.
2. **No-arbitrage tests on data:** monotonicity/convexity in strike; calendar checks; violation
   counts reported.
3. **IV solver tests:** recovers known \(\sigma\) from model prices; returns NaN below intrinsic.
4. **Roll tests:** continuous-contract returns have no artificial roll jumps.
5. **Out-of-sample** calibration/pricing errors and strategy returns; variants counted.
6. **Stress tests** for all non-linear books.
7. **Cross-language** pricer reconciliation (Python vs R).

## 12. Reproducibility Requirements

Contract specifications versioned; roll rules, filters, surface-fit settings and solver tolerances
in config; chain snapshots hashed; run manifest per CLAUDE.md §11.

## 13. Tool and Data Availability (checked 2026-12-26)

- Python: numpy, scipy, pandas, numba available; `QuantLib`, `py_vollib` not installed (approval
  required).
- Stored: Bitcoin and Ethereum option snapshots from Deribit since 2026-12-23 (`research/implied/ledger.jsonl`,
  `python/cqti/intelligence/implied.py`) and Binance perpetual prices and funding (`data/raw/premia`,
  `models/premia.py`). The option record is too short for a backtest.
- No futures-chain dataset and no stock or index option-chain history. `yfinance` option chains are current
  snapshots only (no history) — unsuitable for backtests.
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); `RQuantLib`, `fOptions`, `derivmkts` not installed (need approval); Stata 18 not located.

## 14. Analyst Checklist

- [ ] Contract specs (multiplier, expiry, settlement, exercise) documented
- [ ] Quotes filtered; parity and static-arbitrage violations counted
- [ ] Model assumptions stated; prices labelled as model outputs
- [ ] Greeks validated; units explicit
- [ ] Costs: spreads, roll, margin financing, assignment included
- [ ] Scenario/stress risk measured with full revaluation
- [ ] Simulation only — no live order path
- [ ] Conclusion allows "insufficient evidence" / NO TRADE
