---
name: alternative-investments
description: CQTI's alternative investments framework (CFA topic area: Alternative Investments). Use when research involves real estate (direct and REITs), private equity, private debt, hedge funds and hedge-fund-style strategies, commodities, infrastructure, digital assets and crypto, alternative-investment valuation (appraisal, NAV, cap rates, J-curves, PME), or liquidity and risk issues specific to alternatives (smoothing, stale pricing, lock-ups, fees, survivorship and backfill bias) — in Python, R or Stata 18. Enforces desmoothing before risk measurement, fee-aware returns, no fabricated NAVs or fund data, and NO TRADE when evidence is insufficient.
---

# Alternative Investments — CQTI Research Framework

**CFA topic area:** Alternative Investments (links: Portfolio Management, Derivatives, Fixed
Income, Equity Investments, Quantitative Methods, Ethics).
**Status of this document:** methodology guidance. It contains no market data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

1. State the hypothesis and whether it concerns a **liquid proxy** (REITs, listed PE, commodity
   futures, crypto spot/futures, hedge-fund replication) or the **illiquid asset itself**. CQTI
   can trade (in simulation) only liquid instruments; illiquid-asset research is analytical.
2. Identify data biases specific to alternatives (appraisal smoothing, self-reporting,
   survivorship, backfill, stale NAVs) and correct or disclose them.
3. Compute returns net of all fees and frictions with tested code.
4. Measure risk after desmoothing; examine tails and liquidity.
5. Validate with the `quantitative-methods` skill; the risk engine has veto authority.

### Hard rules (inherited from CLAUDE.md §2)

- Never invent NAVs, appraisal values, cap rates, fund returns, fee terms, on-chain metrics or
  token prices.
- Self-reported or appraisal-based data are labelled as such; volatility/correlation from them is
  not reported without desmoothing or a stated caveat.
- No live trading, exchange/wallet connections or credentials (crypto included).
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(NOI\) | net operating income |
| \(CR\) | capitalization rate |
| \(NAV_t, C_t, D_t\) | net asset value, capital calls (contributions), distributions |
| \(r^*_t\) | observed (smoothed) return; \(r_t\) underlying (desmoothed) return |
| \(HWM\) | high-water mark |

---

## 1. Real Estate

**Theory and financial application.** Real estate return = income (rents → NOI) + capital
appreciation. Forms: direct property, private funds (core/value-add/opportunistic), REITs
(listed equity), mortgage debt (CMBS/RMBS). Appraisal-based indices are smoothed; REITs are
liquid but behave partly like equities in the short run. For CQTI, REITs and real-estate
derivatives are tradable proxies; private-property data inform allocation and risk.

**Key formulas**
- Direct capitalization: \(V=NOI_1/CR\); \(CR\approx r-g\).
- DCF: \(V=\sum\frac{NOI_t-CapEx_t}{(1+r)^t}+\frac{NOI_{T+1}/CR_{exit}}{(1+r)^T}\).
- REIT measures: FFO \(=NI+\text{depreciation}-\text{gains on sales}\); AFFO \(=FFO-\text{maintenance CapEx}-\text{straight-line rent adj}\);
  P/FFO, P/AFFO, premium/discount to NAV.
- Debt service coverage \(DSCR=NOI/\text{debt service}\); LTV \(=Loan/Value\).

**Practical example (procedure).** Compute REIT premium/discount to a model NAV (NOI from filings
capitalized at sector cap rates from a documented source) and test whether extreme discounts
mean-revert net of costs; compare REIT-implied and appraisal-implied cap-rate changes with a
lead–lag regression.

**Implementation.** Python for NAV construction; R/Stata for lead–lag regressions:
```stata
tsset quarter
regress d_appraisal_cr L(0/4).d_reit_implied_cr, vce(robust)
```

**Assumptions and limitations.** Cap rates from transactions are sparse and lagged; NAV models
depend on assumed cap rates; property heterogeneity is extreme.

**Common mistakes**
- Using appraisal index volatility as true risk.
- Mixing FFO definitions across vendors.
- Ignoring leverage when comparing private property and REIT returns.

---

## 2. Private Equity

**Theory and financial application.** Buyout, growth and venture funds invest via
limited-partnership structures: capital is called over time, distributions follow exits, and
reported NAVs are manager estimates. The J-curve reflects fees and early write-downs. Returns
are typically reported as IRR and multiples, which are not directly comparable to time-weighted
public returns.

**Key formulas**
- IRR: \(\sum_t\frac{D_t-C_t}{(1+IRR)^t}+\frac{NAV_T}{(1+IRR)^T}=0\).
- Multiples: \(DPI=\sum D/\sum C\); \(RVPI=NAV/\sum C\); \(TVPI=DPI+RVPI\).
- Public market equivalent (Kaplan–Schoar PME): \(PME=\frac{\sum_tD_t\,(I_T/I_t)+NAV_T}{\sum_tC_t\,(I_T/I_t)}\);
  \(>1\) means outperformance of index \(I\). Direct Alpha: IRR of index-compounded cash flows.
- Unlevering buyout returns for comparison with public equity of similar leverage.

**Practical example (procedure).** For fund cash-flow data from a documented, licensed source,
compute IRR, TVPI, KS-PME and Direct Alpha against a chosen public index; report by vintage year
with dispersion, and state the source's coverage and reporting biases.

**Python**
```python
import numpy as np
from scipy.optimize import brentq
def ks_pme(dates_idx, calls, dists, nav_T, index):
    growth = index[-1] / index[dates_idx]
    return (np.sum(dists * growth) + nav_T) / np.sum(calls * growth)
def xirr(cfs, years):
    return brentq(lambda r: np.sum(cfs / (1 + r) ** years), -0.99, 10)
```

**R / Stata 18.** IRR/PME via `uniroot` and vector arithmetic in R; Stata appropriate for
cross-fund regressions (performance persistence: `regress tvpi_next tvpi_prev i.vintage, vce(robust)`).

**Assumptions and limitations.** NAV marks are smoothed and discretionary; interim IRRs are
manipulable by timing (subscription lines). Fund databases have selection and survivorship
biases.

**Common mistakes**
- Comparing IRR to time-weighted index returns.
- Ignoring subscription-line effects on IRR.
- Treating interim NAV-based returns' low volatility as low risk.

---

## 3. Private Debt

**Theory and financial application.** Direct lending, mezzanine, distressed debt, specialty
finance and venture debt. Return drivers: floating-rate coupons + spread + fees (OID, upfront),
minus credit losses; illiquidity and complexity premia. Mostly floating rate, so interest-rate
duration is low but credit risk is high.

**Key formulas**
- Yield to maturity including OID: solve \(P_{issue}=\sum\frac{CF_t}{(1+y)^t}\) with
  \(P_{issue}=Par\times(1-OID)\).
- Loss rate \(=\text{default rate}\times(1-\text{recovery})\); net return ≈ gross yield − loss
  rate − fees.
- Covenant headroom \(=(\text{Covenant limit}-\text{Current ratio})/\text{Covenant limit}\).

**Practical example (procedure).** Using listed proxies (BDCs, leveraged-loan ETFs) as liquid
instruments, compute their price discount to reported NAV and test whether NAV discounts lead
non-accrual increases; caveat that reported NAVs are marked by managers.

**Implementation.** Python; credit modelling shared with `fixed-income` (§4–5).

**Common mistakes**
- Treating stated yield as expected return (ignores losses).
- Assuming private credit is low-volatility because marks are stable.

---

## 4. Hedge Funds

**Theory and financial application.** Hedge funds use flexible strategies (equity long/short,
global macro, managed futures/CTA, relative value, event-driven, multi-strategy) with leverage,
shorting and derivatives. For CQTI the key uses are (a) understanding strategies to research
liquid systematic implementations, and (b) factor-based replication and fee-aware evaluation.

**Key formulas**
- Fees: management fee \(m\times AUM\); incentive fee \(i\times\max(NAV_{pre-fee}-\max(HWM,\text{hurdle}),0)\).
- Factor decomposition (Fung–Hsieh style): \(R_t=\alpha+\sum_k\beta_kF_{k,t}+\varepsilon_t\),
  including option-like trend factors.
- Non-linear exposure (Treynor–Mazuy): \(R_p-R_f=\alpha+\beta(R_m-R_f)+\gamma(R_m-R_f)^2+\varepsilon\).
- Getmansky–Lo–Makarov smoothing (see §8).

**Practical example (procedure).** Implement a time-series momentum (trend-following) strategy on
a diversified futures universe as a systematic analogue of managed futures; apply volatility
scaling, costs and roll; compare its factor exposures to a CTA index if one is licensed.

**Implementation.** Python strategies/backtesting; R/Stata for factor regressions with HAC SEs:
```stata
newey hf_ex mkt_ex mkt_ex2 bond_ex credit trend_factors, lag(`L')
```

**Assumptions and limitations.** Hedge-fund databases are self-reported, voluntary and suffer
survivorship and backfill (instant-history) biases; reported returns may be smoothed.

**Common mistakes**
- Using database index returns without adjusting for biases.
- Ignoring fees in comparison with liquid alternatives.
- Linear factor models for option-like strategies.

---

## 5. Commodities

**Theory and financial application.** Commodity exposure is usually via futures. Total return =
spot return + roll yield + collateral yield. Theories: normal backwardation (hedgers pay a
premium), theory of storage (inventory ↔ convenience yield ↔ curve shape). Systematic strategies:
carry (roll yield), trend, inventory/basis-based, cross-sectional momentum.

**Key formulas**
- Futures excess return decomposition: \(R^{ex}\approx\Delta\ln S+\text{roll yield}\);
  total return adds collateral (T-bill) return.
- Convenience yield (implied): \(y=r+u-\frac{\ln(F/S)}{T}\).
- Hedging-pressure (CFTC Commitments of Traders net hedger positions / open interest).

**Practical example (procedure).** Rank commodities monthly by annualized roll yield from the
front two contracts (see `derivatives` §1), long top / short bottom tercile, equal risk-weight;
include roll and spread costs; compare with a trend overlay; check behavior by commodity sector.

**Implementation.** Python; continuous-contract rules shared with `derivatives`.

**Limitations.** Seasonality in curves (agriculture, natural gas) contaminates roll-yield
signals; delivery mechanics and position limits matter.

**Common mistakes**
- Using spot commodity price indices as investable returns.
- Ignoring seasonality in curve-shape signals.
- Ignoring collateral return when reporting total returns.

---

## 6. Infrastructure

**Theory and financial application.** Long-lived assets (utilities, transport, energy, digital
infrastructure) with regulated or contracted cash flows; inflation linkage; high leverage;
regulatory and political risk. Listed infrastructure equities are the liquid proxy.

**Key formulas**
- Regulated asset base return: \(Allowed\ return=WACC_{reg}\times RAB\).
- DCF with contracted cash flows + merchant tail; equity IRR sensitivity to leverage and
  refinancing rate.
- Inflation pass-through: regression of cash flows (or returns) on inflation surprises.

**Practical example (procedure).** Test listed infrastructure equities' sensitivity to real-rate
changes and inflation surprises with a regression including market beta; compare with REITs and
utilities.

**Implementation.** Python/R/Stata time-series regressions with HAC SEs.

**Common mistakes**
- Assuming "inflation-protected" without measuring pass-through.
- Ignoring duration-like sensitivity of long-dated cash flows to real rates.

---

## 7. Digital Assets and Crypto

**Theory and financial application.** Crypto assets (e.g. bitcoin, ether, stablecoins, tokens)
trade 24/7 across fragmented venues, with high volatility, frequent jumps, exchange-specific
risks and evolving regulation. Valuation frameworks are contested (network-value metrics,
cost-of-production, store-of-value narratives) and largely untested. Derivatives (perpetual
futures with funding rates, dated futures, options) are widely used. CQTI treats crypto as an
analytical and simulation domain only.

**Key formulas**
- Perpetual funding: periodic payment ≈ \(\text{position}\times\text{funding rate}\); basis
  \(=\ln(F/S)\) for dated futures; annualized basis \(=\ln(F/S)/T\).
- Realized volatility with 24/7 annualization: specify \(A=365\) (daily) and note it.
- Network-value-to-transactions (NVT) \(=\text{market cap}/\text{on-chain transfer value}\)
  (definition-dependent).
- Stablecoin peg deviation \(=P-1\).

**Practical example (procedure).** From a documented historical source (approval required),
compute annualized futures basis and perpetual funding for major assets; test a cash-and-carry
(long spot / short future) simulated strategy net of fees, funding, withdrawal costs and venue
risk haircuts; report tail events (exchange outages, de-pegs) explicitly.

**Implementation.** Python; timestamps in UTC; per-venue data kept separate; consolidated prices
built by documented rules. R/Stata for regressions on daily aggregates.

**Assumptions and limitations.** Wash trading and inflated volumes on some venues; survivorship
(delisted tokens); short histories; regime changes; counterparty/custody risk not captured in
price data.

**Common mistakes**
- Treating reported exchange volume as genuine liquidity.
- Using 252-day annualization.
- Excluding dead/delisted tokens from universes.
- Ignoring venue failure risk in carry trades.
- Any live exchange API keys or wallet credentials — prohibited.

---

## 8. Alternative Investment Valuation and Return Measurement

**Theory and financial application.** Illiquid assets are valued by appraisal or model (mark to
model); reported returns lag and smooth true value changes. Comparing them with liquid assets
requires desmoothing and cash-flow-based metrics.

**Key formulas**
- First-order smoothing model (Geltner): \(r^*_t=(1-\alpha)r_t+\alpha r^*_{t-1}\) ⇒
  \(r_t=\frac{r^*_t-\alpha r^*_{t-1}}{1-\alpha}\), with \(\alpha\) estimated as the AR(1)
  coefficient of \(r^*\).
- Getmansky–Lo–Makarov: \(r^*_t=\sum_{j=0}^k\theta_jr_{t-j}\), \(\sum\theta_j=1\), estimated by
  MA(k) MLE.
- Desmoothed volatility exceeds reported volatility when \(\alpha>0\); Sharpe ratios fall.
- Lagged-beta (Dimson) estimate: \(\beta=\sum_{j=0}^{L}\beta_j\) from regressing on current and
  lagged market returns.
- Fee-adjusted net return calculation with HWM and hurdle (see §4).

**Python**
```python
import statsmodels.api as sm
def geltner_desmooth(r_obs):
    alpha = sm.OLS(r_obs[1:], sm.add_constant(r_obs[:-1])).fit().params[1]
    r = (r_obs[1:] - alpha * r_obs[:-1]) / (1 - alpha)
    return r, alpha            # report alpha; reject if alpha outside (0,1)
```

**R**
```r
a <- coef(lm(r[-1] ~ r[-length(r)]))[2]; r_true <- (r[-1] - a * r[-length(r)]) / (1 - a)
```

**Stata 18**
```stata
tsset quarter
regress r L.r
scalar a = _b[L.r]
gen double r_ds = (r - a*L.r)/(1 - a)
regress r_ex L(0/3).mkt_ex          // Dimson betas; sum coefficients
lincom mkt_ex + L.mkt_ex + L2.mkt_ex + L3.mkt_ex
```

**Common mistakes**
- Reporting unadjusted Sharpe ratios of appraisal-based series.
- Desmoothing with \(\alpha\) estimated on the full sample and presenting results as
  out-of-sample.
- Ignoring that desmoothing assumes a specific smoothing process.

---

## 9. Liquidity and Risk Considerations

**Theory and financial application.** Alternatives carry liquidity risk (lock-ups, gates,
redemption notice, secondary-market discounts), funding liquidity risk (capital calls), leverage,
valuation risk, operational and counterparty risk, and fee drag. Portfolio-level allocation must
account for liquidity budgets and pacing.

**Key measures**
- Liquidity profile: share of portfolio redeemable within 1 day / 1 month / 1 year.
- Unfunded commitments vs liquid assets (capital-call coverage).
- Secondary discount to NAV as a liquidity price.
- Tail metrics on desmoothed returns; drawdown; correlation in stress periods.
- Commitment pacing model (Takahashi–Alexander): contributions, distributions and NAV projected
  with rate parameters — parameters estimated, not assumed.

**Practical example (procedure).** Build a pacing simulation (seeded, `SYNTHETIC` labelled) of a
private-markets programme using parameters estimated from documented cash-flow data, and test
whether liquid assets cover capital calls under a stress scenario where distributions halt.

**Common mistakes**
- Ignoring the denominator effect (public assets fall, private share rises).
- Treating gates and lock-ups as irrelevant in backtests.
- Using liquid-asset risk models for illiquid holdings.

---

## 10. Theoretical Frameworks vs. Empirical Evidence

| Framework | Empirical question for CQTI |
|---|---|
| Illiquidity premium | Is net-of-fee, desmoothed private-asset return above liquid equivalents? Evidence is contested and data-biased |
| Normal backwardation / storage theory | Commodity carry and hedging-pressure premia |
| Hedge-fund alpha | Persistence after fees and bias corrections; replicability with factors |
| Crypto valuation narratives | Largely untested; treat as hypotheses with short, regime-dependent samples |
| Inflation hedging (real assets, infrastructure) | Measured pass-through, horizon-dependent |

---

## 11. Integration with CQTI Architecture

| Component | Role |
|---|---|
| `data/` | Liquid proxies (REITs, futures, crypto venues) in `market/`; illiquid cash-flow/NAV data in `processed/` with bias flags |
| `models/` | Desmoothing, PME/IRR, cap-rate/NAV models, pacing simulator, fee engine |
| `strategies/` | Commodity carry/trend, REIT NAV discount, crypto basis (simulated); NO TRADE when data quality or liquidity insufficient |
| `portfolio/` | Allocation with liquidity budgets and commitment pacing |
| `risk/` | Liquidity, leverage, venue/counterparty limits, stress scenarios; veto authority |
| `backtesting/` | Fees with HWM, roll, funding, venue haircuts, redemption constraints |

---

## 12. Validation Procedures

1. **Bias audit:** survivorship, backfill, self-selection documented for every dataset.
2. **Known-answer tests:** IRR/PME/fee engine vs hand cases; desmoothing recovers known \(r\)
   from `SYNTHETIC` smoothed series.
3. **Desmoothing sensitivity:** results under alternative \(\alpha\)/MA orders.
4. **Out-of-sample** and sub-period tests; regime breaks (e.g. crypto structural changes).
5. **Cost realism:** fees, roll, funding, spreads, venue haircuts; 2× cost stress.
6. **Cross-language** reconciliation of regressions and desmoothing.

## 13. Reproducibility Requirements

Dataset bias flags and licences recorded; fee terms in config; desmoothing parameters and
estimation windows recorded; seeds for pacing simulations; run manifest per CLAUDE.md §11.

## 14. Tool and Data Availability (checked 2026-12-04)

- Python stack available (pandas, numpy, scipy, statsmodels, scikit-learn).
- No private-market, hedge-fund database, commodity futures chain or crypto venue dataset
  ingested; `yfinance` covers some listed proxies only (survivorship-biased).
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); Stata 18 not located.

## 15. Analyst Checklist

- [ ] Liquid proxy vs illiquid asset distinction stated
- [ ] Data biases documented; desmoothing applied or caveat stated
- [ ] Returns net of all fees and frictions
- [ ] Cash-flow metrics (IRR/PME) not compared with time-weighted returns
- [ ] Liquidity, leverage and counterparty risks measured
- [ ] No live exchange/wallet connections or credentials
- [ ] Conclusion allows "insufficient evidence" / NO TRADE
