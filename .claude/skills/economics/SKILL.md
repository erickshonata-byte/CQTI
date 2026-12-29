---
name: economics
description: CQTI's economics framework (CFA topic area: Economics). Use when research involves microeconomic foundations and market structures, business cycles and leading indicators, GDP and national accounts, unemployment and the labour market, aggregate demand and supply, inflation, monetary policy and interest rates (Taylor rules, policy surprises), fiscal policy and sovereign debt, international trade, balance of payments and capital flows, currency exchange rates and parity conditions (CIP, UIP, PPP, FX carry), economic growth and long-run return assumptions, regulation, or macro regime detection and nowcasting — in Python, R or Stata 18. Enforces real-time (vintage) macro data, release-calendar alignment, no fabricated economic data, and NO TRADE when evidence is insufficient.
---

# Economics — CQTI Research Framework

**CFA topic area:** Economics (links: Fixed Income, Portfolio Management, Derivatives,
Equity Investments, Alternative Investments, Quantitative Methods).
**Status of this document:** methodology guidance. It contains no economic data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

1. State the macro hypothesis with its transmission mechanism (e.g. "unexpected policy
   tightening lowers equity valuations via discount rates and growth expectations").
2. Identify each series, its **release date**, and whether it is revised. Use real-time
   (vintage) data for any signal; final revised data only for descriptive work, labelled as such.
3. Build features and models in tested code; align observations to the first moment the market
   could have known them.
4. Test with the `quantitative-methods` skill (HAC SEs, unit roots, structural breaks,
   out-of-sample evaluation); judge economic significance net of costs.
5. Macro signals feed strategies and the risk engine like any other signal; NO TRADE is valid.

### Hard rules (inherited from CLAUDE.md §2)

- Never invent GDP, inflation, unemployment, policy rates, exchange rates, forecasts or
  survey values. Unloaded and uncomputed means unknown.
- Macro data are keyed by **publication timestamp**, not reference period. Revised values never
  overwrite first releases in signal construction.
- Theoretical relationships (parity conditions, Taylor rule, Phillips curve) are frameworks,
  not facts about any particular sample; their empirical fit must be measured.
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(Y_t, y_t\) | real output, \(\ln Y_t\); \(y^*_t\) potential output |
| \(\pi_t, \pi^*\) | inflation, inflation target |
| \(i_t, r_t\) | nominal policy/short rate, real rate \(r\approx i-\pi^e\) |
| \(u_t, u^*\) | unemployment rate, natural rate |
| \(S_t\) | spot exchange rate, domestic per unit of foreign (state convention in code) |
| \(F_t\) | forward exchange rate; \(i_d, i_f\) domestic and foreign rates |
| \(\tau\) | release (availability) time; \(t\) reference period |

---

## 1. Microeconomic Foundations and Market Structures

**Theory and financial application.** Supply, demand and elasticities determine how cost shocks
pass into prices and margins. Market structure — perfect competition, monopolistic competition,
oligopoly, monopoly — governs pricing power and the persistence of economic profits, which links
to industry analysis and profitability factors (`equity-investments` §3).

**Key formulas**
- Price elasticity of demand \(\varepsilon_d=\frac{\%\Delta Q}{\%\Delta P}\); revenue rises with
  price when \(|\varepsilon_d|<1\).
- Cross-price elasticity (substitutes > 0, complements < 0); income elasticity.
- Profit maximization: \(MR=MC\); monopoly markup (Lerner index) \(L=\frac{P-MC}{P}=\frac{1}{|\varepsilon_d|}\).
- Cournot oligopoly with \(N\) symmetric firms: markup shrinks as \(N\) rises.
- Concentration: HHI \(=\sum s_i^2\) (see `equity-investments` §3).
- Cost pass-through: \(\rho=\Delta P/\Delta MC\).

**Practical example (procedure).** Estimate input-cost pass-through for an industry by
regressing changes in output producer-price indices on changes in input-price indices (official
statistical releases, documented); compare with sector margin changes from point-in-time
fundamentals; test whether high-pass-through industries' equity returns react less to input-cost
shocks.

**Python**
```python
import statsmodels.formula.api as smf
m = smf.ols("d_ln_ppi_out ~ d_ln_ppi_in + L1_d_ln_ppi_in + L2_d_ln_ppi_in", data=ind).fit(
        cov_type="HAC", cov_kwds={"maxlags": cfg["nw_lags"]})
pass_through = m.params[["d_ln_ppi_in", "L1_d_ln_ppi_in", "L2_d_ln_ppi_in"]].sum()
```

**R**
```r
m <- lm(d_ppi_out ~ d_ppi_in + lag1 + lag2, data = ind); sum(coef(m)[-1])
```

**Stata 18**
```stata
tsset month
newey d_ppi_out L(0/2).d_ppi_in, lag(`L')
lincom d_ppi_in + L.d_ppi_in + L2.d_ppi_in
```

**Assumptions and limitations.** Elasticities are local and change with conditions; price
indices aggregate heterogeneous products; regressions of price on cost face simultaneity.

**Common mistakes**
- Treating industry-level pass-through as firm-level.
- Ignoring that elasticities estimated in normal times break down in shortages.

---

## 2. Business Cycles and Economic Indicators

**Theory and financial application.** Economies alternate between expansion and contraction
around a growth trend. Asset classes and factors behave differently across phases (to be
measured, not assumed). Indicators: leading (new orders, building permits, yield-curve slope,
credit spreads, PMIs, claims), coincident (payrolls, industrial production, real income, sales),
lagging (unemployment duration, unit labour costs, loan balances). Official recession dates
(e.g. NBER) are announced with long delays — never usable as real-time signals.

**Key formulas**
- Output gap \(=(Y-Y^*)/Y^*\); potential output via HP filter, production function, or
  model-based estimates (all revised and end-point sensitive).
- Hodrick–Prescott: \(\min_{\tau}\sum(y_t-\tau_t)^2+\lambda\sum(\Delta^2\tau_t)^2\) (\(\lambda\) =
  1600 quarterly conventionally). Two-sided — **uses future data**; for signals use one-sided
  filters or Hamilton (2018) regression filter: \(y_{t+h}=\beta_0+\sum_{j=0}^{3}\beta_jy_{t-j}+v_{t+h}\).
- Okun's law (gap form): \(u-u^*\approx-\kappa\,(Y-Y^*)/Y^*\).
- Diffusion index \(=\%\text{rising}+\tfrac12\%\text{unchanged}\); PMI-type above/below 50.
- Recession probability: probit \(P(\text{rec}_{t+h})=\Phi(\alpha+\beta\,\text{slope}_t)\).

**Practical example (procedure).** Using real-time vintages, construct a composite leading
indicator from standardized (expanding-window) components; fit a probit for recession within
12 months on training data; evaluate out-of-sample with AUC/Brier against a slope-only model;
then test whether a risk-off overlay triggered by the probability improves drawdowns net of costs.

**Python**
```python
from statsmodels.tsa.filters.hp_filter import hpfilter   # descriptive only (two-sided)
import statsmodels.api as sm
def hamilton_cycle(y, h=8, p=4):
    X = pd.concat({f"l{j}": y.shift(h + j) for j in range(p)}, axis=1)
    m = sm.OLS(y, sm.add_constant(X), missing="drop").fit()
    return m.resid                      # still fitted on full sample: refit on expanding window for signals
probit = sm.Probit(rec_fwd12[train], sm.add_constant(slope[train])).fit(disp=0)
```

**R**
```r
glm(rec_fwd12 ~ slope, family = binomial(link = "probit"), data = subset(d, train))
```

**Stata 18**
```stata
tsset month
probit rec_fwd12 slope if train, vce(robust)
predict double p_rec if test, pr
lroc if test
tsfilter hp y_cyc = y, smooth(1600)     // two-sided: descriptive only
```

**Assumptions and limitations.** Few recessions per sample → probit estimates are fragile;
indicator relationships change (structural breaks); revised data overstate real-time accuracy.

**Common mistakes**
- Using NBER dates or HP-filtered gaps as if known in real time.
- Using final revised GDP instead of first release.
- Overfitting composite indicators to a handful of past recessions.

---

## 3. Inflation and Price Measurement

**Theory and financial application.** Inflation erodes real returns, drives policy, and shapes
the stock–bond correlation. Measures: CPI, core CPI, PCE deflator, PPI, wage growth,
breakeven inflation (nominal − inflation-linked yields), survey expectations. Inflation
**surprises** (actual − consensus) move markets, not levels alone.

**Key formulas**
- Inflation \(\pi_t=P_t/P_{t-12}-1\) (y/y) or annualized m/m \((P_t/P_{t-1})^{12}-1\).
- Fisher: \((1+i)=(1+r)(1+\pi^e)\), \(i\approx r+\pi^e\).
- Breakeven \(BEI=y^{nom}-y^{real}\) = expected inflation + inflation risk premium − liquidity
  premium (not a pure expectation).
- Expectations-augmented Phillips curve: \(\pi_t=\pi^e_t-\beta(u_t-u^*)+\varepsilon_t\).
- Surprise \(s_t=\text{actual}_t-\text{consensus}_t\), standardized by its historical st. dev.
- Real return \((1+R)/(1+\pi)-1\).

**Practical example (procedure).** Measure the rolling stock–bond return correlation and test
whether it is conditioned on the inflation level/volatility regime (regime thresholds set ex
ante); assess implications for a 60/40-style portfolio's diversification in the
`portfolio-management` framework.

**Implementation.** Python pandas for transformations; seasonal adjustment uses official SA
series (re-running X-13 requires external software — approval). R/Stata for regressions:
```stata
tsset month
regress stock_bond_corr infl_level infl_vol, vce(robust)
newey ret_bond infl_surprise, lag(`L')
```

**Common mistakes**
- Mixing y/y and annualized m/m rates.
- Treating breakevens as pure inflation expectations.
- Using seasonally adjusted data revised after the fact.
- Index base-effect artifacts read as new inflation momentum.

---

## 4. Monetary Policy and Interest Rates

**Theory and financial application.** Central banks set short rates (and use balance-sheet
tools, forward guidance) to pursue price stability and, for some, employment. Transmission
channels: interest rates, credit, exchange rate, asset prices, expectations. Markets price
expected policy paths; **surprises** relative to market pricing move assets.

**Key formulas**
- Taylor rule: \(i_t=r^*+\pi_t+0.5(\pi_t-\pi^*)+0.5\,\text{gap}_t\) (original coefficients;
  variants with smoothing \(i_t=\rho i_{t-1}+(1-\rho)i^{rule}_t\)). \(r^*\) is unobservable and
  model-estimated.
- Policy surprise from futures (Kuttner): \(\Delta i^{surprise}=\frac{D}{D-d}(f^0_{d}-f^0_{d-1})\)
  using the change in the current-month fed-funds/SOFR futures rate on announcement day
  (\(D\) days in month, \(d\) day of meeting).
- Money demand/quantity theory: \(MV=PY\) (framework; velocity unstable).
- Neutral rate: rate consistent with output at potential and stable inflation.
- Expected policy path from OIS/futures curves (includes term premia).

**Practical example (procedure).** Construct policy surprises from intraday or daily futures
changes around announcement timestamps; estimate equity, bond and FX responses in a narrow
event window; test whether responses differ by regime; separate path (guidance) surprises from
target surprises via the first two principal components of short-tenor rate changes.

**Python**
```python
def kuttner_surprise(f_today, f_prev, days_in_month, day_of_meeting):
    """Scaled change in current-month futures implied rate (rates in %)."""
    return days_in_month / (days_in_month - day_of_meeting) * ((100 - f_today) - (100 - f_prev))
def taylor_rule(r_star, pi, pi_star, gap, a_pi=0.5, a_y=0.5):
    return r_star + pi + a_pi * (pi - pi_star) + a_y * gap
```
Note: last days of month make the scaling explode; use next-month contract when
\(D-d\) is small (document the rule).

**R / Stata 18.** Event regressions of asset returns on surprises with robust SEs:
```stata
regress d_ln_equity surprise_target surprise_path if event, vce(robust)
```
Taylor-rule estimation: `ivregress gmm` with lagged instruments (real-time gap/inflation).

**Assumptions and limitations.** Surprise measures assume no risk-premium change in the event
window; event samples are small; unconventional policy periods differ structurally.

**Common mistakes**
- Using the full rate change rather than the surprise.
- Estimating Taylor rules with revised data (Orphanides real-time critique).
- Ignoring announcement time-of-day and time zones.

---

## 5. Fiscal Policy and Sovereign Debt

**Theory and financial application.** Government spending, taxation and borrowing affect
demand, inflation, term premia and sovereign credit risk. Debt sustainability links to fiscal
balances, growth and interest rates. Fiscal shocks matter for bond supply, curve shape and
currencies.

**Key formulas**
- Debt dynamics: \(\Delta d_t=(i-g)\frac{d_{t-1}}{1+g}-pb_t\) (debt/GDP \(d\), nominal effective
  rate \(i\), nominal growth \(g\), primary balance/GDP \(pb\)).
- Debt-stabilizing primary balance: \(pb^*=\frac{(i-g)}{1+g}d\).
- Fiscal multiplier \(k=\Delta Y/\Delta G\) (empirically estimated; state-dependent).
- Cyclically adjusted balance \(=\) balance − \(\epsilon\times\text{gap}\).
- Sovereign spread vs debt metrics: \(s=\alpha+\beta d+\gamma\,\text{deficit}+\dots\)

**Practical example (procedure).** For a panel of countries, regress sovereign spreads (vs a
benchmark) on debt/GDP, primary balance, \(i-g\), and external balance, using data known at each
date; test out-of-sample prediction of spread changes; Stata panel FE with Driscoll–Kraay SEs
(cross-sectional dependence).

**Python**
```python
def debt_path(d0, i, g, pb, years):
    d = [d0]
    for t in range(years): d.append(d[-1] * (1 + i[t]) / (1 + g[t]) - pb[t])
    return np.array(d)          # scenario tool; inputs from documented projections only
```

**R**
```r
debt_path <- function(d0, i, g, pb) Reduce(function(d, t) d*(1+i[t])/(1+g[t]) - pb[t], seq_along(i), d0, accumulate = TRUE)
```

**Stata 18**
```stata
xtset country quarter
xtscc spread debt_gdp pbal i_minus_g ca_gdp, fe     // user-written (Driscoll–Kraay): approval
xtreg spread debt_gdp pbal i_minus_g ca_gdp i.quarter, fe vce(cluster country)   // built-in
```

**Common mistakes**
- Using final fiscal statistics instead of those published at the time.
- Comparing debt measures with different coverage (general vs central government).
- Assuming a constant multiplier.

---

## 6. International Trade, Balance of Payments and Capital Flows

**Theory and financial application.** Comparative advantage drives trade; tariffs and
quotas redistribute surplus. The balance of payments records current, capital and financial
accounts; persistent deficits require financing via capital inflows, creating vulnerability to
sudden stops. Flows and external balances inform currency and EM-asset risk.

**Key formulas**
- \(CA+KA+FA=0\) (with errors and omissions), sign conventions per BPM6.
- \(CA=S-I=(S_p-I)+(T-G)\) (twin-deficit identity).
- Net international investment position (NIIP); external debt/GDP; reserves/short-term
  external debt (Greenspan–Guidotti cover).
- Terms of trade \(=P_{exports}/P_{imports}\).
- Tariff deadweight loss (partial equilibrium): \(\tfrac12t^2\varepsilon\,P\,Q\) (approximation).

**Practical example (procedure).** Build an EM external-vulnerability score (CA balance,
reserves cover, short-term external debt, NIIP, real-rate differential) from data available at
each date; test whether it predicts currency drawdowns over subsequent months and whether it adds
to carry signals (§7) out-of-sample.

**Implementation.** Python for score construction (expanding-window z-scores); Stata/R panel
logits for crisis prediction:
```stata
xtlogit fx_crash_next6 ca_gdp res_cover std_gdp niip_gdp real_diff if train, fe
```

**Common mistakes**
- BoP sign-convention errors.
- Using quarterly BoP data before release (typically one or more quarters lag).
- Treating identities as causal (twin deficits).

---

## 7. Currency Exchange Rates and Parity Conditions

**Theory and financial application.** Exchange rates link domestic and foreign assets. Parity
conditions are no-arbitrage (CIP) or equilibrium (UIP, PPP) benchmarks; deviations from UIP give
rise to the carry trade; deviations from PPP to value strategies; trends to momentum. FX also
enters every cross-currency backtest via conversion and hedging costs.

**Key formulas**
- Quote conventions: direct/indirect; base/price currency; cross rates
  \(S_{A/C}=S_{A/B}\times S_{B/C}\); bid–ask crosses use the unfavourable side.
- Covered interest parity: \(F=S\frac{1+i_d\,\tau}{1+i_f\,\tau}\) (money-market convention);
  forward points \(F-S\); cross-currency basis = deviation from CIP.
- Uncovered interest parity: \(E[\Delta s_{t+1}]=i_d-i_f\) (in logs, \(s=\ln S\) domestic per
  foreign). Fama regression \(\Delta s_{t+1}=a+b(i_d-i_f)_t+\varepsilon\); UIP implies \(b=1\).
- Relative PPP: \(\Delta s\approx\pi_d-\pi_f\); real exchange rate \(q=s+p_f-p_d\).
- Carry excess return (long foreign, \(s\) = domestic per foreign):
  \(rx_{t+1}\approx(i_f-i_d)+\Delta s_{t+1}=s_{t+1}-f_t\) in logs.
- Mundell–Fleming / monetary models: frameworks for policy-mix effects on currencies.
- Hedged foreign return: \(R_H\approx R_f+(F-S)/S\); unhedged \(R_U=(1+R_{local})(1+R_{FX})-1\).

**Practical example (procedure).** Build G10 and liquid EM currency portfolios sorted on
forward discounts (carry), 12-month momentum, and PPP-based real-exchange-rate deviation (value),
computed from spot and forward rates at each month-end; include bid–ask on spot and forwards;
report returns, skewness, and drawdowns in risk-off episodes; test the Fama regression with HAC
SEs.

**Python**
```python
import numpy as np
# quotes: domestic per unit of foreign
fwd_disc = np.log(spot) - np.log(fwd)            # s - f ≈ i_f - i_d under CIP (carry signal)
rx = np.log(spot) - np.log(fwd.shift(1))         # long-foreign excess return s_{t+1} - f_t (bid/ask-adjusted in production)
fama = smf.ols("ds_next ~ rate_diff", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": cfg["nw_lags"]})
```

**R**
```r
fama <- lm(ds_next ~ rate_diff, data = d)
```

**Stata 18**
```stata
tsset month
newey ds_next rate_diff, lag(`L')
test rate_diff = 1                      // UIP restriction
```

**Assumptions and limitations.** CIP held closely before 2008 but persistent bases have since
been documented; UIP fails frequently in samples, but the carry premium has crash risk; PPP
deviations mean-revert slowly (half-lives of years) and depend on price-index choice.

**Common mistakes**
- Quote-convention sign errors (domestic per foreign vs foreign per domestic).
- Ignoring forward bid–ask and roll costs.
- Using interest differentials with mismatched tenors/day counts.
- Treating PPP as a short-horizon forecast.

---

## 8. Economic Growth and Long-Run Return Assumptions

**Theory and financial application.** Long-run growth comes from labour, capital and total
factor productivity. Growth affects earnings potential and real rates but the link between GDP
growth and equity returns across countries is weak empirically (to be measured). Growth models
discipline long-horizon capital-market assumptions (`portfolio-management` §5) and terminal
growth rates in valuation (`equity-investments` §5).

**Key formulas**
- Cobb–Douglas \(Y=AK^\alpha L^{1-\alpha}\); growth accounting
  \(g_Y=g_A+\alpha g_K+(1-\alpha)g_L\).
- Solow steady state: \(sf(k^*)=(n+\delta+g)k^*\); conditional convergence.
- Potential GDP growth = labour-force growth + labour-productivity growth.
- Grinold–Kroner equity return decomposition:
  \(E[R]\approx\frac{D}{P}-\Delta S+\pi+g_{real}+\Delta\frac{P}{E}\) (\(\Delta S\) net share change).
- Terminal growth constraint: nominal \(g\le\) long-run nominal GDP growth (assumption, stated).

**Practical example (procedure).** Compute building-block equity return assumptions per market
from current dividend yields, net issuance, and documented inflation and real growth projections;
report each component with a range; backtest how well building-block estimates from past dates
predicted subsequent 10-year returns (overlapping windows ⇒ HAC/Hodrick SEs, few independent
observations — state that limitation).

**Implementation.** Python CMA module (`models/`); Stata/R cross-country regressions of returns
on growth with robust SEs.

**Common mistakes**
- Assuming fast-growing economies produce high equity returns.
- Ignoring dilution (net issuance) in growth-to-earnings translation.
- Long-horizon regressions with overlapping data treated as independent.

---

## 9. Regulation and Market Structure

**Theory and financial application.** Regulation addresses market failures (externalities,
information asymmetry, systemic risk) but can create costs, capture, and arbitrage. For
trading research it changes market microstructure (tick sizes, short-sale rules, settlement
cycles, transparency), capital requirements (bank balance-sheet constraints affecting CIP and
repo), and sector economics.

**Analytical tools**
- Event studies around regulatory announcements (see `corporate-issuers` §5 pattern).
- Difference-in-differences: \(y_{it}=\alpha_i+\lambda_t+\delta(\text{Treated}_i\times\text{Post}_t)+\varepsilon_{it}\);
  check parallel pre-trends.
- Regression discontinuity around thresholds (e.g. index membership cut-offs, size thresholds).

**Practical example (procedure).** Evaluate a market-structure change (e.g. a settlement-cycle or
tick-size change) with difference-in-differences on spread/liquidity measures for affected vs
unaffected securities, including event-time pre-trend plots.

**Python / R / Stata 18**
```python
did = smf.ols("spread ~ treated:post + C(sec) + C(date)", data=p).fit(
        cov_type="cluster", cov_kwds={"groups": p["sec"]})
```
```r
lm(spread ~ treated:post + factor(sec) + factor(date), data = p)   # cluster SEs need 'sandwich' (approval)
```
```stata
xtset sec date
xtdidregress (spread) (treat_post), group(sec) time(date) vce(cluster sec)
estat trendplots
estat ptrends
```

**Common mistakes**
- No pre-trend check.
- Confounding concurrent events.
- Using announcement vs effective dates inconsistently.

---

## 10. Macro Regimes and Nowcasting

**Theory and financial application.** Asset behaviour may depend on regimes (growth up/down ×
inflation up/down; risk-on/off; tightening/easing). Nowcasting estimates current-quarter activity
from timely data before official releases. Regime and nowcast estimates can condition strategy
exposures and risk limits.

**Key formulas**
- Markov-switching model (Hamilton): \(y_t=\mu_{S_t}+\varepsilon_t\),
  \(P(S_t=j\mid S_{t-1}=i)=p_{ij}\); filtered (real-time) vs smoothed (uses future) probabilities.
- Dynamic factor model: \(x_{it}=\lambda_if_t+e_{it}\), \(f_t=\Phi f_{t-1}+\eta_t\) (Kalman filter
  handles ragged edges from staggered releases).
- Bridge equations: quarterly GDP on aggregated monthly indicators.
- Simple rule-based regimes: sign of 6-month change in growth and inflation composites
  (thresholds fixed ex ante).

**Practical example (procedure).** Fit a two-state Markov-switching model to an activity
composite on an expanding window; use **filtered** probabilities only; test whether conditioning
equity exposure on the filtered recession-state probability improves risk-adjusted returns net of
costs out-of-sample, and count variants.

**Python**
```python
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
ms = MarkovRegression(y_train, k_regimes=2, switching_variance=True).fit()
p_filtered = ms.filtered_marginal_probabilities      # real-time usable; smoothed_* uses future data
```

**R**
```r
# Markov switching ('MSwM', 'depmixS4') and DFMs ('dfms', 'nowcasting') need approval.
# Base-R alternative: KalmanRun/StructTS for simple state-space models.
StructTS(y_train, type = "level")
```

**Stata 18**
```stata
tsset month
mswitch dr y if train, states(2) switchvar(sigma)
predict double pr_filt*, pr          // filtered probabilities by default; avoid smoothed for signals
dfactor (x1 x2 x3 = , noconstant) (f = , ar(1)) if train
```

**Assumptions and limitations.** Regime models are sensitive to specification and sample; the
number of regime transitions is small; label switching complicates interpretation.

**Common mistakes**
- Using smoothed probabilities in backtests.
- Re-estimating on the full sample then "backtesting".
- Defining regimes using thresholds chosen after inspecting returns.

---

## 11. Macro Data Discipline (applies to all sections)

**Real-time data.** Many series are revised substantially (GDP, payrolls, industrial
production). Use vintage databases (e.g. ALFRED for US series, or equivalent real-time datasets
for other economies) storing each release as first published.

**Release calendars.** Each observation gets an availability timestamp (release date and time,
time zone). Signals at decision time \(\tau_d\) use only observations with
\(\tau\le\tau_d\) — enforced by assertion in code.

**Transformations.** Growth rates, log levels and standardizations computed with expanding
windows for signals; seasonal adjustment from the source vintage.

**Mixed frequencies.** Align monthly/quarterly macro to daily markets via as-of joins on
availability time (DuckDB `ASOF JOIN` or pandas `merge_asof(direction="backward")`).
```python
sig = pd.merge_asof(market.sort_values("ts"), macro.sort_values("available_at"),
                    left_on="ts", right_on="available_at", direction="backward")
```

**Consensus/surprise data** are typically licensed; record source and timestamp.

---

## 12. Theoretical Frameworks vs. Empirical Evidence

| Framework | Empirical question for CQTI |
|---|---|
| Uncovered interest parity | Forward-premium puzzle; carry returns and crash risk — measure on CQTI data |
| Covered interest parity | Post-2008 cross-currency bases; size and persistence |
| Purchasing power parity | Slow mean reversion; usefulness as long-horizon value signal |
| Taylor rule | Descriptive fit varies by period and data vintage |
| Phillips curve | Relationship has been documented as flattened/unstable in later samples |
| Growth → equity returns | Weak cross-country link documented; test before using in CMAs |
| Yield-curve slope → recessions | Historically informative in some economies; few events; out-of-sample fragility |

---

## 13. Integration with CQTI Architecture

| Component | Role |
|---|---|
| `data/raw/`, `data/processed/` | Macro vintages with release timestamps; release calendars; FX spot/forward data with conventions |
| `models/` | Output-gap and regime models, nowcasts, Taylor-rule and policy-surprise measures, CMAs, FX parity models |
| `strategies/` | FX carry/momentum/value, macro-conditioned overlays, duration timing; NO TRADE when data are stale or regimes ambiguous |
| `portfolio/` | Regime-aware allocation, currency hedging policy |
| `risk/` | Macro scenario library (rate, inflation, FX shocks reconstructed from data); regime-dependent limits; veto authority |
| `backtesting/` | As-of joins on availability time; FX conversion with bid–ask |
| `R/`, `stata/` | Markov switching, DFM, panel and DiD cross-checks, Fama regressions |

---

## 14. Validation Procedures

1. **Real-time test:** replacing final data with vintages must be the default; a test asserts no
   observation is used before its availability timestamp.
2. **Known-answer tests:** parity functions, debt dynamics, Taylor rule and Kuttner scaling vs hand
   cases; HP filter flagged as two-sided in docs and not importable into `strategies/`.
3. **Model checks:** unit roots/cointegration before levels regressions (QM §8); structural-break
   tests; Markov-switching convergence and regime interpretability.
4. **Out-of-sample:** expanding-window evaluation; probit AUC/Brier; forecast comparisons
   (Diebold–Mariano / Clark–West) vs naive benchmarks.
5. **Robustness:** alternative vintages, release-lag assumptions, regime thresholds, sub-periods,
   country sets; variants counted.
6. **Cross-language:** Fama regressions, probits and Markov-switching estimates reconciled
   between Python and Stata/R.

## 15. Reproducibility Requirements

Vintage snapshots hashed with retrieval timestamps; release-calendar version recorded; FX quote
conventions and tenors in config; filter/regime settings and estimation windows recorded; run
manifest per CLAUDE.md §11.

## 16. Tool and Data Availability (checked 2026-12-26)

- Python: pandas, numpy, statsmodels (HP filter, Markov switching, dynamic factor, probit),
  scipy, duckdb (as-of joins) available. Data API clients (e.g. `fredapi`, `pandas-datareader`)
  are not installed — approval required; any API key for public data services must be supplied by
  the owner via environment configuration, never committed.
- Stored: official macro series (`python/cqti/intelligence/official.py`) and first-release vintages from ALFRED
  (`data/raw/macro_predictors`, tested in `research/macro_predictors/RESULTS.md`). No consensus history or FX forward data.
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); `MSwM`, `vars`, `urca`, `sandwich` not installed (need approval). Stata 18 not located;
  `mswitch`, `dfactor`, `xtdidregress`, `probit` are built in.

## 17. Analyst Checklist

- [ ] Transmission mechanism stated; theory vs evidence distinguished
- [ ] Real-time vintages used; availability timestamps enforced
- [ ] No two-sided filters or smoothed probabilities in signals
- [ ] Quote and rate conventions checked (FX direction, tenor, day count)
- [ ] Surprises measured relative to market/consensus expectations, not levels
- [ ] Small-sample and structural-break caveats addressed
- [ ] Costs (FX bid–ask, forward roll) included; out-of-sample tested; variants counted
- [ ] Conclusion allows "insufficient evidence" / NO TRADE

## 18. GDP and National Accounts

**What it is.** The value of final goods and services produced in a country in a period. Three routes give the same total: spending, income and value added.

- Spending: GDP = C + I + G + (X - M). Imports are subtracted only because they are already inside C, I and G. **More imports do not by themselves lower GDP.**
- Nominal GDP uses current prices, real GDP removes price changes. Deflator = 100 x nominal / real. It covers home production; CPI covers what households buy, imports included.
- US growth is quoted as a yearly rate: ((1 + quarterly growth)^4 - 1). Most other countries quote the plain quarter or the year. Never compare the two directly.
- US releases: advance, second and third estimate, about one, two and three months after the quarter, then yearly revisions. For signals use the figure known that day.
- Read the mix, not only the total: inventories and trade swing and often reverse. Final sales to private domestic buyers (consumption + fixed investment) show demand better.

```python
def annualized(growth, periods=4):
    """Quarterly growth as a share, turned into a yearly rate."""
    return (1 + growth) ** periods - 1

def contributions(before, after):
    """Points of real growth from each part, about right when base-year prices are close. Give imports as negative numbers."""
    total = sum(before.values())
    return {k: 100 * (after[k] - before[k]) / total for k in before}
```

Official US contributions use chain weights; quote those when available.

## 19. Unemployment and the Labour Market

- Unemployment rate = unemployed / labour force. The labour force is people working **or looking for work**. Someone who stops looking leaves both numbers, so the rate can fall for a bad reason.
- Read it with participation (labour force / adult population), the share of adults working, hours, wages, vacancies and weekly jobless claims.
- The US report has two surveys: households give the unemployment rate, employers give payrolls. They can disagree for months. Payrolls are revised twice, then once a year.
- Types: frictional (between jobs), structural (wrong skills or place), cyclical (weak demand). Rate policy can help mainly with the last.
- Unemployment lags the cycle. Claims and hours turn earlier.

```python
def sahm_gap(unemployment):
    """Monthly rate in percent. Three-month average minus its low over the previous 12 months. 0.5 or more has marked past US recessions."""
    m = unemployment.rolling(3).mean()
    return m - m.shift(1).rolling(12).min()
```

This rule describes few recessions, uses revised data unless vintages are loaded, and can give a false alarm when labour supply grows.

## 20. Aggregate Demand and Supply

**Demand (AD)** is total spending. **Short-run supply (SRAS)** is what firms produce at given costs. **Long-run supply (LRAS)** is capacity, which does not depend on the price level.

| Shock | Output | Prices | Example | Central bank's position |
|---|---|---|---|---|
| Demand up | up | up | tax cut, credit boom | clear: tighten |
| Demand down | down | down | credit crunch | clear: ease |
| Supply down | down | up | oil shock, tariffs | **conflict**: fight inflation or protect jobs |
| Supply up | up | down | productivity, cheap energy | comfortable |

This is the most useful frame for markets. In demand shocks bonds tend to cushion falls in stocks. In negative supply shocks both can fall together. Measure it, do not assume it.

```python
def shock_type(growth_surprise, inflation_surprise, small=0.25):
    """Surprises in standard deviations against expectations recorded before the release. A label for a story, not a signal."""
    g, p = growth_surprise, inflation_surprise
    if abs(g) < small or abs(p) < small:
        return "unclear"
    return ("demand" if g * p > 0 else "supply") + (" up" if g > 0 else " down")
```

## 21. Reading the Economy in One Pass

1. **Growth:** GDP mix, jobs, claims. 2. **Prices:** core inflation over 3, 6 and 12 months. 3. **Shock:** demand or supply (§20).
4. **Policy:** what the central bank wants, and what is *already priced*. 5. **Fiscal:** borrowing need and who buys the bonds.
6. **Outside:** dollar, trade, oil. 7. **Cycle:** which phase, and what would prove that wrong.

- Cycles are not regular waves. Expansions end through shocks, policy or credit, not through age. The peak is dated months later.
- Markets react to the surprise and to the policy path, so good news can lower prices.
- Every statement carries its source and release date. A missing figure stays missing. For daily commentary use `market-notes`.

## 22. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- Macro indicators against US stocks: 0 of 96 tests supported, also 0 of 96 with first-release data (`research/macro_predictors/RESULTS.md`).
- Same-month changes in yields, credit spreads, oil and the dollar explain 29% of S&P 500 moves. That is explanation, not a forecast.
- Use macro for context, scenarios and stress tests (`models/macro_stress.py`), not as a buy or sell signal.
