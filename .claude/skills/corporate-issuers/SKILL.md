---
name: corporate-issuers
description: CQTI's corporate issuers framework (CFA topic area: Corporate Issuers). Use when research involves corporate governance, capital budgeting (NPV/IRR/real options), cost of capital (WACC, CAPM cost of equity, cost of debt), capital structure and leverage, dividend and buyback policy, working capital management, corporate restructuring (spin-offs, divestitures, bankruptcy) or mergers and acquisitions — including event studies and corporate-event trading signals — in Python, R or Stata 18. Enforces event-date point-in-time discipline, no fabricated corporate data, and NO TRADE when evidence is insufficient.
---

# Corporate Issuers — CQTI Research Framework

**CFA topic area:** Corporate Issuers (links: Financial Statement Analysis, Equity Investments,
Fixed Income, Quantitative Methods, Ethics).
**Status of this document:** methodology guidance. It contains no company data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

1. Frame the corporate decision or event as a testable hypothesis (CLAUDE.md §6), e.g.
   "announced buybacks are followed by positive abnormal returns net of costs".
2. Define the **event date** as the first public timestamp (press release / filing acceptance),
   and the trading date on which the market could first react.
3. Measure with tested code: event studies, panel regressions, valuation functions.
4. Validate with the `quantitative-methods` skill (clustered/HAC SEs, multiple testing).
5. Judge economic significance net of costs; default to NO TRADE when evidence is weak.

### Hard rules (inherited from CLAUDE.md §2)

- Never invent deal terms, dividends, governance data, credit ratings or event dates.
- Corporate events are aligned to announcement time, not effective/completion time, unless the
  hypothesis concerns completion.
- Trading on material non-public information is prohibited (see
  `ethics-professional-standards`). Only public, timestamped information is used.
- Examples below are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(CF_t\) | expected incremental cash flow in period \(t\) |
| \(r_E, r_D, r_P\) | cost of equity, pre-tax cost of debt, cost of preferred |
| \(E, D, V\) | market values of equity, debt, and \(V=E+D\) |
| \(T_c\) | marginal corporate tax rate |
| \(\beta_L,\beta_U\) | levered, unlevered (asset) beta |
| \(AR_{it}, CAR_i\) | abnormal return, cumulative abnormal return |

---

## 1. Corporate Governance

**Theory and financial application.** Governance addresses agency conflicts between managers,
shareholders, creditors and other stakeholders (Jensen–Meckling). Mechanisms: board
independence, ownership structure, executive pay alignment, shareholder rights, takeover
defenses, dual-class shares, disclosure quality. For CQTI, governance metrics are candidate
signals (e.g. entrenchment indices) and **risk filters** (controversies, related-party
dealings, weak audit committees).

**Measures (all computed from sourced data)**
- Entrenchment / governance indices (Gompers–Ishii–Metrick G-index; Bebchuk–Cohen–Ferrell
  E-index) — count of provisions; require a licensed or hand-collected provision dataset.
- Board independence share; CEO duality indicator; insider ownership; wedge between voting and
  cash-flow rights in dual-class firms.
- Pay–performance sensitivity: \(\Delta\text{CEO wealth}/\Delta\text{firm value}\).
- ESG governance pillar scores (vendor-specific, methodologically inconsistent).

**Practical example (procedure).** Test whether firms in the highest entrenchment-index
quintile underperform the lowest quintile after controlling for size, value, profitability and
industry, using annual index updates aligned to proxy-statement filing dates.

**Python**
```python
import statsmodels.formula.api as smf
m = smf.ols("ret_fwd ~ e_index + log_mcap + bm + prof + C(industry) + C(month)",
            data=panel).fit(cov_type="cluster", cov_kwds={"groups": panel["firm_id"]})
```

**R**
```r
m <- lm(ret_fwd ~ e_index + log_mcap + bm + prof + factor(industry) + factor(month), data = panel)
# cluster-robust SEs need 'sandwich' (not installed; approval required) — cross-check in Stata/Python.
```

**Stata 18**
```stata
reghdfe ret_fwd e_index log_mcap bm prof, absorb(industry month) vce(cluster firm_id)  // user-written; needs approval
* built-in alternative:
xtset firm_id month
xtreg ret_fwd e_index log_mcap bm prof i.month, fe vce(cluster firm_id)
```

**Assumptions and limitations.** Governance is slow-moving and endogenous (firms choose their
governance); cross-sectional correlations are not causal. Documented governance–return links
may be sample-specific.

**Common mistakes**
- Treating governance–return correlation as causal.
- Using current governance data to explain past returns (look-ahead/back-fill).
- Mixing ESG vendors whose definitions differ, without disclosure.

---

## 2. Capital Budgeting

**Theory and financial application.** Firms create value by investing in projects with
positive NPV at the appropriate risk-adjusted rate. For investors, capital-budgeting discipline
shows up as the **investment factor**: aggressive asset growth has historically been associated
with lower subsequent returns (to be re-tested in CQTI data). Real-options logic explains why
firms delay or stage investment.

**Key formulas**
- \(NPV=\sum_{t=0}^{T}\frac{CF_t}{(1+r)^t}\); accept if \(NPV>0\).
- IRR: \(r^*\) solving \(NPV(r^*)=0\); may be multiple/non-existent with non-conventional
  cash flows; MIRR resolves reinvestment assumption.
- Profitability index \(PI=PV(\text{future CF})/I_0\); payback and discounted payback (ignore
  post-payback cash flows).
- Equivalent annual annuity for unequal lives: \(EAA=NPV\cdot r/(1-(1+r)^{-T})\).
- Incremental cash flows: include opportunity costs and working capital; exclude sunk costs
  and financing costs (captured in the discount rate).
- Real option value: \(NPV_{with\ option}=NPV_{static}+Option\ value\) (value via binomial
  lattice — see `derivatives`).
- Asset growth: \(AG_t=TA_t/TA_{t-1}-1\).

**Practical example (procedure).** Build an asset-growth signal from annual filings available
at each rebalance; test decile spreads net of costs; check whether the effect survives
controls for profitability and size and differs across sub-periods.

**Python**
```python
import numpy as np
from scipy.optimize import brentq
def npv(rate, cfs):  return np.sum(np.asarray(cfs) / (1 + rate) ** np.arange(len(cfs)))
def irr(cfs, lo=-0.99, hi=10.0):
    """Single IRR via bracketing; raises if no sign change (do not guess)."""
    return brentq(lambda r: npv(r, cfs), lo, hi)
```

**R**
```r
npv <- function(r, cf) sum(cf / (1 + r)^(seq_along(cf) - 1))
irr <- function(cf) uniroot(function(r) npv(r, cf), c(-0.99, 10))$root
```

**Stata 18**
```stata
mata:
real scalar npv(real scalar r, real rowvector cf) return(sum(cf :/ (1+r):^(0..cols(cf)-1)))
end
```
Stata is appropriate for the asset-growth panel regressions; NPV mechanics are simpler in Python.

**Assumptions and limitations.** Cash-flow forecasts are the dominant source of error; the
discount rate must match the project's risk, not the firm's average risk.

**Common mistakes**
- Discounting nominal cash flows at real rates (or vice versa).
- Ranking mutually exclusive projects by IRR instead of NPV.
- Including interest expense in project cash flows and also in the discount rate.

---

## 3. Cost of Capital

**Theory and financial application.** The weighted average cost of capital is the hurdle rate
for average-risk investments and the discount rate for FCFF valuation. CQTI uses it in
valuation models and as a sanity bound on implied returns.

**Key formulas**
- \(WACC=\frac{E}{V}r_E+\frac{D}{V}r_D(1-T_c)+\frac{P}{V}r_P\) (market-value weights; target
  structure where appropriate).
- CAPM: \(r_E=R_f+\beta_L(E[R_m]-R_f)\) (+ size/country premia only if justified and disclosed).
- Hamada: \(\beta_L=\beta_U[1+(1-T_c)D/E]\); unlever peers, take median, relever.
- Cost of debt: yield to maturity on long-term debt, or \(R_f+\) rating-implied spread; for
  distressed firms, expected return \(\neq\) promised yield.
- Implied cost of equity: discount rate equating price to forecast cash flows (Gordon:
  \(r_E=D_1/P_0+g\); residual-income-based ICC).
- Country risk premium (sovereign spread × relative equity volatility) — a modelling choice,
  not a law.

**Practical example (procedure).** Estimate bottom-up betas for an industry: regress weekly
excess returns of peers on a market index over a fixed window (HAC SEs), unlever with each
peer's market D/E, compute median and dispersion, relever to the target's structure; report a
range, not a point.

**Python**
```python
m = smf.ols("ex_ret ~ mkt_ex", data=wk).fit(cov_type="HAC", cov_kwds={"maxlags": cfg["nw_lags"]})
beta_l = m.params["mkt_ex"]
beta_u = beta_l / (1 + (1 - tax) * de)
wacc = we * (rf + beta_relev * erp) + wd * rd * (1 - tax)
```
Blume adjustment \(\beta_{adj}=\tfrac23\hat\beta+\tfrac13\) or Vasicek shrinkage may be applied
— document the choice.

**R**
```r
beta <- coef(lm(ex_ret ~ mkt_ex, data = wk))["mkt_ex"]
```

**Stata 18**
```stata
tsset week
newey ex_ret mkt_ex, lag(`L')
rolling _b, window(156) saving(betas, replace): regress ex_ret mkt_ex
```

**Assumptions and limitations.** The equity risk premium is not observable; estimates
(historical, survey, implied) differ widely. Beta is unstable and depends on index, frequency
and window. Book-value weights misstate WACC.

**Common mistakes**
- Mixing a local-currency cash flow with a foreign-currency discount rate.
- Using book-value weights or current, non-target structure without justification.
- Treating the WACC as constant when leverage is expected to change materially.
- Presenting a single WACC without sensitivity ranges.

---

## 4. Capital Structure

**Theory and financial application.** Modigliani–Miller: without taxes and frictions,
financing does not change firm value. With taxes, debt adds a tax shield; with distress costs
and agency costs, an interior optimum exists (trade-off theory). Pecking-order theory predicts
internal funds first, then debt, then equity, because of information asymmetry. For trading:
leverage changes, equity issuance and debt issuance are informative events; leverage affects
equity beta and credit risk.

**Key formulas**
- MM II (no taxes): \(r_E=r_A+(r_A-r_D)D/E\).
- With taxes: \(V_L=V_U+T_cD\) (permanent debt); \(r_E=r_A+(r_A-r_D)(1-T_c)D/E\).
- Trade-off: \(V_L=V_U+PV(\text{tax shield})-PV(\text{distress costs})-PV(\text{agency costs})\).
- Degree of operating leverage \(DOL=\%\Delta EBIT/\%\Delta Sales\); financial leverage
  \(DFL=EBIT/(EBIT-Int)\); total \(DTL=DOL\times DFL\).
- Merton structural view: equity is a call on assets with strike = debt face value (links to
  `fixed-income` and `derivatives`).

**Practical example (procedure).** Event study of seasoned equity offering announcements:
compute CARs over \([-1,+1]\) and drift over \([+2,+250]\) using a factor-model benchmark,
calendar-time portfolios to avoid overlapping-event bias, and report net-of-cost tradability.

**Implementation.** Leverage panels: Python statsmodels / R `lm` / Stata `xtreg, fe`. Partial
adjustment toward target leverage:
\(\Delta Lev_{it}=\lambda(Lev^*_{it}-Lev_{i,t-1})+\varepsilon\) — dynamic panel bias makes OLS-FE
inconsistent; Stata `xtabond2` (user-written, approval) or built-in `xtdpdsys` / `xtabond` for
GMM.
```stata
xtset firm_id fyear
xtdpdsys lev size prof tang mtb, lags(1) twostep vce(robust)
estat abond
estat sargan
```

**Assumptions and limitations.** Target leverage is unobserved; tests of trade-off vs pecking
order are weak and sensitive to specification.

**Common mistakes**
- Using book leverage when the theory concerns market leverage (or not reporting both).
- Ignoring leases and pensions as debt-like obligations.
- Interpreting the Hamada formula as exact when debt is risky (\(\beta_D>0\)).

---

## 5. Dividend Policy and Share Repurchases

**Theory and financial application.** Under MM, payout policy is irrelevant; in practice taxes,
signalling, agency (free cash flow) and clientele effects matter. Dividend initiations,
omissions, cuts and buyback announcements are tradable events if reactions are incomplete; the
evidence must be re-measured. Payout data also feed value/yield factors and DDM valuation.

**Key formulas**
- Payout ratio \(D/NI\); dividend yield \(D/P\); total shareholder yield
  \((D+\text{net buybacks})/MV\); net payout = dividends + repurchases − issuance.
- Lintner smoothing: \(\Delta D_t=a+c(\pi EPS_t-D_{t-1})+u_t\), speed \(c\), target payout \(\pi\).
- Sustainable growth \(g=b\times ROE\), \(b=1-\text{payout}\).
- Ex-dividend price drop \(\Delta P\approx D\cdot(1-t_d)/(1-t_g)\) (Elton–Gruber).

**Practical example (procedure).** Test the dividend-cut event: identify cuts from declared
dividend history (not inferred from price), align to declaration timestamp, compute CARs and
post-event drift with calendar-time portfolios; separately test net-payout yield as a factor.

**Python**
```python
def car(ret, bench, event_idx, window):
    """Cumulative abnormal return over [event+window[0], event+window[1]] (trading days)."""
    a, b = event_idx + window[0], event_idx + window[1]
    return (ret.iloc[a:b+1] - bench.iloc[a:b+1]).sum()
```
Use an estimation window ending before the event window (e.g. \([-250,-30]\)) to fit the
benchmark model.

**R / Stata 18.** Lintner model: `lm` / `regress` on firm panels; Stata `xtreg` with firm
fixed effects; event studies via `eventstudy2` (user-written, approval) or the explicit loop
pattern above.

**Common mistakes**
- Using special dividends as regular dividend changes.
- Confusing buyback **authorizations** with executed repurchases.
- Ignoring ex-dividend price adjustments when computing total returns.

---

## 6. Working Capital Management

**Theory and financial application.** Working capital ties up cash; efficient firms convert
sales to cash faster. Deteriorating working capital can precede earnings disappointments and
liquidity stress; it links to accruals (`financial-statement-analysis`).

**Key formulas**
- Cash conversion cycle \(CCC=DSO+DIO-DPO\).
- Net working capital \(NWC=(CA-Cash)-(CL-STD)\).
- Cost of trade credit forgone: \(\left(1+\frac{disc}{1-disc}\right)^{365/(N-d)}-1\) for terms
  "disc/d net N".
- Liquidity runway (cash burn firms): \(Cash/\text{monthly operating cash burn}\).

**Practical example (procedure).** Rank firms within industry by year-over-year change in CCC;
test whether worsening CCC predicts negative earnings surprises and returns; control for
growth (fast growers legitimately expand working capital).

**Implementation.** Python/R/Stata column arithmetic with lags (`groupby().shift`, `ave`,
`L4.`). Stata is appropriate for industry-year fixed-effect regressions.

**Common mistakes**
- Comparing CCC across industries with different business models.
- Ignoring supply-chain financing / factoring that hides payables or receivables changes.
- Using year-end balances for highly seasonal firms.

---

## 7. Corporate Restructuring

**Theory and financial application.** Spin-offs, carve-outs, divestitures, tracking stocks,
leveraged recapitalizations and bankruptcies (Chapter 11 / 7, out-of-court exchanges) change
the scope and claims structure of a firm. They create forced selling (index deletions, mandate
constraints), information events and changes in risk that may be researched as signals.

**Key concepts and formulas**
- Sum-of-the-parts: \(V=\sum_jV_j-\text{holding-company discount}+\text{net cash}\).
- Spin-off stub analysis: parent value − spun-off value implies the value of remaining
  business.
- Absolute priority in bankruptcy and recovery rates (link to `fixed-income`).
- Index-deletion flows: forced selling ∝ index ownership share.

**Practical example (procedure).** Collect spin-off events with announcement, record and first
trading dates from filings (Form 10 / 8-K); test returns of newly listed spin-offs over fixed
horizons vs size- and industry-matched benchmarks using calendar-time portfolios.

**Implementation.** Event databases are built in Python from filings metadata; Stata/R used for
matched-sample and calendar-time regressions.

**Limitations.** Small samples; overlapping events; survivorship (failed spin-offs delisted).

**Common mistakes**
- Using completion date for announcement-based signals.
- Ignoring when-issued trading that precedes regular-way listing.
- Small-sample inference without bootstrap / calendar-time correction.

---

## 8. Mergers and Acquisitions

**Theory and financial application.** M&A creates value from synergies but targets typically
capture much of it via premiums; acquirer returns are documented as mixed. Merger arbitrage
(long target, short acquirer for stock deals) earns a spread for bearing deal-failure risk — an
insurance-like, negatively skewed payoff.

**Key formulas**
- Takeover premium \(=(Offer-P_{pre})/P_{pre}\) with \(P_{pre}\) measured before leaks.
- Synergy value \(=V_{AT}-(V_A+V_T)\); acquirer gain \(=\text{Synergy}-\text{Premium}\).
- Cash deal spread \(s=(Offer-P_T)/P_T\); stock deal spread with exchange ratio \(ER\):
  \(s=(ER\cdot P_A-P_T)/P_T\) (hedge \(ER\) shares of acquirer per target share).
- Implied completion probability (risk-neutral approximation):
  \(\pi=\frac{P_T-P_{fail}}{Offer-P_{fail}}\); \(P_{fail}\) is an estimate, not observable.
- Annualized spread \(=(1+s)^{365/days}-1\) — sensitive to expected close date.
- Accretion/dilution: pro-forma EPS vs standalone EPS (accounting, not value, metric).

**Practical example (procedure).** Construct a merger-arbitrage backtest from announced deals
(announcement timestamp, terms, outcome dates from filings); enter after announcement at a
realistic price; include borrow costs for the acquirer short, financing, and deal breaks; report
returns, skewness, worst-case losses, correlation with market drawdowns.

**Python**
```python
def deal_spread(p_t, offer_cash, ratio, p_a):
    value = offer_cash + ratio * p_a
    return value / p_t - 1
def implied_prob(p_t, deal_value, p_fail):
    return (p_t - p_fail) / (deal_value - p_fail)
```

**R / Stata 18.** Logit/probit for completion probability (`glm(binomial)` / `logit`) using
features known at announcement (hostility, regulatory overlap, financing, premium); event-study
regressions for acquirer CARs.
```stata
logit completed hostile cash_deal premium antitrust_overlap toehold, vce(robust)
estat classification
lroc
```

**Assumptions and limitations.** Completion models need deal outcomes, which create survivorship
issues if the dataset only contains completed deals. Market-implied probabilities embed risk
premia.

**Common mistakes**
- Building the deal universe from completed deals only (eliminates failures).
- Entering at the pre-announcement price.
- Ignoring the short leg's borrow availability and dividends.
- Treating spread as risk-free carry; deal breaks cluster in market stress.

---

## 9. Theoretical Frameworks vs. Empirical Evidence

| Framework | Empirical claim to re-test |
|---|---|
| MM irrelevance (benchmark) | Real-world payout/leverage effects exist via taxes, signalling, frictions |
| Pecking order / market timing | SEO and repurchase announcement drifts — magnitude contested, period-dependent |
| Agency theory | Governance-index return premia — evidence has weakened in later samples |
| Q-theory of investment | Asset-growth / investment factor returns |
| Risk-arbitrage as insurance selling | Merger-arb returns and their state-dependence |

Literature provides hypotheses; only CQTI measurements are results.

---

## 10. Integration with CQTI Architecture

| Component | Role |
|---|---|
| `data/` | Event tables (dividends, buybacks, issuance, M&A, spin-offs) with announcement timestamps and sources; governance snapshots by filing date |
| `models/` | WACC/beta estimators, NPV/IRR, completion-probability models, event-study engine |
| `strategies/` | Event-driven signals; investment/payout factors; NO TRADE when event data is incomplete or ambiguous |
| `risk/` | Deal-break and event-gap risk limits; concentration in event names; borrow availability checks |
| `backtesting/` | Event-time and calendar-time engines; corporate-action handling of prices |
| `R/`, `stata/` | Dynamic panel GMM, logit/probit, clustered panel regressions |

---

## 11. Validation Procedures

1. **Event-date audit:** sample events checked against the primary filing timestamp.
2. **Known-answer tests:** NPV/IRR/WACC/spread functions vs hand-calculated `SYNTHETIC` cases;
   IRR function raises when no sign change exists.
3. **Event-study validity:** estimation and event windows do not overlap; cross-sectional
   dependence handled (calendar-time portfolios or clustered SEs); bootstrap for small samples.
4. **Placebo tests:** pseudo-events on random dates should show no abnormal return.
5. **Robustness:** alternative benchmark models (market, Fama–French), windows, sub-periods.
6. **Out-of-sample:** holdout period; multiple-testing log for window/benchmark variants.
7. **Cross-language:** event-study CARs and GMM estimates reconciled across tools.

## 12. Reproducibility Requirements

Event-table snapshots hashed; event-identification rules versioned in config; estimation-window
and benchmark choices recorded; run manifest per CLAUDE.md §11.

## 13. Tool and Data Availability (checked 2026-12-04)

- Python: pandas, statsmodels, scipy available. No corporate-events or governance dataset
  ingested; sources (SEC filings metadata, licensed vendors) require approval.
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`): `lmtest` installed; `sandwich`, `plm`, `fixest` not installed (require approval).
- Stata 18: not located; user-written `reghdfe`, `xtabond2`, `eventstudy2` require approval;
  built-in `xtdpdsys`, `xtabond`, `logit` suffice for core work.

## 14. Analyst Checklist

- [ ] Event dates = first public timestamp; source cited
- [ ] Universe includes failed/withdrawn events
- [ ] Benchmark model estimated on a pre-event window
- [ ] Cross-sectional dependence and overlapping events handled
- [ ] Borrow, financing and transaction costs included
- [ ] Placebo and robustness tests run
- [ ] No MNPI used; only public information
- [ ] Conclusion allows "insufficient evidence" / NO TRADE
