---
name: equity-investments
description: CQTI's equity investments framework (CFA topic area: Equity Investments). Use when research involves equity market structure and microstructure, security analysis, industry and competitive analysis, company valuation (DCF, FCFF/FCFE, dividend discount, residual income, relative valuation and multiples), equity risk and return (factor models, anomalies), or equity portfolio strategies (factor, index, long–short, sector rotation) — in Python, R or Stata 18. Enforces point-in-time inputs, realistic equity trading costs, no fabricated prices or valuations, and NO TRADE when evidence is insufficient.
---

# Equity Investments — CQTI Research Framework

**CFA topic area:** Equity Investments (links: Financial Statement Analysis, Corporate Issuers,
Portfolio Management, Quantitative Methods).
**Status of this document:** methodology guidance. It contains no market data, no valuations
and no results. All explanations are original to CQTI and are not taken from CFA Institute
curriculum text.

---

## 0. How to Use This Skill

1. State the equity hypothesis (mispricing, risk premium, or behavioral) with its economic
   rationale and who is on the other side of the trade.
2. Specify universe (survivorship-free where possible), rebalance timing, and data lags.
3. Compute valuations and signals in tested code; never quote a "fair value" not produced by a
   model run on documented inputs.
4. Backtest with the equity cost model (spread, commission, impact, borrow) and validate per the
   `quantitative-methods` skill.
5. Pass every proposed portfolio through the risk engine; NO TRADE is a valid conclusion.

### Hard rules (inherited from CLAUDE.md §2)

- No invented prices, multiples, growth rates, target prices or valuation outputs.
- A model-derived intrinsic value is an **estimate under assumptions**, reported with
  sensitivity ranges — never as a recommendation or a fact.
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(P_0\) | current price; \(V_0\) model value |
| \(D_t, E_t, B_t\) | dividends, earnings, book value per share |
| \(r\) | required return on equity; \(g\) growth rate |
| \(FCFF, FCFE\) | free cash flow to firm / equity |
| \(RI_t=E_t-rB_{t-1}\) | residual income |
| \(f_t\) | factor returns |

---

## 1. Equity Market Structures

**Theory and financial application.** Market structure determines execution cost and data
quality. Order-driven (limit order book), quote-driven (dealer), and hybrid markets; auctions at
open/close; lit vs dark venues; fragmentation across exchanges; tick sizes; short-sale rules;
circuit breakers. Index construction (price-, value-, equal-, float-weighted) and index
rebalancing create predictable flows.

**Key formulas**
- Quoted spread \(=Ask-Bid\); relative spread \(=(Ask-Bid)/Mid\).
- Effective spread \(=2\,|P_{trade}-Mid|\); realized spread and price impact decomposition.
- Roll (1984) implied spread from serial covariance: \(s=2\sqrt{-\operatorname{Cov}(\Delta P_t,\Delta P_{t-1})}\).
- Amihud illiquidity \(ILLIQ=\frac1D\sum_d|R_d|/\text{DollarVolume}_d\).
- Square-root impact model: \(\text{Impact}\approx k\,\sigma\sqrt{Q/ADV}\) (\(k\) calibrated, not
  assumed).
- Margin: leverage and margin-call price \(P_{call}=P_0\frac{1-IM}{1-MM}\) for a long position.

**Practical example (procedure).** For each stock in the universe, estimate a daily cost
estimate from available data (Corwin–Schultz high–low spread estimator or Roll measure if no
quotes) and Amihud illiquidity; feed them into `config/` cost tiers; report the sensitivity of a
strategy's net returns to cost tier assumptions.

**Python**
```python
import numpy as np
dv = df.close * df.volume
df["amihud"] = (df.ret.abs() / dv).groupby(df.ticker).transform(lambda x: x.rolling(21).mean())
def roll_spread(dp):
    c = np.cov(dp[1:], dp[:-1])[0, 1]
    return 2 * np.sqrt(-c) if c < 0 else np.nan   # undefined when covariance >= 0
```

**R**
```r
amihud <- ave(abs(df$ret) / (df$close * df$volume), df$ticker, FUN = function(x) stats::filter(x, rep(1/21, 21), sides = 1))
```

**Stata 18**
```stata
xtset id date
gen double illiq = abs(ret)/(close*volume)
tssmooth ma illiq21 = illiq, window(20 1 0)   // per panel after xtset
```

**Assumptions and limitations.** Daily-data spread estimators are noisy; true implementation
cost depends on order size, urgency and venue. Free daily data contain no quotes.

**Common mistakes**
- Assuming execution at the close price with zero cost.
- Ignoring that small/illiquid stocks drive many anomaly returns.
- Ignoring short-sale constraints (hard-to-borrow, uptick-style rules).

---

## 2. Security Analysis

**Theory and financial application.** Security analysis combines business understanding,
financial statements and valuation to estimate whether price differs from value. In a
systematic setting, this becomes a set of measurable characteristics (quality, value, growth,
momentum, risk) computed consistently across many securities. Fundamental judgement is
translated into explicit, testable rules.

**Framework**
1. Business model and revenue drivers → measurable KPIs.
2. Financial quality (see `financial-statement-analysis`).
3. Valuation (§4–§7).
4. Catalysts and expectations (analyst revisions, earnings surprises).
5. Risk: leverage, cyclicality, liquidity, governance.

**Key formulas**
- Standardized unexpected earnings: \(SUE=(E_t-E_{t-4})/\sigma(E_t-E_{t-4})\) (seasonal random
  walk) or vs consensus where licensed.
- Earnings-announcement return \(EAR=\sum_{d=-1}^{+1}(R_d-R_{m,d})\).
- Revision ratio \(=(\#up-\#down)/\#estimates\).

**Practical example (procedure).** Test post-earnings-announcement drift: compute SUE at each
announcement timestamp (after-close announcements trade next day), sort into deciles, hold for a
fixed horizon, report net returns, turnover and capacity.

**Implementation.** Python pandas for event construction; Stata `xtreg` / R `lm` for panel
tests with clustered SEs. Announcement timestamps must include time-of-day to set the first
tradable bar.

**Common mistakes**
- Using the announcement date when the release was after the close.
- Using restated earnings in SUE.
- Ignoring that consensus data are licensed and must be point-in-time.

---

## 3. Industry and Competitive Analysis

**Theory and financial application.** Industry structure shapes profitability persistence.
Frameworks: Porter's five forces, industry life cycle, concentration, barriers to entry,
cyclicality, regulatory exposure. Quantitatively: industry classification for neutralization,
concentration measures, industry momentum, cross-industry lead–lag.

**Key formulas**
- Herfindahl–Hirschman Index \(HHI=\sum_i s_i^2\) (market shares \(s_i\), from sales).
- Concentration ratio \(CR_k=\sum_{i=1}^k s_i\).
- Profitability persistence: \(ROIC_{t+1}-\overline{ROIC}_{ind}=\phi(ROIC_t-\overline{ROIC}_{ind})\).
- Industry momentum: past \(k\)-month industry return (value-weighted).
- Operating leverage by industry: \(\%\Delta EBIT/\%\Delta Sales\).

**Practical example (procedure).** Compute HHI by industry-year from firm sales in the universe
(noting the universe excludes private firms and imports); test whether persistence \(\phi\)
differs between concentrated and fragmented industries using panel regressions with
industry-year controls.

**Implementation.** HHI via `groupby` sums (Python), `ave` (R), `egen total` (Stata).

**Assumptions and limitations.** Listed-firm sales understate the true market; classifications
(GICS, SIC, NAICS) differ and change over time; five-forces analysis is qualitative — convert
to proxies before testing.

**Common mistakes**
- Applying current industry classification retroactively.
- Treating qualitative "moat" narratives as evidence.
- Neutralizing by industry with too-fine groups (few members per group, noisy demeaning).

---

## 4. Company Valuation — Framework

**Theory and financial application.** Intrinsic value = present value of expected future cash
flows to the claimholder, discounted at a rate reflecting their risk. Approaches: absolute
(DCF, DDM, residual income), relative (multiples), asset-based (NAV, liquidation), and
option-based (real options; equity as a call). In CQTI, valuations generate **value signals**
(price relative to model value) and **implied expectations** (growth or return implied by price).

**Principles**
- Consistency: FCFF ↔ WACC → enterprise value; FCFE ↔ cost of equity → equity value;
  nominal ↔ nominal, currency ↔ currency.
- Terminal value usually dominates; test sensitivity to \(g\), \(r\), and terminal margins.
- Reverse-engineering (implied growth or implied return) avoids inventing forecasts.

**Common mistakes (all valuation models)**
- Terminal growth above long-run nominal economic growth, or \(g\ge r\).
- Inconsistent inflation, currency or capital-structure assumptions.
- Point estimates without sensitivity grids.

---

## 5. DCF and Dividend Discount Models

**Key formulas**
- Gordon growth: \(V_0=\frac{D_1}{r-g}\), \(r>g\).
- Multi-stage DDM: \(V_0=\sum_{t=1}^{n}\frac{D_t}{(1+r)^t}+\frac{D_{n+1}/(r-g)}{(1+r)^n}\).
- H-model: \(V_0=\frac{D_0(1+g_L)+D_0H(g_S-g_L)}{r-g_L}\), \(H\) = half the decline period.
- FCFF: \(EV=\sum\frac{FCFF_t}{(1+WACC)^t}+\frac{FCFF_{n+1}/(WACC-g)}{(1+WACC)^n}\);
  equity = EV − net debt − other claims.
- FCFE discounted at \(r_E\).
- Implied growth: solve \(P_0=V_0(g)\); implied return: solve \(P_0=V_0(r)\).
- Justified P/E from Gordon: \(P_0/E_1=\text{payout}/(r-g)\).

**Practical example (procedure).** For each stock, compute the market-implied long-run growth
rate from a two-stage FCFF model with standardized, documented assumptions (sector median
margins, cost of capital from the `corporate-issuers` method); rank stocks on implied growth
relative to sector peers; test whether the ranking predicts returns.

**Python**
```python
import numpy as np
from scipy.optimize import brentq
def two_stage_value(cf1, g1, n, g2, r):
    """Explicit stage n years at g1, then Gordon at g2. Requires r > g2."""
    if r <= g2: raise ValueError("r must exceed terminal growth")
    t = np.arange(1, n + 1); cf = cf1 * (1 + g1) ** (t - 1)
    pv = np.sum(cf / (1 + r) ** t)
    tv = cf[-1] * (1 + g2) / (r - g2) / (1 + r) ** n
    return pv + tv
def implied_g1(price_ev, cf1, n, g2, r, lo=-0.5, hi=1.0):
    return brentq(lambda g: two_stage_value(cf1, g, n, g2, r) - price_ev, lo, hi)
```

**R**
```r
two_stage <- function(cf1, g1, n, g2, r) { t <- 1:n; cf <- cf1*(1+g1)^(t-1)
  sum(cf/(1+r)^t) + cf[n]*(1+g2)/(r-g2)/(1+r)^n }
uniroot(function(g) two_stage(cf1, g, n, g2, r) - ev, c(-0.5, 1))$root
```

**Stata 18.** Valuation mechanics are better in Python/R; use Stata for testing whether
implied-growth rankings predict returns (`xtreg`, `newey`). Mata can replicate the formula for
cross-checks.

**Assumptions and limitations.** Highly sensitive to \(r-g\); cash-flow forecasts are uncertain;
DDM suits stable payers only.

---

## 6. Relative Valuation and Multiples

**Theory and financial application.** Multiples price a firm relative to comparable firms;
they embed implicit growth, risk and profitability assumptions. Value factors (B/P, E/P, CF/P,
EV/EBITDA, S/P) are systematic versions.

**Key formulas**
- \(P/E\), \(P/B\), \(P/S\), \(P/CF\), \(EV/EBITDA\), \(EV/Sales\), dividend yield.
- Use yields (E/P, B/P) for ranking — they behave sensibly through zero/negative earnings.
- Justified \(P/B=(ROE-g)/(r-g)\).
- Harmonic mean for averaging multiples: \(\bar M_H=n/\sum(1/M_i)\).
- Regression-based multiple: \(\ln(P/B)_i=a+b\,ROE_i+c\,g_i+d\,\beta_i+\varepsilon_i\);
  residual = relative cheapness controlling for fundamentals.

**Practical example (procedure).** Build a composite value score from sector-neutral ranks of
B/P, E/P, CF/P and EV/EBITDA yields; compare with a regression-residual P/B measure; test both
out-of-sample net of costs; report correlation with the momentum factor (value–momentum
interaction).

**Python**
```python
for c in ["bp", "ep", "cfp", "ebitda_ev"]:
    df[f"{c}_z"] = df.groupby(["date", "sector"])[c].transform(lambda x: (x - x.mean()) / x.std())
df["value"] = df[[f"{c}_z" for c in ["bp", "ep", "cfp", "ebitda_ev"]]].mean(axis=1, skipna=True)
```

**R / Stata 18.** Cross-sectional regressions per date (`lm` in a loop / `statsby`);
Fama–MacBeth via `statsby` + `newey` on coefficient series.
```stata
statsby _b, by(month) saving(fm, replace): regress ln_pb roe g beta
use fm, clear
tsset month
newey _b_roe, lag(`L')
```

**Common mistakes**
- Arithmetic mean of P/E (dominated by near-zero earnings).
- Mixing EV numerators with equity-level denominators.
- Peer sets chosen after seeing results.
- Using stale market caps with current fundamentals or vice versa.

---

## 7. Residual Income Valuation

**Theory and financial application.** Value equals book value plus PV of future residual
income — earnings in excess of the required return on book equity. Relies on clean-surplus
accounting; less sensitive to terminal value than DCF because book value anchors value.

**Key formulas**
- \(V_0=B_0+\sum_{t=1}^{\infty}\frac{E_t-rB_{t-1}}{(1+r)^t}=B_0+\sum\frac{(ROE_t-r)B_{t-1}}{(1+r)^t}\).
- Persistence (fade) model: terminal \(RI\) decays with factor \(\omega\in[0,1]\):
  \(TV=\frac{RI_{T+1}}{(1+r-\omega)(1+r)^T}\).
- Implied cost of capital (Gebhardt–Lee–Swaminathan style): \(r\) solving \(P_0=V_0(r)\).

**Practical example (procedure).** Compute V/P from a residual-income model using model-based
earnings forecasts (see FSA §7, not hand-entered) and ROE fade to industry median; test V/P vs
B/P as predictors.

**Implementation.** Same pattern as §5; enforce clean surplus in `SYNTHETIC` tests
(\(B_t=B_{t-1}+E_t-D_t\)).

**Common mistakes**
- Violating clean surplus (OCI, buybacks) without adjustment.
- Negative or tiny book equity breaking the model.
- Using the same forecasts that are being tested as the "signal" without out-of-sample checks.

---

## 8. Equity Risk and Return

**Theory and financial application.** Expected equity returns are explained in theory by
exposures to systematic risks (CAPM, APT, ICAPM) or, alternatively, by behavioral mispricing and
limits to arbitrage. Empirically, characteristics such as value, size, momentum, profitability,
investment and low volatility have been documented with varying robustness; replication studies
show many published anomalies fail out-of-sample or after costs.

**Key formulas**
- CAPM: \(E[R_i]-R_f=\beta_i(E[R_m]-R_f)\).
- Multifactor: \(R_{i,t}-R_{f,t}=\alpha_i+\sum_k\beta_{ik}f_{k,t}+\varepsilon_{i,t}\).
- Cross-sectional pricing (Fama–MacBeth): \(R_{i,t}=\gamma_{0,t}+\gamma_t^\top\beta_i+\eta_{i,t}\).
- GRS test of joint alphas: \(\frac{T-N-K}{N}\left(1+\bar f^\top\hat\Omega^{-1}\bar f\right)^{-1}\hat\alpha^\top\hat\Sigma^{-1}\hat\alpha\sim F_{N,T-N-K}\).
- Momentum: return from \(t-12\) to \(t-2\) (skip the most recent month for short-term reversal).
- Idiosyncratic volatility: residual st. dev. from factor regression.
- Equity risk premium estimates: historical average, Gordon-implied \(D/P+g\), survey — each with
  uncertainty.

**Practical example (procedure).** Construct size, value, momentum, profitability and investment
factors from CQTI data with documented breakpoints (e.g. NYSE-style size breakpoints if
exchange data allow); compare with a published factor library (where licence permits) as a
replication check; test strategy alphas with GRS and HAC t-stats.

**Implementation.** Python for factor construction; Stata `statsby`/`newey` and R `lm` for
Fama–MacBeth cross-checks. GRS implemented in Python with a unit test on `SYNTHETIC` data with
known zero alphas (size test: rejection rate ≈ nominal \(\alpha\)).

**Common mistakes**
- Equal-weighted factor returns dominated by microcaps.
- Momentum including the most recent month.
- Testing alphas against the same factors used to build the strategy (mechanical results).
- Ignoring factor crowding and momentum crashes.

---

## 9. Equity Portfolio Strategies

**Theory and financial application.** Strategies range from passive (full replication,
sampling, optimization-based tracking) to active (fundamental, factor/smart beta, long–short
market-neutral, sector rotation, statistical arbitrage, event-driven). Active return
\(=\sum(w_p-w_b)R\); the information ratio depends on skill and breadth (fundamental law:
\(IR\approx IC\sqrt{BR}\times TC\), with transfer coefficient \(TC\)).

**Key formulas**
- Tracking error \(TE=\sigma(R_p-R_b)\); active share \(=\tfrac12\sum|w_{p,i}-w_{b,i}|\).
- Long–short dollar neutral: \(\sum_{L}w=\sum_{S}|w|\); beta neutral: \(\sum w_i\beta_i=0\).
- Signal → weights: rank-to-weight \(w_i\propto\text{rank}_i-\overline{\text{rank}}\), or
  optimizer with risk model and cost term (see `portfolio-management`).
- Information coefficient \(IC=\operatorname{corr}(\text{signal}_t,R_{t+1})\) (Spearman); IC
  decay over horizons informs rebalance frequency.
- Capacity: AUM at which impact costs erase expected alpha.

**Practical example (procedure).** For a candidate signal, compute monthly Spearman IC, IC
t-stat (HAC), IC decay over 1–12 months, and turnover; translate to a sector- and beta-neutral
long–short portfolio with position limits; backtest net of costs and borrow; estimate capacity
with the impact model.

**Python**
```python
ic = df.groupby("date").apply(lambda g: g["signal"].corr(g["ret_fwd"], method="spearman"))
ic_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(ic.count()))      # i.i.d.; prefer HAC (see QM §6)
```

**R / Stata 18.** IC series via `cor(method = "spearman")` by date; Stata `spearman` within
`statsby`, then `newey` on the IC series.

**Assumptions and limitations.** Backtested IC overstates live IC (selection, costs, decay);
short books face borrow constraints and recalls.

**Common mistakes**
- Rebalancing more often than the signal's IC decay justifies.
- Ignoring that the short leg contributes most of some anomalies' returns but is costliest.
- Overlooking sector or beta bets hidden in a "neutral" portfolio.

---

## 10. Theoretical Frameworks vs. Empirical Evidence

| Framework | Status in CQTI |
|---|---|
| Efficient markets (weak/semi-strong/strong) | Benchmark null hypothesis; anomalies must beat it net of costs |
| CAPM / APT / ICAPM | Theoretical models; empirical fit is weak for CAPM — test, don't assume |
| Valuation identities (DDM, RI, DCF) | Mathematical identities given inputs; predictive power of derived signals is empirical |
| Factor premia | Documented in literature with publication decay and data-mining concerns; re-test |
| Behavioral explanations | Hypotheses about mechanism; require evidence distinguishing them from risk stories |

---

## 11. Integration with CQTI Architecture

| Component | Role |
|---|---|
| `data/market/` | Prices, volumes, corporate actions, shares outstanding, delisting returns |
| `data/processed/` | Point-in-time fundamentals, industry classifications by date |
| `models/` | Valuation engines (DCF/DDM/RI, implied growth/return), factor construction, cost models |
| `strategies/` | Signal → weights, sector/beta neutrality, NO TRADE when signal is weak or data stale |
| `portfolio/` | Optimization with risk model and cost penalty |
| `risk/` | Exposure, concentration, liquidity (ADV), borrow availability, crowding — veto authority |
| `backtesting/` | Next-bar execution, delisting handling, cost and borrow modelling |
| `R/`, `stata/` | Fama–MacBeth, panel regressions, GRS cross-checks |

---

## 12. Validation Procedures

1. **Survivorship check:** universe includes delisted names and delisting returns, or the
   limitation is stated.
2. **Look-ahead tests:** perturb future prices/fundamentals; past signals unchanged.
3. **Known-answer tests:** valuation functions vs hand calculations; \(r\le g\) raises.
4. **Factor replication:** CQTI factors correlate with a reference library where licence allows.
5. **Robustness:** value- vs equal-weighting, size buckets, sector-neutral vs not, sub-periods,
   alternative breakpoints, 2× costs.
6. **Out-of-sample and multiple testing:** holdout; count signal variants; deflated Sharpe.
7. **Capacity and implementation:** net returns at realistic AUM; borrow availability.
8. **Cross-language:** Fama–MacBeth and GRS reconciled across tools.

## 13. Reproducibility Requirements

Universe membership snapshots by date; breakpoints and classification versions recorded;
valuation assumptions (ERP, terminal growth, fade) in config; run manifest per CLAUDE.md §11.

## 14. Tool and Data Availability (checked 2026-12-04)

- Python: pandas, numpy, scipy, statsmodels, scikit-learn, vectorbt, duckdb available.
- `yfinance` is research-grade only: survivorship-biased (no delisted names), adjusted-price
  revisions, limited fundamentals. Any study using it must state these limitations.
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); Stata 18 not located.

## 15. Analyst Checklist

- [ ] Hypothesis states economic rationale and counterparty
- [ ] Universe and survivorship treatment documented
- [ ] Signals use only data available at decision time; next-bar execution
- [ ] Valuation outputs reported with sensitivity, never as targets/recommendations
- [ ] Costs, impact and borrow included; capacity estimated
- [ ] Alpha tested against appropriate factors with HAC/GRS
- [ ] Variants counted; out-of-sample holdout untouched
- [ ] Risk engine applied; NO TRADE share reported
