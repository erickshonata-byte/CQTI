---
name: financial-statement-analysis
description: CQTI's financial statement analysis framework (CFA topic area: Financial Statement Analysis). Use when building, reviewing or validating anything that uses company accounting data — income statement, balance sheet and cash flow analysis, ratios and profitability decomposition, revenue/expense recognition, inventory and long-lived assets, reporting and earnings quality, manipulation-risk screens (accruals, Beneish, Piotroski, Altman), forecasting and three-statement modelling, or fundamental inputs to equity valuation and factor research — in Python, R or Stata 18. Enforces point-in-time fundamentals, no fabricated financial data, and NO TRADE when evidence is insufficient.
---

# Financial Statement Analysis — CQTI Research Framework

**CFA topic area:** Financial Statement Analysis (links: Equity Investments, Corporate Issuers,
Quantitative Methods, Ethics).
**Status of this document:** methodology guidance. It contains no company data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.

---

## 0. How to Use This Skill

1. State the research question as a hypothesis (CLAUDE.md §6), e.g. "firms with low accruals
   subsequently outperform high-accrual firms, net of costs".
2. Identify which statement lines are needed and **when each value became public** (filing
   date, not fiscal period end).
3. Build features with tested code from point-in-time data in `data/processed/`.
4. Apply the accounting adjustments in this skill before comparing firms.
5. Test with the procedures in the `quantitative-methods` skill; judge economic significance
   net of costs.
6. Record provenance; conclude "insufficient evidence" / NO TRADE where warranted.

### Hard rules (inherited from CLAUDE.md §2)

- Never invent revenue, earnings, balance-sheet values, ratios or estimates. If a value has
  not been loaded from a documented source and computed in code, it does not exist.
- Fundamental data is keyed by **availability date** (filing/acceptance timestamp), never by
  period end. Restated values must not overwrite as-first-reported values.
- Worked examples below describe procedures; they imply no results. Test fixtures use seeded
  `SYNTHETIC` statements.

### Notation

| Symbol | Meaning |
|---|---|
| \(Rev, COGS, SGA\) | revenue, cost of goods sold, selling/general/admin expense |
| \(EBIT, EBITDA, NI\) | operating income, EBIT + D&A, net income |
| \(CFO, CFI, CFF\) | cash flow from operations / investing / financing |
| \(TA, TL, BE\) | total assets, total liabilities, book equity |
| \(NOA\) | net operating assets = operating assets − operating liabilities |
| \(t\) | fiscal period; \(\tau\) availability (filing) date |
| \(\overline{X}\) | average of opening and closing balance |

---

## 1. Income Statement, Balance Sheet and Cash Flow Statement

**Theory and financial application.** The three statements are linked by double-entry
accounting: net income flows into retained earnings; the change in cash on the balance sheet
equals the sum of the three cash-flow sections. Quantitative uses: constructing fundamental
factors (profitability, investment, leverage), screening for data errors via the accounting
identities, and building forecast models for valuation.

**Key relationships**
- Balance-sheet identity: \(TA=TL+BE\).
- Clean-surplus relation: \(BE_t=BE_{t-1}+NI_t-D_t\) (+ other comprehensive income and
  capital transactions; deviations reveal dirty-surplus items).
- Cash reconciliation: \(\Delta Cash=CFO+CFI+CFF+FX\ effect\).
- Indirect CFO: \(CFO=NI+D\&A-\Delta NWC_{op}+\text{other non-cash items}\).
- Free cash flow to the firm: \(FCFF=EBIT(1-t)+D\&A-CapEx-\Delta NWC\).
- Free cash flow to equity: \(FCFE=FCFF-Int(1-t)+\text{net borrowing}\).

**Practical example (procedure).** For every firm-quarter in the universe, compute the
three identities above from loaded data; flag rows where the balance-sheet identity or cash
reconciliation fails beyond a configured tolerance; quarantine them (CLAUDE.md §5) and report
the flag rate by source and year.

**Python**
```python
import duckdb
con = duckdb.connect("data/cqti.duckdb", read_only=True)
f = con.sql("""SELECT cik, fiscal_period, filed_at, total_assets, total_liabilities,
                      total_equity, cfo, cfi, cff, fx_effect, cash, cash_lag
               FROM read_parquet('data/processed/fundamentals/*.parquet')""").df()
tol = cfg["identity_tolerance"]                     # relative tolerance from config
f["bs_gap"] = (f.total_assets - f.total_liabilities - f.total_equity) / f.total_assets
f["cf_gap"] = (f.cash - f.cash_lag) - (f.cfo + f.cfi + f.cff + f.fx_effect.fillna(0))
f["flag"] = (f.bs_gap.abs() > tol) | (f.cf_gap.abs() > tol * f.total_assets)
```
Note: whether minority interest sits inside `total_equity` varies by source — document it.

**R**
```r
f$bs_gap <- with(f, (total_assets - total_liabilities - total_equity) / total_assets)
table(abs(f$bs_gap) > tol)
```

**Stata 18**
```stata
import delimited using "data/processed/exports/fundamentals.csv", clear   // scripted export
gen double bs_gap = (total_assets - total_liabilities - total_equity)/total_assets
count if abs(bs_gap) > `tol'
```

**Assumptions and limitations.** Vendor-standardized line items differ from as-reported
items; tags change across filings; fiscal year-ends differ across firms (align by availability
date, not calendar). Quarterly cash flow statements are often year-to-date cumulative and must
be de-cumulated.

**Common mistakes**
- Treating year-to-date quarterly cash flows as discrete quarters.
- Mixing standardized and as-reported values in one panel.
- Using period-end date as the signal date (look-ahead of 1–3 months).
- Dropping firms with missing items silently (introduces selection bias).

---

## 2. Financial Ratios and Profitability Analysis

**Theory and financial application.** Ratios normalize scale so firms can be compared and
combined into factors (quality, profitability, leverage, efficiency). DuPont decomposition
separates operating performance from financing.

**Key formulas**
- Margins: gross \((Rev-COGS)/Rev\), operating \(EBIT/Rev\), net \(NI/Rev\).
- \(ROA=NI/\overline{TA}\); \(ROE=NI/\overline{BE}\); \(ROIC=NOPAT/\overline{\text{Invested capital}}\),
  \(NOPAT=EBIT(1-t)\).
- Three-step DuPont: \(ROE=\frac{NI}{Rev}\cdot\frac{Rev}{\overline{TA}}\cdot\frac{\overline{TA}}{\overline{BE}}\).
- Five-step: \(ROE=\frac{NI}{EBT}\cdot\frac{EBT}{EBIT}\cdot\frac{EBIT}{Rev}\cdot\frac{Rev}{\overline{TA}}\cdot\frac{\overline{TA}}{\overline{BE}}\).
- Operating vs financing (Nissim–Penman style): \(ROE=RNOA+FLEV\times(RNOA-NBC)\).
- Liquidity: current \(CA/CL\), quick \((Cash+STInv+AR)/CL\), cash ratio.
- Activity: DSO \(=\overline{AR}/Rev\times365\), DIO \(=\overline{Inv}/COGS\times365\),
  DPO \(=\overline{AP}/COGS\times365\), cash conversion cycle \(=DSO+DIO-DPO\).
- Solvency: \(D/E\), net debt/EBITDA, interest coverage \(EBIT/Int\).
- Gross profitability (Novy-Marx): \((Rev-COGS)/TA\).

**Practical example (procedure).** Construct a gross-profitability factor monthly: for each
firm use the latest annual statement filed at least one day before the rebalance date; rank
cross-sectionally within sectors; form quintile portfolios; test the long–short spread with
HAC SEs and Fama–French-style factor controls; report net of the cost model.

**Python**
```python
def safe_ratio(num, den, min_den):
    """Return num/den; NaN when |den| < min_den (avoids exploding ratios)."""
    out = num / den
    return out.where(den.abs() >= min_den)
f["roe"] = safe_ratio(f.ni_ttm, f.be_avg, cfg["min_book_equity"])
f["gp_ta"] = safe_ratio(f.rev_ttm - f.cogs_ttm, f.ta, cfg["min_assets"])
f["roe_rank"] = f.groupby(["date", "sector"])["roe"].rank(pct=True)
```

**R**
```r
f$roe <- ifelse(abs(f$be_avg) >= min_be, f$ni_ttm / f$be_avg, NA)
f <- transform(f, roe_rank = ave(roe, date, sector, FUN = function(x) rank(x, na.last="keep")/sum(!is.na(x))))
```

**Stata 18**
```stata
gen double roe = ni_ttm/be_avg if abs(be_avg) >= `min_be'
bysort date sector: egen roe_rank = rank(roe)
xtset firm_id month
xtreg ret_fwd roe_rank i.month, fe vce(cluster firm_id)
```

**Assumptions and limitations.** Ratios assume comparable accounting policies; industry
structure dominates levels (compare within industry). Negative denominators (negative equity
or earnings) make ratios non-monotonic.

**Common mistakes**
- Ranking ROE across firms with negative book equity.
- Using end-of-period instead of average balances for flow/stock ratios.
- Comparing banks/insurers with industrial ratios.
- Trailing-twelve-month sums built from quarters that were not yet filed.
- Winsorizing with full-sample cut-offs (look-ahead).

---

## 3. Revenue and Expense Recognition

**Theory and financial application.** Under IFRS 15 / ASC 606, revenue is recognized when
control of goods/services transfers, via the five-step model (contract → performance
obligations → transaction price → allocation → recognition). Expenses follow matching and
accrual principles; some costs are capitalized (development under IFRS, contract costs,
software). Timing choices shift earnings between periods without changing cash — a key source
of accruals and of earnings-quality signals.

**Signals of aggressive recognition**
- Receivables growing faster than revenue: \(\Delta DSO>0\).
- Contract assets / unbilled revenue rising; deferred revenue falling for subscription firms.
- Capitalized costs rising relative to expenses (\(\Delta\) capitalized software / opex).
- Bill-and-hold, channel stuffing, gross vs net (principal vs agent) presentation changes.

**Key formulas**
- \(\Delta DSO_t=DSO_t-DSO_{t-4}\) (same quarter prior year, removes seasonality).
- Deferred-revenue growth relative to revenue growth for recurring-revenue businesses.

**Practical example (procedure).** For software and subscription firms, compute year-over-year
change in deferred revenue minus revenue growth; test whether it predicts subsequent revenue
surprises and returns, using as-first-reported data and filing-date alignment.

**Python / R / Stata.** Same construction pattern as §2 (`groupby` lags in pandas; `dplyr::lag`
is not available without approval, so use base-R `ave()`; `L4.` time-series operators in Stata
after `xtset firm_id quarter`).
```stata
xtset firm_id qdate
gen double d_dso = dso - L4.dso
```

**Assumptions and limitations.** Standardized vendor data rarely captures contract assets,
principal/agent changes or capitalization details; footnotes and MD&A (text) carry this
information. Accounting-standard changes (e.g. the 2018 adoption of ASC 606/IFRS 15) create
structural breaks in series.

**Common mistakes**
- Treating a standard-change discontinuity as a firm-specific signal.
- Not adjusting for acquisitions (acquired receivables inflate DSO).
- Ignoring seasonality when comparing sequential quarters.

---

## 4. Inventory and Long-Lived Assets

**Theory and financial application.** Inventory method (FIFO, weighted average; LIFO under US
GAAP only) changes COGS and margins when input prices move. Long-lived assets are capitalized
and depreciated/amortized; impairment, revaluation (IFRS), useful-life changes and leases
(IFRS 16 / ASC 842) alter EBIT, EBITDA and leverage. These choices must be normalized before
cross-firm comparisons and before valuation.

**Key formulas**
- LIFO→FIFO adjustment: \(Inv_{FIFO}=Inv_{LIFO}+\text{LIFO reserve}\);
  \(COGS_{FIFO}=COGS_{LIFO}-\Delta\text{LIFO reserve}\).
- Straight-line depreciation: \((Cost-Salvage)/Life\). Average age of PP&E
  \(\approx\) accumulated depreciation / depreciation expense; remaining life
  \(\approx\) net PP&E / depreciation expense.
- CapEx intensity: \(CapEx/D\&A\) (>1 suggests growth or under-depreciation).
- Lease liability: PV of lease payments at the incremental borrowing rate; operating-lease
  adjustment matters for pre-2019 data comparability.
- Inventory build signal: \(\Delta Inv/\overline{TA}-\Delta Rev\) growth gap.

**Practical example (procedure).** For US industrial firms using LIFO, restate inventory and
COGS to FIFO with the disclosed LIFO reserve; recompute gross margins; compare factor
rankings before and after restatement to measure how much accounting method drives the
profitability signal.

**Python**
```python
f["inv_fifo"] = f.inventory + f.lifo_reserve.fillna(0)
f["cogs_fifo"] = f.cogs - f.groupby("firm").lifo_reserve.diff().fillna(0)
f["capex_da"] = safe_ratio(f.capex, f.da, cfg["min_da"])
```

**R / Stata.** Analogous column arithmetic; in Stata use `D.lifo_reserve` after `xtset`.

**Assumptions and limitations.** LIFO reserve is disclosed only in footnotes and often
missing in vendor data; impairments are discretionary and lumpy; leases before and after
IFRS 16/ASC 842 are not comparable without adjustment.

**Common mistakes**
- Comparing EBITDA before and after lease capitalization without adjustment.
- Treating impairments as recurring operating expenses (or ignoring their signal entirely).
- Assuming identical useful lives across firms in the same industry.

---

## 5. Financial Reporting Quality

**Theory and financial application.** Reporting quality is the degree to which reported
numbers faithfully represent economic performance. A spectrum: GAAP-compliant and
decision-useful → compliant but biased (aggressive or conservative choices) → non-compliant →
fictitious. Lower quality reduces the reliability of every fundamental signal derived from the
statements, so CQTI treats quality as both a **signal** and a **data-reliability filter**.

**Indicators (each must be computed, not asserted)**
- Persistent gap between NI and CFO; rising accruals.
- Frequent "non-recurring" charges; large differences between non-GAAP and GAAP earnings.
- Auditor changes, going-concern opinions, late filings (e.g. NT 10-K), restatements,
  material-weakness disclosures (SOX 404).
- Related-party transactions, aggressive capitalization, reserve releases (cookie-jar
  accounting), round-number earnings just above zero or above consensus.

**Practical example (procedure).** Build a reporting-quality flag set from filing metadata
(late filings, restatements, auditor change) and statement data (accrual ratio, non-GAAP gap
where available); evaluate whether flagged firms have different subsequent return
distributions; use the flags as exclusions in other fundamental strategies and report the
effect of excluding them.

**Implementation.** Flags are boolean columns produced by tested functions in `python/`;
event-type flags come from filing metadata with timestamps. Stata `logit`/`probit` can model
flag incidence; R `glm(family = binomial)` provides the cross-check.

**Assumptions and limitations.** Quality is latent; every proxy is noisy. Disclosure-based
flags require text/metadata sources CQTI does not yet have (see §13).

**Common mistakes**
- Using restated data to detect manipulation that was only revealed later (hindsight).
- Treating a single flag as proof of misreporting.
- Publishing named accusations of fraud from model output (see the
  `ethics-professional-standards` skill — model scores are not findings of fact).

---

## 6. Earnings Quality and Manipulation Detection

**Theory and financial application.** Earnings = cash flows + accruals. Accruals are less
persistent than cash flows; markets have historically been documented to over-weight accrual
components (Sloan 1996) — an empirical finding that must be re-tested in CQTI data, not
assumed. Probability models flag firms with patterns associated with past manipulation.

**Key formulas**
- Balance-sheet accruals:
  \(ACC=(\Delta CA-\Delta Cash)-(\Delta CL-\Delta STD-\Delta TaxPay)-D\&A\), scaled by
  \(\overline{TA}\).
- Cash-flow accruals: \(ACC=(NI-CFO)/\overline{TA}\) (preferred post-1988 SFAS 95).
- Net operating assets: \(NOA/TA_{t-1}\) (Hirshleifer et al. bloated balance sheet).
- Modified Jones discretionary accruals: estimate cross-sectionally by industry-year
  \(\frac{TACC_{it}}{TA_{i,t-1}}=\alpha\frac{1}{TA_{i,t-1}}+\beta_1\frac{\Delta Rev_{it}-\Delta AR_{it}}{TA_{i,t-1}}+\beta_2\frac{PPE_{it}}{TA_{i,t-1}}+\varepsilon_{it}\);
  discretionary accruals = residual.
- **Beneish M-score** (8 indices: DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA) combined with
  published probit coefficients. Use the coefficients from the original publication cited in
  code, and state that they were estimated on a historical sample that may not transfer.
- **Piotroski F-score:** 9 binary signals (profitability 4, leverage/liquidity 3, efficiency 2).
- **Altman Z-score** (manufacturers): \(Z=1.2X_1+1.4X_2+3.3X_3+0.6X_4+1.0X_5\) with
  \(X_1=WC/TA, X_2=RE/TA, X_3=EBIT/TA, X_4=MVE/TL, X_5=Sales/TA\). Not valid for financials;
  variants (Z′, Z″) exist for private/non-manufacturing firms.

**Practical example (procedure).** Compute cash-flow accruals for all non-financial firms;
sort into deciles monthly using statements available at rebalance; test long low-accrual /
short high-accrual returns net of costs and short-borrow fees; repeat for discretionary
accruals from an expanding-window modified Jones model; compare.

**Python**
```python
import statsmodels.formula.api as smf
def modified_jones(df):
    m = smf.ols("tacc_ta ~ 0 + inv_ta + drev_dar_ta + ppe_ta", data=df).fit()
    return df.assign(da=m.resid)
da = (panel.groupby(["sic2", "fyear"], group_keys=False)
           .filter(lambda g: len(g) >= cfg["min_industry_obs"])
           .groupby(["sic2", "fyear"], group_keys=False).apply(modified_jones))
```

**R**
```r
da <- do.call(rbind, lapply(split(panel, list(panel$sic2, panel$fyear), drop = TRUE),
  function(g) if (nrow(g) >= min_obs) transform(g, da = resid(lm(tacc_ta ~ 0 + inv_ta + drev_dar_ta + ppe_ta, g)))))
```

**Stata 18**
```stata
egen grp = group(sic2 fyear)
gen double da = .
levelsof grp, local(G)
foreach g of local G {
    quietly count if grp == `g'
    if r(N) >= `min_obs' {
        quietly regress tacc_ta inv_ta drev_dar_ta ppe_ta if grp == `g', noconstant
        quietly predict double r if e(sample), resid
        quietly replace da = r if e(sample)
        drop r
    }
}
```

**Assumptions and limitations.** Accrual models misclassify growth firms (legitimate working
capital growth looks like manipulation). M-score/Z-score coefficients come from specific
historical samples and industries. Published anomaly returns often decay after publication.

**Common mistakes**
- Estimating the Jones model on the full panel including future years.
- Including financial firms (accruals are not comparable).
- Treating a high M-score as a fraud finding.
- Ignoring short-sale constraints and borrow costs on the short leg.

---

## 7. Forecasting and Financial Modelling

**Theory and financial application.** A three-statement model projects revenue drivers,
margins, working capital and investment, then derives cash flows and balance sheets that must
balance. CQTI uses models to generate valuation inputs and expectations-based signals; it does
not hand-enter forecasts.

**Key relationships**
- Revenue = drivers (volume × price, users × ARPU, capacity × utilization).
- Working capital from days ratios: \(AR_{t}=DSO\cdot Rev_t/365\), etc.
- \(CapEx\) from capital intensity or maintenance + growth split.
- Debt/cash as the balancing item; interest on average debt creates circularity — solve by
  iteration with a convergence tolerance or by using opening balances.
- Mean reversion of profitability: \(ROE_{t+1}-\overline{ROE}=\phi(ROE_t-\overline{ROE})\),
  \(0<\phi<1\), estimated cross-sectionally (Fama–French 2000 style) on training data.
- Forecast error metrics: MAE, RMSE, scaled error \((F-A)/P\) (price-scaled), bias.

**Practical example (procedure).** Fit a cross-sectional model of next-year earnings (scaled
by assets) on current earnings, accruals, dividends and loss indicators, rolling annually on
past data only (Hou–van Dijk–Zhang style); compare forecast accuracy with a random-walk
benchmark and, where licensed data exist, analyst consensus.

**Python**
```python
import numpy as np, statsmodels.api as sm
def rolling_earnings_model(panel, year, window):
    train = panel[(panel.fyear < year) & (panel.fyear >= year - window)]
    X = sm.add_constant(train[cfg["features"]]); m = sm.OLS(train.e_next_ta, X).fit()
    test = panel[panel.fyear == year]
    return test.assign(e_hat=m.predict(sm.add_constant(test[cfg["features"]], has_constant="add")))
```
Model integrity: `assert np.allclose(bs.assets, bs.liabilities + bs.equity, rtol=...)` for every
projected period.

**R**
```r
m <- lm(e_next_ta ~ e_ta + acc_ta + div_ta + loss, data = subset(panel, fyear < yr & fyear >= yr - w))
```

**Stata 18**
```stata
regress e_next_ta e_ta acc_ta div_ta loss if fyear < `yr' & fyear >= `yr' - `w'
predict double e_hat if fyear == `yr'
```

**Assumptions and limitations.** Forecasts extrapolate a stable business model; structural
change, M&A and accounting changes break this. Point forecasts need ranges (scenario or
simulation).

**Common mistakes**
- Training on data including the forecast year.
- Unbalanced projected balance sheets (plug errors hidden in "other").
- Growth rates above long-run nominal GDP in perpetuity.
- Treating analyst forecasts as unbiased (they have documented optimism biases).

---

## 8. Equity Valuation Applications

**Theory and financial application.** Statements supply inputs for DCF, residual income and
multiples (details in the `equity-investments` skill). FSA's role is to make inputs
**comparable and economically meaningful**: normalized earnings, adjusted invested capital,
operating vs non-operating assets, and debt-like items.

**Adjustments checklist**
- Enterprise value bridge: \(EV=Equity\ MV+Debt+Leases+Pref+Minority\ interest+Pension\
  deficit-Cash-Non\text{-}operating\ investments\).
- Normalize earnings for one-offs, impairments, restructuring (with evidence they are truly
  non-recurring).
- Capitalize R&D for comparability when testing intangible-heavy firms:
  \(\text{R\&D asset}_t=\sum_{k=0}^{L-1}(1-k/L)\,RD_{t-k}\) with documented life \(L\).
- Stock-based compensation is an economic expense; do not add it back by default.
- Book-to-market variants: tangible book, intangible-adjusted book.

**Practical example (procedure).** Recompute book-to-market with capitalized R&D and SG&A-based
organizational capital; compare the value factor's out-of-sample performance using reported
vs adjusted book equity, holding all else (universe, costs, rebalance) constant.

**Implementation.** Adjustment functions live in `models/` with unit tests against hand-built
`SYNTHETIC` statements; each adjustment is switchable in config so variants are counted in the
multiple-testing log.

**Common mistakes**
- Mixing equity-level numerators with firm-level denominators (e.g. EV/Net income).
- Double-counting leases (in debt and in operating expenses).
- Adding back SBC to "cash earnings" while ignoring dilution.

---

## 9. Theoretical Frameworks vs. Empirical Evidence

| Framework (theory/accounting logic) | Empirical claim (must be re-tested in CQTI data) |
|---|---|
| Accruals reverse; cash earnings are more persistent | Accrual anomaly return premium — documented historically, magnitude reportedly declined after publication |
| Profitability raises expected return under a dividend-discount identity | Gross-profitability / quality premia — sample- and region-dependent |
| Manipulation leaves statistical footprints | M-score / F-score predictive power — estimated on specific historical samples |
| Clean-surplus links book value and earnings | Residual-income model accuracy vs DCF — varies by industry and horizon |

Literature citations motivate hypotheses only. A CQTI report may state an effect exists only
after CQTI code has measured it on documented data.

---

## 10. Integration with CQTI Architecture

| Component | Role of FSA |
|---|---|
| `data/raw/`, `data/processed/` | Ingest filings/fundamentals with filing timestamps; as-first-reported and restated stored separately; identity checks on ingest |
| `models/` | Accrual models, earnings forecasts, adjustment functions, distress/manipulation scores |
| `strategies/` | Fundamental factors (quality, profitability, accruals, investment) → signals; NO TRADE when fundamentals stale or missing |
| `risk/` | Quality flags as exclusion/veto inputs (e.g. going-concern, late filing); leverage and coverage for credit-sensitive exposure |
| `R/`, `stata/` | Panel regressions (FE, clustered SEs), Fama–MacBeth cross-checks |
| `reports/` | Factor definitions, data-lag assumptions, coverage and survivorship statement |

Fundamental signals feed the risk engine like any other signal; they never bypass its veto.

---

## 11. Validation Procedures

1. **Point-in-time test:** shifting the filing date forward by one day must not change any
   signal value before that date (unit test).
2. **Identity tests:** balance-sheet and cash reconciliations within tolerance on ingest.
3. **Known-answer tests:** each ratio/score function reproduces hand-calculated values on
   `SYNTHETIC` statements (including negative-equity and zero-denominator edge cases).
4. **Coverage report:** fraction of universe with each input, by year and sector; signals
   evaluated only where coverage meets a configured threshold.
5. **Robustness:** alternative definitions (balance-sheet vs cash-flow accruals), excluding
   financials/utilities, size buckets, sub-periods, alternative reporting lags.
6. **Out-of-sample:** untouched recent period; multiple-testing log of all definitions tried.
7. **Cross-language:** panel regression coefficients reconciled between Python, R and Stata.

## 12. Reproducibility Requirements

- Fundamental snapshots hashed; source, retrieval time and vendor field mapping recorded.
- Reporting-lag assumption (if filing date unavailable) stated in config and every report.
- Industry classification version recorded (classifications change over time).
- Run manifest per CLAUDE.md §11; seeds for any resampling.

## 13. Tool and Data Availability (checked 2026-12-04)

- Python: pandas, numpy, statsmodels, duckdb, pyarrow available. No fundamentals vendor
  integration exists yet; `yfinance` fundamentals are limited, not point-in-time and not
  research-grade for factor tests.
- A point-in-time source (e.g. SEC EDGAR XBRL filings with acceptance timestamps, or a licensed
  vendor) must be approved and ingested before any FSA strategy research.
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`); panel tools `plm`, `fixest` not installed (need approval). Stata 18: not located.

## 14. Analyst Checklist

- [ ] Every input keyed to availability date; reporting lag documented
- [ ] As-first-reported data used for signals; restatements not back-filled
- [ ] Identity checks passed or failures quarantined
- [ ] Financials/utilities handled separately where ratios are not comparable
- [ ] Denominator edge cases handled; winsorization fitted on training data only
- [ ] Accounting-standard changes checked for structural breaks
- [ ] Significance tested with clustered/HAC SEs; economic significance net of costs and borrow
- [ ] No model score presented as a finding of misconduct
- [ ] Conclusion allows "insufficient evidence" / NO TRADE
