---
name: factor-investing
description: CQTI quantitative trading framework skill for factor investing. Use when constructing, testing or combining factors — value, momentum, quality, size, low volatility and others — including factor portfolio construction (sorts, rank weights, characteristic regressions), measuring factor exposure, factor attribution, multifactor models and composite signals, cross-sectional alpha and rank information coefficients, and factor timing and crowding analysis, in Python, R or Stata 18. Research and simulation only. Enforces point-in-time characteristics, survivorship-aware universes, cost- and capacity-aware evaluation, multiple-testing control, no fabricated factor premia, and NO TRADE when evidence is insufficient.
---

# Factor Investing — CQTI Quantitative Trading Framework

**Framework layer:** signals (`strategies/`), risk models (`models/`), construction (`portfolio/`).
**CFA foundations:** `equity-investments` (§6 multiples, §8 risk and return, §9 strategies),
`financial-statement-analysis` (point-in-time fundamentals, quality), `portfolio-management`
(§4 factor models, §8 attribution), `quantitative-methods` (§4 multiple testing, §6 regression).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. State the factor hypothesis: risk-based (compensation for bad-times exposure), behavioural
   (systematic mispricing + limits to arbitrage), or structural (constraints, flows). Literature
   documents many factors; replication studies show many fail — treat each as untested here.
2. Define the characteristic precisely, its data lag, universe, breakpoints, weighting and
   rebalance frequency **before** testing; log every variant.
3. Build with point-in-time data; evaluate long-only and long–short, gross and net, by leg.
4. Test against existing factors (does it add anything?), out-of-sample, with multiple-testing
   hurdles.
5. Combined portfolios go through `portfolio-optimization` and the risk engine; NO TRADE is valid.

### Hard rules (CLAUDE.md §2)

No invented factor returns, premia, t-stats, or "historical" figures recalled from literature
presented as CQTI results. Examples are procedures only. No live orders.

### Notation

| Symbol | Meaning |
|---|---|
| \(c_{i,t}\) | characteristic of stock \(i\) at \(t\) (known at \(t\)) |
| \(f_{k,t}\) | return of factor \(k\) |
| \(\beta_{i,k}\) | exposure (loading) of \(i\) to factor \(k\) |
| \(IC_t\) | cross-sectional rank correlation of signal and next return |

---

## 1. Core Factors

| Factor | Typical characteristic (one of many definitions) | Proposed rationale | Known issues |
|---|---|---|---|
| Value | B/P, E/P, CF/P, EV/EBITDA yield, composite | Distress risk; extrapolation errors | Intangibles distort book value; long drawdowns |
| Momentum | 12-1 month return; residual momentum | Under-reaction; slow diffusion | Crash risk; high turnover |
| Quality | Profitability (GP/A, ROE), earnings stability, low accruals, low leverage | Market under-prices durable profits | Many definitions; overlap with low-vol |
| Size | Log market cap (small minus big) | Liquidity/risk | Weak after costs in many samples; microcap-driven |
| Low volatility / low beta | Trailing volatility or beta | Leverage constraints; lottery demand | Rate sensitivity; sector concentration |

Additional candidates (investment/asset growth, short-term reversal, carry, liquidity) follow the
same process.

**Formulas**
- Value composite: average of sector-neutral z-scores of yields (`equity-investments` §6).
- Gross profitability \((Rev-COGS)/TA\); quality composite of profitability, safety, payout.
- Low-vol: \(\hat\sigma_{i,t}\) over trailing 1–3 years of daily or weekly returns; beta with Vasicek
  shrinkage \(\beta^{shr}=w\hat\beta+(1-w)\bar\beta\).

---

## 2. Factor Construction

**Methods**
- **Portfolio sorts:** quantiles each rebalance; long top, short bottom; equal- or value-weighted.
- **Double sorts (Fama–French style):** independent 2×3 size × characteristic sorts with
  exchange-based breakpoints (e.g. NYSE breakpoints when data allow) to limit microcap influence:
  \(HML=\tfrac12(SV+BV)-\tfrac12(SG+BG)\).
- **Rank-weighted:** \(w_i\propto\text{rank}_i-\overline{\text{rank}}\).
- **Characteristic regressions (Fama–MacBeth):** per-date \(r_{i,t+1}=\gamma_{0,t}+\gamma_t c_{i,t}+\eta\);
  \(\gamma_t\) is the return of a minimum-variance portfolio with unit characteristic exposure.
- **Pure factor portfolios:** cross-sectional WLS with industry and other style controls to isolate
  one factor.

**Preprocessing (trailing/cross-sectional only)**
winsorize cross-sectionally each date (e.g. 1%/99%), z-score within date (optionally within
sector), handle missing (exclude, don't impute target), align by availability date, lag
fundamentals per the reporting-lag rule.

**Python**
```python
def xs_zscore(df, col, by=("date",), winsor=(0.01, 0.99)):
    g = df.groupby(list(by))[col]
    lo, hi = g.transform(lambda x: x.quantile(winsor[0])), g.transform(lambda x: x.quantile(winsor[1]))
    x = df[col].clip(lo, hi)
    return (x - x.groupby([df[b] for b in by]).transform("mean")) / x.groupby([df[b] for b in by]).transform("std")
def quantile_portfolio_returns(df, sig, ret_fwd, q=5, weight=None):
    df = df.dropna(subset=[sig, ret_fwd]).copy()
    df["bin"] = df.groupby("date")[sig].transform(lambda x: pd.qcut(x.rank(method="first"), q, labels=False))
    w = df[weight] if weight else 1.0
    df["wr"] = w * df[ret_fwd]; df["w"] = w
    agg = df.groupby(["date", "bin"])[["wr", "w"]].sum()
    return (agg.wr / agg.w).unstack()        # columns = quantiles; long-short = q-1 minus 0
```

**R**
```r
df$bin <- ave(df$sig, df$date, FUN = function(x) cut(rank(x), quantile(rank(x), 0:5/5), include.lowest = TRUE, labels = FALSE))
```

**Stata 18**
```stata
bysort month: egen n_ok = count(sig)
bysort month (sig): gen q = ceil(5*_n/n_ok) if !missing(sig)
collapse (mean) ret_fwd [aw=mcap_lag], by(month q)
statsby _b, by(month) saving(fm, replace): regress ret_fwd sig_z size_z i.industry
```

---

## 3. Factor Exposure

**Measures**
- **Characteristic-based exposure:** portfolio-weighted average z-score \(x_k=\sum_iw_iz_{i,k}\).
- **Returns-based exposure:** time-series regression \(R_{p,t}-R_{f,t}=\alpha+\sum_k\beta_kf_{k,t}+\varepsilon_t\)
  (HAC SEs; rolling windows for time variation).
- **Holdings-based risk model exposure:** \(\mathbf x=\mathbf B^\top\mathbf w\) from the factor risk
  model (`portfolio-management` §4).
- **Factor correlation matrix** and variance inflation for overlapping factors.

**Python**
```python
m = smf.ols("ex_ret ~ mkt + smb + hml + mom + qmj + bab", data=d).fit(
        cov_type="HAC", cov_kwds={"maxlags": cfg["nw_lags"]})
```

**R / Stata 18.** `lm` (HAC via Python/Stata until `sandwich` is approved); `newey` in Stata;
`rolling _b, window(36): regress ...` for time-varying exposures.

**Failure conditions.** Exposures estimated with too-short windows; factor proxies that differ from
the factor actually traded; omitted factors attributing returns to "alpha".

---

## 4. Factor Attribution

- **Returns-based:** \(\text{contribution}_k=\hat\beta_k\bar f_k\); \(\alpha\) = unexplained average return.
- **Holdings-based:** \(R_p=\sum_kx_{k,t}f_{k,t}+\sum_iw_{i,t}u_{i,t}\) (factor + specific); sum over
  time with linking; reconcile to total.
- **Risk attribution:** factor vs specific variance share; per-factor contribution
  \(x_k(\Sigma_f\mathbf x)_k/\sigma_p\).
- Cost attribution: gross factor return − turnover × cost per trade.

**Python**
```python
contrib = factor_exposure.mul(factor_ret).sum(axis=1)     # per period
specific = port_ret - contrib
assert np.allclose(contrib + specific, port_ret)
```

**Failure conditions.** Attribution model differs from construction model without disclosure;
unreconciled residuals.

---

## 5. Multifactor Models and Composites

**Combining factors**
- **Signal blending:** composite \(S_i=\sum_kv_kz_{i,k}\) (integrated) — captures interactions,
  lower turnover, uses characteristics jointly.
- **Portfolio mixing:** \(R=\sum_kv_kR^{(k)}\) (separate sleeves) — transparent, but sleeves may net
  out each other's trades.
- Weights \(v_k\): equal (robust default), inverse-volatility, risk parity, or optimized on
  training data with shrinkage toward equal.
- **Does a new factor add value?** Spanning regression \(f^{new}_t=\alpha+\mathbf b^\top\mathbf f^{old}_t+\varepsilon_t\);
  \(\alpha\ne0\) (HAC) ⇒ not spanned. GRS for joint alphas (`equity-investments` §8).
- Machine-learning composites (trees, regularized regressions) require purged walk-forward CV,
  feature importance on held-out data, and explicit leakage tests.

**Stata 18**
```stata
tsset month
newey f_new mkt smb hml mom, lag(`L')
test _cons = 0
```

**R**
```r
summary(lm(f_new ~ mkt + smb + hml + mom, data = d))   # HAC cross-check in Python/Stata
```

---

## 6. Factor Timing and Crowding

**Factor timing (hypotheses; evidence documented as weak and contested — test skeptically)**
- Valuation spread: \(VS_{k,t}=\overline{\ln(B/P)}_{long}-\overline{\ln(B/P)}_{short}\) (cheapness of the
  factor itself).
- Factor momentum: past 12-month factor return sign.
- Volatility timing: scale factor exposure by \(1/\hat\sigma^2_{k,t}\).
- Regime conditioning (`market-regime-analysis`).
- Predictive regressions \(f_{k,t+1}=a+b\,VS_{k,t}+\varepsilon\); persistence of predictors ⇒
  Stambaugh bias; OOS \(R^2\) vs historical-mean benchmark (Campbell–Thompson).

**Crowding indicators (computed from available data, each a proxy)**
- Pairwise correlation of stocks within the long (or short) leg (rising ⇒ crowded).
- Valuation spread compression.
- Short interest on the short leg / days-to-cover; institutional ownership concentration.
- Factor return autocorrelation and drawdown co-movement across factors.

**Python**
```python
def leg_avg_corr(rets_window: pd.DataFrame) -> float:
    c = rets_window.corr().values; n = c.shape[0]
    return (c.sum() - n) / (n * (n - 1))
```

**Failure conditions.** In-sample timing gains vanish OOS; timing adds turnover; crowding proxies
are noisy and may lag unwinds.

---

## 7. Theoretical Model vs. Executable Trading Logic

| Layer | Theory | CQTI executable logic |
|---|---|---|
| Premium | Risk or mispricing explanation | Pre-registered characteristic + construction recipe |
| Portfolio | Idealized long–short factor | Investable, cost-aware weights with liquidity limits and borrow constraints |
| Exposure | Pure factor | Measured exposures; neutralize unwanted ones (`statistical-arbitrage` §6) |
| Timing | Conditional premia | Optional, logged variant; default static weights |
| Control | — | Risk engine: factor exposure limits, crowding flags, concentration, liquidity; veto |
| Output | — | Target weights; NO TRADE if data stale, signal coverage low, or veto |

---

## 8. Validation and Reproducibility

- Replication check against a reference factor library where licence allows (correlation, tracking).
- Point-in-time and survivorship audits (`financial-statement-analysis` §11, `equity-investments` §12).
- Multiple testing: high t-stat hurdles for new factors; deflated Sharpe; BH across variants.
- Robustness: breakpoints, weighting, winsorization, sector-neutrality, sub-periods, regions, size
  buckets, 2× costs, capacity at realistic AUM.
- Known-answer tests on `SYNTHETIC` panels with planted factor premia (recover sign/magnitude) and
  with none (false-positive rate).
- Manifest: universe snapshots, characteristic definitions, breakpoints, lags, variant count.

## 9. Integration with Other CQTI Skills

`momentum-strategies` (momentum factor) · `volatility-modelling` (low-vol inputs, vol timing) ·
`portfolio-optimization` (multifactor construction) · `quantitative-risk-management` (factor and
crowding limits) · `quantitative-backtesting` (point-in-time panels, costs) ·
`statistical-arbitrage` (residuals, neutrality) · CFA skills listed above.

## 10. Tool Availability (checked 2026-12-04)

Python: pandas, numpy, statsmodels, scikit-learn. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`). Stata 18 not located. No
survivorship-free equity panel or point-in-time fundamentals ingested; `yfinance` is not adequate
for factor research (survivorship bias, limited fundamentals) — state this if used for prototypes.

## 11. Checklist

- [ ] Hypothesis and rationale stated; definition fixed ex ante
- [ ] Point-in-time characteristics; survivorship handled or disclosed
- [ ] Construction documented (breakpoints, weights, neutrality)
- [ ] Gross and net, by leg; capacity estimated
- [ ] Spanning tests vs existing factors; multiple-testing hurdles applied
- [ ] Timing/crowding treated as tested variants, not assumptions
- [ ] Conclusion allows "no evidence" / NO TRADE

## 12. Cross-Sectional Alpha

**Question.** Not "will it rise?" but "will this one beat the others?" Ranking removes the market move, which is the hardest part to forecast.

- **Rank IC:** correlation between today's score ranks and the next period's return ranks, one value per date. Judge the average with HAC errors over dates, never over all stock-date rows.
- **Fundamental law (rough):** information ratio = IC x sqrt(independent bets per year). It is a ceiling: bets are correlated and limits lower it further.
- **Decay:** IC at 1, 5, 21 and 63 days. A signal that fades in two days cannot pay for monthly trading.
- **Neutralize** sector, size and beta first, or the alpha may be a hidden factor bet.
- **Breadth:** with fewer than about 30 names per date, ranks are mostly noise.

```python
import numpy as np
import pandas as pd

def rank_ic(score, next_return, min_names=30):
    """One rank correlation per date. Both tables: dates x names; next_return starts after the decision is traded."""
    ok = score.notna() & next_return.notna()
    a, b = score.where(ok).rank(axis=1), next_return.where(ok).rank(axis=1)
    return a.corrwith(b, axis=1)[ok.sum(axis=1) >= min_names]

def neutralize(score, exposures):
    """Remove what known exposures explain, for one date. score: Series, exposures: names x factors."""
    X = np.column_stack([np.ones(len(score)), exposures.loc[score.index].to_numpy(dtype=float)])
    fit = X @ np.linalg.lstsq(X, score.to_numpy(dtype=float), rcond=None)[0]
    return pd.Series(score.to_numpy(dtype=float) - fit, index=score.index)
```

CQTI's own versions: `information_coefficient` and `cross_sectional_rank` in `python/cqti/research/signals.py`; coin rankings with dead coins included in `models/premia.py`.

## 13. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- Momentum and low volatility on five stocks: alpha -3.8% a year (p 0.33). REJECTED (`docs/PROJECT_STATUS.md`). Five names chosen in hindsight cannot test a factor.
- Factor rotation across funds: Sharpe 0.57 against 0.74 for holding. Not supported (`research/strategy_lab/RESULTS.md`).
- Rankings of the 40 most traded coins: momentum 0.83, carry 0.25, both 0.83. None supported (`research/premia/RESULTS.md`).
- Alpha of 13 rules: 3 positive, none passed its own main test. Sector alpha does not last: rank correlation 0.02 with the next quarter (`research/alpha/RESULTS.md`).
- Today's S&P 500 members flatter results by 5 to 6 points a year since 2010 (`research/survivorship/`). A stock factor test here must say so.
