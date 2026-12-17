---
name: portfolio-management
description: CQTI's portfolio management framework (CFA topic area: Portfolio Management and Wealth Planning). Use when research or code involves investment policy statements and mandates, modern portfolio theory and the efficient frontier, CAPM and multifactor models, strategic/tactical asset allocation, portfolio optimization (mean–variance, robust, Black–Litterman, risk parity, HRP), risk budgeting, performance measurement and attribution (Brinson, factor-based), rebalancing policy, behavioral finance, or institutional and individual portfolio management — in Python, R or Stata 18. Enforces risk-engine veto, cost-aware construction, NO TRADE as a feasible portfolio decision, and no fabricated performance.
---

# Portfolio Management — CQTI Research Framework

**CFA topic area:** Portfolio Management and Wealth Planning (links: Quantitative Methods,
Equity Investments, Fixed Income, Derivatives, Alternative Investments, Ethics).
**Status of this document:** methodology guidance. It contains no market data and no results.
All explanations are original to CQTI and are not taken from CFA Institute curriculum text.
It does not constitute personalized investment advice (CLAUDE.md §1).

---

## 0. How to Use This Skill

1. Start from the mandate: objectives, constraints, benchmark, risk budget (§1). In CQTI,
   research mandates are written to `config/` as model IPS files.
2. Choose construction methods that match estimation quality (robust methods when inputs are
   noisy).
3. Implement in tested code in `portfolio/`; every proposed portfolio passes the risk engine
   (`risk/`) which can APPROVE, RESIZE or VETO.
4. Measure performance net of costs and attribute it; validate per the `quantitative-methods`
   skill.
5. NO TRADE (hold current portfolio or cash) is always a feasible and testable decision.

### Hard rules (inherited from CLAUDE.md §2)

- Never invent expected returns, covariances, benchmark weights or performance figures.
- Capital-market assumptions are model outputs with documented methods and uncertainty.
- Performance presentation is fair and complete: no cherry-picked periods, gross only beside net,
  backtests labelled as simulated.
- Examples are procedures; they imply no results.

### Notation

| Symbol | Meaning |
|---|---|
| \(\mathbf w, \mathbf w_b\) | portfolio and benchmark weights |
| \(\boldsymbol\mu, \boldsymbol\Sigma\) | expected excess returns, covariance |
| \(\lambda\) | risk-aversion coefficient |
| \(\boldsymbol\beta, \mathbf f\) | factor loadings, factor returns |
| \(TE, IR\) | tracking error, information ratio |

---

## 1. Investment Policy Statements

**Theory and financial application.** An IPS formalizes return objectives, risk tolerance
(ability and willingness), and constraints (time horizon, liquidity, legal/regulatory, tax,
unique circumstances), plus governance: benchmark, rebalancing policy, review cycle. In CQTI,
each strategy/portfolio research run is bound to a **model mandate** in `config/` so that risk
limits are explicit before backtesting.

**Mandate fields (YAML in config)**
- Objective: absolute return / benchmark-relative / liability-relative.
- Risk limits: volatility target, max drawdown trigger, TE budget, VaR/ES limits.
- Constraints: long-only or long–short, gross/net exposure, leverage, position/sector/country
  limits, liquidity (max % ADV, days-to-liquidate), turnover budget, instrument whitelist.
- Benchmark: investable, specified in advance, appropriate (SAMURAI-type criteria: specified,
  appropriate, measurable, unambiguous, reflective, accountable, investable).
- Review triggers: drawdown breach, model degradation, data failure ⇒ NO TRADE / de-risk.

**Common mistakes**
- Choosing the benchmark after seeing results.
- Risk limits that are changed by the strategy rather than by reviewed config changes.
- Unspecified liquidity constraints for small-cap or alternative strategies.

---

## 2. Modern Portfolio Theory

**Theory and financial application.** Markowitz: investors care about mean and variance;
diversification reduces variance when correlations are below one. Portfolio variance depends on
covariances more than individual variances as \(N\) grows. MPT is the conceptual basis for
optimization, risk budgeting and diversification analysis.

**Key formulas**
- \(\mu_p=\mathbf w^\top\boldsymbol\mu\), \(\sigma_p^2=\mathbf w^\top\boldsymbol\Sigma\mathbf w\).
- Mean–variance utility \(U=\mu_p-\tfrac{\lambda}{2}\sigma_p^2\).
- Diversification ratio \(DR=\frac{\mathbf w^\top\boldsymbol\sigma}{\sigma_p}\); effective number of
  bets from PCA eigenvalue entropy or \(1/\sum w_i^2\) (weights concentration).

**Assumptions and limitations.** Single-period, mean–variance preferences (or elliptical
returns), known parameters; real returns have fat tails and unstable correlations.

---

## 3. Efficient Frontier

**Theory and financial application.** The set of portfolios with maximum expected return per
level of risk. With a risk-free asset, the capital allocation line through the tangency portfolio
dominates. In practice, estimated frontiers are noisy; their out-of-sample performance is what
matters.

**Key formulas**
- Unconstrained frontier: \(\sigma_p^2(\mu_p)=\frac{A\mu_p^2-2B\mu_p+C}{AC-B^2}\) with
  \(A=\mathbf1^\top\Sigma^{-1}\mathbf1\), \(B=\mathbf1^\top\Sigma^{-1}\boldsymbol\mu\),
  \(C=\boldsymbol\mu^\top\Sigma^{-1}\boldsymbol\mu\).
- Tangency: \(\mathbf w_T=\frac{\Sigma^{-1}\boldsymbol\mu}{\mathbf1^\top\Sigma^{-1}\boldsymbol\mu}\) (excess returns).
- Capital allocation line: \(E[R_p]=R_f+\frac{E[R_T]-R_f}{\sigma_T}\sigma_p\).
- Resampled frontier (Michaud): average weights over bootstrap draws of \((\hat\mu,\hat\Sigma)\).

**Practical example (procedure).** Estimate the frontier for a multi-asset ETF universe on a
training window; bootstrap the inputs to show weight instability; evaluate GMV, tangency,
resampled and 1/N portfolios out-of-sample net of costs.

**Python**
```python
import numpy as np
from scipy.optimize import minimize
def frontier_point(mu, Sigma, target, bounds):
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w: w @ mu - target}]
    res = minimize(lambda w: w @ Sigma @ w, np.full(n, 1/n), method="SLSQP", bounds=bounds, constraints=cons)
    if not res.success: return None          # infeasible target: record, don't fake a point
    return res.x
```

**R**
```r
# quadprog (needs approval) would solve exactly; base-R fallback:
gmv <- solve(Sigma, rep(1, n)); gmv <- gmv / sum(gmv)
```

**Stata 18.** Mata matrix algebra for unconstrained frontiers (cross-check); constrained
optimization is better done in Python.

**Common mistakes**
- Plotting an in-sample frontier as if achievable.
- Using sample means as expected returns.
- Ignoring constraints and costs that make the theoretical frontier unattainable.

---

## 4. CAPM and Multifactor Models

**Theory and financial application.** CAPM: in equilibrium only market beta is priced. APT and
multifactor models: several systematic factors (macro or characteristic-based) explain expected
returns. Uses in PM: expected-return priors, risk models (factor covariance + specific risk),
performance attribution, and hedging unwanted exposures.

**Key formulas**
- Security market line: \(E[R_i]=R_f+\beta_i(E[R_m]-R_f)\).
- Factor risk model: \(\boldsymbol\Sigma=\mathbf B\boldsymbol\Sigma_f\mathbf B^\top+\mathbf D\)
  (\(\mathbf D\) diagonal specific variance).
- Portfolio factor exposure \(\mathbf x=\mathbf B^\top\mathbf w\); factor risk
  \(\mathbf x^\top\Sigma_f\mathbf x\); specific risk \(\mathbf w^\top\mathbf D\mathbf w\).
- Statistical factor model: PCA of returns; macro factor model: time-series regressions on
  macro surprises.

**Practical example (procedure).** Build a fundamental factor risk model (industry + style
factors) via daily cross-sectional WLS regressions; estimate factor covariance with EWMA and
specific risk with shrinkage; validate with bias statistics (realized/forecast risk ≈ 1) on
held-out periods.

**Python**
```python
import statsmodels.api as sm
def xsec_factor_returns(day):
    X = day[cfg["factor_cols"]]; w = np.sqrt(day.mcap)              # WLS by sqrt cap
    return sm.WLS(day.ret, X, weights=w).fit().params
fr = panel.groupby("date").apply(xsec_factor_returns)
```
Bias statistic: \(b=\operatorname{std}(R_t/\hat\sigma_{t-1})\); a well-calibrated model gives
\(b\) near 1 within sampling error.

**R / Stata 18.** Cross-sectional regressions per date (`lm(weights=)` / `statsby: regress [aw=]`);
time-series regressions of portfolio returns on factor returns with HAC SEs (`newey`).

**Common mistakes**
- Using the same factor model to build and to evaluate a portfolio without acknowledging circularity.
- Ignoring factor covariance instability.
- Treating CAPM beta as the sole risk measure for non-equity portfolios.

---

## 5. Asset Allocation

**Theory and financial application.** Strategic asset allocation (SAA) sets long-run policy
weights from capital-market assumptions (CMAs) and the IPS; tactical allocation (TAA) deviates
temporarily on signals; dynamic allocation adapts to state variables. Liability-relative
allocation (surplus optimization) applies to pensions/insurers; goals-based allocation to
individuals.

**Key formulas**
- Surplus optimization: maximize \(E[R_S]-\tfrac{\lambda}{2}\sigma_S^2\),
  \(R_S=R_A-\frac{L}{A}R_L\).
- CMA building blocks: equity ≈ dividend yield + real growth + inflation ± valuation change;
  bonds ≈ current yield ± expected roll/rate change − expected credit losses. Each is an
  estimate with a documented method and uncertainty range.
- Volatility targeting: \(w_t=\sigma^*/\hat\sigma_t\) (capped).
- TAA signal blending with shrinkage toward SAA: \(\mathbf w=\mathbf w_{SAA}+\kappa\,\Delta\mathbf w_{signal}\).

**Practical example (procedure).** Compare SAA portfolios formed under different CMA methods
(historical, building-block, equilibrium) and a TAA overlay (trend/valuation signals) out-of-sample,
with turnover costs and risk-engine limits applied; report sensitivity of results to CMA inputs.

**Implementation.** Python `portfolio/`; CMA models in `models/`; R/Stata for regression-based
CMA components (e.g. predictive regressions with HAC/Hodrick SEs, see QM §6).

**Common mistakes**
- CMAs from recent trailing returns (performance chasing).
- TAA signals backtested with look-ahead in macro data (use vintage/real-time data).
- Ignoring that allocation results are dominated by a few input assumptions.

---

## 6. Portfolio Optimization

**Theory and financial application.** Converts forecasts, risk model and constraints into
weights. Because inputs are estimated with error, CQTI prefers robust methods and always includes
transaction costs and a "no change" option.

**Methods and formulas**
- Mean–variance with costs: \(\max_{\mathbf w}\ \mathbf w^\top\boldsymbol\mu-\tfrac{\lambda}{2}\mathbf w^\top\Sigma\mathbf w-\mathbf c^\top|\mathbf w-\mathbf w_0|-\text{impact}(\mathbf w-\mathbf w_0)\).
- Black–Litterman posterior:
  \(\boldsymbol\mu_{BL}=[(\tau\Sigma)^{-1}+P^\top\Omega^{-1}P]^{-1}[(\tau\Sigma)^{-1}\boldsymbol\Pi+P^\top\Omega^{-1}Q]\),
  \(\boldsymbol\Pi=\lambda\Sigma\mathbf w_{mkt}\).
- Covariance shrinkage (Ledoit–Wolf), factor-model covariance.
- Risk parity: \(w_i(\Sigma\mathbf w)_i=\sigma_p^2/N\).
- Hierarchical risk parity (López de Prado): cluster → quasi-diagonalize → recursive bisection.
- Minimum CVaR (scenario LP); maximum diversification.
- **No-trade region:** do not trade when \(\Delta U(\mathbf w^*)-\text{cost}(\mathbf w^*-\mathbf w_0)\le\epsilon\).

**Practical example (procedure).** For a fixed alpha signal, compare optimized portfolios
(MV-sample, MV-shrunk, BL, risk parity, HRP, 1/N) out-of-sample net of costs; report turnover,
realized risk vs forecast, and the frequency with which the no-trade rule held the current
portfolio.

**Python**
```python
def bl_posterior(Sigma, Pi, P, Q, Omega, tau):
    A = np.linalg.inv(tau * Sigma); Oi = np.linalg.inv(Omega)
    M = np.linalg.inv(A + P.T @ Oi @ P)
    return M @ (A @ Pi + P.T @ Oi @ Q)
def risk_parity(Sigma, tol=1e-10):
    n = Sigma.shape[0]
    obj = lambda w: np.sum((w * (Sigma @ w) - (w @ Sigma @ w) / n) ** 2)
    res = minimize(obj, np.full(n, 1/n), bounds=[(1e-6, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP", tol=tol)
    assert res.success, res.message
    return res.x
```
(`cvxpy`, `PyPortfolioOpt`, `riskfolio-lib` not installed — approval required.)

**R**
```r
optim(rep(1/n, n), function(w) { w <- abs(w)/sum(abs(w)); sum((w*(Sigma%*%w) - drop(t(w)%*%Sigma%*%w)/n)^2) })
```

**Stata 18.** Mata `optimize()` for cross-checks of unconstrained or reparameterized problems;
Python is the primary tool.

**Common mistakes**
- Unconverged solutions used silently.
- Optimizer exploiting estimation error (extreme weights).
- Constraints added after seeing out-of-sample results (counts as a new variant).
- No-trade option missing.

---

## 7. Risk Budgeting

**Theory and financial application.** Allocate risk, not capital: each strategy/asset/factor
gets a share of total risk or tracking error consistent with its expected contribution to return.
Optimal condition: \(\frac{\mu_i}{MCR_i}\) equal across components (marginal return per unit of
marginal risk).

**Key formulas**
- Component risk \(CR_i=w_i\frac{(\Sigma\mathbf w)_i}{\sigma_p}\), \(\sum CR_i=\sigma_p\);
  percentage contribution \(CR_i/\sigma_p\).
- Active risk budgeting: \(TE^2=\Delta\mathbf w^\top\Sigma\Delta\mathbf w\); component TE analogous.
- Factor risk contributions: \(\mathbf x\odot(\Sigma_f\mathbf x)/\sigma_p\).
- ES contributions via scenario conditional means: \(ES_i=-E[w_iR_i\mid R_p\le VaR]\).
- Fundamental law: \(IR\approx TC\cdot IC\sqrt{BR}\) to allocate TE across signals.

**Practical example (procedure).** For a multi-strategy book, compute ex-ante risk contributions
by strategy and by factor; compare with budgets in the mandate; risk engine resizes strategies
exceeding budget; evaluate ex-post realized contributions against ex-ante budgets.

**Implementation.** Python `risk/` and `portfolio/` with unit tests: contributions sum to total.

**Common mistakes**
- Budgets based on volatility when tail risk differs (use ES contributions too).
- Ignoring correlation changes in stress (risk contributions spike).

---

## 8. Performance Measurement and Attribution

**Theory and financial application.** Measure what was earned (time-weighted returns), relative
to what risk was taken, and explain the sources (allocation, selection, factors, timing,
currency, costs).

**Key formulas**
- Time-weighted return: \(\prod_t(1+R_t)-1\) with sub-periods at external cash flows; money-
  weighted = IRR.
- Brinson–Fachler (per segment \(j\)): allocation \((w_{p,j}-w_{b,j})(R_{b,j}-R_b)\); selection
  \(w_{b,j}(R_{p,j}-R_{b,j})\); interaction \((w_{p,j}-w_{b,j})(R_{p,j}-R_{b,j})\).
- Multi-period linking (Carino or Menchero smoothing) so effects sum to geometric excess return.
- Factor attribution: \(R_p-R_f=\sum_k x_kf_k+\text{specific}\).
- Risk-adjusted: Sharpe, Sortino, IR, Treynor, Jensen's alpha, M², Calmar (see QM §13).
- Cost attribution: implementation shortfall = paper return − actual (simulated) return,
  decomposed into delay, impact, spread, opportunity cost.
- Appraisal: is alpha statistically distinguishable from zero after costs and factor exposures?

**Practical example (procedure).** For a simulated portfolio vs its benchmark, run monthly
Brinson–Fachler by sector, link multi-period effects, reconcile the sum to the total active
return, then run factor attribution and compare conclusions.

**Python**
```python
def brinson_fachler(wp, wb, rp, rb):
    Rb = (wb * rb).sum()
    alloc = (wp - wb) * (rb - Rb); sel = wb * (rp - rb); inter = (wp - wb) * (rp - rb)
    assert np.isclose(alloc.sum() + sel.sum() + inter.sum(), (wp * rp).sum() - Rb)
    return alloc, sel, inter
```

**R / Stata 18.** Same arithmetic in R; Stata for regression-based (factor/timing) attribution
e.g. Treynor–Mazuy and Henriksson–Merton timing tests with `newey`.

**Assumptions and limitations.** Attribution depends on segment definitions and benchmark; factor
attribution depends on the risk model. GIPS-style presentation principles (fair representation,
full disclosure) guide reporting in spirit; CQTI simulated results are **not** GIPS-compliant
performance records.

**Common mistakes**
- Attribution effects that don't reconcile to total.
- Comparing to an inappropriate or changed benchmark.
- Presenting backtested performance as track record.

---

## 9. Portfolio Rebalancing

**Theory and financial application.** Rebalancing restores target risk; it trades off tracking
error to targets against transaction costs and taxes. Policies: calendar, percentage-range
(tolerance bands), volatility-scaled bands, and cost-aware optimal no-trade regions.

**Key formulas**
- Drift: \(w_{i,t}=\frac{w_{i,t-1}(1+R_{i,t})}{1+R_{p,t}}\).
- Tolerance band for asset \(i\) wider when costs are higher, correlation with rest of portfolio
  higher, and volatility lower (Masters-type heuristic); optimal bands from dynamic programming
  (Leland) — implemented, not assumed.
- Partial rebalancing to band edge vs to target.
- Turnover \(=\tfrac12\sum|w^{new}-w^{drift}|\); cost \(=\sum c_i|\Delta w_i|\cdot V\).

**Practical example (procedure).** Compare calendar (monthly/quarterly), 5/10/20% relative-band,
and cost-aware no-trade-region policies on a multi-asset portfolio, net of costs; report tracking
error to target, turnover, and net return distribution; count variants in the trial log.

**Implementation.** Python `portfolio/rebalance` with tests: no trade occurs inside bands; drift
math exact.

**Common mistakes**
- Rebalancing at the same close price used for the signal (look-ahead).
- Ignoring taxes for taxable mandates.
- Choosing the best rebalance policy in-sample and reporting it as robust.

---

## 10. Behavioral Finance

**Theory and financial application.** Investors and managers deviate from rational models:
cognitive errors (anchoring, confirmation, overconfidence, representativeness, availability,
hindsight) and emotional biases (loss aversion, regret aversion, endowment, status quo).
Prospect theory: value function concave for gains, convex and steeper for losses, with
probability weighting. Behavioral mechanisms are proposed explanations for momentum,
post-earnings drift, overreaction and the disposition effect — they are hypotheses, not proven
causes.

**Key formulas**
- Prospect value: \(v(x)=x^\alpha\) for \(x\ge0\), \(-\lambda(-x)^\beta\) for \(x<0\),
  \(\lambda>1\) (loss aversion).
- Disposition effect: \(PGR-PLR\), proportion of gains realized minus proportion of losses
  realized (requires account-level data).
- Capital gains overhang (Grinblatt–Han) as a stock-level proxy.

**CQTI application — the researcher's own biases.** The most important behavioral risks in a
quant platform are those of the researcher and of Claude: overfitting, confirmation bias in
specification search, narrative bias in reports, hindsight in "explaining" results, and
reluctance to accept NO TRADE. Controls: pre-registration, variant logs, independent validation
(CLAUDE.md §14 separation of duties), and default-to-NO-TRADE.

**Practical example (procedure).** Test whether a capital-gains-overhang measure predicts returns
after controlling for momentum, net of costs; interpret as consistent or inconsistent with a
disposition-effect hypothesis, without claiming causal proof.

**Common mistakes**
- Using behavioral stories to rationalize any backtest result after the fact.
- Assuming a bias exists in the market because it exists in lab studies.

---

## 11. Institutional and Individual Portfolio Management

**Theory and financial application.**
- **Institutions:** defined-benefit pensions (liability-relative, funded status, surplus risk),
  endowments/foundations (spending rule, intergenerational equity, illiquidity tolerance),
  insurers (ALM, regulatory capital), banks (ALM, liquidity rules), sovereign wealth funds
  (multiple objectives). Key: liabilities, spending, liquidity and regulation define the problem.
- **Individuals:** human capital, life-cycle, taxes, estate, goals-based buckets, sequence-of-
  returns risk in decumulation.

**Key formulas**
- Funded ratio \(=A/L\); surplus \(=A-L\); liability duration hedging ratio.
- Endowment spending rule (smoothed): \(S_t=s\,[\theta\,MV_{t-1}+(1-\theta)\bar{MV}_{t-k:t-1}]\);
  sustainability requires \(E[R]\ge s+\text{inflation}+\text{costs}\).
- After-tax return \(=R(1-t)\) (simplified; actual depends on realization and lot accounting).
- Probability of meeting a goal via Monte Carlo (seeded, labelled `SYNTHETIC` paths).

**CQTI scope.** CQTI models these mandates for **research** (e.g. testing an LDI hedge
programme or spending-rule sustainability on documented data). It does **not** provide
personalized advice to individuals (CLAUDE.md §1).

**Common mistakes**
- Asset-only optimization for liability-driven investors.
- Ignoring sequence risk in decumulation.
- Treating Monte Carlo goal probabilities as precise.

---

## 12. Theoretical Frameworks vs. Empirical Evidence

| Framework | Empirical question for CQTI |
|---|---|
| MPT/efficient frontier | Out-of-sample performance of optimized vs naive (1/N) portfolios — evidence often favors simplicity when estimation error is large |
| CAPM | Weak empirical support for beta–return linearity; low-beta anomaly |
| Factor models | Which factors are robust after costs and multiple testing |
| Behavioral finance | Distinguishing behavioral from risk-based explanations |
| Risk parity | Performance depends on leverage cost and bond–equity correlation regime |

---

## 13. Integration with CQTI Architecture

| Component | Role |
|---|---|
| `config/` | Model mandates (IPS), risk budgets, rebalancing policies, cost parameters |
| `models/` | CMAs, risk models (factor covariance, shrinkage), Black–Litterman views |
| `portfolio/` | Optimizers, rebalancing, no-trade regions, LDI and allocation modules |
| `risk/` | Final authority: APPROVE / RESIZE / VETO against mandate limits |
| `backtesting/` | Simulated implementation with costs, drift, cash flows |
| `reports/` | Performance, attribution, risk-contribution reports with full disclosure |
| `R/`, `stata/` | Regression-based attribution and timing tests, risk-model validation cross-checks |

Pipeline: signals (`strategies/`) → proposed weights (`portfolio/`) → risk engine (`risk/`) →
simulated execution (`execution/`). The portfolio layer may itself return NO TRADE; the risk
engine may override any proposal.

---

## 14. Validation Procedures

1. **Mandate tests:** every proposed portfolio satisfies constraints or is resized/vetoed (tests).
2. **Optimizer tests:** known solutions (e.g. GMV closed form) reproduced; convergence asserted;
   no-trade region respected.
3. **Risk-model validation:** bias statistics, VaR backtests, realized vs forecast TE.
4. **Attribution reconciliation:** effects sum to total active return.
5. **Out-of-sample comparisons** against 1/N and simple benchmarks; deflated Sharpe for selected
   configurations; trial count logged.
6. **Robustness:** CMA sensitivity, cost stress, alternative risk models, sub-periods.
7. **Cross-language** checks of attribution regressions and matrix computations.

## 15. Reproducibility Requirements

Mandate, CMA and risk-model versions recorded; optimizer settings and solver status logged;
rebalancing calendar deterministic; seeds for resampling/Monte Carlo; run manifest per
CLAUDE.md §11.

## 16. Tool and Data Availability (checked 2026-12-04)

- Python: numpy, scipy, pandas, scikit-learn (Ledoit–Wolf), statsmodels available; `cvxpy`,
  `PyPortfolioOpt`, `riskfolio-lib` not installed (approval required).
- R 4.4.2 (165 packages; inventory in `docs/SETUP.md`): `quadprog` installed; `PortfolioAnalytics`, `PerformanceAnalytics` not installed (need approval).
- Stata 18 not located.
- No benchmark constituent/weight dataset ingested.

## 17. Analyst Checklist

- [ ] Mandate (IPS) in config before backtesting; benchmark fixed in advance
- [ ] Inputs (CMAs, risk model) documented with uncertainty
- [ ] Optimizer converged; constraints satisfied; no-trade option available
- [ ] Costs and turnover included; rebalancing executes after signal time
- [ ] Risk engine applied; resize/veto counts reported
- [ ] Attribution reconciles; performance labelled simulated
- [ ] Compared with naive benchmarks out-of-sample
- [ ] Conclusion allows "insufficient evidence" / NO TRADE
