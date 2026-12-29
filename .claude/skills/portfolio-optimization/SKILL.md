---
name: portfolio-optimization
description: CQTI quantitative trading framework skill for portfolio optimization and sizing. Use when turning signals into target weights — mean-variance optimization, efficient frontier estimation, Black–Litterman, risk parity and equal risk contribution, minimum variance, hierarchical risk parity, position sizing (volatility targeting, fractional Kelly, risk-per-trade), portfolio constraints (budget, long-only, leverage, sector, factor, liquidity, turnover), and rebalancing policy with no-trade regions — in Python (primary), R or Stata 18 (Mata) for cross-checks. Enforces robust inputs, cost-aware objectives, solver verification, the risk engine's veto, and NO TRADE as a feasible solution.
---

# Portfolio Optimization — CQTI Quantitative Trading Framework

**Framework layer:** `portfolio/` (between `strategies/` and `risk/`).
**CFA foundations:** `portfolio-management` (§2–3 MPT/frontier, §6 optimization, §7 risk budgeting,
§9 rebalancing), `quantitative-methods` (§5 covariance shrinkage, §12 portfolio mathematics,
§14 optimization).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. Inputs: expected returns or signal scores (from strategy skills), a covariance/risk model
   (`volatility-modelling`, `factor-investing`), current holdings, mandate constraints (`config/`),
   and cost model (`quantitative-backtesting` §8).
2. Choose the method by how trustworthy the inputs are: weaker return forecasts ⇒ more reliance on
   risk-based methods (min-variance, risk parity) or heavy shrinkage.
3. Solve, then **verify**: convergence, constraints satisfied, weights sensible, no-trade check.
4. Hand proposed weights to the risk engine (APPROVE/RESIZE/VETO). The optimizer never bypasses it.
5. Compare out-of-sample against simple alternatives (1/N, inverse-vol) net of costs.

### Hard rules (CLAUDE.md §2)

No invented expected returns, covariances or optimal weights. Optimizer output is only as good as
its documented inputs. Examples are procedures only. No live orders.

### Notation

| Symbol | Meaning |
|---|---|
| \(\mathbf w,\mathbf w_0\) | target and current weights |
| \(\boldsymbol\mu,\boldsymbol\Sigma\) | expected excess returns, covariance |
| \(\lambda\) | risk aversion |
| \(\mathbf c\) | linear cost rates; \(\phi(\cdot)\) impact cost |
| \(\mathbf B\) | factor exposure matrix |

---

## 1. Mean-Variance Optimization

**Problem.** \(\max_{\mathbf w}\ \mathbf w^\top\boldsymbol\mu-\frac\lambda2\mathbf w^\top\boldsymbol\Sigma\mathbf w-\mathbf c^\top|\mathbf w-\mathbf w_0|-\phi(\mathbf w-\mathbf w_0)\)
subject to constraints (§7).

**Unconstrained solution** \(\mathbf w^*=\frac1\lambda\boldsymbol\Sigma^{-1}\boldsymbol\mu\). Weight error is
driven mostly by errors in \(\boldsymbol\mu\); small changes in \(\boldsymbol\mu\) can flip weights.

**Robustness tools**
- Shrink \(\boldsymbol\mu\) toward a prior (zero, equal Sharpe, equilibrium); scale signals into
  expected returns via \(\mu_i=IC\cdot\sigma_i\cdot z_i\) (Grinold), with IC estimated OOS.
- Shrink \(\boldsymbol\Sigma\) (Ledoit–Wolf, factor model); check condition number.
- Constraints as regularization; \(L_1/L_2\) penalties on weights or trades.
- Robust optimization (uncertainty sets on \(\boldsymbol\mu\)); resampled efficiency.

**Python** (`cvxpy` not installed — approval; `scipy` SLSQP fallback)
```python
import numpy as np
from scipy.optimize import minimize
def mv_optimize(mu, Sigma, w0, lam, cost, bounds, extra_cons=()):
    def obj(w): return -(w @ mu - 0.5 * lam * w @ Sigma @ w - cost @ np.abs(w - w0))
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_cons]
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-12})
    return res          # caller checks res.success and constraint residuals
```
The \(|\cdot|\) term is non-smooth; for production use a convex solver or split trades into buy/sell
variables. Always compare objective at the solution with \(\mathbf w_0\) (no-trade value, §8).

**R**
```r
w_unc <- solve(Sigma, mu) / lam      # quadprog for constrained QP needs approval
```

**Stata 18 (Mata, unconstrained cross-check)**
```stata
mata:
S = st_matrix("Sigma"); m = st_matrix("mu")'
w = cholsolve(S, m) / `lam'
end
```

**Failure conditions.** Corner solutions; ill-conditioned \(\boldsymbol\Sigma\) (\(N\) close to \(T\));
signals mis-scaled into returns; non-convergence silently accepted.

---

## 2. Efficient Frontier

**Computation.** Solve min-variance for a grid of target returns (or max return for target risk)
under constraints (`portfolio-management` §3 for closed forms).

**Uses in CQTI.** Diagnostic only: visualize trade-offs and estimation risk. Plot the in-sample
frontier, the bootstrap/resampled frontier, and realized OOS risk–return of chosen portfolios —
never present an in-sample frontier as attainable.

**Python**
```python
def frontier(mu, Sigma, targets, bounds):
    out = []
    for tgt in targets:
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1},
                {"type": "eq", "fun": lambda w, t=tgt: w @ mu - t}]
        r = minimize(lambda w: w @ Sigma @ w, np.full(len(mu), 1/len(mu)), method="SLSQP",
                     bounds=bounds, constraints=cons)
        out.append((tgt, np.sqrt(r.fun) if r.success else np.nan, r.x if r.success else None))
    return out
```

---

## 3. Black–Litterman

**Model.** Prior (equilibrium) \(\boldsymbol\Pi=\lambda\boldsymbol\Sigma\mathbf w_{mkt}\); views
\(P\boldsymbol\mu=Q+\boldsymbol\varepsilon\), \(\boldsymbol\varepsilon\sim N(0,\Omega)\); posterior
\(\boldsymbol\mu_{BL}=[(\tau\Sigma)^{-1}+P^\top\Omega^{-1}P]^{-1}[(\tau\Sigma)^{-1}\boldsymbol\Pi+P^\top\Omega^{-1}Q]\),
posterior covariance \(\Sigma+[(\tau\Sigma)^{-1}+P^\top\Omega^{-1}P]^{-1}\).

**Choices to document.** \(\mathbf w_{mkt}\) source; \(\lambda\) (e.g. implied from market excess return
and variance); \(\tau\) (small; convention-dependent); \(\Omega\) (proportional to \(P\tau\Sigma P^\top\),
or Idzorek confidence calibration). Systematic views come from validated signals (e.g. factor or
momentum forecasts), with view uncertainty derived from their OOS forecast errors — never
hand-typed opinions.

**Python** — see `portfolio-management` §6 `bl_posterior`; add test: with no views, posterior = \(\Pi\);
with \(\Omega\to0\), views hold exactly.

**R / Stata 18.** Matrix algebra in base R (`solve`) and Mata (`luinv`/`cholinv`) for cross-checks.

---

## 4. Risk Parity

**Equal risk contribution (ERC).** \(RC_i=w_i(\boldsymbol\Sigma\mathbf w)_i=\frac{\sigma_p^2}{N}\) for all \(i\).
Long-only ERC has a unique solution; solve \(\min_{\mathbf y>0}\ \tfrac12\mathbf y^\top\Sigma\mathbf y-\frac1N\sum\ln y_i\),
then \(\mathbf w=\mathbf y/\mathbf 1^\top\mathbf y\) (convex formulation, Spinu-style).
- Naive risk parity (inverse vol): \(w_i\propto1/\sigma_i\) (ignores correlations).
- Risk budgeting: \(RC_i=b_i\sigma_p^2\) with budgets \(b_i\).
- Leverage to reach a volatility target: \(L=\sigma^*/\sigma_p\) — financing costs and leverage limits
  apply.
- **Hierarchical risk parity:** cluster assets on correlation distance \(d_{ij}=\sqrt{\tfrac12(1-\rho_{ij})}\),
  quasi-diagonalize, recursive bisection with inverse-variance splits — avoids inverting
  \(\Sigma\).

**Python**
```python
def erc_weights(Sigma, budgets=None):
    n = Sigma.shape[0]; b = np.full(n, 1/n) if budgets is None else np.asarray(budgets)
    f = lambda y: 0.5 * y @ Sigma @ y - b @ np.log(y)
    g = lambda y: Sigma @ y - b / y
    res = minimize(f, np.full(n, 1.0), jac=g, method="L-BFGS-B", bounds=[(1e-10, None)] * n)
    assert res.success, res.message
    w = res.x / res.x.sum()
    rc = w * (Sigma @ w); assert np.allclose(rc / rc.sum(), b, atol=1e-4)   # verify
    return w
```

**R**
```r
erc <- function(S, b = rep(1/nrow(S), nrow(S))) { o <- optim(rep(1, nrow(S)),
  function(y) 0.5*drop(t(y)%*%S%*%y) - sum(b*log(y)), function(y) drop(S%*%y) - b/y,
  method = "L-BFGS-B", lower = 1e-10); o$par / sum(o$par) }
```

**Failure conditions.** Low-vol assets require leverage; correlation regime shifts (stock–bond
correlation) change behaviour; budgets in vol terms ignore tail risk.

---

## 5. Minimum Variance

**Global minimum variance (GMV).** \(\mathbf w=\frac{\Sigma^{-1}\mathbf 1}{\mathbf 1^\top\Sigma^{-1}\mathbf 1}\);
long-only GMV via QP. Requires only \(\Sigma\) (better estimated than \(\boldsymbol\mu\)). Tends to
concentrate in low-vol/low-beta assets — sector and position caps advisable.

**Python**
```python
def gmv_long_only(Sigma, max_w):
    n = Sigma.shape[0]
    r = minimize(lambda w: w @ Sigma @ w, np.full(n, 1/n), jac=lambda w: 2 * Sigma @ w,
                 method="SLSQP", bounds=[(0, max_w)] * n,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return r
```
Test: unconstrained GMV via optimizer equals closed form.

---

## 6. Position Sizing

**Methods**
- **Volatility targeting:** \(w_{i}=\frac{\sigma^*_i}{\hat\sigma_{i}}\cdot s_i\) with signal \(s_i\in[-1,1]\);
  portfolio-level scaling \(\kappa=\sigma^*/\hat\sigma_p\), capped by max leverage.
- **Risk per trade:** units \(=\frac{\text{risk budget}\times V}{|\text{entry}-\text{stop}|\times\text{multiplier}}\)
  (stop distance often in ATR multiples). Gap risk can exceed the stop — size for gaps too.
- **Kelly criterion:** single bet \(f^*=\frac{p\,b-(1-p)}{b}\); continuous \(f^*=\mu/\sigma^2\); multi-asset
  \(\mathbf f^*=\Sigma^{-1}\boldsymbol\mu\). Full Kelly is extremely sensitive to estimation error and yields
  deep drawdowns — CQTI allows only **fractional Kelly** (fraction in config) as a cap, never as the
  default sizing engine.
- **Signal-strength sizing:** \(w\propto z\) capped; zero below threshold (NO TRADE).
- **Liquidity cap:** \(|w_iV|\le p_{max}\cdot ADV_i\cdot\text{days}\).

**Python**
```python
def vol_target_scale(port_ret_hist, target_vol, max_lev, halflife, ann):
    v = port_ret_hist.ewm(halflife=halflife).std().iloc[-1] * np.sqrt(ann)
    return float(np.clip(target_vol / v, 0, max_lev)) if v > 0 else 0.0   # zero/undefined vol -> no position
```

---

## 7. Portfolio Constraints

| Constraint | Form |
|---|---|
| Budget | \(\mathbf 1^\top\mathbf w=1\) (or \(=0\) dollar-neutral) |
| Long-only / bounds | \(l_i\le w_i\le u_i\) |
| Gross leverage | \(\sum|w_i|\le G\) |
| Net exposure | \(N_{min}\le\mathbf 1^\top\mathbf w\le N_{max}\) |
| Sector / country | \(\sum_{i\in g}w_i\in[a_g,b_g]\) |
| Factor exposure | \(|\mathbf B^\top\mathbf w-\mathbf x^{target}|\le\delta\) |
| Beta | \(\boldsymbol\beta^\top\mathbf w\in[\beta_{min},\beta_{max}]\) |
| Tracking error | \((\mathbf w-\mathbf w_b)^\top\Sigma(\mathbf w-\mathbf w_b)\le TE^2\) |
| Turnover | \(\tfrac12\sum|w_i-w_{0,i}|\le\tau\) |
| Liquidity | \(|w_i-w_{0,i}|V\le p_{max}ADV_i\) |
| Cardinality / min position | integer constraints (mixed-integer; heuristics otherwise) |
| Shorting availability | \(w_i\ge0\) where borrow unavailable |

Constraint values come from the mandate in `config/` (`portfolio-management` §1). The risk engine
re-checks them independently; optimizer constraints and risk-engine limits must agree (tested).

---

## 8. Rebalancing and No-Trade Regions

- **Calendar vs threshold vs cost-aware:** see `portfolio-management` §9.
- **No-trade decision (mandatory):** compute \(\Delta U=U(\mathbf w^*)-U(\mathbf w_0)-\text{cost}(\mathbf w^*-\mathbf w_0)\);
  if \(\Delta U\le\epsilon\) (threshold in config, ideally tied to forecast uncertainty), keep \(\mathbf w_0\).
- **Partial adjustment:** \(\mathbf w=\mathbf w_0+\eta(\mathbf w^*-\mathbf w_0)\), \(0<\eta\le1\), for slow-decay
  signals (Gârleanu–Pedersen intuition: trade partially toward an aim portfolio).
- **Buffers:** rank hysteresis for entry/exit of names.

**Python**
```python
def no_trade_gate(U, w_star, w0, cost_fn, eps):
    gain = U(w_star) - U(w0) - cost_fn(w_star - w0)
    return (w0, "NO_TRADE") if gain <= eps else (w_star, "REBALANCE")
```

---

## 9. Theoretical Model vs. Executable Trading Logic

| Layer | Theory | CQTI executable logic |
|---|---|---|
| Inputs | Known \(\boldsymbol\mu,\Sigma\) | Shrunk estimates from validated models; uncertainty recorded |
| Objective | Single-period utility | Utility net of costs and impact; turnover and no-trade gate |
| Solution | Analytical optimum | Numerical solver; convergence and constraint verification; fallback to previous weights or a simple rule if solver fails |
| Sizing | Full Kelly / unconstrained | Vol targeting, capped fractional Kelly, liquidity limits |
| Authority | — | Proposal only; risk engine APPROVE/RESIZE/VETO |

---

## 10. Validation and Reproducibility

- Known-answer tests: GMV closed form; ERC risk contributions equal; BL limiting cases; frontier
  monotonicity; constraint satisfaction to tolerance.
- Stability tests: weight changes under bootstrap resampling of inputs; condition numbers logged.
- OOS comparison vs 1/N, inverse-vol and current-holdings (NO TRADE) baselines net of costs; realized
  vs forecast risk.
- Solver logs (status, iterations, objective), random seeds for resampling, input snapshots in manifest.

## 11. Integration with Other CQTI Skills

Signals from `momentum-strategies`, `mean-reversion`, `statistical-arbitrage`, `factor-investing`,
`technical-analysis`; covariances from `volatility-modelling` / `factor-investing`; regime scaling
from `market-regime-analysis`; outputs to `quantitative-risk-management` (veto) and
`quantitative-backtesting` (simulation).

## 12. Tool Availability (checked 2026-12-04)

Python: numpy, scipy.optimize, scikit-learn (Ledoit–Wolf), scipy.cluster (HRP clustering). Not
installed (approval): `cvxpy`, `PyPortfolioOpt`, `riskfolio-lib`. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`): `quadprog`
installed. Stata 18 not located (Mata for cross-checks).

## 13. Checklist

- [ ] Inputs documented and shrunk; condition number checked
- [ ] Costs and turnover in objective; no-trade gate applied
- [ ] Solver converged; constraints verified independently
- [ ] Sizing capped (vol target, fractional Kelly, liquidity)
- [ ] Compared OOS with simple baselines incl. holding current weights
- [ ] Output passed to the risk engine; veto respected

## 14. Which Method, When

| Situation | Start with | Why |
|---|---|---|
| No trusted return forecast (usual) | equal weight or inverse volatility | fewest estimates to get wrong |
| Different risks, stable correlations | risk parity | balances risk, not money |
| Lowest risk wanted | minimum variance with caps | uses covariances only |
| Forecasts proven out of sample | mean-variance with shrinkage, or Black-Litterman | uses the forecast without trusting it fully |

Risk parity is not low risk. It leans on bonds, and with borrowing it suffers when stocks and bonds fall together, as in a supply shock (`economics` §20).
Always include the cheap rival (equal weight, 60/40) and holding the present weights.

```python
import numpy as np

def risk_shares(weights, cov):
    """Share of portfolio variance from each holding. 60/40 by money is far from 60/40 by risk."""
    w = np.asarray(weights, dtype=float)
    part = w * (np.asarray(cov, dtype=float) @ w)
    return part / part.sum()
```

## 15. CQTI Evidence So Far

**Historical simulations, not forecasts. Read the linked file for the current status. These periods have been seen, so do not tune on them.**

- Seven mixes against 60/40 (Sharpe 0.77): risk parity 0.71, minimum variance 0.69, inverse volatility 0.70, trend-filtered risk parity 0.80, regime switch 0.85. **None supported**, every range includes zero.
  Several lowered risk at the price of lower return (`research/strategy_lab/RESULTS.md`).
- Combining five strategies did not give a better Sharpe ratio than buy-and-hold: NO EVIDENCE (`docs/PROJECT_STATUS.md`).
- Code to reuse: `portfolio/optimization.py` (`risk_parity`, `minimum_variance`, `mean_variance`), `portfolio/sizing.py`, `models/allocation.py`.
