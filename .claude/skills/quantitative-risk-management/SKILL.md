---
name: quantitative-risk-management
description: CQTI quantitative trading framework skill for the risk engine and risk analytics. Use when designing, implementing or validating Value at Risk (historical, parametric, Monte Carlo, filtered), Expected Shortfall, maximum drawdown and drawdown controls, stress testing and scenario analysis, exposure limits, correlation and concentration risk, liquidity risk, risk-adjusted performance measurement, risk-based position sizing, and the APPROVE/RESIZE/VETO logic of CQTI's risk engine — in Python (primary), R or Stata 18 for cross-checks. Enforces the risk engine's veto authority, conservative defaults on missing data, VaR backtesting, no fabricated risk figures, and NO TRADE as the safe state.
---

# Quantitative Risk Management — CQTI Quantitative Trading Framework

**Framework layer:** `risk/` — final authority between portfolio construction and simulated
execution (CLAUDE.md §8).
**CFA foundations:** `quantitative-methods` (§11 Monte Carlo, §13 risk measures),
`portfolio-management` (§7 risk budgeting), `derivatives` (§8 derivatives risk),
`fixed-income` (§6 rate risk), `alternative-investments` (§9 liquidity), `ethics-professional-standards`.
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

1. Limits live in `config/` (mandate), versioned and changed only by reviewed edits. Strategies
   cannot alter them.
2. For every proposed portfolio, compute the risk measures in this skill using information
   available at decision time.
3. Apply the decision logic (§11): APPROVE, RESIZE (scale to fit), or VETO (keep current/safe state).
4. Log every decision with inputs and the binding limit.
5. Missing/stale data, model failure, or failed validation ⇒ VETO / NO TRADE (fail safe, not fail open).

### Hard rules (CLAUDE.md §2, §8)

No invented VaR, ES, drawdown or stress figures. The risk engine cannot be bypassed in runs that
claim to represent tradable results. No live orders. Examples are procedures only.

### Notation

| Symbol | Meaning |
|---|---|
| \(L=-\Delta V\) | loss over horizon \(h\) |
| \(VaR_\alpha\) | loss quantile at confidence \(\alpha\) (e.g. 0.99) |
| \(ES_\alpha\) | expected loss beyond \(VaR_\alpha\) |
| \(DD_t\) | drawdown \(=1-V_t/\max_{s\le t}V_s\) |
| \(\mathbf w,\Sigma\) | weights, covariance |

---

## 1. Value at Risk

**Definition.** \(VaR_\alpha=\inf\{\ell:P(L>\ell)\le1-\alpha\}\). VaR is not sub-additive in general and
says nothing about losses beyond the quantile.

**Methods**
- **Historical simulation:** empirical quantile of portfolio P&L revalued on past \(n\) scenario
  returns (current weights × historical returns). Simple; window-dependent; slow to react.
- **Filtered historical simulation:** standardize past returns by GARCH/EWMA vol, rescale by
  current vol forecast (`volatility-modelling`).
- **Parametric (variance–covariance):** \(VaR=-(\mathbf w^\top\boldsymbol\mu h)+z_\alpha\sqrt{h\,\mathbf w^\top\Sigma\mathbf w}\,V\);
  Cornish–Fisher adjustment for skew/kurtosis; Student-t quantiles.
- **Monte Carlo:** simulate risk factors (correlated, fat-tailed), full revaluation (required for
  options — delta-normal VaR is inadequate for non-linear books).
- Horizon scaling \(\sqrt h\) assumes i.i.d. returns — state when used; prefer direct multi-day
  simulation.

**Python**
```python
def hist_var_es(pnl: np.ndarray, alpha: float):
    loss = -np.asarray(pnl); var = np.quantile(loss, alpha)
    es = loss[loss >= var].mean()
    return var, es
def param_var(w, Sigma, V, alpha, h=1, mu=None):
    from scipy.stats import norm
    m = 0.0 if mu is None else w @ mu * h
    return V * (-m + norm.ppf(alpha) * np.sqrt(h * w @ Sigma @ w))
def filtered_hs(ret_hist: pd.DataFrame, vol_hist: pd.DataFrame, vol_now: pd.Series, w, V, alpha):
    z = ret_hist / vol_hist                       # standardized with ex-ante vols
    pnl = V * (z * vol_now).values @ w
    return hist_var_es(pnl, alpha)
```

**R**
```r
loss <- -pnl; v <- quantile(loss, alpha, type = 7); es <- mean(loss[loss >= v])
```

**Stata 18**
```stata
gen double loss = -pnl
_pctile loss, p(99)
scalar var99 = r(r1)
summarize loss if loss >= var99
```

**VaR backtesting**
- Exceedance indicator \(I_t=\mathbf 1[L_t>VaR_{t\mid t-1}]\).
- Kupiec POF: \(LR_{uc}=-2\ln\frac{(1-p)^{T-x}p^x}{(1-\hat p)^{T-x}\hat p^x}\sim\chi^2_1\), \(p=1-\alpha\), \(x=\sum I_t\).
- Christoffersen independence test (clustered exceptions) and conditional coverage \(LR_{cc}=LR_{uc}+LR_{ind}\sim\chi^2_2\).

```python
from scipy.stats import chi2
def kupiec(exceed: np.ndarray, p: float):
    T, x = len(exceed), exceed.sum(); ph = x / T
    if x in (0, T): ll1 = 0.0
    else: ll1 = (T - x) * np.log(1 - ph) + x * np.log(ph)
    ll0 = (T - x) * np.log(1 - p) + x * np.log(p)
    lr = -2 * (ll0 - ll1); return lr, 1 - chi2.cdf(lr, 1)
```

---

## 2. Expected Shortfall

**Definition.** \(ES_\alpha=E[L\mid L\ge VaR_\alpha]\) (for continuous distributions; use the
tail-average definition for discrete samples). Coherent (sub-additive); captures tail severity;
harder to backtest and needs more data.

**Parametric** (normal, zero mean): \(ES_\alpha=\sigma\frac{\varphi(z_\alpha)}{1-\alpha}\); Student-t
closed forms available.

**Component ES** (risk attribution): \(ES_i=E[-w_ir_i\mid L\ge VaR]\), summing to ES — estimate via
scenario conditional means.

**Backtesting.** Acerbi–Székely style tests or ES-implied exceedance severity checks; report sample
size limitations.

---

## 3. Maximum Drawdown

**Formulas.** \(DD_t=1-\frac{V_t}{\max_{s\le t}V_s}\); \(MDD=\max_tDD_t\); duration (time below previous
peak), time to recovery; Calmar \(=\text{ann. return}/MDD\); conditional drawdown at risk (mean of worst
drawdowns).

**Drawdown control rules (tested variants)**
- Exposure scaling: \(\kappa_t=\max\!\big(0,1-\frac{DD_t}{DD_{max}}\big)\) (linear de-risking).
- Circuit breakers: at \(DD_t\ge d_1\) reduce to \(x\%\); at \(d_2\) move to NO TRADE; re-entry rules
  fixed ex ante (time-based or recovery-based) — evaluate whipsaw cost.
- Expected MDD depends on Sharpe, volatility and horizon — simulated (`SYNTHETIC`) distributions of
  MDD under the strategy's own return model give context for whether observed drawdown is
  unusual.

**Python**
```python
def drawdown_stats(equity: pd.Series):
    peak = equity.cummax(); dd = 1 - equity / peak
    underwater = dd > 0
    runs = (underwater != underwater.shift()).cumsum()[underwater]
    max_dur = runs.value_counts().max() if not runs.empty else 0
    return {"mdd": dd.max(), "max_duration_periods": int(max_dur)}
```

**Stata 18** — see `quantitative-methods` §13 drawdown code.

---

## 4. Stress Testing

**Types**
- **Historical stress:** replay factor moves from documented past episodes (computed from data in
  `data/market/`, not typed in) on today's portfolio.
- **Hypothetical stress:** specified shocks (e.g. equity −x%, rates +y bp, credit spreads +z bp,
  vol ×k, FX moves, correlation → 1) defined in `config/stress/`.
- **Reverse stress:** find the smallest shock that breaches a loss threshold:
  \(\min\|\mathbf s\|_{\Sigma^{-1}}\) s.t. \(L(\mathbf s)\ge\ell^*\); for linear books
  \(\mathbf s^*=\ell^*\frac{\Sigma\mathbf e}{\mathbf e^\top\Sigma\mathbf e}\), exposures \(\mathbf e\).
- **Liquidity stress:** wider spreads, lower ADV, higher impact; time to liquidate.
- **Margin/funding stress:** margin increases and collateral haircuts.

**Implementation.** Full revaluation for non-linear instruments (`derivatives` §8); factor-mapped
stress for large books; results feed limits (max stress loss).

---

## 5. Scenario Analysis

**Concept.** Coherent, narrative-consistent multi-factor scenarios (e.g. stagflation, growth shock,
liquidity crisis) translated into factor moves, possibly conditional: given a shock to some
factors, others move per their conditional expectation
\(E[\mathbf f_2\mid\mathbf f_1=\mathbf s_1]=\Sigma_{21}\Sigma_{11}^{-1}\mathbf s_1\) (estimated in stress-period
covariances, since correlations differ in crises).

**Regime-conditioned scenarios** from `market-regime-analysis`; macro scenarios from `economics`.

**Python**
```python
def conditional_shock(Sigma, idx_shocked, s1):
    i, j = idx_shocked, [k for k in range(Sigma.shape[0]) if k not in idx_shocked]
    s2 = Sigma[np.ix_(j, i)] @ np.linalg.solve(Sigma[np.ix_(i, i)], s1)
    full = np.zeros(Sigma.shape[0]); full[i] = s1; full[j] = s2; return full
```

---

## 6. Exposure Limits

**Limit families (config)**
- Gross and net exposure; leverage.
- Single position (% NAV), issuer, sector, country, currency.
- Factor exposures (beta, style factors) — from the risk model.
- Greeks (delta, gamma, vega by expiry bucket) and DV01/key-rate DV01.
- Volatility target band; VaR/ES limits; max stress loss.
- Turnover per period; number of positions.

**Measurement.** \(\text{gross}=\sum|w_i|\), \(\text{net}=\sum w_i\), \(\beta_p=\boldsymbol\beta^\top\mathbf w\),
\(\mathbf x=\mathbf B^\top\mathbf w\). Limits are evaluated on **post-trade** proposed portfolios and on
**drifted** holdings between rebalances (breaches by drift trigger RESIZE at next decision).

---

## 7. Correlation Risk

**Concepts.** Diversification depends on correlations that are unstable and tend to rise in
stress; correlation breakdown makes hedges fail.

**Measures**
- Average pairwise correlation; absorption ratio (share of variance in top \(k\) eigenvalues):
  \(AR=\sum_{j\le k}\lambda_j/\sum_j\lambda_j\).
- Effective number of bets (entropy of risk contributions on principal components).
- Diversification ratio \(DR=\frac{\mathbf w^\top\boldsymbol\sigma}{\sigma_p}\).
- Stress correlations: estimate on stress subsamples or impose correlation shocks (e.g. blend
  \(\rho^{stress}=(1-\theta)\rho+\theta\mathbf 1\mathbf 1^\top\), ensure PSD by eigenvalue clipping).
- DCC-GARCH dynamic correlations (`volatility-modelling` §3).

**Python**
```python
def absorption_ratio(cov, k):
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]; return ev[:k].sum() / ev.sum()
def nearest_psd(C):
    vals, vecs = np.linalg.eigh(C); C2 = vecs @ np.diag(np.clip(vals, 1e-10, None)) @ vecs.T
    d = np.sqrt(np.diag(C2)); return C2 / np.outer(d, d)
```

**R / Stata 18.** `eigen()` in R; `matrix symeigen` in Stata / Mata `symeigensystem()`.

---

## 8. Liquidity Risk

**Market liquidity**
- Days to liquidate \(=\frac{|q_i|}{p_{max}ADV_i}\); portfolio liquidity profile (share liquidated within
  1, 5, 20 days).
- Liquidity-adjusted VaR: \(LVaR=VaR+\tfrac12\sum_i|q_i|P_i\cdot\text{spread}_i\) (+ stressed spread
  multiplier); impact cost of forced liquidation via the square-root model.
- Concentration in illiquid names; ADV percentiles.

**Funding liquidity.** Margin requirements, financing availability, collateral haircuts; liquidity
buffer \(\ge\) stressed margin call.

**Controls.** Max % ADV per position; liquidity-tier limits; stressed-liquidation cost limit; illiquid
or stale-priced instruments ⇒ VETO new exposure.

---

## 9. Risk-Adjusted Performance

Metrics (`quantitative-methods` §13): Sharpe, Sortino, Calmar, information ratio, Omega, return/ES
(STARR), return over max drawdown. Rules:
- Always net of costs; annualization stated; uncertainty (bootstrap CI) reported.
- Compare risk realized vs risk forecast (risk-model calibration: bias statistic ≈ 1).
- Attribute realized risk to factors/strategies (`portfolio-management` §7).
- Report share of time in NO TRADE and counts of RESIZE/VETO decisions.

---

## 10. Risk-Based Position Sizing

- **Volatility contribution budgets:** scale each strategy/asset so \(RC_i\) matches its budget
  (`portfolio-optimization` §4).
- **VaR/ES budgeting:** \(w_i\) such that component ES within budget.
- **Stop-distance sizing:** units from risk-per-trade and stop distance, with a gap-risk overlay
  (size so that a stress gap loss ≤ gap budget).
- **Portfolio vol targeting** with leverage cap.
- **Drawdown-conditioned sizing** (§3).
- Sizing never increases risk beyond mandate limits; the risk engine computes the RESIZE factor
  \(\kappa=\min_j\frac{\text{limit}_j}{\text{measure}_j(\mathbf w)}\) for limits that scale linearly with size
  (gross, VaR under linear scaling, vol), and iterates/re-evaluates for non-linear ones.

---

## 11. Risk Engine Decision Logic (APPROVE / RESIZE / VETO)

```python
from dataclasses import dataclass
@dataclass
class Decision:
    action: str            # "APPROVE" | "RESIZE" | "VETO"
    weights: np.ndarray
    binding: list          # limits that bound or failed
    inputs_hash: str

def review(proposal, current, ctx, limits, measures) -> Decision:
    """measures: dict name -> fn(weights, ctx) returning a value comparable with limits[name].
       Fail safe: any data/model problem -> VETO (keep current or move to safe state)."""
    if not ctx.data_fresh or not ctx.models_ok:
        return Decision("VETO", ctx.safe_state(current), ["data_or_model"], ctx.hash)
    vals = {k: f(proposal, ctx) for k, f in measures.items()}
    breaches = [k for k, v in vals.items() if not np.isfinite(v) or v > limits[k]]
    if not breaches:
        return Decision("APPROVE", proposal, [], ctx.hash)
    scalable = [k for k in breaches if k in ctx.linear_measures]
    if len(scalable) == len(breaches):
        kappa = min(limits[k] / vals[k] for k in breaches)
        resized = proposal * kappa
        if all(measures[k](resized, ctx) <= limits[k] for k in measures):
            return Decision("RESIZE", resized, breaches, ctx.hash)
    return Decision("VETO", ctx.safe_state(current), breaches, ctx.hash)
```
Notes: scaling toward zero reduces risk relative to cash, not relative to current holdings — the
safe state and resize path must be defined per mandate (e.g. scale the *trade* rather than the
*portfolio* when current holdings already comply). Unit tests cover every branch (CLAUDE.md §12).

---

## 12. Theoretical Model vs. Executable Risk Logic

| Layer | Theory | CQTI executable logic |
|---|---|---|
| Measure | True loss distribution | Estimated with stated method, window, confidence; model risk acknowledged |
| Limits | Optimal risk appetite | Mandate limits in config, reviewed changes only |
| Decision | — | Deterministic APPROVE/RESIZE/VETO with logs |
| Failure | — | Fail safe: missing/stale data or model errors ⇒ VETO / NO TRADE |
| Validation | Correct model | VaR/ES backtests, stress reviews, independence from strategy authors |

---

## 13. Validation and Reproducibility

- Known-answer: normal VaR/ES closed forms vs simulation (seeded `SYNTHETIC`); historical VaR on
  hand-made samples; Kupiec on simulated correct-coverage exceedances (rejection ≈ nominal).
- Branch tests: each limit breach yields the correct decision; NO TRADE/veto when data stale.
- VaR/ES backtests OOS; stress scenario library versioned; drawdown-rule whipsaw analysis.
- Separation of duties: risk reviewer independent from strategy author (CLAUDE.md §14).
- Manifest: limit-config version, risk-model version, scenario set, windows, seeds, decision log hash.

## 14. Integration with Other CQTI Skills

Receives proposals from `portfolio-optimization`; uses vol/correlation from `volatility-modelling`,
regimes from `market-regime-analysis`, exposures from `factor-investing`; supplies decisions to
`quantitative-backtesting`; strategy skills (`momentum-strategies`, `mean-reversion`,
`statistical-arbitrage`, `technical-analysis`) must handle VETO/NO TRADE gracefully.

## 15. Tool Availability (checked 2026-12-26)

Python: numpy, scipy, pandas, statsmodels, scikit-learn. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`): `quantile`, `eigen`, `boot`.
Stata 18 not located. The risk engine exists: `risk/engine.py` (APPROVE / RESIZE / VETO), `limits.py`, `measures.py`,
`stress.py`; the code in §11 is a teaching example. There is no `config/risk_limits.yaml`, so every proposal is VETO.
Only the owner creates that file; `config/risk_limits.example.yaml` is an unapproved template.

## 16. Checklist

- [ ] Limits sourced from versioned mandate config
- [ ] VaR/ES method, window, confidence and horizon stated; backtested
- [ ] Full revaluation for non-linear exposures; stress and scenario library applied
- [ ] Correlation and liquidity stress included
- [ ] Decision logged with binding limits; fail-safe paths tested
- [ ] Risk-adjusted performance reported net, with NO TRADE share and veto counts
