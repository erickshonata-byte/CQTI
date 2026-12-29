---
name: quantitative-backtesting
description: CQTI quantitative trading framework skill for backtesting and validation. Use when building, running or auditing historical simulations — vectorized and event-driven engines, timing conventions, look-ahead bias, survivorship bias, data leakage, walk-forward and purged/embargoed cross-validation, out-of-sample holdouts, transaction-cost and slippage models, parameter sensitivity, multiple-testing adjustments and backtest reporting — in Python (primary), with R/Stata for statistical cross-checks. Simulation only; never connects to brokers. Enforces CLAUDE.md §7, honest reporting of every variant, and NO TRADE as a valid outcome.
---

# Quantitative Backtesting — CQTI Quantitative Trading Framework

**Framework layer:** `backtesting/` (engine, cost models, validation) and `execution/` (simulated fills).
**CFA foundations:** `quantitative-methods` (§3–4 inference, §13 metrics, §16 validation),
`portfolio-management` (§8 performance), `ethics-professional-standards` (§5 objectivity, §7 data
integrity, §9 AI risks).
**Status of this document:** research and implementation guidance — not a trading engine. It
contains no market data and no results. All explanations are original to CQTI.

---

## 0. How to Use This Skill

A backtest answers: *"What would this precisely specified rule have done, given only information
available at each moment, after realistic frictions?"* It is a description of the past under
assumptions — never a forecast (CLAUDE.md §7).

1. Pre-register the strategy spec, parameters, universe, data lags, cost model, evaluation periods
   and success criteria (`research/`).
2. Run on training data; iterate there only. Every run is logged in the trial log.
3. Validate with walk-forward / purged CV; then evaluate **once** on the untouched holdout.
4. Report everything required by CLAUDE.md §13, including failed variants and NO TRADE share.

### Hard rules (CLAUDE.md §2)

- No performance number that was not produced by the CQTI engine on documented data.
- No result is "validated" without OOS evidence and the multiple-testing record.
- The engine simulates fills; there is no code path to a live broker.

### Notation

| Symbol | Meaning |
|---|---|
| \(t_d\) | decision time; \(t_e>t_d\) execution time |
| \(\mathbf w_t\) | target weights decided at \(t_d\) |
| \(c(\Delta\mathbf w)\) | transaction cost function |
| \(N_{trials}\) | number of configurations evaluated |

---

## 1. Historical Simulation

**Engine responsibilities**
1. Load point-in-time data snapshot (hashes verified).
2. At each decision time, build the information set \(\mathcal I_{t_d}\) (only rows with
   availability ≤ \(t_d\)).
3. Strategy maps \(\mathcal I_{t_d}\) → proposed weights (may be NO TRADE).
4. Portfolio construction and **risk engine** (APPROVE/RESIZE/VETO) produce final targets.
5. Simulated execution at \(t_e\) with fill, cost and slippage models; partial fills if
   participation limits bind.
6. Mark-to-market, corporate actions (dividends, splits, delistings), financing, borrow,
   margin.
7. Record positions, trades, costs, risk decisions, and NO TRADE events.

**Return accounting**
\(R^{net}_{t+1}=\sum_iw^{held}_{i,t}r_{i,t+1}-\frac{c(\Delta\mathbf w_t)}{V_t}-\text{financing}_t-\text{borrow}_t\),
with \(w^{held}\) the weights after execution and drift (`portfolio-management` §9).

---

## 2. Event-Driven and Vectorized Backtesting

| | Vectorized | Event-driven |
|---|---|---|
| How | Array operations over the full panel (`signal.shift(1) * returns`) | Loop over timestamped events (bars, fills, corporate actions, risk checks) |
| Strengths | Fast; ideal for research screening, parameter grids | Realistic path dependence: stops, partial fills, cash, margin, risk-engine state |
| Risks | Easy look-ahead via misaligned shifts; ignores path-dependent logic | Slower; more code to test |
| CQTI use | Prototyping and sensitivity grids (vectorbt allowed for prototypes) | Final reported results and anything with stops, sizing feedback, risk vetoes |

**Rule.** A vectorized result that is reported must be reconciled against the event-driven engine
on the same configuration (difference explained or within tolerance).

**Vectorized skeleton (Python)**
```python
def vectorized_bt(weights: pd.DataFrame, ret: pd.DataFrame, cost_bps: pd.DataFrame) -> pd.DataFrame:
    """weights decided at t (using info <= t) earn returns from t to t+1."""
    w_exec = weights.shift(1).fillna(0.0)                     # executed at t+1 open/close per convention
    gross = (w_exec * ret).sum(axis=1)
    turnover = w_exec.diff().abs().fillna(w_exec.abs())
    costs = (turnover * cost_bps / 1e4).sum(axis=1)
    return pd.DataFrame({"gross": gross, "cost": costs, "net": gross - costs,
                         "no_trade": (w_exec.abs().sum(axis=1) == 0)})
```
(Ignores drift between rebalances and path-dependent features — prototype only.)

**Event-driven skeleton (Python, structure only)**
```python
class Engine:
    def run(self, events):
        for ev in events:                       # time-ordered; ties resolved by documented priority
            self.book.apply_corporate_actions(ev)
            if ev.kind == "decision":
                info = self.data.as_of(ev.ts)                       # point-in-time view
                proposal = self.strategy.target(info, self.book)    # may be NO TRADE
                final = self.risk.review(proposal, info, self.book) # APPROVE / RESIZE / VETO
                self.oms.schedule(final, at=self.exec_time(ev.ts))
            elif ev.kind == "execution":
                fills = self.sim_exec.fill(self.oms.pending(ev.ts), self.data.market_at(ev.ts))
                self.book.update(fills)
            self.recorder.log(ev, self.book)
```

---

## 3. Look-Ahead Bias

**Definition.** Using information at \(t_d\) that was not available until later.

**Common sources**
- Signal computed from the same bar's close and executed at that close.
- Fundamentals keyed by period end instead of filing time; revised macro data (`economics` §11).
- Full-sample normalization, winsorization, PCA, or model fitting.
- Two-sided filters (HP), smoothed regime probabilities, `center=True` rolling windows.
- Index membership known only later; adjusted prices re-adjusted after the fact.
- Higher-timeframe bars used before they close (`technical-analysis` §8).
- Survivorship-filtered universes (a form of look-ahead).

**Automated test (mandatory, CLAUDE.md §12)**
```python
def test_no_lookahead(strategy, data, t_cut):
    base = strategy.signals(data)
    perturbed = data.copy(); perturbed.loc[perturbed.index > t_cut, :] *= 1.5   # corrupt the future
    pert = strategy.signals(perturbed)
    pd.testing.assert_frame_equal(base.loc[:t_cut], pert.loc[:t_cut])
```

---

## 4. Survivorship Bias

**Definition.** Testing only on securities that survived to today, excluding delisted, merged or
bankrupt ones — inflates returns, especially for small-cap, value, distress and short strategies.

**Controls**
- Universe membership by date (point-in-time constituents or listing status).
- Delisting returns included (and conservative assumptions when missing, documented).
- Crypto: include dead/delisted tokens; funds: include closed funds.
- When unavoidable (e.g. `yfinance` data), state the bias in every report and avoid conclusions
  that depend on small/distressed names.

**Audit metric.** Share of universe that later delists, by year; zero is a red flag.

---

## 5. Data Leakage

**Definition.** Information from the evaluation set influencing training (broader than look-ahead):
overlapping labels, feature selection on all data, hyperparameter tuning on the test set, repeated
peeking at the holdout, target leakage in features.

**Controls**
- **Purged k-fold CV:** remove training observations whose label horizon overlaps the test fold.
- **Embargo:** drop a buffer of observations after each test fold (serial correlation).
- **Combinatorial purged CV (CPCV)** to obtain a distribution of OOS paths.
- Feature-selection and scaling inside each training fold only.
- Holdout access control: the holdout is evaluated once per pre-registered hypothesis; additional
  looks are logged and penalize the conclusion.

**Python**
```python
def purged_kfold_indices(t_start, t_end, n_splits, embargo):
    """t_start/t_end: label start/end times per observation (pd.Series, same index)."""
    idx = np.arange(len(t_start)); folds = np.array_split(idx, n_splits)
    for test in folds:
        t0, t1 = t_start.iloc[test].min(), t_end.iloc[test].max()
        overlap = (t_start <= t1 + embargo) & (t_end >= t0)
        train = idx[~overlap.values]
        yield train, test
```
(`embargo` is a time offset such as `pd.Timedelta`; test with `SYNTHETIC` labels.)

---

## 6. Walk-Forward Testing

**Scheme.** Repeatedly: train/tune on window \([s,s+T_{train})\), test on \([s+T_{train},s+T_{train}+T_{test})\),
roll forward (rolling) or extend (expanding). Concatenate test segments for an OOS equity curve.

**Design choices (pre-registered)**: window lengths, refit frequency, tuning grid, selection
criterion (prefer robust criteria such as median performance across neighbours over the single best
point), embargo between train and test.

**Python**
```python
def walk_forward(dates, train_len, test_len, step, expanding=False):
    start = 0
    while start + train_len + test_len <= len(dates):
        tr0 = 0 if expanding else start
        yield dates[tr0:start + train_len], dates[start + train_len:start + train_len + test_len]
        start += step
```

**Diagnostics.** Parameter stability across folds; OOS/IS performance ratio; degradation trend.

---

## 7. Out-of-Sample Validation

- **Holdout:** most recent period (or reserved assets/markets) untouched until final evaluation.
- **Statistical evidence:** HAC t-stats; block-bootstrap CIs for Sharpe; deflated Sharpe ratio with
  \(N_{trials}\) and variance of trial Sharpes; Probability of Backtest Overfitting (CSCV);
  White's Reality Check / Hansen's SPA against a benchmark family.
- **Benchmarks:** buy-and-hold, cash (NO TRADE), 1/N, simple trend — the strategy must beat
  sensible alternatives after costs.
- **Decision rule:** pre-registered; ambiguous ⇒ status unchanged, conclusion "insufficient evidence".

**R / Stata 18 cross-checks**
```r
tsboot(net_ret, function(x) mean(x)/sd(x)*sqrt(252), R = 2000, l = L, sim = "geom")   # base 'boot'
```
```stata
tsset date
newey net_ret, lag(`L')                 // HAC test of mean net return
```

---

## 8. Transaction Costs and Slippage

**Cost components (all configurable in `config/`)**
- Commissions/fees (per share, per contract, bps; exchange and regulatory fees).
- Half-spread: \(c^{spr}=\tfrac12\frac{Ask-Bid}{Mid}\) (or estimated from daily data when quotes are
  unavailable — `equity-investments` §1).
- Market impact: \(c^{imp}=k\,\sigma_{daily}\sqrt{\frac{Q}{ADV}}\) (square-root model; \(k\) calibrated or
  stressed); temporary vs permanent components.
- Slippage/delay: price drift between \(t_d\) and \(t_e\).
- Borrow fees (time-varying, hard-to-borrow), short rebates; financing (leverage, margin interest);
  futures roll costs; FX conversion spreads; taxes where relevant.
- Participation limits: \(Q_t\le p_{max}\cdot ADV_t\); excess is unfilled or spread over days.

**Implementation shortfall** (simulated): paper return − net simulated return, decomposed.

**Python**
```python
def trade_cost(dollar_trade, price, half_spread, sigma_d, adv_dollars, k, fee_bps):
    part = np.abs(dollar_trade) / adv_dollars
    impact = k * sigma_d * np.sqrt(part)
    return np.abs(dollar_trade) * (half_spread + impact + fee_bps / 1e4)
```

**Stress.** Report results at 1×, 2× (mandatory) and break-even cost multiples.

---

## 9. Parameter Sensitivity

- **Grid / random search on training data** with every configuration logged (\(N_{trials}\)).
- **Sensitivity surfaces:** net Sharpe vs parameters; prefer configurations inside broad plateaus;
  isolated peaks indicate overfitting.
- **Perturbation tests:** ±10–25% parameter shifts; result should degrade gracefully.
- **Rebalance-timing luck:** stagger rebalance dates/offsets and report dispersion.
- **Neighbourhood selection:** choose the parameter whose neighbourhood median is best, not the
  single best point.
- **Universe and period perturbations:** random sub-universes, sub-periods, regimes.

**Python**
```python
def neighbourhood_score(grid_sharpe: pd.DataFrame, radius=1):
    from scipy.ndimage import median_filter
    return pd.DataFrame(median_filter(grid_sharpe.values, size=2 * radius + 1, mode="nearest"),
                        index=grid_sharpe.index, columns=grid_sharpe.columns)
```

---

## 10. Theoretical Model vs. Executable Trading Logic

| Layer | Idealized backtest | CQTI engine |
|---|---|---|
| Information | Full data | Point-in-time `as_of` views; availability timestamps |
| Execution | At signal price, unlimited size | Later execution time, spreads, impact, participation caps, partial fills |
| Risk | None | Risk engine decisions applied and logged; veto ⇒ NO TRADE |
| Universe | Today's constituents | Historical membership incl. delisted |
| Selection | Best result | All trials logged; deflated statistics; holdout evaluated once |
| Output | Equity curve | Full report per CLAUDE.md §13 + manifest |

---

## 11. Reporting Requirements

Status label; hypothesis and criteria; data and biases; timing convention; cost model and
stresses; IS, walk-forward OOS and holdout results (gross and net); metrics from
`quantitative-methods` §13; turnover and capacity; drawdowns; regime breakdown; NO TRADE share
and risk-engine RESIZE/VETO counts; \(N_{trials}\), deflated Sharpe/PBO; provenance manifest;
"simulated historical results, not a forecast or investment advice".

## 12. Validation and Reproducibility of the Engine Itself

- Unit tests: accounting identities (cash + positions = equity), corporate actions, delisting,
  costs on known trades, NO TRADE path, veto path.
- Known-answer strategies: buy-and-hold reproduces benchmark total return; zero-weight strategy
  returns cash minus nothing; random signals on `SYNTHETIC` random walks yield ≈ zero gross and
  negative net returns.
- Determinism: identical manifest ⇒ identical outputs (hash of results).
- Vectorized vs event-driven reconciliation.

## 13. Integration with Other CQTI Skills

Every strategy skill (`momentum-strategies`, `mean-reversion`, `statistical-arbitrage`,
`factor-investing`, `technical-analysis`) produces target weights evaluated here;
`portfolio-optimization` and `quantitative-risk-management` sit inside the loop;
`market-regime-analysis` and `volatility-modelling` supply ex-ante inputs; `execution-algorithms` covers schedules, shortfall and capacity;
`machine-learning-alpha` covers purged training and leak tests; `event-driven` covers announcement timing; `quantitative-methods`
and `ethics-professional-standards` govern inference and reporting.

## 14. Tool Availability (checked 2026-12-26)

Python: pandas, numpy, numba, scipy, statsmodels, vectorbt (prototyping), duckdb/pyarrow (data).
The CQTI engine exists; use it instead of writing a new one: `backtesting/engine.py` (daily simulation), `costs.py`,
`metrics.py`, `validation.py` (`evaluate`, `walk_forward`, `sensitivity_grid`, `lookahead_audit`), `comparison.py`,
`attribution.py`, `report.py`, `trial_log.py`. Run it with `python run_cqti.py backtest --strategy <name>` (names:
`run_cqti.py strategies`). The skeletons in §2 are teaching examples, not the engine. For a new idea, start with the
`research-test` skill. R 4.4.2 (165 packages; inventory in `docs/SETUP.md`), e.g. `boot`,
and Stata 18 (not located) for statistical cross-checks only.

## 15. Checklist

- [ ] Spec, parameters, costs and criteria pre-registered
- [ ] Point-in-time data; survivorship handled; look-ahead test passes
- [ ] Purged/embargoed CV or walk-forward; holdout untouched until final
- [ ] Costs, slippage, borrow, financing, participation limits; 2× stress
- [ ] Sensitivity surfaces and rebalance-timing dispersion reported
- [ ] \(N_{trials}\), deflated Sharpe/PBO reported; benchmarks incl. cash
- [ ] Risk-engine decisions and NO TRADE share reported
