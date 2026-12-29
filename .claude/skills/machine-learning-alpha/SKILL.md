---
name: machine-learning-alpha
description: CQTI skill for machine-learning models that forecast returns, direction, rankings or volatility. Use when asked to train, tune, compare or audit ridge, lasso, random forest, gradient boosting, neural networks or other learned signals, to design features and labels, or to judge whether an ML result is real. Enforces walk-forward training with purging, simple benchmarks, a count of every variant, and NO TRADE when a model does not beat the base rate after costs.
---

# Machine-Learning Alpha

CFA areas: Quantitative Methods (machine learning), Portfolio Management. Status: guidance.
Follow `research-test` for the order of work. This skill covers what is special about learned models.

## 1. What CQTI already found (read first)

- Forecasting engine fc-1.1: 18 models, nine markets, four horizons. **0 of 36 tests passed.** No model beat the base rate. The basic models act like about four independent opinions, so
  adding a similar model adds little (`research/forecasting/RESULTS.md`).
- Macro predictors: **0 of 96** for US stocks (`research/macro_predictors/RESULTS.md`).
- Volatility is different: a regression passed **12 of 14** tests (`research/alpha/RESULTS.md`). Learned models are more promising for risk than for direction.
- These configs are frozen. A new model needs a new version, a written plan and a reason why it should see something the 18 did not: **new data beats a new algorithm.**

Existing code: `models/forecasting.py` (walk-forward, log loss, calibration, overfitting probability), `models/calibration.py`, `python/cqti/research/stats.py`.

## 2. Set up the problem

- **Label:** return over h days, its sign, its rank in a group, or volatility. For stop-and-target trades use which barrier is hit first.
- **Overlap:** labels over h days share days. Divide the row count by about h to get the independent count. 2,500 days at one month is about 120 observations, not 2,500.
- **Features:** each needs a reason and the time it was known. Scale using training rows only.
- **Start simple:** past average, then ridge, then trees. Neural networks only with far more independent data than daily bars offer.

## 3. Walk forward with purging

At decision row t, a label from row i is known only when i + h <= t. Training on later rows leaks the future.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def ridge_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))

def walk_forward_ml(X, y, h, first, refit, make_model=ridge_model):
    """X: features known at row t. y: label over rows t+1..t+h. Trains only on labels already known.
    Returns forecast, the past average as rival, and the truth."""
    A, b = X.to_numpy(dtype=float), y.to_numpy(dtype=float)
    good = np.isfinite(A).all(axis=1)
    pred, base = np.full(len(b), np.nan), np.full(len(b), np.nan)
    for start in range(first, len(b), refit):
        known = np.arange(0, start - h + 1)
        rows = known[good[known] & np.isfinite(b[known])]
        if len(rows) < 50:
            continue
        model = make_model().fit(A[rows], b[rows])
        block = np.arange(start, min(start + refit, len(b)))
        block = block[good[block]]
        if len(block):
            pred[block], base[block] = model.predict(A[block]), b[rows].mean()
    return pd.DataFrame({"pred": pred, "base": base, "y": b}, index=X.index).dropna()

def oos_r2(w):
    """Above zero: better than always forecasting the past average."""
    return 1 - ((w.y - w.pred) ** 2).sum() / ((w.y - w.base) ** 2).sum()
```

Tune inside the training window only, with an inner walk-forward. Every setting tried goes in the count.

## 4. Judge it

1. **Against rivals:** past average and ridge. A tree that does not beat ridge out of sample is dropped.
2. **Uncertainty:** HAC or block bootstrap on the loss difference, never plain t-tests on overlapping rows.
3. **Money:** next-open fills, costs at 1x and 2x, deflated Sharpe with all variants, false discovery rate across tests.
4. **Calibration:** when it says 60%, does it happen 60% of the time?
5. **Leak tests:** shuffled labels must give no skill. Changed future data must not change past forecasts. An out-of-sample R² of several percent on daily returns is a bug until proven otherwise.

```python
def permutation_drop(model, X_test, y_test, n=20, seed=0):
    """Rise in squared error when one feature is shuffled in HELD-OUT data. Near or below zero: the feature did not help."""
    rng = np.random.default_rng(seed)
    y_test = np.asarray(y_test, dtype=float)
    err = lambda Z: float(np.mean((y_test - model.predict(Z)) ** 2))
    A, out = X_test.to_numpy(dtype=float), {}
    start = err(A)
    for j, name in enumerate(X_test.columns):
        rise = []
        for _ in range(n):
            Z = A.copy()
            Z[:, j] = rng.permutation(Z[:, j])
            rise.append(err(Z) - start)
        out[name] = float(np.mean(rise))
    return pd.Series(out).sort_values(ascending=False)
```

Related features share importance, so shuffle them as a group. Importance explains the model, not the market.

## 5. Traps

- Random k-fold on time series; scaling, feature selection or imputation on the full sample.
- Choosing the best of many seeds. Fix the seed list in advance and report the average.
- Universes chosen today (`research/survivorship/`).
- Language models scoring old news: they may already know what happened next. Only text dated after the model's training cutoff is a fair test.
- Accuracy compared with 50% when the market rose 55% to 65% of the time.

## Checklist

- [ ] Reason, label, features, rivals and variant count written before the run
- [ ] Purged walk-forward; leak tests pass; independent sample size stated
- [ ] Beats the past average and ridge, after double costs, with corrected p-values
- [ ] Seeds, versions and data snapshot recorded; failure recorded too
- [ ] Otherwise the output is WAIT or NO TRADE
