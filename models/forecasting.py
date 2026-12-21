"""Direction, distribution and regime forecasts with a purged walk-forward test.

Rules and pass marks: research/forecasting/PREREGISTRATION.md. Conventions: `m` is the log price (or
the yield in percent), a move is m[t+h] - m[t], and everything indexed by t uses data up to bar t.
Probabilities are for a rise over h bars. Trades fill at the open of t+1, never on bar t.
"""
from __future__ import annotations

import warnings
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cqti.research.features import rsi
from cqti.research.regime import filter_markov_switching, fit_markov_switching, volatility_regime
from cqti.research.stats import deflated_sharpe_ratio, hac_lags, hac_ols

SINGLE = {"momentum": ["mom"], "ma_trend": ["ma_dist", "ma_cross"], "breakout": ["channel"], "persistence": ["persist"],
          "zscore": ["z"], "bollinger": ["band"], "rsi": ["rsi"], "reversal": ["rev"], "markov": ["turbulent"]}
PRICE = ["mom", "ma_dist", "ma_cross", "channel", "persist", "z", "band", "rsi", "rev", "vol_ratio"]
MODELS = (*SINGLE, "logistic", "ridge", "boosting", "macro")
ENSEMBLES = ("ens_equal", "ens_performance", "ens_regime", "ens_calibrated", "ens_vol")
VOL_PARTS = ["momentum", "zscore", "logistic", "markov"]   # inputs of the volatility-adjusted ensemble
CANDIDATES = (*MODELS, *ENSEMBLES)
TRENDS = ("Strong uptrend", "Weak uptrend", "Range-bound", "Weak downtrend", "Strong downtrend")
EPS = 0.02                                          # no forecast is more certain than 2% or 98%


# ---- features and regimes ---------------------------------------------------------------------
def features(m: pd.Series, ppy: int, F: dict[str, Any]) -> pd.DataFrame:
    """Trailing price features in volatility units. `m` is a log price or a yield."""
    r, mo = m.diff(), ppy / 12
    sd = np.sqrt((r ** 2).ewm(alpha=1 - F["ewma_lambda"], min_periods=60).mean())
    slow = r.rolling(60).std(ddof=1)
    look, skip, per = round(F["mom"][0] * mo), round(F["mom"][1] * mo), round(F["persist"] * mo)
    fast_ma, slow_ma = (m.rolling(n).mean() for n in F["ma"])
    hi, lo = m.rolling(F["channel"]).max(), m.rolling(F["channel"]).min()
    z = (m - m.rolling(F["z"]).mean()) / m.rolling(F["z"]).std(ddof=1)
    k = np.sqrt(F["ma"][1])
    out = pd.DataFrame({
        "mom": (m.shift(skip) - m.shift(look)) / (slow * np.sqrt(look - skip)),
        "ma_dist": (m - slow_ma) / (slow * k), "ma_cross": (fast_ma - slow_ma) / (slow * k),
        "channel": 2 * (m - lo) / (hi - lo).where(hi > lo) - 1, "persist": (m - m.shift(per)) / (slow * np.sqrt(per)),
        "z": z, "band": (z > F["band"]).astype(float) - (z < -F["band"]).astype(float),
        "rsi": (rsi(m, F["rsi"]) - 50) / 20, "rev": (m - m.shift(F["reversal"])) / (slow * np.sqrt(F["reversal"])),
        "vol_ratio": np.log(sd / r.rolling(ppy).std(ddof=1))})
    return out.clip(-F["clip"], F["clip"]).where(out["mom"].notna() & out["vol_ratio"].notna())


def turbulence(m: pd.Series, before: pd.Timestamp) -> pd.Series:
    """Filtered probability of the high-variance state. Parameters come only from data before `before`."""
    r = 100 * m.diff().dropna()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = filter_markov_switching(r, fit_markov_switching(r, before - pd.Timedelta(days=1)))["p_regime1"]
    except Exception:                               # a failed fit stays missing; the model then returns the base rate
        return pd.Series(np.nan, index=m.index)
    return p.reindex(m.index)


def regimes(m: pd.Series, ppy: int, R: dict[str, Any]) -> pd.DataFrame:
    """Trend label from the 63-bar move in volatility units, and volatility against its trailing five years."""
    r = m.diff()
    s = (m - m.shift(R["bars"])) / (r.rolling(R["bars"]).std(ddof=1) * np.sqrt(R["bars"]))
    a, b = R["range"], R["strong"]
    lab = pd.Series(np.select([s > b, s > a, s >= -a, s >= -b], TRENDS[:4], TRENDS[4]), index=m.index, dtype=object)
    return pd.DataFrame({"trend": lab.where(s.notna()), "strength": s,
                         "vol": volatility_regime(r, R["vol_bars"], R["vol_years"] * ppy, ppy)})


# ---- walk-forward probabilities ----------------------------------------------------------------
def _fit_predict(name: str, X: pd.DataFrame, y: np.ndarray, z: np.ndarray, new: pd.DataFrame, M: dict[str, Any]) -> np.ndarray:
    """Fit on past rows only and return P(rise) for `new`."""
    cols = SINGLE.get(name) or (PRICE if name in ("logistic", "ridge") else
                                [c for c in X if c.startswith("m_")] if name == "macro" else [c for c in X if c != "turbulent"])
    A, B = X[cols], new[cols]
    cols = [c for c in cols if A[c].notna().sum() > len(A) / 2]
    base = np.full(len(new), y.mean())
    if not cols or y.min() == y.max():
        return base
    A, B = A[cols].to_numpy(float), B[cols].to_numpy(float)
    if name == "boosting":
        clf = HistGradientBoostingClassifier(**M["boosting"], early_stopping=False, random_state=M["seed"])
        return clf.fit(A, y).predict_proba(B)[:, 1]
    if name == "ridge":
        reg = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=M["ridge_alpha"])).fit(A, z)
        return st.norm.cdf(reg.predict(B) / np.std(z - reg.predict(A), ddof=1))
    reg = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=M["logit_c"], max_iter=500)).fit(A, y)
    p = reg.predict_proba(B)[:, 1]
    return np.where(np.isfinite(B).any(axis=1), p, base)


def walk_forward(m: pd.Series, X: pd.DataFrame, h: int, cfg: dict[str, Any], min_train: int) -> pd.DataFrame:
    """Out-of-sample probabilities of every model plus the base rate and the average past rise and fall.

    Blocks of `refit` bars. A block starting at bar a trains on bars t with t + h < a."""
    n, step = len(m), cfg["walk_forward"]["refit"]
    move = (m.shift(-h) - m).to_numpy()
    sd = np.sqrt((m.diff() ** 2).ewm(alpha=1 - cfg["features"]["ewma_lambda"], min_periods=60).mean() * h).to_numpy()
    good = X["mom"].notna().to_numpy()
    if not good.any():
        return pd.DataFrame()
    first, out = int(np.argmax(good)), []
    for a in range(first + min_train + h, n, step):
        tr = np.flatnonzero(good[:a - h] & np.isfinite(move[:a - h]))
        te = np.arange(a, min(a + step, n))
        if len(tr) < min_train * 0.9:
            continue
        y = (move[tr] > 0).astype(int)
        A, B = X.iloc[tr], X.iloc[te]
        real = np.expm1(move[tr]) if not cfg.get("_yield") else move[tr]
        d = {k: _fit_predict(k, A, y, move[tr] / sd[tr], B, cfg["models"]) for k in MODELS}
        out.append(pd.DataFrame(d | {"base": y.mean(), "rise": real[y == 1].mean(), "fall": -real[y == 0].mean()}, index=m.index[te]))
    if not out:
        return pd.DataFrame()
    P = pd.concat(out)
    P[list(MODELS)] = P[list(MODELS)].clip(EPS, 1 - EPS)
    P.loc[~pd.Series(good, index=m.index).reindex(P.index), list(MODELS)] = np.nan
    P["y"] = pd.Series(np.where(np.isfinite(move), (move > 0).astype(float), np.nan), index=m.index).reindex(P.index)
    return P


def log_loss(p: Any, y: Any) -> Any:
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ensembles(P: pd.DataFrame, trend: pd.Series, h: int, E: dict[str, Any], refit: int, vol_ratio: pd.Series) -> pd.DataFrame:
    """Five combinations. Weights at t use losses of forecasts whose outcome was known at t."""
    Z, y = P[list(MODELS)], P["y"]
    gain = -Z.apply(lambda p: log_loss(p, y)).sub(log_loss(P["base"], y), axis=0)           # > 0: better than the base rate
    known = gain.shift(h)
    n = known.notna().all(axis=1).cumsum()
    eq = Z.mean(axis=1)

    def mix(g: pd.DataFrame, enough: pd.Series) -> pd.Series:
        """Weights in proportion to positive past gains; base rate if no model gained; equal weight if too little history."""
        w = g.clip(lower=0)
        tot = w.sum(axis=1)
        p = (w * Z).sum(axis=1) / tot.where(tot > 0)
        return p.fillna(P["base"]).where(enough, eq)
    out = pd.DataFrame({"ens_equal": eq, "ens_performance": mix(known.fillna(0).cumsum(), n >= E["min_history"])})
    reg = trend.reindex(P.index)
    past_reg, g_reg, n_reg = reg.shift(h), pd.DataFrame(0.0, index=P.index, columns=Z.columns), pd.Series(0, index=P.index)
    for k in TRENDS:
        on, here = past_reg == k, reg == k
        c = known.where(on, 0.0).fillna(0).cumsum()
        g_reg[here], n_reg[here] = c[here], (on & known.notna().all(axis=1)).cumsum()[here]
    out["ens_regime"] = mix(g_reg, n_reg >= E["min_regime"])
    cal, x = eq.copy(), np.log(eq / (1 - eq))
    for a in range(0, len(P), refit):                                                        # recalibrate on matured forecasts
        past = slice(0, max(a - h, 0))
        xs, ys = x.iloc[past], y.iloc[past]
        ok = xs.notna() & ys.notna()
        if ok.sum() >= E["min_history"] and ys[ok].nunique() == 2:
            fit = LogisticRegression(C=1.0).fit(xs[ok].to_frame().to_numpy(), ys[ok])
            b = x.iloc[a:a + refit]
            v = b.notna()
            cal.iloc[a:a + refit] = np.where(v, fit.predict_proba(b.fillna(0).to_frame().to_numpy())[:, 1], np.nan)
    out["ens_calibrated"] = cal
    odds = lambda p: np.log(p / (1 - p))
    calm = np.exp(-vol_ratio.reindex(P.index)).clip(upper=1)                                 # `vol_ratio`: log of current over one-year volatility
    lo = odds(P["base"]) + calm * (Z[VOL_PARTS].apply(odds).mean(axis=1) - odds(P["base"]))
    out["ens_vol"] = (1 / (1 + np.exp(-lo))).where(Z[VOL_PARTS].notna().any(axis=1) & calm.notna(), P["base"])
    return out.clip(EPS, 1 - EPS).where(eq.notna())


# ---- scores -------------------------------------------------------------------------------------
def gain_test(p: pd.Series, base: pd.Series, y: pd.Series, h: int) -> dict[str, float]:
    """Mean log-loss gain over the base rate with a one-sided HAC p-value."""
    d = (log_loss(base, y) - log_loss(p, y)).dropna()
    if len(d) < 5 * h + 20 or d.std() < 1e-12:
        return {"gain": float(d.mean()) if len(d) else float("nan"), "t": float("nan"), "p": 1.0, "n": len(d)}
    res, _ = hac_ols(d.to_numpy(), np.ones(len(d)), max(h - 1, hac_lags(len(d))))
    return {"gain": float(d.mean()), "t": float(res.tvalues[0]), "p": float(st.norm.sf(res.tvalues[0])), "n": len(d)}


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 5) -> tuple[float, list[dict[str, float]]]:
    """Expected calibration error over equal-sized groups, and the groups."""
    g = [i for i in np.array_split(np.argsort(p, kind="stable"), bins) if len(i)]
    rows = [{"forecast": float(p[i].mean()), "observed": float(y[i].mean()), "n": len(i)} for i in g]
    return float(sum(r["n"] * abs(r["forecast"] - r["observed"]) for r in rows) / max(len(p), 1)), rows


def classify(p: pd.Series, base: pd.Series, y: pd.Series) -> dict[str, float]:
    """Direction scores at a 50% cut. Confusion counts treat a rise as the positive class."""
    d = pd.concat([p, base, y], axis=1).dropna().to_numpy()
    if not len(d):
        return {}
    q, b, o = d.T
    up = q > 0.5
    tp, fp, fn, tn = int((up & (o == 1)).sum()), int((up & (o == 0)).sum()), int((~up & (o == 1)).sum()), int((~up & (o == 0)).sum())
    brier, bb = float(((q - o) ** 2).mean()), float(((b - o) ** 2).mean())
    return {"accuracy": (tp + tn) / len(d), "always_up": float(o.mean()), "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "brier": brier,
            "brier_base": bb, "brier_skill": 1 - brier / bb, "log_loss": float(log_loss(q, o).mean()),
            "log_loss_base": float(log_loss(b, o).mean()), "calibration_error": calibration(q, o)[0], "n": len(d)}


def rule_returns(P: pd.DataFrame, p: pd.Series, open_: pd.Series, h: int, side: int, cost: float, mult: float, borrow: float,
                 ppy: int) -> pd.Series:
    """Net return of the trading rule per bar, from the open of t+1 to the open of t+2.

    `cost` is one side as a fraction. Every signal is held h bars, so the position is the average of the last h signals."""
    ev = p * P["rise"] - (1 - p) * P["fall"]
    hurdle = 2 * cost * mult * P.attrs.get("per_return", 1.0)              # in the units of the move (percent yield for bonds)
    sig = pd.Series(np.where(ev > hurdle, 1.0, np.where(ev < -hurdle, -1.0, 0.0)), index=P.index).where(p.notna(), 0.0) * side
    pos = sig.rolling(h, min_periods=1).mean()
    o = open_.reindex(P.index)
    step = (o.shift(-2) / o.shift(-1) - 1)
    trade = (pos - pos.shift(1, fill_value=0.0)).abs()
    return (pos * step - trade * cost * mult - pos.clip(upper=0).abs() * borrow / ppy).where(step.notna()).dropna()


def money(r: pd.Series, ppy: int) -> dict[str, float]:
    """Simple performance figures of a net return series."""
    sd, dn = r.std(ddof=1), np.sqrt((r.clip(upper=0) ** 2).mean())
    nav = (1 + r).cumprod()
    loss = -r[r < 0].sum()
    ok = len(r) > 60 and sd > 0
    return {"sharpe": float(r.mean() / sd * np.sqrt(ppy)) if ok else float("nan"), "sr": float(r.mean() / sd) if ok else float("nan"),
            "sortino": float(r.mean() / dn * np.sqrt(ppy)) if ok and dn > 0 else float("nan"),
            "max_drawdown": float((nav / nav.cummax().clip(lower=1) - 1).min()) if len(r) else float("nan"),
            "profit_factor": float(r[r > 0].sum() / loss) if loss > 0 else float("nan"),
            "expected_value": float(r.mean()) if len(r) else float("nan"), "in_market": float((r != 0).mean()) if len(r) else float("nan")}


def overfitting_probability(R: pd.DataFrame, blocks: int) -> float:
    """CSCV (Bailey et al.): how often the best rule in one half of history ranks below the median in the other half."""
    R = R.dropna()
    if len(R) < blocks * 20 or R.shape[1] < 3:
        return float("nan")
    parts = np.array_split(R.to_numpy(), blocks)
    s, s2, n = (np.array([f(x) for x in parts]) for f in (lambda x: x.sum(0), lambda x: (x ** 2).sum(0), len))
    bad, total = 0, 0

    def sharpe(i: list[int]) -> np.ndarray:
        k = n[i].sum()
        mu = s[i].sum(0) / k
        return mu / np.sqrt(np.maximum(s2[i].sum(0) / k - mu ** 2, 1e-18))
    for c in combinations(range(blocks), blocks // 2):
        rest = [i for i in range(blocks) if i not in c]
        best = int(np.argmax(sharpe(list(c))))
        o = sharpe(rest)
        bad += (st.rankdata(o)[best] / (len(o) + 1)) <= 0.5
        total += 1
    return bad / total


def cost_per_side(cls: str, costs: dict[str, Any]) -> float:
    return sum(costs[k][cls] for k in ("commission_bps", "half_spread_bps", "slippage_bps")) / 1e4


def study_horizon(m: pd.Series, X: pd.DataFrame, reg: pd.DataFrame, open_: pd.Series, h: int, meta: dict[str, Any], cfg: dict[str, Any],
                  costs: dict[str, Any], ppy: int, hist: pd.Series) -> dict[str, Any]:
    """Every candidate for one market and horizon, the selection on validation data and its one test."""
    W, S = cfg["walk_forward"], cfg["support"]
    yld = meta.get("unit") == "yield"
    mt = W["min_train"].get(meta["class"], W["min_train"]["default"])
    P = walk_forward(m, X, h, cfg | {"_yield": yld}, mt)
    if not len(P):
        return {"grade": "Too little data", "selected": None, "rows": [], "horizon": h}
    P = pd.concat([P, ensembles(P, reg["trend"], h, cfg["ensemble"], W["refit"], X["vol_ratio"])], axis=1)
    P["history"] = hist.reindex(P.index).clip(EPS, 1 - EPS)
    P.attrs["per_return"] = 100 / meta["duration"] if yld else 1.0
    cut = pd.Timestamp(W["test_start"], tz="UTC")
    pos = P.index.searchsorted(cut)
    val, test = P.iloc[:max(pos - h, 0)], P.iloc[pos:]
    c, rows, net = cost_per_side(meta["class"], costs), [], {}
    o = open_.reindex(P.index)
    hold = (o.shift(-2) / o.shift(-1) - 1).dropna()
    for k in (*CANDIDATES, "history"):
        r1, r2 = (rule_returns(P, P[k], open_, h, meta["side"], c, x, costs["short_borrow_bps_annual"] / 1e4, ppy)
                  for x in (1.0, S["cost_multiplier"]))
        net[k] = r2
        rows.append({"model": k, "horizon": h, "validation": classify(val[k], val["base"], val["y"]) | gain_test(val[k], val["base"], val["y"], h),
                     "test": classify(test[k], test["base"], test["y"]) | gain_test(test[k], test["base"], test["y"], h),
                     "money": money(r1.loc[cut:], ppy), "money2x": money(r2.loc[cut:], ppy)})
    R = pd.DataFrame({k: net[k] for k in CANDIDATES})
    n_val = int(val["y"].notna().sum())
    cand = [r for r in rows if r["model"] in CANDIDATES and np.isfinite(r["validation"].get("log_loss", np.nan))]
    sel = min(cand, key=lambda r: r["validation"]["log_loss"])["model"] if cand and n_val >= W["min_validation"] else None
    err = {f"{a}|{k}": (log_loss(test["base"], test["y"]) - log_loss(test[a], test["y"]))[reg[c_].reindex(test.index) == k]
           for a in CANDIDATES for c_, ks in (("trend", TRENDS), ("vol", ("high", "low"))) for k in ks}
    return {"horizon": h, "selected": sel, "rows": rows, "n_validation": n_val, "pbo": overfitting_probability(R, cfg["pbo_blocks"]),
            "hold2x": money(hold.loc[cut:], ppy), "net": R.loc[cut:], "regime_gain": err, "base_now": float(P["base"].iloc[-1]),
            "now": {k: float(P[k].iloc[-1]) for k in (*CANDIDATES, "history")}, "rise": float(P["rise"].iloc[-1]), "fall": float(P["fall"].iloc[-1]),
            "test_pairs": test[[*CANDIDATES, "history", "base", "y"]]}


def grade(studies: dict[str, list[dict[str, Any]]], S: dict[str, Any], bh) -> None:
    """Adds `grade`, `checks` and `dsr` to each market and horizon. One test per selected model."""
    fam = [(a, s) for a, v in studies.items() for s in v if s["selected"]]
    row = lambda s: next(r for r in s["rows"] if r["model"] == s["selected"])
    ok = bh([row(s)["test"]["p"] for _, s in fam], S["fdr_q"]) if fam else []
    for v in studies.values():
        for s in v:
            s.setdefault("grade", "Too little data")
            s["checks"], s["dsr"] = {}, float("nan")
    for (a, s), good in zip(fam, ok):
        r, every = row(s), [x["money2x"]["sr"] for z in studies[a] for x in z["rows"] if x["model"] in CANDIDATES]
        every = np.array([x for x in every if np.isfinite(x)])
        net = s["net"][s["selected"]].dropna()
        if len(every) > 1 and net.std() > 0:
            s["dsr"] = float(deflated_sharpe_ratio(net, len(every), float(np.var(every, ddof=1))))
        s["checks"] = {
            "beats the base rate before and after 2021": r["validation"]["gain"] > 0 and r["test"]["gain"] > 0,
            "survives the correction for all tests": bool(good),
            "beats holding after double costs": r["money2x"]["sharpe"] > max(s["hold2x"]["sharpe"], 0),
            "deflated Sharpe ratio high enough": s["dsr"] >= S["min_dsr"],
            "low overfitting probability": s["pbo"] < S["max_pbo"],
            "calibrated": r["test"]["calibration_error"] <= S["max_calibration_error"]}
        s["grade"] = ("Supported" if all(s["checks"].values()) else
                      "Weak" if s["checks"]["beats the base rate before and after 2021"] and r["test"]["p"] < S["weak_p"] else "No evidence")


# ---- distribution --------------------------------------------------------------------------------
def scaled_moves(m: pd.Series, h: int, lam: float) -> tuple[pd.Series, pd.Series]:
    """(volatility of an h-bar move known at t, z of the move from t to t+h indexed by t)."""
    sd = np.sqrt((m.diff() ** 2).ewm(alpha=1 - lam, min_periods=60).mean() * h)
    return sd, (m.shift(-h) - m) / sd


def replay(m: pd.Series, h: int, D: dict[str, Any], lam: float) -> pd.DataFrame:
    """What the fan would have said at every past bar: quantiles of matured moves in volatility units, and P(rise)."""
    sd, z = scaled_moves(m, h, lam)
    roll = z.shift(h).rolling(D["window"], min_periods=D["min_window"])
    q = {"mid": roll.quantile(0.5)}
    for lv in D["levels"]:
        q[f"lo{lv:g}"], q[f"hi{lv:g}"] = roll.quantile((1 - lv) / 2), roll.quantile((1 + lv) / 2)
    up = (z > 0).astype(float).where(z.notna())
    return pd.DataFrame(q).assign(z=z, sd=sd, p_up=up.shift(h).rolling(D["window"], min_periods=D["min_window"]).mean())


def replay_scores(R: pd.DataFrame, D: dict[str, Any], cut: pd.Timestamp) -> dict[str, Any]:
    """Test-period coverage of each interval, and the central forecast against 'no change'."""
    d = R.loc[cut:].dropna()
    if len(d) < 250:
        return {"n": len(d), "coverage": {}, "publish": []}
    cov = {f"{lv:g}": float(((d["z"] >= d[f"lo{lv:g}"]) & (d["z"] <= d[f"hi{lv:g}"])).mean()) for lv in D["levels"]}
    ok = [k for k, v in cov.items() if (g := next(x for a, x in D["gate"].items() if float(a) == float(k)))[0] <= v <= g[1]]
    err, flat = ((d["z"] - d["mid"]) * d["sd"]).abs().mean(), (d["z"] * d["sd"]).abs().mean()
    return {"n": len(d), "coverage": cov, "publish": ok, "mae": float(err), "mae_no_change": float(flat), "mae_ratio": float(err / flat)}


def tilt(z: np.ndarray, p: float) -> np.ndarray:
    """Weights that give past moves a rise probability of p and leave the shape of rises and falls unchanged."""
    up = z > 0
    a = up.mean()
    if not 0 < a < 1:
        return np.full(len(z), 1 / len(z))
    w = np.where(up, p / a, (1 - p) / (1 - a))
    return w / w.sum()


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: Any) -> np.ndarray:
    i = np.argsort(x)
    c = np.cumsum(w[i]) - w[i] / 2
    return np.interp(q, c, x[i])


def fan(m: pd.Series, steps: list[int], D: dict[str, Any], lam: float, p: dict[int, float] | None = None) -> dict[int, dict[str, Any]]:
    """Current distribution for each step. Values are in units of m (log price or yield). `p`: supported probabilities only."""
    out, last = {}, float(m.iloc[-1])
    for h in steps:
        sd, z = scaled_moves(m, h, lam)
        known = z.dropna().to_numpy()[-D["window"]:]
        if len(known) < D["min_window"]:
            return {}
        w = tilt(known, p[h]) if p and h in p else np.full(len(known), 1 / len(known))
        s = float(sd.iloc[-1])
        qs = sorted({0.5, 0.05, 0.1, 0.9, *[x for lv in D["levels"] for x in ((1 - lv) / 2, (1 + lv) / 2)]})
        out[h] = {"sd": s, "q": {round(a, 4): last + float(v) * s for a, v in zip(qs, weighted_quantile(known, w, qs))},
                  "p_up": float(w[known > 0].sum()), "p_down": float(w[known < 0].sum()),
                  "direction": {"up": float(w[known > D["neutral_band"]].sum()), "flat": float(w[np.abs(known) <= D["neutral_band"]].sum()),
                                "down": float(w[known < -D["neutral_band"]].sum())},
                  "mean_move": float((w * np.expm1(known * s)).sum()), "mean_level_change": float((w * known).sum() * s)}
    return out


def touches(m: pd.Series, h: int, up: float, down: float, D: dict[str, Any], lam: float) -> dict[str, float]:
    """Share of past h-bar paths (closes, in volatility units) that reached +up or -down, and which came first."""
    sd, _ = scaled_moves(m, 1, lam)
    x, s = m.to_numpy(), sd.to_numpy()
    n = len(x)
    t = np.arange(max(n - h - D["window"], 60), n - h)
    if len(t) < D["min_window"] - 60:
        return {}
    path = (x[t[:, None] + np.arange(1, h + 1)] - x[t, None]) / (s[t, None] * np.sqrt(h))
    a, b = path >= up, path <= -down
    ta, tb = np.where(a.any(1), a.argmax(1), h), np.where(b.any(1), b.argmax(1), h)
    return {"p_up": float(a.any(1).mean()), "p_down": float(b.any(1).mean()), "up_first": float((ta < tb).mean()),
            "down_first": float((tb < ta).mean()), "rest": float(path[(ta == h) & (tb == h), -1].mean()) if ((ta == h) & (tb == h)).any() else 0.0}


def touch_replay(m: pd.Series, h: int, D: dict[str, Any], lam: float, cut: pd.Timestamp) -> dict[str, float]:
    """Forecast and observed frequency of touching one horizon-sigma, since `cut`."""
    sd, _ = scaled_moves(m, h, lam)
    up = ((m.rolling(h).max().shift(-h) - m) / sd >= 1).astype(float).where(m.shift(-h).notna() & sd.notna())
    dn = ((m.rolling(h).min().shift(-h) - m) / sd <= -1).astype(float).where(m.shift(-h).notna() & sd.notna())
    f = [x.shift(h).rolling(D["window"], min_periods=D["min_window"]).mean() for x in (up, dn)]
    d = pd.concat([*f, up, dn], axis=1).loc[cut:].dropna()
    v = d.mean().tolist() if len(d) else [float("nan")] * 4
    return dict(zip(("up_forecast", "down_forecast", "up_observed", "down_observed"), map(float, v)))


def direction_replay(m: pd.Series, h: int, D: dict[str, Any], lam: float, cut: pd.Timestamp) -> dict[str, Any]:
    """Forecast and observed shares of rise, flat and fall since `cut`, with the three-way Brier score against constant thirds."""
    _, z = scaled_moves(m, h, lam)
    b = D["neutral_band"]
    Y = pd.DataFrame({"up": z > b, "flat": z.abs() <= b, "down": z < -b}).astype(float).where(z.notna())
    P = Y.shift(h).rolling(D["window"], min_periods=D["min_window"]).mean()
    ok = (P.notna().all(axis=1) & Y.notna().all(axis=1)).loc[cut:]
    p, y = P.loc[cut:][ok], Y.loc[cut:][ok]
    if len(p) < 250:
        return {"n": len(p)}
    return {"n": len(p), "forecast": p.mean().to_dict(), "observed": y.mean().to_dict(), "brier": float(((p - y) ** 2).sum(axis=1).mean()),
            "brier_even": float(((1 / 3 - y) ** 2).sum(axis=1).mean())}


def barriers(m: pd.Series, h: int, target: float, stop: float, D: dict[str, Any], lam: float, cut: pd.Timestamp) -> dict[str, Any]:
    """Chance that closes reach +target before -stop within h bars (log distances today), and the record of that method since `cut`.

    Distances are put in volatility units, so past paths are compared at today's volatility."""
    sd, _ = scaled_moves(m, 1, lam)
    s = float(sd.iloc[-1])
    x, v, n = m.to_numpy(), sd.to_numpy(), len(m)
    t = np.arange(n - h)
    path = (x[t[:, None] + np.arange(1, h + 1)] - x[t, None]) / v[t, None]
    up, dn = path >= target / s, path <= -stop / s
    a, b = np.where(up.any(1), up.argmax(1), h), np.where(dn.any(1), dn.argmax(1), h)
    hit = pd.DataFrame({"target_first": a < b, "stop_first": b < a}, index=m.index[:n - h]).astype(float).where(np.repeat(np.isfinite(v[t])[:, None], 2, axis=1))
    now = hit.iloc[-D["window"]:]
    if now["target_first"].notna().sum() < D["min_window"]:
        return {}
    past = hit.shift(h).rolling(D["window"], min_periods=D["min_window"]).mean().loc[cut:]
    both = past.join(hit, rsuffix="_seen").dropna()
    out = {k: float(now[k].mean()) for k in hit}
    rest = (a == h) & (b == h)
    tail = path[-D["window"]:, -1][rest[-D["window"]:]]
    return out | {"neither": 1 - sum(out.values()), "rest_move": float(np.nanmean(tail) * s) if len(tail) else 0.0, "n": len(both),
                  "forecast": {k: float(both[k].mean()) for k in hit} if len(both) else {}, "observed": {k: float(both[f"{k}_seen"].mean()) for k in hit} if len(both) else {}}
