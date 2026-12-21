"""Signals, their out-of-sample tests, volatility, regimes and risk for the insights dashboard.

Rules, parameters and grades are fixed in `config/insights.yaml` and
`research/signal_insights/PREREGISTRATION.md`. Conventions: a state at bar t uses closes up to t and
can be traded from the open of t+1. Returns are simple unless named log. Volatility is annualized
with 252 (exchange) or 365 (crypto) bars and is ex ante: the value at t uses returns before t.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats as st

from .features import donchian_position, momentum, zscore
from .regime import filter_markov_switching, fit_markov_switching, trailing_percentile, volatility_regime
from .stats import benjamini_hochberg, hac_lags, hac_ols

SIGNALS = ("trend", "momentum", "breakout", "relative", "stretch")


# ---- states -----------------------------------------------------------------------------------
def trend_state(c: pd.Series, fast: int, slow: int) -> pd.Series:
    ma, fa = c.rolling(slow).mean(), c.rolling(fast).mean()
    up, dn = (c > ma) & (fa > ma), (c < ma) & (fa < ma)
    return (up.astype(float) - dn.astype(float)).where(ma.notna())


def momentum_t(c: pd.Series, p: dict[str, Any], ppy: int) -> pd.Series:
    """12-1 month return divided by its volatility over the same horizon."""
    m = ppy / 12
    look, skip = round(p["months"] * m), round(p["skip_months"] * m)
    sd = c.pct_change(fill_method=None).rolling(p["vol_bars"]).std(ddof=1) * np.sqrt(look - skip)
    return momentum(c, look, skip) / sd


def breakout_state(c: pd.Series, entry: int, exit_: int) -> pd.Series:
    pos = donchian_position(c, entry).to_numpy()
    lo = c.shift(1).rolling(exit_).min().to_numpy()
    hi = c.shift(1).rolling(exit_).max().to_numpy()
    x, out, cur = c.to_numpy(), np.full(len(c), np.nan), 0.0
    for t in range(len(x)):
        if np.isnan(pos[t]):
            continue
        if (cur > 0 and x[t] < lo[t]) or (cur < 0 and x[t] > hi[t]):
            cur = 0.0
        if pos[t] > 1:
            cur = 1.0
        elif pos[t] < -1:
            cur = -1.0
        out[t] = cur
    return pd.Series(out, index=c.index)


def stretch_state(z: pd.Series, calm_before: pd.Series, p: dict[str, Any]) -> pd.Series:
    """Fade moves beyond `entry_z`; leave near the mean or after `max_hold` bars."""
    zz, ok = z.to_numpy(), calm_before.to_numpy(dtype=bool)
    out, cur, age = np.full(len(zz), np.nan), 0.0, 0
    for t, v in enumerate(zz):
        if np.isnan(v):
            cur = 0.0
            continue
        if cur:
            age += 1
            if abs(v) < p["exit_z"] or age >= p["max_hold"]:
                cur = 0.0
        elif ok[t] and abs(v) >= p["entry_z"]:
            cur, age = -float(np.sign(v)), 0
        out[t] = cur
    return pd.Series(out, index=z.index)


def relative_states(scores: dict[str, pd.Series], crypto: set[str], p: dict[str, Any]) -> dict[str, pd.Series]:
    """Top / bottom third by score. A crypto bar ends hours after the US close of the same date, so
    exchange dates use the previous crypto bar."""
    cal = next(s.index for k, s in scores.items() if k not in crypto)
    g = pd.DataFrame({k: (s.shift(1) if k in crypto else s).reindex(
        s.index.union(cal)).ffill(limit=5).reindex(cal) for k, s in scores.items()})
    r, n = g.rank(axis=1), g.notna().sum(axis=1)
    k = np.floor(n * p["top"] + 1e-9).clip(lower=1)
    state = r.gt(n - k, axis=0).astype(float) - r.le(k, axis=0).astype(float)
    state = state.where(g.notna() & (n >= p["min_names"]).to_numpy()[:, None])
    return {k_: state[k_].reindex(scores[k_].index.union(cal)).ffill(limit=5).reindex(scores[k_].index) for k_ in scores}


def all_states(closes: dict[str, pd.Series], crypto: set[str], cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    S, out, score = cfg["signals"], {}, {}
    for k, c in closes.items():
        ppy = 365 if k in crypto else 252
        mt = momentum_t(c, S["momentum"], ppy)
        score[k] = mt
        q = S["stretch"]
        reg = volatility_regime(c.pct_change(fill_method=None), q["window"], ppy, ppy).shift(1)
        out[k] = pd.DataFrame({
            "trend": trend_state(c, S["trend"]["fast"], S["trend"]["slow"]),
            "momentum": np.sign(mt).where(mt.abs() > S["momentum"]["min_t"], 0.0).where(mt.notna()),
            "breakout": breakout_state(c, S["breakout"]["entry"], S["breakout"]["exit"]),
            "stretch": stretch_state(zscore(c, q["window"]), reg.notna() & (reg != "high"), q)})
    rel = relative_states(score, crypto, S["relative"])
    return {k: d.assign(relative=rel[k])[list(SIGNALS)] for k, d in out.items()}


# ---- tests ------------------------------------------------------------------------------------
def outcome(o: pd.Series, c: pd.Series, h: int) -> pd.Series:
    """Label only: next open to the close h bars after the signal."""
    return c.shift(-h) / o.shift(-1) - 1.0


def episodes(state: pd.Series) -> int:
    s = state.fillna(0.0)
    return int(((s != 0) & (s != s.shift(1, fill_value=0.0))).sum())


def slope_test(y: pd.Series, x: pd.Series, h: int) -> dict[str, float]:
    d = pd.concat([y, x], axis=1).dropna()
    bad = {"slope": float("nan"), "t": float("nan"), "p": float("nan"), "n": len(d)}
    if len(d) < 5 * h or d.iloc[:, 1].nunique() < 2:
        return bad
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1].to_numpy()])
    res, _ = hac_ols(d.iloc[:, 0].to_numpy(), X, max(h - 1, hac_lags(len(d))))
    return {"slope": float(res.params[1]), "t": float(res.tvalues[1]),
            "p": float(st.norm.sf(res.tvalues[1])), "n": len(d)}


def split(y: pd.Series, x: pd.Series, h: int, oos: pd.Timestamp) -> dict[str, Any]:
    """Development labels must end before the test period starts."""
    pos = x.index.searchsorted(oos)
    dev, test = slice(0, max(pos - h, 0)), slice(pos, None)
    return {"dev": slope_test(y.iloc[dev], x.iloc[dev], h), "test": slope_test(y.iloc[test], x.iloc[test], h),
            "episodes": episodes(x.iloc[test])}


def after_state(y: pd.Series, x: pd.Series, oos: pd.Timestamp) -> dict[str, float]:
    """Average outcome in the test period after the latest state, and over all days."""
    s = x.iloc[-1]
    d = pd.concat([y, x], axis=1).loc[oos:].dropna()
    z = d[d.iloc[:, 1] == s].iloc[:, 0]
    return {"state": float(s), "mean": float(z.mean()) if len(z) else float("nan"),
            "hit": float((z > 0).mean()) if len(z) else float("nan"), "days": len(z),
            "all_mean": float(d.iloc[:, 0].mean()), "all_hit": float((d.iloc[:, 0] > 0).mean())}


def grade(rows: list[dict[str, Any]], T: dict[str, Any]) -> None:
    """Adds `bh` and `grade` in place. Rows with too few cases still count as tests (p = 1)."""
    p = [r["test"]["p"] if np.isfinite(r["test"]["p"]) else 1.0 for r in rows]
    for r, ok, pv in zip(rows, benjamini_hochberg(p, T["fdr_q"]), p):
        r["bh"] = bool(ok)
        both = r["dev"]["slope"] > 0 and r["test"]["slope"] > 0
        better = r.get("sharpe2x", float("nan")) > r.get("hold_sharpe", float("nan"))
        if r["episodes"] < T["min_episodes"]:
            r["grade"] = "Too few cases"
        elif both and ok and better:
            r["grade"] = "Supported"
        elif both and pv < T["weak_p"]:
            r["grade"] = "Weak"
        else:
            r["grade"] = "No evidence"


def pooled(states: dict[str, pd.DataFrame], closes: dict[str, pd.Series], opens: dict[str, pd.Series], sig: str,
           horizon: dict[str, int], oos: pd.Timestamp) -> dict[str, Any]:
    """One test per signal: outcomes scaled by each asset's trailing volatility and compared with the
    asset's own average, then averaged across assets by date, so related assets do not count twice."""
    parts = {"dev": [], "test": []}
    for k, d in states.items():
        c, h = closes[k], horizon[k]
        vol = c.pct_change(fill_method=None).rolling(60).std(ddof=1) * np.sqrt(h)
        y, x = outcome(opens[k], c, h) / vol, d[sig]
        pos = x.index.searchsorted(oos)
        for name, sl in (("dev", slice(0, max(pos - h, 0))), ("test", slice(pos, None))):
            a, b = y.iloc[sl], x.iloc[sl]
            m = a.notna() & b.notna()
            parts[name].append(((a[m] - a[m].mean()) * (b[m] - b[m].mean())).rename(k))
    out, h = {}, max(horizon.values())
    for name, v in parts.items():
        m = pd.concat(v, axis=1, sort=True)
        m = m[m.index.day_of_week < 5].mean(axis=1).dropna()       # weekends hold crypto only
        res, _ = hac_ols(m.to_numpy(), np.ones(len(m)), max(h - 1, hac_lags(len(m))))
        out[name] = {"slope": float(res.params[0]), "t": float(res.tvalues[0]),
                     "p": float(st.norm.sf(res.tvalues[0])), "n": len(m)}
    return out


# ---- volatility -------------------------------------------------------------------------------
def _recursion(e2: np.ndarray, w: float, a: float, b: float, v0: float) -> np.ndarray:
    """v_t = w + a e2_{t-1} + b v_{t-1}, v_0 given. One extra value: the forecast after the last bar."""
    v, _ = signal.lfilter([1.0], [1.0, -b], w + a * e2, zi=[b * v0])
    return np.concatenate([[v0], v])


def garch_fit(r: np.ndarray) -> tuple[float, float, float] | None:
    """Normal quasi-ML GARCH(1,1) on returns in percent. None when the fit is unusable."""
    e2 = (r - r.mean()) ** 2
    s2 = e2.mean()

    def nll(q: np.ndarray) -> float:
        a, b = q
        if a < 0 or b < 0 or a + b >= 0.9999:
            return 1e12
        v = _recursion(e2, s2 * (1 - a - b), a, b, s2)[:-1]      # variance targeting
        return 0.5 * float(np.sum(np.log(v) + e2 / v))
    res = optimize.minimize(nll, (0.07, 0.90), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6})
    a, b = res.x
    return (float(s2 * (1 - a - b)), float(a), float(b)) if res.success and a > 1e-4 and b > 0 else None


def volatility_models(c: pd.Series, cfg: dict[str, Any], ppy: int, oos: pd.Timestamp) -> dict[str, Any]:
    """Ex-ante daily volatility (percent) from three models. The model with the lowest QLIKE loss before
    `oos` is used; the loss after `oos` is reported."""
    V = cfg["volatility"]
    r = 100 * np.log(c).diff().dropna()
    x, n0, lam = r.to_numpy(), V["burn_in"], V["ewma_lambda"]
    idx = r.index.append(pd.DatetimeIndex([r.index[-1] + pd.Timedelta(days=1)]))
    v0 = x[:n0].var(ddof=1)
    var = {"EWMA": _recursion(x ** 2, 0.0, 1 - lam, lam, v0),
           "21-day average": np.concatenate([[np.nan], pd.Series(x ** 2).rolling(V["rolling"]).mean().to_numpy()])}
    dev = x[: r.index.searchsorted(oos)]
    g = garch_fit(dev) if len(dev) > 2 * n0 else None
    if g:
        var["GARCH"] = _recursion((x - dev.mean()) ** 2, *g, v0)
    var = {k: pd.Series(v, index=idx) for k, v in var.items()}
    loss = {k: (np.log(v.iloc[:-1]) + x ** 2 / v.iloc[:-1]).iloc[n0:] for k, v in var.items()}
    before = {k: float(v.loc[:oos - pd.Timedelta(days=1)].mean()) for k, v in loss.items()}
    best = min(before, key=before.get)
    dm, _ = hac_ols((loss["21-day average"] - loss[best]).loc[oos:].to_numpy(), np.ones(len(loss[best].loc[oos:])))
    sd = np.sqrt(var[best]).iloc[n0:]
    u = (x ** 2)[-len(r.loc[oos:]):] / var[best].iloc[:-1].loc[oos:]
    return {"model": best, "daily": sd, "annual": sd * np.sqrt(ppy) / 100, "returns": r, "garch": g,
            "loss_test": {k: float(v.loc[oos:].mean()) for k, v in loss.items()}, "dm_t": float(dm.tvalues[0]),
            "bias": float(np.sqrt(u.mean()))}


# ---- value at risk ----------------------------------------------------------------------------
def coverage_tests(hit: np.ndarray, p: float) -> dict[str, float]:
    """Kupiec (right number of breaches) and Christoffersen (breaches not clustered)."""
    def ll(n0: float, n1: float, q: float) -> float:
        return (n0 * np.log(1 - q) if n0 else 0.0) + (n1 * np.log(q) if n1 else 0.0)
    h = np.asarray(hit, dtype=int)
    n, x = len(h), int(h.sum())
    uc = -2 * (ll(n - x, x, p) - ll(n - x, x, x / n))
    a, b = h[:-1], h[1:]
    n00, n01, n10, n11 = [int(((a == i) & (b == j)).sum()) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    q0, q1, q = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1), (n01 + n11) / max(len(b), 1)
    ind = -2 * (ll(n00 + n10, n01 + n11, q) - ll(n00, n01, q0) - ll(n10, n11, q1))
    return {"breaches": x, "n": n, "rate": x / n, "kupiec_p": float(st.chi2.sf(uc, 1)),
            "independence_p": float(st.chi2.sf(max(ind, 0.0), 1))}


def acceptable_breaches(n: int, p: float, alpha: float = 0.05) -> tuple[int, int]:
    """Lowest and highest breach counts in `n` days that the Kupiec test accepts at `alpha`, when `p` of days should breach."""
    x = np.arange(1, n)
    uc = 2 * ((n - x) * np.log((1 - x / n) / (1 - p)) + x * np.log(x / n / p))
    ok = x[uc <= st.chi2.ppf(1 - alpha, 1)]
    return int(ok.min()), int(ok.max())


def filtered_var(vol: dict[str, Any], cfg: dict[str, Any], oos: pd.Timestamp) -> dict[str, Any]:
    """One-day VaR and ES by filtered historical simulation: past shocks in volatility units times the
    current volatility forecast. Losses are positive simple returns."""
    q, sd, r = cfg["var"], vol["daily"], vol["returns"]
    z = (r / sd).dropna()
    cut = z.rolling(q["window"], min_periods=q["min_window"]).quantile(1 - q["var_level"]).shift(1)
    v = (cut * sd).dropna()
    hit = (r.reindex(v.index) < v).loc[oos:]
    w = z.iloc[-q["window"]:].to_numpy()
    now = float(sd.iloc[-1])
    tail = w[w <= np.quantile(w, 1 - q["es_level"])]
    loss = lambda a: float(1 - np.exp(a * now / 100))
    return {"var": loss(np.quantile(w, 1 - q["var_level"])), "es": loss(tail.mean()),
            "test": coverage_tests(hit.iloc[:-1].to_numpy() if hit.index[-1] not in r.index else hit.to_numpy(),
                                   1 - q["var_level"])}


# ---- regimes ----------------------------------------------------------------------------------
def rule_regime(c: pd.Series, p: dict[str, Any]) -> pd.Series:
    ma, dd = c.rolling(p["ma"]).mean(), c / c.cummax() - 1
    lr = np.log(c).diff()
    ts = np.log(c / c.shift(p["ts_bars"])) / (lr.rolling(p["ts_bars"]).std(ddof=1) * np.sqrt(p["ts_bars"]))
    lab = pd.Series("Transition", index=c.index)
    lab[(c > ma) & (dd > -p["bull_dd"]) & (ts > p["ts_c"])] = "Bull"
    lab[(c < ma) & (dd < -p["bear_dd"]) & (ts < -p["ts_c"])] = "Bear"
    lab[ts.abs() <= p["ts_c"]] = "Sideways"
    return lab.where(ma.notna() & ts.notna())


def turbulence(c: pd.Series, ppy: int, oos: pd.Timestamp) -> dict[str, Any] | None:
    """Two-state switching-variance model: parameters from before `oos`, filtered (not smoothed)
    probabilities after it. None if the fit fails."""
    r = 100 * np.log(c).diff().dropna()
    try:
        fit = fit_markov_switching(r, oos - pd.Timedelta(days=1))
        p = filter_markov_switching(r, fit)["p_regime1"]
    except Exception:       # a failed fit is shown as missing, never replaced
        return None
    if not np.isfinite(p.iloc[-1]):
        return None
    after, on = r.loc[oos:], p.shift(1).loc[oos:] > 0.5
    runs = (on != on.shift()).cumsum()[on]
    vol = lambda x: float(x.std(ddof=1) * np.sqrt(ppy) / 100) if len(x) > 20 else float("nan")
    return {"p": p, "vol_calm": vol(after[~on]), "vol_turbulent": vol(after[on]), "share": float(on.mean()),
            "mean_days": float(runs.value_counts().mean()) if len(runs) else float("nan")}


def atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    """Wilder average true range. Bars without a high and low use the close-to-close move."""
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs(), (c - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def vol_percentile(annual: pd.Series, years: int, ppy: int) -> float:
    return float(trailing_percentile(annual, years * ppy, ppy).iloc[-1])
