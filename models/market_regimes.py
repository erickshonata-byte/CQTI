"""Market regimes from filtered information only, and an honest test of whether they help.

Three views of one market: transparent rules (trend and volatility), a three-state Gaussian mixture on return, volatility and
trend features, and a three-state hidden Markov model. Parameters are fixed on data up to `train_end`; later labels use only
data known on that day. The mixture treats days as independent, so its labels flip more often than the Markov model's."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cqti.research.regime import filter_markov_switching, fit_markov_switching, trailing_percentile

TREND = ("Bull", "Sideways", "Bear")
VOL = ("Low", "Normal", "High")


def rules(close: pd.Series) -> pd.DataFrame:
    """Bull: above a 200-day average that is rising. Bear: below a falling one. Volatility: 21-day, ranked in five years."""
    ma, r = close.rolling(200).mean(), np.log(close).diff()
    slope = ma - ma.shift(21)
    pct = trailing_percentile(r.rolling(21).std(), 1260, 500)
    t = pd.Series(np.select([(close > ma) & (slope > 0), (close < ma) & (slope < 0)], ["Bull", "Bear"], "Sideways"), index=close.index, dtype=object)
    v = pd.Series(np.select([pct >= .8, pct <= .2], ["High", "Low"], "Normal"), index=close.index, dtype=object)
    return pd.DataFrame({"trend": t.where(slope.notna()), "vol": v.where(pct.notna())})


def mixture(close: pd.Series, train_end: str, k: int, seed: int) -> pd.DataFrame:
    """Posterior probability of each mixture state, ordered from calm to turbulent."""
    from sklearn.mixture import GaussianMixture
    r = np.log(close).diff()
    sd = r.rolling(21).std()
    X = pd.DataFrame({"r": r.rolling(21).sum() / (sd * np.sqrt(21)), "v": np.log(sd), "t": np.log(close / close.rolling(200).mean())}).replace([np.inf, -np.inf], np.nan).dropna()
    T = X.loc[:train_end]
    mu, sg = T.mean(), T.std()
    g = GaussianMixture(k, covariance_type="full", random_state=seed, n_init=5).fit(((T - mu) / sg).to_numpy())
    order = np.argsort(g.means_[:, 1])
    return pd.DataFrame(g.predict_proba(((X - mu) / sg).to_numpy())[:, order], index=X.index, columns=[f"s{i}" for i in range(k)])


def markov(close: pd.Series, train_end: str, k: int) -> pd.DataFrame:
    """Filtered probability of each Markov state, ordered from calm to turbulent."""
    r = 100 * np.log(close).diff().dropna()
    p = filter_markov_switching(r, fit_markov_switching(r, pd.Timestamp(train_end), k))
    return p.set_axis([f"s{i}" for i in range(k)], axis=1)


def transitions(lab: pd.Series, states: list[str]) -> pd.DataFrame:
    """Day-to-day transition frequencies. Rows add to one."""
    s = lab.dropna()
    c = pd.crosstab(s.shift(1).dropna(), s.iloc[1:]).reindex(index=states, columns=states, fill_value=0)
    return c.div(c.sum(axis=1).where(lambda x: x > 0), axis=0)


def durations(lab: pd.Series) -> dict[str, float]:
    """Average length of a completed spell, in days."""
    s = lab.dropna()
    run = (s != s.shift()).cumsum()
    g = s.groupby(run).agg(["first", "size"]).iloc[:-1]
    return g.groupby("first")["size"].mean().to_dict()


def spells(lab: pd.Series, start: str) -> list[dict[str, Any]]:
    s = lab.dropna().loc[start:]
    run = (s != s.shift()).cumsum()
    return [{"state": x.iloc[0], "from": str(x.index[0].date()), "to": str(x.index[-1].date()), "days": len(x)} for _, x in s.groupby(run)]


def conditional(lab: pd.Series, ret: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    """Yearly mean return and volatility the day after each label, for each asset. Uses yesterday's label only."""
    L, rows = lab.shift(1), []
    for s in states:
        x = ret[(L == s).reindex(ret.index, fill_value=False)]
        for a in ret:
            y = x[a].dropna()
            if len(y) >= 60:
                rows.append({"state": s, "asset": a, "n": len(y), "mean": float(y.mean() * 252), "vol": float(y.std() * np.sqrt(252)), "t": float(y.mean() / y.std() * np.sqrt(len(y)))})
    return pd.DataFrame(rows)


def overlay_test(ret: pd.Series, risky: pd.Series, cost: float, start: str, n: int, block: int, seed: int) -> dict[str, Any]:
    """Hold the market except the day after `risky` is true, against always holding it. Sharpe gap with a paired block bootstrap."""
    pos = 1 - risky.shift(1).astype("float").reindex(ret.index)
    d = pd.DataFrame({"hold": ret, "pos": pos}).loc[start:].dropna()
    d["rule"] = d["pos"] * d["hold"] - cost * d["pos"].diff().abs().fillna(0)
    x = d[["rule", "hold"]].to_numpy()
    sr = lambda a: a.mean(-2) / a.std(-2, ddof=1) * np.sqrt(252)  # noqa: E731
    rng, m = np.random.default_rng(seed), len(x)
    st = rng.integers(0, m, (n, m // block + 1))
    idx = ((st[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    gap = np.array([np.subtract(*sr(x[i])) for i in idx])
    s, eq = sr(x), (1 + d[["rule", "hold"]]).cumprod()
    return {"rule": float(s[0]), "hold": float(s[1]), "gap": float(s[0] - s[1]), "low": float(np.quantile(gap, .025)), "high": float(np.quantile(gap, .975)), "invested": float(d["pos"].mean()),
            "switches": int((d["pos"].diff().abs() > 0).sum()), "dd_rule": float((eq["rule"] / eq["rule"].cummax() - 1).min()), "dd_hold": float((eq["hold"] / eq["hold"].cummax() - 1).min()), "n": m}
