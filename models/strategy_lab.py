"""Rules compared on one basis: same assets, same costs, same delay, same benchmark, every variant counted.

Weights are decided at the close of day t from prices up to t. `run` applies the delay, so no return is earned on the day a
signal is made. A pass needs all lines of `grade`; a failed rule stays in the table."""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from cqti.research.stats import deflated_sharpe_ratio

from . import market_regimes

Row = dict[str, Any]
YEAR = 252


# ------------------------------------------------------------------ signals: weights per asset and day, long or cash
def monthly(w: pd.DataFrame) -> pd.DataFrame:
    """Keep the weights of each month's last trading day until the next one."""
    p = w.index.to_period("M")
    last = np.append(p[1:] != p[:-1], False)
    return w.where(np.repeat(last[:, None], w.shape[1], axis=1), np.nan).ffill().fillna(0.0)


def top(px: pd.DataFrame, look: int, n: int, skip: int = 21) -> pd.DataFrame:
    """Equal weight in the `n` best past returns, only if positive."""
    s = px.shift(skip) / px.shift(look) - 1
    rank = s.rank(axis=1, ascending=False)
    return monthly(((rank <= n) & (s > 0)).astype(float) / n)


def trend(px: pd.DataFrame, n: int) -> pd.DataFrame:
    return (px > px.rolling(n).mean()).astype(float) / px.shape[1]


def breakout(px: pd.DataFrame, n: int) -> pd.DataFrame:
    hi, lo = px.shift(1).rolling(n).max(), px.shift(1).rolling(max(n // 2, 5)).min()
    pos = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    pos = pos.mask(px > hi, 1.0).mask(px < lo, 0.0)
    return pos.ffill().fillna(0.0) / px.shape[1]


def reversion(px: pd.DataFrame, z_in: float, window: int = 20, hold: int = 10) -> pd.DataFrame:
    z = (px - px.rolling(window).mean()) / px.rolling(window).std(ddof=1)
    out, Z, G = np.zeros(px.shape), z.to_numpy(), (px > px.rolling(200).mean()).to_numpy()
    for j in range(px.shape[1]):
        on = 0                                             # days held
        for t in range(len(px)):
            if on:
                on = on + 1 if Z[t, j] < 0 and on < hold else 0
            elif Z[t, j] <= -z_in and G[t, j]:
                on = 1
            out[t, j] = on > 0
    return pd.DataFrame(out, index=px.index, columns=px.columns) / px.shape[1]


def vol_target(px: pd.DataFrame, n: int, target: float) -> pd.DataFrame:
    b = px.pct_change(fill_method=None).mean(axis=1)
    k = (target / (b.rolling(n).std(ddof=1) * math.sqrt(YEAR))).clip(upper=1.0).fillna(0.0)
    return pd.DataFrame({c: k / px.shape[1] for c in px})


def regime(px: pd.DataFrame, floor: float) -> pd.DataFrame:
    bear = market_regimes.rules(px["SPY"])["trend"] == "Bear"
    k = pd.Series(np.where(bear, floor, 1.0), index=px.index)
    return pd.DataFrame({c: k / px.shape[1] for c in px})


# ------------------------------------------------------------------ simulation
def run(w: pd.DataFrame, ret: pd.DataFrame, cost: float, lag: int) -> pd.DataFrame:
    """Daily net and gross return, turnover and exposure. Positions are held at target between signals; the small trades that
    would need are not charged."""
    x = w.reindex(ret.index).fillna(0.0).shift(lag).fillna(0.0)
    gross = (x * ret.fillna(0.0)).sum(axis=1)
    turn = x.diff().abs().sum(axis=1).fillna(0.0)
    return pd.DataFrame({"gross": gross, "net": gross - cost * turn, "turnover": turn, "exposure": x.abs().sum(axis=1)})


def sharpe(r: pd.Series) -> float:
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(YEAR)) if s > 1e-12 else float("nan")


def metrics(r: pd.Series) -> Row:
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax().clip(lower=1.0) - 1
    down = math.sqrt(float(np.mean(np.minimum(r, 0) ** 2)))
    cagr, worst, longest, cur = float(nav.iloc[-1] ** (YEAR / len(r)) - 1), float(dd.min()), 0, 0
    for u in (dd < 0).to_numpy():
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    tail = np.sort(r.to_numpy())[:max(1, int(len(r) * .05))]
    return {"cagr": cagr, "vol": float(r.std(ddof=1) * math.sqrt(YEAR)), "sharpe": sharpe(r), "sortino": float(r.mean() * math.sqrt(YEAR) / down) if down > 0 else None, "max_dd": worst, "dd_days": longest,
            "calmar": cagr / -worst if worst < 0 else None, "es95": float(-tail.mean()), "hit": float((r[r != 0] > 0).mean()) if (r != 0).any() else None, "n": len(r)}


def gap(a: pd.Series, b: pd.Series, B: Row) -> tuple[float, float, float]:
    """Sharpe of `a` minus Sharpe of `b`, with a 95% paired block-bootstrap interval."""
    x = pd.concat([a, b], axis=1).dropna().to_numpy()
    rng, m, k = np.random.default_rng(B["seed"]), len(x), len(x) // B["block"] + 1
    f = lambda y: y.mean(0) / y.std(0, ddof=1) * math.sqrt(YEAR)  # noqa: E731
    out = np.empty(B["n"])
    for i in range(B["n"]):
        s = f(x[((rng.integers(0, m, k)[:, None] + np.arange(B["block"])) % m).ravel()[:m]])
        out[i] = s[0] - s[1]
    s = f(x)
    return float(s[0] - s[1]), float(np.quantile(out, .025)), float(np.quantile(out, .975))


def yearly(r: pd.Series) -> dict[int, float]:
    return {int(y): float((1 + x).prod() - 1) for y, x in r.groupby(r.index.year)}


def walk_forward(R: pd.DataFrame, years: int) -> tuple[pd.Series, list[Row]]:
    """Each calendar year uses the setting with the best Sharpe in the `years` before it. Only earlier data choose."""
    out, picks = [], []
    for y in sorted(set(R.index.year)):
        past = R[(R.index.year < y) & (R.index.year >= y - years)]
        if len(past) < years * YEAR * .9:
            continue
        s = past.apply(sharpe)
        best = s.idxmax() if s.notna().any() else R.columns[0]
        now = R.loc[R.index.year == y, best]
        out.append(now)
        picks.append({"year": y, "setting": str(best), "train": float(s[best]), "test": sharpe(now)})
    return (pd.concat(out) if out else pd.Series(dtype=float)), picks


def grade(g2: tuple[float, float, float], dsr: float, halves: tuple[float, float], share: float, P: Row) -> tuple[str, dict[str, bool]]:
    c = {"Beats holding with 95% confidence at double costs": bool(g2[1] > P["sharpe_gap_low"]), "Survives the correction for many trials": bool(dsr >= P["min_dsr"]),
         "Better before and after the split date": bool(min(halves) > 0 or not P["both_halves"]), "Nearby settings work too": bool(share >= P["neighbours"])}
    return ("Supported" if all(c.values()) else "Not supported"), c


def study(px: pd.DataFrame, C: Row) -> Row:
    """Every strategy with every setting, after costs. `px`: adjusted closes, one column per fund."""
    L, B, cost, lag, split = C["lab"], C["bootstrap"], C["cost_bps"] / 1e4, C["execution_lag"], pd.Timestamp(C["split"])
    base, sty = (px[L[k]].dropna(how="all").ffill(limit=3) for k in ("basket", "styles"))
    make: dict[str, Callable[[Any], pd.DataFrame]] = {
        "momentum": lambda k: top(base, k, 4), "trend": lambda k: trend(base, k), "breakout": lambda k: breakout(base, k), "reversion": lambda k: reversion(base, k),
        "vol_target": lambda k: vol_target(base, k, L["target_vol"]), "factor": lambda k: top(sty, k, 3, 0), "regime": lambda k: regime(base, k)}
    n_trials, runs, W = sum(len(s["grid"]) for s in L["strategies"].values()) + 1, {}, {}
    for name, s in L["strategies"].items():
        ret, start = ((sty, L["styles_start"]) if s["kind"] == "factor" else (base, L["start"]))
        ret = ret.pct_change(fill_method=None)
        W[name] = {k: make[s["kind"]](k) for k in s["grid"]}
        runs[name] = {"bench": ret.loc[start:].mean(axis=1), "ret": ret, "start": start, "R": {k: run(w, ret, cost, lag).loc[start:] for k, w in W[name].items()}}
    mix = sum(W[n][L["strategies"][n]["grid"][0]] for n in L["combination"]) / len(L["combination"])
    r0 = runs["Momentum"]
    W["Combination"] = {"mix": mix}
    runs["Combination"] = {k: r0[k] for k in ("bench", "ret", "start")} | {"R": {"mix": run(mix, r0["ret"], cost, lag).loc[r0["start"]:]}}
    text = {n: s["text"] for n, s in L["strategies"].items()} | {"Combination": "Equal parts of " + ", ".join(n.lower() for n in L["combination"]) + "."}
    every = [x["net"] for r in runs.values() for x in r["R"].values()]
    var = float(np.nanvar([r.mean() / r.std(ddof=1) for r in every if r.std(ddof=1) > 0], ddof=1))
    lab, out, nav, nets = market_regimes.rules(base["SPY"].dropna())["trend"].shift(1), [], {}, {}
    for name, r in runs.items():
        k0 = next(iter(W[name]))
        d, b = r["R"][k0], r["bench"]
        x2, x4 = (run(W[name][k0], r["ret"], m * cost, lag).loc[r["start"]:]["net"] for m in (2, 4))
        g1, g2 = gap(d["net"], b, B), gap(x2, b, B)
        halves = tuple(sharpe(d["net"][s]) - sharpe(b[s]) for s in (d.index < split, d.index >= split))
        grid = {str(k): sharpe(x["net"]) for k, x in r["R"].items()}
        dsr, share = float(deflated_sharpe_ratio(d["net"], n_trials, var)), float(np.mean([v > sharpe(b) for v in grid.values()]))
        word, checks = grade(g2, dsr, halves, share, C["pass"])
        wf, picks = walk_forward(pd.DataFrame({k: x["net"] for k, x in r["R"].items()}), L["train_years"]) if len(grid) > 1 else (pd.Series(dtype=float), [])
        reg = lab.reindex(d.index)
        nets[name], nav[name], nav[f"{name}|hold"] = d["net"], (1 + d["net"]).cumprod(), (1 + b).cumprod()
        out.append({"name": name, "text": text[name], "setting": str(k0), "from": str(d.index[0].date()), **metrics(d["net"]), "bench": metrics(b), "gross_sharpe": sharpe(d["gross"]), "sharpe2": sharpe(x2), "sharpe4": sharpe(x4), "gap": g1, "gap2": g2,
                    "turnover": float(d["turnover"].mean() * YEAR), "cost": float((d["gross"] - d["net"]).mean() * YEAR), "exposure": float(d["exposure"].mean()), "idle": float((d["exposure"] < 1e-9).mean()), "halves": halves, "dsr": dsr, "grid": grid, "share": share,
                    "grade": word, "checks": checks, "years": yearly(d["net"]), "bench_years": yearly(b), "picks": picks, "walk": metrics(wf) | {"bench": sharpe(b.reindex(wf.index)), "from": str(wf.index[0].year)} if len(wf) else None,
                    "regimes": {s: {"rule": sharpe(d["net"][reg == s]), "hold": sharpe(b[reg == s]), "n": int((reg == s).sum())} for s in market_regimes.TREND}})
    best = max((x for x in out if x["name"] in L["combination"]), key=lambda x: x["sharpe"])["name"]
    return {"rows": out, "trials": n_trials, "nav": pd.DataFrame(nav), "corr": pd.DataFrame(nets).corr(), "combination": {"best": best, "gap": gap(nets["Combination"], nets[best], B)}, "to": str(base.index[-1].date())}
