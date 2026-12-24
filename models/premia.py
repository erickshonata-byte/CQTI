"""Risk premia and coin rankings: pure functions, no downloads. Rules: config/premia.yaml.

Returns are simple, per day or per holding period, as a share of capital. Signals use data up to the decision close only;
trades happen at the next close and earn from the day after."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from cqti.research.stats import benjamini_hochberg, deflated_sharpe_ratio, hac_mean_test

Row = dict[str, Any]


# ------------------------------------------------------------------ costs
def trade_cost(notional: float | np.ndarray, adv: float | np.ndarray, sigma: float | np.ndarray, bps: float, k: float, thin: Row | None = None) -> Any:
    """Cost in dollars of one trade: fixed part plus square-root impact. `sigma` is daily volatility, `adv` dollar volume a day.
    An unknown volume counts as a trade the size of the whole market. `thin`: multipliers for a day with little trading."""
    a = np.abs(np.asarray(notional, dtype=float))
    vol = np.asarray(adv, dtype=float) * (thin["volume"] if thin else 1.0)
    share = np.where(np.isfinite(vol) & (vol > 0), a / np.where(vol > 0, vol, 1.0), 1.0)
    out = a * (bps * (thin["spread"] if thin else 1.0) / 1e4 + k * np.nan_to_num(np.asarray(sigma, dtype=float)) * np.sqrt(share))
    return float(out) if out.ndim == 0 else out


# ------------------------------------------------------------------ carry on a coin and its future
def funding_carry(spot: pd.Series, perp: pd.Series, funding: pd.Series, bill: pd.Series, look: int, notional: float, spot_bps: float, perp_bps: float, lag: int,
                  mult: float = 1.0) -> pd.DataFrame:
    """Long `notional` of the coin, short the same in its future. Daily return above the bill, which is earned by the alternative of doing nothing.
    `funding`: sum of the day's rates, paid by buyers when positive. Small trades that keep the legs level are not charged."""
    d = pd.concat([spot, perp, funding, bill], axis=1, keys=["s", "p", "f", "b"]).dropna()
    on = pd.Series(1.0, index=d.index) if look == 0 else (d["f"].rolling(look).mean() > d["b"].rolling(look).mean()).astype(float)
    x = on.shift(lag).fillna(0.0)
    gross = x * notional * (d["s"].pct_change() - d["p"].pct_change() + d["f"]).fillna(0.0)
    cost = mult * notional * x.diff().abs().fillna(x.iloc[0]) * (spot_bps + perp_bps) / 1e4
    return pd.DataFrame({"gross": gross - x * d["b"], "net": gross - cost - x * d["b"], "on": x, "funding": d["f"]})


# ------------------------------------------------------------------ selling variance
def variance_sales(implied: pd.Series, close: pd.Series, days: int, offset: int, cost: float, ppy: int) -> pd.DataFrame:
    """One sale every `days` observations, held to the end. `implied` in volatility points. Result in volatility points per unit of vega."""
    d = pd.concat([implied, close], axis=1, keys=["k", "c"]).dropna()
    r2 = np.log(d["c"]).diff().to_numpy() ** 2
    out = []
    for i in range(offset, len(d) - days, days):
        later = 100 * math.sqrt(ppy * float(np.mean(r2[i + 1:i + 1 + days])))
        k = float(d["k"].iloc[i])
        sold = max(k - cost, 1e-6)
        out.append({"date": d.index[i], "end": d.index[i + days], "implied": k, "later": later, "net": (sold ** 2 - later ** 2) / (2 * sold)})
    return pd.DataFrame(out).set_index("date") if out else pd.DataFrame(columns=["end", "implied", "later", "net"])


# ------------------------------------------------------------------ oil
def roll_result(fund: pd.Series, front: pd.Series, look: int) -> pd.Series:
    """Fund return minus the change of the front contract over `look` days: positive when rolling contracts pays."""
    d = pd.concat([fund, front], axis=1, keys=["f", "c"]).dropna()
    return np.log(d["f"] / d["f"].shift(look)) - np.log(d["c"] / d["c"].shift(look))


def signed(fund: pd.Series, signal: pd.Series, bps: float, borrow: float, lag: int, mult: float = 1.0) -> pd.DataFrame:
    """Long one unit when the signal is above zero, short when below. `borrow` is a yearly rate on shorts."""
    r = fund.dropna().pct_change().fillna(0.0)
    x = np.sign(signal.reindex(r.index)).shift(lag).fillna(0.0)
    cost = mult * (x.diff().abs().fillna(0.0) * bps / 1e4 + (x < 0) * borrow / 252)
    return pd.DataFrame({"gross": x * r, "net": x * r - cost, "on": x})


# ------------------------------------------------------------------ rankings across coins
def eligible(close: pd.DataFrame, volume: pd.DataFrame, t: int, C: Row) -> np.ndarray:
    """Columns of the most traded coins at row `t`, from data up to `t` only."""
    n, v = C["volume_days"], volume.iloc[max(0, t - C["volume_days"] + 1):t + 1].to_numpy()
    if t + 1 < max(n, C["min_history"]):
        return np.array([], dtype=int)
    hist = np.isfinite(close.iloc[t - C["min_history"] + 1:t + 1].to_numpy()).all(axis=0)
    live = (np.nan_to_num(v) > 0).all(axis=0)
    adv = np.where(hist & live, np.nan_to_num(v).mean(axis=0), 0.0)
    order = np.argsort(-adv, kind="stable")[:C["universe"]]
    return order[adv[order] > 0]


def basket(score: np.ndarray, use: np.ndarray, side: int, min_names: int) -> np.ndarray:
    """Equal weights: +0.5 across the `side` best scores and -0.5 across the worst. All zero when there are too few coins."""
    w = np.zeros(len(score))
    ok = use[np.isfinite(score[use])]
    if len(ok) < max(min_names, 2 * side):
        return w
    order = ok[np.argsort(score[ok], kind="stable")]
    w[order[-side:]], w[order[:side]] = 0.5 / side, -0.5 / side
    return w


def coin_scores(close: pd.DataFrame, funding: pd.DataFrame, kind: str, look: int, look2: int, use: np.ndarray, t: int) -> np.ndarray:
    """Higher is better. Momentum: past return. Carry: minus past funding. Both: average rank among the coins in use."""
    mom = (close.iloc[t] / close.iloc[t - look] - 1).to_numpy() if kind != "carry" and t >= look else np.full(close.shape[1], np.nan)
    n = look if kind == "carry" else look2
    car = -funding.iloc[max(0, t - n + 1):t + 1].sum(min_count=1).to_numpy()
    if kind == "momentum":
        return mom
    if kind == "carry":
        return car
    out, rank = np.full(len(mom), np.nan), lambda x: pd.Series(x[use]).rank().to_numpy()  # noqa: E731
    out[use] = (rank(mom) + rank(car)) / 2
    return out


def coin_targets(close: pd.DataFrame, volume: pd.DataFrame, funding: pd.DataFrame, kind: str, look: int, look2: int, C: Row) -> dict[int, np.ndarray]:
    """Target weights by decision row, one a week."""
    out = {}
    for t in np.flatnonzero(close.index.dayofweek == C["rebalance"]):
        if close.index[t] >= pd.Timestamp(C["start"]):
            use = eligible(close, volume, int(t), C)
            out[int(t)] = basket(coin_scores(close, funding, kind, look, look2, use, int(t)), use, C["side"], C["min_names"])
    return out


def simulate(close: pd.DataFrame, volume: pd.DataFrame, funding: pd.DataFrame, targets: dict[int, np.ndarray], capital: float, bps: float, k: float, delist: float, mult: float = 1.0) -> pd.DataFrame:
    """Daily result of weekly baskets of perpetual futures on fixed capital. Positions drift between trades. A target decided at row t trades at the close of t+1.
    Longs pay positive funding and shorts receive it. A coin without a price is closed at its last one with the extra loss `delist`."""
    P, V, F = close.to_numpy(dtype=float), volume.to_numpy(dtype=float), np.nan_to_num(funding.to_numpy(dtype=float))
    R = P[1:] / P[:-1] - 1
    sig = pd.DataFrame(np.vstack([np.full(P.shape[1], np.nan), R])).rolling(30, min_periods=10).std().to_numpy()
    adv = pd.DataFrame(V).rolling(30, min_periods=10).mean().to_numpy()
    first = min(targets, default=len(P))
    pos, rows = np.zeros(P.shape[1]), []
    for t in range(first + 1, len(P)):
        r = R[t - 1]
        dead = (pos != 0) & ~np.isfinite(r)
        lost = float(np.abs(pos[dead]).sum() * delist)
        n_dead, pos = int(dead.sum()), np.where(dead, 0.0, pos)
        pnl, paid = float(np.nansum(pos * np.nan_to_num(r))), float((pos * F[t]).sum())
        pos = pos * (1 + np.nan_to_num(r))
        cost = turn = 0.0
        if t - 1 in targets:                                # decided yesterday, traded at today's close
            want = np.where(np.isfinite(P[t]), targets[t - 1] * capital, 0.0)
            trade = want - pos
            cost = mult * float(np.sum(trade_cost(trade, adv[t], sig[t], bps, k)))
            turn, pos = float(np.abs(trade).sum()), want
        rows.append((close.index[t], (pnl - paid - lost) / capital, (pnl - paid - lost - cost) / capital, pnl / capital, -paid / capital, cost / capital, turn / capital, float(np.abs(pos).sum()) / capital, n_dead))
    return pd.DataFrame(rows, columns=["date", "gross", "net", "price", "funding", "cost", "turnover", "exposure", "dead"]).set_index("date")


# ------------------------------------------------------------------ judging
def sharpe(r: pd.Series, ppy: float) -> float:
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(ppy)) if len(r) > 2 and s > 1e-12 else float("nan")


def sharpe_range(r: pd.Series, ppy: float, block: int, n: int, seed: int) -> tuple[float, float]:
    """95% range of the Sharpe ratio from circular block resamples."""
    x, rng = r.to_numpy(), np.random.default_rng(seed)
    m, k = len(x), len(x) // block + 1
    idx = (rng.integers(0, m, (n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :m] % m
    y = x[idx]
    s = y.mean(1) / y.std(1, ddof=1) * math.sqrt(ppy)
    return float(np.quantile(s, .025)), float(np.quantile(s, .975))


def one_sided(r: pd.Series) -> tuple[float, float]:
    """Newey-West t-statistic of the mean, and the chance of one this high without any premium."""
    from scipy.stats import norm
    t = hac_mean_test(r).t_stat
    return float(t), float(norm.sf(t))


def judge(tests: list[Row], P: Row, B: Row) -> list[Row]:
    """Grade every test. Each has `runs` {setting: {"net": series, "net2": series at double costs}}, first setting first, plus `ppy`, `block`, `min_n`."""
    every = [sharpe(x["net"], t["ppy"]) for t in tests for x in t["runs"].values()]
    var, trials = float(np.nanvar(every, ddof=1)), len(every)
    for t in tests:
        head = next(iter(t["runs"].values()))
        r, r2, ppy = head["net"], head["net2"], t["ppy"]
        lo, hi = sharpe_range(r2, ppy, t["block"], B["n"], B["seed"])
        mid = len(r2) // 2
        grid = {str(k): sharpe(x["net2"], ppy) for k, x in t["runs"].items()}
        tt, pv = one_sided(r2)
        t |= {"sharpe": sharpe(r, ppy), "sharpe2": sharpe(r2, ppy), "range": (lo, hi), "dsr": float(deflated_sharpe_ratio(r, trials, var / ppy)), "halves": (sharpe(r2.iloc[:mid], ppy), sharpe(r2.iloc[mid:], ppy)),
              "grid": grid, "t": tt, "p": pv, "n": len(r2), "trials": trials}
    keep = benjamini_hochberg([t["p"] for t in tests], P["fdr"])
    for t, k in zip(tests, keep):
        t["checks"] = {"Range above zero at double costs": bool(t["range"][0] > P["sharpe_low"]), "Survives the correction for all variants": bool(t["dsr"] >= P["min_dsr"]),
                       "Above zero in both halves": bool(min(t["halves"]) > 0 or not P["both_halves"]), "Every setting works": bool(np.mean([v > 0 for v in t["grid"].values()]) >= P["neighbours"]),
                       "Survives a 10% false discovery rate": bool(k)}
        t["grade"] = "Too little data" if t["n"] < t.get("min_n", 0) else "Supported" if all(t["checks"].values()) else "Not supported"
    return tests


def summary(r: pd.Series, ppy: float) -> Row:
    """Yearly return on fixed capital, volatility, deepest fall and worst day or period."""
    c = r.cumsum()
    return {"year": float(r.mean() * ppy), "vol": float(r.std(ddof=1) * math.sqrt(ppy)), "fall": float((c - c.cummax().clip(lower=0)).min()), "worst": float(r.min()), "best": float(r.max()), "positive": float((r > 0).mean())}
