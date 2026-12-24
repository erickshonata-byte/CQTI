"""Runs the pre-registered risk premia tests (config/premia.yaml) and writes research/premia/results.json.

`python run_cqti.py premia`. The dashboard reads the stored result; it does not repeat the study."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.manifest import build_manifest
from cqti.research.trials import frame_hash, make_trial
from models import premia as pm

from ..data import premia_data as pdx

Row = dict[str, Any]


def coins(src: pdx.Source, C: Row, end: pd.Timestamp) -> Row:
    """Prices, volume and funding of every coin that was ever among the most traded."""
    K = C["coins"]
    names = pdx.contracts(src, K["exclude"])
    frames, bad = pdx.many(lambda s: pdx.bars(src, s, "2019-09-01", end), names)
    src.save_manifest()
    close, volume = pdx.panel(frames, end)
    weeks = [t for t in np.flatnonzero(close.index.dayofweek == K["rebalance"]) if close.index[t] >= pd.Timestamp(K["start"])]
    used = sorted({int(j) for t in weeks for j in pm.eligible(close, volume, int(t), K)})
    pick = [close.columns[j] for j in used]
    fund, bad_f = pdx.many(lambda s: pdx.funding(src, s, "2019-09-01", end), pick)
    src.save_manifest()
    F = pd.DataFrame({s: fund[s]["rate"] for s in pick if s in fund}).reindex(index=close.index, columns=pick)
    last = close[pick].apply(pd.Series.last_valid_index)
    dead = {s: str(t.date()) for s, t in last.items() if t < close.index[-1]}
    return {"close": close[pick], "volume": volume[pick], "funding": F, "listed": len(names), "found": close.shape[1], "used": len(pick), "dead": dead, "errors": bad | bad_f}


def tests(P: Row, K: Row, S: Row, costs: Row) -> list[Row]:
    """Every test with every setting. `K`: coins; `S`: series by name."""
    lag, X, out = P["execution_lag"], P["costs"], []
    spot_bps = sum(costs[k]["crypto"] for k in ("commission_bps", "half_spread_bps", "slippage_bps"))
    fund_bps = sum(costs[k]["etf"] for k in ("commission_bps", "half_spread_bps", "slippage_bps"))

    def add(name: str, who: str, runs: Row, ppy: float, block: int, unit: str, **more: Any) -> None:
        out.append({"name": name, "text": who, "runs": runs, "ppy": ppy, "block": block, "unit": unit, **more})

    A = P["funding_carry"]
    runs, legs = {}, {}
    for look in A["grid"]:
        d = {m: [pm.funding_carry(S[f"spot {c}"], S[f"perp {c}"], S[f"fund {c}"], S["bill"], look, A["notional"], spot_bps, X["major_perp_bps"], lag, m) for c in A["coins"]] for m in (1.0, 2.0)}
        both = {m: pd.concat([x["net"] for x in d[m]], axis=1).loc[A["start"]:].dropna().mean(axis=1) for m in d}
        runs[look] = {"net": both[1.0], "net2": both[2.0], "gross": pd.concat([x["gross"] for x in d[1.0]], axis=1).loc[A["start"]:].dropna().mean(axis=1)}
        if look == 0:
            legs = {c: x["funding"].loc[A["start"]:] for c, x in zip(A["coins"], d[1.0])}
    add("Funding carry, BTC and ETH", "Hold the coin, short its perpetual future, collect what buyers pay. Measured above a Treasury bill.", runs, 365, A["block"], "return", funding=legs)

    V = P["vol_premium_stocks"]
    sale = lambda k, c, off, m, V, ppy: pm.variance_sales(k, c, V["days"], off, m * V["cost_points"], ppy)  # noqa: E731
    runs = {}
    for off in V["grid"]:
        a = {m: sale(S["vix"].loc[V["start"]:], S["spx"].loc[V["start"]:], off, m, V, 252) for m in (0.0, 1.0, 2.0)}
        runs[off] = {"net": a[1.0]["net"], "net2": a[2.0]["net"], "gross": a[0.0]["net"], "detail": a[1.0]}
    add("Volatility premium, S&P 500", "Sell one month of variance at the VIX, hold to the end, repeat.", runs, 252 / V["days"], V["block"], "points")

    V, runs = P["vol_premium_crypto"], {}
    for off in V["grid"]:
        a = {m: [sale(S[f"dvol {c}"], S[f"index {c}"], off, m, V, 365) for c in ("BTC", "ETH")] for m in (0.0, 1.0, 2.0)}
        mean = {m: pd.concat([x["net"] for x in v], axis=1).dropna().mean(axis=1) for m, v in a.items()}
        runs[off] = {"net": mean[1.0], "net2": mean[2.0], "gross": mean[0.0], "detail": a[1.0][0]}
    add("Volatility premium, BTC and ETH", "The same with Deribit's volatility index, half in each coin.", runs, 365 / V["days"], V["block"], "points", min_n=V["min_periods"])

    O, runs = P["oil_carry"], {}
    for look in O["grid"]:
        sig = pm.roll_result(S["oil fund"], S["oil front"], look)
        a = {m: pm.signed(S["oil fund"], sig, fund_bps, costs["short_borrow_bps_annual"] / 1e4, lag, m).loc[sig.dropna().index[0]:] for m in (1.0, 2.0)}
        runs[look] = {"net": a[1.0]["net"], "net2": a[2.0]["net"], "gross": a[1.0]["gross"], "detail": a[1.0]}
    add("Oil carry", "Long the oil fund when rolling its contracts pays, short when it costs.", runs, 252, O["block"], "return")

    G = P["coins"]
    for name, kind, grid, text in (("Coin momentum", "momentum", G["momentum"], "Long the 8 strongest of the 40 most traded coins, short the 8 weakest. Weekly."),
                                   ("Coin carry", "carry", G["carry"], "Long the 8 coins with the lowest funding, short the 8 with the highest. Weekly."),
                                   ("Coin momentum and carry", "both", [G["momentum"][0]], "Average of the two ranks. Weekly.")):
        runs = {}
        for look in grid:
            w = pm.coin_targets(K["close"], K["volume"], K["funding"], kind, look, G["carry"][0], G)
            a = {m: pm.simulate(K["close"], K["volume"], K["funding"], w, P["capital"], X["perp_bps"], X["impact_k"], X["delist_loss"], m) for m in (1.0, 2.0)}
            runs[look] = {"net": a[1.0]["net"], "net2": a[2.0]["net"], "gross": a[1.0]["gross"], "detail": a[1.0]}
        add(name, text, runs, 365, G["block"], "return")
    return out


def pack(t: Row) -> Row:
    """One test for the result file: figures, plus a weekly curve of the summed result."""
    head = next(iter(t["runs"].values()))
    r, unit = head["net"], t["unit"]
    out = {k: t[k] for k in ("name", "text", "unit", "ppy", "sharpe", "sharpe2", "range", "dsr", "halves", "grid", "t", "p", "n", "trials", "checks", "grade")}
    out |= pm.summary(r, t["ppy"]) | {"gross_year": float(head["gross"].mean() * t["ppy"]), "gross_sharpe": pm.sharpe(head["gross"], t["ppy"]), "from": str(r.index[0].date()), "to": str(r.index[-1].date()),
                                     "years": {str(y): float(x.sum()) for y, x in r.groupby(r.index.year)}}
    c = r.cumsum() if unit == "points" else r.cumsum().resample("W").last().dropna()
    out["curve"] = {str(i.date()): round(float(v), 5) for i, v in c.items()}
    d = head.get("detail")
    if d is not None and "implied" in d:
        out |= {"implied": float(d["implied"].mean()), "later": float(d["later"].mean()), "share_above": float((d["implied"] > d["later"]).mean())}
    if d is not None and "turnover" in d:
        out |= {"turnover": float(d["turnover"].mean() * 365), "cost_year": float(d["cost"].mean() * 365), "funding_year": float(d["funding"].mean() * 365), "price_year": float(d["price"].mean() * 365), "dead": int(d["dead"].sum())}
    if "funding" in t and t["funding"]:
        out["funding_by_year"] = {c: {str(y): float(x.mean() * 365) for y, x in f.groupby(f.index.year)} for c, f in t["funding"].items()}
    return out


def records(T: list[Row], P: Row, hashes: str) -> list[Row]:
    """Every setting, for the project-wide register of trials."""
    return [make_trial(source="premia", strategy=f"premia: {t['name']}", universe=[t["name"]], params={"setting": k}, segment="full", date_range=[str(x["net"].index[0].date()), str(x["net"].index[-1].date())],
                       benchmark="Treasury bill" if "carry, BTC" in t["name"] else "cash", hypothesis=t["text"], classification=t["grade"] if i == 0 else None, cfg=P, data_hash=hashes,
                       test_results={"p": t["p"], "headline": i == 0} if i == 0 else {"headline": False}, metrics={"sr_per_period": float(x["net"].mean() / x["net"].std(ddof=1)), "ppy": t["ppy"], "sharpe2x": pm.sharpe(x["net2"], t["ppy"])})
            for t in T for i, (k, x) in enumerate(t["runs"].items())]


def null(x: Any) -> Any:
    """A ratio that does not exist (no trade, no variation) is stored as null."""
    if isinstance(x, dict):
        return {str(k): null(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [null(v) for v in x]
    x = x.item() if hasattr(x, "item") else x
    return None if isinstance(x, float) and not np.isfinite(x) else x


def write(path: Path, T: list[Row], K: Row, P: Row, S: Row, now: pd.Timestamp) -> Row:
    out = {"version": P["version"], "run_utc": now.isoformat(timespec="seconds"), "tests": [pack(t) for t in T],
           "coins": {k: K[k] for k in ("listed", "found", "used", "dead", "errors")} | {"days": [str(K["close"].index[0].date()), str(K["close"].index[-1].date())]},
           "manifest": build_manifest("premia", config=P, close_hash=frame_hash(K["close"]), funding_hash=frame_hash(K["funding"]), series={k: [str(v.index[0].date()), str(v.index[-1].date()), len(v)] for k, v in S.items()})}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(null(out), indent=1, default=str, allow_nan=False), encoding="utf-8")
    return out


# ------------------------------------------------------------------ inputs from the stored data
def saved_dvol(raw_root: Path, coin: str) -> pd.Series:
    """Deribit's daily volatility index from every saved response, newest copy first. The history method was off on 2026-12-24."""
    rows: dict[int, float] = {}
    for m in sorted((raw_root / "official").glob("*/manifest.json")):
        for r in json.loads(m.read_text(encoding="utf-8"))["responses"]:
            p = m.parent / f"{r['sha256'][:16]}.txt"
            if f"get_volatility_index_data?currency={coin}&" in r["url"] and p.exists():
                rows |= {int(x[0]): float(x[4]) for x in json.loads(p.read_text(encoding="utf-8"))["result"]["data"]}
    s = pd.Series(rows, dtype=float).sort_index()
    s.index = pd.to_datetime(s.index, unit="ms")
    return s


def series(px: pd.DataFrame, adj: pd.DataFrame, src: pdx.Source, raw_root: Path, P: Row, end: pd.Timestamp) -> Row:
    """Every single series of the study. `px`, `adj`: stored closes by day and symbol, UTC."""
    day = lambda s: s.dropna().set_axis(pd.DatetimeIndex(s.dropna().index).tz_localize(None))  # noqa: E731
    out = {"vix": day(px["^VIX"]), "spx": day(px["^GSPC"]), "oil fund": day(adj[P["oil_carry"]["fund"]]), "oil front": day(px[P["oil_carry"]["front"]])}
    irx = day(px["^IRX"])
    out["bill"] = (irx / 100 / 365).reindex(pd.date_range(irx.index[0], end - pd.Timedelta(days=1))).ffill()
    for c in P["funding_carry"]["coins"]:
        out[f"spot {c}"] = pdx.bars(src, c, "2019-09-01", end, spot=True)["close"]
        out[f"perp {c}"], out[f"fund {c}"] = pdx.bars(src, c, "2019-09-01", end)["close"], pdx.funding(src, c, "2019-09-01", end)["rate"]
    for c in ("BTC", "ETH"):
        out[f"dvol {c}"], out[f"index {c}"] = saved_dvol(raw_root, c), out[f"spot {c}USDT"]
    src.save_manifest()
    return out
