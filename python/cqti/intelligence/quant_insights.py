"""Compute everything the insights dashboard shows. Rules and grades: research/signal_insights/PREREGISTRATION.md."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from backtesting.validation import Universe, buy_and_hold_weights, simulate
from strategies.base import MarketData

from ..research import signal_lab as lab
from . import scenarios

NAMES = {"trend": "Trend", "momentum": "Momentum", "breakout": "Breakout", "relative": "Relative strength",
         "stretch": "Stretch"}
DIRECTION = ("trend", "momentum", "breakout")


def pct(x: float, d: int = 1, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    s = f"{100 * x:{'+' if sign else ''}.{d}f}%"
    return (s if s.strip("+-0.%") else s.lstrip("+-")).replace("-", "\u2212")


def num(x: float, dec: int) -> str:
    return f"{x:,.{dec}f}"


def bars(md: MarketData, sym: str) -> dict[str, pd.Series]:
    c = md.close[sym].dropna()
    return {"close": c, **{k: getattr(md, k)[sym].reindex(c.index) for k in ("open", "high", "low", "volume")}}


def add_close(b: dict[str, pd.Series], extra: pd.Series) -> dict[str, pd.Series]:
    """Append closes from a second source. Open, high and low stay missing, so nothing trades on them."""
    new = extra[extra.index > b["close"].index[-1]]
    i = b["close"].index.append(new.index)
    return {k: (pd.concat([s, new]) if k == "close" else s.reindex(i)) for k, s in b.items()}


def sharpe(r: pd.Series, ppy: int) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(ppy)) if sd > 0 else float("nan")


def rule_run(b: dict[str, pd.Series], w: pd.Series | None, sym: str, cls: str, cfg: dict[str, Any], mult: float):
    md = MarketData(*(b[k].to_frame(sym) for k in ("close", "open", "high", "low", "volume")))
    W = buy_and_hold_weights(md) if w is None else w.to_frame(sym)
    return simulate(W, md, cfg, Universe({sym: cls}), cost_multiplier=mult).returns


def max_dd(r: pd.Series) -> float:
    n = (1 + r).cumprod()
    return float((n / n.cummax().clip(lower=1) - 1).min())


def recent(b: dict[str, pd.Series], start: pd.Timestamp, warm: int = 40) -> dict[str, pd.Series]:
    """Test period plus the bars the cost model needs. Signals are computed on the full history first."""
    i = max(b["close"].index.searchsorted(start) - warm, 0)
    return {k: s.iloc[i:] for k, s in b.items()}


def asset_job(s: str, b: dict[str, pd.Series], S: pd.DataFrame, cfg: dict[str, Any], q: dict[str, Any],
              scen: dict[str, Any] | None) -> dict[str, Any]:
    """Everything that needs only one asset: five tests, rule returns, turbulence and the weekly range."""
    T, cls, c = q["test"], q["assets"][s]["class"], b["close"]
    oos, crypto = pd.Timestamp(T["oos_start"], tz="UTC"), cls == "crypto"
    ppy, hor = 365 if crypto else 252, q["crypto_horizon_days" if crypto else "horizon_days"]
    late = recent(b, oos)
    hold, hold2 = (rule_run(late, None, s, cls, cfg, m).loc[oos:] for m in (1.0, T["cost_multiplier"]))
    rows, nav = [], {"hold": (1 + hold).cumprod()}
    for g in lab.SIGNALS:
        x, h = S[g], hor[g]
        y = lab.outcome(b["open"], c, h)
        w = (x == 1).astype(float)
        r1, r2 = (rule_run(late, w.reindex(late["close"].index), s, cls, cfg, m).loc[oos:] for m in (1.0, T["cost_multiplier"]))
        nav[g] = (1 + r1).cumprod()
        rows.append({"asset": s, "signal": g, "horizon": h, **lab.split(y, x, h, oos), "now": lab.after_state(y, x, oos),
                     "sharpe": sharpe(r1, ppy), "sharpe2x": sharpe(r2, ppy), "hold_sharpe": sharpe(hold2, ppy),
                     "max_dd": max_dd(r1), "hold_dd": max_dd(hold), "in_market": float(w.loc[oos:].mean()),
                     "sr_per_period": float(r1.mean() / r1.std(ddof=1)) if r1.std(ddof=1) > 0 else None, "ppy": ppy})
    week = None
    if scen:
        week, _ = scenarios.forecast(s, q["assets"][s]["name"], c, scen["horizon"]["crypto" if crypto else "default"], scen, False,
                                     "crypto" if crypto else "index")
    return {"rows": rows, "nav": nav, "turbulence": lab.turbulence(c, ppy, oos), "week": week}


def study(B: dict[str, dict[str, pd.Series]], cfg: dict[str, Any], q: dict[str, Any], scen: dict[str, Any] | None = None,
          workers: int = 1) -> dict[str, Any]:
    """States, all tests with grades, pooled tests and rule returns. `workers` changes speed, not results."""
    crypto = {s for s, a in q["assets"].items() if a["class"] == "crypto"}
    S = lab.all_states({s: b["close"] for s, b in B.items()}, crypto, q)
    args = [(s, b, S[s], cfg, q, scen) for s, b in B.items()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            jobs = dict(zip(B, ex.map(asset_job, *zip(*args))))
    else:
        jobs = {a[0]: asset_job(*a) for a in args}
    rows = [r for j in jobs.values() for r in j["rows"]]
    lab.grade(rows, q["test"])
    close, open_ = ({s: b[k] for s, b in B.items()} for k in ("close", "open"))
    hor = {s: q["crypto_horizon_days" if s in crypto else "horizon_days"] for s in B}
    oos = pd.Timestamp(q["test"]["oos_start"], tz="UTC")
    pool = {g: lab.pooled(S, close, open_, g, {s: hor[s][g] for s in B}, oos) for g in lab.SIGNALS}
    ok = lab.benjamini_hochberg([p["test"]["p"] for p in pool.values()], q["test"]["fdr_q"])
    for p, k in zip(pool.values(), ok):
        p["supported"] = bool(k and p["dev"]["slope"] > 0)
    return {"states": S, "tests": rows, "pooled": pool, "nav": {s: j["nav"] for s, j in jobs.items()}, "jobs": jobs}


def correlations(B: dict[str, dict[str, pd.Series]], names: dict[str, str], n: int) -> dict[str, Any]:
    """Correlation of log returns on days when every asset has a close, now and one window earlier."""
    r = np.log(pd.concat({names[s]: b["close"] for s, b in B.items()}, axis=1, sort=True).dropna()).diff().dropna()
    now, old = r.iloc[-n:].corr(), r.iloc[-2 * n:-n].corr()
    iu = np.triu_indices(len(now), 1)
    ev = np.sort(np.linalg.eigvalsh(now.to_numpy()))[::-1]
    return {"names": list(now), "now": now.round(3).to_numpy().tolist(), "avg": float(now.to_numpy()[iu].mean()),
            "avg_old": float(old.to_numpy()[iu].mean()), "top2": float(ev[:2].sum() / ev.sum()),
            "bets": float(np.exp(-np.sum(ev / ev.sum() * np.log(ev / ev.sum()))))}


def asset_view(s: str, b: dict[str, pd.Series], R: dict[str, Any], q: dict[str, Any], oos: pd.Timestamp) -> dict[str, Any]:
    """Current numbers for one asset: levels, volatility, regime and risk."""
    meta, c = q["assets"][s], b["close"]
    ppy, Z = 365 if meta["class"] == "crypto" else 252, q["sizing"]
    vol = lab.volatility_models(c, q, ppy, oos)
    var, reg, tur = lab.filtered_var(vol, q, oos), lab.rule_regime(c, q["regime"]), R["jobs"][s]["turbulence"]
    ma, sg = c.rolling(q["signals"]["trend"]["slow"]).mean(), q["signals"]
    hi, lo = c.rolling(sg["breakout"]["entry"]).max(), c.rolling(sg["breakout"]["entry"]).min()
    lo20, hi20 = c.rolling(sg["breakout"]["exit"]).min(), c.rolling(sg["breakout"]["exit"]).max()
    a = float(lab.atr(b["high"], b["low"], c, Z["atr_bars"]).iloc[-1])
    px, v = float(c.iloc[-1]), float(vol["annual"].iloc[-1])
    vp = lab.vol_percentile(vol["annual"], q["volatility"]["regime_window_years"], ppy)
    wk, mo = (5, 21) if ppy == 252 else (7, 30)
    st = {g: float(R["states"][s][g].iloc[-1]) for g in lab.SIGNALS}
    d = sum(st[g] for g in DIRECTION)
    ahead = {g: next(r for r in R["tests"] if r["asset"] == s and r["signal"] == g) for g in lab.SIGNALS}
    size, stop = min(1.0, Z["target_vol"] / v), Z["stop_atr"] * a
    return {"symbol": s, "name": meta["name"], "dec": meta["dec"], "class": meta["class"], "ppy": ppy,
            "date": f"{c.index[-1]:%Y-%m-%d}", "price": px, "d1": px / c.iloc[-2] - 1, "w1": px / c.iloc[-1 - wk] - 1,
            "m1": px / c.iloc[-1 - mo] - 1, "y1": px / c.iloc[-1 - ppy] - 1, "dd": px / float(c.max()) - 1,
            "states": st, "lean": "Up" if d >= 2 else "Down" if d <= -2 else "Mixed",
            "grades": {g: r["grade"] for g, r in ahead.items()}, "ma200": float(ma.iloc[-1]), "vs_ma": px / float(ma.iloc[-1]) - 1,
            "hi55": float(hi.iloc[-1]), "lo55": float(lo.iloc[-1]), "lo20": float(lo20.iloc[-1]), "hi20": float(hi20.iloc[-1]),
            "mom": float(lab.momentum_t(c, sg["momentum"], ppy).iloc[-1]), "z": float(lab.zscore(c, sg["stretch"]["window"]).iloc[-1]),
            "vol": v, "vol_pct": vp, "vol_model": vol["model"], "vol_bias": vol["bias"], "vol_loss": vol["loss_test"],
            "vol_dm": vol["dm_t"], "garch": vol["garch"], "regime": str(reg.iloc[-1]),
            "turbulent": None if tur is None else {"p": float(tur["p"].iloc[-1]), **{k: tur[k] for k in (
                "vol_calm", "vol_turbulent", "share", "mean_days")}},
            "var": var["var"], "es": var["es"], "var_test": var["test"], "atr": a, "size": size, "stop": px - stop,
            "stop_pct": stop / px, "loss_at_stop": size * stop / px,
            "_series": {"c": c, "ma": ma, "ma50": c.rolling(sg["trend"]["fast"]).mean(), "hi": hi.shift(1), "lo": lo.shift(1),
                        "vol": vol["annual"].iloc[:-1], "turb": None if tur is None else tur["p"],
                        "z": lab.zscore(c, sg["stretch"]["window"])}}


def decide(v: dict[str, Any], action: str, reason: str) -> dict[str, str]:
    """WAIT without a tested signal that points up, NO TRADE when the risk engine blocks one."""
    good = [g for g in lab.SIGNALS if v["grades"][g] == "Supported"]
    longs, shorts = [g for g in good if v["states"][g] > 0], [g for g in good if v["states"][g] < 0]
    join = lambda x: " and ".join(NAMES[g].lower() for g in x)
    if shorts:
        return {"call": "AVOID", "why": f"The {join(shorts)} signal passed the tests here and it points down."}
    if longs and action == "VETO":
        return {"call": "NO TRADE", "why": f"The {join(longs)} signal passed the tests and points up, but the risk engine blocks it: {reason}"}
    if longs:
        return {"call": "CANDIDATE", "why": f"The {join(longs)} signal passed the tests and points up, and the risk engine returned {action}."}
    if good:
        return {"call": "WAIT", "why": f"The {join(good)} signal passed the tests here but is neutral now."}
    return {"call": "WAIT", "why": "No signal passed the tests on this asset."}


def insight(v: dict[str, Any], tests: list[dict[str, Any]]) -> dict[str, Any]:
    """Plain-language reading built only from computed values."""
    n, dec, st = v["name"], v["dec"], v["states"]
    side = "above" if v["vs_ma"] > 0 else "below"
    head = f"{n}: " + {"Up": "uptrend", "Down": "downtrend", "Mixed": "no clear direction"}[v["lean"]]
    if st["stretch"] or abs(v["z"]) >= 2:
        head += ", stretched " + ("up" if v["z"] > 0 else "down")
    if v["vol_pct"] >= 0.8:
        head += ", unusually high volatility"
    see = (f"Price is {pct(abs(v['vs_ma']))} {side} its 200-day average and {pct(abs(v['dd']))} below its highest close. "
           f"It moved {pct(v['m1'], 1, True)} in a month and {pct(v['y1'], 1, True)} in a year.")
    mine = {t["signal"]: t for t in tests if t["asset"] == v["symbol"]}
    rank = {"Supported": 3, "Weak": 2, "No evidence": 1, "Too few cases": 0}
    on = [g for g in lab.SIGNALS if st[g] and np.isfinite(st[g])]
    if on:
        g = max(on, key=lambda g: (rank[mine[g]["grade"]], mine[g]["test"]["t"] if np.isfinite(mine[g]["test"]["t"]) else -9))
        t, a = mine[g], mine[g]["now"]
        unit = "days" if v["ppy"] == 365 else "trading days"
        ev = (f"When {NAMES[g].lower()} pointed {'up' if st[g] > 0 else 'down'} since 2021, the next {t['horizon']} {unit} averaged "
              f"{pct(a['mean'], 1, True)}, against {pct(a['all_mean'], 1, True)} over all days. Grade: {t['grade'].lower()}.")
    else:
        ev = "No signal is active, so there is nothing to act on."
    if st["trend"] > 0 or (st["trend"] == 0 and v["vs_ma"] > 0):
        chg = f"The reading weakens on a close below {num(v['ma200'], dec)} (200-day average) or {num(v['lo20'], dec)} (20-day low)."
    else:
        chg = f"The reading improves on a close above {num(v['hi55'], dec)} (55-day high) or {num(v['ma200'], dec)} (200-day average)."
    risk = (f"One day in 20 should lose more than {pct(v['var'])}. On days that bad or worse (1 in 40), the average loss is {pct(v['es'])}. "
            f"Volatility is {pct(v['vol'], 0)} a year.")
    return {"headline": head + ".", "see": see, "evidence": ev, "change": chg, "risk": risk}


def findings(views: list[dict[str, Any]], R: dict[str, Any], corr: dict[str, Any], q: dict[str, Any]) -> list[dict[str, str]]:
    """Cross-asset readings. Each has the number, its evidence and how to use it."""
    T, n, out = R["tests"], len(views), []
    good = [t for t in T if t["grade"] == "Supported"]
    low = sum(t["test"]["p"] < q["test"]["weak_p"] for t in T)
    name = {v["symbol"]: v["name"] for v in views}
    out.append({"title": f"{len(good)} of {len(T)} direction signals passed", "skill": "quantitative-backtesting",
                "text": f"{low} had p below {q['test']['weak_p']:.2f} after 2021. Luck alone would give about {len(T) * q['test']['weak_p']:.1f}. "
                        "So the trend and momentum readings below describe the market. They do not predict it.",
                "use": ("Act only on: " + ", ".join(f"{name[t['asset']]} {NAMES[t['signal']].lower()}" for t in good) + ".") if good
                else "Do not open a position because a chart signal turned up or down."})
    hot = [v for v in views if v["vol_pct"] >= q["volatility"]["high"]]
    big, small = max(views, key=lambda v: v["vol"]), min(views, key=lambda v: v["vol"])
    out.append({"title": f"Volatility is high in {len(hot)} of {n} assets", "skill": "volatility-modelling",
                "text": f"These are in the top fifth of their own five-year range: {', '.join(v['name'] for v in hot) or 'none'}. "
                        f"{big['name']} moves about {big['vol'] / small['vol']:.0f} times as much as {small['name']}.",
                "use": f"Equal money is not equal risk. For the same {pct(q['sizing']['target_vol'], 0)} yearly risk, the sizes are "
                       + ", ".join(f"{v['name']} {pct(v['size'], 0)}" for v in views if v["symbol"] in ("SPY", "GLD", "BTC-USD")) + "."})
    br, tot = sum(v["var_test"]["breaches"] for v in views), sum(v["var_test"]["n"] for v in views)
    beat, ok = sum(v["vol_dm"] > 1.645 for v in views), sum(v["var_test"]["kupiec_p"] > 0.05 for v in views)
    out.append({"title": "Risk is predictable, unlike direction", "skill": "quantitative-risk-management",
                "text": f"Losses went beyond the daily loss estimate on {pct(br / tot)} of days since 2021. The estimate is built for "
                        f"{pct(1 - q['var']['var_level'], 0)}. The count was close enough for {ok} of {n} assets. The volatility forecast clearly beat a "
                        f"21-day average for {beat} of {n}.",
                "use": "Use the volatility, loss and stop-distance numbers to size risk. They have a tested record."})
    s = next((v for v in views if v["symbol"] == "SPY" and v["turbulent"]), None)
    if s:
        t = s["turbulent"]
        on = t["p"] > 0.5
        out.append({"title": f"US stocks are in a {'turbulent' if on else 'calm'} state", "skill": "market-regime-analysis",
                    "text": f"The two-state model gives {pct(t['p'], 0)} to turbulence. Since 2021, S&P 500 volatility was {pct(t['vol_turbulent'], 0)} in "
                            f"turbulent states and {pct(t['vol_calm'], 0)} in calm ones. A turbulent spell lasted {t['mean_days']:.0f} trading days on average.",
                    "use": "Expect larger daily moves in both directions, so use smaller sizes and wider stops." if on
                    else "Normal-sized moves are more likely. The state can flip within days."})
    C, k = np.array(corr["now"]), corr["names"]
    iu = np.triu_indices(len(k), 1)
    j = int(np.argmax(C[iu]))
    a, b = k[iu[0][j]], k[iu[1][j]]
    out.append({"title": f"{n} assets, about {corr['bets']:.0f} separate bets", "skill": "quantitative-risk-management",
                "text": f"{a} and {b} have a {C[iu][j]:.2f} correlation. The average across all pairs is {corr['avg']:.2f}, "
                        f"{'up from' if corr['avg'] > corr['avg_old'] else 'against'} {corr['avg_old']:.2f} one quarter earlier.",
                "use": f"Holding {a} and {b} together adds size more than diversification."})
    weak = [t for t in T if t["grade"] == "Weak"]
    if weak:
        z = ", ".join(f"{name[t['asset']]} {NAMES[t['signal']].lower()}" for t in weak)
        live = [t for t in weak if t["now"]["state"] > 0]
        out.append({"title": f"Closest to evidence: {' and '.join(dict.fromkeys(name[t['asset']] for t in weak))}", "skill": "momentum-strategies",
                    "text": f"Graded weak: {z}. The rule's Sharpe ratio after double costs was "
                            + " and ".join(f"{t['sharpe2x']:.2f}" for t in weak) + f", against {weak[0]['hold_sharpe']:.2f} for holding the asset.",
                    "use": ("It points up now, but weak evidence is not enough to trade." if live else
                            "Watch it. None of these points up now, so there is no entry even on weak evidence.")})
    return out


def build(B: dict[str, dict[str, pd.Series]], cfg: dict[str, Any], q: dict[str, Any], engine, notes: list[str],
          scen: dict[str, Any] | None = None, workers: int = 1) -> dict[str, Any]:
    oos = pd.Timestamp(q["test"]["oos_start"], tz="UTC")
    R = study(B, cfg, q, scen, workers)
    views = [asset_view(s, b, R, q, oos) for s, b in B.items()]
    for v in views:
        s, w = v["symbol"], pd.Series({v["symbol"]: v["size"]})
        ret = B[s]["close"].pct_change(fill_method=None).iloc[-252:].to_frame()
        ret.columns = [s]
        dec = engine.review(B[s]["close"].index[-1], w, {"nav": [cfg["backtest"]["initial_capital"]], "asset_returns": ret, "ppy": v["ppy"]})
        v["risk_action"], v["risk_reason"] = dec.action, "; ".join(dec.reasons).removeprefix("VETO: ")
        if engine.limits is None:
            v["risk_reason"] = "no risk limits file exists."
        v["decision"] = decide(v, dec.action, v["risk_reason"])
        v["insight"] = insight(v, R["tests"])
        v["week"] = R["jobs"][s]["week"]
    corr = correlations(B, {s: a["name"] for s, a in q["assets"].items()}, q["correlation_bars"])
    return {"findings": findings(views, R, corr, q), "assets": views, "tests": R["tests"], "pooled": R["pooled"], "nav": R["nav"], "states": R["states"],
            "corr": corr, "notes": notes}


def trial_records(d: dict[str, Any], cfg: dict[str, Any], q: dict[str, Any], data_hash: str) -> list[dict[str, Any]]:
    from ..research.trials import make_trial
    out = []
    for r in d["tests"]:
        if r["sr_per_period"] is None:
            continue
        out.append(make_trial(
            source="insights", strategy=f"signal_{r['signal']}", universe=[r["asset"]],
            params={**q["signals"][r["signal"]], "horizon": r["horizon"], "rule": "long when +1, else cash"},
            segment=f"OOS {q['test']['oos_start']}..", date_range=[q["test"]["oos_start"], next(
                v["date"] for v in d["assets"] if v["symbol"] == r["asset"])],
            benchmark="buy-and-hold of the asset", hypothesis="research/signal_insights/PREREGISTRATION.md",
            test_results={"dev": r["dev"], "test": r["test"], "episodes": r["episodes"]}, classification=r["grade"],
            metrics={"sr_per_period": r["sr_per_period"], "ppy": r["ppy"], "oos_sharpe_ann": r["sharpe"],
                     "oos_stress_sharpe_ann": r["sharpe2x"]}, cfg=q, data_hash=data_hash))
    return out
