"""Forecasts, decisions and the forecast record. Rules: research/forecasting/PREREGISTRATION.md.

`study` tests every model (slow, cached by the caller). `publish` turns it into today's forecasts and
decisions. `save` and `settle` keep the append-only record of forecasts and outcomes."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cqti.data.calendars import expected_sessions, session_close_utc
from models import forecasting as fc

from ..research.signal_lab import atr
from ..research.stats import benjamini_hochberg, hac_lags, hac_ols
from . import scenarios
from .events import REACTION

LABEL = {"momentum": "12-month momentum", "ma_trend": "Moving averages", "breakout": "Breakout range", "persistence": "3-month persistence",
         "zscore": "20-day z-score", "bollinger": "Bollinger band", "rsi": "RSI", "reversal": "5-day reversal", "markov": "Markov volatility state",
         "logistic": "Logistic regression", "ridge": "Ridge regression", "boosting": "Gradient boosting", "macro": "Macro logistic",
         "ens_equal": "Equal-weight ensemble", "ens_performance": "Performance-weighted ensemble", "ens_regime": "Regime-weighted ensemble",
         "ens_calibrated": "Calibrated ensemble", "ens_vol": "Volatility-adjusted ensemble", "history": "Volatility-scaled history"}
GROUP = {**dict.fromkeys(("momentum", "ma_trend", "breakout", "persistence"), "Trend"),
         **dict.fromkeys(("zscore", "bollinger", "rsi", "reversal"), "Mean reversion"),
         **dict.fromkeys(("markov", "logistic", "ridge", "boosting"), "Statistical"), "macro": "Macro",
         **dict.fromkeys(fc.ENSEMBLES, "Ensemble"), "history": "Benchmark"}


# ------------------------------------------------------------------ macro features
def macro_features(close: pd.DataFrame, data: dict[str, Any]) -> pd.DataFrame:
    """Daily macro frame, each series moved to the day it was typically public. Latest vintage, so revisions leak slightly.

    Payrolls (heavily revised) and consensus surprises (no point-in-time history) are left out."""
    days = pd.date_range(close.index[0], close.index[-1], freq="D")

    def put(s: pd.Series | None, lag: int) -> pd.Series:
        if s is None or not len(s):
            return pd.Series(np.nan, index=days)
        s = s.dropna().copy()
        s.index = (s.index if s.index.tz else s.index.tz_localize("UTC")) + pd.Timedelta(days=lag)
        s = s[~s.index.duplicated(keep="last")]
        return s.reindex(s.index.union(days)).ffill(limit=120).reindex(days)
    get, px = data.get, {k: close[k].dropna() for k in ("^VIX", "DX-Y.NYB", "HYG", "IEF") if k in close}
    fed = None if get("DFEDTARU") is None or get("DFEDTARL") is None else (data["DFEDTARU"] + data["DFEDTARL"]) / 2
    y2, y10, be, ff = put(get("DGS2"), 1), put(get("DGS10"), 1), put(get("T10YIE"), 1), put(fed, 1)
    cpi, un, cl = get("CPILFESL"), get("UNRATE"), get("ICSA")
    vix = np.log(px["^VIX"]) if "^VIX" in px else None
    cr = np.log(px["HYG"] / px["IEF"]).dropna() if {"HYG", "IEF"} <= px.keys() else None
    usd = np.log(px["DX-Y.NYB"]) if "DX-Y.NYB" in px else None
    d = lambda s, n: None if s is None else s.diff(n)
    liq = None
    if all(get(k) is not None for k in ("WALCL", "WTREGEN", "RRPONTSYD")):
        w = pd.concat([data["WALCL"] / 1e3, data["WTREGEN"] / 1e3, data["RRPONTSYD"].reindex(data["WALCL"].index, method="ffill", limit=5)], axis=1)
        net = (w.iloc[:, 0] - w.iloc[:, 1] - w.iloc[:, 2].fillna(0)).dropna()
        liq = np.log(net).diff(13)
    infl = None if cpi is None else 100 * ((cpi / cpi.shift(3)) ** 4 - cpi / cpi.shift(12))
    return pd.DataFrame({
        "m_rates_expected": y2 - ff, "m_rates_expected_chg": (y2 - ff).diff(28), "m_curve": y10 - y2, "m_yield_chg": y10.diff(28),
        "m_breakeven_chg": be.diff(28), "m_dollar": put(d(usd, 60), 0), "m_vix": put(vix, 0), "m_vix_chg": put(d(vix, 5), 0),
        "m_credit": put(d(cr, 20), 0), "m_inflation": put(infl, 50), "m_unemployment": put(d(un, 3), 40),
        "m_claims": put(None if cl is None else np.log(cl.rolling(4).mean() / cl.rolling(26).mean()), 7), "m_liquidity": put(liq, 3)})


# ------------------------------------------------------------------ study
def _one(*args: Any) -> dict[str, Any]:
    """One market with one numeric thread, so parallel markets do not compete for cores."""
    with threadpool_limits(1):
        return _asset(*args)


def _asset(sym: str, meta: dict[str, Any], s: pd.Series, bars: dict[str, pd.Series], macro: pd.DataFrame, cfg: dict[str, Any],
           costs: dict[str, Any]) -> dict[str, Any]:
    crypto, yld = meta["class"] == "crypto", meta.get("unit") == "yield"
    ppy, hs, D = 365 if crypto else 252, cfg["horizons"]["crypto" if crypto else "default"], cfg["distribution"]
    lam, cut = cfg["features"]["ewma_lambda"], pd.Timestamp(cfg["walk_forward"]["test_start"], tz="UTC")
    s = s.dropna()
    m = s.astype(float) if yld else np.log(s)
    X = pd.concat([fc.features(m, ppy, cfg["features"]), macro.reindex(m.index, method="ffill", limit=5)], axis=1)
    X["turbulent"] = fc.turbulence(m, cut)
    reg, runs, rep, scores = fc.regimes(m, ppy, cfg["regime"]), [], {}, {}
    for h in hs:
        R = fc.replay(m, h, D, lam)
        scores[h] = fc.replay_scores(R, D, cut) | {"touch": fc.touch_replay(m, h, D, lam, cut), "direction": fc.direction_replay(m, h, D, lam, cut)}
        runs.append(fc.study_horizon(m, X, reg, bars["open"], h, meta, cfg, costs, ppy, R["p_up"]))
        if h == hs[cfg["main"]]:
            d = R.dropna().iloc[::-h][:60][::-1]                       # non-overlapping weeks for the replay chart
            move = (lambda z: z * d["sd"]) if yld else (lambda z: np.expm1(z * d["sd"]))
            rep = {"dates": [f"{t:%Y-%m-%d}" for t in d.index], "actual": move(d["z"]).tolist(), "mid": move(d["mid"]).tolist(),
                   "lo": move(d["lo0.8"]).tolist(), "hi": move(d["hi0.8"]).tolist()}
    return {"symbol": sym, "m": m, "regimes": reg, "runs": runs, "replay": rep, "scores": scores, "ppy": ppy, "horizons": hs, "bars": bars}


def regime_table(A: dict[str, dict[str, Any]], i: int) -> list[dict[str, Any]]:
    """Log-loss gain of each model within each regime in the test period, averaged over markets by date."""
    out = []
    for k in fc.CANDIDATES:
        for r in (*fc.TRENDS, "high", "low"):
            parts = [a["runs"][i]["regime_gain"][f"{k}|{r}"].dropna().rename(s) for s, a in A.items() if a["runs"][i]["rows"]]
            d = pd.concat(parts, axis=1, sort=True).mean(axis=1).dropna() if parts else pd.Series(dtype=float)
            h = max(a["runs"][i]["horizon"] for a in A.values())
            if len(d) < 60 or d.std() < 1e-12:
                continue
            res, _ = hac_ols(d.to_numpy(), np.ones(len(d)), max(h - 1, hac_lags(len(d))))
            out.append({"model": k, "regime": r, "gain": float(d.mean()), "t": float(res.tvalues[0]), "n": len(d)})
    return out


def study(prices: dict[str, pd.Series], bars: dict[str, dict[str, pd.Series]], macro: pd.DataFrame, cfg: dict[str, Any], costs: dict[str, Any],
          workers: int = 1) -> dict[str, Any]:
    """Every model on every market and horizon. `workers` changes speed, not results."""
    syms = [s for s in cfg["assets"] if s in prices and cfg["assets"][s]["trade"] in bars]
    args = [(s, cfg["assets"][s], prices[s], bars[cfg["assets"][s]["trade"]], macro, cfg, costs) for s in syms]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            A = dict(zip(syms, ex.map(_one, *zip(*args))))
    else:
        A = {a[0]: _one(*a) for a in args}
    fc.grade({s: a["runs"] for s, a in A.items()}, cfg["support"], benjamini_hochberg)
    i = cfg["main"]
    pairs = [a["runs"][i] for a in A.values() if a["runs"][i]["rows"]]
    cal = {}
    for k in ("history", "selected"):
        d = [r["test_pairs"][[r["selected"] if k == "selected" else k, "y"]].dropna().to_numpy() for r in pairs if k == "history" or r["selected"]]
        if d:
            z = np.concatenate(d)
            cal[k] = fc.calibration(z[:, 0], z[:, 1], 8)[1]
    table = regime_table(A, i)
    for a in A.values():
        for r in a["runs"]:
            for k in ("regime_gain", "net"):                              # `test_pairs` stay for forecast_intel
                r.pop(k, None)
    return {"assets": A, "regime_table": table, "calibration": cal, "version": cfg["version"]}


# ------------------------------------------------------------------ decision
def decide(v: dict[str, Any], runs: list[dict[str, Any]], cfg: dict[str, Any], costs: dict[str, Any], engine: Any, state: dict[str, Any]) -> dict[str, Any]:
    """New position: BUY, SELL, WAIT or NO TRADE. `existing` is the call for someone who already holds it: HOLD or SELL. Never forced.

    WAIT: no tested edge, or one that does not cover double costs. NO TRADE: too little data, or the risk engine blocks it."""
    meta, K, mult = v["meta"], cfg["decision"], cfg["support"]["cost_multiplier"]
    good = [r for r in runs if r["grade"] == "Supported"]
    none = {"entry": None, "stop": None, "target": None, "reward_risk": None, "max_size": 0.0, "existing": "HOLD",
            "existing_why": "No tested model argues for selling. This is not a reason to add."}
    if not good:
        short = {r["grade"] for r in runs} == {"Too little data"}
        why = "There is too little data to test a model." if short else "No model passed the tests at any horizon."
        return none | {"call": "NO TRADE" if short else "WAIT", "why": why, "horizon": v["main"]}
    run = min(good, key=lambda r: next(x for x in r["rows"] if x["model"] == r["selected"])["test"]["p"])
    f, per = v["forecast"][run["horizon"]], meta.get("duration", 1.0) if meta.get("unit") == "yield" else 1.0
    cost = 2 * fc.cost_per_side(meta["class"], costs) * mult
    # yield moves are in percent points: an instrument return is about -duration times the move
    move = f["mean_move"] if meta.get("unit") != "yield" else f["mean_level_change"] / 100 * per
    ret = move * meta["side"]
    side = 1 if ret > 0 else -1
    net = abs(ret) - cost
    base = none | {"horizon": run["horizon"], "model": run["selected"], "expected_net": net}
    if side < 0 and net > 0:
        base |= {"existing": "SELL", "existing_why": f"{LABEL[run['selected']]} passed every test and points down by more than double costs."}
    if net <= 0:
        return base | {"call": "WAIT", "why": f"{LABEL[run['selected']]} passed the tests, but the expected move does not cover double costs."}
    stop, hit = v["stop_pct"], v["bracket"]["long" if side > 0 else "short"]
    if not hit or stop is None:
        return base | {"call": "NO TRADE", "why": "The stop and target cannot be computed from the stored prices."}
    target = K["reward_risk"] * stop
    pay = hit["target_first"] * target - hit["stop_first"] * stop + hit["rest"] - cost
    if pay <= 0:
        return base | {"call": "WAIT", "why": "The expected move is positive, but the stop and target do not pay after double costs.", "bracket_payoff": pay}
    size = min(1.0, K["target_vol"] / v["trade_vol"], K["risk_per_trade"] / stop)
    dec = engine.review(v["date"], pd.Series({meta["trade"]: side * size}), state)
    w = float(dec.weights.abs().sum())
    if dec.action == "VETO" or (w <= 0 and side > 0):
        return base | {"call": "NO TRADE", "why": "The model case is positive, but the risk engine blocks it: " + "; ".join(dec.reasons).removeprefix("VETO: ")}
    px = v["trade_price"]
    return base | {"call": "BUY" if side > 0 else "SELL", "why": f"{LABEL[run['selected']]} passed every test and the payoff is positive after double costs.",
                   "entry": "Next open, if the model still points the same way.", "stop": px * (1 - side * stop), "target": px * (1 + side * target),
                   "reward_risk": K["reward_risk"], "max_size": w, "bracket_payoff": pay, "note": "" if w > 0 else "Only to close an existing position."}


def plan(m: pd.Series, meta: dict[str, Any], stop: float, K: dict[str, Any], channel: int, level: Any) -> dict[str, Any]:
    """Conditional long levels for the traded instrument, in the units of the market shown. Arithmetic, not an approved trade.

    Trigger: a close through the highest (for a yield position, lowest) close of the last `channel` bars. `review` is the stop
    distance from the last close, for someone who already holds the position."""
    s, yld = meta["side"], meta.get("unit") == "yield"
    last = float(m.iloc[-1])
    trig = float(m.iloc[-channel:].max() if s > 0 else m.iloc[-channel:].min())

    def at(base: float, ret: float) -> float:
        """Level where the instrument has returned `ret` from `base`. A bond fund moves about -duration times the yield change."""
        return base + s * 100 * ret / meta["duration"] if yld else level(base + float(np.log1p(s * ret)))
    return {"trigger": level(trig), "target": at(trig, K["reward_risk"] * stop), "invalidation": at(trig, -stop), "review": at(last, -stop),
            "reward_risk": K["reward_risk"], "break_even": 1 / (1 + K["reward_risk"]), "distance": stop, "channel": channel,
            "triggered": bool(abs(last - trig) < 1e-12)}


def publish(st: dict[str, Any], cfg: dict[str, Any], costs: dict[str, Any], engine: Any, capital: float) -> list[dict[str, Any]]:
    """Today's forecast and decision for each market."""
    D, lam, K, out = cfg["distribution"], cfg["features"]["ewma_lambda"], cfg["decision"], []
    for sym, a in st["assets"].items():
        meta, m, hs, ppy = cfg["assets"][sym], a["m"], a["horizons"], a["ppy"]
        yld, cls = meta.get("unit") == "yield", "crypto" if meta["class"] == "crypto" else "index"
        sup = {r["horizon"]: r["now"][r["selected"]] for r in a["runs"] if r["grade"] == "Supported"}
        days = expected_sessions(cls, m.index[-1] + pd.Timedelta(days=1), m.index[-1] + pd.Timedelta(days=45))[:max(hs)]
        path = fc.fan(m, list(range(1, max(hs) + 1)), D, lam, sup or None)
        level = (lambda x: x) if yld else (lambda x: float(np.exp(x)))
        spot, reg = level(float(m.iloc[-1])), a["regimes"].iloc[-1]
        F = {}
        for h in hs:
            if h not in path:
                continue
            p = path[h]
            t = fc.touches(m, h, 1.0, 1.0, D, lam)
            F[h] = {"target": f"{days[h - 1]:%Y-%m-%d}", "p_up": p["p_up"], "p_down": p["p_down"], "direction": p["direction"], "mean_move": p["mean_move"],
                    "mean_level_change": p["mean_level_change"], "median": level(p["q"][0.5]), "volatility": p["sd"],
                    "interval": {f"{lv:g}": [level(p["q"][round((1 - lv) / 2, 4)]), level(p["q"][round((1 + lv) / 2, 4)])] for lv in D["levels"]},
                    "publish": a["scores"][h]["publish"], "source": next((r["selected"] for r in a["runs"] if r["horizon"] == h and h in sup), "history"),
                    "upper": level(float(m.iloc[-1]) + p["sd"]), "lower": level(float(m.iloc[-1]) - p["sd"]), "touch": t}
        b, side = a["bars"], meta["side"]
        tc = b["close"].dropna()
        px = float(tc.iloc[-1])
        rng = float(atr(b["high"], b["low"], b["close"], K["atr_bars"]).dropna().iloc[-1])
        stop = K["stop_atr"] * rng / px
        tm = np.log(tc)
        tsd = float(fc.scaled_moves(tm, 1, lam)[0].iloc[-1])
        br, hm = {}, max(sup, key=lambda h: h) if sup else hs[cfg["main"]]
        for name, up, dn in (("long", K["reward_risk"] * stop, stop), ("short", stop, K["reward_risk"] * stop)):
            q = fc.touches(tm, hm, up / (tsd * np.sqrt(hm)), dn / (tsd * np.sqrt(hm)), D, lam)
            br[name] = q and {"target_first": q["up_first" if name == "long" else "down_first"], "stop_first": q["down_first" if name == "long" else "up_first"],
                              "rest": (1 if name == "long" else -1) * q["rest"] * tsd * np.sqrt(hm) * (1 - q["up_first"] - q["down_first"])}
        lg = np.log1p(K["reward_risk"] * stop), -np.log1p(-stop)
        bars_h = {h: fc.barriers(tm, h, *lg, D, lam, pd.Timestamp(cfg["walk_forward"]["test_start"], tz="UTC")) for h in hs}
        cost = 2 * fc.cost_per_side(meta["class"], costs) * cfg["support"]["cost_multiplier"]
        for q in bars_h.values():
            if q:
                q["payoff"] = q["target_first"] * K["reward_risk"] * stop - q["stop_first"] * stop + q["neither"] * float(np.expm1(q["rest_move"])) - cost
        v = {"barrier": bars_h, "plan": plan(m, meta, stop, K, cfg["features"]["channel"], level), "symbol": sym, "name": meta["name"], "meta": meta, "dec": meta["dec"], "unit": "yield" if yld else "price", "date": f"{m.index[-1]:%Y-%m-%d}",
             "spot": spot, "main": hs[cfg["main"]], "horizons": hs, "forecast": F, "stop_pct": stop, "bracket": br, "trade_price": px,
             "trade_vol": tsd * np.sqrt(ppy), "trade_side": side,
             "regime": {"trend": reg["trend"], "vol": reg["vol"], "strength": float(reg["strength"])},
             "fan": {"dates": [f"{d:%Y-%m-%d}" for d in days], "mid": [level(path[h]["q"][0.5]) for h in path],
                     **{f"{s}{lv:g}": [level(path[h]["q"][round((1 + (1 if s == 'hi' else -1) * lv) / 2, 4)]) for h in path]
                        for lv in D["levels"] for s in ("lo", "hi")}},
             "history": {"dates": [f"{d:%Y-%m-%d}" for d in m.index[-130:]], "y": [level(x) for x in m.iloc[-130:]]},
             "models": {r["horizon"]: {"now": r.get("now", {}), "base": r.get("base_now")} for r in a["runs"]},
             "tests": [{k: r.get(k) for k in ("horizon", "selected", "grade", "checks", "dsr", "pbo", "n_validation", "hold2x", "rows")} for r in a["runs"]],
             "scores": a["scores"], "replay": a["replay"], "ppy": ppy}
        ret = tc.pct_change(fill_method=None).iloc[-252:].to_frame(meta["trade"]).dropna()
        v["decision"] = decide(v, a["runs"], cfg, costs, engine, {"nav": [capital], "asset_returns": ret, "ppy": ppy})
        out.append(v)
    return out


def conclusion(V: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and one sentence. A direction is named only if a Supported model gives one."""
    calls = {c: [v["name"] for v in V if v["decision"]["call"] == c] for c in ("BUY", "SELL", "WAIT", "NO TRADE")}
    tests = [t for v in V for t in v["tests"] if t["selected"]]
    good, weak = ([t for t in tests if t["grade"] == g] for g in ("Supported", "Weak"))
    act = calls["BUY"] + calls["SELL"]
    head = (f"{', '.join(f'{c}: ' + ', '.join(calls[c]) for c in ('BUY', 'SELL') if calls[c])}" if act else
            f"Wait on all {len(V)} markets" if len(calls["WAIT"]) == len(V) else "No new position in any market")
    return {"headline": head, "calls": calls, "tests": len(tests), "supported": len(good), "weak": len(weak),
            "trend": {k: sum(v["regime"]["trend"] == k for v in V) for k in fc.TRENDS}}


# ------------------------------------------------------------------ macro drivers (judgement, kept apart from the models)
# Usual effect of a RISE in the driver on the market. +1 helps, -1 hurts, 0 unclear.
_ORDER = ("^GSPC", "^NDX", "^DJI", "BTC-USD", "ETH-USD", "GC=F", "CL=F", "DX-Y.NYB", "US10Y")
EFFECT = {
    "rates": (-1, -1, -1, -1, -1, -1, 0, 1, 1), "inflation": (-1, -1, -1, -1, -1, 0, 0, 1, 1), "jobs": (1, 1, 1, 0, 0, -1, 1, 1, 1),
    "real": (-1, -1, -1, -1, -1, -1, 0, 1, 1), "dollar": (-1, -1, -1, -1, -1, -1, -1, 1, 0), "liquidity": (1, 1, 1, 1, 1, 0, 0, -1, 0),
    "vol": (-1, -1, -1, -1, -1, 1, -1, 1, -1)}
HOW = {"rates": "Higher expected policy rates raise the return on cash and lower the value of future profits.",
       "inflation": "Faster inflation delays rate cuts. It lifts yields and the dollar.",
       "jobs": "A firm labour market supports earnings and demand, and gives central banks room to stay tight.",
       "real": "Real yields are the hurdle for assets that pay late or pay nothing.",
       "dollar": "A stronger dollar tightens conditions abroad and weighs on goods priced in dollars.",
       "liquidity": "More cash in the banking system eases funding for risky positions.",
       "vol": "Higher volatility makes funds cut position sizes."}


def drivers(F: dict[str, float], rows: dict[str, Any]) -> list[dict[str, Any]]:
    """Observed direction of each macro driver. Cut-offs separate a move from noise and are assumptions."""
    g = lambda k: F.get(k, float("nan"))
    vix, usd = rows.get("^VIX", {}), rows.get("DX-Y.NYB", {})
    spec = [("rates", "Rate expectations", g("y2_m1"), 10, "2-year yield {:+.0f} bp in a month"),
            ("inflation", "Inflation trend", g("core_cpi_ann3") - g("core_cpi_yoy"), 0.3, "core CPI, 3-month pace {:+.1f} points against the yearly rate"),
            ("jobs", "Labour market", -g("claims_chg28"), 8, "jobless claims {:+.0f}k in four weeks"),
            ("real", "Real yields", g("real10_m1"), 10, "10-year real yield {:+.0f} bp in a month"),
            ("dollar", "Dollar", usd.get("m1", float("nan")), 1.0, "dollar index {:+.1f}% in a month"),
            ("liquidity", "Liquidity", g("net_liquidity_chg91"), 50, "Fed net liquidity {:+.0f} billion dollars in three months"),
            ("vol", "Market volatility", vix.get("w1", float("nan")), 10, "VIX {:+.0f}% in a week")]
    out = []
    for k, name, x, cut, text in spec:
        if not np.isfinite(x):
            continue
        d = int(x > cut) - int(x < -cut)
        out.append({"key": k, "name": name, "direction": d, "observed": text.format(-x if k == "jobs" else x).replace("-", "\u2212").replace("2\u2212year", "2-year")
                    .replace("10\u2212year", "10-year").replace("3\u2212month", "3-month"), "how": HOW[k],
                    "effect": {s: d * e for s, e in zip(_ORDER, EFFECT[k])}})
    return out


EVENT_COL = {"^GSPC": 0, "^NDX": 0, "^DJI": 0, "US10Y": 1, "DX-Y.NYB": 2, "GC=F": 3, "CL=F": 4, "BTC-USD": 5, "ETH-USD": 5}


def cases(sym: str, f: dict[str, Any], drv: list[dict[str, Any]], ahead: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Assumptions, catalysts and invalidation of the three scenarios, from the driver table and the calendar (judgement)."""
    key = {d["key"]: d for d in drv}
    good = [d["name"].lower() + (" up" if EFFECT[k][_ORDER.index(sym)] > 0 else " down") for k, d in key.items() if EFFECT[k][_ORDER.index(sym)]]
    flip = lambda xs: [x[:-3] + " down" if x.endswith(" up") else x[:-5] + " up" for x in xs]
    end = pd.Timestamp(f["target"], tz="UTC") + pd.Timedelta(days=1)
    up, down = [], []
    for e in ahead:
        if e["time"] > end or e["kind"] not in REACTION:
            continue
        word, sign = REACTION[e["kind"]][0].lower(), REACTION[e["kind"]][1 + EVENT_COL[sym]]
        if sign in "+-":
            (up if sign == "+" else down).append(f"{e['name']}: {word}")
            (down if sign == "+" else up).append(f"{e['name']}: {'not' if word.endswith('er') else 'no'} {word}")
    cat = lambda xs: "; ".join(dict.fromkeys(xs[:2])) or "No major release in the window moves this market in a usual direction"
    lo, hi = f["lower_label"], f["upper_label"]
    return {"bull": {"assume": ", ".join(good[:3]).capitalize(), "catalyst": cat(up), "wrong": f"A close back below the {hi}"},
            "base": {"assume": "Drivers stay mixed and volatility stays near today's level", "catalyst": "Releases close to expectations",
                     "wrong": f"A close above the {hi} or below the {lo}"},
            "bear": {"assume": ", ".join(flip(good[:3])).capitalize(), "catalyst": cat(down), "wrong": f"A close back above the {lo}"}}


# ------------------------------------------------------------------ forecast record
def save(path: Path, V: list[dict[str, Any]], version: str, now: pd.Timestamp, band: float | None = None,
         costs: dict[str, float] | None = None) -> int:
    """Append today's forecasts once per market, date and horizon. A forecast whose target close has passed is refused."""
    rows = []
    for v in V:
        cls = "crypto" if v["meta"]["class"] == "crypto" else "index"
        for h, f in v["forecast"].items():
            due = session_close_utc(pd.Series([pd.Timestamp(f["target"], tz="UTC")]), cls).iloc[0]
            if now >= due:
                continue
            rows.append({"recorded_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}", "symbol": v["symbol"], "made_on": v["date"], "horizon": int(h), "target": f["target"],
                         "spot": v["spot"], "unit": v["unit"], "p_up": round(f["p_up"], 6), "expected_move": round(f["mean_move"] if v["unit"] == "price" else f["mean_level_change"], 8),
                         "median": f["median"], "interval": f["interval"], "published_intervals": f["publish"], "source": f["source"], "model_version": version,
                         "regime": f"{v['regime']['trend']}, {v['regime']['vol']} volatility", "decision": v["decision"]["call"], "existing": v["decision"].get("existing"),
                         "direction": f.get("direction"), "neutral_band": band, "barrier": {k: q[k] for k in ("target_first", "stop_first", "neither")} if (q := (v.get("barrier") or {}).get(h)) else None,
                         "stop_pct": v.get("stop_pct"), "decision_horizon": v["decision"].get("horizon"), "duration": v["meta"].get("duration"),
                         "round_trip_cost": (costs or {}).get(v["symbol"])})
    return scenarios.append(path, rows, ("symbol", "made_on", "horizon"))


def settle(path: Path, outcomes: Path, prices: dict[str, pd.Series], now: pd.Timestamp, write: bool) -> dict[str, Any]:
    """Match matured forecasts with the first stored close of their target day. Outcomes are appended once and never changed."""
    led, have = scenarios.read_ledger(path), {(r["symbol"], r["made_on"], r["horizon"]) for r in scenarios.read_ledger(outcomes)}
    new = []
    for r in led:
        k, s = (r["symbol"], r["made_on"], r["horizon"]), prices.get(r["symbol"])
        if k in have or s is None:
            continue
        x = s.dropna()
        x = x[x.index == pd.Timestamp(r["target"], tz="UTC")]
        if len(x):
            new.append({"symbol": k[0], "made_on": k[1], "horizon": k[2], "actual": float(x.iloc[0]), "settled_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}"})
    if write and new:
        scenarios.append(outcomes, new, ("symbol", "made_on", "horizon"))
    act = {(r["symbol"], r["made_on"], r["horizon"]): r["actual"] for r in [*scenarios.read_ledger(outcomes), *new]}
    keep = ("recorded_utc", "symbol", "made_on", "horizon", "target", "spot", "unit", "p_up", "direction", "median", "model_version", "source", "decision", "existing")
    log = [{k: r.get(k) for k in keep} | {"range80": r["interval"].get("0.8"), "actual": act.get((r["symbol"], r["made_on"], r["horizon"]))} for r in led]
    return {"log": log} | score([r | {"actual": act[k]} for r in led if (k := (r["symbol"], r["made_on"], r["horizon"])) in act], len(led),
                 min((r["target"] for r in led if (r["symbol"], r["made_on"], r["horizon"]) not in act), default=None))


def score(done: list[dict[str, Any]], recorded: int, nxt: str | None) -> dict[str, Any]:
    """Live record: direction, error, interval coverage and probability scores, in total, by horizon and by regime."""
    def block(R: list[dict[str, Any]]) -> dict[str, Any]:
        y = np.array([r["actual"] > r["spot"] for r in R], dtype=float)
        p = np.array([r["p_up"] for r in R])
        rel = np.array([1.0 if r["unit"] == "yield" else r["spot"] for r in R])
        q = np.clip(p, 1e-6, 1 - 1e-6)
        a, md, sp = (np.array([r[k] for r in R], dtype=float) for k in ("actual", "median", "spot"))
        return {"n": len(R), "accuracy": float(((p > .5) == (y > 0)).mean()), "always_up": float(y.mean()), "brier": float(((p - y) ** 2).mean()),
                "log_loss": float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()), "calibration_gap": float(p.mean() - y.mean()),
                "mean_error": float((np.abs(a - md) / rel).mean()), "no_change_error": float((np.abs(a - sp) / rel).mean()),
                "coverage": {k: float(np.mean([r["interval"][k][0] <= r["actual"] <= r["interval"][k][1] for r in R])) for k in R[0]["interval"]}}
    def trades(R: list[dict[str, Any]]) -> dict[str, Any]:
        """Net result of BUY and SELL calls at their own horizon. A bond-yield call earns -duration times the yield change."""
        T = sorted((r for r in R if r["decision"] in ("BUY", "SELL") and r.get("round_trip_cost") is not None and r["horizon"] == r.get("decision_horizon")), key=lambda r: r["target"])
        if not T:
            return {"n": 0}
        raw = [(-r["duration"] * (r["actual"] - r["spot"]) / 100 if r["unit"] == "yield" else r["actual"] / r["spot"] - 1) for r in T]
        x = np.array([(1 if r["decision"] == "BUY" else -1) * g - r["round_trip_cost"] for r, g in zip(T, raw)])
        eq, year = np.r_[1.0, np.cumprod(1 + x)], (365 if T[0]["horizon"] in (7, 14, 30) else 252) / T[0]["horizon"]
        return {"n": len(x), "expectancy": float(x.mean()), "win_rate": float((x > 0).mean()), "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()),
                "sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(year)) if len(x) > 2 and x.std() > 0 else float("nan")}
    by = lambda key: {k: block([r for r in done if r[key] == k]) for k in dict.fromkeys(r[key] for r in done)}
    out = {"recorded": recorded, "scored": len(done), "pending": recorded - len(done), "next": nxt}
    return out | ({"all": block(done), "by_horizon": by("horizon"), "by_regime": by("regime"), "trades": trades(done), "rows": done[-60:]} if done else {})


def trial_records(V: list[dict[str, Any]], cfg: dict[str, Any], data_hash: str) -> list[dict[str, Any]]:
    """One register record for every model, market and horizon, passed or not."""
    from ..research.trials import make_trial
    out, cut = [], cfg["walk_forward"]["test_start"]
    for v in V:
        for t in v["tests"]:
            for r in t["rows"] or []:
                if r["model"] == "history" or not np.isfinite(r["money2x"]["sr"]):
                    continue
                first = r["model"] == t["selected"]
                out.append(make_trial(
                    source="forecasting", strategy=f"forecast_{r['model']}", universe=[v["symbol"]], params={"horizon": t["horizon"], "version": cfg["version"]},
                    segment=f"OOS {cut}..", date_range=[cut, v["date"]], benchmark="base rate; buy-and-hold", hypothesis="research/forecasting/PREREGISTRATION.md",
                    test_results={"validation_gain": r["validation"].get("gain"), "test_gain": r["test"].get("gain"), "test_p": r["test"].get("p"), "selected": first},
                    classification=t["grade"] if first else "Exploratory",
                    metrics={"sr_per_period": r["money2x"]["sr"], "ppy": v["ppy"], "oos_stress_sharpe_ann": r["money2x"]["sharpe"]}, cfg=cfg, data_hash=data_hash))
    return out
