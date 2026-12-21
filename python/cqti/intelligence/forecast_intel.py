"""Measurement of the published forecasts: calibration, barriers, attribution, events and the path of each forecast.

Rules: research/forecasting/VALIDATION_PLAN.md. Nothing here changes a forecast, a grade, a decision or a ledger row.
`study` is slow and cached by the caller. `today` adds what depends on the calendar and the ledger."""
from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cqti.data.calendars import expected_sessions
from models import attribution, calibration as cal, event_study as ev, first_passage as fp, forecasting as fc

from ..research.signal_lab import atr
from . import scenarios
from .official import Fetcher, strip_tags

Row = dict[str, Any]
FED = "https://www.federalreserve.gov/monetarypolicy/"
BEA = "https://www.bea.gov/news/archive?field_related_product_target_id={id}&created_1=All&title=&page={page}"
BEA_KIND = {"pce": (476, r"^Personal Income and Outlays"), "gdp": (451, r"^(?:Gross Domestic Product|GDP) ?(?:\(|,)")}
MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE = rf"(?:{MONTH}) \d{{1,2}}, \d{{4}}"
VOLS = ("low", "normal", "high")


# ------------------------------------------------------------------ official dates of past events
def fed_dates(html: str) -> dict[str, set[str]]:
    """Last day of each scheduled meeting and the release day of its minutes, from either Federal Reserve page layout.

    Unscheduled meetings and conference calls are left out, because no calendar announced them."""
    s, out = strip_tags(html), {"fed": set(), "minutes": set()}
    for a, b in re.findall(rf"\(Released ({MONTH}) (\d{{1,2}}, \d{{4}})\)", s):
        out["minutes"].add(f"{pd.Timestamp(f'{a} {b}'):%Y-%m-%d}")

    def add(month: str, days: str, year: str) -> None:
        full = dict(zip([m[:3] for m in MONTH.split("|")], MONTH.split("|")))
        out["fed"].add(f"{pd.Timestamp(f'{full[month.split('/')[-1][:3]]} {re.split(r'[-–]', days)[-1]}, {year}'):%Y-%m-%d}")
    word = r"((?:[A-Z][a-z]{2,8})(?:/[A-Z][a-z]{2,8})?)"
    for a, d, y in re.findall(word + r" (\d{1,2}(?:[-–]\d{1,2})?) Meeting - (\d{4})", s):          # archive page of one year
        add(a, d, y)
    parts = re.split(r"(\d{4}) FOMC Meetings", s)                                                  # page with the latest years
    for y, body in zip(parts[1::2], parts[2::2]):
        for a, d in re.findall(word + r" (\d{1,2}[-–]\d{1,2})\*? Statement:", body):
            add(a, d, y)
    return out


def bea_dates(html: str, pattern: str) -> set[str]:
    """Release days on one page of the BEA news archive for titles that match."""
    s, out = html, set()
    for title, rest in re.findall(r'<a href="/news/\d{4}/[^"]*"[^>]*>(.*?)</a>(?=(.{0,600}))', s, re.S):
        d = re.search(DATE, strip_tags(rest))
        if d and re.search(pattern, strip_tags(title)):
            out.add(f"{pd.Timestamp(d[0]):%Y-%m-%d}")
    return out


def event_dates(f: Fetcher, store: Path, since: int, year: int, pages: int = 12) -> dict[str, list[str]]:
    """Past dates of each event, kept in `store`. The first run reads every page; later runs read only the newest ones."""
    old = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    got = {k: set(old.get(k, [])) for k in ("fed", "minutes", *BEA_KIND)}
    full = set(old.get("complete", []))

    def fed() -> None:
        last = year - 6                                      # older years have their own page
        for u in [FED + "fomccalendars.htm", *([] if "fed" in full else [f"{FED}fomchistorical{y}.htm" for y in range(since, last + 1)])]:
            try:
                for k, v in fed_dates(f.text(u)).items():
                    got[k] |= v
            except Exception:
                if "historical" not in u or not u.endswith(f"{last}.htm"):      # the newest archive year appears with a delay
                    raise
        full.add("fed")
    f.attempt("event dates: Federal Reserve", fed)
    for k, (num, pattern) in BEA_KIND.items():
        def bea(k: str = k, num: int = num, pattern: str = pattern) -> None:
            for p in range(1 if k in full else pages):
                new = bea_dates(f.text(BEA.format(id=num, page=p)), pattern)
                got[k] |= new
                if not new or min(new) < f"{since}-01-01":
                    break
            full.add(k)
        f.attempt(f"event dates: BEA {k}", bea)
    out = {k: sorted(d for d in v if d >= f"{since}-01-01") for k, v in got.items()} | {"complete": sorted(full)}
    if any(out[k] for k in got):
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(out), encoding="utf-8")
    return out


# ------------------------------------------------------------------ slow part, cached
def stops(b: dict[str, pd.Series], K: Row) -> pd.Series:
    """Stop distance as a share of the close, at every day."""
    return (K["stop_atr"] * atr(b["high"], b["low"], b["close"], K["atr_bars"]) / b["close"]).rename("stop")


def barrier_now(b: dict[str, pd.Series], hs: list[int], main: int, lam: float, K: Row, V: Row, cost: float, seed: int) -> Row:
    """Simulated target and stop for a long position in the traded instrument, from its last close."""
    b = {k: x[b["close"].notna()] for k, x in b.items()}
    S, st, H = fp.day_shapes(b, lam), stops(b, K).dropna(), max(hs)
    pool = S[["open", "high", "low", "close"]].iloc[-V["history"]:].dropna().to_numpy()
    if len(pool) < 500 or not len(st):
        return {}
    P = fp.simulate(pool, float(S["sd"].iloc[-1]), H, V["paths"], V["block"], lam, np.random.default_rng(seed))
    stop, rr = float(st.iloc[-1]), K["reward_risk"]
    ta, tb, _ = fp.first_hit(P, rr * stop, stop)
    end = P["close"]
    grid = []
    for s in V["stops"]:
        for r in V["rewards"]:
            w = s / K["stop_atr"] * stop
            if w < 1:
                grid.append({"stop_atr": s, "reward": r, "stop": w, "target": r * w} | fp.summary(P, r * w, w, [main], cost)[main])
    return {"stop": stop, "target": rr * stop, "price": float(b["close"].iloc[-1]), "date": f"{b['close'].index[-1]:%Y-%m-%d}", "cost": cost, "days": len(pool), "paths": len(end),
            "by": fp.summary(P, rr * stop, stop, hs, cost), "grid": grid, "break_even": (stop + cost) / (rr * stop + stop),
            "target_by_day": [float((ta <= k).mean()) for k in range(1, H + 1)], "stop_by_day": [float((tb <= k).mean()) for k in range(1, H + 1)],
            "fan": {a: [float(x) for x in np.quantile(end, q, axis=0)] for a, q in (("lo", .1), ("mid", .5), ("hi", .9))}, "up": float((end[:, main - 1] > 0).mean())}


def _one(*args: Any) -> Row:
    with threadpool_limits(1):
        return _asset(*args)


def _asset(sym: str, meta: Row, a: Row, macro: pd.DataFrame, days: dict[str, list[str]], cfg: Row, V: Row, costs: Row) -> Row:
    """Test-period forecasts, range errors, barriers and attribution of one market. Uses the settings of `fc-1.1` unchanged."""
    m, reg, hs, main, D = a["m"], a["regimes"], a["horizons"], a["horizons"][cfg["main"]], cfg["distribution"]
    lam, cut, W, seed = cfg["features"]["ewma_lambda"], pd.Timestamp(cfg["walk_forward"]["test_start"], tz="UTC"), cfg["walk_forward"], V["seed"]
    X = pd.concat([fc.features(m, a["ppy"], cfg["features"]), macro.reindex(m.index, method="ffill", limit=5)], axis=1)
    mt, ts = W["min_train"].get(meta["class"], W["min_train"]["default"]), shifted(sym, m.index, days, V["events"])
    out: Row = {"prob": {}, "range": {}, "views": None}
    for i, h in enumerate(hs):
        R, run = fc.replay(m, h, D, lam), next(r for r in a["runs"] if r["horizon"] == h)
        T = run.get("test_pairs")
        if T is not None and len(T):
            out["prob"][i] = T.assign(selected=T[run["selected"]] if run["selected"] else np.nan, trend=reg["trend"].reindex(T.index), vol=reg["vol"].reindex(T.index))
            if h == main:
                out["views"] = {"n": len(fc.MODELS), "independent": cal.independent_views(T[list(fc.MODELS)].iloc[-a["ppy"]:])}
        d = R.loc[cut:].dropna()
        F = pd.DataFrame({f"{lv:g}": ((d["z"] >= d[f"lo{lv:g}"]) & (d["z"] <= d[f"hi{lv:g}"])).astype(float) for lv in D["levels"]})
        g = ev.variance_factor(m, ts, h, lam, V["events"]["min_events"]) if i <= cfg["main"] and any(ts.values()) else None
        Q = cal.quantile_losses(m, h, D, lam, g).loc[cut:]
        out["range"][i] = F.join(Q).assign(trend=reg["trend"].reindex(F.index), vol=reg["vol"].reindex(F.index))
    zs = fc.scaled_moves(m, main, lam)[1].dropna().to_numpy()[-D["window"]:]
    b = {k: x[a["bars"]["close"].notna()] for k, x in a["bars"].items()}
    cost = 2 * fc.cost_per_side(meta["class"], costs) * cfg["support"]["cost_multiplier"]
    K = cfg["decision"]
    return out | {"history": attribution.history_parts(zs, V["bootstrap"], main, seed),
                  "explain": attribution.explain(m, X, main, cfg, V["attribution"], mt, cut, seed),
                  "barrier": barrier_now(b, hs, main, lam, K, V["barrier"], cost, seed),
                  "barrier_replay": fp.replay(b, stops(b, K), K["reward_risk"], hs, lam, V["barrier"], cut, seed)}


def stack(A: dict[str, Row], part: str, i: int, cols: dict[str, str]) -> pd.DataFrame:
    """Rows of all markets for one horizon, with `date` and `symbol`."""
    return pd.concat([x[[*cols]].rename(columns=cols).assign(date=x.index, symbol=s) for s, a in A.items() if (x := a[part].get(i)) is not None and len(x)], ignore_index=True)


def pool(A: dict[str, Row], cfg: Row, V: Row) -> Row:
    """Every calibration figure on the page."""
    B, seed, names, main = V["bootstrap"], V["seed"], list(cfg["assets"]), cfg["main"]
    H = {i: max(a["horizons"][i] for a in A.values()) for i in range(len(next(iter(A.values()))["horizons"]))}
    out: Row = {"horizon": {}, "models": {}, "cells": [], "rolling": {}, "ranges": {}, "range_vol": {}, "sharp": {}, "events": {}, "barrier": {}}
    for i, h in H.items():
        for src in ("history", "selected"):
            d = stack(A, "prob", i, {src: "p", "base": "base", "y": "y", "trend": "trend", "vol": "vol"})
            out["horizon"].setdefault(src, {})[i] = cal.score(d, h, B, seed, V["bins"])
            for s in names:
                if s in A:
                    out["cells"].append({"source": src, "by": "market", "key": s, "i": i} | cal.score(d[d["symbol"] == s], A[s]["horizons"][i], B, seed))
            if i == main:
                for by, keys in (("trend", fc.TRENDS), ("vol", VOLS)):
                    out["cells"] += [{"source": src, "by": by, "key": k, "i": i} | cal.score(d[d[by] == k], h, B, seed) for k in keys]
                out["rolling"][src] = rolling(d, h, B | {"n": 500}, seed, V["rolling"]["step"])
        out["models"][i] = {k: cal.score(stack(A, "prob", i, {k: "p", "base": "base", "y": "y"}), h, B, seed) for k in (*fc.CANDIDATES, "history")}
        lv = [f"{x:g}" for x in cfg["distribution"]["levels"]]
        r = stack(A, "range", i, {**{x: x for x in lv}, "scaled": "scaled", "plain": "plain", "vol": "vol"})
        out["ranges"][i] = {x: cal.mean_ci(r, x, h, B, seed) for x in lv}
        out["sharp"][i] = cal.ratio_test(r.rename(columns={"scaled": "a", "plain": "b"})[["date", "a", "b"]], h, B, seed)
        if i == main:
            out["range_vol"] = {k: {x: cal.mean_ci(r[r["vol"] == k], x, h, B, seed) for x in lv} for k in VOLS}
        if i <= main and all("event" in a["range"][i] for a in A.values()):
            e = stack(A, "range", i, {"event": "a", "scaled": "b"})
            out["events"][i] = cal.ratio_test(e[["date", "a", "b"]], h, B, seed)
        z = [a["barrier_replay"][a["barrier_replay"]["h"] == a["horizons"][i]] for a in A.values()]
        z = pd.concat([x for x in z if len(x)], ignore_index=True) if any(map(len, z)) else pd.DataFrame(columns=["date", "a", "b"])
        t = cal.ratio_test(z[["date", "a", "b"]], h, B, seed)
        out["barrier"][i] = t | {"forecast": {k: float(z[f"f_{k}"].mean()) for k in fp.SIDES}, "observed": {k: cal.mean_ci(z, f"y_{k}", h, B, seed) for k in fp.SIDES}} if len(z) >= 60 else t
    out["count"] = sum("bss" in c for c in out["cells"])
    out["by_chance"] = {k: sum(c.get("verdict") == k for c in out["cells"]) for k in ("better", "worse", "unclear")}
    return out


def rolling(d: pd.DataFrame, h: int, B: Row, seed: int, step: int) -> list[Row]:
    """Scores of the trailing year of forecasts, one point every `step` dates."""
    d = d.dropna(subset=["p", "base", "y"]).sort_values("date")
    t, out = pd.DatetimeIndex(d["date"].unique()), []
    when = pd.DatetimeIndex(d["date"])
    for x in t[t >= t[0] + pd.Timedelta(days=364)][::-step][::-1] if len(t) else []:
        lo, hi = (when.searchsorted(k, side="right") for k in (x - pd.Timedelta(days=365), x))
        r = cal.score(d.iloc[lo:hi], h, B, seed)
        if "bss" in r:
            out.append({"date": f"{x:%Y-%m-%d}"} | {k: r[k] for k in ("bss", "bss_ci", "gap", "gap_ci")})
    return out


def shifted(s: str, index: pd.DatetimeIndex, days: dict[str, list[Any]], E: Row) -> dict[str, list[pd.Timestamp]]:
    """Session in which each market could first react. Early closers see a later release in their next session."""
    late = E.get("early_close", {}).get(s, [])
    return {k: ev.next_session(index, [pd.Timestamp(d) for d in v]) if k in late else [pd.Timestamp(d) for d in v] for k, v in days.items()}


def reactions(M: dict[str, pd.Series], days: dict[str, list[str]], y2: pd.Series | None, lam: float, V: Row) -> list[Row]:
    """Every market on the days of every kind of event, against days without one."""
    E, out = V["events"], []
    for s, m in M.items():
        D = ev.daily_z(m, lam).loc[f"{E['since']}-01-01":]
        flat = D.index.tz_localize(None).normalize()
        x = pd.Series(np.nan, index=D.index) if y2 is None else pd.Series((100 * y2.dropna().diff()).pipe(lambda k: k.set_axis(k.index.tz_localize(None) if k.index.tz else k.index)).reindex(flat).to_numpy(), index=D.index)
        own = shifted(s, D.index, days, E)
        other = ~np.logical_or.reduce([ev.on_days(D.index, v) for v in own.values()])
        for k, v in own.items():
            hit = ev.on_days(D.index, v)
            seen = x if k not in E.get("early_close", {}).get(s, []) else x.shift(1).where(hit, x)      # the yield moved on the day of the release
            r = ev.reaction(D, hit, other, seen, E, V["bootstrap"]["n"], V["seed"])
            if r:
                out.append({"symbol": s, "event": k} | r)
    return out


def study(st: Row, macro: pd.DataFrame, days: dict[str, list[str]], y2: pd.Series | None, cfg: Row, V: Row, costs: Row, workers: int = 1) -> Row:
    """All slow figures. `st` is the forecast study. `workers` changes speed, not results."""
    keep = ("m", "regimes", "horizons", "ppy", "bars")
    kinds = {k: days.get(k, []) for k in V["events"]["kinds"]}
    args = [(s, cfg["assets"][s], {k: a[k] for k in keep} | {"runs": [{k: r.get(k) for k in ("horizon", "selected", "test_pairs")} for r in a["runs"]]}, macro, kinds, cfg, V, costs) for s, a in st["assets"].items()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            A = dict(zip(st["assets"], ex.map(_one, *zip(*args))))
    else:
        A = {x[0]: _one(*x) for x in args}
    for s, a in A.items():
        a["horizons"] = st["assets"][s]["horizons"]
    return {"version": V["version"], "calibration": pool(A, cfg, V), "reactions": reactions({s: a["m"] for s, a in st["assets"].items()}, kinds, y2, cfg["features"]["ewma_lambda"], V),
            "event_days": {k: {"n": len(v), "from": v[0] if v else None, "to": v[-1] if v else None} for k, v in kinds.items()},
            "assets": {s: {k: a[k] for k in ("views", "history", "explain", "barrier")} for s, a in A.items()}}


# ------------------------------------------------------------------ today: calendar, summary and paths
def kind_of(name: str, kinds: Row) -> str | None:
    return next((k for k, v in kinds.items() if re.search(v["match"], name)), None)


def event_outlook(views: list[Row], M: dict[str, pd.Series], ahead: list[Row], days: dict[str, list[str]], cfg: Row, V: Row) -> list[Row]:
    """For each market and horizon: known events in the window, the volatility factor they imply, and the range it would give.

    An estimate shown next to the published range. It never replaces it."""
    kinds, lam, out = V["events"]["kinds"], cfg["features"]["ewma_lambda"], []
    later = {k: [pd.Timestamp(f"{e['time'].tz_convert('America/New_York'):%Y-%m-%d}") for e in ahead if kind_of(e["name"], kinds) == k] for k in kinds}
    for v in views:
        m = M[v["symbol"]]
        cls = "crypto" if v["meta"]["class"] == "crypto" else "index"
        add = expected_sessions(cls, m.index[-1] + pd.Timedelta(days=1), m.index[-1] + pd.Timedelta(days=45))[:max(v["horizons"])]
        long = pd.concat([m, pd.Series(np.nan, index=add)])
        D = shifted(v["symbol"], long.index, {k: [*days.get(k, []), *later[k]] for k in kinds}, V["events"])
        for h, f in v["forecast"].items():
            inside = [k for k in kinds if any(m.index[-1].tz_localize(None) < d <= pd.Timestamp(f["target"]) for d in D[k])]
            g = float(ev.variance_factor(long, D, h, lam, V["events"]["min_events"]).loc[m.index[-1]])
            mid, r = f["median"], f["interval"]["0.8"]
            scale = (lambda x: mid + g * (x - mid)) if v["unit"] == "yield" else (lambda x: mid * (x / mid) ** g)
            out.append({"symbol": v["symbol"], "horizon": h, "events": inside, "factor": g, "range": [scale(x) for x in r], "published": r})
    return out


def tracks(ledger: Path, outcomes: Path, M: dict[str, pd.Series], units: dict[str, str]) -> Row:
    """Each recorded forecast as a path, the prices that followed, and every revision of a forecast for the same day."""
    led = scenarios.read_ledger(ledger)
    act = {(r["symbol"], r["made_on"], r["horizon"]): r["actual"] for r in scenarios.read_ledger(outcomes)}
    P, rev = {}, []
    for s in dict.fromkeys(r["symbol"] for r in led):
        rows, made = [r for r in led if r["symbol"] == s], {}
        for r in rows:
            made.setdefault(r["made_on"], []).append(r)
        px = M[s].loc[min(made):] if s in M else pd.Series(dtype=float)
        px = px if units.get(s) == "yield" else np.exp(px)
        P[s] = {"paths": [{"made_on": d, "recorded": R[0]["recorded_utc"], "version": R[0]["model_version"], "spot": R[0]["spot"], "points": [
                    {"target": r["target"], "horizon": r["horizon"], "median": r["median"], "lo": r["interval"]["0.8"][0], "hi": r["interval"]["0.8"][1], "p_up": r["p_up"],
                     "actual": act.get((s, d, r["horizon"]))} for r in sorted(R, key=lambda r: r["horizon"])]} for d, R in sorted(made.items())],
                "actual": {"dates": [f"{t:%Y-%m-%d}" for t in px.index], "y": [float(x) for x in px]}}
        for t in dict.fromkeys(r["target"] for r in rows):
            R = sorted((r for r in rows if r["target"] == t), key=lambda r: r["made_on"])
            if len(R) > 1:
                a = next((act[k] for r in R if (k := (s, r["made_on"], r["horizon"])) in act), None)
                rev.append({"symbol": s, "target": t, "made": [r["made_on"] for r in R], "median": [r["median"] for r in R], "p_up": [r["p_up"] for r in R], "actual": a})
    done = [r for r in rev if r["actual"] is not None]
    err = lambda r, i: abs(r["actual"] - r["median"][i]) / (1 if units.get(r["symbol"]) == "yield" else r["median"][0])  # noqa: E731
    return {"assets": P, "revisions": rev, "settled": len(done), "closer": sum(err(r, -1) < err(r, 0) for r in done), "forecasts": len(led), "outcomes": len(act)}


def thesis_results(path: Path, M: dict[str, pd.Series], names: dict[str, str]) -> list[Row]:
    """The first written thesis of each market and what its price did since. Text is shown as written; the move is arithmetic."""
    out = []
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    for name, s in names.items():
        H = [r for r in rows if name in r.get("theses", {})]
        if not H or s not in M:
            continue
        a, b, x = H[0]["theses"][name], H[-1]["theses"][name], M[s].dropna()
        past = x[x.index < pd.Timestamp(H[0]["day"], tz="UTC")]
        if len(past):
            out.append({"name": name, "symbol": s, "day": H[0]["day"], "thesis": a["final"], "invalid": a["invalid"], "changed": a["final"] != b["final"], "versions": len(H),
                        "start": float(past.iloc[-1]), "now": float(x.iloc[-1]), "last": f"{x.index[-1]:%Y-%m-%d}", "sessions": int((x.index > past.index[-1]).sum())})
    return out


def trust(v: Row, S: Row, i: int) -> Row:
    """What the evidence allows for one market, in words. Direction and range are judged separately."""
    h = v["horizons"][i]
    t = next((t for t in v["tests"] if t["horizon"] == h), {})
    own = next((c for c in S["calibration"]["cells"] if c["source"] == "history" and c["by"] == "market" and c["key"] == v["symbol"] and c["i"] == i), {})
    cov = v["scores"][h].get("coverage", {}).get("0.8")
    return {"direction": "Supported" if t.get("grade") == "Supported" else "Descriptive", "grade": t.get("grade"), "bss": own.get("bss"), "bss_ci": own.get("bss_ci"), "verdict": own.get("verdict"),
            "n": own.get("n"), "n_eff": own.get("n_eff"), "coverage": cov, "range": "Held" if "0.8" in v["forecast"].get(h, {}).get("publish", []) else "Not reliable"}


def today(S: Row, st: Row, views: list[Row], ahead: list[Row], days: dict[str, list[str]], ledger: Path, outcomes: Path, theses: Path, cfg: Row, V: Row, now: pd.Timestamp) -> Row:
    """Everything the page needs, from the cached study and today's calendar and record."""
    M, units = {s: a["m"] for s, a in st["assets"].items()}, {v["symbol"]: v["unit"] for v in views}
    price = {s: (m if units.get(s) == "yield" else np.exp(m)) for s, m in M.items()}
    age = {}
    for v in views:
        cls = "crypto" if v["meta"]["class"] == "crypto" else "index"
        age[v["symbol"]] = max(len(expected_sessions(cls, pd.Timestamp(v["date"]) + pd.Timedelta(days=1), now.tz_convert("UTC") - pd.Timedelta(days=1))), 0)
    names = {"US stocks": "^GSPC", "US Treasuries": "US10Y", "Gold": "GC=F", "Oil": "CL=F", "Bitcoin": "BTC-USD"}
    return S | {"outlook": event_outlook(views, M, ahead, days, cfg, V), "tracks": tracks(ledger, outcomes, M, units), "theses": thesis_results(theses, price, names),
                "trust": {v["symbol"]: {i: trust(v, S, i) for i in range(len(v["horizons"]))} for v in views}, "age": age, "cfg": V}
