"""Market-implied outlook: what option prices and event markets say about the future.

Options (Deribit): for each listed expiry, the smile of implied volatility gives undiscounted Black-76 call prices,
and minus their slope in the strike gives the chance that the price ends above each strike (Breeden-Litzenberger).
These are risk-neutral chances: they include the price of insurance, so they are not pure forecasts.
Event markets (Kalshi): the middle of the best bid and ask of each contract, in dollars per one-dollar payout.

Nothing here feeds a CQTI model. Snapshots are recorded once per day in an append-only ledger and scored later
against Deribit delivery prices and Kalshi settlements. Rules: research/implied/README.md."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import scenarios

Row = dict[str, Any]
DAY = 365.0


# ------------------------------------------------------------------ options
def parse_options(rows: list[Row], hour: int = 8) -> pd.DataFrame:
    """Deribit book summary -> expiry (UTC), strike, side (C/P), iv (decimal), forward, open interest."""
    out = []
    for r in rows:
        parts = str(r.get("instrument_name", "")).split("-")
        iv, fwd = r.get("mark_iv"), r.get("underlying_price")
        if len(parts) != 4 or parts[3] not in ("C", "P") or not iv or not fwd or iv <= 0 or fwd <= 0:
            continue
        out.append({"expiry": pd.Timestamp(pd.to_datetime(parts[1], format="%d%b%y")).tz_localize("UTC") + pd.Timedelta(hours=hour),
                    "strike": float(parts[2]), "side": parts[3], "iv": float(iv) / 100, "forward": float(fwd), "oi": float(r.get("open_interest") or 0)})
    return pd.DataFrame(out, columns=["expiry", "strike", "side", "iv", "forward", "oi"])


def smile(d: pd.DataFrame) -> tuple[float, pd.Series]:
    """Forward and out-of-the-money implied volatility by strike for one expiry."""
    f = float(d["forward"].median())
    otm = d[((d["side"] == "C") & (d["strike"] >= f)) | ((d["side"] == "P") & (d["strike"] < f))]
    return f, otm.groupby("strike")["iv"].mean().sort_index()


def black76_call(f: float, k: np.ndarray, sig: np.ndarray, t: float) -> np.ndarray:
    """Undiscounted call price on a forward."""
    s = sig * math.sqrt(t)
    d1 = (np.log(f / k) + s * s / 2) / s
    return f * norm.cdf(d1) - k * norm.cdf(d1 - s)


def distribution(f: float, s: pd.Series, t: float, n: int = 400, bump: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Strikes and the chance of ending above each, inside the range of listed strikes.

    Volatility is interpolated linearly in log-moneyness. The chance is forced into [0, 1] and made non-increasing,
    which removes small arbitrage in the quotes."""
    lk = np.log(s.index.to_numpy(float) / f)
    vol = s.to_numpy(float)
    grid = f * np.exp(np.linspace(lk.min(), lk.max(), n))

    def call(k: np.ndarray) -> np.ndarray:
        return black76_call(f, k, np.interp(np.log(k / f), lk, vol), t)
    above = -(call(grid * (1 + bump)) - call(grid * (1 - bump))) / (2 * grid * bump)
    return grid, np.minimum.accumulate(np.clip(above, 0, 1))


def level(grid: np.ndarray, above: np.ndarray, q: float) -> float | None:
    """Strike where the chance of ending above equals `q`, or None when it lies beyond the listed strikes."""
    if not (above.min() <= q <= above.max()):
        return None
    return float(np.interp(q, above[::-1], grid[::-1]))


def pick_expiries(expiries: list[pd.Timestamp], now: pd.Timestamp, horizons: list[int], tol: float, min_days: float) -> dict[int, pd.Timestamp]:
    """Listed expiry closest to each horizon, when one is close enough. Nothing is interpolated."""
    out = {}
    for h in horizons:
        ok = [(abs((e - now) / pd.Timedelta(days=1) - h), e) for e in expiries
              if min_days <= (e - now) / pd.Timedelta(days=1) and abs((e - now) / pd.Timedelta(days=1) - h) <= h * tol]
        if ok:
            out[h] = min(ok)[1]
    return out


def option_outlook(d: pd.DataFrame, spot: float, now: pd.Timestamp, cfg: Row) -> list[Row]:
    """Per chosen expiry: chance of ending above today's index price, middle, 80% range and at-the-money volatility."""
    out = []
    for h, e in pick_expiries(sorted(d["expiry"].unique()), now, cfg["horizons"], cfg["tolerance"], cfg["min_days"]).items():
        f, s = smile(d[d["expiry"] == e])
        if len(s) < cfg["min_strikes"] or not (s.index.min() < f < s.index.max()):
            continue
        t = (e - now) / pd.Timedelta(days=DAY)
        grid, above = distribution(f, s, t)
        p_up = float(np.interp(spot, grid, above)) if grid[0] <= spot <= grid[-1] else None
        atm = float(np.interp(0.0, np.log(s.index.to_numpy(float) / f), s.to_numpy(float)))
        out.append({"horizon": h, "expiry": e.isoformat(), "days": round((e - now) / pd.Timedelta(days=1), 2), "forward": f, "spot": spot, "p_up": p_up,
                    "median": level(grid, above, 0.5), "q10": level(grid, above, 0.9), "q90": level(grid, above, 0.1), "atm_iv": atm,
                    "move_1sd": spot * atm * math.sqrt(t), "strikes": int(len(s)), "oi": float(d.loc[d["expiry"] == e, "oi"].sum())})
    return out


# ------------------------------------------------------------------ positioning at expiry
def open_interest(rows: list[Row], hour: int = 8) -> pd.DataFrame:
    """Deribit book summary -> expiry, strike, side and open interest (in coins), for every listed option with open interest."""
    out = []
    for r in rows:
        parts = str(r.get("instrument_name", "")).split("-")
        oi = float(r.get("open_interest") or 0)
        if len(parts) == 4 and parts[3] in ("C", "P") and oi > 0:
            out.append({"expiry": pd.Timestamp(pd.to_datetime(parts[1], format="%d%b%y")).tz_localize("UTC") + pd.Timedelta(hours=hour),
                        "strike": float(parts[2]), "side": parts[3], "oi": oi})
    return pd.DataFrame(out, columns=["expiry", "strike", "side", "oi"])


def max_pain(d: pd.DataFrame) -> float:
    """Listed strike at which option holders of one expiry would be paid least at settlement (payout in dollars, OI in coins)."""
    k = d["strike"].to_numpy(float)
    call, oi = (d["side"] == "C").to_numpy(), d["oi"].to_numpy(float)
    cand = np.unique(k)
    pay = [(oi * np.where(call, np.maximum(x - k, 0), np.maximum(k - x, 0))).sum() for x in cand]
    return float(cand[int(np.argmin(pay))])


def touch(f: float, s: pd.Series, t: float, barrier: float, below: bool) -> float | None:
    """Risk-neutral chance of touching `barrier` before expiry: twice the chance of ending beyond it (reflection, no drift), at most 1.
    None when the barrier lies outside the listed strikes."""
    grid, above = distribution(f, s, t)
    if not grid[0] <= barrier <= grid[-1]:
        return None
    end = float(np.interp(barrier, grid, above))
    return min(1.0, 2 * ((1 - end) if below else end))


def positioning(book: list[Row], spot: float, now: pd.Timestamp, D: Row) -> list[Row]:
    """Per upcoming expiry: open interest, its share of all open interest, put/call ratio, max pain, the largest put strike
    below the index price and call strike above it ("walls"), and option-implied chances of touching each wall before expiry."""
    P = D["positioning"]
    d = open_interest(book, D["expiry_hour_utc"])
    d = d[d["expiry"] > now]
    if d.empty:
        return []
    total = float(d["oi"].sum())
    iv = parse_options(book, D["expiry_hour_utc"])
    out = []
    for e in sorted(d["expiry"].unique())[: P["expiries"]]:
        x = d[d["expiry"] == e]
        oi, calls = float(x["oi"].sum()), float(x.loc[x["side"] == "C", "oi"].sum())
        puts = x[(x["side"] == "P") & (x["strike"] < spot)].groupby("strike")["oi"].sum()
        cs = x[(x["side"] == "C") & (x["strike"] > spot)].groupby("strike")["oi"].sum()
        pw, cw = (float(puts.idxmax()) if len(puts) else None), (float(cs.idxmax()) if len(cs) else None)
        t = (e - now) / pd.Timedelta(days=DAY)
        f, sm = smile(iv[iv["expiry"] == e]) if (iv["expiry"] == e).any() else (None, pd.Series(dtype=float))
        usable = f is not None and len(sm) >= D["min_strikes"] and sm.index.min() < f < sm.index.max()
        mp = max_pain(x)
        out.append({"expiry": e.isoformat(), "days": round((e - now) / pd.Timedelta(days=1), 2), "spot": spot, "oi": oi, "notional": oi * spot, "share": oi / total,
                    "put_call": (oi - calls) / calls if calls else None, "max_pain": mp, "pain_gap": mp / spot - 1, "big": oi / total >= P["min_share"],
                    "put_wall": pw, "put_wall_oi": float(puts.max()) if len(puts) else None, "call_wall": cw, "call_wall_oi": float(cs.max()) if len(cs) else None,
                    "touch_put": touch(f, sm, t, pw, True) if usable and pw else None, "touch_call": touch(f, sm, t, cw, False) if usable and cw else None,
                    "top": [[float(r.strike), r.side, float(r.oi)] for r in x.nlargest(P["top"], "oi").itertuples()]})
    return out


# ------------------------------------------------------------------ event markets
def mid(m: Row, max_spread: float) -> float | None:
    """Middle of bid and ask in dollars, or None when either is missing or the gap is too wide."""
    try:
        b, a = float(m.get("yes_bid_dollars")), float(m.get("yes_ask_dollars"))
    except (TypeError, ValueError):
        return None
    if not (0 <= b <= a <= 1) or a - b > max_spread or a == 0:
        return None
    return (a + b) / 2


def when(e: Row) -> pd.Timestamp | None:
    t = e.get("strike_date") or min((m.get("close_time") for m in e.get("markets", []) if m.get("close_time")), default=None)
    return pd.Timestamp(t) if t else None


def upcoming(events: list[Row], now: pd.Timestamp, n: int) -> list[Row]:
    out = sorted((e for e in events if (t := when(e)) is not None and t > now), key=when)
    return out[:n]


def decision(e: Row, max_spread: float) -> Row:
    """Outcomes of one Fed meeting. Shares are rescaled to sum to one; the raw sum is kept to show the gap."""
    rows = [(m["yes_sub_title"], m["ticker"], mid(m, max_spread)) for m in e.get("markets", []) if m.get("status") in ("active", "open")]
    raw = sum(p for *_, p in rows if p is not None)
    outs = [{"label": a, "market": t, "p": p, "share": p / raw if p is not None and raw > 0 else None} for a, t, p in rows]
    outs.sort(key=lambda x: -(x["share"] or -1))
    return {"event": e["event_ticker"], "title": e.get("title", ""), "date": str(when(e)), "outcomes": outs, "raw_sum": raw if raw else None}


def ladder(e: Row, max_spread: float) -> Row:
    """An "above x" ladder of a value reported in fixed steps (rates, CPI).

    Chances above each level are made non-increasing, then turned into chances of each reported value:
    "above x(i-1)" minus "above x(i)" is the chance of x(i). The ends are "x(0) or lower" and "x(last) + step or higher".
    A wider gap between levels becomes a range ("3.7 to 4.1"). Middle and 80% range are the first values whose running total reaches 50%, 10% and 90%."""
    pts = sorted((float(m["floor_strike"]), mid(m, max_spread), m["ticker"]) for m in e.get("markets", [])
                 if m.get("strike_type") == "greater" and m.get("floor_strike") is not None and m.get("status") in ("active", "open"))
    pts = [x for x in pts if x[1] is not None]
    out = {"event": e["event_ticker"], "title": e.get("title", ""), "date": str(when(e)), "levels": [], "values": [], "median": None, "q10": None, "q90": None, "likely": None}
    if len(pts) < 2:
        return out
    xs = [x for x, *_ in pts]
    ps = np.minimum.accumulate(np.array([p for _, p, _ in pts], float))
    step = min(b - a for a, b in zip(xs, xs[1:]))
    def name(i: int) -> str:                    # levels are not always evenly spaced: a wider gap is a range of values
        lo = round(xs[i - 1] + step, 6)
        return f"{xs[i]:g}" if lo >= xs[i] - 1e-9 else f"{lo:g} to {xs[i]:g}"
    vals = [(xs[0], f"{xs[0]:g} or lower", 1 - ps[0])] + [(xs[i], name(i), ps[i - 1] - ps[i]) for i in range(1, len(xs))] + [(round(xs[-1] + step, 6), f"{xs[-1] + step:g} or higher", ps[-1])]
    cum = np.cumsum([p for *_, p in vals])

    def q(x: float) -> float:
        return vals[int(np.searchsorted(cum, x - 1e-12))][0]
    out |= {"levels": [{"x": x, "p": float(p), "market": t} for (x, _, t), p in zip(pts, ps)], "values": [{"x": x, "label": lab, "p": float(p)} for x, lab, p in vals],
            "median": q(0.5), "q10": q(0.1), "q90": q(0.9), "likely": max(vals, key=lambda v: v[2])[1]}
    return out


# ------------------------------------------------------------------ collection
def collect(get: Callable[[str], str], stale: Callable[[str], str | None], cfg: Row, now: pd.Timestamp) -> Row:
    """Download and compute everything. `get(url)` returns text; `stale(url)` gives the time of a reused copy or None.
    A failed source is listed in `errors` and left out. Nothing is estimated in its place."""
    D, K = cfg["deribit"], cfg["kalshi"]
    out: Row = {"options": {}, "fed": [], "rate": [], "cpi": [], "errors": {}, "stale": {}, "version": cfg["version"], "observed_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}"}

    def fetch(name: str, url: str) -> Any:
        try:
            body = json.loads(get(url))
        except Exception as e:  # noqa: BLE001 - every failure is shown, none stops the build
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            return None
        if (t := stale(url)):
            out["stale"][name] = t
        return body
    for sym, c in D["assets"].items():
        book = fetch(f"options {c}", f"{D['base']}get_book_summary_by_currency?currency={c}&kind=option")
        idx = fetch(f"index {c}", f"{D['base']}get_index_price?index_name={c.lower()}_usd")
        if book and idx:
            d = parse_options(book["result"], D["expiry_hour_utc"])
            spot = float(idx["result"]["index_price"])
            out["options"][sym] = {"spot": spot, "rows": option_outlook(d, spot, now, D), "positions": positioning(book["result"], spot, now, D),
                                   "stale": out["stale"].get(f"options {c}") or out["stale"].get(f"index {c}")}

    def events(series: str) -> list[Row]:
        got = fetch(f"kalshi {series}", f"{K['base']}events?series_ticker={series}&status=open&with_nested_markets=true&limit=20")
        return (got or {}).get("events", [])
    out["fed"] = [decision(e, K["max_spread"]) for e in upcoming(events(K["decision"]), now, K["meetings"])]
    out["rate"] = [ladder(e, K["max_spread"]) for e in upcoming(events(K["rate"]), now, K["meetings"])]
    out["cpi"] = [ladder(e, K["max_spread"]) | {"series": s} for s in (K["cpi"], K["cpi_yoy"]) for e in upcoming(events(s), now, K["releases"])]
    return out


# ------------------------------------------------------------------ ledger
def records(snap: Row) -> list[Row]:
    """Ledger rows for one snapshot: option chances per expiry, and each event outcome's price."""
    made, seen = snap["observed_utc"][:10], snap["observed_utc"]
    rows = [{"kind": "option", "id": f"{sym} {r['expiry'][:10]}", "symbol": sym, "made_on": made, "observed_utc": seen, "target_utc": r["expiry"], "spot": r["spot"],
             "p_up": r["p_up"], "median": r["median"], "q10": r["q10"], "q90": r["q90"], "atm_iv": r["atm_iv"], "version": snap["version"]}
            for sym, o in snap["options"].items() if not o.get("stale") for r in o["rows"] if r["p_up"] is not None]
    rows += [{"kind": "pin", "id": f"{sym} {r['expiry'][:10]}", "symbol": sym, "made_on": made, "observed_utc": seen, "target_utc": r["expiry"], "spot": r["spot"],
              "oi": r["oi"], "share": r["share"], "max_pain": r["max_pain"], "put_wall": r["put_wall"], "call_wall": r["call_wall"],
              "touch_put": r["touch_put"], "touch_call": r["touch_call"], "version": snap["version"]}
             for sym, o in snap["options"].items() if not o.get("stale") for r in o.get("positions", [])]
    if not any(k.startswith("kalshi") for k in snap["stale"]):
        for e in snap["fed"]:
            rows += [{"kind": "event", "id": o["market"], "event": e["event"], "label": o["label"], "made_on": made, "observed_utc": seen, "target_utc": e["date"], "p": o["p"], "version": snap["version"]}
                     for o in e["outcomes"] if o["p"] is not None]
        for e in snap["cpi"]:
            rows += [{"kind": "event", "id": x["market"], "event": e["event"], "label": f"above {x['x']:g}", "made_on": made, "observed_utc": seen, "target_utc": e["date"], "p": x["p"],
                      "version": snap["version"]} for x in e["levels"]]
    return rows


def record(path: Path, snap: Row) -> int:
    """Append today's snapshot once per item and day. A reused (stale) copy is never recorded as today's."""
    return scenarios.append(path, records(snap), ("kind", "id", "made_on"))


def settle_options(led: list[Row], have: set[tuple[str, str, str]], delivery: dict[str, dict[str, float]], now: pd.Timestamp) -> list[Row]:
    """Outcome of each matured option row: the Deribit delivery price on its expiry day against the spot when recorded."""
    new = []
    for r in led:
        if r["kind"] != "option" or (r["kind"], r["id"], r["made_on"]) in have or pd.Timestamp(r["target_utc"]) > now:
            continue
        px = delivery.get(r["symbol"], {}).get(r["target_utc"][:10])
        if px is None:
            continue
        inside = None if r["q10"] is None or r["q90"] is None else bool(r["q10"] <= px <= r["q90"])
        new.append({"kind": "option", "id": r["id"], "made_on": r["made_on"], "settled": px, "up": bool(px > r["spot"]), "p": r["p_up"], "inside80": inside})
    return new


def settle_pins(led: list[Row], have: set[tuple[str, str, str]], delivery: dict[str, dict[str, float]], path: dict[str, pd.DataFrame], now: pd.Timestamp) -> list[Row]:
    """Outcome of each matured positioning row: the delivery price, whether it ended closer to max pain than to the index price
    when recorded, and whether the price traded through each wall between the snapshot and expiry (hourly highs and lows)."""
    new = []
    for r in led:
        if r["kind"] != "pin" or (r["kind"], r["id"], r["made_on"]) in have or pd.Timestamp(r["target_utc"]) > now:
            continue
        px, bars = delivery.get(r["symbol"], {}).get(r["target_utc"][:10]), path.get(r["symbol"])
        if px is None or bars is None:
            continue
        w = bars[(bars.index >= pd.Timestamp(r["observed_utc"])) & (bars.index < pd.Timestamp(r["target_utc"]))]
        if w.empty:
            continue
        lo, hi = float(w["low"].min()), float(w["high"].max())
        new.append({"kind": "pin", "id": r["id"], "made_on": r["made_on"], "settled": px, "low": lo, "high": hi,
                    "closer_pain": bool(abs(px / r["max_pain"] - 1) < abs(px / r["spot"] - 1)),
                    "hit_put": None if r["put_wall"] is None else bool(lo <= r["put_wall"]), "hit_call": None if r["call_wall"] is None else bool(hi >= r["call_wall"])})
    return new


def pin_scores(led: list[Row], done: list[Row], min_n: int, min_share: float) -> Row:
    """Pre-registered tests (research/implied/README.md). One snapshot per expiry: the latest taken at least 24 hours before it,
    only expiries holding at least `min_share` of open interest. Pin: settlement closer to max pain than to the index price,
    against 50%. Sweep: walls touched, against the option-implied touch chances."""
    from scipy.stats import binomtest
    out = {r["id"] + "|" + r["made_on"]: r for r in done if r["kind"] == "pin"}
    pick: dict[str, Row] = {}
    for r in led:
        if r["kind"] != "pin" or r["share"] < min_share or pd.Timestamp(r["target_utc"]) - pd.Timestamp(r["observed_utc"]) < pd.Timedelta(hours=24):
            continue
        if r["id"] not in pick or r["observed_utc"] > pick[r["id"]]["observed_utc"]:
            pick[r["id"]] = r
    got = [(r, out[r["id"] + "|" + r["made_on"]]) for r in pick.values() if r["id"] + "|" + r["made_on"] in out]
    n = len(got)
    res: Row = {"n": n, "enough": n >= min_n}
    if not n:
        return res
    k = sum(o["closer_pain"] for _, o in got)
    res["pin"] = {"closer": k / n, "p_value": float(binomtest(k, n, 0.5, alternative="greater").pvalue)}
    hits, probs = [], []
    for r, o in got:
        for side in ("put", "call"):
            if o[f"hit_{side}"] is not None and r[f"touch_{side}"] is not None:
                hits.append(float(o[f"hit_{side}"]))
                probs.append(r[f"touch_{side}"])
    if hits:
        h, q = np.array(hits), np.array(probs)
        sd = math.sqrt(float((q * (1 - q)).sum())) or float("nan")
        res["sweep"] = {"n": len(h), "touched": float(h.mean()), "implied": float(q.mean()), "z": float((h.sum() - q.sum()) / sd)}
    return res


def settle_events(led: list[Row], have: set[tuple[str, str, str]], results: dict[str, str]) -> list[Row]:
    """Outcome of each event row from the market's final result ("yes" or "no")."""
    return [{"kind": "event", "id": r["id"], "made_on": r["made_on"], "settled": results[r["id"]], "up": results[r["id"]] == "yes", "p": r["p"], "inside80": None}
            for r in led if r["kind"] == "event" and (r["kind"], r["id"], r["made_on"]) not in have and results.get(r["id"]) in ("yes", "no")]


def scores(rows: list[Row], min_n: int) -> dict[str, Row]:
    """Brier score against a 50:50 guess for options, and hit rate of the favourite for events."""
    out = {}
    for kind in ("option", "event"):
        x = [r for r in rows if r["kind"] == kind and r.get("p") is not None]
        if not x:
            out[kind] = {"n": 0}
            continue
        p, y = np.array([r["p"] for r in x]), np.array([r["up"] for r in x], float)
        s = {"n": len(x), "brier": float(np.mean((p - y) ** 2)), "enough": len(x) >= min_n}
        if kind == "option":
            s |= {"coin": 0.25, "hit": float(np.mean((p > 0.5) == (y > 0.5))), "inside80": float(np.mean([r["inside80"] for r in x if r["inside80"] is not None]))
                  if any(r["inside80"] is not None for r in x) else None}
        out[kind] = s
    return out


def today(get: Callable[[str], str], stale: Callable[[str], str | None], cfg: Row, now: pd.Timestamp, root: Path, write: bool) -> Row:
    """Snapshot, record, settle matured rows and score. Every failure is listed in `errors`."""
    snap = collect(get, stale, cfg, now)
    led_p, out_p = root / cfg["ledger"], root / cfg["outcomes"]
    snap["recorded"] = record(led_p, snap) if write else 0
    led, done = scenarios.read_ledger(led_p), scenarios.read_ledger(out_p)
    have = {(r["kind"], r["id"], r["made_on"]) for r in done}
    due = [r for r in led if (r["kind"], r["id"], r["made_on"]) not in have and pd.Timestamp(r["target_utc"]) <= now]
    new: list[Row] = []
    if due:
        D, K = cfg["deribit"], cfg["kalshi"]
        dl: dict[str, dict[str, float]] = {}
        for sym, c in D["assets"].items():
            if any(r["kind"] in ("option", "pin") and r["symbol"] == sym for r in due):
                try:
                    dl[sym] = {x["date"]: float(x["delivery_price"]) for x in json.loads(get(f"{D['base']}get_delivery_prices?index_name={c.lower()}_usd&count=120"))["result"]["data"]}
                except Exception as e:  # noqa: BLE001
                    snap["errors"][f"delivery {c}"] = f"{type(e).__name__}: {e}"[:200]
        path: dict[str, pd.DataFrame] = {}
        for sym, c in D["assets"].items():
            mine = [r for r in due if r["kind"] == "pin" and r["symbol"] == sym]
            if mine:
                a = int(min(pd.Timestamp(r["observed_utc"]) for r in mine).timestamp() * 1000)
                b = int(min(now, max(pd.Timestamp(r["target_utc"]) for r in mine)).timestamp() * 1000)
                try:
                    x = json.loads(get(f"{D['base']}get_tradingview_chart_data?instrument_name={c}-PERPETUAL&resolution=60&start_timestamp={a}&end_timestamp={b}"))["result"]
                    path[sym] = pd.DataFrame({"high": x["high"], "low": x["low"]}, index=pd.to_datetime(x["ticks"], unit="ms", utc=True))
                except Exception as e:  # noqa: BLE001
                    snap["errors"][f"path {c}"] = f"{type(e).__name__}: {e}"[:200]
        res: dict[str, str] = {}
        for ev in sorted({r["event"] for r in due if r["kind"] == "event"}):
            try:
                res |= {m["ticker"]: m.get("result", "") for m in json.loads(get(f"{K['base']}markets?event_ticker={ev}&limit=200"))["markets"]}
            except Exception as e:  # noqa: BLE001
                snap["errors"][f"settle {ev}"] = f"{type(e).__name__}: {e}"[:200]
        new = settle_options(due, have, dl, now) + settle_pins(due, have, dl, path, now) + settle_events(due, have, res)
        if write and new:
            scenarios.append(out_p, new, ("kind", "id", "made_on"))
    snap["scores"] = scores(done + new, cfg["min_scored"])
    snap["pins"] = pin_scores(led, done + new, cfg["min_scored"], cfg["deribit"]["positioning"]["min_share"])
    snap["ledger_rows"] = len(led)
    return snap
