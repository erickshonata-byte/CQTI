"""Forward record of the risk premia rules: what each would hold, written down before the outcome (config/premia.yaml, `live`).

Once a week each rule adds one row to an append-only, hash-chained ledger: weights, prices at that moment, and the funding paid since the row before.
A result is computed later from two neighbouring rows, so nothing can be filled in afterwards. Hypothetical: no position is approved and no order exists."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from models import premia as pm

from ..research.stats import benjamini_hochberg
from . import scenarios

Row = dict[str, Any]
OKX = "https://www.okx.com/api/v5"
COIN_RULES = {"Coin momentum": "momentum", "Coin carry": "carry", "Coin momentum and carry": "both"}
SALES = {"Volatility premium, S&P 500": ("^GSPC", 252, "vol_premium_stocks"), "Volatility premium, Bitcoin": ("BTC-USD", 365, "vol_premium_crypto")}


# ------------------------------------------------------------------ the coin market today, on OKX
class Market:
    """The most traded coin futures on OKX: closes, dollar volume and funding. Tokenised shares and commodities are left out."""

    def __init__(self, get: Callable[[str], str], C: Row, now: pd.Timestamp) -> None:
        def ask(u: str) -> list[Row]:
            for i in range(3):                              # one broken connection must not cost a week of the record
                try:
                    return json.loads(get(OKX + u))["data"]
                except Exception:
                    if i == 2:
                        raise
                    time.sleep(i + 1)
            return []
        self.J = ask
        self.C, self.day = C["coins"], now.tz_convert("UTC").tz_localize(None).normalize()
        crypto = {x["instId"] for x in self.J("/public/instruments?instType=SWAP") if x["instId"].endswith("-USDT-SWAP") and x.get("instCategory", "1") == "1" and x["state"] == "live"}
        t = {x["instId"][:-10]: x for x in self.J("/market/tickers?instType=SWAP") if x["instId"] in crypto and x["last"]}
        self.last = {c: float(x["last"]) for c, x in t.items()}
        self.names = [c for c in sorted(t, key=lambda c: -float(t[c]["volCcy24h"] or 0) * self.last[c]) if c not in self.C["exclude"]][:2 * self.C["universe"]]
        self.paid: dict[str, pd.Series] = {}

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        def one(c: str) -> pd.DataFrame:
            r = self.J(f"/market/candles?instId={c}-USDT-SWAP&bar=1Dutc&limit=100")
            return pd.DataFrame({"c": [float(x[4]) for x in r], "v": [float(x[7]) for x in r]}, index=pd.to_datetime([int(x[0]) for x in r], unit="ms")).sort_index()
        with ThreadPoolExecutor(4) as ex:
            D = dict(zip(self.names, ex.map(one, self.names)))
        days = pd.date_range(self.day - pd.Timedelta(days=99), self.day - pd.Timedelta(days=1))
        return tuple(pd.DataFrame({c: d[k] for c, d in D.items()}).reindex(days) for k in ("c", "v"))  # type: ignore[return-value]

    def funding(self, c: str) -> pd.Series:
        """Every funding payment of the last weeks, UTC. One coin at a time: this address allows few requests a second."""
        if c not in self.paid:
            time.sleep(.2)
            r = self.J(f"/public/funding-rate-history?instId={c}-USDT-SWAP&limit=400")
            self.paid[c] = pd.Series([float(x["realizedRate"]) for x in r], index=pd.to_datetime([int(x["fundingTime"]) for x in r], unit="ms"), dtype=float).sort_index()
        return self.paid[c]


def coin_weights(M: Market, C: Row) -> dict[str, dict[str, float]]:
    """Today's baskets with the settings of the study. An empty basket means too few coins: no trade."""
    K, (close, vol) = C["coins"], M.frames()
    t = len(close) - 1
    use = pm.eligible(close, vol, t, K)
    F = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for j in use:
        s = M.funding(close.columns[j])
        F[close.columns[j]] = s.groupby(s.index.floor("D")).sum().reindex(F.index)
    out = {}
    for name, kind in COIN_RULES.items():
        w = pm.basket(pm.coin_scores(close, F, kind, K["carry"][0] if kind == "carry" else K["momentum"][0], K["carry"][0], use, t), use, K["side"], K["min_names"])
        out[name] = {close.columns[j]: float(w[j]) for j in np.flatnonzero(w)}
    return out


# ------------------------------------------------------------------ writing
def due(rows: list[Row], rule: str, now: pd.Timestamp, days: int) -> bool:
    """A new row is due when the last one is at least `days` old, with half a day of slack for the hour of the build."""
    last = [r for r in rows if r["rule"] == rule]
    return not last or now - pd.Timestamp(last[-1]["made_utc"]) >= pd.Timedelta(days=days) - pd.Timedelta(hours=12)


def record(path: Path, C: Row, now: pd.Timestamp, get: Callable[[str], str], closes: dict[str, pd.Series], held: dict[str, dict[str, float]], vols: dict[str, pd.Series | None]) -> dict[str, str]:
    """Add the rows that are due. `closes`: daily closes by symbol; `held`: weights of the older rules; `vols`: implied volatility by sale. Returns what could not be recorded."""
    old, days, new, bad = scenarios.read_ledger(path), C["live"]["every_days"], [], {}
    prev = {r["rule"]: r for r in old}
    stamp = now.isoformat(timespec="seconds")

    def row(rule: str, kind: str, weights: dict[str, float], price: Callable[[str], float | None], paid: Callable[[str], float] | None = None, **more: Any) -> None:
        names = sorted({*weights, *(prev[rule]["weights"] if rule in prev else {})})
        got = {n: price(n) for n in names}
        new.append({"rule": rule, "kind": kind, "made_utc": stamp, "weights": weights, "prices": got, "paid": {n: paid(n) for n in names} if paid else {}, "version": C["version"], "status": "hypothetical", **more})

    def last(s: str) -> tuple[float, str]:
        x = closes[s].dropna()
        return float(x.iloc[-1]), str(x.index[-1].date())
    coins = [r for r in (*COIN_RULES, "Funding carry, BTC and ETH") if due(old, r, now, days)]
    if coins:
        try:
            M = Market(get, C, now)
            at = now.tz_convert("UTC").tz_localize(None)

            def since(rule: str) -> Callable[[str], float]:
                a = pd.Timestamp(prev[rule]["made_utc"]).tz_convert("UTC").tz_localize(None) if rule in prev else at
                return lambda c: float(M.funding(c)[lambda s: (s.index > a) & (s.index <= at)].sum()) if a < at and c in M.last else 0.0
            if any(r in COIN_RULES for r in coins):
                W = coin_weights(M, C)
                for r in coins:
                    if r in W:
                        row(r, "basket", W[r], M.last.get, since(r))
            if "Funding carry, BTC and ETH" in coins:
                n, bill = C["funding_carry"]["notional"] / 2, float(closes["^IRX"].dropna().iloc[-1]) / 100
                row("Funding carry, BTC and ETH", "carry", {"BTC": n, "ETH": n}, M.last.get, since("Funding carry, BTC and ETH"), bill=bill)
        except Exception as e:
            bad["Coin rules"] = f"{type(e).__name__}: {e}"[:160]
    O = C["oil_carry"]
    if due(old, "Oil carry", now, days):
        try:
            x = float(np.sign(pm.roll_result(closes[O["fund"]], closes[O["front"]], O["grid"][0]).iloc[-1]))
            row("Oil carry", "basket", {O["fund"]: x} if x else {}, lambda s: last(s)[0], day=last(O["fund"])[1])
        except Exception as e:
            bad["Oil carry"] = f"{type(e).__name__}: {e}"[:160]
    for rule, w in held.items():
        if due(old, rule, now, days):
            try:
                row(rule, "basket", w, lambda s: last(s)[0], day=max((last(s)[1] for s in w), default=str(now.date())))
            except Exception as e:
                bad[rule] = f"{type(e).__name__}: {e}"[:160]
    for rule, (sym, _, key) in SALES.items():
        v = vols.get(rule)
        open_ = rule in prev and len(closes[sym].dropna().loc[prev[rule]["day"]:]) - 1 < C[key]["days"]
        if not open_:
            px, day = last(sym)
            if v is None or not len(v) or (pd.Timestamp(day) - pd.Timestamp(v.index[-1]).tz_localize(None)).days > 2:
                bad[rule] = "no implied volatility for today"
                continue
            new.append({"rule": rule, "kind": "sale", "made_utc": stamp, "day": day, "implied": float(v.iloc[-1]), "price": px, "days": C[key]["days"], "version": C["version"], "status": "hypothetical"})
    scenarios.append(path, new, ("rule", "made_utc"))
    return bad


# ------------------------------------------------------------------ reading
def outcomes(rows: list[Row], C: Row, closes: dict[str, pd.Series], bps: dict[str, float]) -> list[Row]:
    """Result of each rule so far, from neighbouring rows only. The last row of a rule is still open. `bps`: cost per side by rule."""
    out = []
    for rule in dict.fromkeys(r["rule"] for r in rows):
        X = [r for r in rows if r["rule"] == rule]
        done, lost = [], 0
        if X[0]["kind"] == "sale":
            sym, ppy, key = SALES[rule]
            c = closes[sym].dropna()
            c = c.set_axis(pd.DatetimeIndex(c.index).tz_localize(None))
            for r in X:
                p = c.loc[r["day"]:].iloc[:r["days"] + 1]
                if len(p) == r["days"] + 1:
                    later, k = 100 * float(np.sqrt(ppy * np.mean(np.log(p).diff().dropna() ** 2))), r["implied"] - C[key]["cost_points"]
                    done.append((k ** 2 - later ** 2) / (2 * k))
            now_ = f"Sold at {X[-1]['implied']:.1f} on {X[-1]['day']}"
        else:
            before: dict[str, float] = {}
            for a, b in zip(X, X[1:]):
                w, r = a["weights"], 0.0
                for n, x in w.items():
                    p0, p1 = a["prices"].get(n), b["prices"].get(n)
                    move = p1 / p0 - 1 if p0 and p1 else None
                    if a["kind"] == "carry":                # the coin and its future cancel; funding is what stays
                        r += x * b["paid"].get(n, 0.0)
                    elif move is None:                      # no price any more: the same extra loss as in the study
                        r, lost = r - abs(x) * C["costs"]["delist_loss"], lost + 1
                    else:
                        r += x * move - x * b["paid"].get(n, 0.0)
                if a["kind"] == "carry":
                    r -= a["bill"] * (pd.Timestamp(b["made_utc"]) - pd.Timestamp(a["made_utc"])).total_seconds() / 86400 / 365
                turn = sum(abs(w.get(n, 0) - before.get(n, 0)) for n in {*w, *before})
                done.append(r - turn * bps.get(rule, 0.0) / 1e4 * (2 if a["kind"] == "carry" else 1))
                before = w
            now_ = ", ".join(f"{'+' if x > 0 else '−'}{n}" for n, x in sorted(X[-1]["weights"].items(), key=lambda q: -q[1])) or "Cash: no trade"
        out.append({"rule": rule, "kind": X[0]["kind"], "since": X[0]["made_utc"][:10], "rows": len(X), "done": len(done), "sum": float(np.sum(done)) if done else None, "wins": sum(x > 0 for x in done), "lost": lost, "now": now_})
    return out


# ------------------------------------------------------------------ one correction for every test on the page
def every_test(d: Row, fx: Row, R: Row, S: Row | None, q: float, macro: Row | None = None) -> Row:
    """One-sided p-values of every main test in CQTI, and which survive a false discovery rate of `q` over all of them together."""
    from scipy.stats import norm
    X = [("Price signals", f"{t['asset']} {t['signal']}", t["test"]["p"]) for t in d["tests"]]
    for v in fx["views"]:
        for t in v["tests"]:
            hit = next((r for r in t.get("rows", []) if r["model"] == t.get("selected")), None)
            if hit:
                X.append(("Forecast models", f"{v['name']}, {t['horizon']} days: {t['selected']}", hit["test"]["p"]))
    L = R.get("lab") or {}
    gap = lambda g: float(norm.sf(g[0] / ((g[2] - g[1]) / 3.92))) if g and g[2] > g[1] else None  # noqa: E731
    for fam, key in (("Fund strategies", "lab"), ("Asset mixes", "allocation")):
        X += [(fam, x["name"], gap(x.get("gap2"))) for x in (L.get(key) or {}).get("rows", [])]
    X += [("Risk premia", t["name"], t["p"]) for t in (S or {}).get("tests", []) if t["grade"] != "Too little data"]
    X += [("Macro indicators", f"{t['indicator']}, {t['market']}, {t['horizon']} months", t["p"]) for t in (macro or {}).get("tests", [])]
    al = (fx.get("alpha") or {}).get("alpha")
    if al:
        X += [("Alpha", r["name"], r["p"]) for r in al["rows"]] + [("Alpha", "Sector alpha lasts", al["lasting"]["p"])]
    X = [x for x in X if x[2] is not None and np.isfinite(x[2])]
    keep = benjamini_hochberg([x[2] for x in X], q) if X else []
    fam = {}
    for (f, _, p), k in zip(X, keep):
        a = fam.setdefault(f, {"n": 0, "low": 0, "keep": 0})
        a["n"], a["low"], a["keep"] = a["n"] + 1, a["low"] + (p < .05), a["keep"] + int(k)
    return {"n": len(X), "low": sum(x[2] < .05 for x in X), "luck": .05 * len(X), "keep": [f"{x[0]}: {x[1]}" for x, k in zip(X, keep) if k], "q": q, "families": fam, "best": sorted(X, key=lambda x: x[2])[:5]}
