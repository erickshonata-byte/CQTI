"""Weekly scenario probabilities, with a walk-forward calibration test and a forecast ledger.

Method (filtered historical simulation). Past h-day moves are divided by the volatility known when
they started (EWMA), then rescaled to today's volatility. The share of rescaled moves that end above
the upper level is the bullish probability, below the lower level the bearish one, and between them
the base case. Upper and lower levels come from market structure, so the three events are exact and
can be scored later.

The probabilities are STATISTICAL OUTPUT. They use price history only: no news, no macro view. The
analyst's lean is shown separately and never changes them."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cqti.data.calendars import expected_sessions

from .cross_asset import candidate_table, candidates

NAMES = ("bear", "base", "bull")


def moves(s: pd.Series, is_yield: bool) -> pd.Series:
    return s.astype(float) if is_yield else np.log(s)


def standardized(s: pd.Series, h: int, lam: float, is_yield: bool) -> tuple[pd.Series, pd.Series]:
    """(sigma_h at t, z of the move from t to t+h indexed by t). sigma uses data up to t only."""
    p = moves(s, is_yield)
    sig = np.sqrt((p.diff() ** 2).ewm(alpha=1 - lam, min_periods=60).mean() * h)
    return sig, (p.shift(-h) - p) / sig


def pick_levels(s: pd.Series, sigma: float, band: tuple[float, float], is_yield: bool,
                levels: dict[str, float] | None = None) -> dict[str, Any]:
    """Nearest structural level on each side lying band[0]..band[1] sigmas away; otherwise one sigma.

    Returns standardized distances `up` (>0) and `dn` (<0), prices and labels."""
    p = float(s.iloc[-1])
    pos = {}
    for k, v in (candidates(s) if levels is None else levels).items():
        if is_yield or v > 0:
            pos[k] = ((v - p) if is_yield else float(np.log(v / p))) / sigma
    up = sorted((z, k) for k, z in pos.items() if band[0] <= z <= band[1])
    dn = sorted((-z, k) for k, z in pos.items() if band[0] <= -z <= band[1])
    zu, ku = up[0] if up else (1.0, "1 std. deviation")
    zd, kd = dn[0] if dn else (1.0, "1 std. deviation")
    px = (lambda z: p + z * sigma) if is_yield else (lambda z: p * float(np.exp(z * sigma)))
    return {"up": zu, "dn": -zd, "upper": px(zu), "lower": px(-zd), "upper_label": ku, "lower_label": kd}


def probabilities(z: np.ndarray, up: float, dn: float) -> np.ndarray:
    return np.array([(z < dn).mean(), ((z >= dn) & (z <= up)).mean(), (z > up).mean()])


def walk_forward(s: pd.Series, h: int, cfg: dict[str, Any], is_yield: bool, start: int = 0,
                 table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replay the method once every h observations (non-overlapping weeks), past data only.

    `start` (0..h-1) shifts which day of the week the replay uses."""
    sig, z = standardized(s, h, cfg["ewma_lambda"], is_yield)
    tab = candidate_table(s) if table is None else table
    cols, vals = list(tab), tab.to_numpy()
    W, M, zv, rows = cfg["window"], cfg["min_window"], z.to_numpy(), []
    for t in range(len(s) - 1 - h - start, 0, -h):
        known = zv[max(0, t - h - W + 1):t - h + 1]             # outcomes complete by time t
        known = known[np.isfinite(known)]
        if len(known) < M or not np.isfinite(zv[t]):
            continue
        lv = pick_levels(s.iloc[t:t + 1], float(sig.iloc[t]), cfg["level_band"], is_yield,
                         {c: v for c, v in zip(cols, vals[t]) if v == v})
        pr = probabilities(known, lv["up"], lv["dn"])
        q10, q90 = np.quantile(known, [.1, .9])
        rows.append({"date": s.index[t], "p_bear": pr[0], "p_base": pr[1], "p_bull": pr[2],
                     "outcome": 0 if zv[t] < lv["dn"] else 2 if zv[t] > lv["up"] else 1,
                     "in80": q10 <= zv[t] <= q90})
    return pd.DataFrame(rows[::-1])


def rps(p: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Ranked probability score for three ordered outcomes (0 is perfect)."""
    o = np.eye(3)[outcome]
    return ((np.cumsum(p, 1) - np.cumsum(o, 1))[:, :2] ** 2).sum(1) / 2


def evaluate(bt: pd.DataFrame, gate: dict[str, Any], warm: int = 52) -> dict[str, Any]:
    """Calibration and skill. The benchmark is the average outcome frequency seen before each week."""
    if len(bt) < max(int(gate["min_weeks"]), warm + 30):
        return {"publish": False, "weeks": len(bt), "reason": f"only {len(bt)} test weeks"}
    p, o = bt[["p_bear", "p_base", "p_bull"]].to_numpy(), bt["outcome"].to_numpy(int)
    freq = np.bincount(o, minlength=3) / len(o)
    gap = p.mean(0) - freq
    past = np.cumsum(np.eye(3)[o], 0) / np.arange(1, len(o) + 1)[:, None]
    ref, mine = rps(past[warm - 1:-1], o[warm:]), rps(p[warm:], o[warm:])
    d = ref - mine                                               # positive: better than average
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    cov, fails = float(bt["in80"].mean()), []
    if np.abs(gap).max() > gate["max_frequency_gap"]:
        fails.append(f"forecast frequencies are off by {np.abs(gap).max():.0%}")
    if not gate["coverage_80"][0] <= cov <= gate["coverage_80"][1]:
        fails.append(f"the 80% range held {cov:.0%} of the time")
    return {"publish": not fails, "reason": "; ".join(fails), "weeks": len(bt), "coverage80": cov,
            "predicted": p.mean(0).tolist(), "observed": freq.tolist(), "max_gap": float(np.abs(gap).max()),
            "skill": float(d.mean() / ref.mean()),
            "skill_ci": [float((d.mean() - half) / ref.mean()), float((d.mean() + half) / ref.mean())],
            "confidence": "Moderate" if d.mean() - half > 0 else "Low"}


def evaluate_all(bts: list[pd.DataFrame], gate: dict[str, Any]) -> dict[str, Any]:
    """Judge the method on every starting day. One failing day blocks publishing, and `Moderate`
    needs every day to beat the benchmark, so a lucky sampling day cannot lift the label."""
    evs = [evaluate(b, gate) for b in bts]
    bad = next((e for e in evs if not e["publish"]), None)
    if bad or any("skill" not in e for e in evs):
        return bad | {"weeks": min(e["weeks"] for e in evs)}
    cov = [e["coverage80"] for e in evs]
    return {"publish": True, "reason": "", "weeks": min(e["weeks"] for e in evs), "starts": len(evs),
            "coverage80": float(np.mean(cov)), "coverage80_range": [min(cov), max(cov)],
            "max_gap": max(e["max_gap"] for e in evs), "skill": float(np.mean([e["skill"] for e in evs])),
            "skill_ci_worst": min(e["skill_ci"][0] for e in evs),
            "starts_beating": sum(e["confidence"] == "Moderate" for e in evs),
            "confidence": "Moderate" if all(e["confidence"] == "Moderate" for e in evs) else "Low"}


def reliability(bts: list[pd.DataFrame], bins: int = 5) -> list[dict[str, float]]:
    """Pooled forecasts in equal-sized groups: average forecast against how often it happened."""
    p = np.concatenate([b[f"p_{k}"].to_numpy() for b in bts for k in NAMES])
    y = np.concatenate([(b["outcome"].to_numpy() == i).astype(float) for b in bts for i in range(3)])
    return [{"forecast": float(p[g].mean()), "observed": float(y[g].mean()), "n": int(len(g))}
            for g in np.array_split(np.argsort(p, kind="stable"), bins)]


def forecast(sym: str, name: str, s: pd.Series, h: int, cfg: dict[str, Any], is_yield: bool,
             asset_class: str) -> tuple[dict[str, Any], pd.DataFrame]:
    """Current scenarios for one asset plus its walk-forward record."""
    s = s.dropna()
    tab = candidate_table(s)
    bts = [walk_forward(s, h, cfg, is_yield, k, tab) for k in range(h)]
    ev = evaluate_all(bts, cfg["publish_gate"])
    bt = pd.concat([b for b in bts if len(b)]) if any(len(b) for b in bts) else bts[0]
    last = s.index[-1]
    day = last if last.tzinfo else last.tz_localize("UTC")
    target = expected_sessions(asset_class, day + pd.Timedelta(days=1), day + pd.Timedelta(days=20))[h - 1]
    out = {"symbol": sym, "name": name, "made_on": str(last.date()), "target": str(target.date()),
           "spot": float(s.iloc[-1]), "unit": "yield" if is_yield else "price", "test": ev}
    if not ev["publish"]:
        return out, bt
    sig, z = standardized(s, h, cfg["ewma_lambda"], is_yield)
    sg, known = float(sig.iloc[-1]), z.dropna().tail(cfg["window"]).to_numpy()
    lv = pick_levels(s, sg, cfg["level_band"], is_yield)
    pr = probabilities(known, lv["up"], lv["dn"])
    spot = out["spot"]
    px = (lambda q: spot + q * sg) if is_yield else (lambda q: spot * float(np.exp(q * sg)))
    med = {k: px(float(np.median(v))) if len(v) else None for k, v in (
        ("bear", known[known < lv["dn"]]), ("base", known[(known >= lv["dn"]) & (known <= lv["up"])]),
        ("bull", known[known > lv["up"]]))}
    parts = (known[known < lv["dn"]], known[(known >= lv["dn"]) & (known <= lv["up"])], known[known > lv["up"]])
    span = {k: [px(float(x)) for x in np.quantile(v, (.1, .9))] if len(v) else None for k, v in zip(NAMES, parts)}
    return out | {"prob": dict(zip(NAMES, map(float, pr))), "upper": lv["upper"], "lower": lv["lower"],
                  "upper_label": lv["upper_label"], "lower_label": lv["lower_label"], "typical": med, "scenario_range": span,
                  "range80": [px(float(np.quantile(known, .1))), px(float(np.quantile(known, .9)))],
                  "sigma_week_pct": sg * 100}, bt


def rounded(prob: dict[str, float]) -> dict[str, int]:
    """Whole percentages that still add to 100 (largest remainder)."""
    f = {k: int(v * 100) for k, v in prob.items()}
    for k in sorted(prob, key=lambda k: f[k] - prob[k] * 100)[:100 - sum(f.values())]:
        f[k] += 1
    return f


# ------------------------------------------------------------------ ledger
def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Read and verify the append-only, hash-chained forecast file."""
    rows, prev = [], ""
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        r = json.loads(line)
        h = r.pop("hash")
        if hashlib.sha256((prev + json.dumps(r, sort_keys=True)).encode()).hexdigest() != h:
            raise ValueError(f"{path}: record {len(rows) + 1} was changed after it was written")
        prev = h
        rows.append(r | {"hash": h})
    return rows


def append(path: Path, rows: list[dict[str, Any]], key: tuple[str, ...]) -> int:
    """Append rows whose `key` is new. Existing records are never rewritten."""
    old = read_ledger(path)
    seen, prev, new = {tuple(r[k] for k in key) for r in old}, old[-1]["hash"] if old else "", []
    for r in rows:
        k = tuple(r[x] for x in key)
        if k in seen:
            continue
        seen.add(k)
        prev = hashlib.sha256((prev + json.dumps(r, sort_keys=True)).encode()).hexdigest()
        new.append(json.dumps(r | {"hash": prev}, sort_keys=True))
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(new) + "\n")
    return len(new)


def record(path: Path, forecasts: list[dict[str, Any]]) -> int:
    """Append published weekly scenarios once per asset and date."""
    keep = ("symbol", "made_on", "target", "spot", "upper", "lower", "prob", "range80")
    return append(path, [{k: f[k] for k in keep} for f in forecasts if "prob" in f], ("symbol", "made_on"))


def score_ledger(rows: list[dict[str, Any]], px: dict[str, pd.Series]) -> dict[str, Any]:
    """Score forecasts whose target close is known. Others stay pending."""
    done = []
    for r in rows:
        s = px.get(r["symbol"])
        if s is None:
            continue
        s = s.dropna()
        days = s.index.strftime("%Y-%m-%d")
        if r["target"] not in days:
            continue
        v = float(s.iloc[list(days).index(r["target"])])
        o = 0 if v < r["lower"] else 2 if v > r["upper"] else 1
        p = np.array([[r["prob"][k] for k in NAMES]])
        done.append({**r, "actual": v, "outcome": NAMES[o], "rps": float(rps(p, np.array([o]))[0]),
                     "in80": r["range80"][0] <= v <= r["range80"][1]})
    return {"recorded": len(rows), "scored": len(done), "pending": len(rows) - len(done), "rows": done,
            "mean_rps": float(np.mean([d["rps"] for d in done])) if done else None,
            "coverage80": float(np.mean([d["in80"] for d in done])) if done else None}
