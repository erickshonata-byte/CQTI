"""PROTOTYPE. Chance that LIT (Lighter) and PONS end higher, flat or lower 1 to 14 days ahead.

Rule fixed before the first run. Two variants, both reported:
  base  = share of past h-day moves, in volatility units, that were up, flat or down
  trend = the same share among days on the same side of the 20-day average as today, shrunk to base (weight 30)
Flat = a move below 0.25 of the normal h-day move. Test: expanding window, only outcomes known at the time, against equal thirds.
Usage: python trend_probability.py <folder with CoinGecko market_chart daily JSON> <output.json>"""
import json, sys
import numpy as np, pandas as pd

BAND, MA, K, MIN, HS = 0.25, 20, 30, 60, range(1, 15)

def load(path):
    p = json.load(open(path))["prices"]
    s = pd.Series([x[1] for x in p], index=pd.to_datetime([x[0] for x in p], unit="ms"))
    live = float(s.iloc[-1]); s = s[s.index == s.index.normalize()]
    return s[~s.index.duplicated()], live

def labels(s, h):
    m = np.log(s); sd = np.sqrt((m.diff() ** 2).ewm(alpha=0.06, min_periods=20).mean()) * np.sqrt(h)
    z = (m.shift(-h) - m) / sd
    return pd.DataFrame({"up": z > BAND, "flat": z.abs() <= BAND, "down": z < -BAND}).astype(float).where(z.notna())

def probs(Y, side, t, h):
    """Uses rows whose h-day outcome was known at row t."""
    k = slice(0, t - h + 1); y = Y.iloc[k].dropna()
    if len(y) < MIN: return None
    b = y.mean().to_numpy(); same = y[side.iloc[k].reindex(y.index) == side.iloc[t]]
    return b, (same.sum().to_numpy() + K * b) / (len(same) + K)

def run(s):
    side, n, out = (s > s.rolling(MA).mean()), len(s), []
    rng = np.random.default_rng(20261218)
    for h in HS:
        Y = labels(s, h); b, c = probs(Y, side, n - 1, h); y = Y.dropna(); L = max(h, 5); up = y["up"].to_numpy()
        boot = [up[(rng.integers(0, len(up) - L + 1, len(up) // L + 1)[:, None] + np.arange(L)).ravel()[:len(up)]].mean() for _ in range(2000)]
        rows = [(*probs(Y, side, t, h), Y.iloc[t].to_numpy()) for t in range(n - h) if probs(Y, side, t, h) and Y.iloc[t].notna().all()]
        r = dict(h=h, base=b.tolist(), trend=c.tolist(), up_90=np.quantile(boot, [.05, .95]).tolist(), n=len(y), tests=len(rows))
        if len(rows) >= 30:
            B, C, O = (np.array([q[i] for q in rows]) for i in range(3)); br = lambda p: ((p - O) ** 2).sum(1)
            r["brier"] = dict(thirds=br(1/3).mean(), base=br(B).mean(), trend=br(C).mean())
            for nm, p in (("base", B), ("trend", C)):
                d = br(1/3) - br(p); d0 = d - d.mean(); q = h + 2
                v = (d0 @ d0 + 2 * sum((1 - j / (q + 1)) * (d0[j:] @ d0[:-j]) for j in range(1, q + 1))) / len(d)
                r["brier"]["t_" + nm] = float(d.mean() / np.sqrt(v / len(d)))
        out.append(r)
    m = np.log(s); ma = s.rolling(MA).mean().iloc[-1]
    return dict(start=str(s.index[0].date()), last=str(s.index[-1]), days=n, gaps=int((s.index.to_series().diff().dt.days > 1).sum()),
                price=float(s.iloc[-1]), ma20=float(ma), above=bool(side.iloc[-1]), chg7=float(s.iloc[-1] / s.iloc[-8] - 1), chg30=float(s.iloc[-1] / s.iloc[-31] - 1),
                high=float(s.max()), high_date=str(s.idxmax().date()), daily_vol=float(np.sqrt((m.diff() ** 2).ewm(alpha=.06).mean().iloc[-1])),
                max_move=float(m.diff().abs().max()), forecast=out)

if __name__ == "__main__":
    R = {}
    for c, nm in (("lighter", "LIT"), ("pons", "PONS")):
        s, live = load(f"{sys.argv[1]}/{c}.d.json"); R[nm] = {**run(s), "live": live}
    json.dump(R, open(sys.argv[2], "w"), indent=1)
    for nm, r in R.items():
        print(nm, {k: v for k, v in r.items() if k != "forecast"})
        for f in r["forecast"]:
            print(f["h"], "base", np.round(f["base"], 3), "trend", np.round(f["trend"], 3), "up90", np.round(f["up_90"], 2), f["n"], f["tests"], {k: round(v, 3) for k, v in f.get("brier", {}).items()})
