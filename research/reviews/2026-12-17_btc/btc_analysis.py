"""Descriptive BTC-USD analysis (PROTOTYPE, in-sample). Run: python research/reviews/2026-12-17_btc/btc_analysis.py
Uses stored, completed daily bars only. The live quote is printed separately and not used."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
import numpy as np
import pandas as pd

from backtesting.validation import drop_incomplete_bars
from cqti.config import load_config
from cqti.data.storage import Storage, wide_prices
from cqti.research.features import rsi
from strategies.base import MarketData
from strategies.registry import STRATEGIES

cfg = load_config()
long = drop_incomplete_bars(Storage(ROOT / "data").read_market(["BTC-USD", "ETH-USD", "SPY", "GLD", "UUP"]))
px = wide_prices(long, "close")
b = long[long.symbol == "BTC-USD"].set_index("ts").sort_index()
c, r = b.close, b.close.pct_change()
print(f"sample {c.index[0].date()} to {c.index[-1].date()}, {len(c)} bars; close {c.iloc[-1]:,.0f}")
print("returns:", {n: f"{c.iloc[-1] / c.iloc[-1 - n] - 1:+.1%}" for n in (1, 7, 30, 90, 180, 365)})
ath = c.cummax()
dd = c / ath - 1
print(f"peak close {ath.iloc[-1]:,.0f} on {c.idxmax().date()}, drawdown {dd.iloc[-1]:.1%}")
for n in (20, 50, 100, 200):
    m = c.rolling(n).mean()
    print(f"SMA{n} {m.iloc[-1]:,.0f} price {c.iloc[-1] / m.iloc[-1] - 1:+.1%}, SMA slope 20d {m.iloc[-1] / m.iloc[-21] - 1:+.1%}")
lr = np.log(c).diff()
for n in (30, 90):
    v = lr.rolling(n).std() * np.sqrt(365)
    print(f"vol{n} {v.iloc[-1]:.0%}, 5y percentile {(v.tail(1825) < v.iloc[-1]).mean():.0%}")
print(f"RSI14 {rsi(c).iloc[-1]:.1f}; worst day in 30: {r.tail(30).min():.1%} on {r.tail(30).idxmin().date()}")
vol = b.volume
print(f"volume 7d avg / 90d avg {vol.tail(7).mean() / vol.tail(90).mean():.2f} (vendor aggregate)")
for n in (30, 90, 365):
    w = b.tail(n)
    print(f"range {n}d: low {w.low.min():,.0f} ({w.low.idxmin().date()}) high {w.high.max():,.0f} ({w.high.idxmax().date()})")
R = px.dropna().pct_change().dropna()
print("corr with BTC, 90 / 365 common sessions:", {s: (round(R.tail(90)["BTC-USD"].corr(R.tail(90)[s]), 2),
      round(R.tail(365)["BTC-USD"].corr(R.tail(365)[s]), 2)) for s in R if s != "BTC-USD"})
print(f"1-day 95% VaR {-r.tail(365).quantile(.05):.1%}, 97.5% ES {-r.tail(365)[r.tail(365) <= r.tail(365).quantile(.025)].mean():.1%}")
print("last 10 closes:", [f"{x:,.0f}" for x in c.tail(10)])

print("\nforward returns by state (overlap removed: episodes at least h days apart)")
sma = c.rolling(200).mean()
states = {"all days": pd.Series(True, index=c.index).where(sma.notna(), False),
          "below SMA200": c < sma, "above SMA200": c > sma,
          "30d return <= -25%": c.pct_change(30) <= -0.25,
          "drawdown >= 45%": dd <= -0.45,
          "below SMA200 and 30d <= -25%": (c < sma) & (c.pct_change(30) <= -0.25)}
for h in (30, 90):
    f = c.shift(-h) / c - 1
    for k, s in states.items():
        ok, last = [], None
        for t in c.index[s & f.notna()]:
            if last is None or (t - last).days >= h:
                ok.append(t); last = t
        x = f.loc[ok]
        g = np.random.default_rng(0)
        bs = np.median(g.choice(x, (5000, len(x))), axis=1) if len(x) > 2 else [np.nan]
        print(f"h={h} {k:30s} n={len(x):3d} median {x.median():+.1%} [{np.quantile(bs, .025):+.1%}, {np.quantile(bs, .975):+.1%}] "
              f"share up {(x > 0).mean():.0%} worst {x.min():+.1%} best {x.max():+.1%}")

print("\nstrategy weights at last close (before risk review)")
data = MarketData.from_long(long[long.symbol == "BTC-USD"]).subset(["BTC-USD"]).trim()
for n in ("ts_momentum", "trend_following", "vol_managed", "mean_reversion"):
    p = dict(cfg["strategies"][n].get("params") or {})
    w = STRATEGIES[n](**p).target_weights(data)["BTC-USD"]
    chg = w.index[((w > 0) != (w > 0).shift()).to_numpy()]
    print(f"{n:16s} weight {w.iloc[-1]:.1%}; state since {chg[-1].date()}")
