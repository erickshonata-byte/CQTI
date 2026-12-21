"""BTC-USD current movement from hourly bars (PROTOTYPE, descriptive). Writes btc_now.json for charting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

d = yf.download("BTC-USD", period="60d", interval="1h", progress=False, auto_adjust=False)
d.columns = d.columns.get_level_values(0)
d.index = pd.to_datetime(d.index, utc=True)
now, c = pd.Timestamp.now(tz="UTC"), d["Close"]
live = float(c.iloc[-1])
wib = c.index.tz_convert("Asia/Jakarta")
print(f"now {now.tz_convert('Asia/Jakarta'):%a %d %b %H:%M} WIB; last bar {wib[-1]:%d %b %H:%M}; live {live:,.0f}")
for h in (1, 4, 12, 24, 72, 168):
    i = c.index.searchsorted(c.index[-1] - pd.Timedelta(hours=h))
    print(f"{h}h {live / c.iloc[i] - 1:+.2%}", end="  ")
print()
for n in (24, 72, 168):
    w = d.tail(n)
    lo, hi = float(w.Low.min()), float(w.High.max())
    print(f"{n}h low {lo:,.0f} ({w.Low.idxmin().tz_convert('Asia/Jakarta'):%d %b %H:%M}) high {hi:,.0f} "
          f"({w.High.idxmax().tz_convert('Asia/Jakarta'):%d %b %H:%M}) position in range {(live - lo) / (hi - lo):.0%}")
for n in (24, 72, 168):
    m = c.rolling(n).mean()
    print(f"SMA{n}h {m.iloc[-1]:,.0f} price {live / m.iloc[-1] - 1:+.1%} slope 12h {m.iloc[-1] / m.iloc[-13] - 1:+.2%}")
g = c.diff()
rs = g.clip(lower=0).ewm(alpha=1 / 14).mean() / (-g.clip(upper=0)).ewm(alpha=1 / 14).mean()
print(f"hourly RSI14 {(100 - 100 / (1 + rs)).iloc[-1]:.0f}")
r = np.log(c).diff()
v = r.rolling(24).std() * np.sqrt(8760)
print(f"24h realized vol {v.iloc[-1]:.0%}; 60d median {v.median():.0%}; percentile {(v < v.iloc[-1]).mean():.0%}")
z = np.log(live / c.iloc[-25]) / (r.iloc[:-24].tail(24 * 30).std() * np.sqrt(24))
print(f"24h move in units of the prior 30d daily-equivalent sd: {z:+.2f}")
print("biggest hours, 72h:", [(f"{t.tz_convert('Asia/Jakarta'):%d %b %H:%M}", f"{x:+.1%}") for t, x in r.tail(72).loc[lambda s: s.abs().nlargest(5).index].sort_index().items()])
t = c.tail(168)
json.dump({"t": [int(x.timestamp()) for x in t.index], "c": [round(float(x)) for x in t],
           "sma": [round(float(x)) for x in c.rolling(72).mean().tail(168)]},
          open(Path(__file__).with_name("btc_now.json"), "w"), separators=(",", ":"))
