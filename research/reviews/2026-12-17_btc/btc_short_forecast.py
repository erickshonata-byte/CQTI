"""BTC-USD range forecast for the next two 00:00 UTC marks (07:00 WIB). PROTOTYPE.

Filtered historical simulation: past h-hour log returns divided by the hourly EWMA volatility known
at their start, rescaled to current volatility. Coverage is tested walk-forward (trailing data only).
Settings were fixed before running: EWMA half-life 72 hours, 180-day window of past returns."""
import numpy as np
import pandas as pd
import yfinance as yf

HL, WIN = 72, 180 * 24
raw = yf.download("BTC-USD", start=(pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=720)).strftime("%Y-%m-%d"), interval="1h", progress=False, auto_adjust=False)
c = raw["Close"].iloc[:, 0]
c.index = pd.to_datetime(c.index, utc=True)
now = pd.Timestamp.now(tz="UTC")
live, c = float(c.iloc[-1]), c[c.index + pd.Timedelta(hours=1) <= now]      # completed hours only
full = pd.date_range(c.index[0], c.index[-1], freq="h")
print(f"now {now:%Y-%m-%d %H:%M} UTC, live {live:,.0f}; hourly bars {len(c)}, missing hours {len(full) - len(c)}")
p = np.log(c.reindex(full))                                       # gaps stay missing
r = p.diff()
s = np.sqrt((r ** 2).ewm(halflife=HL, min_periods=200).mean())
print(f"hourly EWMA vol {s.iloc[-1]:.3%} = {s.iloc[-1] * np.sqrt(8760):.0%} annualized")
Q = [.025, .10, .25, .5, .75, .90, .975]
for name, end in (("tonight", now.normalize() + pd.Timedelta(days=1)),
                  ("tomorrow", now.normalize() + pd.Timedelta(days=2))):
    h = max(1, round((end - now) / pd.Timedelta(hours=1)))
    z = (p.shift(-h) - p) / (s * np.sqrt(h))                      # indexed by start time
    known = z.shift(h)                                           # outcome known h hours later
    q = {k: known.rolling(WIN, min_periods=WIN // 2).quantile(k) for k in Q}
    print(f"\n{name}: to {end:%Y-%m-%d %H:%M} UTC ({h} h)")
    x = {k: live * np.exp(q[k].iloc[-1] * s.iloc[-1] * np.sqrt(h)) for k in Q}
    print("  quantiles:", {k: f"{v:,.0f} ({v / live - 1:+.1%})" for k, v in x.items()})
    w = known.tail(WIN).dropna()
    print(f"  share of past 180d outcomes up {(w > 0).mean():.0%}, about {len(w) // h} independent periods")
    hot = s > s.rolling(WIN, min_periods=WIN // 2).quantile(.8)
    for lo, hi in ((.25, .75), (.10, .90), (.025, .975)):
        ok = z.notna() & q[lo].notna()
        ins = ((z > q[lo]) & (z < q[hi]))[ok]
        print(f"  coverage {hi - lo:.0%} band: {ins.mean():.1%} all, {ins[hot[ok]].mean():.1%} when vol is high (n={ok.sum()}, overlapping)")
    e = z.iloc[::h].dropna()                                      # non-overlapping starts
    prev = ((p - p.shift(24)).reindex(e.index))
    d = pd.concat([e, prev], axis=1).dropna()
    k = (np.sign(d.iloc[:, 0]) == np.sign(d.iloc[:, 1]))
    print(f"  direction test: next move has the sign of the last 24h move {k.mean():.1%} of the time "
          f"(n={len(k)}, 95% +/-{1.96 * np.sqrt(.25 / len(k)):.1%})")
print(f"\nlast 24h change {live / np.exp(p.iloc[-25]) - 1:+.1%}; 24h range {float(raw['Low'].iloc[-24:].min().iloc[0]):,.0f} to {float(raw['High'].iloc[-24:].max().iloc[0]):,.0f}")
