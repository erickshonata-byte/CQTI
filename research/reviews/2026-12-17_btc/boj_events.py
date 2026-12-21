"""BTC-USD and USD/JPY around Bank of Japan rate rises (PROTOTYPE, descriptive, tiny sample).
Rise dates come from secondary sources. Base = last UTC daily close before the decision day."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
import pandas as pd
import yfinance as yf

from cqti.data.storage import Storage, wide_prices

b = wide_prices(Storage(ROOT / "data").read_market(["BTC-USD"]), "close")["BTC-USD"]
j = yf.download("JPY=X", start="2024-01-01", progress=False, auto_adjust=False)["Close"].iloc[:, 0]
j.index = pd.to_datetime(j.index, utc=True)
rows = []
for d in ("2024-03-19", "2024-07-31", "2025-01-24", "2025-12-19", "2026-06-16", "2026-09-18"):
    t = pd.Timestamp(d, tz="UTC")
    p, k = b[b.index < t].iloc[-1], j[j.index < t].iloc[-1]
    w, y = b[b.index >= t].iloc[:10], j[j.index >= t].iloc[:7]
    rows.append({"rise": d, "btc_day": w.iloc[0] / p - 1, "btc_7d": w.iloc[6] / p - 1,
                 "btc_worst_close_10d": w.min() / p - 1, "usdjpy_7_sessions": y.iloc[-1] / k - 1})
t = pd.DataFrame(rows).set_index("rise")
print((t * 100).round(1).to_string(), "\nmedian %\n", (t.median() * 100).round(1).to_string())
r7 = (b.shift(-6) / b.shift(1) - 1).loc["2024-01-01":].dropna()
print(f"all 7-day windows since 2024: median {r7.median():+.1%}, share down {(r7 < 0).mean():.0%}, 10th pct {r7.quantile(.1):+.1%}")
