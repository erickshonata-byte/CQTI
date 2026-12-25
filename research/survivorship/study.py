"""Survivorship bias, measured. Method: README.md. Run: python research/survivorship/study.py  (writes results.json)"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from cqti.intelligence.desk_data import FRENCH, download  # noqa: E402
from cqti.manifest import build_manifest, sha256_file  # noqa: E402

CACHE, SEED, START = ROOT / "data" / "raw" / "survivorship", 20261225, "2010-01-04"
MEMBERS = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components.csv"


def get(name: str, url: str) -> bytes:
    p = CACHE / name
    if not p.exists():
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45) as r:
            b = r.read()
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    return p.read_bytes()


def french_deciles(blob: bytes) -> pd.DataFrame:
    """Monthly value-weighted returns of the ten momentum portfolios, as fractions (first table of the file)."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    rows, on = [], False
    for x in z.read(z.namelist()[0]).decode("latin-1").splitlines():
        c = [q.strip() for q in x.split(",")]
        if len(c) == 11 and len(c[0]) == 6 and c[0].isdigit():
            rows.append(c)
            on = True
        elif on:
            break
    d = pd.DataFrame(rows).set_index(0).astype(float)
    d.index = pd.to_datetime(d.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    return d.where(d > -99) / 100


def momentum(px: pd.DataFrame) -> pd.Series:
    """Best tenth minus worst tenth on the return from 12 to 1 months ago, earned in the following month."""
    r, score = px.pct_change(fill_method=None), (px.shift(1) / px.shift(12) - 1)
    q = score.rank(axis=1, pct=True).shift(1)
    return (r.where(q > .9).mean(axis=1) - r.where(q <= .1).mean(axis=1)).where(q.notna().sum(axis=1) >= 100).dropna()


def yearly(r: pd.Series) -> float:
    return float((1 + r).prod() ** (12 / len(r)) - 1)


def boot(x: np.ndarray, block: int = 12, n: int = 5000) -> list[float]:
    g = np.random.default_rng(SEED)
    i = (g.integers(0, len(x) - block + 1, (n, len(x) // block + 1))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)]
    return [float(q) for q in np.quantile(12 * x[i].mean(axis=1), [.025, .975])]


def main() -> None:
    h = pd.read_csv(io.BytesIO(get("members.csv", MEMBERS)), index_col=0, parse_dates=True)["tickers"]
    then, today = (set(h[:t].iloc[-1].split(",")) for t in (START, "2026-12-24"))
    p = CACHE / "prices.parquet"
    if not p.exists():
        c = download([s.replace(".", "-") for s in sorted(today)] + ["RSP", "SPY"], "2008-12-01")["close"]
        c.index = pd.DatetimeIndex(c.index).tz_localize(None)
        c.to_parquet(p)
    px = pd.read_parquet(p).resample("ME").last()[:"2026-11-30"]
    R = px.pct_change(fill_method=None)["2010-01-31":]
    ours = R.drop(columns=["RSP", "SPY"]).mean(axis=1)
    gap = ours - R["RSP"]
    F = french_deciles(get("momentum10.zip", FRENCH + "10_Portfolios_Prior_12_2_CSV.zip"))
    crsp = (F[10] - F[1]).dropna()
    mine = momentum(px.drop(columns=["RSP", "SPY"]))["2010-01-31":]
    both = pd.concat([mine, crsp], axis=1, keys=["survivors", "crsp"]).dropna()
    stat = lambda x: {"a_year": float(12 * x.mean()), "vol": float(x.std() * 12 ** .5), "sharpe": float(x.mean() / x.std() * 12 ** .5), "range": boot(x.to_numpy()), "from": str(x.index[0].date()), "to": str(x.index[-1].date()), "months": len(x)}  # noqa: E731
    out = {"members_then": len(then), "still_listed_as_member": len(then & today), "gone_share": 1 - len(then & today) / len(then), "members_with_prices": int(px.shape[1] - 2), "with_prices_in_2010": int(px["2010-01-31":].iloc[0].drop(["RSP", "SPY"]).notna().sum()),
           "equal_weight": {"today_members": yearly(ours), "rsp": yearly(R["RSP"]), "spy": yearly(R["SPY"]), "gap": yearly(ours) - yearly(R["RSP"]), "gap_mean": float(12 * gap.mean()), "gap_range": boot(gap.to_numpy()), "months": len(gap),
                            "growth_of_100": {"today_members": float(100 * (1 + ours).prod()), "rsp": float(100 * (1 + R["RSP"]).prod())}},
           "momentum": {"survivors": stat(both["survivors"]), "crsp": stat(both["crsp"]), "crsp_all": stat(crsp)},
           "manifest": build_manifest("survivorship", seed=SEED, files={x.name: sha256_file(x) for x in sorted(CACHE.iterdir())})}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "manifest"}, indent=1))


if __name__ == "__main__":
    main()
