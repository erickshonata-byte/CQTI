"""mp-1.1: the four revised indicators rebuilt from figures as first known. Rules: PLAN.md. Run: python research/macro_predictors/first_release.py"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402  (also sets the import paths)
from cqti.manifest import build_manifest, sha256_file  # noqa: E402
from cqti.research.stats import benjamini_hochberg  # noqa: E402

IDS = ("UNRATE", "CPIAUCSL", "PERMIT", "M2SL")
NAMES = {"UNRATE": "Unemployment vs 12-month low", "CPIAUCSL": "Inflation", "PERMIT": "Building permits vs year ago", "M2SL": "Real money growth"}
START, END = pd.Timestamp("1999-12-31"), pd.Timestamp("2026-11-30")


def vintages(i: str, days: list[pd.Timestamp], since: pd.Timestamp) -> dict[pd.Timestamp, pd.Series]:
    """`i` as it stood on each day. One request for up to 12 days; every answer is stored."""
    v = ",".join(f"{d:%Y-%m-%d}" for d in days)
    new = not (study.CACHE / f"alfred_{i}_{days[0]:%Y%m}.txt").exists()
    body = study.get(f"alfred_{i}_{days[0]:%Y%m}", f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={','.join([i] * len(days))}&vintage_date={v}&cosd={since:%Y-%m-%d}&coed={days[-1]:%Y-%m-%d}")
    if new:
        time.sleep(.5)
    t = pd.read_csv(io.StringIO(body), index_col=0, parse_dates=True, na_values=".")
    if t.shape[1] != len(days):
        raise ValueError(f"{i} {days[0]:%Y-%m}: {t.shape[1]} versions for {len(days)} days")
    return {d: t.iloc[:, k].dropna() for k, d in enumerate(days)}


def collect() -> dict[str, dict[pd.Timestamp, pd.Series]]:
    out = {i: vintages(i, [START], pd.Timestamp("1950-01-01")) for i in IDS}
    ends = list(pd.date_range(START, END, freq="ME")[1:])
    for k in range(0, len(ends), 12):
        for i in IDS:
            out[i] |= vintages(i, ends[k:k + 12], ends[k] - pd.DateOffset(months=20))
    return out


def value(name: str, V: dict[str, pd.Series]) -> pd.Series:
    """The indicator over all months of one version, dated by the month it describes."""
    if name == "UNRATE":
        return V[name] - V[name].rolling(12).min()
    if name == "M2SL":
        return (V["M2SL"] / V["CPIAUCSL"]).dropna().pct_change(12, fill_method=None)
    return V[name].pct_change(12, fill_method=None)


def indicators(A: dict[str, dict[pd.Timestamp, pd.Series]]) -> dict[str, pd.Series]:
    """Known at each month end: earlier months from the START version (one month late), later ones from their own version."""
    out = {}
    for i in IDS:
        old = value(i, {k: A[k][START] for k in IDS}).dropna()
        old.index = old.index + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
        rows = {}
        for d in A[i]:
            x = value(i, {k: A[k][d] for k in IDS}).dropna()
            if len(x) and (d - x.index[-1]).days < 120:                 # nothing recent on file: no value, never the old one
                rows[d] = float(x.iloc[-1])
        out[NAMES[i]] = pd.concat([old[old.index < START], pd.Series(rows).sort_index()])
    return out


def main() -> None:
    P, F = indicators(collect()), {"TB3MS": study.fred("TB3MS")}
    base = json.loads(Path(study.__file__).with_name("results.json").read_text(encoding="utf-8"))
    bill, fresh = F["TB3MS"].resample("ME").last() / 1200, {}
    for mkt, s in (("S&P 500", "^GSPC"), ("Nasdaq", "^IXIC")):
        c = study.yahoo(s).resample("ME").last()[:END]
        ex = np.log(c).diff() - bill.reindex(c.index).shift(1)
        for h in study.HORIZONS:
            y = ex.rolling(h).sum().shift(-h)
            for k, x in P.items():
                fresh[mkt, h, k] = study.out_of_sample(x.reindex(y.index), y, study.SIGN[k], h)
    tests, pairs = [], []
    for t in base["tests"]:
        key = (t["market"], t["horizon"], t["indicator"])
        n = fresh.get(key)
        tests.append({**t, **n, "data": "first release"} if n else {**t, "data": "revised" if t["indicator"] in ("Jobless claims vs year ago", "National activity (3-mo avg)", "Financial conditions") else "not revised"})
        if n:
            pairs.append({"market": key[0], "horizon": key[1], "indicator": key[2], "r2_revised": t["r2"], "r2_first": n["r2"], "p_revised": t["p"], "p_first": n["p"], "n": n["n"], "n_revised": t["n"]})
    for t, k in zip(tests, benjamini_hochberg([t["p"] for t in tests], 0.10)):
        t["fdr"], t["supported"] = bool(k), bool(k and t["r2"] > 0 and t["r2_early"] > 0 and t["r2_late"] > 0)
    out = {"version": "mp-1.1", "supported": sum(t["supported"] for t in tests), "tests": tests, "revised_against_first": pairs,
           "manifest": build_manifest("macro_first_release", files={p.name: sha256_file(p) for p in sorted(study.CACHE.glob("alfred_*.txt"))})}
    Path(__file__).with_name("first_release.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"supported: {out['supported']} of {len(tests)}")
    for p in pairs:
        print(f"{p['market']:8s} {p['horizon']:2d}m {p['indicator']:30s} R2 revised {100 * p['r2_revised']:6.2f}%  first {100 * p['r2_first']:6.2f}%   p {p['p_revised']:.3f} -> {p['p_first']:.3f}  n {p['n_revised']}/{p['n']}")


if __name__ == "__main__":
    main()
