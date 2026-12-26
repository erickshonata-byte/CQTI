"""Join the collected data, the market section and the engines into one research package for the page.

Each block runs on its own. If one fails, its chapter says what is missing and the rest of the page still builds."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from ..config import REPO_ROOT
from . import desk, desk_data, desk_view, lab_build, report
from .official import Fetcher

Row = dict[str, Any]
STRESS = {"SPY": "US large stocks", "^NDX": "Nasdaq 100", "IWM": "US small stocks", "EEM": "Emerging markets", "MCHI": "Chinese stocks", "EWJ": "Japanese stocks", "VGK": "European stocks", "XLK": "Technology", "XLF": "Financials",
          "XLE": "Energy", "XLV": "Health care", "XLP": "Consumer staples", "XLU": "Utilities", "XLY": "Consumer cyclical", "XLI": "Industrials", "XLB": "Materials", "XLC": "Communication", "XLRE": "Real estate",
          "IEF": "Medium Treasuries", "TLT": "Long Treasuries", "LQD": "Investment-grade bonds", "HYG": "High-yield bonds", "GLD": "Gold", "UUP": "Dollar", "USO": "Oil", "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum"}


def note_values(m: Row, R: Row) -> dict[str, float]:
    """Every number desk.yaml may refer to."""
    return report.names(m["macro"]["facts"], m["rows"], m["relative"], m["corr"]) | desk_view.names(R) | lab_build.names(R.get("lab"))


def notes(day: Any, m: Row, R: Row, folder: Path | None = None) -> Row:
    """The desk's written research for `day`, with today's numbers filled in. Empty when there is none."""
    p = (folder or REPO_ROOT / "research" / "market_reports") / str(day) / "desk.yaml"
    if not p.exists():
        return {}
    text, values = yaml.safe_load(p.read_text(encoding="utf-8")), note_values(m, R)
    lost = sorted(set(re.findall(r"\{(\w+)\|", json.dumps(text, default=str))) - set(values))
    if lost:                                               # all of them at once, because a build is slow
        raise KeyError(f"numbers not available today: {', '.join(lost)}")
    return report.walk(text, values)


def prices(raw: Row, m: Row, now: pd.Timestamp) -> pd.DataFrame:
    """Completed daily closes, with the market section's own Bitcoin and Ethereum closes."""
    px = raw["long"]["close"].copy()
    px.index = pd.to_datetime(px.index)
    for s in ("BTC-USD", "ETH-USD"):
        if s in m["prices"]:
            x = desk.naive(m["prices"][s])
            x.index = x.index.normalize()
            px = px.reindex(px.index.union(x.index))
            px[s] = x.combine_first(px[s]) if s in px else x
    for s in ("GC=F", "CL=F", "DX-Y.NYB", "^GSPC", "^NDX"):  # not in an older saved download: use the market section's closes
        if s not in px and s in m["prices"]:
            x = desk.naive(m["prices"][s])
            px[s] = x.set_axis(x.index.normalize()).reindex(px.index)
    # Yahoo dates the first hours of Monday's futures and currency session to Sunday. Only crypto really closes on a weekend.
    px.loc[px.index.day_of_week >= 5, [c for c in px if not str(c).endswith("-USD")]] = float("nan")
    px = px.dropna(how="all")
    return px[px.index < now.tz_convert("UTC").tz_localize(None).normalize()]


def net_liquidity(data: Row) -> pd.Series | None:
    """Fed assets minus the Treasury's account minus reverse repos, US$ trillion, weekly."""
    if any(data.get(k) is None for k in ("WALCL", "WTREGEN", "RRPONTSYD")):
        return None
    w = pd.concat([data["WALCL"] / 1e6, data["WTREGEN"] / 1e6, data["RRPONTSYD"].reindex(data["WALCL"].index, method="ffill", limit=5) / 1e3], axis=1).dropna()
    return w.iloc[:, 0] - w.iloc[:, 1] - w.iloc[:, 2]


def changes(reports: Path, today: str, m: Row) -> Row | None:
    """The same figures from the last saved dashboard before today."""
    old = sorted(p for p in reports.glob("dashboard/*/data.json") if p.parent.name < today)
    if not old:
        return None
    try:
        j = json.loads(old[-1].read_text(encoding="utf-8"))["market"]
    except (ValueError, KeyError):
        return None
    out, A, B, F, G = [], m["rows"], j["cross_asset"], m["macro"]["facts"], j["facts"]
    for s, n, unit in (("^GSPC", "S&P 500", "%"), ("^NDX", "Nasdaq 100", "%"), ("BTC-USD", "Bitcoin", "%"), ("GC=F", "Gold", "%"), ("CL=F", "Oil", "%"), ("DX-Y.NYB", "Dollar index", "%"), ("^VIX", "VIX", "pt"), ("US10Y", "10-year yield", "bp")):
        if s in A and s in B and A[s]["date"] > B[s]["date"]:
            a, b = A[s]["last"], B[s]["last"]
            out.append({"name": n, "old": b, "new": a, "dec": A[s]["dec"], "unit": unit, "change": 100 * (a / b - 1) if unit == "%" else 100 * (a - b) if unit == "bp" else a - b})
    for k, n in (("hy_spread", "High-yield spread"),):
        if k in F and k in G and F[k] != G[k]:
            out.append({"name": n, "old": G[k], "new": F[k], "dec": 2, "unit": "bp", "change": 100 * (F[k] - G[k])})
    return {"date": old[-1].parent.name, "rows": out, "stance": (j["stance"][0], m["stance"][0])}


def build(raw: Row, data: Row, m: Row, fx: Row, r: Row, cfg: Row, root: Path, reports: Path, now: pd.Timestamp) -> Row:
    out: Row = {"errors": dict(raw["errors"]), "cfg": cfg, "raw": {k: raw.get(k) for k in raw if k.startswith(("fred ", "uk_", "ea_", "funding", "oi ", "dvol")) or k == "stablecoins"}}

    def put(k: str, fn: Callable[[], Any]) -> Any:
        try:
            out[k] = fn()
        except Exception as e:                             # named on the page, never hidden
            out[k] = None
            out["errors"][f"chapter {k}"] = f"{type(e).__name__}: {e}"[:200]
        return out[k]
    out["accuracy"], out["models"], out["halves"] = desk.accuracy(fx["live"].get("log") or []), desk.model_scores(fx), desk.replay_halves(fx)
    put("changes", lambda: changes(reports, str(now.tz_convert("Asia/Jakarta").date()), m))
    cot = put("positioning", lambda: desk.positioning({k: v for k, v in m["macro"]["series"].items()}, {s: x["name"] for s, x in m["assets"].items()})) or []
    if raw.get("long") is None:
        return out
    px = prices(raw, m, now)
    g = lambda s: px[s].dropna()  # noqa: E731
    out["as_of"] = str(g("SPY").index[-1].date())
    br = put("breadth", lambda: desk.breadth(raw["stocks"]["close"], raw["stocks"]["volume"], raw["weights"], raw["members"], g("SPY"), g("RSP"))) if raw.get("stocks") and raw.get("weights") is not None else out.setdefault("breadth", None)
    out["names"] = raw["members"]["name"].to_dict() if raw.get("members") is not None else {}
    y10, be = data.get("DGS10"), data.get("T10YIE")
    S = {c: g(c) for c in px if px[c].notna().sum() > 300} | {"HYIEF": (px["HYG"] / px["IEF"]).dropna()}
    if "US10Y" in m["prices"]:
        S["US10Y"] = desk.naive(m["prices"]["US10Y"])
    if be is not None:
        S["BE10"] = be
        if y10 is not None:
            S["REAL10"] = (y10 - be).dropna()
    liq = net_liquidity(data)
    out["net_liquidity"] = liq
    put("relations", lambda: desk.relationships(S, cfg["correlations"]))
    put("btc_liquidity", lambda: desk.liquidity_link(g("BTC-USD"), liq) if liq is not None else None)
    put("flows", lambda: desk.flows(raw, cfg["funds"]))
    sec = put("sectors", lambda: desk.sectors(px, raw, cfg, br))
    put("appetite", lambda: desk.risk_appetite(out["flows"] or [], cot, {"cyc_def": sec["pairs"]["Cyclical minus defensive"]["m1"], "hy_ief": desk.ret(g("HYG"), 21) - desk.ret(g("IEF"), 21)}))
    put("volatility", lambda: desk.volatility(px, raw, g("^GSPC"), g("BTC-USD"), g("ETH-USD")))
    put("earnings", lambda: desk.earnings(raw, raw.get("members")))
    p = r.get("portfolio")
    weights = {"Example portfolio": cfg["monte_carlo"]["reference_portfolio"]}
    if p and p["latest"]["targets"]:
        weights["Research portfolio"] = {s: float(w) for s, w in p["latest"]["targets"].items() if abs(w) > 1e-6}
    names = {s: n for s, n in STRESS.items() if s in px} | {s: s for ws in weights.values() for s in ws if s in px and s not in STRESS}
    drivers = {"yield10": S.get("US10Y"), "spread": data.get("BAMLH0A0HYM2"), "liquidity": liq}
    e = put("engines", lambda: desk.engines(px, drivers, names, weights, cfg, root / "processed" / "desk")) or {}
    out |= {"regimes": e.get("regimes"), "paths": e.get("paths"), "stress": e.get("stress"), "stress_names": names}
    if e:
        f = put("factors", lambda: desk.factors(px, raw, cfg, e["regimes"]["^GSPC"]["trend"]))
        put("attribution", lambda: desk.attribution(p and p["nav"], p and p["primary"], f and f.get("french_daily")))
    put("countries", lambda: [{"symbol": s, "name": n, **{k: desk.ret(g(s), d) for k, d in (("w1", 5), ("m1", 21), ("m3", 63))}, "ytd": desk.ytd(g(s))} for s, n in {"SPY": "United States", **cfg["countries"]}.items() if s in px])
    return out


def snapshot(d: Row) -> Row:
    """JSON-ready numbers for audit, without long series."""
    drop = ("px", "series", "cum", "fan", "raw", "cfg", "close", "turbulent", "trend", "french_daily", "table", "net_liquidity", "names", "nav", "index", "dispersion", "nfci", "hy", "ig", "lending")

    def walk(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): walk(v) for k, v in x.items() if k not in drop}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        if isinstance(x, pd.DataFrame):
            return walk(x.to_dict("records"))
        if isinstance(x, pd.Series):
            return None
        return str(x) if isinstance(x, pd.Timestamp) else x
    return walk(d)


__all__ = ["build", "snapshot", "desk_data", "Fetcher"]
