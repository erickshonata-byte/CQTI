"""Data for the institutional research chapters: index members, fund flows, options, crypto positioning, estimates and factors.

Sources are public and free. A source that fails is named in `errors` and stays missing. Each HTTP response goes through the
official Fetcher, which keeps an audit copy. Yahoo tables are stored under data/processed/desk with their download time."""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .official import Fetcher, parse_csv_series, parse_ecb

SSGA = "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
INFO = ("marketCap", "trailingPE", "forwardPE", "priceToBook", "revenueGrowth", "earningsGrowth", "profitMargins", "operatingMargins", "dividendYield",
        "sharesOutstanding", "heldPercentInstitutions", "shortPercentOfFloat", "recommendationMean", "enterpriseValue", "enterpriseToEbitda", "priceToSalesTrailing12Months")


# ------------------------------------------------------------------ parsers
def xlsx_rows(blob: bytes) -> list[list[str]]:
    """Rows of the first sheet of an .xlsx file as text (no extra package needed)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(io.BytesIO(blob))
    shared = [] if "xl/sharedStrings.xml" not in z.namelist() else [
        "".join(t.text or "" for t in si.iter(ns + "t")) for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(ns + "si")]
    sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    out = []
    for row in ElementTree.fromstring(z.read(sheet)).iter(ns + "row"):
        cells: dict[int, str] = {}
        for c in row.iter(ns + "c"):
            k = 0
            for ch in re.match(r"[A-Z]+", c.get("r", "A")).group():
                k = 26 * k + ord(ch) - 64
            v = c.find(ns + "v")
            text = "".join(t.text or "" for t in c.iter(ns + "t")) if v is None else v.text or ""
            cells[k - 1] = shared[int(text)] if c.get("t") == "s" and text else text
        out.append([cells.get(i, "") for i in range(max(cells, default=-1) + 1)])
    return out


def parse_navhist(blob: bytes) -> pd.DataFrame:
    """Daily value per share, shares outstanding and assets of one State Street fund."""
    rows = xlsx_rows(blob)
    h = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Date")
    d = pd.DataFrame([r[:4] for r in rows[h + 1:] if len(r) >= 4], columns=["date", "nav", "shares", "assets"])
    d.index = pd.to_datetime(d.pop("date"), format="%d-%b-%Y", errors="coerce")
    d = d.apply(lambda c: pd.to_numeric(c.str.replace(",", ""), errors="coerce"))
    return d[d.index.notna()].dropna().sort_index()


def parse_holdings(blob: bytes) -> pd.Series:
    """Index weight in percent by ticker."""
    rows = xlsx_rows(blob)
    h = next(i for i, r in enumerate(rows) if "Ticker" in r and "Weight" in r)
    t, w = rows[h].index("Ticker"), rows[h].index("Weight")
    s = pd.Series({r[t].replace(".", "-"): float(r[w]) for r in rows[h + 1:] if len(r) > max(t, w) and re.fullmatch(r"[A-Z.]{1,6}", r[t]) and r[w]})
    return s[s > 0]


def parse_french(blob: bytes) -> pd.DataFrame:
    """Daily factor returns in percent from Ken French's data library."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    text = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    h = next(i for i, x in enumerate(text) if re.match(r"\s*,\s*(Mkt-RF|Mom)", x))
    cols = [c.strip() for c in text[h].split(",")[1:]]
    rows = [x.split(",") for x in text[h + 1:] if re.match(r"\s*\d{8}\s*,", x)]
    d = pd.DataFrame([[float(v) for v in r[1:len(cols) + 1]] for r in rows], columns=cols, index=pd.to_datetime([r[0].strip() for r in rows]))
    return d.where(d > -99)


def parse_ons(body: str) -> pd.Series:
    """Monthly rows of an ONS time series ("2026 NOV","3.6")."""
    m = re.findall(r'"(\d{4} [A-Z]{3})","(-?[\d.]+)"', body)
    return pd.Series([float(v) for _, v in m], index=pd.to_datetime([k.title() for k, _ in m], format="%Y %b")).sort_index()


def members(html: str) -> pd.DataFrame:
    """Ticker, name and GICS sector of today's S&P 500 from Wikipedia's table."""
    body = html.split('id="constituents"', 1)[1].split("</table>", 1)[0]
    rows = [[re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)] for r in body.split("<tr")[2:]]
    rows = [[r[0].replace(".", "-"), r[1].replace("&amp;", "&"), r[2], r[3]] for r in rows if len(r) > 3]
    return pd.DataFrame(rows, columns=["symbol", "name", "sector", "industry"]).drop_duplicates("symbol").set_index("symbol")


# ------------------------------------------------------------------ Yahoo
def download(symbols: list[str], start: str, adjust: bool = True) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    get = lambda x: yf.download(x, start=start, progress=False, auto_adjust=adjust, threads=8, timeout=20)  # noqa: E731
    d = get(symbols)
    out = {"close": d["Close"], "volume": d["Volume"]}
    lost = [s for s in symbols if s not in out["close"] or out["close"][s].notna().sum() == 0]
    if 0 < len(lost) < len(symbols):                       # a timed-out symbol gets one more try
        e = get(lost)
        for k, c in (("close", "Close"), ("volume", "Volume")):
            out[k] = out[k].drop(columns=lost, errors="ignore").join(e[c].reindex(columns=lost), how="outer")
    return out


def info_table(symbols: list[str]) -> pd.DataFrame:
    import yfinance as yf

    def one(s: str) -> dict[str, Any]:
        try:
            x = yf.Ticker(s).info
            return {k: x.get(k) for k in INFO}
        except Exception:
            return {}
    with ThreadPoolExecutor(12) as pool:
        return pd.DataFrame(dict(zip(symbols, pool.map(one, symbols)))).T.apply(pd.to_numeric, errors="coerce").dropna(how="all")


def estimates(symbols: list[str]) -> pd.DataFrame:
    """Analyst EPS estimates, their revisions and the last surprise for each company."""
    import yfinance as yf

    def one(s: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            t = yf.Ticker(s)
            r, e, h = t.eps_revisions, t.eps_trend, t.earnings_history
            out |= {"up30": r.loc["0y", "upLast30days"], "down30": r.loc["0y", "downLast30days"], "eps_now": e.loc["0y", "current"], "eps_30d": e.loc["0y", "30daysAgo"],
                    "eps_90d": e.loc["0y", "90daysAgo"], "eps_next": e.loc["+1y", "current"], "surprise": h["surprisePercent"].iloc[-1],
                    "surprise_quarter": str(pd.Timestamp(h.index[-1]).date()), "beats4": int((h["surprisePercent"] > 0).sum())}
            out |= {"eps_7d": e.loc["0y", "7daysAgo"], "eps_60d": e.loc["0y", "60daysAgo"], **{f"s{5 - i}": h["surprisePercent"].iloc[-i] for i in range(1, min(len(h), 4) + 1)}}
        except Exception:
            pass
        try:
            a = t.earnings_estimate.loc["0y"]
            out |= {"eps_low": a["low"], "eps_high": a["high"], "analysts": a["numberOfAnalysts"]}
        except Exception:
            pass
        try:
            c = t.calendar
            d = [x for x in c.get("Earnings Date") or []]
            out |= {"next": str(d[0]) if d else None, "eps_next_q": c.get("Earnings Average"), "revenue_next_q": c.get("Revenue Average"), "ex_dividend": str(c.get("Ex-Dividend Date") or "") or None}
        except Exception:
            pass
        try:
            p = t.insider_purchases.set_index("Insider Purchases Last 6m")["Trans"]
            out |= {"insider_buys": float(p["Purchases"]), "insider_sales": float(p["Sales"])}
        except Exception:
            pass
        return out
    with ThreadPoolExecutor(10) as pool:
        return pd.DataFrame(dict(zip(symbols, pool.map(one, symbols)))).T


def option_chain(sym: str, now: pd.Timestamp, cfg: dict[str, Any]) -> dict[str, Any]:
    import yfinance as yf
    t = yf.Ticker(sym)
    spot = float(t.history(period="5d")["Close"].iloc[-1])
    exp = [e for e in t.options if 2 <= (pd.Timestamp(e) - now.tz_localize(None).normalize()).days <= cfg["max_days"]]
    pick = sorted({exp[round(i)] for i in np.linspace(0, len(exp) - 1, min(cfg["expiries"], len(exp)))})
    rows = []
    for e in pick:
        c = t.option_chain(e)
        for side, d in (("call", c.calls), ("put", c.puts)):
            rows.append(d[["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"]].assign(side=side, expiry=e))
    d = pd.concat(rows, ignore_index=True)
    d["days"] = (pd.to_datetime(d["expiry"]) - now.tz_localize(None).normalize()).dt.days
    return {"spot": spot, "chain": d}


def earnings_calendar(now: pd.Timestamp, days: int = 35) -> pd.DataFrame:
    import yfinance as yf
    a = now.tz_convert("America/New_York").normalize()
    d = yf.Calendars(start=str(a.date()), end=str((a + pd.Timedelta(days=days)).date())).get_earnings_calendar(limit=100)
    return d.sort_values("Marketcap", ascending=False).reset_index()


# ------------------------------------------------------------------ collect
def _stored(root: Path, name: str, max_hours: float, fn: Callable[[], Any], errors: dict[str, str]) -> Any:
    """A pickled result younger than `max_hours`, else a new one. If the source fails, a copy up to 5 days old is used and named."""
    p = root / f"{name}.pkl"
    age = (time.time() - p.stat().st_mtime) / 3600 if p.exists() else float("inf")
    if age <= max_hours:
        return pd.read_pickle(p)
    try:
        out = fn()
        if out is None or (hasattr(out, "__len__") and not len(out)):
            raise ValueError("empty response")
        root.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(out, p)
        return out
    except Exception as e:
        errors[name] = f"{type(e).__name__}: {e}"[:160] + (f" (using a copy {age:.0f} hours old)" if age <= 120 else "")
        return pd.read_pickle(p) if age <= 120 else None


def extra_fred(f: Fetcher, ids: dict[str, str], errors: dict[str, str]) -> dict[str, Any]:
    """Slow-moving FRED series, one request at a time. A copy under a day old is used first, and a refusal ends the round."""
    out, stop = {}, False
    for i in ids:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}&cosd=2000-01-01"
        got = f.copy_of(url, pd.Timedelta(days=1 if not stop else 14))
        if got is None and not stop:
            try:
                got = f.blob(url, 1)
                time.sleep(1)
            except Exception as e:
                stop, errors[f"fred {i}"] = True, f"{type(e).__name__}: {e}"[:120]
        if got is None:
            got = f.copy_of(url, pd.Timedelta(days=14))
        out[f"fred {i}"] = None if got is None else parse_csv_series(got.decode("utf-8-sig", "replace"))
        if got is None:
            errors.setdefault(f"fred {i}", "not asked after an earlier refusal")
    return out


def collect(f: Fetcher, cfg: dict[str, Any], root: Path, now: pd.Timestamp, reuse_hours: float = 0) -> dict[str, Any]:
    """Every input of the research chapters. Missing inputs are None and listed in `errors`."""
    errors: dict[str, str] = {}
    J = lambda u: json.loads(f.text(u))  # noqa: E731
    deribit = "https://www.deribit.com/api/v2/public/"
    ms = int(now.timestamp() * 1000)

    def dvol(c: str) -> pd.Series:
        d = J(f"{deribit}get_volatility_index_data?currency={c}&start_timestamp={ms // 86400000 * 86400000 - 900 * 86400000}&end_timestamp={ms // 86400000 * 86400000}&resolution=1D")["result"]["data"]
        return pd.Series({pd.Timestamp(r[0], unit="ms"): float(r[4]) for r in d}).sort_index()

    def crypto_options(c: str) -> pd.DataFrame:
        d = pd.DataFrame(J(f"{deribit}get_book_summary_by_currency?currency={c}&kind=option")["result"])
        p = d["instrument_name"].str.split("-", expand=True)
        return pd.DataFrame({"expiry": pd.to_datetime(p[1], format="%d%b%y"), "strike": p[2].astype(float), "side": p[3].map({"C": "call", "P": "put"}), "oi": d["open_interest"],
                             "volume": d["volume"], "iv": d["mark_iv"], "spot": d["underlying_price"]})

    def funding(c: str) -> pd.Series:
        d = J(f"https://www.okx.com/api/v5/public/funding-rate-history?instId={c}-USDT-SWAP&limit=400")["data"]
        return pd.Series({pd.Timestamp(int(r["fundingTime"]), unit="ms"): float(r["realizedRate"]) for r in d}).sort_index()

    def okx_oi(c: str) -> pd.Series:
        return pd.Series({pd.Timestamp(int(r[0]), unit="ms"): float(r[1]) for r in J(f"https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy={c}&period=1D")["data"]}).sort_index()
    jobs: dict[str, Callable[[], Any]] = {
        "weights": lambda: parse_holdings(f.blob(SSGA + "holdings-daily-us-en-spy.xlsx")),
        "members": lambda: members(f.text("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")),
        "stablecoins": lambda: pd.Series({pd.Timestamp(int(r["date"]), unit="s"): r["totalCirculatingUSD"]["peggedUSD"] for r in J("https://stablecoins.llama.fi/stablecoincharts/all")}).sort_index(),
        "french5": lambda: parse_french(f.blob(FRENCH + "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")),
        "frenchmom": lambda: parse_french(f.blob(FRENCH + "F-F_Momentum_Factor_daily_CSV.zip")),
        "uk_cpi": lambda: parse_ons(f.text("https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/d7g7/mm23")),
        "uk_unemployment": lambda: parse_ons(f.text("https://www.ons.gov.uk/generator?format=csv&uri=/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms")),
        "uk_rate": lambda: parse_csv_series(f.text("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom=01/Jan/2020&Dateto=now&SeriesCodes=IUDBEDR&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")),
        "ea_unemployment": lambda: parse_ecb(f.text("https://data-api.ecb.europa.eu/service/data/LFSI/M.I9.S.UNEHRT.TOTAL0.15_74.T?startPeriod=2020-01-01&format=csvdata"))}
    jobs |= {f"flow {s}": (lambda s=s: parse_navhist(f.blob(f"{SSGA}navhist-us-en-{s.lower()}.xlsx"))) for s in [*cfg["funds"], *cfg["sectors"]]}
    for c in ("BTC", "ETH"):
        jobs |= {f"dvol {c}": (lambda c=c: dvol(c)), f"options {c}": (lambda c=c: crypto_options(c)), f"funding {c}": (lambda c=c: funding(c)), f"oi {c}": (lambda c=c: okx_oi(c))}
    out: dict[str, Any] = {}
    with ThreadPoolExecutor(6) as pool:
        futs = {k: pool.submit(f.attempt, k, fn) for k, fn in jobs.items()}
        out = {k: v.result() for k, v in futs.items()}
    errors |= {k: f.errors.pop(k) for k in jobs if k in f.errors}

    out |= extra_fred(f, cfg["fred"], errors)
    M, S = out["members"], lambda n, h, fn: _stored(root, n, max(h, reuse_hours), fn, errors)
    syms = list(dict.fromkeys([*cfg["volatility"], *cfg["factors"].values(), *cfg["countries"], *cfg["sectors"], *cfg["other_funds"], cfg["benchmark"]]))
    tasks: dict[str, Callable[[], Any]] = {
        "long": lambda: S("long", 1, lambda: download(syms, cfg["history"])),
        "estimates": lambda: S("estimates_v2", 12, lambda: estimates(list(out["weights"].nlargest(cfg["estimates"]).index))) if out["weights"] is not None else None,
        "earnings": lambda: S("earnings", 12, lambda: earnings_calendar(now))}
    tasks |= {f"chain {s}": (lambda s=s: S(f"chain_{s}", 1, lambda: option_chain(s, now, cfg["options"]))) for s in cfg["options"]["symbols"]}
    with ThreadPoolExecutor(3) as pool:
        futs = {k: pool.submit(fn) for k, fn in tasks.items()}
        out |= {k: v.result() for k, v in futs.items()}
    if M is not None:                                      # two large batches, one after the other
        out["stocks"] = S("stocks", 1, lambda: download(list(M.index), str((now - pd.Timedelta(days=1130)).date()), adjust=False))
        out["info"] = S("info_v2", 72, lambda: info_table(list(M.index)))
    return out | {"errors": errors}
