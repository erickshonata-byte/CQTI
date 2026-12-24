"""Official and public data for the market report: FRED, US Treasury, Federal Reserve, BLS, BEA,
Census, ECB, CFTC, plus two public feeds (Forex Factory, alternative.me).

Every response is kept under data/raw/official/ with its URL, time and hash. A source that fails is
recorded in `errors` and its value stays missing; nothing is estimated or carried forward."""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import pandas as pd

from ..manifest import utc_now, write_json

FRED = {  # id: (name, unit, original publisher)
    "CPIAUCSL": ("CPI", "index", "BLS"), "CPILFESL": ("Core CPI", "index", "BLS"),
    "PCEPI": ("PCE prices", "index", "BEA"), "PCEPILFE": ("Core PCE", "index", "BEA"),
    "PPIFIS": ("PPI", "index", "BLS"), "PPIFES": ("Core PPI", "index", "BLS"),
    "UNRATE": ("Unemployment rate", "%", "BLS"), "PAYEMS": ("Payrolls", "thousand", "BLS"),
    "CES0500000003": ("Hourly earnings", "USD", "BLS"), "ICSA": ("Initial jobless claims", "persons", "DOL"),
    "A191RL1Q225SBEA": ("Real GDP, annualized", "%", "BEA"), "GDPNOW": ("GDPNow", "%", "Atlanta Fed"),
    "RSAFS": ("Retail sales", "USD m", "Census"), "RSFSXMV": ("Retail sales ex autos", "USD m", "Census"),
    "DGORDER": ("Durable goods orders", "USD m", "Census"), "HSN1F": ("New home sales", "thousand", "Census"),
    "GACDFSA066MSFRBPHI": ("Philadelphia Fed index", "index", "Philadelphia Fed"),
    "UMCSENT": ("Consumer sentiment", "index", "University of Michigan"),
    "DFEDTARU": ("Fed target, upper", "%", "Federal Reserve"),
    "DFEDTARL": ("Fed target, lower", "%", "Federal Reserve"),
    "T10YIE": ("10-year breakeven inflation", "%", "Federal Reserve"),
    "BAMLH0A0HYM2": ("High-yield spread", "%", "ICE BofA"), "NFCI": ("Financial conditions", "index", "Chicago Fed"),
    "WALCL": ("Fed balance sheet", "USD m", "Federal Reserve"),
    "WRESBAL": ("Bank reserves", "USD m", "Federal Reserve"),
    "RRPONTSYD": ("Reverse repo", "USD bn", "New York Fed"), "WTREGEN": ("Treasury cash account", "USD m", "Federal Reserve"),
    "DGS10": ("US 10-year yield", "%", "US Treasury"), "DGS2": ("US 2-year yield", "%", "US Treasury")}
ECB = {"ecb_deposit": ("FM/D.U2.EUR.4F.KR.DFR.LEV", "ECB deposit rate"),
       "ea_hicp": ("HICP/M.U2.N.000000.4D0.ANR", "Euro area inflation"),
       "ea_core": ("HICP/M.U2.N.XEF000.4D0.ANR", "Euro area core inflation"),
       "ea_gdp": ("MNA/Q.Y.I10.W2.S1.S1.B.B1GQ._Z._Z._Z.EUR.LR.GY", "Euro area GDP, yearly")}
TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            "daily-treasury-rates.csv/{y}/all?type=daily_treasury_{k}&field_tdr_date_value={y}&_format=csv")
COT = {  # symbol: (dataset, contract code, column stem, trader group)
    "^GSPC": ("gpe5-46if", "13874A", "lev_money_positions", "leveraged funds"),
    "^NDX": ("gpe5-46if", "209742", "lev_money_positions", "leveraged funds"),
    "US10Y": ("gpe5-46if", "043602", "lev_money_positions", "leveraged funds"),
    "DX-Y.NYB": ("gpe5-46if", "098662", "lev_money_positions", "leveraged funds"),
    "BTC-USD": ("gpe5-46if", "133741", "lev_money_positions", "leveraged funds"),
    "GC=F": ("72hh-3qpy", "088691", "m_money_positions", "managed money"),
    "CL=F": ("72hh-3qpy", "067651", "m_money_positions", "managed money")}


def headers(host: str) -> dict[str, str]:
    """FRED leaves a script that claims to be a browser waiting, and answers one that does not (seen 2026-12-24). It gets the plain Python name."""
    return {"Accept": "*/*"} | ({} if host == "fred.stlouisfed.org" else {"User-Agent": "Mozilla/5.0"})


class Fetcher:
    """HTTP GET with retries, an audit copy of every response, and an error log.

    If a source does not answer, the newest saved copy of the same address is used when it is at most
    `fallback_hours` old, and listed in `reused`. Copies younger than `reuse_minutes` are used without
    asking the source again. A host that times out twice is not called again in the same run."""

    def __init__(self, raw_root: Path | None, timeout: int = 20, reuse_minutes: int = 0,
                 fallback_hours: int = 48) -> None:
        self.saved, self.reused, self.slow = self._index(raw_root), {}, {}
        self.reuse, self.fallback = pd.Timedelta(minutes=reuse_minutes), pd.Timedelta(hours=fallback_hours)
        self.dir = raw_root / "official" / utc_now().replace(":", "") if raw_root else None
        self.timeout, self.log, self.errors = timeout, [], {}

    @staticmethod
    def _index(raw_root: Path | None) -> dict[str, tuple[pd.Timestamp, Path, str]]:
        """Newest saved response per address, from the manifests of earlier runs."""
        out: dict[str, tuple[pd.Timestamp, Path, str]] = {}
        for m in sorted((raw_root / "official").glob("*/manifest.json")) if raw_root else []:
            for r in json.loads(m.read_text(encoding="utf-8"))["responses"]:
                out[r["url"]] = (pd.Timestamp(r["retrieved_utc"]), m.parent / f"{r['sha256'][:16]}.txt", r["sha256"])
        return out

    def _copy(self, url: str, max_age: pd.Timedelta) -> bytes | None:
        when, path, sha = self.saved.get(url, (None, None, ""))
        if when is None or pd.Timestamp.now(tz="UTC") - when > max_age or not path.exists():
            return None
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != sha:
            return None
        self.reused[url] = str(when)
        return body

    def copy_of(self, url: str, max_age: pd.Timedelta) -> bytes | None:
        """A copy of `url` downloaded within `max_age`, or None."""
        return self._copy(url, max_age)

    def text(self, url: str, tries: int = 2) -> str:
        """Body of `url` as text, live if possible."""
        return self.blob(url, tries).decode("utf-8-sig", "replace")

    def blob(self, url: str, tries: int = 2) -> bytes:
        """Body of `url` as bytes, live if possible."""
        got = self._copy(url, self.reuse)
        if got is not None:
            return got
        try:
            return self._live(url, tries)
        except Exception:
            got = self._copy(url, self.fallback)
            if got is None:
                raise
            return got

    def _live(self, url: str, tries: int) -> bytes:
        host = urllib.parse.urlsplit(url).netloc
        if self.slow.get(host, 0) >= 2:
            raise TimeoutError(f"{host} is not answering")
        req = urllib.request.Request(url, headers=headers(host))
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read()
                break
            except urllib.error.HTTPError as e:
                if i == tries - 1 or e.code not in (408, 429, 500, 502, 503, 504):
                    raise
            except OSError:
                self.slow[host] = self.slow.get(host, 0) + 1
                if i == tries - 1 or self.slow[host] >= 2:
                    raise
            time.sleep(1.5 * (i + 1))
        h = hashlib.sha256(body).hexdigest()
        self.log.append({"url": url, "retrieved_utc": utc_now(), "sha256": h, "bytes": len(body)})
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"{h[:16]}.txt").write_bytes(body)
        return body

    def attempt(self, name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as e:  # any provider failure means "unavailable", with the reason kept
            self.errors[name] = f"{type(e).__name__}: {e}"[:160]
            return None

    def save_manifest(self) -> None:
        if self.dir:
            write_json(self.dir / "manifest.json", {"responses": self.log, "errors": self.errors, "reused": self.reused})


def parse_csv_series(body: str, date_col: int = 0, value_col: int = 1) -> pd.Series:
    d = pd.read_csv(io.StringIO(body))
    s = pd.to_numeric(d.iloc[:, value_col], errors="coerce")
    s.index = pd.to_datetime(d.iloc[:, date_col])
    return s.dropna().sort_index()


def parse_ecb(body: str) -> pd.Series:
    d = pd.read_csv(io.StringIO(body), usecols=["TIME_PERIOD", "OBS_VALUE"])
    t = d["TIME_PERIOD"].astype(str)
    idx = pd.PeriodIndex(t, freq="Q").to_timestamp() if t.str.contains("Q").any() else pd.to_datetime(t)
    return pd.Series(d["OBS_VALUE"].to_numpy(float), index=idx).dropna().sort_index()


def parse_treasury(bodies: list[str]) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(io.StringIO(b)) for b in bodies])
    d.index = pd.to_datetime(d.pop("Date"), format="%m/%d/%Y")
    return d.rename(columns=lambda c: c.upper()).sort_index()


def parse_cot(rows: list[dict[str, Any]], stem: str) -> pd.DataFrame:
    """Net position as a share of open interest, in percent, by report date."""
    sfx = "" if f"{stem}_long" in rows[0] else "_all"
    d = pd.DataFrame(rows)
    n = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame({"net_pct": 100 * (n(f"{stem}_long{sfx}") - n(f"{stem}_short{sfx}"))
                        / n("open_interest_all")})
    out.index = pd.to_datetime(d["report_date_as_yyyy_mm_dd"])
    return out[~out.index.duplicated()].dropna().sort_index()


def collect(f: Fetcher, now: pd.Timestamp) -> dict[str, Any]:
    """Fetch everything in parallel. Missing sources are None and listed in f.errors."""
    def fred(i: str) -> pd.Series:
        return parse_csv_series(f.text(
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}&cosd=2010-01-01"))

    def cot(sym: str) -> pd.DataFrame:
        ds, code, stem, _ = COT[sym]
        q = (f"$where=cftc_contract_market_code='{code}'&$order=report_date_as_yyyy_mm_dd DESC&$limit=157")
        return parse_cot(json.loads(f.text(
            f"https://publicreporting.cftc.gov/resource/{ds}.json?{quote(q, safe='$=&')}")), stem)

    def curve(kind: str) -> pd.DataFrame:
        return parse_treasury([f.text(TREASURY.format(y=y, k=kind)) for y in (now.year - 1, now.year)])
    jobs: dict[str, Callable[[], Any]] = {i: (lambda i=i: fred(i)) for i in FRED}
    jobs |= {k: (lambda p=p: parse_ecb(f.text(
        f"https://data-api.ecb.europa.eu/service/data/{p}?startPeriod=2020-01-01&format=csvdata")))
        for k, (p, _) in ECB.items()}
    jobs |= {f"cot {s}": (lambda s=s: cot(s)) for s in COT}
    jobs |= {"curve": lambda: curve("yield_curve"), "real_curve": lambda: curve("real_yield_curve"),
             "fear_greed": lambda: pd.Series({pd.Timestamp(int(x["timestamp"]), unit="s"): float(x["value"])
                                              for x in json.loads(f.text(
                                                  "https://api.alternative.me/fng/?limit=30"))["data"]}).sort_index()}
    with ThreadPoolExecutor(8) as pool:
        futs = {k: pool.submit(f.attempt, k, fn) for k, fn in jobs.items()}
        return {k: v.result() for k, v in futs.items()}


def fill_crypto(f: Fetcher, sym: str, s: pd.Series, now: pd.Timestamp) -> tuple[pd.Series, list[str]]:
    """Append completed UTC days that the main provider has not posted yet, from Binance.

    Refused if the two sources differ by more than 1% on the last shared day."""
    s = s.dropna()
    rows = json.loads(f.text(f"https://data-api.binance.vision/api/v3/klines?symbol={sym.split('-')[0]}USDT"
                             "&interval=1d&limit=30"))
    b = pd.Series({pd.Timestamp(r[0], unit="ms", tz="UTC"): float(r[4]) for r in rows
                   if pd.Timestamp(r[6], unit="ms", tz="UTC") < now})
    last = s.index[-1]
    if last not in b.index or abs(b[last] / s.iloc[-1] - 1) > 0.01:
        raise ValueError(f"{sym}: Binance does not match the stored close on {last.date()}")
    new = b[b.index > last]
    return pd.concat([s, new]), [str(t.date()) for t in new.index]


def strip_tags(html_text: str) -> str:
    import html as h
    return re.sub(r"\s+", " ", h.unescape(re.sub(r"<[^>]+>", " ", html_text))).strip()
