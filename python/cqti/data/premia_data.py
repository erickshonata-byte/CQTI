"""Public history for the risk premia study: Binance perpetual futures (prices, dollar volume, funding), dead coins included.

No key, no account. The list of names comes from Binance's file archive, so a coin that was removed later is still found.
Every series is kept under data/raw/premia with a manifest of its address, time and hash. A second run downloads only what is missing."""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from cqti.logging_utils import get_logger
from cqti.manifest import utc_now

log = get_logger(__name__)
ARCHIVE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FUTURES, SPOT = "https://fapi.binance.com/fapi/v1", "https://data-api.binance.vision/api/v3"
DAY = 86_400_000


class Source:
    """GET with a fixed pace, retries, and a stop when the server asks for one."""

    def __init__(self, folder: Path) -> None:
        self.dir, self.lock, self.next, self.log = folder, threading.Lock(), 0.0, []

    def get(self, url: str, pace: float) -> bytes:
        for i in range(4):
            with self.lock:
                wait = max(0.0, self.next - time.monotonic())
                self.next = max(self.next, time.monotonic()) + pace
            time.sleep(wait)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (418, 429):                    # asked to slow down: everyone waits
                    with self.lock:
                        self.next = time.monotonic() + max(60.0, float(e.headers.get("Retry-After") or 0))
                elif e.code < 500 or i == 3:
                    raise
            except (OSError, http.client.HTTPException):
                if i == 3:
                    raise
                time.sleep(2 * (i + 1))
        raise TimeoutError(url)

    def table(self, name: str, make: Callable[[], tuple[pd.DataFrame, str]]) -> pd.DataFrame:
        """The stored table, or `make()` stored once with its source."""
        path = self.dir / f"{name}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        d, url = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        d.to_parquet(tmp)
        tmp.replace(path)
        with self.lock:
            self.log.append({"file": f"{name}.parquet", "source": url, "retrieved_utc": utc_now(), "rows": len(d), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return d

    def save_manifest(self) -> None:
        if self.log:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / "manifest.jsonl", "a", encoding="utf-8") as h:
                h.writelines(json.dumps(x) + "\n" for x in self.log)
            self.log = []


def base(symbol: str) -> str:
    """Coin behind a contract: 1000PEPEUSDT is PEPE."""
    return re.sub(r"^(1000000|100000|10000|1000|1M)(?=[A-Z])", "", symbol.removesuffix("USDT"))


def contracts(src: Source, exclude: list[str]) -> list[str]:
    """Every USDT perpetual on a coin that ever had a file in the archive, dead or alive."""
    names, marker, prefix = [], "", "data/futures/um/monthly/klines/"
    while True:
        x = src.get(f"{ARCHIVE}?delimiter=/&prefix={prefix}&marker={urllib.parse.quote(marker)}", .1).decode("utf-8")
        got = re.findall(r"<CommonPrefixes><Prefix>" + prefix + r"([^<]+)/</Prefix>", x)
        names += got
        if "<IsTruncated>true" not in x or not got:
            break
        marker = f"{prefix}{got[-1]}/"
    info = json.loads(src.get(f"{FUTURES}/exchangeInfo", .3))["symbols"]
    other = {s["symbol"] for s in info if s.get("underlyingType") != "COIN" or "TRADIFI" in s.get("contractType", "")}
    return sorted(s for s in set(names) if s.endswith("USDT") and s not in other and base(s) not in exclude)


def archive(src: Source, symbol: str, kind: str) -> pd.DataFrame:
    """Monthly files of a contract that the live service no longer knows. `kind`: klines/{symbol}/1d or fundingRate."""
    sub = f"klines/{symbol}/1d" if kind == "klines" else f"fundingRate/{symbol}"
    x = src.get(f"{ARCHIVE}?prefix={urllib.parse.quote(f'data/futures/um/monthly/{sub}/')}", .1).decode("utf-8")
    rows = []
    keys = sorted(re.findall(r"<Key>([^<]+\.zip)</Key>", x))
    with ThreadPoolExecutor(4) as ex:
        files = list(ex.map(lambda k: src.get(f"https://data.binance.vision/{urllib.parse.quote(k)}", .1), keys))
    for blob in files:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            text = z.read(z.namelist()[0]).decode("utf-8")
        rows += [r.split(",") for r in text.splitlines() if r[:1].isdigit()]
    if not rows:
        raise FileNotFoundError(f"no archive files for {symbol}")
    return pd.DataFrame(rows)


def bars(src: Source, symbol: str, start: str, end: pd.Timestamp, spot: bool = False) -> pd.DataFrame:
    """Daily close and dollar volume, finished days only (UTC)."""
    def make() -> tuple[pd.DataFrame, str]:
        size, at, rows = (1000 if spot else 1500), int(pd.Timestamp(start).timestamp() * 1000), []
        root = f"{SPOT if spot else FUTURES}/klines?symbol={urllib.parse.quote(symbol)}&interval=1d&limit={size}"
        while True:
            try:
                got = json.loads(src.get(f"{root}&startTime={at}", .3))
            except urllib.error.HTTPError as e:
                if e.code != 400 or spot:
                    raise
                a = archive(src, symbol, "klines")
                d = pd.DataFrame({"close": a[4].astype(float).values, "volume": a[7].astype(float).values}, index=pd.to_datetime(a[0].astype("int64").values, unit="ms"))
                return d[~d.index.duplicated() & (d.index < end)], f"{ARCHIVE} monthly klines {symbol}"
            rows += got
            if len(got) < size:
                break
            at = got[-1][0] + DAY
        d = pd.DataFrame({"close": [float(r[4]) for r in rows], "volume": [float(r[7]) for r in rows]}, index=pd.to_datetime([r[0] for r in rows], unit="ms"))
        return d[~d.index.duplicated() & (d.index < end)], root
    return src.table(f"{'spot' if spot else 'perp'}/{symbol}", make)


def funding(src: Source, symbol: str, start: str, end: pd.Timestamp) -> pd.DataFrame:
    """Sum of the funding rates paid during each UTC day."""
    def make() -> tuple[pd.DataFrame, str]:
        at, rows, root = int(pd.Timestamp(start).timestamp() * 1000), [], f"{FUTURES}/fundingRate?symbol={urllib.parse.quote(symbol)}&limit=1000"
        while True:
            try:
                got = json.loads(src.get(f"{root}&startTime={at}", .65))
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                got = []
            if not got and not rows:                        # the live service forgot this contract: its files remain
                a = archive(src, symbol, "fundingRate")
                rows, root = [{"fundingTime": int(t), "fundingRate": r} for t, r in zip(a[0], a[2])], f"{ARCHIVE} monthly fundingRate {symbol}"
            rows += got
            if len(got) < 1000:
                break
            at = got[-1]["fundingTime"] + 1
        t = pd.to_datetime([r["fundingTime"] for r in rows], unit="ms")
        s = pd.Series([float(r["fundingRate"]) for r in rows], index=t, dtype=float).groupby(t.floor("D")).sum()
        return s[s.index < end].to_frame("rate"), root
    return src.table(f"funding/{symbol}", make)


def many(fn: Callable[[str], pd.DataFrame], names: list[str], workers: int = 6) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Run `fn` for each name. Returns results and errors by name."""
    out: dict[str, pd.DataFrame] = {}
    bad: dict[str, str] = {}

    def one(n: str) -> None:
        try:
            out[n] = fn(n)
        except Exception as e:
            bad[n] = f"{type(e).__name__}: {e}"[:150]
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, names)):
            if i % 100 == 99:
                log.info("%d of %d", i + 1, len(names))
    return out, bad


def panel(frames: dict[str, pd.DataFrame], end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Close and volume by day and coin. A coin ends on its last day with volume: a flat price after that is a settlement, not a market."""
    C, V = {}, {}
    for s, d in frames.items():
        live = d[d["volume"] > 0]
        if len(live) and (d["close"] > 0).all():
            d = d.loc[:live.index[-1]]
            C[s], V[s] = d["close"], d["volume"]
    days = pd.date_range(min(x.index[0] for x in C.values()), end - pd.Timedelta(days=1))
    return pd.DataFrame(C).reindex(days), pd.DataFrame(V).reindex(days)


__all__: list[Any] = ["Source", "bars", "base", "contracts", "funding", "many", "panel"]
