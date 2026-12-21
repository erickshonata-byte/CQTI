"""Economic calendar from official schedules, with consensus only where a named source gives it.

status: `confirmed` (published official schedule), `expected` (a stated rule or secondary source).
A missing consensus stays None and prints as n/a. Times are stored in UTC and shown in WIB."""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from ..data.calendars import expected_sessions
from .official import Fetcher, strip_tags

WIB, NY = "Asia/Jakarta", "America/New_York"
MONTHS = ("January February March April May June July August September October November "
          "December").split()
BEA_ICS = "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"
FF = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FOMC = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
CENSUS = "https://www.census.gov/economic-indicators/calendar-listview.html"
AUCTIONS = "https://www.treasurydirect.gov/TA_WS/securities/announced?format=json"

# title pattern: (short name, kind, importance 1-3, fact for the previous value, unit)
KNOWN = [
    (r"^Consumer Price Index", "US CPI", "inflation", 3, "cpi_yoy", "% y/y"),
    (r"^Personal Income and Outlays", "US PCE inflation and spending", "inflation", 3, "core_pce_yoy", "% y/y core"),
    (r"^Producer Price Index", "US PPI", "inflation", 2, "ppi_mom", "% m/m"),
    (r"^Employment Situation", "US payrolls and unemployment", "growth", 3, "payrolls", "k jobs"),
    (r"^Job Openings", "US job openings (JOLTS)", "growth", 2, None, ""),
    (r"^GDP \(", "US GDP", "growth", 2, "gdp", "% annualized"),
    (r"^Advance Monthly Sales for Retail", "US retail sales", "growth", 3, "retail_mom", "% m/m"),
    (r"^Advance Report on Durable Goods", "US durable goods orders", "growth", 2, "durables_mom", "% m/m"),
    (r"^New Residential Sales", "US new home sales", "growth", 1, "new_homes", "k"),
]
# Usual first reaction when the outcome is stronger, hotter or more hawkish than expected. This is
# analyst judgement about direction, not an estimate; the opposite outcome reverses the signs.
REACTION = {  # stocks, yields, dollar, gold, oil, bitcoin
    "inflation": ("Hotter", "-", "+", "+", "-", "0", "-"),
    "growth": ("Stronger", "0", "+", "+", "-", "+", "0"),
    "policy": ("More hawkish", "-", "+", "+", "-", "0", "-"),
    "supply": ("Weak demand", "-", "+", "0", "-", "0", "-"),
    "boj": ("More hawkish", "-", "+", "-", "0", "0", "-"),
    "china": ("Easier policy", "+", "0", "-", "+", "+", "+"),
    "oil": ("Supply disrupted", "-", "+", "+", "0", "+", "-")}
ASSETS = ("Stocks", "Yields", "Dollar", "Gold", "Oil", "Bitcoin")


def ny(date: str, time: str) -> pd.Timestamp:
    return pd.Timestamp(f"{date} {time}").tz_localize(NY).tz_convert("UTC")


def classify(title: str, when: pd.Timestamp, source: str, facts: dict[str, float]) -> dict[str, Any] | None:
    for pat, name, kind, imp, fact, unit in KNOWN:
        if re.search(pat, title):
            extra = re.search(r"GDP \((\w+) Estimate\)", title)
            return {"time": when, "country": "US", "name": name + (f", {extra[1].lower()} estimate" if extra else ""),
                    "kind": kind, "importance": imp, "previous": facts.get(fact) if fact else None, "unit": unit,
                    "consensus": None, "consensus_source": None, "status": "confirmed", "source": source}
    return None


def bls(f: Fetcher, month: pd.Timestamp) -> list[tuple[str, pd.Timestamp, str]]:
    t = strip_tags(f.text(f"https://www.bls.gov/schedule/{month:%Y}/{month:%m}_sched_list.htm"))
    pat = (r"\w+day, (" + "|".join(MONTHS) + r") (\d{2}), (\d{4}) (\d{2}:\d{2} [AP]M) (.+?)"
           r"(?= \w+day, (?:" + "|".join(MONTHS) + r") \d{2}, \d{4}| NOTE:|$)")
    return [(m[5], ny(f"{m[1]} {m[2]} {m[3]}", m[4]), "BLS") for m in re.finditer(pat, t)]


def bea(f: Fetcher) -> list[tuple[str, pd.Timestamp, str]]:
    out = []
    for ev in re.sub(r"\r?\n[ \t]", "", f.text(BEA_ICS)).split("BEGIN:VEVENT")[1:]:
        s, d = re.search(r"SUMMARY:(.+)", ev), re.search(r"DTSTART:(\d{8}T\d{6})Z", ev)
        if s and d:
            out.append((s[1].replace("\\,", ",").strip(), pd.Timestamp(d[1], tz="UTC"), "BEA"))
    return out


def census(f: Fetcher) -> list[tuple[str, pd.Timestamp, str]]:
    out = []
    for row in re.findall(r"(?s)<tr.*?</tr>", f.text(CENSUS)):
        c = [strip_tags(x) for x in re.findall(r"(?s)<td[^>]*>(.*?)</td>", row)]
        if len(c) >= 4 and re.fullmatch(r"\w+ \d{1,2}, \d{4}", c[1]) and re.match(r"\d{1,2}:\d{2} [AP]M", c[2]):
            out.append((c[0], ny(c[1], c[2]), "Census"))
    return out


def fomc(f: Fetcher, years: tuple[int, ...]) -> list[dict[str, Any]]:
    """Decision at 14.00 New York on the last day; minutes three weeks later (Fed's stated practice)."""
    h, out = f.text(FOMC), []
    for y in years:
        i = h.find(f"{y} FOMC Meetings")
        if i < 0:
            continue
        j = h.find("FOMC Meetings", i + 20)
        body = strip_tags(h[i:j if j > 0 else None])
        for m in re.finditer(r"\b(" + "|".join(MONTHS) + r") (\d{1,2})-(\d{1,2})(\*?)(?= )", body):
            t = ny(f"{m[1]} {m[3]} {y}", "14:00")
            base = {"country": "US", "kind": "policy", "previous": None, "unit": "", "consensus": None,
                    "consensus_source": None, "source": "Federal Reserve"}
            out.append(base | {"time": t, "name": "Fed decision" + (" with projections" if m[4] else ""),
                               "importance": 3, "status": "confirmed"})
            out.append(base | {"time": ny(str((t.tz_convert(NY) + pd.Timedelta(days=21)).date()), "14:00"),
                               "name": f"Fed minutes, {m[1]} {m[2]}-{m[3]} meeting", "importance": 2,
                               "status": "expected"})
    return out


def auctions(f: Fetcher) -> list[dict[str, Any]]:
    """Announced note and bond auctions (bills are left out)."""
    out = []
    for a in json.loads(f.text(AUCTIONS)):
        if a.get("securityType") not in ("Note", "Bond") or not a.get("competitiveAuctionCloseDate"):
            continue
        tips = a.get("tips") == "Yes" or bool(a.get("indexRatioOnIssueDate"))
        size = float(a["offeringAmount"]) / 1e9 if a.get("offeringAmount") else None
        kind = "TIPS" if tips else "FRN" if a.get("floatingRate") == "Yes" else a["securityType"].lower()
        out.append({"time": ny(a["competitiveAuctionCloseDate"][:10], a.get("competitiveAuctionCloseTime") or "13:00"),
                    "country": "US", "name": f"Treasury auction, {a.get('originalSecurityTerm') or a['securityTerm']} {kind}"
                    + (f", US${size:.0f} billion" if size else ""), "kind": "supply",
                    "importance": 1, "previous": None, "unit": "", "consensus": None, "consensus_source": None,
                    "status": "confirmed", "source": "US Treasury"})
    return out


def ism(now: pd.Timestamp) -> list[dict[str, Any]]:
    """ISM states its rule: manufacturing on the first business day of the month, services on the third, 10.00 New York."""
    out = []
    for k in (0, 1, 2):
        m = (now.tz_convert(NY).tz_localize(None).normalize().replace(day=1) + pd.DateOffset(months=k))
        days = expected_sessions("index", m, m + pd.Timedelta(days=12))
        for i, n in ((0, "manufacturing"), (2, "services")):
            out.append({"time": ny(f"{days[i]:%Y-%m-%d}", "10:00"), "country": "US", "name": f"US ISM {n} PMI", "kind": "growth", "importance": 2,
                        "previous": None, "unit": "", "consensus": None, "consensus_source": None, "status": "expected", "source": "ISM release rule"})
    return out


def forex_factory(f: Fetcher) -> list[dict[str, Any]]:
    """This week's medium and high impact events with the feed's forecast."""
    return [{"title": x["title"], "ccy": x["country"], "time": pd.Timestamp(x["date"]).tz_convert("UTC"),
             "forecast": x.get("forecast") or None, "previous": x.get("previous") or None, "impact": x["impact"]}
            for x in json.loads(f.text(FF))]


def manual(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Analyst-entered events. A source is compulsory, and so is one for any consensus."""
    out = []
    for r in rows:
        if not r.get("source") or (r.get("consensus") and not r.get("consensus_source")):
            raise ValueError(f"event without a source: {r.get('name')}")
        out.append({"importance": 2, "previous": None, "unit": "", "consensus": None, "consensus_source": None,
                    "status": "expected"} | r | {"time": pd.Timestamp(r["time"]).tz_localize(WIB).tz_convert("UTC")})
    return out


def build(f: Fetcher, now: pd.Timestamp, facts: dict[str, float], extra: list[dict[str, Any]],
          consensus: dict[str, dict[str, str]], days: int = 14) -> dict[str, Any]:
    """Upcoming events within `days` (major ones up to 45 days) and the feed for results this week."""
    nxt = (now + pd.offsets.MonthBegin(1))
    raw = []
    for name, fn in (("BLS schedule", lambda: bls(f, now)), ("BLS schedule, next month", lambda: bls(f, nxt)),
                     ("BEA schedule", lambda: bea(f)), ("Census schedule", lambda: census(f))):
        raw += f.attempt(name, fn) or []
    ev = [e for e in (classify(t, w, s, facts) for t, w, s in raw) if e]
    ev += f.attempt("Fed calendar", lambda: fomc(f, (now.year, now.year + 1))) or []
    ev += f.attempt("Treasury auctions", lambda: auctions(f)) or []
    ev += ism(now) + manual(extra)
    for e in ev:
        if e["name"] in consensus:
            c = consensus[e["name"]]
            e |= {"consensus": c["value"], "consensus_source": c["source"]}
    ahead = sorted((e for e in ev if e["time"] > now), key=lambda e: (e["time"], -e["importance"]))
    near = [e for e in ahead if e["time"] <= now + pd.Timedelta(days=days)]
    later = [e for e in ahead if e["time"] > now + pd.Timedelta(days=days) and e["importance"] == 3
             and e["time"] <= now + pd.Timedelta(days=45)]
    return {"near": near, "later": later, "ahead": [e for e in ahead if e["importance"] >= 2 and e["time"] <= now + pd.Timedelta(days=33)], "feed": f.attempt("Forex Factory feed", lambda: forex_factory(f)) or []}


def results(feed: list[dict[str, Any]], facts: dict[str, float], now: pd.Timestamp) -> list[dict[str, Any]]:
    """Released US figures of this week: official actual against the feed's forecast."""
    spec = (("Retail Sales m/m", "Retail sales, monthly", "retail_mom", "%", 1),
            ("Core Retail Sales m/m", "Retail sales without cars", "retail_ex_autos_mom", "%", 1),
            ("PPI m/m", "Producer prices, monthly", "ppi_mom", "%", 1),
            ("Core PPI m/m", "Core producer prices, monthly", "core_ppi_mom", "%", 1),
            ("CPI y/y", "Consumer prices, yearly", "cpi_yoy", "%", 1),
            ("Core CPI m/m", "Core consumer prices, monthly", "core_cpi_mom", "%", 1),
            ("Unemployment Claims", "Initial jobless claims", "claims", "k", 0),
            ("Philly Fed Manufacturing Index", "Philadelphia Fed index", "philly", "", 1))
    out = []
    for title, name, fact, unit, dec in spec:
        hit = [x for x in feed if x["title"] == title and x["ccy"] == "USD" and x["time"] <= now]
        if not hit or fact not in facts:
            continue
        num = re.sub(r"[^\d.\-]", "", hit[0]["forecast"] or "")
        out.append({"name": name, "time": hit[0]["time"], "actual": facts[fact], "unit": unit, "dec": dec, "previous": facts.get(f"{fact}_prev"),
                    "forecast": float(num) if num not in ("", "-") else None,
                    "surprise": round(facts[fact], dec) - float(num) if num not in ("", "-") else None})
    return out
