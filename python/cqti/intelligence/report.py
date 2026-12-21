"""Compose the market intelligence report: computed blocks plus the analyst's text, to HTML and PDF.

The analyst file holds words; numbers in it are `{name|format}` references to computed values, and an
unknown name stops the build. Figures quoted from documents carry a source number."""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .fmt import esc
from .events import ASSETS, REACTION, WIB
from .insights import sgn
from .macro_research import yoy
from .scenarios import rounded

HERE = Path(__file__).resolve().parent
BROWSERS = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PREFIX = {"^GSPC": "spx", "^NDX": "ndx", "^DJI": "dji", "^RUT": "rut", "^VIX": "vix", "DX-Y.NYB": "dxy",
          "GC=F": "gold", "CL=F": "wti", "BTC-USD": "btc", "ETH-USD": "eth", "JPY=X": "usdjpy"}
NA = '<span class="na">n/a</span>'
# Colours are CSS variables, so the PDF page and the dashboard (light or dark) each supply their own.
INK, BLUE, ORANGE, UP, DOWN = (f"var(--{k})" for k in ("ink", "s1", "s2", "up", "down"))
PAGES = 6


# ------------------------------------------------------------------ text and numbers
def names(facts: dict[str, float], rows: dict[str, Any], rel: list[dict[str, Any]],
          corr: pd.DataFrame) -> dict[str, float]:
    """Every number the analyst text may refer to."""
    out = dict(facts)
    for s, p in PREFIX.items():
        for k in ("last", "d1", "w1", "m1", "ytd", "from_high", "rsi", "vol"):
            if s in rows and math.isfinite(rows[s].get(k, float("nan"))):
                out[f"{p}_{k}"] = rows[s][k]
    for r in rel:
        out |= {f"{r['symbol'].lower()}_{k}": r[k] for k in ("w1", "m1", "m3")}
    if "hy_spread_chg91" in facts:
        out["hy_spread_chg91_bp"] = facts["hy_spread_chg91"] * 100
    if "Bitcoin" in corr and "Ethereum" in corr:
        out["corr_btc_eth"] = float(corr.loc["Bitcoin", "Ethereum"])
    return out


def fill(text: str, values: dict[str, float]) -> str:
    """Replace {name|1} (one decimal), {name|+1} (signed) and {name|abs1} (size only)."""
    def one(m: re.Match) -> str:
        if m[1] not in values:
            raise KeyError(f"unknown number in analyst text: {m[1]}")
        v, f, dec = values[m[1]], m[2], int(m[2][-1])
        if f[0] == "+":
            return sgn(v, dec, "")
        return f"{abs(v) if f.startswith('abs') else v:,.{dec}f}".replace("-", "−")
    out = re.sub(r"\{(\w+)\|((?:\+|abs)?\d)\}", one, text)
    if "{" in out or "}" in out:
        raise KeyError(f"unresolved placeholder in analyst text: {out[:80]}")
    return out


def walk(x: Any, values: dict[str, float]) -> Any:
    """Apply `fill` to every string in a nested structure."""
    if isinstance(x, str):
        return fill(x, values)
    if isinstance(x, dict):
        return {k: walk(v, values) for k, v in x.items()}
    return [walk(v, values) for v in x] if isinstance(x, list) else x


def rich(text: str, sources: dict[int, Any]) -> str:
    """Escape, then turn [3] into a superscript that must exist in the source list."""
    def ref(m: re.Match) -> str:
        if int(m[1]) not in sources:
            raise KeyError(f"source [{m[1]}] is not listed")
        return f"<sup>{m[1]}</sup>"
    return re.sub(r"\s*\[(\d+)\]", ref, esc(text)).replace("</sup><sup>", ",")


def n(x: Any, dec: int = 1, suffix: str = "") -> str:
    if x is None or not math.isfinite(x):
        return NA
    s = f"{x:,.{dec}f}"
    return (s.lstrip("-") if not s.strip("-0.,") else s.replace("-", "−")) + suffix


def delta(x: Any, dec: int = 1, unit: str = "%", color: bool = True) -> str:
    if x is None or not math.isfinite(x):
        return NA
    c = ("up" if x > 0 else "down") if color and round(x, dec) else ""
    return f'<span class="{c}">{sgn(x, dec, unit)}</span>'


def table(head: list[str], rows: list[list[str]], left: tuple[int, ...] = (0,)) -> str:
    """HTML table. A one-cell row is inserted as ready-made markup."""
    def cls(i: int) -> str:
        return ' class="t"' if i in left else ""
    body = "".join(r[0] if len(r) == 1 else
                   "<tr>" + "".join(f"<td{cls(i)}>{v}</td>" for i, v in enumerate(r)) + "</tr>" for r in rows)
    return "<table><tr>" + "".join(f"<th{cls(i)}>{h}</th>" for i, h in enumerate(head)) + f"</tr>{body}</table>"


def dots(k: int) -> str:
    return f'<span class="dots">{"●" * k}<i>{"●" * (3 - k)}</i></span>'


# ------------------------------------------------------------------ charts (static SVG)
def _t(x: float, y: float, s: str, cls: str = "", anchor: str = "start", style: str = "") -> str:
    st = f' style="{style}"' if style else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}"{st}>{esc(s)}</text>'


def _svg(w: int, h: int, body: list[str], label: str) -> str:
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{"".join(body)}</svg>'


def _step(span: float, k: int = 4) -> float:
    raw = span / k
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw * .999)


def _apart(ys: list[float], gap: float) -> list[float]:
    """Push labels apart vertically, keeping their order."""
    order, out = sorted(range(len(ys)), key=lambda i: ys[i]), list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    shift = (sum(out) - sum(ys)) / len(ys) if ys else 0
    return [v - shift for v in out]


def _grid(lo: float, hi: float, y: Any, x0: float, x1: float) -> list[str]:
    st, out = _step(hi - lo), []
    dec = 0 if st >= 1 else 1 if st >= .1 else 2
    for k in range(math.ceil(lo / st), math.floor(hi / st) + 1):
        out += [f'<line x1="{x0}" x2="{x1}" y1="{y(k * st):.1f}" y2="{y(k * st):.1f}" stroke="var(--soft)"/>',
                _t(x0 - 5, y(k * st) + 3, f"{k * st:,.{dec}f}".replace("-", "−"), anchor="end")]
    return out


def _end_labels(items: list[tuple[float, str, str]], x: float) -> list[str]:
    out = []
    for y, (_, text, c) in zip(_apart([i[0] for i in items], 11.5), items):
        out += [f'<rect x="{x + 5}" y="{y - 1:.1f}" width="7" height="2.4" fill="{c}"/>', _t(x + 16, y + 3.4, text, "k")]
    return out


def lines(series: list[tuple[str, pd.Series, str]], label: str, dec: int = 1, suffix: str = "%", w: int = 340,
          h: int = 150, right: int = 92, hlines: list[tuple[float, str, str]] | None = None) -> str:
    """Lines on one axis, named at their ends. series: (name, data by date, colour)."""
    hl, left, top, bot = hlines or [], 34, 8, 18
    series = [(a, s.dropna(), c) for a, s, c in series]
    vals = [float(v) for _, s, _ in series for v in s] + [v for v, _, _ in hl]
    pad = (max(vals) - min(vals)) * .06
    lo, hi = min(vals) - pad, max(vals) + pad
    t0, t1 = min(s.index[0] for _, s, _ in series), max(s.index[-1] for _, s, _ in series)

    def X(t: Any) -> float:
        return left + (t - t0) / (t1 - t0) * (w - left - right)

    def Y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * (h - top - bot)
    out = _grid(lo, hi, Y, left, w - right)
    out += [f'<line x1="{left}" x2="{w - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{c}" stroke-dasharray="4 3"/>'
            for v, _, c in hl]
    out += [f'<path fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" d="M'
            + "L".join(f"{X(t):.1f} {Y(v):.1f}" for t, v in s.items()) + '"/>' for _, s, c in series]
    out += _end_labels([(Y(s.iloc[-1]), f"{a} {n(float(s.iloc[-1]), dec)}{suffix}", c) for a, s, c in series]
                       + [(Y(v), a, c) for v, a, c in hl], w - right)
    out += [_t(X(t), h - 4, f"{t:%b %Y}", anchor=a) for t, a in ((t0, "start"), (t1, "end"))]
    return _svg(w, h, out, label)


def curve_chart(curve: pd.DataFrame, w: int = 340, h: int = 126) -> str:
    """Treasury curve now, a month ago and at the last year end. Maturities are evenly spaced."""
    want = ("3 MO", "6 MO", "1 YR", "2 YR", "3 YR", "5 YR", "7 YR", "10 YR", "20 YR", "30 YR")
    cols = [c for c in want if c in curve]
    d = curve[cols].dropna()
    end = d.index[-1]
    picks = [(f"{end:%d %b}", d.iloc[-1], INK)]
    for name, part, c in (("Month ago", d[d.index <= end - pd.Timedelta(days=28)], BLUE),
                          ("Year end", d[d.index.year < end.year], ORANGE)):
        if len(part):
            picks.append((name, part.iloc[-1], c))
    lo, hi = min(p[1].min() for p in picks) - .1, max(p[1].max() for p in picks) + .1
    left, right, top, bot = 34, 74, 8, 18

    def X(i: int) -> float:
        return left + i * (w - left - right) / (len(cols) - 1)

    def Y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * (h - top - bot)
    out = _grid(lo, hi, Y, left, w - right)
    out += [f'<path fill="none" stroke="{c}" stroke-width="2" d="M'
            + "L".join(f"{X(i):.1f} {Y(v):.1f}" for i, v in enumerate(r)) + '"/>' for _, r, c in picks]
    out += _end_labels([(Y(r.iloc[-1]), a, c) for a, r, c in picks], w - right)
    out += [_t(X(i), h - 4, c.replace(" MO", "m").replace(" YR", "y"), anchor="middle") for i, c in enumerate(cols)]
    return _svg(w, h, out, "US Treasury yield curve")


def bars(items: list[tuple[str, float]], label: str, unit: str = "%", w: int = 340, row: int = 16,
         name_w: int = 106, dec: int = 1) -> str:
    v = [x for _, x in items]
    lo, hi = min(0.0, *v), max(0.0, *v)
    a, b = name_w + (36 if lo < 0 else 2), w - (36 if hi > 0 else 2)

    def X(x: float) -> float:
        return a + (x - lo) / ((hi - lo) or 1) * (b - a)
    out, h = [], row * len(items)
    for i, (nm, x) in enumerate(items):
        y, x0, x1 = i * row, min(X(x), X(0)), max(X(x), X(0))
        out += [_t(0, y + row / 2 + 3.3, nm, style="fill:" + INK),
                f'<rect x="{x0:.1f}" y="{y + 3}" width="{max(x1 - x0, 1):.1f}" height="{row - 6}" rx="1.5" '
                f'fill="{UP if x >= 0 else DOWN}"/>',
                _t(x1 + 4 if x >= 0 else x0 - 4, y + row / 2 + 3.3, sgn(x, dec, unit), "k", "start" if x >= 0 else "end")]
    out.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="0" y2="{h}" stroke="var(--grey)"/>')
    return _svg(w, h, out, label)


def reliability_chart(rel: list[dict[str, float]], w: int = 230, h: int = 132) -> str:
    left, bot, top = 34, 26, 8

    def X(p: float) -> float:
        return left + p * (w - left - 12)

    def Y(p: float) -> float:
        return top + (1 - p) * (h - top - bot)
    out = [f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1):.1f}" y2="{Y(1)}" stroke="var(--mid)" stroke-dasharray="4 3"/>']
    for p in (0, .25, .5, .75, 1):
        out += [f'<line x1="{X(0)}" x2="{X(1):.1f}" y1="{Y(p):.1f}" y2="{Y(p):.1f}" stroke="var(--soft)"/>',
                _t(left - 5, Y(p) + 3, f"{p:.0%}", anchor="end"), _t(X(p), h - 14, f"{p:.0%}", anchor="middle")]
    out += [f'<circle cx="{X(r["forecast"]):.1f}" cy="{Y(r["observed"]):.1f}" r="4" fill="{BLUE}" stroke="#fff"/>'
            for r in rel]
    out.append(_t(X(.5), h - 2, "Forecast probability", anchor="middle"))
    return _svg(w, h, out, "Forecast probability against observed frequency")


# ------------------------------------------------------------------ sections
def fig(title: str, sub: str, svg: str, src: str) -> str:
    return (f'<figure><h3>{esc(title)}</h3><p class="sub">{esc(sub)}</p>{svg}<p class="src">{esc(src)}</p></figure>')


def calendar(near: list[dict[str, Any]], later: list[dict[str, Any]], forecasts: dict[str, str], T: Any) -> str:
    mark = {"+": '<span class="up">▲</span>', "-": '<span class="down">▼</span>', "0": '<span class="na">·</span>'}
    rows = []
    for e in near:
        t, r, u = e["time"].tz_convert(WIB), REACTION[e["kind"]], e["unit"]
        prev = e.get("previous_text")
        if not prev and e["previous"] is not None:
            prev = n(e["previous"], 0 if "jobs" in u else 1) + ("" if u.startswith("%") else " ") + u
        rows.append([f'<span class="nw">{t:%a %d %b}</span><br><span class="na">'
                     f'{"Confirmed" if e["status"] == "confirmed" else "Expected"}</span>', f"{t:%H.%M}", esc(e["country"]),
                     f"<b style='display:block;min-width:130px'>{esc(e['name'])}</b>", dots(e["importance"]), esc(prev) if prev else NA,
                     esc(str(e["consensus"])) if e["consensus"] else NA,
                     f"<span class='nw'>{esc(r[0])}</span>", *[mark[x] for x in r[1:]]])
    late = "; ".join(f"{esc(e['name'])} {e['time'].tz_convert(WIB):%d %b, %H.%M}" for e in later)
    fc = " ".join(f"{esc(k)}: {T(v)}." for k, v in forecasts.items()) or "none found."
    return (table(["Date", "WIB", "Country", "Event", "Weight", "Previous", "Consensus", "If…",
                   *[x.title() for x in ASSETS]], rows, (0, 1, 2, 3, 4, 7))
            + f'<p class="note" style="margin-top:4px"><b>Later:</b> {late}.<br><b>Analyst forecasts, not consensus.</b> '
            f"{fc}<br>Arrows show the usual first reaction if the stated outcome happens; the opposite outcome reverses "
            "them. They are our judgement, not estimates. n/a: no figure from a named source. Expected: the date comes "
            "from a secondary calendar or a stated rule.</p>")


def scenario_table(fc: list[dict[str, Any]], assets: dict[str, Any], lean: dict[str, Any], T: Any) -> str:
    rows = []
    for f in fc:
        dec, pc = assets[f["symbol"]]["dec"], "%" if f["unit"] == "yield" else ""
        view = lean.get(f["symbol"])
        v = f"<b>{esc(view['view'])}.</b> {T(view['why'])}" if view else NA
        if "prob" not in f:
            rows.append([f"<b>{esc(f['name'])}</b>", n(f["spot"], dec, pc),
                         f"No reliable probability: {esc(f['test']['reason'])}", NA, NA, NA, v])
            continue
        p = rounded(f["prob"])
        bar = '<div class="pbar">' + "".join(f'<i class="{k}" style="flex:{max(p[k], 10)}">{p[k]}%</i>'
                                             for k in ("bear", "base", "bull")) + "</div>"
        rows.append([f"<b class='nw'>{esc(f['name'])}</b><br><span class='na'>"
                     f"{esc(f['test']['confidence'])}</span>", n(f["spot"], dec, pc), bar,
                     f"below&nbsp;{n(f['lower'], dec, pc)}<br><span class='na nw'>{esc(f['lower_label'])}</span>",
                     f"above&nbsp;{n(f['upper'], dec, pc)}<br><span class='na nw'>{esc(f['upper_label'])}</span>",
                     f"<span class='nw'>{n(f['range80'][0], dec)} to {n(f['range80'][1], dec, pc)}</span>",
                     v])
    return table(["Market, evidence", "Last close", "Bearish, base, bullish", "Bearish means", "Bullish means", "80% range",
                  "<span style='display:block;min-width:150px'>Analyst lean (judgement)</span>"], rows, (0, 2, 3, 4, 6))


def _macro_table(M: dict[str, Any]) -> str:
    """US indicators in two columns, split between groups."""
    groups: dict[str, list[list[str]]] = {}
    for r in M["table"]:
        when = pd.Timestamp(r["date"])
        groups.setdefault(r["group"], []).append(
            [esc(r["name"]), f"<b>{n(r['value'], r['dec'], r['suffix'])}</b>", n(r["previous"], r["dec"], r["suffix"]),
             f"Q{when.quarter} {when.year}" if "GDP" in r["name"] else f"{when:%b %Y}" if when.day == 1 else f"{when:%d %b}"])
    half, cols, used = (len(M["table"]) + len(groups)) / 2, ([], []), 0
    for g, trs in groups.items():
        cols[used >= half - 2].extend([[f"<tr class='grp'><td colspan='4'>{esc(g)}</td></tr>"], *trs])
        used += len(trs) + 1
    return "<div class='g2'>" + "".join(f"<div>{table(['US indicator', 'Latest', 'Before', 'Period'], c)}</div>"
                                        for c in cols) + "</div>"


def _asset_table(R: dict[str, Any], meta: dict[str, Any]) -> str:
    rows = []
    for s, r in R.items():
        if s not in meta:
            continue
        bp = r["unit"] == "bp"

        def lev(side: str) -> str:
            x = r.get(side)
            return f"{n(x[0], r['dec'])}<br><span class='na nw'>{esc(x[1])}</span>" if x else "1-year extreme"
        rows.append([f"<b class='nw'>{esc(r['name'])}</b>", n(r["last"], r["dec"], "%" if bp else ""),
                     *[delta(r[k], 0 if bp else 1, " bp" if bp else "%", not bp) for k in ("d1", "w1", "m1", "ytd")],
                     esc(r["trend"]), n(r["rsi"], 0), f"{n(r['vol'], 0, ' bp' if bp else '%')}, {n(r['vol_pct'], 0)}",
                     lev("support"), lev("resistance"),
                     f"{sgn(r['cot_net'], 0)}, {r['cot_pct']:.0f}" if "cot_net" in r else NA])
    return table(["Market", "Last", "1 day", "1 week", "1 month", "Year to date", "Trend", "RSI", "Volatility, rank",
                  "Support", "Resistance", "Fund position, rank"], rows, (0, 6))


def signal_table(d: dict[str, Any]) -> str:
    vote = {1: '<span class="up">Positive</span>', 0: "Neutral", -1: '<span class="down">Negative</span>'}
    return table(["Signal", "Reading", "Vote"], [[esc(x), esc(t), vote[v]] for x, v, t in d["signals"]], (0, 1))


def results_table(d: dict[str, Any]) -> str:
    if not d["results"]:
        return "<p class='note'>No US release this week could be matched with a forecast.</p>"
    return (table(["Recent US data", "Actual", "Forecast"],
                  [[esc(r["name"]), f"<b>{n(r['actual'], r['dec'], r['unit'])}</b>", n(r["forecast"], r["dec"], r["unit"])]
                   for r in d["results"]])
            + "<p class='src'>Actual: official agencies, via FRED. Forecast: Forex Factory.</p>")


def macro_card(m: dict[str, Any], T: Any) -> str:
    return (f"<div class='mac'><span class='lab'>{esc(m['region'])}</span><h3>{esc(m['title'])}</h3><p>{T(m['what'])} "
            f"{T(m['means'])} {T(m['matters'])}</p><p class='ch'>{T(m['channel'])}</p><dl><dt>Tends to gain</dt><dd>"
            f"{T(m['gains'])}</dd><dt>Under pressure</dt><dd>{T(m['loses'])}</dd></dl></div>")


def macro_charts(d: dict[str, Any]) -> list[str]:
    S, ttl, charts = d["macro"]["series"], d["analyst"].get("titles") or {}, []
    cut, infl = d["now"] - pd.DateOffset(years=4), []
    for nm, k, c in (("Core PCE", "PCEPILFE", INK), ("Core CPI", "CPILFESL", BLUE)):
        if k in S:
            s = S[k]
            infl.append((nm, pd.Series({s.index[-1 - i]: yoy(s, i) for i in range(len(s) - 13)
                                        if s.index[-1 - i] >= cut}).sort_index(), c))
    if infl:
        charts.append(fig(ttl.get("inflation", "US core inflation"), "Change on a year earlier",
                          lines(infl, "Core inflation", h=126, hlines=[(2.0, "Fed target 2%", ORANGE)]), "BLS and BEA, via FRED."))
    if "curve" in S:
        charts.append(fig(ttl.get("curve", "US Treasury yield curve"), "Yield by maturity, %", curve_chart(S["curve"]),
                          "US Treasury, par yields."))
    return charts


def sector_fig(d: dict[str, Any]) -> str:
    miss = f" Left out, latest close missing: {', '.join(d['sector_missing'])}." if d["sector_missing"] else ""
    return fig((d["analyst"].get("titles") or {}).get("sectors", "Sector performance"),
               "Return minus S&P 500, one week, percentage points",
               bars([(r["name"], r["w1"]) for r in d["relative"]], "Relative performance", "", row=14),
               f"ETFs, total return, Yahoo Finance.{miss}")


def insight_card(i: dict[str, Any]) -> str:
    return (f"<div><span class='lab'>{esc(i['tag'])}</span><h3>{esc(i['title'])}</h3><p>{esc(i['observation'])} "
            f"{esc(i['evidence'])}</p><dl><dt>Implication</dt><dd>{esc(i['implication'])}</dd><dt>Catalyst</dt><dd>"
            f"{esc(i['catalyst'])}</dd><dt>Wrong if</dt><dd>{esc(i['invalidation'])}</dd></dl></div>")


def risk_table(d: dict[str, Any], T: Any) -> str:
    return table(["", "Risk", "Why it matters now", "Watch", "Warning", "Impact", "Score"],
                 [[str(i), f"<b>{esc(r['name'])}</b>", T(r["why"]), T(r["watch"]),
                   f'<span class="nw">{dots(r["level"])}{"" if r["basis"] == "measured" else "*"}</span>', str(r["impact"]), str(r["score"])]
                  for i, r in enumerate(d["risks"], 1)], (0, 1, 2, 3, 4))


def method(d: dict[str, Any]) -> str:
    """How the weekly probabilities were made and how they did on past data."""
    L, tests = d["ledger"], [f["test"] for f in d["forecasts"]]
    weeks, cov = [t["weeks"] for t in tests], [x for t in tests for x in t.get("coverage80_range", [])]
    track = (f"{L['scored']} of {L['recorded']} recorded forecasts have been scored. The 80% range held {L['coverage80']:.0%} "
             "of the time." if L["scored"] else
             f"{L['recorded']} forecasts are recorded and none has matured yet, so there is no live track record. "
             "The evidence comes only from replaying the method on past data.")
    P = "<p style='margin-top:4px'>"
    return ("<div class='meth'>"
          + fig("Forecasts against outcomes", "Historical replay, all markets, five groups", reliability_chart(d["reliability"]),
                "Vertical: how often it happened.")
          + "<div><h3>How far to trust these numbers</h3><p><b>Method.</b> Past moves are scaled by the volatility of their "
          "time and applied to today's volatility. We then count how many end beyond the nearest important price levels.</p>"
          f"{P}<b>Test.</b> We replayed the method over {min(weeks)} to {max(weeks)} separate weeks per market, using only data "
          f"known at the time, and repeated it for every starting day of the week. The 80% range held in {min(cov):.0%} to "
          f"{max(cov):.0%} of weeks. Pass marks were fixed before "
          f"the test.</p>{P}<b>Limit.</b> It knows how far markets usually move and how close the levels are. It has no view on "
          "direction and does not see scheduled data, holidays or news.</p>"
          f"{P}<b>Track record.</b> {track}</p></div></div>")


def source_list(src: dict[int, Any]) -> str:
    refs = "".join(f"<p><b>{k}</b> <a href='{esc(v[1])}'>{esc(v[0])}</a>{' (secondary)' if v[2] == 'secondary' else ''}</p>"
                   for k, v in src.items())
    return (f"<div class='refs'>{refs}<p><b>Data</b> Yahoo Finance, Binance, FRED, US Treasury, ECB, CFTC, "
            "alternative.me, Forex Factory; BLS, BEA, Census and Fed release calendars</p></div>")


def render(d: dict[str, Any], fx: dict[str, Any] | None = None) -> str:
    """One HTML document. `d`: market_report.assemble; `fx`: forecasts and decisions, two more pages."""
    total = PAGES + (2 if fx else 0)
    a, M, R, src = d["analyst"], d["macro"], d["rows"], d["analyst"]["sources"]
    F, S, meta, ttl = M["facts"], M["series"], d["assets"], a.get("titles") or {}
    when, last = d["generated"].tz_convert(WIB), R["^GSPC"]["date"]
    label = d["stance"][0]

    def T(x: str) -> str:
        return rich(x, src)

    def head(full: bool = False) -> str:
        bar = (f'<div class="bar"><span><b>CQTI Market Intelligence</b> &nbsp; Weekly outlook</span>'
               f"<span>{when:%A, %d %B %Y, %H.%M} WIB</span></div>")
        if not full:
            return f'<header class="slim">{bar}</header>'
        return f"<header>{bar}<h1>{esc(a['headline'])}</h1><p class='dek'>{T(a['standfirst'])}</p></header>"

    def foot(i: int, text: str) -> str:
        return f"<footer><span>{text}</span><b>{i} / {total}</b></footer>"

    # ---- page 1: executive view
    neg, pos = (sum(s[1] == k for s in d["signals"]) for k in (-1, 1))
    cells = [("Risk stance", label, f"{neg} of {len(d['signals'])} signals negative, {pos} positive"),
             ("Market-implied regime", esc(d["regime"][:1].upper() + d["regime"][1:]),
              f"Growth proxy {esc(d['labels']['growth_proxy'])}, inflation proxy {esc(d['labels']['inflation_proxy'])}"),
             ("Stock volatility (VIX)", n(R["^VIX"]["last"]), f"{sgn(R['^VIX']['w1'])} in a week"),
             ("Crypto fear and greed", n(F.get("fear_greed"), 0) + " of 100",
              n(F.get("fear_greed", math.nan) - F.get("fear_greed_chg7", math.nan), 0) + " a week ago")]
    strip = "<div class='strip'>" + "".join(f"<div><span>{x}</span><b>{y}</b><em>{z}</em></div>" for x, y, z in cells) + "</div>"
    perf = sorted(((r["name"], r["w1"]) for s, r in R.items() if s in meta and r["unit"] == "%"), key=lambda x: -x[1])
    sig, res = signal_table(d), results_table(d)
    p1 = (head(True) + strip + f"<p class='sum'>{T(a['summary'])}</p><div><h2>Five things to know</h2><ul class='take'>"
          + "".join(f"<li><span class='lab'>{esc(x['tag'])}</span><span>{T(x['text'])}</span></li>" for x in a["takeaways"])
          + "</ul></div><div class='g2'>"
          + fig(ttl.get("performance", "Weekly performance"), f"Change over the last week, to {last}",
                bars(perf, "Weekly performance"), "Yahoo Finance, Binance. Crypto: seven days; others: five sessions.")
          + f"<div><h3>Why the stance is {label.lower()}</h3>{sig}<p class='src'>Risk-on or risk-off needs a net three "
          f"votes of {len(d['signals'])}. The cut-offs are assumptions.</p></div></div><div class='g2'><div>{res}</div>"
          "<div><h3>Main risks and catalysts ahead</h3><ul class='take'>"
          + "".join(f"<li class='plain'>{T(x)}</li>" for x in a["catalysts"])
          + f"</ul><p class='note' style='margin-top:4px'>Top-ranked risks: "
          f"{esc(', '.join(r['name'].lower() for r in d['risks'][:3]))}. Details on page 6.</p></div></div>"
          + foot(1, "Personal research. Not investment advice."))

    # ---- page 2: macro
    charts = macro_charts(d)
    p2 = (head() + "<div><h2>Global macro<small>What happened, what it means and how it reaches markets</small></h2>"
          "<div class='g2' style='row-gap:11px'>" + "".join(macro_card(m, T) for m in a["macro"]) + "</div></div><div class='g2'>" + "".join(charts) + "</div>"
          + foot(2, "Small numbers refer to the source list on page 6."))

    # ---- page 3: calendar and cross-asset
    cut1 = d["now"].tz_localize("UTC") - pd.DateOffset(months=9)

    def tech(sym: str, key: str) -> str:
        s = d["prices"][sym].dropna()
        f = next((x for x in d["forecasts"] if x["symbol"] == sym), {})
        ln = [(nm, x[x.index >= cut1], c) for nm, x, c in (("Close", s, INK), ("50-day", s.rolling(50).mean(), BLUE),
                                                           ("200-day", s.rolling(200).mean(), ORANGE))]
        hl = [(f["upper"], "Bullish above", UP), (f["lower"], "Bearish below", DOWN)] if "prob" in f else []
        title = ttl.get(key, f"{R[sym]['name']}, trend {R[sym]['trend'].lower()}")
        return fig(title, "Daily close, moving averages and this week's scenario levels",
                   lines(ln, title, 0, "", h=175, right=98, hlines=hl),
                   "Yahoo Finance" + (", Binance for the latest day." if sym.endswith("-USD") else "."))
    c = d["corr"]
    cn = [x for x in ("S&P 500", "US 10-year yield", "Dollar index", "Gold", "WTI crude", "Bitcoin") if x in c]
    short = {"US 10-year yield": "10-year", "Dollar index": "Dollar", "WTI crude": "Oil"}
    cor = table(["60-day correlation", *[esc(short.get(x, x)) for x in cn]],
                [[esc(x), *["" if i <= j else n(c.loc[x, y], 2) for j, y in enumerate(cn)]] for i, x in enumerate(cn)])
    cot = next((r["cot_date"] for r in R.values() if "cot_date" in r), "n/a")
    p3 = (head() + "<div><h2>US economy<small>Latest official figures</small></h2>" + _macro_table(M)
          + "<p class='src'>Official publishers via FRED, latest revised values. Before: the previous period. n/a: no "
          "comparable earlier figure.</p></div><div><h2>Economic calendar<small>Next two weeks, Jakarta time</small></h2>"
          + calendar(d["near"], d["later"], a.get("forecasts") or {}, T)
          + "</div>" + foot(3, "Event dates can change. Check the publisher before relying on one."))
    p4 = (head() + "<div><h2>Cross-asset analysis<small>Completed closes only</small></h2>" + _asset_table(R, meta)
          + "<p class='src'>Trend: up above both the 50-day and 200-day averages, down below both. Volatility: 21-day, "
          "annualized, with its percentile over five years. Fund position: net futures of leveraged funds (managed money "
          f"for gold and oil) in % of open interest, with its three-year percentile, CFTC, {cot}.</p></div><div class='g2'>"
          + tech("^GSPC", "spx") + tech("BTC-USD", "btc") + "</div><div class='g2'>"
          + sector_fig(d)
          + f"<div>{cor}<p class='src'>Daily changes on shared trading days. 1: they move together. −1: opposite.</p></div></div>"
          + foot(4, "Levels are past prices or averages, not targets."))

    # ---- page 5: scenarios and insights
    p5 = (head() + f"<div><h2>Weekly outlook<small>Closing level on {pd.Timestamp(d['forecasts'][0]['target']):%d %B %Y}"
          "</small></h2>" + scenario_table(d["forecasts"], meta, a.get("lean") or {}, T)
          + "<p class='src'>Probabilities are statistical output from price history. The lean is our judgement and does not "
          "change them. Base case: a close between the two levels. Evidence: Moderate if the method beat average frequencies "
          "with 95% confidence on every starting day, otherwise Low. No forecast is guaranteed. Method and test results: page 6.</p></div>"
          "<div><h2>Investment insights<small>Ordered by how unusual the move is</small></h2><div class='ins'>"
          + "".join(insight_card(i) for i in d["insights"][:6]) + "</div></div>" + foot(5, "General market research, not personal advice."))

    # ---- page 6: risks, method, data status, sources
    rk = risk_table(d, T)
    gaps = "; ".join(f"{k}: {v}" for k, v in {**M["missing"], **d["errors"]}.items())
    p6 = (head() + f"<div><h2>Risk assessment<small>Ranked by impact times warning level</small></h2>{rk}"
          "<p class='src'>Warning (0 to 3) is measured from the data on these pages, except * which is our judgement. Impact "
          "(1 to 3) is a fixed assumption about how far the risk could move stocks and crypto. The score is not a "
          "probability.</p></div><div><h2>Method, data and limits</h2>" + method(d) + "<div style='height:8px'></div><div class='g2'><div><h3>Timing</h3><p>Stocks, bonds, "
          f"currencies and commodities: close of {pd.Timestamp(last):%d %B}. Crypto: day ending 07.00 WIB on "
          f"{pd.Timestamp(R['BTC-USD']['date']) + pd.Timedelta(days=1):%d %B}. All prices are historical closes, not live "
          "quotes.</p><h3 style='margin-top:6px'>Not covered</h3><p>ISM surveys, CME rate probabilities and daily ETF flows "
          "have no free automatic source. They appear only where a cited article gives them.</p>"
          f"<p style='margin-top:4px'>{esc('Unavailable or too old: ' + gaps if gaps else 'Every automatic series was available' + (', some from saved copies.' if d['reused'] else '.'))}</p></div><div><h3>Known issues "
          "in this report</h3>" + "".join(f"<p style='margin-bottom:3px'>{T(x)}</p>" for x in [*d["notes"], *(a.get("notes") or []), *(a.get("conflicts") or [])])
          + "</div></div></div>"
          f"<div><h2>Sources</h2>{source_list(src)}</div>"
          "<p class='note'>Prepared with the help of AI for the owner's personal research. It is not investment advice or an "
          "invitation to trade. Probabilities describe past behavior and can be wrong. Past performance does not "
          "guarantee future results. CQTI places no trades, and its risk engine has approved no position.</p>" + foot(6, "Reproduce: python run_cqti.py dashboard --pdf"))
    extra: list[str] = []
    if fx:
        from .forecast_view import pdf_pages           # it uses this module's table and chart helpers
        extra = [head() + body + foot(7 + i, "Simulated research. CQTI sends no orders.") for i, body in enumerate(pdf_pages(fx, d, T))]
    css = (HERE / "report.css").read_text(encoding="utf-8")
    pages = "".join(f'<div class="page">{p}</div>' for p in (p1, p2, p3, p4, p5, p6, *extra))
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>CQTI Market Intelligence</title>'
            f"<style>{css}</style></head><body>{pages}{CHECK}</body></html>")


# The page measures itself and reports through the PDF title, so one browser run does both jobs.
CHECK = ("<script>document.fonts.ready.then(()=>{const o=[...document.querySelectorAll('.page')].map((p,i)=>"
         "[...p.children].some(c=>c.getBoundingClientRect().bottom>p.getBoundingClientRect().bottom-9"
         "||[...c.querySelectorAll('*')].some(x=>x.getBoundingClientRect().right>p.getBoundingClientRect().right-40))"
         "?i+1:0).filter(Boolean);document.title=o.length?'OVERFULL '+o.join(' '):'CQTI Market Intelligence'})</script>")


def overfull(pdf_path: Path) -> list[int]:
    """Pages whose content did not fit, read from the title the page gave itself."""
    raw = pdf_path.read_bytes()
    m = re.search(rb"/Title\s*\((.*?)\)", raw)
    if m is None or b"CQTI" not in m[1] and b"OVERFULL" not in m[1]:
        raise RuntimeError("the PDF carries no layout check")
    return [int(x) for x in re.findall(rb"\d+", m[1])] if b"OVERFULL" in m[1] else []


def to_pdf(html_path: Path, pdf_path: Path) -> bool:
    """Print with an installed Edge or Chrome. Returns False if neither exists."""
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe is None:
        return False
    pdf_path.unlink(missing_ok=True)                  # so an old file can never pass for a new one
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}",
                        "--virtual-time-budget=4000", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                       check=True, capture_output=True, timeout=90)
        for _ in range(120):                          # the launcher can return before the file is written
            if pdf_path.exists() and pdf_path.read_bytes()[-1024:].rstrip().endswith(b"%%EOF"):
                return True
            time.sleep(.25)
    return False
