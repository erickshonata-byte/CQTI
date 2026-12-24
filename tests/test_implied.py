"""Market-implied outlook: option-implied chances, event-market prices, ledger and scoring. SYNTHETIC data only."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import tests  # noqa: F401  (sets import paths)
from cqti.intelligence import implied as im
from cqti.intelligence import implied_view as mv
from cqti.intelligence import scenarios

NOW = pd.Timestamp("2026-12-23T22:00:00Z")
CFG = {"version": "im-test", "ledger": "led.jsonl", "outcomes": "out.jsonl", "min_scored": 3,
       "deribit": {"base": "D/", "assets": {"BTC-USD": "BTC"}, "horizons": [1, 7, 30], "tolerance": 0.5, "min_days": 0.5, "min_strikes": 6, "expiry_hour_utc": 8,
                   "positioning": {"expiries": 5, "min_share": 0.05, "top": 3}},
       "kalshi": {"base": "K/", "decision": "DEC", "rate": "RATE", "cpi": "CPI", "cpi_yoy": "CPIYOY", "meetings": 2, "releases": 1, "max_spread": 0.10}}


def book(f: float, vol, days: list[int], strikes: np.ndarray) -> list[dict]:
    """SYNTHETIC Deribit rows. `vol(k)` gives implied volatility (decimal) at log-moneyness k."""
    rows = []
    for d in days:
        e = (NOW + pd.Timedelta(days=d)).normalize()
        for k in strikes:
            for side in ("C", "P"):
                rows.append({"instrument_name": f"BTC-{e:%d%b%y}".upper() + f"-{k:.0f}-{side}", "mark_iv": 100 * vol(math.log(k / f)), "underlying_price": f, "open_interest": 1.0})
    return rows


def event(ticker: str, when: str, markets: list[dict], strike_date: bool = True) -> dict:
    return {"event_ticker": ticker, "title": ticker, "strike_date": when if strike_date else None,
            "markets": [m | {"status": "active", "close_time": when} for m in markets]}


def quote(b: float, a: float, **kw) -> dict:
    return {"yes_bid_dollars": f"{b:.4f}", "yes_ask_dollars": f"{a:.4f}"} | kw


class TestOptions(unittest.TestCase):
    def test_flat_volatility_matches_lognormal(self):
        f, sig, t = 100.0, 0.6, 30 / 365
        s = pd.Series(sig, index=np.linspace(40, 250, 120))
        grid, above = im.distribution(f, s, t, n=2000)
        sd = sig * math.sqrt(t)
        self.assertAlmostEqual(float(np.interp(f, grid, above)), norm.cdf(-sd / 2), places=3)
        self.assertAlmostEqual(im.level(grid, above, 0.5), f * math.exp(-sd * sd / 2), delta=0.15)
        self.assertAlmostEqual(im.level(grid, above, 0.1), f * math.exp(-sd * sd / 2 + norm.ppf(0.9) * sd), delta=0.3)

    def test_skewed_smile_gives_a_valid_distribution(self):
        s = pd.Series([0.9 - 0.8 * math.log(k / 100) for k in np.linspace(50, 200, 40)], index=np.linspace(50, 200, 40))
        grid, above = im.distribution(100.0, s, 14 / 365)
        self.assertTrue(((above >= 0) & (above <= 1)).all())
        self.assertTrue((np.diff(above) <= 1e-12).all())

    def test_level_beyond_listed_strikes_is_none(self):
        grid, above = im.distribution(100.0, pd.Series(0.5, index=np.linspace(95, 105, 11)), 30 / 365)
        self.assertIsNone(im.level(grid, above, 0.01))

    def test_expiry_choice_never_interpolates(self):
        ex = [NOW + pd.Timedelta(days=d) for d in (0.2, 1.1, 9, 40, 90)]
        got = im.pick_expiries(ex, NOW, [1, 7, 30, 365], 0.5, 0.5)
        self.assertEqual(got, {1: ex[1], 7: ex[2], 30: ex[3]})

    def test_outlook_from_book(self):
        strikes = np.arange(60, 160, 5.0)
        d = im.parse_options(book(100.0, lambda k: 0.6, [2, 8, 31], strikes))
        rows = im.option_outlook(d, 100.0, NOW, CFG["deribit"])
        self.assertEqual([r["horizon"] for r in rows], [1, 7, 30])
        for r in rows:
            self.assertLess(r["p_up"], 0.5)                      # flat smile, spot = forward: slightly below one half
            self.assertLess(r["q10"], 100.0)
            self.assertGreater(r["q90"], 100.0)

    def test_too_few_strikes_is_left_out(self):
        d = im.parse_options(book(100.0, lambda k: 0.6, [8], np.array([95.0, 100.0, 105.0])))
        self.assertEqual(im.option_outlook(d, 100.0, NOW, CFG["deribit"]), [])


class TestEvents(unittest.TestCase):
    def test_wide_or_missing_quote_has_no_price(self):
        self.assertAlmostEqual(im.mid(quote(0.40, 0.44), 0.1), 0.42)
        self.assertIsNone(im.mid(quote(0.20, 0.45), 0.1))
        self.assertIsNone(im.mid({"yes_bid_dollars": None, "yes_ask_dollars": "0.3"}, 0.1))

    def test_decision_shares_add_to_one(self):
        e = event("DEC-27JAN", "2027-01-27T19:00:00Z", [quote(0.80, 0.84, ticker="a", yes_sub_title="Hike 25bps"), quote(0.14, 0.16, ticker="b", yes_sub_title="Fed maintains rate"),
                                                      quote(0.0, 0.30, ticker="c", yes_sub_title="Cut 25bps")])
        d = im.decision(e, 0.1)
        self.assertAlmostEqual(sum(o["share"] for o in d["outcomes"] if o["share"] is not None), 1.0)
        self.assertEqual(d["outcomes"][0]["label"], "Hike 25bps")
        self.assertIsNone(next(o for o in d["outcomes"] if o["label"] == "Cut 25bps")["p"])

    def test_ladder_values_and_monotone_fix(self):
        ms = [quote(b, b + 0.02, ticker=f"t{x}", floor_strike=x, strike_type="greater") for x, b in ((-0.1, 0.89), (0.0, 0.60), (0.1, 0.62), (0.2, 0.09))]
        L = im.ladder(event("CPI-26DEC", "2027-01-13T13:29:00Z", ms, False), 0.1)
        self.assertAlmostEqual(sum(v["p"] for v in L["values"]), 1.0)
        self.assertTrue(all(v["p"] >= -1e-12 for v in L["values"]))   # the crossed quote at 0.1 is lowered to 0.61
        self.assertEqual(L["median"], 0.2)                         # running total 0.10, 0.39, 0.39, 0.90
        self.assertEqual(L["values"][0]["label"], "-0.1 or lower")
        self.assertEqual(L["values"][-1]["label"], "0.3 or higher")

    def test_uneven_ladder_names_ranges(self):
        ms = [quote(b, b + 0.02, ticker=f"t{x}", floor_strike=x, strike_type="greater") for x, b in ((3.5, 0.9), (3.6, 0.5), (4.1, 0.1))]
        L = im.ladder(event("Y-26DEC", "2027-01-13T13:29:00Z", ms, False), 0.1)
        self.assertEqual([v["label"] for v in L["values"]], ["3.5 or lower", "3.6", "3.7 to 4.1", "4.2 or higher"])

    def test_upcoming_sorts_and_skips_past(self):
        ev = [event("b", "2027-03-01T00:00:00Z", []), event("a", "2027-01-01T00:00:00Z", []), event("old", "2026-12-01T00:00:00Z", [])]
        self.assertEqual([e["event_ticker"] for e in im.upcoming(ev, NOW, 5)], ["a", "b"])


def fake_get(pages: dict[str, object]):
    def get(url: str) -> str:
        for k, v in pages.items():
            if url.startswith(k):
                return json.dumps(v)
        raise TimeoutError(f"{url} is not answering")
    return get


def pages() -> dict[str, object]:
    strikes = np.arange(60, 160, 5.0)
    dec = event("DEC-27JAN", "2027-01-27T19:00:00Z", [quote(0.80, 0.84, ticker="DEC-27JAN-H25", yes_sub_title="Hike 25bps"), quote(0.14, 0.16, ticker="DEC-27JAN-H0", yes_sub_title="Fed maintains rate")])
    cpi = event("CPI-26DEC", "2027-01-13T13:29:00Z", [quote(b, b + 0.02, ticker=f"CPI-26DEC-T{x}", floor_strike=x, strike_type="greater") for x, b in ((-0.1, 0.89), (0.0, 0.5), (0.1, 0.1))], False)
    return {"D/get_book_summary_by_currency?currency=BTC": {"result": book(100.0, lambda k: 0.6, [2, 8, 31], strikes)},
            "D/get_index_price?index_name=btc_usd": {"result": {"index_price": 100.0}},
            "K/events?series_ticker=DEC": {"events": [dec]}, "K/events?series_ticker=CPI&": {"events": [cpi]},
            "K/events?series_ticker=RATE": {"events": []}, "K/events?series_ticker=CPIYOY": {"events": []}}


class TestLedger(unittest.TestCase):
    def test_snapshot_records_once_and_stale_copy_is_not_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = im.today(fake_get(pages()), lambda u: None, CFG, NOW, root, write=True)
            self.assertGreater(a["recorded"], 0)
            self.assertEqual(im.today(fake_get(pages()), lambda u: None, CFG, NOW, root, write=True)["recorded"], 0)
            later = NOW + pd.Timedelta(days=1)
            stale = im.today(fake_get(pages()), lambda u: "2026-12-23T22:00:00Z", CFG, later, root, write=True)
            self.assertEqual(stale["recorded"], 0)
            self.assertTrue(stale["options"]["BTC-USD"]["stale"])

    def test_failed_source_is_listed_not_invented(self):
        with tempfile.TemporaryDirectory() as d:
            P = pages()
            del P["D/get_book_summary_by_currency?currency=BTC"]
            S = im.today(fake_get(P), lambda u: None, CFG, NOW, Path(d), write=False)
            self.assertEqual(S["options"], {})
            self.assertIn("options BTC", S["errors"])
            self.assertIn("missing today", mv.chapter({"implied": S, "views": []}))

    def test_settle_and_score(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            im.today(fake_get(pages()), lambda u: None, CFG, NOW, root, write=True)
            led = scenarios.read_ledger(root / "led.jsonl")
            days = sorted({r["target_utc"][:10] for r in led if r["kind"] == "option"})
            P = pages() | {"D/get_delivery_prices": {"result": {"data": [{"date": x, "delivery_price": 104.0} for x in days]}},
                           "K/markets?event_ticker=DEC-27JAN": {"markets": [{"ticker": "DEC-27JAN-H25", "result": "yes"}, {"ticker": "DEC-27JAN-H0", "result": "no"}]},
                           "K/markets?event_ticker=CPI-26DEC": {"markets": [{"ticker": f"CPI-26DEC-T{x}", "result": r} for x, r in ((-0.1, "yes"), (0.0, "yes"), (0.1, "no"))]}}
            S = im.today(fake_get(P), lambda u: None, CFG, pd.Timestamp("2027-03-01T00:00:00Z"), root, write=True)
            out = scenarios.read_ledger(root / "out.jsonl")
            self.assertEqual(len([r for r in out if r["kind"] == "option"]), len([r for r in led if r["kind"] == "option"]))
            self.assertTrue(all(r["up"] for r in out if r["kind"] == "option"))
            self.assertEqual(S["scores"]["option"]["hit"], 0.0)          # every chance was below one half and every price rose
            self.assertTrue(S["scores"]["event"]["enough"])
            again = im.today(fake_get(P), lambda u: None, CFG, pd.Timestamp("2027-03-02T00:00:00Z"), root, write=True)
            self.assertEqual(len(scenarios.read_ledger(root / "out.jsonl")), len(out))   # outcomes are appended once
            self.assertEqual(again["scores"]["option"]["n"], S["scores"]["option"]["n"])


def oi_rows(spec: dict[tuple[float, str], float], day: str = "25DEC26") -> list[dict]:
    """SYNTHETIC open interest for one expiry: {(strike, side): coins}."""
    return [{"instrument_name": f"BTC-{day}-{k:.0f}-{t}", "mark_iv": 60.0, "underlying_price": 100.0, "open_interest": oi} for (k, t), oi in spec.items()]


class TestPositioning(unittest.TestCase):
    def test_max_pain_by_hand(self):
        d = im.open_interest(oi_rows({(90, "P"): 10, (100, "C"): 1, (110, "C"): 10}))
        # payouts: 0 at 90, 0 at 100, 10 at 110; ties go to the lowest strike
        pay = {x: sum(o * max(0, x - k) if t == "C" else o * max(0, k - x) for (k, t), o in {(90, "P"): 10, (100, "C"): 1, (110, "C"): 10}.items()) for x in (90, 100, 110)}
        self.assertEqual(pay, {90: 0, 100: 0, 110: 10})
        self.assertEqual(im.max_pain(d), 90.0)
        d2 = im.open_interest(oi_rows({(80, "P"): 50, (120, "C"): 5, (100, "C"): 1}))
        self.assertEqual(im.max_pain(d2), 80.0)   # at 80 no put pays and calls are out of the money

    def test_walls_shares_and_touch(self):
        strikes = np.arange(60, 160, 5.0)
        rows = book(100.0, lambda k: 0.6, [2, 31], strikes)
        for r in rows:
            if r["instrument_name"].endswith("-85-P") or r["instrument_name"].endswith("-120-C"):
                r["open_interest"] = 40.0
        P = im.positioning(rows, 100.0, NOW, CFG["deribit"])
        self.assertEqual(len(P), 2)
        self.assertAlmostEqual(sum(r["share"] for r in P), 1.0)
        self.assertEqual((P[0]["put_wall"], P[0]["call_wall"]), (85.0, 120.0))
        self.assertTrue(all(r["big"] for r in P))
        self.assertLess(P[0]["touch_put"], P[1]["touch_put"])     # more time, likelier touch
        self.assertGreater(P[0]["touch_put"], 0)

    def test_pin_settlement_and_pre_registered_scoring(self):
        made = "2026-12-20"
        led = [{"kind": "pin", "id": f"BTC-USD 2027-01-{i:02d}", "symbol": "BTC-USD", "made_on": made, "observed_utc": "2026-12-20T22:00:00Z",
                "target_utc": f"2027-01-{i:02d}T08:00:00+00:00", "spot": 100.0, "share": 0.3, "max_pain": 110.0, "put_wall": 90.0, "call_wall": 130.0,
                "touch_put": 0.2, "touch_call": 0.1} for i in range(1, 5)]
        led.append(led[0] | {"id": "BTC-USD 2027-01-09", "target_utc": "2027-01-09T08:00:00+00:00", "share": 0.01})          # too small: not scored
        led.append(led[0] | {"made_on": "2026-12-31", "observed_utc": "2026-12-31T22:00:00Z"})                                  # under 24 h before: not used
        bars = pd.DataFrame({"high": [108.0, 131.0], "low": [89.0, 95.0]}, index=pd.to_datetime(["2026-12-25T00:00Z", "2026-12-29T00:00Z"], utc=True))
        dl = {"BTC-USD": {f"2027-01-{i:02d}": 107.0 for i in range(1, 10)}}
        out = im.settle_pins(led, set(), dl, {"BTC-USD": bars}, pd.Timestamp("2027-01-10T00:00Z"))
        self.assertTrue(all(o["closer_pain"] for o in out))                   # 107 is 3% from max pain, 7% from spot
        self.assertTrue(out[0]["hit_put"] and out[0]["hit_call"])
        sc = im.pin_scores(led, out, 3, 0.05)
        self.assertEqual(sc["n"], 4)
        self.assertEqual(sc["pin"]["closer"], 1.0)
        self.assertGreater(sc["sweep"]["z"], 1.96)
        self.assertTrue(sc["enough"])
        self.assertFalse(im.pin_scores(led, out, 20, 0.05)["enough"])

    def test_pins_are_recorded_with_the_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            S = im.today(fake_get(pages()), lambda u: None, CFG, NOW, root, write=True)
            led = scenarios.read_ledger(root / "led.jsonl")
            self.assertTrue(S["options"]["BTC-USD"]["positions"])
            self.assertEqual(len([r for r in led if r["kind"] == "pin"]), len(S["options"]["BTC-USD"]["positions"]))
            self.assertEqual(S["pins"]["n"], 0)
            self.assertIn("Untested", mv.chapter({"implied": S, "views": []}))


class TestChapter(unittest.TestCase):
    def test_page_shows_options_fed_and_cpi_next_to_cqti(self):
        with tempfile.TemporaryDirectory() as d:
            S = im.today(fake_get(pages()), lambda u: None, CFG, NOW, Path(d), write=False)
        views = [{"symbol": "BTC-USD", "forecast": {7: {"p_up": 0.51}}}]
        html = mv.chapter({"implied": S, "views": views})
        for s in ("Options: chance higher", "CQTI: chance higher", "51%", "Hike 0.25", "CPI, month on month", "too few to judge", "risk-neutral"):
            self.assertIn(s, html)
        self.assertIn("not collected", mv.chapter({"views": views}))


if __name__ == "__main__":
    unittest.main()
