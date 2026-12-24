"""Optional preview page: it copies saved results, withholds what was withheld, and never upgrades a call."""
import copy
import json
import re
import tempfile
import unittest
from pathlib import Path

from cqti.intelligence import preview as pv


def view(sym="A", unit="price", spot=100.0, publish=("0.5", "0.8")):
    """SYNTHETIC market in the shape of data.json."""
    f = lambda k: {"target": "2026-01-09", "p_up": .55, "median": spot * 1.01, "interval": {"0.8": [spot * .9, spot * 1.2]}, "publish": list(publish)}  # noqa: E731
    fan = {k: [spot] * 20 for k in ("mid", "lo0.8", "hi0.8")} | {"dates": ["2026-01-05"] * 20}
    return {"symbol": sym, "name": f"Market {sym}", "dec": 0, "unit": unit, "spot": spot, "date": "2026-01-02", "main": 5, "horizons": [1, 5, 10, 20], "stop_pct": .04,
            "meta": {"trade": "T" + sym}, "regime": {"trend": "Range-bound", "vol": "high"}, "history": {"dates": ["2026-01-01", "2026-01-02"], "y": [spot / 1.1, spot]}, "fan": fan,
            "forecast": {str(h): f(h) for h in (1, 5, 10, 20)}, "scores": {str(h): {"coverage": {"0.8": .8}} for h in (1, 5, 10, 20)}}


def plan(sym="A", call="WAIT", gates=(True, False, None, None, False, None)):
    return {"symbol": sym, "call": call, "why": "No model passed.", "existing": "HOLD", "gates": list(gates), "fix": ["A model"], "cost": .001, "cases": []}


def saved(views=None, plans=None):
    return {"market": {"facts": {"cpi_yoy": 3.0, "hy_spread": None}, "facts_asof": {"cpi_yoy": "2025-12-01"}, "cross_asset": {}, "calendar": [{"time": "2026-01-05 13:30:00+00:00", "name": "Jobs", "status": "confirmed"}]},
            "forecasts": {"views": views or [view()], "plans": plans or [plan()], "takeaways": {"conclusion": "Wait.", "items": [{"tag": "T", "text": "x", "link": "forecast"}]},
                          "alpha": {"volatility": [{"symbol": "TA", "horizon": "week", "move": .02, "r2": .5, "passed": True}], "alpha": {"rows": [{"name": "R", "alpha": None}, {"name": "S", "alpha": .1}]}}}}


class PreviewTest(unittest.TestCase):
    def test_distances(self):
        self.assertAlmostEqual(pv.rel(110, 100, "price"), 10)
        self.assertAlmostEqual(pv.rel(4.9, 5.0, "yield"), -.1)
        self.assertIsNone(pv.rel(None, 100, "price"))
        self.assertIsNone(pv.rel(1, 0, "price"))

    def test_copies_the_saved_numbers(self):
        m = pv.payload(saved(), "2026-01-03")["markets"][0]
        x = m["h"][1]
        self.assertEqual((x["lo"], x["hi"], x["up"], x["held"], x["days"]), (90, 120, .55, .8, 5))
        self.assertAlmostEqual(x["rhi"], 20)
        self.assertAlmostEqual(m["day"], 10)
        self.assertEqual((m["call"], m["existing"], m["gates"][1], m["moves"][0]["move"]), ("WAIT", "HOLD", False, .02))

    def test_unpublished_range_is_withheld(self):
        x = pv.payload(saved([view(publish=("0.5",))]), "2026-01-03")["markets"][0]["h"][1]
        self.assertEqual((x["lo"], x["hi"], x["rlo"], x["rhi"]), (None,) * 4)

    def test_headline_never_upgrades_the_call(self):
        head = lambda *p: pv.payload(saved([view(x["symbol"]) for x in p], list(p)), "d")["headline"]  # noqa: E731
        self.assertTrue(head(plan()).startswith("Wait. No model has a tested edge"))
        self.assertTrue(head(plan(call="NO TRADE", gates=(False,) + (None,) * 5)).startswith("Wait."))
        self.assertEqual(head(plan(gates=(True, True, False, None, False, None))), "Wait. No market passes every check.")
        self.assertEqual(head(plan(), plan("B", "BUY", (True,) * 6)), "1 of 2 markets passed every check: Market B (buy).")

    def test_missing_values_stay_missing(self):
        P = pv.payload(saved(), "2026-01-03")
        self.assertEqual([f["text"][:12] for f in P["figures"]], ["of past one-", "US inflation"])
        self.assertEqual([r["name"] for r in P["alpha"]], ["S", "R"])
        self.assertIsNone(P["alpha"][1]["alpha"])
        self.assertEqual(P["events"][0]["time"], "05 Jan, 20.30 WIB")

    def test_page_is_self_contained_and_safe(self):
        d = saved()
        d["forecasts"]["plans"][0]["why"] = "</script><script>alert(1)</script>"
        before = copy.deepcopy(d)
        html = pv.render(d, "2026-01-03")
        self.assertEqual(d, before)                                             # the saved data is not changed
        self.assertEqual(html.count("</script>"), 2)
        self.assertIn("default-src 'none'", html)
        self.assertNotRegex(html, r"https?://|fetch\(|WebSocket|localStorage")
        data = json.loads(re.search(r'id="data">(.*?)</script>', html, re.S)[1])
        self.assertEqual(data["markets"][0]["why"], "</script><script>alert(1)</script>")
        self.assertIn("no orders are sent", html)

    def test_period_words(self):
        self.assertEqual([pv.period("2026-11-01", s) for s in ("day", "month", "quarter")], ["1 November", "November 2026", "quarter 4 of 2026"])
        self.assertEqual(pv.period(None, "day"), "")

    def test_same_input_same_page(self):
        self.assertEqual(pv.render(saved(), "2026-01-03"), pv.render(saved(), "2026-01-03"))

    def test_newest_day_with_data(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            self.assertIsNone(pv.newest(t))
            for x in ("2026-01-01", "2026-01-02", "2026-01-03"):
                (t / x).mkdir()
            for x in ("2026-01-01", "2026-01-02"):
                (t / x / "data.json").write_text("{}")
            self.assertEqual(pv.newest(t).name, "2026-01-02")


if __name__ == "__main__":
    unittest.main()
