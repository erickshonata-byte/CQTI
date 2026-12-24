"""Insights dashboard on SYNTHETIC prices: decisions, risk veto, text and page."""
import copy
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT, load_config
from cqti.intelligence import dashboard as P
from cqti.intelligence import quant_insights as Q
from risk.engine import RiskEngine
from tests.test_intelligence import EMPTY, Strict
from tests.test_market_report import offline_market

CFG = load_config()
BASE = yaml.safe_load((REPO_ROOT / "config" / "insights.yaml").read_text(encoding="utf-8"))


def synthetic(seed, n, freq, vol, start):
    i = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    r = np.random.default_rng(seed)
    c = pd.Series(100 * np.exp(r.normal(0, vol, n).cumsum()), index=i)
    o = c.shift(1).fillna(100.0)
    return {"close": c, "open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * .998,
            "volume": pd.Series(1e9, index=i)}


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = copy.deepcopy(BASE)
        keep = ("SPY", "GLD", "BTC-USD")
        cls.q["assets"] = {k: BASE["assets"][k] for k in keep}
        cls.q["signals"]["relative"]["min_names"] = 3
        B = {"SPY": synthetic(1, 2200, "B", .01, "2015-01-01"), "GLD": synthetic(2, 2200, "B", .008, "2015-01-01"),
             "BTC-USD": synthetic(3, 3080, "D", .03, "2015-01-01")}
        cls.B = B
        cls.d = Q.build(B, CFG, cls.q, RiskEngine(None, {k: a["class"] for k, a in cls.q["assets"].items()}), ["a note"])
        cls.now = pd.Timestamp("2026-12-18", tz="UTC")
        cls.html = P.render(cls.d, cls.q, None, EMPTY, cls.now)

    def test_no_limits_means_no_position(self):
        self.assertEqual({v["risk_action"] for v in self.d["assets"]}, {"VETO"})
        self.assertTrue(all(v["decision"]["call"] in ("WAIT", "NO TRADE", "AVOID") for v in self.d["assets"]))

    def test_every_test_is_counted(self):
        self.assertEqual(len(self.d["tests"]), 15)
        self.assertEqual(len(Q.trial_records(self.d, CFG, self.q, "x")), sum(t["sr_per_period"] is not None for t in self.d["tests"]))

    def test_size_never_above_one_and_hits_target(self):
        for v in self.d["assets"]:
            self.assertLessEqual(v["size"], 1)
            self.assertAlmostEqual(v["size"], min(1, .10 / v["vol"]))
            self.assertLess(v["stop"], v["price"])

    def test_page_data_is_valid_and_matches(self):
        m = re.search(r'id="data">(.*?)</script>', self.html, re.S)
        x = json.loads(m.group(1))
        for a, v in zip(x["assets"], self.d["assets"]):
            self.assertAlmostEqual(a["price"], v["price"], places=4)
            self.assertEqual({len(y) for y in a["series"].values() if y}, {len(a["series"]["dates"])})
            self.assertEqual(a["series"]["dates"][-1], v["date"])
            self.assertEqual(a["nav"]["dates"], sorted(set(a["nav"]["dates"])))

    def test_page_is_neutral_and_self_contained(self):
        self.assertNotRegex(self.html, r"(?i)mobee|satoshi|#29234f|#6550f5|#28c5c0")
        self.assertNotRegex(self.html, r"https?://")

    def test_one_page_joins_markets_and_signals(self):
        m = offline_market()
        page = P.render(self.d, self.q, m, EMPTY, self.now)
        s = Strict()
        s.feed(page)
        self.assertEqual(s.stack, [])
        self.assertEqual(len(s.ids), len(set(s.ids)))
        missing = {i for _, chapters in P.NAV for i, _ in chapters if i not in s.ids}
        desk = {"theses", "geopolitics", "breadth", "relations", "flows", "volatility", "sectors", "factors", "earnings", "regimes", "simulations", "stress", "attribution"}
        self.assertEqual(missing, {"plans", "forecast", "implied", "explorer", "validation", "record"} | desk | {"liquidity", "contagion", "modellab", "valuation", "lab", "catalysts", "allocation", "premia", "alpha", "regression"})      # no forecast study and no research data were passed
        app = (REPO_ROOT / "python" / "cqti" / "intelligence" / "assets" / "app.js").read_text(encoding="utf-8")
        self.assertRegex(app, r"\bexplorer: \(\) => \{ forecasts\(\)")      # the script draws a chapter by its name; a wrong name leaves it empty
        links = set(re.findall(r'href="#([\w-]+)"', page))
        self.assertTrue(links)
        self.assertEqual(links - set(s.ids), set())      # every link on the page leads somewhere
        self.assertNotIn('href="#forecast"', page)
        self.assertIn("insights", s.ids)                 # merged into another chapter, and its old address still works
        self.assertEqual(set(P.MERGED) & {i for _, chapters in P.NAV for i, _ in chapters}, set())
        self.assertNotIn(">nan", page.lower())
        x = {a["symbol"]: a["outlook"] for a in json.loads(re.search(r'id="data">(.*?)</script>', page, re.S)[1])["assets"]}
        self.assertEqual(sum(x["SPY"]["prob"].values()), 100)
        self.assertEqual(x["SPY"]["why"], "a &lt;b&gt; reason<sup>1</sup>")
        self.assertIsNone(x["GLD"])                    # no forecast was made for gold here

    def test_market_sections_are_left_out_without_market_data(self):
        self.assertNotIn('href="#week"', self.html)
        self.assertNotIn('id="economy"', self.html)

    def test_added_close_cannot_trade(self):
        b = self.B["BTC-USD"]
        t = b["close"].index[-1] + pd.Timedelta(days=1)
        e = Q.add_close(b, pd.Series([99.0], index=[t]))
        self.assertEqual(e["close"].iloc[-1], 99.0)
        self.assertTrue(np.isnan(e["open"].iloc[-1]))


class Decide(unittest.TestCase):
    def call(self, state, grade, action):
        v = {"states": dict.fromkeys(Q.NAMES, 0.0) | {"trend": state}, "grades": dict.fromkeys(Q.NAMES, "No evidence") | {"trend": grade}}
        return Q.decide(v, action, "reason")["call"]

    def test_table(self):
        self.assertEqual(self.call(1, "Supported", "APPROVE"), "CANDIDATE")
        self.assertEqual(self.call(1, "Supported", "VETO"), "NO TRADE")
        self.assertEqual(self.call(-1, "Supported", "APPROVE"), "AVOID")
        self.assertEqual(self.call(0, "Supported", "APPROVE"), "WAIT")
        self.assertEqual(self.call(1, "Weak", "APPROVE"), "WAIT")


class StartPage(unittest.TestCase):
    def test_opens_the_newest_finished_dashboard(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            f = root / "reports" / "dashboard"
            self.assertIsNone(P.start_page(f, root))
            for day in ("2026-12-19", "2026-12-21", "2026-12-22"):
                (f / day).mkdir(parents=True)
                if day != "2026-12-22":                          # a build that stopped early has no page
                    (f / day / "index.html").write_text("x", encoding="utf-8")
            page = P.start_page(f, root).read_text(encoding="utf-8")
            self.assertIn("url=reports/dashboard/2026-12-21/", page)
            self.assertNotIn("2026-12-22", page)
            self.assertIn("url=reports/preview/", P.start_page(f, root, root / "reports" / "preview").read_text(encoding="utf-8"))
            self.assertIsNone(P.start_page(f, root / "elsewhere"))


if __name__ == "__main__":
    unittest.main()
