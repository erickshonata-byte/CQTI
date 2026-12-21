"""Executive brief, decision matrix and data checks. SYNTHETIC inputs."""
import copy
import unittest

import numpy as np
import pandas as pd

from cqti.intelligence import brief, quality
from tests.test_market_report import offline_market

D = {"assets": [{"var_test": {"kupiec_p": .5, "independence_p": .5}}]}


class Quality(unittest.TestCase):
    def by(self, m, r=None):
        return {x["name"]: x for x in quality.checks(m, r or {}, D)}

    def test_flags_what_is_wrong_and_nothing_else(self):
        m = offline_market()
        a = self.by(m)
        self.assertEqual(a["Latest closes"]["status"], "OK")
        self.assertEqual(a["Risk limits"]["status"], "GAP")
        b = copy.deepcopy(m)
        k = next(s for s in b["rows"] if s != "^GSPC")
        b["rows"][k]["date"] = "2020-01-01"
        b["errors"]["Feed"] = "down"
        x = self.by(b)
        self.assertEqual((x["Latest closes"]["status"], x["Missing series"]["status"]), ("CHECK", "GAP"))
        self.assertIn("Feed: down", x["Missing series"]["detail"])

    def test_two_sources_are_compared(self):
        m = offline_market()
        i = pd.date_range("2026-01-01", periods=2, tz="UTC")
        m["close"] = pd.DataFrame({"^GSPC": [100., 101.], "SPY": [50., 50.5]}, index=i)
        self.assertEqual(self.by(m)["Two sources, same market"]["status"], "OK")
        m["close"]["SPY"] = [50., 52.]
        self.assertEqual(self.by(m)["Two sources, same market"]["status"], "CHECK")

    def test_approved_limits_remove_the_gap(self):
        self.assertNotIn("Risk limits", self.by(offline_market(), {"limits": True}))


class Stance(unittest.TestCase):
    def fx(self, existing="HOLD", **calls):
        c = {"BUY": [], "SELL": [], "WAIT": [], "NO TRADE": []} | calls
        return {"conclusion": {"calls": c, "supported": 0, "tests": 36}, "views": [{"name": "Gold", "decision": {"existing": existing}}, {"name": "Oil", "decision": {"existing": "HOLD"}}]}

    def test_wait_is_for_new_positions_and_hold_for_existing_ones(self):
        self.assertEqual(brief.stances(self.fx(WAIT=["Gold", "Oil"]))[::2], ("WAIT", "HOLD"))
        self.assertEqual(brief.stances(self.fx(**{"NO TRADE": ["Gold", "Oil"]}))[0], "NO TRADE")
        new, why, old, why2 = brief.stances(self.fx("SELL", BUY=["Oil"], WAIT=["Gold"]))
        self.assertEqual((new, old), ("BUY", "HOLD"))
        self.assertIn("Sell Gold", why2)

    def test_nothing_is_approved_without_limits(self):
        s = [{"strategy": "x", "decision": "APPROVE", "proposed": "A 5%", "status": "s"}]
        self.assertEqual(brief.approved({"signals": s}), 0)
        self.assertEqual(brief.approved({"signals": s, "limits": True}), 1)
        self.assertIn("No approved risk limits", brief.ladder({"assets": [], "tests": []}, {"signals": s}, None))

    def test_company_without_an_assessment_shows_no_verdict(self):
        h = brief.company({"symbol": "<X>", "error": "no statements"}, .2)
        self.assertIn("&lt;X&gt;", h)
        self.assertNotIn("Pass", h)


if __name__ == "__main__":
    unittest.main()
