"""Macro regime and dashboard. All data SYNTHETIC."""
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from cqti.config import load_config
from cqti.intelligence import collect, dashboard, fmt
from cqti.intelligence.macro import indicator_series, macro_regime

MC = load_config()["macro"]


def px(n=400, seed=0):
    idx = pd.bdate_range("2023-01-02", periods=n, tz="UTC")
    t = np.linspace(0, 1, n)
    return pd.DataFrame({"^TNX": 4 - t, "^IRX": 3 + t, "HYG": 80 * (1 + 0.1 * t), "IEF": 100.0,
                         "TIP": 110 * (1 - 0.1 * t), "UUP": 28 * (1 + 0.05 * t),
                         "^VIX": 15 + 10 * t}, index=idx)


class TestMacro(unittest.TestCase):
    def test_labels_hand_case(self):
        m = macro_regime(px(), MC)
        self.assertEqual(m["regime"], "expansion-like")       # credit up, inflation proxy down
        self.assertEqual(m["labels"]["curve"], "inverted")    # 3 - 4 = -1
        self.assertAlmostEqual(m["indicators"]["curve_slope"]["value"], -1.0)
        self.assertEqual(m["labels"]["volatility"], "high")
        self.assertEqual(m["labels"]["dollar"], "strengthening")

    def test_missing_or_stale_input_is_unknown_not_filled(self):
        p = px()
        self.assertEqual(macro_regime(p.drop(columns="TIP"), MC)["regime"], "unknown")
        p.loc[p.index[-30]:, "HYG"] = np.nan
        m = macro_regime(p, MC)
        self.assertEqual(m["labels"]["growth_proxy"], "unknown")
        self.assertEqual(m["indicators"]["credit"]["date"], str(p.index[-31].date()))
        self.assertTrue(indicator_series(p)["credit"].iloc[-1:].isna().all())

    def test_no_look_ahead(self):
        p = px()
        q = p.copy()
        q.iloc[300:] *= 3
        self.assertEqual(json.dumps(macro_regime(p.iloc[:300], MC)),
                         json.dumps(macro_regime(q.iloc[:300], MC)))


class Strict(HTMLParser):
    VOID = {"meta", "input", "line", "path", "br", "rect", "circle"}

    def __init__(self):
        super().__init__()
        self.stack, self.ids = [], []

    def handle_starttag(self, tag, attrs):
        self.ids += [v for k, v in attrs if k == "id"]
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag not in self.VOID:
            assert self.stack.pop() == tag, tag


EMPTY = {"comparison": None, "portfolio": None, "signals": [], "risk": [], "fundamentals": None, "paper": []}


class TestDashboard(unittest.TestCase):
    """Saved strategy and company results on the dashboard."""

    def check(self, page):
        s = Strict()
        s.feed(page)
        self.assertEqual(s.stack, [])
        return page

    def test_empty_state_is_explicit_and_escaped(self):
        with tempfile.TemporaryDirectory() as t:
            r = {"comparison": collect.comparison(Path(t)), "portfolio": collect.portfolio(Path(t)), "risk": [],
                 "fundamentals": collect.fundamentals(Path(t)), "paper": collect.paper(Path(t)),
                 "signals": [{"strategy": "<b>x</b>", "date": "d", "status": "s", "proposed": "A 5%", "decision": "NO TRADE"}]}
        page = self.check(dashboard.evidence({"tests": []}, r) + dashboard.companies(r))
        for x in ("No portfolio run yet", "No strategy comparison yet", "No company research yet", "NO TRADE"):
            self.assertIn(x, page)
        self.assertNotIn("<b>x</b>", page)

    def test_with_reports_uses_latest(self):
        m = {"sharpe": 0.5, "stress_sharpe": 0.4, "cagr": 0.05, "ann_vol": 0.1, "max_drawdown": -0.2}
        res = {"conclusion": "NO EVIDENCE", "primary": "equal",
               "metrics": {"equal": {"out_of_sample": m}}, "benchmark": {"out_of_sample": m},
               "latest": {"date": "2024-01-01", "targets": {"SPY": 0.3, "TLT": -0.1}},
               "sharpe_diff_ci": {"equal": [0.0, -0.1, 0.1]}, "contribution_oos": {"SPY": -0.1},
               "brinson_oos": {"equity": dict.fromkeys(
                   ("allocation", "selection", "interaction", "trading", "costs"), 0.01)}}
        with tempfile.TemporaryDirectory() as t:
            for day, concl in (("2024-01-01", "OLD"), ("2024-02-01", "NO EVIDENCE")):
                d = Path(t) / f"{day}_portfolio"
                d.mkdir()
                (d / "results.json").write_text(json.dumps(res | {"conclusion": concl}))
                px()[["HYG", "UUP"]].set_axis(["equal", "buy_and_hold"], axis=1).to_csv(d / "nav.csv")
            port = collect.portfolio(Path(t))
        page = self.check(dashboard.evidence({"tests": []}, EMPTY | {"portfolio": port}))
        self.assertIn("No evidence", page)
        self.assertNotIn("Old", page)
        self.assertIn("−10.0%", page)
        w = dashboard.weekly(port["nav"], port["nav"].index[-1])
        self.assertEqual(w["dates"][-1], str(port["nav"].index[-1].date()))
        self.assertEqual((fmt.num(-0.0001, "%"), fmt.num(None)), ("0.0%", "n/a"))


if __name__ == "__main__":
    unittest.main()
