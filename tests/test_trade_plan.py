"""Quant trade plans and automatic takeaways. SYNTHETIC inputs only."""
from __future__ import annotations

import copy
import unittest

import pandas as pd

import tests  # noqa: F401  (sets import paths)
from cqti.intelligence import plan_view, takeaways, trade_plan

CFG = {"main": 1, "decision": {"stop_atr": 2.5, "atr_bars": 14, "reward_risk": 1.5, "target_vol": 0.10, "risk_per_trade": 0.01}, "support": {"cost_multiplier": 2.0}}
NOW = pd.Timestamp("2026-12-23T22:00:00Z")


def view(sym="SPX", name="Index", call="WAIT", why="No model passed the tests at any horizon.", **dec) -> dict:
    return {"symbol": sym, "name": name, "meta": {"trade": "FUND", "class": "etf"}, "unit": "price", "spot": 100.0, "dec": 0, "trade_price": 50.0, "trade_vol": 0.20,
            "stop_pct": 0.05, "regime": {"trend": "Weak downtrend", "vol": "high"}, "forecast": {7: {"p_up": 0.55}},
            "bracket": {"long": {"target_first": 0.30, "stop_first": 0.40, "rest": 0.001}, "short": {"target_first": 0.25, "stop_first": 0.45, "rest": -0.001}},
            "plan": {"trigger": 110.0, "target": 118.0, "invalidation": 104.0, "channel": 55, "triggered": False},
            "decision": {"call": call, "why": why, "existing": "HOLD", "horizon": 7, "max_size": 0.0} | dec}


def fx(views, configured=False) -> dict:
    calls = {k: [v["name"] for v in views if v["decision"]["call"] == k] for k in ("BUY", "SELL", "WAIT", "NO TRADE")}
    return {"views": views, "cfg": CFG, "costs": {v["symbol"]: 0.001 for v in views}, "risk": {"configured": configured},
            "conclusion": {"tests": 4, "supported": 0, "calls": calls},
            "intel": {"calibration": {"ranges": [{}, {"0.8": {"mean": 0.79}}]}}}


class TestGates(unittest.TestCase):
    def test_no_model_stops_at_gate_two(self):
        g = trade_plan.gates(view(), False)
        self.assertEqual(g, [True, False, None, None, False, None])

    def test_too_little_data(self):
        g = trade_plan.gates(view(call="NO TRADE", why="There is too little data to test a model."), True)
        self.assertEqual(g[:2], [False, None])
        self.assertTrue(g[4])

    def test_costs_and_payoff_gates(self):
        self.assertEqual(trade_plan.gates(view(model="m", expected_net=-0.01), True)[:4], [True, True, False, None])
        self.assertEqual(trade_plan.gates(view(model="m", expected_net=0.02, bracket_payoff=-0.001), True)[:4], [True, True, True, False])

    def test_engine_veto_and_approval(self):
        veto = view(call="NO TRADE", why="The model case is positive, but the risk engine blocks it: no limits", model="m", expected_net=0.02, bracket_payoff=0.003)
        self.assertEqual(trade_plan.gates(veto, False), [True, True, True, True, False, False])
        buy = view(call="BUY", model="m", expected_net=0.02, bracket_payoff=0.003, max_size=0.2, stop=47.5, target=53.75)
        self.assertEqual(trade_plan.gates(buy, True), [True] * 6)

    def test_levels_size_and_payoff(self):
        c = trade_plan.side_case(view(), "long", CFG["decision"], 0.002)
        self.assertAlmostEqual(c["stop"], 47.5)
        self.assertAlmostEqual(c["target"], 53.75)
        self.assertAlmostEqual(c["size"], 0.2)                       # min(1, 0.10 / 0.20, 0.01 / 0.05)
        self.assertAlmostEqual(c["payoff"], 0.30 * 0.075 - 0.40 * 0.05 + 0.001 - 0.002)
        self.assertAlmostEqual(c["neither"], 0.30)
        s = trade_plan.side_case(view(), "short", CFG["decision"], 0.002)
        self.assertGreater(s["stop"], 50.0)
        self.assertLess(s["target"], 50.0)

    def test_plans_name_what_would_change(self):
        P = trade_plan.plans(fx([view()]))
        self.assertEqual(P[0]["blocker"], "A model passed out-of-sample tests")
        self.assertTrue(any("risk_limits.yaml" in f for f in P[0]["fix"]))
        self.assertAlmostEqual(P[0]["cost"], 0.002)


class TestPages(unittest.TestCase):
    def test_chapter_waits_and_warns_about_drift(self):
        v = view()
        v["bracket"]["long"] = {"target_first": 0.5, "stop_first": 0.2, "rest": 0.0}     # positive past payoff without a model
        html = plan_view.chapter(trade_plan.plans(fx([v, view("BTC", "Coin")])))
        for s in ("No market clears every gate", "Six gates for every market", "not a signal here", "risk_limits.yaml", "next open", "Breakout levels"):
            self.assertIn(s, html)

    def test_chapter_shows_a_passed_call(self):
        buy = view(call="BUY", model="m", expected_net=0.02, bracket_payoff=0.003, max_size=0.2, stop=47.5, target=53.75)
        html = plan_view.chapter(trade_plan.plans(fx([buy], configured=True)))
        self.assertIn("clear every gate: BUY Index", html)
        self.assertIn("Paper or simulation only", html)


class TestTakeaways(unittest.TestCase):
    def test_wait_conclusion_and_links(self):
        f = fx([view(), view("BTC", "Coin")])
        T = takeaways.build(f, {"tests": [{"grade": "Not supported"}]}, {"stance": ["Risk-off", -3], "signals": [1] * 5,
                                                                         "near": [{"name": "CPI", "importance": 3, "time": str(NOW + pd.Timedelta(days=2))}]}, NOW)
        self.assertTrue(T["conclusion"].startswith("Wait"))
        tags = [x["tag"] for x in T["items"]]
        for t in ("Evidence", "Ranges", "Regime", "Next 7 days", "Backdrop", "Risk engine"):
            self.assertIn(t, tags)
        self.assertIn("0 of 5", T["items"][0]["text"])
        self.assertIn("close to the 80% intended", next(x["text"] for x in T["items"] if x["tag"] == "Ranges"))
        html = plan_view.takeaways(T)
        self.assertIn('href="#validation"', html)

    def test_state_caveat_follows_the_width_test(self):
        f = fx([view()])
        f["intel"]["calibration"]["range_vol"] = {"high": {"0.8": {"mean": 0.87, "ci": [0.84, 0.90]}}, "low": {"0.8": {"mean": 0.79, "ci": [0.75, 0.83]}}}
        r = next(x for x in takeaways.build(f, None, None, NOW)["items"] if x["tag"] == "Ranges")
        self.assertIn("too wide in turbulent ones (87% held); that applies now to Index", r["text"])
        self.assertNotIn("too narrow", r["text"])

    def test_far_coverage_is_a_caution_and_missing_inputs_drop(self):
        f = fx([view()])
        f["intel"]["calibration"]["ranges"][1]["0.8"]["mean"] = 0.65
        T = takeaways.build(f, None, None, NOW)
        r = next(x for x in T["items"] if x["tag"] == "Ranges")
        self.assertEqual(r["tone"], "caution")
        self.assertNotIn("reliable", T["conclusion"])
        g = copy.deepcopy(f)
        del g["intel"]
        self.assertNotIn("Ranges", [x["tag"] for x in takeaways.build(g, None, None, NOW)["items"]])

    def test_tested_call_changes_the_conclusion(self):
        buy = view(call="BUY")
        T = takeaways.build(fx([buy, view("BTC", "Coin")], configured=True), None, None, NOW)
        self.assertIn("BUY Index", T["conclusion"])
        self.assertEqual(T["items"][0]["tone"], "good")


if __name__ == "__main__":
    unittest.main()
