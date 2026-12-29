"""Runs the Python printed in the skills against cases with known answers. All data here are SYNTHETIC."""
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".claude" / "skills"


def text(name):
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8").replace("\r\n", "\n")


def code(name, after="# "):
    """Names defined by the Python blocks of a skill, from the heading `after` on."""
    t = text(name)
    t = t[t.index("\n" + after):]
    ns = {"np": np, "pd": pd}
    for block in re.findall(r"(?ms)^```python\n(.*?)^```", t):
        exec(compile(block, name, "exec"), ns)
    return ns


class Microstructure(unittest.TestCase):
    ns = code("market-microstructure")

    def test_spread_parts_add_up(self):
        d = self.ns["spread_split"]([101, 99], [1, -1], [100, 100], [100.4, 100.1])
        np.testing.assert_allclose(d.effective, d.realized + d.impact)
        np.testing.assert_allclose(d.effective, [2, 2])

    def test_long_inventory_lowers_both_quotes(self):
        b0, a0 = self.ns["quotes"](100, 0, 0.1, 2, 1, 1.5)
        b1, a1 = self.ns["quotes"](100, 5, 0.1, 2, 1, 1.5)
        self.assertAlmostEqual(b0 + a0, 200)
        self.assertTrue(b1 < b0 and a1 < a0)
        self.assertAlmostEqual(a0 - b0, 0.1 * 4 + 20 * np.log(1 + 0.1 / 1.5))

    def test_order_flow(self):
        f = self.ns["order_flow_imbalance"]
        self.assertEqual(f([10, 10], [5, 8], [11, 11], [5, 5])[1], 3)       # bid size grew
        self.assertEqual(f([10, 10], [5, 5], [11, 11], [5, 9])[1], -4)      # ask size grew
        self.assertEqual(f([10, 10.5], [5, 7], [11, 11], [5, 5])[1], 7)     # better bid
        self.assertGreater(self.ns["microprice"](10, 9, 11, 1), 10.5)
        self.assertEqual(list(self.ns["taker_imbalance"]([10, 0, 5], [10, 10, 10])), [1, -1, 0])

    def test_reversal_is_neutral_and_can_stay_out(self):
        r = pd.DataFrame([[0.03, -0.01, -0.02], [0.001, 0.0, -0.001]])
        w = self.ns["reversal_weights"](r, 0.005)
        self.assertAlmostEqual(w.iloc[0].sum(), 0)
        self.assertAlmostEqual(w.iloc[0].abs().sum(), 1)
        self.assertTrue(w.iloc[0, 0] < 0 < w.iloc[0, 2])
        self.assertEqual(w.iloc[1].abs().sum(), 0)


class Execution(unittest.TestCase):
    ns = code("execution-algorithms")

    def test_schedules_finish(self):
        past = pd.DataFrame([[1, 2, 1], [2, 4, 2]])
        np.testing.assert_allclose(self.ns["vwap_schedule"](100, past), [25, 50, 25])
        ac = self.ns["almgren_chriss"]
        np.testing.assert_allclose(ac(100, 5, 1, 1, 0), [20] * 5)
        x = ac(100, 5, 1.0, 1.0, 0.2)
        self.assertAlmostEqual(x.sum(), 100)
        self.assertTrue((np.diff(x) < 0).all())
        np.testing.assert_allclose(self.ns["pov"](100, [500, 500, 500], 0.1), [50, 50, 0])
        self.assertEqual(self.ns["pov"](100, [100, 100], 0.1).sum(), 20)

    def test_shortfall_by_hand(self):
        s = self.ns["shortfall"](1, 100, 10.0, 10.1, [(50, 10.2), (30, 10.3)], 10.5, 2.0)
        self.assertAlmostEqual(s["total"], (50 * 10.2 + 30 * 10.3 - 80 * 10) + 20 * 0.5 + 2)
        self.assertAlmostEqual(self.ns["shortfall"](-1, 10, 10, 10, [(10, 9)], 9)["total"], 10)

    def test_capacity(self):
        q = self.ns["capacity"](0.003, 0.001, 0.1, 0.02, 1e6)
        self.assertAlmostEqual(0.001 + 0.1 * 0.02 * np.sqrt(q / 1e6), 0.003)
        self.assertEqual(self.ns["capacity"](0.001, 0.002, 0.1, 0.02, 1e6), 0)


class MachineLearning(unittest.TestCase):
    ns = code("machine-learning-alpha")

    def data(self, beta, h=5, n=1200):
        rng = np.random.default_rng(1)
        x = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
        r = pd.Series(rng.normal(size=n))
        r.iloc[1:] += beta * x["a"].to_numpy()[:-1]
        return x, r.rolling(h).sum().shift(-h)

    def test_finds_a_real_link_and_not_a_missing_one(self):
        f, r2 = self.ns["walk_forward_ml"], self.ns["oos_r2"]
        self.assertGreater(r2(f(*self.data(1.5), 5, 400, 50)), 0.1)
        self.assertLess(r2(f(*self.data(0.0), 5, 400, 50)), 0.02)

    def test_future_labels_cannot_change_past_forecasts(self):
        x, y = self.data(1.0)
        a = self.ns["walk_forward_ml"](x, y, 5, 400, 50)
        z = y.copy()
        z.iloc[596:] = 99.0                                                # labels that need rows after 600
        b = self.ns["walk_forward_ml"](x, z, 5, 400, 50)
        np.testing.assert_array_equal(a.pred.loc[:649], b.pred.loc[:649])
        self.assertFalse(np.allclose(a.pred.loc[650:699], b.pred.loc[650:699]))

    def test_shuffling_points_to_the_used_feature(self):
        x, y = self.data(1.5, h=1)
        m = self.ns["ridge_model"]().fit(x.to_numpy()[:800], y[:800])
        d = self.ns["permutation_drop"](m, x[800:1199], y[800:1199])
        self.assertEqual(d.index[0], "a")
        self.assertLess(abs(d["b"]), 0.1 * d["a"])


class Events(unittest.TestCase):
    ns = code("event-driven")

    def test_news_after_the_close_waits(self):
        closes = pd.to_datetime(["2030-01-02 21:00", "2030-01-03 21:00"], utc=True)
        news = pd.to_datetime(["2030-01-02 13:30", "2030-01-02 21:05", "2030-01-04 01:00"], utc=True)
        self.assertEqual(list(self.ns["first_tradable"](news, closes)), [0, 1, -1])

    def test_recovers_a_planted_effect(self):
        rng = np.random.default_rng(2)
        m = rng.normal(0, 0.01, 400)
        r = 0.0002 + 1.3 * m + rng.normal(0, 0.001, 400)
        r[300] += 0.05
        out = self.ns["abnormal"](r, m, 300)
        self.assertAlmostEqual(out.ar[0], 0.05, delta=0.004)
        self.assertLess(out.ar.drop(0).abs().max(), 0.005)
        self.assertIsNone(self.ns["abnormal"](r, m, 50))

    def test_same_day_events_count_once(self):
        t = self.ns["event_test"](np.arange(24.0), np.repeat(np.arange(12), 2))
        self.assertEqual(t["dates"], 12)
        self.assertTrue(np.isnan(self.ns["event_test"]([1, 2], [1, 2])["t"]))
        self.assertAlmostEqual(self.ns["deal_chance"](95, 100, 80), 0.75)


class Carry(unittest.TestCase):
    ns = code("carry-strategies")

    def test_signs_and_sizes(self):
        n = self.ns
        self.assertGreater(n["futures_carry"](100, 98, 30), 0)
        self.assertLess(n["futures_carry"](98, 100, 30), 0)
        spot, home, foreign = 100.0, 0.01, 0.05
        fwd = spot * (1 + home * 90 / 365) / (1 + foreign * 90 / 365)
        self.assertAlmostEqual(n["fx_carry"](spot, fwd, 90), foreign - home, delta=0.001)
        self.assertAlmostEqual(n["bond_carry"](0.05, 0.049, 0.045, 8, 0.25), 0.005 + 0.032)
        s = n["split_return"](pd.Series([0.01, -0.03]), pd.Series([0.005, 0.005]))
        self.assertAlmostEqual(s["carry"] + s["price"], s["total"])

    def test_liquidation(self):
        x = self.ns["liquidation_move"](50, 100, 0.05)
        self.assertAlmostEqual(50 - 100 * x, 0.05 * 100 * (1 + x))


class Options(unittest.TestCase):
    ns = code("options-volatility-strategies")

    def test_parity_and_payoffs(self):
        c, dc = self.ns["bs"]("call", 100, 95, 0.5, 0.3, 0.04)
        p, dp = self.ns["bs"]("put", 100, 95, 0.5, 0.3, 0.04)
        self.assertAlmostEqual(c - p, 100 - 95 * np.exp(-0.02))
        self.assertAlmostEqual(dc - dp, 1)
        S = np.array([50.0, 100.0, 150.0])
        covered = self.ns["profit_at_expiry"](S, [(1, "stock", 0, 100), (-1, "call", 110, 4)])
        np.testing.assert_allclose(covered, [-46, 4, 14])
        straddle = [(1, "call", 100, 5), (1, "put", 100, 4)]
        np.testing.assert_allclose(self.ns["break_evens"](straddle, 50, 150), [91, 109], atol=1e-3)

    def test_hedged_seller_earns_the_volatility_gap(self):
        def mean_profit(real, n=250, paths=2000):
            z = np.random.default_rng(3).normal(size=(paths, n))
            steps = real * np.sqrt(0.25 / n) * z - real ** 2 * 0.25 / n / 2
            S = 100 * np.exp(np.concatenate([np.zeros((paths, 1)), steps.cumsum(axis=1)], axis=1))
            return self.ns["hedged_short"](S.T, 100, 0.25, 0.3).mean()
        fair = self.ns["bs"]
        gap = fair("call", 100, 100, 0.25, 0.3)[0] - fair("call", 100, 100, 0.25, 0.2)[0]
        self.assertAlmostEqual(mean_profit(0.3), 0, delta=0.05)
        self.assertAlmostEqual(mean_profit(0.2), gap, delta=0.05)


class Upgrades(unittest.TestCase):
    def test_economics(self):
        n = code("economics", "## 18.")
        self.assertAlmostEqual(n["annualized"](0.01), 0.04060401)
        c = n["contributions"]({"C": 70, "I": 20, "G": 20, "X": 10, "M": -20}, {"C": 72, "I": 20, "G": 20, "X": 10, "M": -21})
        self.assertAlmostEqual(sum(c.values()), 1.0)
        u = pd.Series([4.0] * 15 + [4.3, 4.6, 4.9])
        g = n["sahm_gap"](u)
        self.assertAlmostEqual(g.iloc[14], 0)
        self.assertAlmostEqual(g.iloc[-1], 0.6)
        self.assertEqual([n["shock_type"](*x) for x in ((1, 1), (-1, -1), (-1, 1), (1, -1), (0.1, 2))],
                         ["demand up", "demand down", "supply down", "supply up", "unclear"])

    def test_breakout_has_no_look_ahead(self):
        n = code("momentum-strategies", "## 11.")
        c = pd.Series(100 + np.random.default_rng(4).normal(size=400).cumsum())
        h, low = c + 0.5, c - 0.5
        a = n["breakout_position"](h, low, c)
        self.assertTrue({0.0, 1.0} == set(a))
        k = 300
        b = n["breakout_position"](h.where(h.index <= k, 500), low.where(low.index <= k, 400), c.where(c.index <= k, 450))
        pd.testing.assert_series_equal(a[:k + 1], b[:k + 1])
        up = pd.Series(np.r_[np.full(60, 100.0), 105, 106, 107, 108, 109, 110, 111])
        self.assertEqual(n["false_breakout_rate"](up, up), (0.0, 1))
        down = pd.Series(np.r_[np.full(60, 100.0), 105, 99, 99, 99, 99, 99, 99])
        self.assertEqual(n["false_breakout_rate"](down, down), (1.0, 1))

    def test_independent_bets(self):
        n = code("statistical-arbitrage", "## 12.")
        rng = np.random.default_rng(5)
        x = rng.normal(size=(5000, 1))
        self.assertAlmostEqual(n["independent_bets"](rng.normal(size=(5000, 6))), 6, delta=0.1)
        self.assertAlmostEqual(n["independent_bets"](x + 1e-3 * rng.normal(size=(5000, 6))), 1, delta=0.01)
        self.assertEqual(n["trades_needed"](0.1, 1.0), 900)

    def test_cross_section(self):
        n = code("factor-investing", "## 12.")
        rng = np.random.default_rng(6)
        s = pd.DataFrame(rng.normal(size=(5, 40)))
        np.testing.assert_allclose(n["rank_ic"](s, s * 2), 1)
        np.testing.assert_allclose(n["rank_ic"](s, -s), -1)
        self.assertEqual(len(n["rank_ic"](s.iloc[:, :10], s.iloc[:, :10])), 0)
        e = pd.DataFrame(rng.normal(size=(40, 2)))
        z = n["neutralize"](s.iloc[0] + 3 * e[0], e)
        np.testing.assert_allclose(e.T.to_numpy() @ z.to_numpy(), 0, atol=1e-10)

    def test_risk_shares_and_regimes(self):
        r = code("portfolio-optimization", "## 14.")["risk_shares"]([0.6, 0.4], [[0.04, 0], [0, 0.0025]])
        np.testing.assert_allclose(r, [0.0144 / 0.0148, 0.0004 / 0.0148])
        n = code("market-regime-analysis", "## 11.")
        lab = n["confirmed"](pd.Series(list("aaabaabbbb")), 3)
        self.assertEqual("".join(lab.dropna()), "aaaaaabb")
        ret = pd.Series([0.01, -0.02, 0.03])
        d = n["against_same_size"](ret, pd.Series([1.0, 0.0, 1.0]), 0.001)
        np.testing.assert_allclose(d["rule"], [0, -0.021, -0.001])


class Files(unittest.TestCase):
    def test_every_skill_is_named_and_described(self):
        for p in SKILLS.glob("*/SKILL.md"):
            head = text(p.parent.name).split("\n---\n")[0]
            self.assertIn(f"name: {p.parent.name}\n", head)
            self.assertLessEqual(len(re.search(r"(?m)^description: (.*)$", head)[1]), 1024, p.parent.name)

    def test_named_files_and_skills_exist(self):
        have = {p.parent.name for p in SKILLS.glob("*/SKILL.md")}
        new = {"market-microstructure", "execution-algorithms", "machine-learning-alpha", "event-driven", "carry-strategies", "options-volatility-strategies"}
        self.assertLessEqual(new, have)
        top = "backtesting|config|docs|execution|models|portfolio|python|research|risk|strategies"
        for s in new | {"economics", "momentum-strategies", "mean-reversion", "statistical-arbitrage", "factor-investing", "portfolio-optimization", "market-regime-analysis"}:
            t = text(s)
            for f in re.findall(rf"`((?:{top})/[\w/.\-]+)`", t):
                if f not in ("config/risk_limits.yaml", "strategies/momentum") and s in new or "RESULTS" in f or f.endswith(".py"):
                    self.assertTrue((ROOT / f).exists(), f"{s}: {f}")
        for s in new:
            for k in re.findall(r"`([a-z]+(?:-[a-z]+)+)`", text(s)):
                self.assertIn(k, have, s)


if __name__ == "__main__":
    unittest.main()
