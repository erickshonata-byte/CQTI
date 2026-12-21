"""Signal lab: hand-checked cases, look-ahead, and behaviour on SYNTHETIC random walks."""
import unittest

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT
from cqti.research import signal_lab as L

CFG = yaml.safe_load((REPO_ROOT / "config" / "insights.yaml").read_text(encoding="utf-8"))
OOS = pd.Timestamp("2021-01-01", tz="UTC")


def walk(seed, n=2600, vol=0.01, freq="B", start="2014-01-01"):
    """SYNTHETIC driftless random walk."""
    i = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.Series(100 * np.exp(np.random.default_rng(seed).normal(0, vol, n).cumsum()), index=i)


class States(unittest.TestCase):
    def test_trend_up_down(self):
        up = pd.Series(np.arange(1.0, 301), index=pd.date_range("2020", periods=300))
        self.assertEqual(L.trend_state(up, 50, 200).iloc[-1], 1)
        self.assertEqual(L.trend_state(up[::-1].set_axis(up.index), 50, 200).iloc[-1], -1)
        self.assertTrue(np.isnan(L.trend_state(up, 50, 200).iloc[198]))

    def test_breakout_enters_and_exits(self):
        c = pd.Series([10.0, 10.2] * 30 + [11.0] * 5 + [9.5])
        s = L.breakout_state(c, 55, 20)
        self.assertEqual(list(s.iloc[59:62]), [0, 1, 1])
        self.assertEqual(s.iloc[-1], -1)            # below both the 20-bar and 55-bar low

    def test_stretch_fades_then_leaves(self):
        z, ok = pd.Series([0, 2.1, 1.0, 0.4, -2.5]), pd.Series([True] * 5)
        self.assertEqual(list(L.stretch_state(z, ok, CFG["signals"]["stretch"])), [0, -1, -1, 0, 1])
        self.assertEqual(L.stretch_state(z, ~ok, CFG["signals"]["stretch"]).abs().sum(), 0)

    def test_relative_thirds(self):
        i = pd.date_range("2024-01-01", periods=5, freq="B", tz="UTC")
        sc = {f"A{k}": pd.Series(float(k), index=i) for k in range(9)}
        st = L.relative_states(sc, set(), CFG["signals"]["relative"])
        got = [st[f"A{k}"].iloc[-1] for k in range(9)]
        self.assertEqual(sorted(got), [-1] * (got.count(-1)) + [0] * got.count(0) + [1] * got.count(1))
        self.assertEqual((got[0], got[4], got[8]), (-1, 0, 1))
        few = L.relative_states({k: sc[k] for k in list(sc)[:4]}, set(), CFG["signals"]["relative"])
        self.assertTrue(few["A0"].isna().all())     # too few names: no signal

    def test_no_look_ahead(self):
        c = {"SPY": walk(1), **{f"E{k}": walk(k + 2) for k in range(5)}, "BTC-USD": walk(9, 3600, 0.03, "D")}
        a = L.all_states(c, {"BTC-USD"}, CFG)
        cut = pd.Timestamp("2022-06-01", tz="UTC")
        rng = np.random.default_rng(0)
        bent = {k: s.where(s.index < cut, s * np.exp(rng.normal(0, .1, len(s)))) for k, s in c.items()}
        b = L.all_states(bent, {"BTC-USD"}, CFG)
        for k in c:
            pd.testing.assert_frame_equal(a[k][a[k].index < cut], b[k][b[k].index < cut])

    def test_crypto_bar_of_same_date_is_not_used(self):
        i = pd.date_range("2024-01-01", periods=6, freq="B", tz="UTC")
        sc = {f"A{k}": pd.Series(float(k), index=i) for k in range(6)} | {"B": pd.Series(-1.0, index=i)}
        sc["B"].iloc[-1] = 99.0
        st = L.relative_states(sc, {"B"}, CFG["signals"]["relative"])
        self.assertEqual(st["B"].iloc[-1], -1)


class Tests(unittest.TestCase):
    def test_outcome_starts_at_next_open(self):
        o, c = pd.Series([1.0, 2, 3, 4]), pd.Series([1.5, 2.5, 3.5, 4.5])
        self.assertAlmostEqual(L.outcome(o, c, 2).iloc[0], 3.5 / 2 - 1)
        self.assertTrue(L.outcome(o, c, 2).iloc[-2:].isna().all())

    def test_split_drops_labels_that_cross(self):
        x = pd.Series(np.tile([0.0, 1.0], 1300), index=walk(1).index)
        y = pd.Series(np.random.default_rng(0).normal(size=2600), index=x.index)
        s = L.split(y, x, 21, OOS)
        pos = x.index.searchsorted(OOS)
        self.assertEqual((s["dev"]["n"], s["test"]["n"]), (pos - 21, 2600 - pos))

    def test_random_walk_gives_few_false_findings(self):
        """No edge exists, so about 10% of one-sided p-values fall below 0.10 (overlap adds some)."""
        p = []
        for k in range(60):
            c = walk(k, 1500, start="2021-01-01")
            p.append(L.slope_test(L.outcome(c, c, 21), L.trend_state(c, 50, 200), 21)["p"])
        self.assertLess(np.mean(np.array(p) < 0.10), 0.25)

    def test_grades(self):
        g = lambda sl, p, ep=20, s=1.0: {"dev": {"slope": sl}, "test": {"slope": sl, "p": p}, "episodes": ep,
                                        "sharpe2x": s, "hold_sharpe": 0.5}
        rows = [g(1, 1e-6), g(1, .09), g(-1, 1e-6), g(1, 1e-6, 3), g(1, 1e-6, s=.1), g(1, float("nan"))]
        L.grade(rows, CFG["test"])
        self.assertEqual([r["grade"] for r in rows],
                         ["Supported", "Weak", "No evidence", "Too few cases", "Weak", "No evidence"])


class Risk(unittest.TestCase):
    def test_recursion_by_hand(self):
        self.assertTrue(np.allclose(L._recursion(np.array([4.0, 1.0]), 0.1, 0.2, 0.5, 2.0), [2, 1.9, 1.25]))

    def test_garch_recovers_parameters(self):
        rng, n = np.random.default_rng(5), 12000      # SYNTHETIC GARCH(1,1)
        r, v = np.zeros(n), 1.0
        for t in range(n):
            r[t] = rng.normal() * np.sqrt(v)
            v = 0.05 + 0.08 * r[t] ** 2 + 0.87 * v
        _, a, b = L.garch_fit(r)
        self.assertAlmostEqual(a, 0.08, delta=0.02)
        self.assertAlmostEqual(b, 0.87, delta=0.04)

    def test_volatility_is_ex_ante(self):
        c = walk(3)
        d = c.copy()
        d.iloc[-1] *= 1.5
        a, b = (L.volatility_models(x, CFG, 252, OOS)["daily"] for x in (c, d))
        self.assertAlmostEqual(a.iloc[-2], b.iloc[-2])
        self.assertGreater(b.iloc[-1], a.iloc[-1])

    def test_kupiec(self):
        h = np.zeros(1000, int)
        h[::20] = 1
        self.assertGreater(L.coverage_tests(h, 0.05)["kupiec_p"], 0.99)
        h[:100] = 1
        t = L.coverage_tests(h, 0.05)
        self.assertLess(t["kupiec_p"], 0.001)
        self.assertLess(t["independence_p"], 0.001)

    def test_var_covers_on_synthetic(self):
        v = L.filtered_var(L.volatility_models(walk(4), CFG, 252, OOS), CFG, OOS)
        self.assertAlmostEqual(v["test"]["rate"], 0.05, delta=0.02)
        self.assertAlmostEqual(v["var"], 0.0164, delta=0.004)
        self.assertGreater(v["es"], v["var"])

    def test_regime_labels(self):
        c = pd.Series(100 * np.exp(0.002 * np.arange(400) + 0.005 * np.sin(np.arange(400))))
        self.assertEqual(L.rule_regime(c, CFG["regime"]).iloc[-1], "Bull")
        self.assertEqual(L.rule_regime(c[::-1].reset_index(drop=True), CFG["regime"]).iloc[-1], "Bear")


class AcceptableBreaches(unittest.TestCase):
    def test_range_agrees_with_the_test_itself(self):
        lo, hi = L.acceptable_breaches(1000, .05)
        p = lambda x: L.coverage_tests(np.r_[np.ones(x), np.zeros(1000 - x)], .05)["kupiec_p"]
        self.assertTrue(lo < 50 < hi)
        self.assertTrue(p(lo) >= .05 and p(hi) >= .05 and p(lo - 1) < .05 and p(hi + 1) < .05)


if __name__ == "__main__":
    unittest.main()
