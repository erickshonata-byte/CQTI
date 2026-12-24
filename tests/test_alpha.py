"""Volatility regression, price line and alpha: known answers, no look-ahead, honest wording. All data are SYNTHETIC."""
import math
import unittest

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT
from cqti.intelligence import alpha_build as ab
from cqti.intelligence import alpha_view as av
from cqti.intelligence import takeaways as tk
from models import alpha as al

C = yaml.safe_load((REPO_ROOT / "config" / "alpha.yaml").read_text(encoding="utf-8"))


def made(n=2600, seed=1, clustered=True):
    """SYNTHETIC daily bars. With `clustered`, the log of volatility follows a slow autoregression."""
    g = np.random.default_rng(seed)
    lv = np.zeros(n)
    if clustered:
        for t in range(1, n):
            lv[t] = .98 * lv[t - 1] + .12 * g.normal()
    s = .01 * np.exp(lv)
    path = s[:, None] / math.sqrt(40) * g.normal(size=(n, 40))
    close = 100 * np.exp(np.cumsum(path.sum(1)))
    inside = np.concatenate([[100], close[:-1]])[:, None] * np.exp(np.cumsum(path, axis=1))
    o = np.concatenate([[100], close[:-1]])
    return pd.DataFrame({"open": o, "high": np.maximum(inside.max(1), o), "low": np.minimum(inside.min(1), o), "close": close, "adj_close": close}, index=pd.bdate_range("2012-01-02", periods=n))


def run(b, h=5):
    X, y, R = al.vol_frame(b, h, [1, 5, 22], 252, None, .94)
    return al.walk(X, y, h, 1000, 21, .8), R


class Volatility(unittest.TestCase):
    def test_finds_clustering_and_nothing_in_constant_volatility(self):
        good, flat = (al.judge_vol(*run(made(clustered=c)), 5) for c in (True, False))
        self.assertGreater(good["r2"], .3)
        self.assertTrue(.7 < good["held"] < .9)
        self.assertLess(flat["r2"], .05)

    def test_level_is_right(self):
        g, n, k = np.random.default_rng(7), 1500, 4000                      # few steps a day would miss part of the true range
        path = np.cumsum(.01 / math.sqrt(k) * g.normal(size=(n, k)), axis=1)
        c = np.exp(np.cumsum(path[:, -1]))
        o = np.concatenate([[1], c[:-1]])
        b = pd.DataFrame({"open": o, "high": o * np.exp(np.maximum(path.max(1), 0)), "low": o * np.exp(np.minimum(path.min(1), 0)), "close": c})
        self.assertAlmostEqual(math.sqrt(al.day_variance(b).mean()), .01, delta=.0003)

    def test_later_data_do_not_change_earlier_forecasts(self):
        b = made()
        z = b.copy()
        z.iloc[2000:] = z.iloc[2000:].to_numpy() * np.linspace(1, 3, 600)[:, None]
        a, c = run(b)[0], run(z)[0]
        t = b.index[1999]
        pd.testing.assert_frame_equal(a.loc[:t, ["f", "lo", "hi", "mean"]], c.loc[:t, ["f", "lo", "hi", "mean"]])
        self.assertFalse(np.allclose(a["f"].iloc[-1], c["f"].iloc[-1]))

    def test_outcomes_must_be_finished_before_a_fit(self):
        b = made()
        X, y, _ = al.vol_frame(b, 21, [1, 5, 22], 252, None, .94)
        y2 = y.copy()
        y2.iloc[len(X) - 21 - 21:] = 50.0
        a, c = (al.walk(X, k, 21, 1000, 21, .8) for k in (y, y2))
        n = (~X.isna().any(axis=1)).sum()
        s = 1021 + 21 * ((n - 1022) // 21)      # row of the last fit
        self.assertEqual(a["f"].iloc[s - 1021 - 1], c["f"].iloc[s - 1021 - 1])


class Line(unittest.TestCase):
    def test_fit(self):
        a, b, q = al.fit_line(np.exp(2 + .001 * np.arange(500)))
        self.assertAlmostEqual(a, 2)
        self.assertAlmostEqual(b, .001)
        self.assertAlmostEqual(q, 1)

    def test_a_random_walk_fits_well_and_forecasts_badly(self):
        r = al.line_test(made(6000, 3, False)["close"], 756, 21)
        self.assertGreater(r["fit"], .3)
        self.assertLess(r["r2"], 0)


class Alpha(unittest.TestCase):
    def setUp(self):
        g, i = np.random.default_rng(5), pd.date_range("2010-01-03", periods=800, freq="W-SUN")
        self.B = pd.DataFrame({"SPY": g.normal(.002, .02, 800), "IEF": g.normal(0, .008, 800)}, index=i)
        self.e = pd.Series(g.normal(0, .005, 800), index=i)

    def test_recovers_alpha_and_beta(self):
        r = al.alpha(.1 / 52 + 1.5 * self.B["SPY"] - .5 * self.B["IEF"] + self.e, self.B)
        self.assertTrue(r["low"] < .1 < r["high"])
        self.assertAlmostEqual(r["beta"]["SPY"], 1.5, delta=.05)
        self.assertLess(r["p"], .001)

    def test_market_exposure_alone_is_not_alpha(self):
        r = al.alpha(2 * self.B["SPY"] + self.e - self.e.mean(), self.B)
        self.assertGreater(r["year"], .1)
        self.assertGreater(r["p"], .01)

    def test_lasting(self):
        g = np.random.default_rng(2)
        skill = np.linspace(-.004, .004, 10)
        m = self.B["SPY"]
        same = pd.DataFrame(g.normal(0, .01, (800, 10)) + skill + m.to_numpy()[:, None], index=m.index)
        luck = pd.DataFrame(g.normal(0, .01, (800, 10)) + m.to_numpy()[:, None], index=m.index)
        self.assertLess(al.lasting(same, m, 52, 13)["p"], .001)
        self.assertLess(abs(al.lasting(luck, m, 52, 13)["ic"]), .12)


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ["SPY", "QQQ", "IEF", "GLD", "USO", "TLT", "BTC-USD", "ETH-USD", "^GSPC", "^VIX", "^IRX", "XLK", "XLP", "XLE", "XLF", "XLV", "XLI", "XLU"]
        P = []
        for k, s in enumerate(names):
            b = made(seed=20 + k)
            if s in ("^VIX", "^IRX"):
                b = b * 0 + (18.0 if s == "^VIX" else 2.0) + np.sin(np.arange(len(b)))[:, None] * .1
            P.append(b.assign(symbol=s).rename_axis("ts").reset_index())
        cls.long = pd.concat(P)
        cls.long["ts"] = cls.long["ts"].dt.tz_localize("UTC")
        i = pd.bdate_range("2012-01-02", periods=2600)
        nav = pd.DataFrame({"Momentum": (1 + pd.Series(np.random.default_rng(1).normal(0, .005, 2600), index=i)).cumprod()})
        wk = pd.date_range("2012-01-08", periods=500, freq="W-SUN")
        curve = pd.Series(np.cumsum(np.random.default_rng(2).normal(.004, .01, 500)), index=wk.strftime("%Y-%m-%d")).to_dict()
        cls.S = {"tests": [{"name": "Coin momentum", "curve": curve, "grade": "Not supported"}]}
        cls.Z = ab.build(cls.long, {"rows": [{"name": "Momentum", "grade": "Not supported"}], "nav": nav}, cls.S, C)

    def test_everything_runs(self):
        self.assertEqual(self.Z["errors"], {})
        got = {r["name"]: r for r in self.Z["alpha"]["rows"]}
        self.assertTrue(got["Coin momentum"]["found"])
        self.assertFalse(got["Momentum"]["found"])

    def test_pages_and_wording(self):
        ch = {}
        a, v = av.alpha(self.Z, ch), av.regression(self.Z, ch)
        self.assertEqual({"reg_vol", "reg_line", "alpha_coin", "alpha_fund"}, set(ch))
        for x in (a, v):
            self.assertNotIn(">nan", x.lower())
        self.assertIn("None of them also passed its own main test", a)
        self.assertIn("no reason to trade", tk.alpha({"alpha": self.Z})["text"])
        self.assertIn("direction cannot", tk.regression({"alpha": self.Z})["text"])

    def test_missing_parts_are_named(self):
        Z = ab.build(self.long[self.long["symbol"] != "SPY"], None, None, C)
        self.assertIn("alpha", Z["errors"])
        self.assertIn("is missing today", av.alpha(Z, {}))
        self.assertIsNone(tk.alpha({"alpha": Z}))
        self.assertIsNone(tk.regression({}))

    def test_snapshot_is_plain_data(self):
        import json
        from cqti.intelligence import dashboard
        json.dumps(dashboard.clean(ab.snapshot(self.Z)), allow_nan=False)

    def test_guide_shows_only_known_numbers(self):
        self.assertEqual(av.guide({}), "")
        x = av.guide({"cpi_yoy": 3.7, "cpi_yoy_prev": 4.1})
        self.assertIn("3.7%", x)
        self.assertNotIn("VIX</b>", x)


if __name__ == "__main__":
    unittest.main()
