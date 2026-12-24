"""Risk premia study: known answers, no look-ahead, dead coins, costs, NO TRADE. All data SYNTHETIC."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT
from cqti.data import premia_data as px
from cqti.intelligence import market_report as mk
from cqti.intelligence import premia_live as pl
from cqti.intelligence import premia_study as ps
from cqti.intelligence import premia_view as pv
from cqti.intelligence import trade_plan as tp
from models import macro_stress as ms
from models import premia as pm

P = yaml.safe_load((REPO_ROOT / "config" / "premia.yaml").read_text(encoding="utf-8"))
C = P["coins"] | {"universe": 24, "min_names": 16, "min_history": 40, "volume_days": 10, "start": "2024-01-01"}


def market(n=260, k=30, seed=3):
    """SYNTHETIC coins: random walks, volume falling with the column number."""
    g, i = np.random.default_rng(seed), pd.date_range("2024-01-01", periods=n)
    names = [f"C{j:02d}" for j in range(k)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(g.normal(0, .03, (n, k)), 0)), index=i, columns=names)
    volume = pd.DataFrame(np.tile(1e9 / (1 + np.arange(k)), (n, 1)), index=i, columns=names)
    return close, volume, pd.DataFrame(g.normal(0, 3e-4, (n, k)), index=i, columns=names)


class Costs(unittest.TestCase):
    def test_grows_with_size_and_volatility(self):
        self.assertAlmostEqual(pm.trade_cost(1e6, 1e8, .05, 10, .1), 1e6 * (.001 + .1 * .05 * .1))
        small, big = (pm.trade_cost(x, 1e8, .05, 10, .1) / x for x in (1e4, 1e7))
        self.assertGreater(big, small)

    def test_unknown_volume_is_the_worst_case(self):
        self.assertAlmostEqual(pm.trade_cost(100, float("nan"), .02, 0, .1), 100 * .1 * .02)

    def test_thin_day_costs_more(self):
        thin = P["costs"]["thin_day"]
        self.assertAlmostEqual(pm.trade_cost(1e6, 1e8, .05, 10, .1, thin), 1e6 * (.002 + .1 * .05 * math.sqrt(.02)))


class Carry(unittest.TestCase):
    def test_flat_prices_earn_funding_less_bill_and_costs(self):
        i = pd.date_range("2024-01-01", periods=101)
        one = pd.Series(100., index=i)
        d = pm.funding_carry(one, one, one * 0 + 3e-4, one * 0 + 1e-4, 0, .5, 10, 10, 2)
        self.assertAlmostEqual(d["net"].sum(), 99 * (.5 * 3e-4 - 1e-4) - .5 * 20 / 1e4)
        self.assertEqual(d["on"].iloc[:2].sum(), 0)

    def test_a_common_price_move_cancels(self):
        i = pd.date_range("2024-01-01", periods=60)
        p = pd.Series(np.linspace(100, 300, 60), index=i)
        d = pm.funding_carry(p, 2 * p, p * 0, p * 0, 0, 1, 0, 0, 2)
        self.assertAlmostEqual(d["net"].abs().max(), 0)

    def test_filter_stays_out_when_funding_is_poor(self):
        i = pd.date_range("2024-01-01", periods=60)
        one = pd.Series(100., index=i)
        self.assertEqual(pm.funding_carry(one, one, one * 0 - 1e-4, one * 0 + 1e-4, 7, 1, 10, 10, 2)["net"].abs().sum(), 0)


class Variance(unittest.TestCase):
    def test_recovers_the_later_volatility(self):
        r = .01 * np.where(np.arange(400) % 2, 1, -1)
        c = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2020-01-01", periods=400))
        v = pm.variance_sales(c * 0 + 20, c, 21, 0, 1.0, 252)
        later = 100 * .01 * math.sqrt(252)
        self.assertAlmostEqual(v["later"].iloc[0], later)
        self.assertAlmostEqual(v["net"].iloc[0], (19 ** 2 - later ** 2) / 38)
        self.assertTrue((v.index[1:] >= v["end"].iloc[:-1]).all())


class Coins(unittest.TestCase):
    def test_future_data_do_not_change_past_baskets(self):
        c, v, f = market()
        cut = 150
        c2, v2, f2 = c.copy(), v.copy(), f.copy()
        for x in (c2, v2, f2):
            x.iloc[cut + 1:] *= np.linspace(.1, 9, x.shape[1])
        for kind in ("momentum", "carry", "both"):
            a, b = (pm.coin_targets(*z, kind, 28, 7, C) for z in ((c, v, f), (c2, v2, f2)))
            for t in a:
                if t <= cut:
                    np.testing.assert_array_equal(a[t], b[t])

    def test_basket_is_balanced_and_long_the_best(self):
        w = pm.basket(np.arange(30.), np.arange(30), 8, 16)
        self.assertAlmostEqual(w.sum(), 0)
        self.assertAlmostEqual(np.abs(w).sum(), 1)
        self.assertTrue((w[-8:] > 0).all() and (w[:8] < 0).all())

    def test_too_few_coins_means_no_trade(self):
        self.assertEqual(np.abs(pm.basket(np.arange(30.), np.arange(15), 8, 16)).sum(), 0)

    def test_universe_is_the_most_traded_and_needs_history(self):
        c, v, _ = market()
        c.iloc[:200, 0] = np.nan
        self.assertEqual(set(pm.eligible(c, v, 210, C)), set(range(1, 25)))

    def test_dead_coin_is_closed_at_a_loss_on_both_sides(self):
        i = pd.date_range("2024-01-01", periods=6)
        c = pd.DataFrame({"A": [1., 1, 1, np.nan, np.nan, np.nan], "B": [1.] * 6}, index=i)
        v, f = c * 0 + 1e9, c * 0
        for side in (.5, -.5):
            d = pm.simulate(c, v, f, {0: np.array([side, 0.])}, 100., 0, 0, .2)
            self.assertAlmostEqual(d["net"].sum(), -.1)
            self.assertEqual(d["dead"].sum(), 1)
            self.assertAlmostEqual(d["exposure"].iloc[-1], 0)

    def test_trades_the_day_after_the_decision(self):
        i = pd.date_range("2024-01-01", periods=4)
        c = pd.DataFrame({"A": [1., 2, 2, 4]}, index=i)
        d = pm.simulate(c, c * 0 + 1e9, c * 0, {0: np.array([1.])}, 100., 0, 0, .2)
        self.assertAlmostEqual(d["net"].sum(), 1.0)          # misses day 1, earns day 3

    def test_shorts_receive_positive_funding(self):
        i = pd.date_range("2024-01-01", periods=4)
        c = pd.DataFrame({"A": [1.] * 4}, index=i)
        d = pm.simulate(c, c * 0 + 1e9, c * 0 + .01, {0: np.array([-1.])}, 100., 0, 0, .2)
        self.assertAlmostEqual(d["net"].sum(), .02)

    def test_random_prices_earn_nothing_and_costs_hurt(self):
        c, v, f = market(700, 30, 11)
        w = pm.coin_targets(c, v, f, "momentum", 28, 7, C)
        a, b = (pm.simulate(c, v, f, w, 1e6, 12, .1, .2, m)["net"] for m in (1, 2))
        self.assertLess(abs(pm.one_sided(a)[0]), 3)
        self.assertLess(b.sum(), a.sum())


class Judge(unittest.TestCase):
    def cases(self, mean):
        g, i = np.random.default_rng(5), pd.date_range("2020-01-01", periods=1500)
        mk_ = lambda: {"net": (r := pd.Series(g.normal(mean, .01, 1500), index=i)), "net2": r - 1e-5}  # noqa: E731
        return [{"name": str(k), "runs": {a: mk_() for a in (1, 2)}, "ppy": 365, "block": 21} for k in range(3)]

    def test_noise_fails_and_a_strong_premium_passes(self):
        B = {"n": 500, "seed": 1}
        self.assertTrue(all(t["grade"] == "Not supported" for t in pm.judge(self.cases(0), P["pass"], B)))
        self.assertTrue(all(t["grade"] == "Supported" for t in pm.judge(self.cases(.002), P["pass"], B)))

    def test_a_short_sample_never_passes(self):
        t = self.cases(.002)
        t[0]["min_n"] = 5000
        self.assertEqual(pm.judge(t, P["pass"], {"n": 500, "seed": 1})[0]["grade"], "Too little data")


class Data(unittest.TestCase):
    def test_contract_names(self):
        self.assertEqual([px.base(s) for s in ("1000PEPEUSDT", "BTCUSDT", "1INCHUSDT", "1MBABYDOGEUSDT")], ["PEPE", "BTC", "1INCH", "BABYDOGE"])

    def test_a_settled_coin_ends_on_its_last_traded_day(self):
        i = pd.date_range("2024-01-01", periods=5)
        d = pd.DataFrame({"close": [1., 2, 3, 3, 3], "volume": [9., 9, 9, 0, 0]}, index=i)
        c, _ = px.panel({"DEAD": d, "LIVE": d.assign(volume=9.)}, i[-1] + pd.Timedelta(days=1))
        self.assertEqual(c["DEAD"].last_valid_index(), i[2])
        self.assertEqual(c["LIVE"].last_valid_index(), i[4])

    def test_a_forgotten_contract_is_read_from_the_archive(self):
        import io
        import urllib.error
        import zipfile

        class Fake(px.Source):
            def get(self, url, pace):
                if "fapi" in url:
                    raise urllib.error.HTTPError(url, 400, "Bad Request", {}, None)
                if "prefix=" in url:
                    return b"<Key>data/a-2021-01.zip</Key><Key>data/a-2021-01.zip.CHECKSUM</Key>"
                b = io.BytesIO()
                with zipfile.ZipFile(b, "w") as z:
                    z.writestr("a.csv", self.csv)
                return b.getvalue()
        with tempfile.TemporaryDirectory() as t:
            s, end = Fake(Path(t)), pd.Timestamp("2021-01-02")
            s.csv = "open_time,o,h,l,close,v,ct,qv\n1609459200000,1,1,1,7,1,1,99\n1609545600000,1,1,1,8,1,1,99\n"
            self.assertEqual(px.bars(s, "OLDUSDT", "2020-01-01", end).values.tolist(), [[7.0, 99.0]])
            s.csv = "calc_time,hours,rate\n1609459200000,8,0.001\n1609488000000,8,0.002\n"
            self.assertAlmostEqual(px.funding(s, "OLDUSDT", "2020-01-01", end)["rate"].iloc[0], .003)

    def test_stored_tables_are_not_downloaded_again(self):
        with tempfile.TemporaryDirectory() as t:
            s, n = px.Source(Path(t)), []
            make = lambda: (n.append(1), (pd.DataFrame({"x": [1.]}), "u"))[1]  # noqa: E731
            s.table("a/b", make), s.table("a/b", make)
            self.assertEqual(len(n), 1)


class MissingYield(unittest.TestCase):
    """2026-12-24: FRED did not answer, and one missing series removed the regime, simulation and stress chapters."""
    i = pd.bdate_range("2023-01-02", periods=600)

    def test_yahoo_replaces_fred_and_the_treasury_wins_where_it_exists(self):
        yahoo = pd.Series(4.0, index=self.i.tz_localize("UTC"))
        curve = pd.Series(4.5, index=self.i[-100:])
        y = mk.ten_year(None, curve, yahoo)
        self.assertEqual((len(y), y.iloc[0], y.iloc[-1], str(y.index.tz)), (600, 4.0, 4.5, "UTC"))
        self.assertIsNone(mk.ten_year(None, curve, None))
        self.assertEqual(len(mk.ten_year(curve.iloc[:50], curve, None)), 100)

    def test_fred_is_not_told_that_we_are_a_browser(self):
        from cqti.intelligence import official
        self.assertNotIn("User-Agent", official.headers("fred.stlouisfed.org"))
        self.assertIn("User-Agent", official.headers("query1.finance.yahoo.com"))

    def test_a_missing_driver_stays_empty(self):
        c = pd.DataFrame(100 * np.exp(np.random.default_rng(1).normal(0, .01, (600, 4)).cumsum(0)), index=self.i, columns=["^GSPC", "USO", "UUP", "BTC-USD"])
        d = ms.driver_moves(c, None, None)
        self.assertTrue(d["yield"].isna().all() and d["credit"].isna().all())
        self.assertGreater(d["stocks"].notna().sum(), 100)


class Forward(unittest.TestCase):
    """Weekly record: due dates, results from neighbouring rows only, open sales."""
    now = pd.Timestamp("2026-01-10", tz="UTC")

    def closes(self):
        i = pd.date_range("2025-01-01", "2026-01-09", tz="UTC")
        return {s: pd.Series(100 + np.sin(np.arange(len(i)) + k), index=i) for k, s in enumerate(("USO", "CL=F", "^GSPC", "BTC-USD", "^IRX", "SPY"))}

    def test_records_once_a_week_and_survives_a_dead_source(self):
        def down(url):
            raise OSError("no answer")
        with tempfile.TemporaryDirectory() as t:
            f, c = Path(t) / "l.jsonl", self.closes()
            vols = {"Volatility premium, S&P 500": c["SPY"], "Volatility premium, Bitcoin": None}
            go = lambda at: pl.record(f, P, at, down, c, {"Old": {"SPY": 1.0}}, vols)  # noqa: E731
            bad = go(self.now)
            self.assertEqual(set(bad), {"Coin rules", "Volatility premium, Bitcoin"})
            a = pl.scenarios.read_ledger(f)
            self.assertEqual([r["rule"] for r in a], ["Oil carry", "Old", "Volatility premium, S&P 500"])
            go(self.now + pd.Timedelta(days=2))
            self.assertEqual(len(pl.scenarios.read_ledger(f)), 3)
            go(self.now + pd.Timedelta(days=7))
            self.assertEqual(pl.scenarios.read_ledger(f)[:3], a)
            self.assertEqual(len(pl.scenarios.read_ledger(f)), 5)       # the sale of volatility is still open

    def test_market_retries_a_broken_answer(self):
        import json
        n = []

        def get(url):
            n.append(url)
            if len(n) == 1:
                raise OSError("cut off")
            row = {"instId": "BTC-USDT-SWAP", "instCategory": "1", "state": "live", "last": "5", "volCcy24h": "2"}
            stock = row | {"instId": "TSLA-USDT-SWAP", "instCategory": "3"}
            return json.dumps({"data": [row, stock]})
        m = pl.Market(get, P, self.now)
        self.assertEqual((m.names, len(n)), (["BTC"], 3))

    def test_result_by_hand(self):
        r = lambda t, px, w, paid: {"rule": "Coin carry", "kind": "basket", "made_utc": t, "weights": w, "prices": px, "paid": paid}  # noqa: E731
        X = [r("2026-01-01T00:00:00+00:00", {"A": 10, "B": 10}, {"A": .5, "B": -.5}, {}), r("2026-01-08T00:00:00+00:00", {"A": 11, "B": None}, {}, {"A": .01, "B": 0})]
        o = pl.outcomes(X, P, {}, {"Coin carry": 10})[0]
        self.assertEqual((o["done"], o["lost"], o["now"]), (1, 1, "Cash: no trade"))
        self.assertAlmostEqual(o["sum"], .05 - .005 - .5 * P["costs"]["delist_loss"] - .001)

    def test_one_row_has_no_result(self):
        X = [{"rule": "Oil carry", "kind": "basket", "made_utc": "2026-01-01T00:00:00+00:00", "weights": {"USO": -1.}, "prices": {"USO": 9}, "paid": {}}]
        self.assertIsNone(pl.outcomes(X, P, {}, {})[0]["sum"])


class Study(unittest.TestCase):
    """The whole study on SYNTHETIC random walks: runs, stores, renders, repeats exactly, finds nothing."""

    @classmethod
    def setUpClass(cls):
        c, v, f = market(1200, 45, 8)
        c.iloc[600:, 3] = np.nan                                     # a coin that dies
        cls.K = {"close": c, "volume": v, "funding": f, "listed": 60, "found": 50, "used": 45, "dead": {"C03": "2025-08-22"}, "errors": {}}
        g, i = np.random.default_rng(2), pd.date_range("2024-01-01", periods=1200)
        walk = lambda sd=.01: pd.Series(100 * np.exp(np.cumsum(g.normal(0, sd, 1200))), index=i)  # noqa: E731
        S = {"vix": walk() * 0 + 16, "spx": walk(), "oil fund": walk(.02), "oil front": walk(.02), "bill": walk() * 0 + 1e-4}
        for q in ("BTC", "ETH"):
            S[f"spot {q}USDT"] = S[f"perp {q}USDT"] = S[f"index {q}"] = walk(.03)
            S[f"fund {q}USDT"], S[f"dvol {q}"] = walk() * 0 + 1e-4, walk() * 0 + 57
        cls.S = S
        cls.C = P | {"bootstrap": {"n": 100, "seed": 1}, "coins": P["coins"] | {"start": "2024-06-01"}}
        cls.costs = {"commission_bps": {"etf": 1, "crypto": 10}, "half_spread_bps": {"etf": 1, "crypto": 5}, "slippage_bps": {"etf": 2, "crypto": 5}, "short_borrow_bps_annual": 50}
        cls.T = cls.run_(cls)

    def run_(self):
        return pm.judge(ps.tests(self.C, self.K, self.S, self.costs), self.C["pass"], self.C["bootstrap"])

    def test_seven_tests_and_twenty_five_settings(self):
        self.assertEqual((len(self.T), sum(len(t["runs"]) for t in self.T)), (7, 25))
        self.assertEqual(len(ps.records(self.T, self.C, "x")), 25)
        coins = [t for t in self.T if "Coin" in t["name"]]
        self.assertTrue(all(t["grade"] == "Not supported" for t in coins))

    def test_same_inputs_same_answer(self):
        self.assertEqual([(t["p"], t["range"], t["grade"]) for t in self.run_()], [(t["p"], t["range"], t["grade"]) for t in self.T])

    def test_stored_result_becomes_a_page(self):
        with tempfile.TemporaryDirectory() as t:
            S = ps.write(Path(t) / "r.json", self.T, self.K, self.C, self.S, pd.Timestamp("2026-12-24", tz="UTC"))
            import json
            S = json.loads((Path(t) / "r.json").read_text(encoding="utf-8"))
        C = {}
        h = pv.chapter(S, {"rows": [], "weeks": 52, "errors": {}}, C)
        self.assertEqual({"prc", "prv"} - set(C), set())
        for t in S["tests"]:
            self.assertIn(t["name"].replace("&", "&amp;"), h)
        self.assertNotRegex(h.lower(), r"\b(nan|inf|none)\b(?! of)")
        self.assertIn("has not been run", pv.chapter(None, {"rows": [], "weeks": 52, "errors": {}}, {}))


class AllTests(unittest.TestCase):
    def test_one_correction_over_every_group(self):
        d = {"tests": [{"asset": "A", "signal": str(k), "test": {"p": p}} for k, p in enumerate([.04] + [.5] * 48)]}
        fx = {"views": [{"name": "B", "tests": [{"horizon": 1, "selected": "m", "rows": [{"model": "m", "test": {"p": 1e-6}}]}]}]}
        e = pl.every_test(d, fx, {}, None, .1)
        self.assertEqual((e["n"], e["low"], len(e["keep"])), (50, 2, 1))
        self.assertIn("Forecast models", e["keep"][0])


class MacroStudy(unittest.TestCase):
    def setUp(self):
        import importlib.util
        sp = importlib.util.spec_from_file_location("macro_study", REPO_ROOT / "research" / "macro_predictors" / "study.py")
        self.m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(self.m)
        g, self.i = np.random.default_rng(4), pd.date_range("1970-01-31", periods=600, freq="ME")
        self.x, self.e = pd.Series(g.normal(size=600), index=self.i), pd.Series(g.normal(size=600), index=self.i)

    def test_finds_a_planted_link_and_not_noise(self):
        good = self.m.out_of_sample(self.x, .5 * self.x + self.e, 1, 1)
        self.assertGreater(good["r2"], .1)
        self.assertLess(good["p"], .001)
        self.assertLess(self.m.out_of_sample(self.x, self.e, 1, 1)["r2"], .02)
        self.assertEqual(self.m.out_of_sample(self.x, .5 * self.x + self.e, -1, 1)["r2"], 0)      # wrong sign: the average is used

    def test_unfinished_outcomes_do_not_enter_the_fit(self):
        y = .5 * self.x + self.e
        z = y.copy()
        z.iloc[-1] = 99
        a, b = (self.m.out_of_sample(self.x[:-1], v[:-1], 1, 12) for v in (y, z))
        self.assertEqual(a, b)

    def test_ranking_score(self):
        self.assertEqual(self.m.auc(np.array([1., 2, 3, 4]), np.array([False, False, True, True])), 1.0)

    def test_page(self):
        import json
        Z = json.loads((REPO_ROOT / "research" / "macro_predictors" / "results.json").read_text(encoding="utf-8"))
        self.assertIn(f"of {len(Z['tests'])} tests passed", pv.macro(Z))
        self.assertEqual(pv.macro(None), "")


class Takeaways(unittest.TestCase):
    def test_wording_follows_the_numbers(self):
        from cqti.intelligence import takeaways as tk
        S = {"tests": [{"name": "X", "grade": "Supported"}, {"name": "Y", "grade": "Not supported"}]}
        fx = {"premia": {"study": S, "forward": {"weeks": 52, "rows": [{"kind": "basket", "done": 1}, {"kind": "sale", "done": 9}]}},
              "every": {"n": 100, "low": 7, "luck": 5.0, "keep": []}}
        self.assertEqual(tk.premia(fx)["text"], "1 of 2 risk premia passed the history test: X. The forward record has 1 finished week of the 52 needed before any verdict.")
        self.assertIn("7 look good alone, about 5 would by luck, and none survive one", tk.together(fx)["text"])
        self.assertIsNone(tk.premia({}))
        self.assertIsNone(tk.together({}))


class ThinMarkets(unittest.TestCase):
    D = {"holidays": ["2026-12-25"], "early": ["2026-12-24"]}

    def test_reasons(self):
        t = lambda s, c="etf": tp.thin_reason(c, pd.Timestamp(s, tz="UTC"), self.D)  # noqa: E731
        self.assertIn("early close", t("2026-12-24 15:00"))
        self.assertIn("next to the holiday", t("2026-12-28 15:00"))
        self.assertEqual(t("2026-12-15 15:00"), "")
        self.assertEqual(t("2026-12-26 15:00", "crypto"), "weekend")
        self.assertEqual(t("2026-12-23 15:00", "crypto"), "")

    def test_thin_and_large_trades_cost_more(self):
        i = pd.date_range("2026-01-01", periods=60)
        b = {"close": pd.Series(100 + np.sin(np.arange(60.)), index=i), "volume": pd.Series(1e6, index=i)}
        K = {"commission_bps": {"etf": 1}, "half_spread_bps": {"etf": 1}, "slippage_bps": {"etf": 2}, "impact_k": .1}
        f = lambda n, thin: tp.cost_today(n, b, "etf", K, P["costs"], thin)["round_trip"]  # noqa: E731
        self.assertGreater(f(1e5, "weekend"), f(1e5, ""))
        self.assertGreater(f(1e7, ""), f(1e5, ""))
        self.assertGreaterEqual(f(1.0, ""), 8e-4)


if __name__ == "__main__":
    unittest.main()
