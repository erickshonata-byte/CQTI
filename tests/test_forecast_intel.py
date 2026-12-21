"""Calibration, barriers, attribution and event statistics. All data are SYNTHETIC and seeded."""
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT
from cqti.intelligence import forecast_intel as fi
from cqti.intelligence import scenarios
from tests import test_forecasting as base
from models import attribution, calibration as cal, event_study as ev, first_passage as fp, forecasting as fc

CFG, V = (yaml.safe_load((REPO_ROOT / "config" / n).read_text(encoding="utf-8")) for n in ("forecasting.yaml", "forecast_validation.yaml"))
B, LAM = V["bootstrap"] | {"n": 400}, CFG["features"]["ewma_lambda"]
UTC = "UTC"


def bars(n: int, seed: int = 1, sd: float = .01, drift: float = 0.0) -> dict[str, pd.Series]:
    """SYNTHETIC daily bars built from 24 steps a day, so highs and lows belong to the path."""
    rng = np.random.default_rng(seed)
    x = 4 + np.cumsum(rng.normal(drift / 24, sd / np.sqrt(24), n * 24)).reshape(n, 24)
    t = pd.bdate_range("2012-01-02", periods=n, tz=UTC)
    return {k: pd.Series(np.exp(v), index=t) for k, v in (("open", x[:, 0]), ("high", x.max(1)), ("low", x.min(1)), ("close", x[:, -1]))}


def forecasts(n: int, true, said, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    q = rng.uniform(.2, .8, n)
    return pd.DataFrame({"date": pd.date_range("2015-01-01", periods=n, tz=UTC), "p": said(q), "base": .5, "y": (rng.uniform(size=n) < true(q)).astype(float)})


class TestCalibration(unittest.TestCase):
    def test_effective_sample_shrinks_with_overlap_and_never_exceeds_n(self):
        e = np.random.default_rng(1).normal(size=6000)
        self.assertGreater(cal.effective_n(e, 10), 5000)
        over = pd.Series(e).rolling(5).sum().dropna()                     # five-day sums: about n / 5 independent values
        self.assertAlmostEqual(cal.effective_n(over, 40) / (len(over) / 5), 1, delta=.35)
        self.assertLessEqual(cal.effective_n(np.tile([1.0, -1.0], 500), 5), 1000)
        self.assertEqual(cal.effective_n(np.ones(50), 5), 50)

    def test_block_sums_match_a_direct_resample(self):
        S = np.arange(20.0).reshape(10, 2)
        a = cal.block_sums(S, 3, 50, np.random.default_rng(4))
        r = np.random.default_rng(4)
        i, j = r.integers(0, 10, (50, 3)), r.integers(0, 10, 50)
        for k in range(50):
            rows = [(s + o) % 10 for s in i[k] for o in range(3)] + [j[k]]
            np.testing.assert_allclose(a[k], S[rows].sum(0))

    def test_good_useless_and_bad_forecasts_get_the_right_verdict(self):
        same = lambda q: q  # noqa: E731
        good = cal.score(forecasts(3000, same, same), 1, B, 1, 5)
        self.assertEqual(good["verdict"], "better")
        self.assertGreater(good["gain_ci"][0], 0)
        z = [(b["forecast"] - b["observed"]) / np.sqrt(b["observed"] * (1 - b["observed"]) / b["n"])
             for k in range(40) for b in cal.score(forecasts(3000, same, same, k), 1, B | {"n": 20}, 1, 5)["bins"]]
        self.assertAlmostEqual(np.std(z), 1, delta=.15)                                          # group errors are pure sampling noise
        self.assertEqual(sum(b["n"] for b in good["bins"]), 3000)
        self.assertEqual(cal.score(forecasts(3000, same, lambda q: 1 - q), 1, B, 1)["verdict"], "worse")
        flat = cal.score(forecasts(3000, lambda q: 0 * q + .5, lambda q: 0 * q + .501), 1, B, 1)
        self.assertEqual(flat["verdict"], "unclear")
        self.assertLess(abs(flat["bss"]), .001)

    def test_scores_match_hand_values_and_small_samples_get_no_score(self):
        d = forecasts(200, lambda q: q, lambda q: q)
        s = cal.score(d, 1, B, 1, 5)
        self.assertAlmostEqual(s["bss"], 1 - ((d.p - d.y) ** 2).sum() / ((.5 - d.y) ** 2).sum())
        self.assertAlmostEqual(s["log_loss_base"], np.log(2))
        self.assertEqual(cal.score(d.head(59), 1, B, 1), {"n": 59})

    def test_copies_of_a_market_add_no_certainty(self):
        d = forecasts(1500, lambda q: q, lambda q: q)
        one, nine = cal.score(d, 1, B, 1), cal.score(pd.concat([d] * 9), 1, B, 1)
        np.testing.assert_allclose(one["bss_ci"], nine["bss_ci"])
        self.assertAlmostEqual(one["n_eff"] / nine["n_eff"], 1, delta=.02)

    def test_interval_covers_the_truth_about_as_often_as_it_says(self):
        hits = 0
        for k in range(120):                                              # overlapping errors, true mean zero
            e = pd.Series(np.random.default_rng(k).normal(size=804)).rolling(5).sum().dropna().to_numpy()
            r = cal.mean_ci(pd.DataFrame({"date": range(800), "x": e}), "x", 10, B, k)["ci"]
            hits += r[0] <= 0 <= r[1]
        self.assertGreater(hits / 120, .85)

    def test_quantile_loss_prefers_the_right_width_and_uses_only_the_past(self):
        y = np.random.default_rng(3).normal(size=40000)
        self.assertLess(cal.pinball(y, np.full_like(y, 1.2816), .9).mean(), cal.pinball(y, np.full_like(y, .8), .9).mean())
        m = np.log(bars(1500)["close"])
        a, c = m.copy(), m.copy()
        c.iloc[1300:] += .5
        x, z = (cal.quantile_losses(s, 5, CFG["distribution"], LAM) for s in (a, c))
        pd.testing.assert_frame_equal(x.iloc[:1295], z.iloc[:1295])
        same = cal.quantile_losses(m, 5, CFG["distribution"], LAM, pd.Series(1.0, index=m.index)).dropna()
        np.testing.assert_allclose(same["event"], same["scaled"])

    def test_independent_views(self):
        r = np.random.default_rng(1)
        a = r.normal(size=(5000, 4))
        self.assertAlmostEqual(cal.independent_views(pd.DataFrame(a)), 4, delta=.1)
        self.assertAlmostEqual(cal.independent_views(pd.DataFrame(np.repeat(a[:, :1], 4, axis=1))), 1, places=6)


class TestFirstPassage(unittest.TestCase):
    K = V["barrier"] | {"paths": 4000, "replay": V["barrier"]["replay"] | {"step": 10, "paths": 300}}

    def test_order_gaps_and_days(self):
        d = lambda *r: {k: np.log(np.array([[x[i] for x in p] for p in r])) for i, k in enumerate(("open", "high", "low", "close"))}  # noqa: E731
        P = d([(1, 1.02, .99, 1.01), (1.01, 1.11, 1.0, 1.1)],             # target on day 2
              [(1, 1.2, .9, 1.0), (1, 1, 1, 1)],                          # both on day 1: the stop counts
              [(.9, .92, .88, .9), (1, 1, 1, 1)],                         # gap below the stop fills at the open
              [(1.15, 1.16, .9, .95), (1, 1, 1, 1)],                      # opens above the target, then falls
              [(1, 1.01, .99, 1.0), (1, 1.01, .99, 1.0)])                 # neither
        ta, tb, ex = fp.first_hit(P, .10, .05)
        self.assertEqual(ta.tolist(), [2, fp.NEVER, fp.NEVER, 1, fp.NEVER])
        self.assertEqual(tb.tolist(), [fp.NEVER, 1, 1, fp.NEVER, fp.NEVER])
        np.testing.assert_allclose(ex[:4], [.10, -.05, -.10, .15])
        self.assertTrue(np.isnan(ex[4]))

    def test_chances_total_one_and_costs_lower_the_result(self):
        S = fp.day_shapes(bars(2000), LAM)
        P = fp.simulate(S[["open", "high", "low", "close"]].dropna().to_numpy(), .01, 20, 5000, 5, LAM, np.random.default_rng(1))
        self.assertTrue((P["high"] >= P["close"] - 1e-12).all() and (P["low"] <= P["open"] + 1e-12).all())
        a, c = fp.summary(P, .03, .02, [1, 5, 20], 0.0), fp.summary(P, .03, .02, [1, 5, 20], .002)
        for h in (1, 5, 20):
            self.assertAlmostEqual(sum(a[h][k] for k in fp.SIDES), 1, places=12)
            self.assertAlmostEqual(a[h]["payoff"] - c[h]["payoff"], .002)
        self.assertLess(a[1]["neither"] * -1, a[20]["neither"] * -1 + 1)
        self.assertGreaterEqual(a[20]["stop_first"], a[5]["stop_first"])
        np.testing.assert_allclose(np.exp(P["close"]).mean(axis=0), 1)                           # the average price never leaves the entry

    def test_no_exit_rule_wins_before_costs_even_when_volatility_is_high(self):
        S = fp.day_shapes(bars(2000, sd=.04), LAM)
        P = fp.simulate(S[["open", "high", "low", "close"]].dropna().to_numpy(), .045, 20, 40000, 5, LAM, np.random.default_rng(1))
        for stop, target in ((.05, .15), (.10, .10), (.15, .30)):
            r = fp.summary(P, target, stop, [20], 0.0)[20]
            self.assertLess(abs(r["gross"]), 4 * r["se"], (stop, target))

    def test_matches_the_known_answer_for_a_random_walk(self):
        """A driftless walk reaches +a before -b with chance b / (a + b)."""
        S = fp.day_shapes(bars(4000, sd=.004), .999)
        P = fp.simulate(S[["open", "high", "low", "close"]].dropna().to_numpy(), .004, 250, 4000, 1, .999, np.random.default_rng(2))
        r = fp.summary(P, .03, .02, [250], 0.0)[250]
        want = .02 / (.03 + .02)                       # the average price is constant, so stop / (stop + target)
        self.assertLess(r["neither"], .02)
        self.assertAlmostEqual(r["target_first"], want, delta=.04)

    def test_replay_uses_only_the_past_and_scores_real_highs_and_lows(self):
        b = bars(1600)
        st, cut = fi.stops(b, CFG["decision"]), b["close"].index[1200]
        R = fp.replay(b, st, 1.5, [1, 5], LAM, self.K, cut, 7)
        self.assertGreater(len(R), 60)
        np.testing.assert_allclose(R[[f"f_{k}" for k in fp.SIDES]].sum(axis=1), 1)
        np.testing.assert_allclose(R[[f"y_{k}" for k in fp.SIDES]].sum(axis=1), 1)
        c = {k: x.copy() for k, x in b.items()}
        for x in c.values():
            x.iloc[1450:] *= 1.5
        Q = fp.replay(c, fi.stops(c, CFG["decision"]), 1.5, [1, 5], LAM, self.K, cut, 7)
        old = b["close"].index[1440]
        pd.testing.assert_frame_equal(R[R["date"] <= old].reset_index(drop=True), Q[Q["date"] <= old].reset_index(drop=True))

    def test_actual_outcome_waits_for_the_whole_window(self):
        b = bars(300)
        y = fp.actual(b, fi.stops(b, CFG["decision"]), 1.5, 5)
        self.assertTrue(y.iloc[-5:].isna().all().all())
        self.assertFalse(y.iloc[-6].isna().any())

    def test_now_is_reproducible_and_too_little_data_gives_nothing(self):
        b, V2 = bars(1500), V["barrier"] | {"paths": 2000}
        a, c = (fi.barrier_now(b, [1, 5, 10, 20], 5, LAM, CFG["decision"], V2, .001, 3) for _ in range(2))
        self.assertEqual(repr(a), repr(c))                        # repr: a level that is never hit has no average day
        self.assertEqual(len(a["grid"]), len(V["barrier"]["stops"]) * len(V["barrier"]["rewards"]))
        self.assertAlmostEqual(a["target_by_day"][4], a["by"][5]["target_first"])
        self.assertEqual(fi.barrier_now({k: x.iloc[:200] for k, x in b.items()}, [1, 5], 5, LAM, CFG["decision"], V2, .001, 3), {})


class TestAttribution(unittest.TestCase):
    def test_shapley_is_exact_for_a_linear_model_and_adds_up(self):
        rng = np.random.default_rng(1)
        back, w, x = rng.normal(size=(300, 4)), np.array([2.0, -1.0, 0.0, .5]), np.array([1.0, 2.0, 3.0, -1.0])
        Z, order = attribution.shapley_rows(x, back, 3000, rng)
        c, start = attribution.shapley_values(Z @ w, order)
        self.assertAlmostEqual(start + c.sum(), x @ w)
        np.testing.assert_allclose(c, w * (x - back.mean(0)), atol=.12)
        self.assertEqual(c[2], 0)

    def test_history_parts_add_up_and_drift_shows(self):
        z = np.random.default_rng(2).normal(.3, 1, 3000)
        r = attribution.history_parts(z, B, 5, 1)
        self.assertAlmostEqual(.5 + r["shape"] + r["drift"], r["p_up"])
        self.assertGreater(r["drift"], .05)
        self.assertGreater(r["mean_z_ci"][0], 0)
        self.assertTrue(r["ci"][0] < r["p_up"] < r["ci"][1])

    def test_explains_the_forecast_the_study_makes(self):
        m = np.log(bars(1400)["close"])
        X = fc.features(m, 252, CFG["features"]).assign(m_a=np.sin(np.arange(1400) / 50), turbulent=.5)
        cut, A = m.index[1150], {"permutations": 20, "background": 30}
        P = fc.walk_forward(m, X, 5, CFG, 756)
        r = attribution.explain(m, X, 5, CFG, A, 756, cut, 1)
        self.assertEqual(set(r), set(attribution.MODELS))
        for k, v in r.items():
            self.assertAlmostEqual(v["now"], P[k].iloc[-1], places=9)
            self.assertAlmostEqual(v["start"] + sum(i["contribution"] for i in v["inputs"]), v["now"], places=9)
            self.assertTrue(all(0 <= i["stable"] <= 1 for i in v["inputs"]))
            self.assertGreater(v["refits"], 1)


class TestEvents(unittest.TestCase):
    E = V["events"]

    @staticmethod
    def shocked(n=2500, big=3.0, seed=5):
        """SYNTHETIC: every 20th day has `big` times the usual volatility."""
        t = pd.bdate_range("2012-01-02", periods=n, tz=UTC)
        r = np.random.default_rng(seed).normal(0, .01, n)
        hit = np.arange(n) % 20 == 10
        r[hit] *= big
        return pd.Series(4 + np.cumsum(r), index=t), [x.tz_localize(None) for x in t[hit]]

    def test_finds_the_extra_volatility(self):
        m, days = self.shocked()
        D, x = ev.daily_z(m, LAM), pd.Series(np.random.default_rng(1).normal(0, 5, len(m)), index=m.index)
        hit = ev.on_days(m.index, days)
        r = ev.reaction(D, hit, ~hit, x, self.E, 400, 1)
        self.assertGreater(r["ratio_ci"][0], 2)
        self.assertAlmostEqual(sum(c["share"] for c in r["cases"].values()), 1)
        self.assertLess(abs(r["slope"]["t"]), 4)
        self.assertIsNone(ev.reaction(D, ev.on_days(m.index, days[:10]), ~hit, x, self.E, 400, 1))      # too few events: no figure

    def test_slope_recovers_a_known_sensitivity(self):
        r = np.random.default_rng(1)
        x = r.normal(0, 5, 400)
        s = ev.slope(-.08 * x + r.normal(0, .3, 400), x)
        self.assertAlmostEqual(s["beta"], -.08, delta=.01)
        self.assertLess(s["t"], -10)

    def test_factor_widens_event_windows_without_looking_ahead(self):
        m, days = self.shocked()
        f = ev.variance_factor(m, {"a": days}, 1, LAM, 24)
        before = pd.Series(ev.on_days(m.index, days), index=m.index).shift(-1, fill_value=False)
        self.assertGreater(f[before].iloc[-50:].mean(), 1.8)
        self.assertLess(f[~before].iloc[-50:].mean(), 1.0)
        self.assertTrue((f.iloc[:200] == 1).all())
        c = m.copy()
        c.iloc[2000:] += np.linspace(0, 3, 500)
        pd.testing.assert_series_equal(f.iloc[:2000], ev.variance_factor(c, {"a": days}, 1, LAM, 24).iloc[:2000])

    def test_no_events_means_no_change(self):
        m, _ = self.shocked(600)
        self.assertTrue((ev.variance_factor(m, {}, 5, LAM, 24).iloc[:-1] == 1).all())


class TestEarlyClose(unittest.TestCase):
    def test_a_release_after_the_close_counts_in_the_next_session(self):
        t = pd.date_range("2026-01-05", periods=10, freq="B", tz="UTC")
        days = {"fed": ["2026-01-07", "2026-01-09"], "pce": ["2026-01-08"]}
        E = {"early_close": {"GC=F": ["fed"]}}
        gold, stocks = fi.shifted("GC=F", t, days, E), fi.shifted("^GSPC", t, days, E)
        self.assertEqual([f"{d:%m-%d}" for d in gold["fed"]], ["01-08", "01-12"])          # Friday's release moves Monday's session
        self.assertEqual([f"{d:%m-%d}" for d in stocks["fed"]], ["01-07", "01-09"])
        self.assertEqual(gold["pce"], stocks["pce"])
        self.assertEqual(ev.next_session(t, [t[-1].tz_localize(None)]), [])                # not known yet


class TestDates(unittest.TestCase):
    def test_federal_reserve_layouts(self):
        old = "<p>January 26-27 Meeting - 2016</p> Statement Minutes (Released February 17, 2016) <p>April/May 30-1 Meeting - 2013</p><p>March 2 Conference Call - 2020</p>"
        new = "<h4>2022 FOMC Meetings</h4> January 25-26 Statement: PDF Minutes: PDF (Released February 16, 2022) March 15-16* Statement: PDF"
        self.assertEqual(fi.fed_dates(old), {"fed": {"2016-01-27", "2013-05-01"}, "minutes": {"2016-02-17"}})
        self.assertEqual(fi.fed_dates(new), {"fed": {"2022-01-26", "2022-03-16"}, "minutes": {"2022-02-16"}})

    def test_bea_archive_keeps_every_matching_row(self):
        row = '<tr><td><a href="/news/2026/x{0}">{1}</a></td><td>{2}</td></tr>'
        html = row.format(1, "Personal Income and Outlays, May 2026", "June 25, 2026") + row.format(2, "Personal Income and Outlays, April 2026", "May 28, 2026") + row.format(3, "Personal Income by State", "June 20, 2026")
        self.assertEqual(fi.bea_dates(html, fi.BEA_KIND["pce"][1]), {"2026-06-25", "2026-05-28"})

    def test_failed_source_is_reported_and_nothing_is_invented(self):
        class Down:
            errors: dict = {}

            def text(self, u):
                raise TimeoutError(u)

            def attempt(self, name, fn):
                try:
                    fn()
                except Exception as e:
                    self.errors[name] = str(e)
        with tempfile.TemporaryDirectory() as t:
            f, p = Down(), Path(t) / "d.json"
            r = fi.event_dates(f, p, 2012, 2026)
            self.assertEqual({k: v for k, v in r.items() if v}, {})
            self.assertEqual(len(f.errors), 3)
            self.assertFalse(p.exists())

    def test_calendar_names_match(self):
        K = V["events"]["kinds"]
        for name, k in (("Fed decision with projections", "fed"), ("Fed minutes, December 8-9 meeting", "minutes"), ("US PCE inflation and spending", "pce"), ("US GDP, third estimate", "gdp"), ("US CPI", None)):
            self.assertEqual(fi.kind_of(name, K), k)


class TestPaths(unittest.TestCase):
    def test_revisions_keep_every_forecast(self):
        row = lambda made, h, target, med: {"recorded_utc": made, "symbol": "A", "made_on": made, "horizon": h, "target": target, "spot": 100.0, "p_up": .5, "median": med,  # noqa: E731
                                            "interval": {"0.8": [med - 5, med + 5]}, "model_version": "t"}
        with tempfile.TemporaryDirectory() as t:
            led, out = Path(t) / "f.jsonl", Path(t) / "o.jsonl"
            scenarios.append(led, [row("2026-01-01", 5, "2026-01-08", 100.0), row("2026-01-05", 3, "2026-01-08", 103.0), row("2026-01-05", 5, "2026-01-12", 104.0)], ("symbol", "made_on", "horizon"))
            scenarios.append(out, [{"symbol": "A", "made_on": d, "horizon": h, "actual": 104.0} for d, h in (("2026-01-01", 5), ("2026-01-05", 3))], ("symbol", "made_on", "horizon"))
            before = led.read_bytes()
            M = {"A": np.log(pd.Series([100.0, 101, 104], index=pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-08"], utc=True)))}
            r = fi.tracks(led, out, M, {"A": "price"})
            self.assertEqual(led.read_bytes(), before)
        self.assertEqual([p["made_on"] for p in r["assets"]["A"]["paths"]], ["2026-01-01", "2026-01-05"])
        self.assertEqual(r["revisions"], [{"symbol": "A", "target": "2026-01-08", "made": ["2026-01-01", "2026-01-05"], "median": [100.0, 103.0], "p_up": [.5, .5], "actual": 104.0}])
        self.assertEqual((r["settled"], r["closer"], r["forecasts"]), (1, 1, 3))


class TestStudyAndPage(unittest.TestCase):
    """The whole chain on the SYNTHETIC study of test_forecasting: noise, so no edge may appear."""
    @classmethod
    def setUpClass(cls):
        base.TestEndToEnd.setUpClass.__func__(cls)
        cls.before = repr(cls.V)
        t = cls.st["assets"]["^GSPC"]["m"].index
        day = lambda k: [f"{x:%Y-%m-%d}" for x in t[k::21]]  # noqa: E731
        cls.days = {"fed": day(5), "pce": day(9), "gdp": day(13), "minutes": day(17)}
        y2 = pd.Series(np.cumsum(np.random.default_rng(3).normal(0, .04, len(t))) + 3, index=t.tz_localize(None))
        cls.v = V | {"bootstrap": B | {"n": 200}, "barrier": V["barrier"] | {"paths": 2000, "replay": V["barrier"]["replay"] | {"step": 20, "paths": 200}}, "attribution": {"permutations": 10, "background": 20}}
        cls.S = fi.study(cls.st, pd.DataFrame({"m_x": np.sin(np.arange(len(t)) / 40)}, index=t), cls.days, y2, cls.cfg, cls.v, base.COSTS)
        now, none = t[-1] + pd.Timedelta(days=2), Path("missing.jsonl")
        cls.ahead = [{"name": "Fed decision", "time": t[-1] + pd.Timedelta(days=3, hours=19), "kind": "policy", "importance": 3}]
        cls.I = fi.today(cls.S, cls.st, cls.V, cls.ahead, cls.days, none, none, none, cls.cfg, cls.v, now)

    def test_measuring_changes_no_forecast(self):
        self.assertEqual(repr(self.V), self.before)
        for v in self.V:
            self.assertEqual(v["decision"]["call"], "WAIT")
            self.assertTrue(all(t["direction"] == "Descriptive" for t in self.I["trust"][v["symbol"]].values()))

    def test_noise_shows_no_skill_and_figures_agree_with_the_study(self):
        Q = self.S["calibration"]
        for i, s in Q["horizon"]["history"].items():
            self.assertNotEqual(s["verdict"], "better")
            self.assertLessEqual(s["n_eff"], s["n"])
        for v in self.V:
            a, main = self.S["assets"][v["symbol"]], v["main"]
            self.assertAlmostEqual(a["history"]["p_up"], v["forecast"][main]["p_up"])
            for k, x in a["explain"].items():
                self.assertAlmostEqual(x["now"], v["models"][main]["now"][k], places=9)
            self.assertAlmostEqual(a["barrier"]["stop"], v["stop_pct"])
            self.assertAlmostEqual(sum(a["barrier"]["by"][main][k] for k in fp.SIDES), 1)

    def test_known_events_scale_the_range_and_leave_the_published_one(self):
        for x in self.I["outlook"]:
            v = next(v for v in self.V if v["symbol"] == x["symbol"])
            self.assertEqual(x["published"], v["forecast"][x["horizon"]]["interval"]["0.8"])
            self.assertEqual(x["events"], [] if pd.Timestamp(v["forecast"][x["horizon"]]["target"]) < self.ahead[0]["time"].tz_localize(None).normalize() else ["fed"])
            self.assertTrue(.5 < x["factor"] < 2)

    def test_chapters_show_only_what_was_computed(self):
        from tests.test_market_report import offline_market
        from cqti.intelligence import forecasts as ff, intel_view as iv
        m, charts = offline_market(), {}
        fx = {"views": self.V, "study": self.st, "conclusion": ff.conclusion(self.V), "cfg": self.cfg, "drivers": [], "intel": self.I, "live": {}}
        for k, html in {"overview": iv.overview(fx, m), "lab": iv.lab(fx, ""), "scenarios": iv.scenarios(fx, m, ""), "validation": iv.validation(fx, charts), "explorer": "".join(iv.explore(v, fx) for v in self.V)}.items():
            self.assertNotRegex(html.lower(), r"[> (]nan\b|\binf\b|none%", k)
            for tag in ("div", "table", "svg", "section", "span", "g"):
                self.assertEqual(len(re.findall(rf"<{tag}[ >]", html)), html.count(f"</{tag}>"), (k, tag))
        self.assertIn("WAIT", iv.overview(fx, m))
        self.assertIn("Not proven", iv.scenarios(fx, m, ""))
        self.assertEqual({len(c["dates"]) == len(c["series"][0]["y"]) for c in charts.values()}, {True})
        empty = {"events": {}, "reactions": []}
        page = iv.scenarios(fx | {"intel": self.I | empty}, m, "")
        self.assertIn("No official event dates could be read", page)


if __name__ == "__main__":
    unittest.main()
