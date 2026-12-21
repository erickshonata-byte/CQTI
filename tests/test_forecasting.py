"""Forecasting and decision engine. All prices are SYNTHETIC and seeded."""
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT, load_config
from cqti.intelligence import forecast_view as view
from cqti.intelligence import forecasts as ff
from cqti.intelligence import scenarios
from cqti.research.stats import benjamini_hochberg
from models import forecasting as fc
from risk.engine import RiskEngine
from risk.limits import limits_from_dict

CFG = yaml.safe_load((REPO_ROOT / "config" / "forecasting.yaml").read_text(encoding="utf-8"))
COSTS = load_config()["costs"]
META = {"name": "Synthetic", "trade": "SYN", "side": 1, "class": "etf", "dec": 2}
LAM = CFG["features"]["ewma_lambda"]


def walk(n=2600, seed=1, drift=0.0002, vol=0.01, phi=0.0):
    """SYNTHETIC log price. `phi` is the share of yesterday's return that repeats."""
    e = np.random.default_rng(seed).normal(0, vol, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = drift + phi * r[t - 1] + e[t]
    return pd.Series(np.cumsum(r) + 4, index=pd.bdate_range("2014-01-01", periods=n, tz="UTC"))


def bars(m):
    c = np.exp(m)
    o = c.shift(1).fillna(c.iloc[0])
    return {"close": c, "open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998}


class TestNoLookAhead(unittest.TestCase):
    def setUp(self):
        self.m = walk(1900)
        self.cut = 1600
        self.bad = self.m.copy()
        self.bad.iloc[self.cut:] += np.linspace(0.5, 3, len(self.m) - self.cut)

    def test_features_and_regimes_ignore_the_future(self):
        for fn in (lambda m: fc.features(m, 252, CFG["features"]), lambda m: fc.regimes(m, 252, CFG["regime"])):
            pd.testing.assert_frame_equal(fn(self.m).iloc[:self.cut], fn(self.bad).iloc[:self.cut])

    def test_probabilities_and_ensembles_ignore_the_future(self):
        def run(m):
            X = fc.features(m, 252, CFG["features"]).assign(turbulent=np.nan, m_x=np.sin(np.arange(len(m)) / 50))
            P = fc.walk_forward(m, X, 5, CFG, 756)
            return P, fc.ensembles(P, fc.regimes(m, 252, CFG["regime"])["trend"], 5, CFG["ensemble"], 126, X["vol_ratio"])
        (a, ea), (b, eb) = run(self.m), run(self.bad)
        t = self.m.index[self.cut - 1]
        pd.testing.assert_frame_equal(a.loc[:t].drop(columns="y"), b.loc[:t].drop(columns="y"))
        pd.testing.assert_frame_equal(ea.loc[:t], eb.loc[:t])

    def test_fan_replay_ignores_the_future(self):
        D = CFG["distribution"]
        a, b = (fc.replay(m, 5, D, LAM).drop(columns="z").iloc[:self.cut] for m in (self.m, self.bad))
        pd.testing.assert_frame_equal(a, b)

    def test_macro_series_wait_for_publication(self):
        days = pd.bdate_range("2020-01-01", "2021-12-31", tz="UTC")
        close = pd.DataFrame({"^VIX": 20.0, "DX-Y.NYB": 100.0, "HYG": 80.0, "IEF": 100.0}, index=days)
        un = pd.Series(np.arange(24) / 10 + 4, index=pd.date_range("2020-01-01", periods=24, freq="MS"))
        late = un.copy()
        late.iloc[12] += 5                                                              # January 2021 figure
        a, b = (ff.macro_features(close, {"UNRATE": u})["m_unemployment"] for u in (un, late))
        first = (a != b) & ~(a.isna() & b.isna())
        self.assertEqual(first.idxmax().date().isoformat(), "2021-02-10")                # 40 days after the reference month starts


class TestModels(unittest.TestCase):
    def test_persistent_returns_are_found_and_noise_is_not(self):
        hit, runs = {}, {}
        for name, phi in (("signal", 0.6), ("noise", 0.0)):
            m = walk(3100, 3, 0.0, 0.01, phi)
            X = fc.features(m, 252, CFG["features"]).assign(turbulent=np.nan)
            s = fc.study_horizon(m, X, fc.regimes(m, 252, CFG["regime"]), np.exp(m), 1, META, CFG, COSTS, 252, pd.Series(0.5, index=m.index))
            runs[name] = [s]
            hit[name] = next(r for r in s["rows"] if r["model"] == "logistic")["test"]
        self.assertLess(hit["signal"]["p"], 0.001)
        self.assertGreater(hit["signal"]["brier_skill"], 0.03)
        self.assertGreater(hit["noise"]["p"], 0.05)
        fc.grade(runs, CFG["support"], benjamini_hochberg)
        self.assertNotEqual(runs["noise"][0]["grade"], "Supported")
        self.assertEqual(set(runs["signal"][0]["checks"].values()) <= {True, False}, True)

    def test_training_labels_end_before_the_block(self):
        m, seen = walk(1400), []
        X = fc.features(m, 252, CFG["features"]).assign(turbulent=np.nan)
        real = fc._fit_predict
        fc._fit_predict = lambda name, A, y, z, B, M: (seen.append((A.index[-1], B.index[0])), np.full(len(B), .5))[1]
        try:
            fc.walk_forward(m, X, 10, CFG, 756)
        finally:
            fc._fit_predict = real
        at = m.index.get_indexer
        self.assertTrue(seen and all(at([b])[0] - at([a])[0] >= 11 for a, b in seen))

    def test_scores_by_hand(self):
        p, y = pd.Series([.8, .6, .3, .4]), pd.Series([1., 0., 0., 1.])
        s = fc.classify(p, pd.Series([.5] * 4), y)
        self.assertEqual((s["tp"], s["fp"], s["tn"], s["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(s["brier"], (.04 + .36 + .09 + .36) / 4)
        self.assertAlmostEqual(s["precision"], .5)

    def test_rule_returns_by_hand_enter_next_open_and_pay_costs(self):
        i = pd.date_range("2024-01-01", periods=5, tz="UTC")
        P = pd.DataFrame({"rise": .1, "fall": .1}, index=i)
        o = pd.Series([1., 100., 110., 99., 99.], index=i)
        r = fc.rule_returns(P, pd.Series([.9, .1, .1, .1, .1], index=i), o, 1, 1, .001, 1.0, 0.0, 252)
        self.assertAlmostEqual(r.iloc[0], .1 - .001)                                     # long from open 1 to open 2
        self.assertAlmostEqual(r.iloc[1], .1 - .002)                                     # short from open 2 to open 3, double turnover

    def test_rule_matches_the_event_engine(self):
        from backtesting.validation import Universe, simulate
        from strategies.base import MarketData
        m = walk(500)
        b = {k: v.to_frame("SYN") for k, v in bars(m).items()}
        md = MarketData(b["close"], b["open"], b["high"], b["low"], b["close"] * 0 + 1e9)
        sig = pd.Series((np.arange(500) // 25) % 2, index=m.index, dtype=float)
        P = pd.DataFrame({"rise": .1, "fall": .1}, index=m.index)
        mine = fc.rule_returns(P, sig * .4 + .5, b["open"]["SYN"], 1, 1, fc.cost_per_side("etf", COSTS), 1.0, 0.0, 252)
        cfg = load_config()
        cfg["costs"]["impact_k"] = 0.0                                                   # the rule has no size, so no impact
        eng = simulate(sig.to_frame("SYN"), md, cfg, Universe({"SYN": "etf"})).returns
        self.assertAlmostEqual(np.log1p(mine).sum(), np.log1p(eng.iloc[:-1]).sum(), delta=0.02)

    def test_overfitting_probability(self):
        noise = [pd.DataFrame(np.random.default_rng(s).normal(0, .01, (2000, 12))) for s in range(20)]
        good = noise[0].copy()
        good[0] += .003
        self.assertLess(fc.overfitting_probability(good, 10), 0.05)
        self.assertAlmostEqual(np.mean([fc.overfitting_probability(x, 10) for x in noise]), 0.5, delta=0.15)

    def test_regime_labels(self):
        up = pd.Series(np.linspace(0, 5, 400) + np.sin(np.arange(400)) * .001, index=pd.bdate_range("2020-01-01", periods=400, tz="UTC"))
        R = fc.regimes(up, 252, CFG["regime"])["trend"]
        self.assertEqual(R.iloc[-1], "Strong uptrend")
        self.assertEqual(fc.regimes(-up, 252, CFG["regime"])["trend"].iloc[-1], "Strong downtrend")
        self.assertTrue(R.iloc[:60].isna().all())


class TestDistribution(unittest.TestCase):
    def test_coverage_is_close_to_nominal_on_known_noise(self):
        s = fc.replay_scores(fc.replay(walk(3100, 5), 5, CFG["distribution"], LAM), CFG["distribution"], pd.Timestamp("2021-01-01", tz="UTC"))
        self.assertAlmostEqual(s["coverage"]["0.8"], .8, delta=.06)

    def test_fan_is_ordered_and_widens(self):
        f = fc.fan(walk(), [1, 5, 20], CFG["distribution"], LAM)
        q = f[5]["q"]
        self.assertEqual(sorted(q.values()), [q[k] for k in sorted(q)])
        self.assertGreater(f[20]["q"][.9] - f[20]["q"][.1], f[1]["q"][.9] - f[1]["q"][.1])
        self.assertAlmostEqual(f[5]["p_up"] + f[5]["p_down"], 1, places=6)

    def test_tilt_sets_the_probability(self):
        z = np.random.default_rng(0).normal(0, 1, 800)
        self.assertAlmostEqual(fc.tilt(z, .7)[z > 0].sum(), .7)
        self.assertGreater(fc.fan(walk(), [5], CFG["distribution"], LAM, {5: .7})[5]["mean_move"], fc.fan(walk(), [5], CFG["distribution"], LAM)[5]["mean_move"])

    def test_too_little_history_gives_no_fan(self):
        self.assertEqual(fc.fan(walk(400), [5], CFG["distribution"], LAM), {})


class TestOutputs(unittest.TestCase):
    def test_barrier_method_matches_a_random_walk_and_ignores_the_future(self):
        m, cut = walk(4000, 3), pd.Timestamp("2005-01-01", tz="UTC")
        a = fc.barriers(m, 20, .02, .02, CFG["distribution"], LAM, cut)
        self.assertAlmostEqual(a["target_first"], a["stop_first"], delta=.12)        # equal distances, no drift
        self.assertAlmostEqual(a["forecast"]["stop_first"], a["observed"]["stop_first"], delta=.08)
        far = fc.barriers(m, 20, .2, .02, CFG["distribution"], LAM, cut)
        self.assertLess(far["target_first"], a["target_first"])

    def test_direction_replay_is_calibrated_on_noise(self):
        r = fc.direction_replay(walk(4000, 4), 5, CFG["distribution"], LAM, pd.Timestamp("2005-01-01", tz="UTC"))
        self.assertAlmostEqual(sum(r["observed"].values()), 1)
        for k in ("up", "flat", "down"):
            self.assertAlmostEqual(r["forecast"][k], r["observed"][k], delta=.06)

    def test_volatility_adjusted_ensemble_shrinks_to_the_base_rate(self):
        i = pd.date_range("2010-01-01", periods=400, freq="D", tz="UTC")
        P = pd.DataFrame(.7, index=i, columns=list(fc.MODELS)).assign(base=.5, y=1.0)
        E = lambda x: fc.ensembles(P, pd.Series("Range-bound", index=i), 5, CFG["ensemble"], 126, pd.Series(x, index=i))["ens_vol"].iloc[-1]
        self.assertAlmostEqual(E(-1.0), .7)                                          # calm: full signal
        self.assertTrue(.5 < E(1.0) < .62)


LIMITS = {"max_gross": 1, "max_net": 1, "max_position_weight": .25, "max_short_weight": .25, "max_portfolio_vol_ann": 1, "max_var95_1d": 1, "max_es975_1d": 1,
          "drawdown_resize_level": .1, "drawdown_resize_factor": .5, "drawdown_halt_level": .2, "max_avg_pairwise_corr": 1, "corr_breach_scale": 1,
          "max_days_adv": 1, "stress_max_loss": 1, "min_history_bars": 60, "max_missing_frac": .05}


class TestDecision(unittest.TestCase):
    def view(self, move=.03, grade="Supported"):
        run = {"horizon": 5, "grade": grade, "selected": "logistic", "rows": [{"model": "logistic", "test": {"p": .001}}]}
        leg = {"target_first": .6, "stop_first": .2, "rest": 0.0}
        v = {"meta": META, "main": 5, "date": "2024-01-01", "forecast": {5: {"mean_move": move, "mean_level_change": move}}, "stop_pct": .02,
             "bracket": {"long": leg, "short": leg}, "trade_vol": .2, "trade_price": 100.0}
        ret = pd.DataFrame({"SYN": np.random.default_rng(0).normal(0, .01, 252)})
        return v, [run], {"nav": [1e6], "asset_returns": ret, "ppy": 252}

    def call(self, limits, **k):
        v, runs, state = self.view(**k)
        return ff.decide(v, runs, CFG, COSTS, RiskEngine(limits_from_dict(LIMITS) if limits else None, {"SYN": "etf"}, "none"), state)

    def test_wait_without_support(self):
        for g, c in (("Weak", "WAIT"), ("No evidence", "WAIT"), ("Too little data", "NO TRADE")):
            d = self.call(True, grade=g)
            self.assertEqual((d["call"], d["existing"], d["max_size"], d["entry"]), (c, "HOLD", 0.0, None))

    def test_no_trade_when_the_risk_engine_vetoes(self):
        d = self.call(False)
        self.assertEqual((d["call"], d["max_size"]), ("NO TRADE", 0.0))
        self.assertIn("risk engine blocks", d["why"])

    def test_wait_when_costs_eat_the_move(self):
        self.assertEqual(self.call(True, move=.0005)["call"], "WAIT")

    def test_buy_and_sell_are_possible_and_capped(self):
        b, s = self.call(True), self.call(True, move=-.03)
        self.assertEqual((b["call"], s["call"], b["existing"], s["existing"]), ("BUY", "SELL", "HOLD", "SELL"))
        self.assertLessEqual(b["max_size"], .25)
        self.assertLess(b["stop"], 100)
        self.assertGreater(b["target"], 100)
        self.assertGreater(s["stop"], 100)


class TestRecord(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.p, self.o = Path(self.dir.name) / "f.jsonl", Path(self.dir.name) / "o.jsonl"
        f = {"target": "2024-01-08", "p_up": .6, "mean_move": .01, "mean_level_change": .01, "median": 101.0, "interval": {"0.8": [95.0, 105.0]},
             "publish": ["0.8"], "source": "history"}
        self.v = [{"symbol": "X", "meta": META, "date": "2024-01-01", "spot": 100.0, "unit": "price", "forecast": {5: f},
                   "regime": {"trend": "Range-bound", "vol": "normal"}, "decision": {"call": "WAIT"}}]
        self.now = pd.Timestamp("2024-01-02 08:00", tz="UTC")

    def tearDown(self):
        self.dir.cleanup()

    def test_append_once_settle_once_never_overwrite(self):
        self.assertEqual(ff.save(self.p, self.v, "t", self.now), 1)
        before = self.p.read_text()
        self.v[0]["forecast"][5]["p_up"] = .9
        self.assertEqual(ff.save(self.p, self.v, "t", self.now), 0)
        self.assertEqual(self.p.read_text(), before)
        self.assertEqual(ff.settle(self.p, self.o, {"X": pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))}, self.now, True)["scored"], 0)
        px = pd.Series([104.0], index=[pd.Timestamp("2024-01-08", tz="UTC")])
        got = ff.settle(self.p, self.o, {"X": px}, self.now, True)
        self.assertEqual((got["scored"], got["all"]["accuracy"], got["all"]["coverage"]["0.8"]), (1, 1.0, 1.0))
        self.assertAlmostEqual(got["all"]["brier"], .16)
        self.assertEqual(ff.settle(self.p, self.o, {"X": px * 2}, self.now, True)["rows"][0]["actual"], 104.0)   # a later revision changes nothing

    def test_trading_figures_come_only_from_calls(self):
        r = {"symbol": "X", "made_on": "a", "spot": 100.0, "unit": "price", "p_up": .6, "median": 100.0, "interval": {"0.8": [90.0, 120.0]}, "regime": "r", "horizon": 5,
             "decision_horizon": 5, "round_trip_cost": .01}
        S = lambda *calls: ff.score([r | {"target": str(i), "decision": c, "actual": a} for i, (c, a) in enumerate(calls)], len(calls), None)
        self.assertEqual(S(("WAIT", 110.0))["trades"], {"n": 0})
        t = S(("BUY", 110.0), ("SELL", 110.0), ("WAIT", 50.0))["trades"]
        self.assertEqual(t["n"], 2)
        self.assertAlmostEqual(t["expectancy"], -.01)
        self.assertAlmostEqual(t["max_drawdown"], -.11)
        a = S(("WAIT", 110.0))["all"]
        self.assertAlmostEqual(a["log_loss"], -np.log(.6))

    def test_a_late_forecast_is_refused(self):
        self.assertEqual(ff.save(self.p, self.v, "t", pd.Timestamp("2024-01-09", tz="UTC")), 0)

    def test_tampering_is_detected(self):
        ff.save(self.p, self.v, "t", self.now)
        self.p.write_text(self.p.read_text().replace("0.6", "0.7"))
        with self.assertRaises(ValueError):
            scenarios.read_ledger(self.p)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(json.dumps(CFG)) | {"assets": {"^GSPC": CFG["assets"]["^GSPC"], "US10Y": CFG["assets"]["US10Y"]}}
        cls.cfg["distribution"]["gate"] = CFG["distribution"]["gate"]
        cls.cfg["horizons"] = {"default": [1, 5], "crypto": [1, 7]}
        a, b = walk(2800, 7), walk(2800, 8)
        y = (b - b.mean()) * 2 + 4
        macro = pd.DataFrame({"m_x": np.sin(np.arange(2800) / 40)}, index=a.index)
        cls.st = ff.study({"^GSPC": np.exp(a), "US10Y": y}, {"SPY": bars(a), "IEF": bars(-b)}, macro, cls.cfg, COSTS)
        cls.V = ff.publish(cls.st, cls.cfg, COSTS, RiskEngine(None, {"SPY": "etf", "IEF": "etf"}, "none"), 1e6)

    def test_noise_gives_wait_and_the_neutral_forecast(self):
        self.assertEqual({v["decision"]["call"] for v in self.V}, {"WAIT"})
        for v in self.V:
            for h, f in v["forecast"].items():
                self.assertEqual(f["source"], "history")
                self.assertTrue(0 < f["p_up"] < 1)
            self.assertEqual(len(v["tests"][0]["rows"]), len(fc.CANDIDATES) + 1)

    def test_direction_and_barrier_shares_add_to_one(self):
        for v in self.V:
            for h, f in v["forecast"].items():
                self.assertAlmostEqual(sum(f["direction"].values()), 1)
                b = v["barrier"][h]
                self.assertAlmostEqual(b["target_first"] + b["stop_first"] + b["neither"], 1)
            far, near = v["barrier"][5], v["barrier"][1]
            self.assertGreaterEqual(far["stop_first"], near["stop_first"])           # more time, more touches

    def test_plan_levels_have_the_stated_reward_to_risk(self):
        for v in self.V:
            p = v["plan"]
            up, down = abs(p["target"] - p["trigger"]), abs(p["trigger"] - p["invalidation"])
            self.assertAlmostEqual(up / down, 1.5, delta=.01)
            self.assertEqual(p["target"] < p["trigger"], v["unit"] == "yield")        # buying bonds means betting on a lower yield

    def test_page_and_pdf_show_only_what_was_computed(self):
        from cqti.intelligence import brief, dashboard, report
        from tests.test_market_report import offline_market
        m = offline_market()
        fx = {"views": self.V, "study": self.st, "conclusion": ff.conclusion(self.V), "cfg": self.cfg,
              "live": {"recorded": 0, "scored": 0, "pending": 0, "next": None, "log": []}, "drivers": ff.drivers(m["macro"]["facts"], m["rows"])}
        html = brief.matrix(fx, m, str) + view.forecast(fx, m, str) + view.evidence(fx) + brief.record(fx) + brief.ticker(fx)
        self.assertNotRegex(html.lower(), r"[> ]nan\b|\binf\b|none%")
        self.assertIn("None of the", html)
        self.assertIn("No forecast is recorded yet", html)
        self.assertEqual(html.count('class="fpanel"'), len(self.V))
        for bar in re.findall(r'<div class="pbar">(.*?)</div>', html):
            self.assertEqual(sum(int(x) for x in re.findall(r">(\d+)%<", bar)), 100)
        json.dumps(dashboard.clean(view.payload(fx, m)), allow_nan=False)
        self.assertEqual(report.render(m, fx).count('class="page"'), report.PAGES + 2)

    def test_live_prices_can_be_turned_off_and_are_display_only(self):
        from cqti.intelligence.market_report import load_config as market_config
        live = market_config()["live_charts"]
        self.assertEqual(set(live["symbols"]), set(CFG["assets"]))          # every market has a live symbol and a note
        self.assertTrue(all(len(x) == 2 and ":" in x[0] for x in live["symbols"].values()))
        m = {"live_charts": {**live, "symbols": {"^GSPC": live["symbols"]["^GSPC"]}}, "ahead": []}
        self.assertEqual(view.payload({"views": self.V}, m)["live"], m["live_charts"])
        self.assertEqual(view.live_symbols({}), {})
        js = "".join((Path(view.__file__).parent / "assets" / f).read_text(encoding="utf-8") for f in ("core.js", "views.js", "live.js", "app.js"))
        self.assertEqual(js.count("liveChart("), 3)                         # its definition, the Live button and the market pages
        self.assertNotRegex(js, r"https?://|wss?://")                       # addresses come only from the settings
        S = live["stream"]
        self.assertTrue(S["url"].startswith("wss://data-stream.binance.vision/"))        # the public price host, which has no accounts or orders
        self.assertTrue(set(S["symbols"]) <= set(CFG["assets"]))
        self.assertEqual(js.count(".send("), 0)                             # the page only listens
        for name in ("strip", "marketCharts", "stream", "quotes"):          # every live part checks the Settings switch
            self.assertRegex(js, rf"function {name}\([^)]*\) {{[^§]*?liveOn\(\)")

    def test_a_range_that_failed_its_test_is_not_drawn(self):
        v = json.loads(json.dumps(self.V[0], default=str), object_hook=lambda d: {int(k) if k.isdigit() else k: x for k, x in d.items()})
        full, (h, f) = view.fan_svg(v).count("opacity"), (v["main"], v["forecast"][v["main"]])
        f["publish"] = ["0.8"]
        self.assertEqual(view.fan_svg(v).count("opacity"), 1)
        self.assertGreaterEqual(full, 1)
        self.assertEqual(view.span(v, h, "0.95"), view.rp.NA)

    def test_conclusion_counts_every_market(self):
        c = ff.conclusion(self.V)
        self.assertEqual(c["headline"], "Wait on all 2 markets")
        self.assertEqual(c["supported"], 0)


if __name__ == "__main__":
    unittest.main()
