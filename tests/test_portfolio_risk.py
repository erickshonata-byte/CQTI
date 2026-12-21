import dataclasses
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.validation import Universe, simulate
from cqti.config import REPO_ROOT, load_config, load_yaml
from portfolio import optimization as opt
from portfolio import sizing
from risk import measures, stress
from risk.engine import RiskEngine
from risk.limits import limits_from_dict, load_limits
from strategies.base import MarketData
from strategies.momentum import TimeSeriesMomentum
from tests.test_strategies import synth_prices

EXAMPLE = load_yaml(REPO_ROOT / "config" / "risk_limits.example.yaml")["limits"]


def limits(**kw):
    return limits_from_dict({**EXAMPLE, **kw})


def state(n=300, k=3, seed=0, vol=0.01, nav=None):
    rng = np.random.default_rng(seed)
    R = pd.DataFrame(rng.normal(0, vol, (n, k)), columns=[f"S{i}" for i in range(k)])
    return {"asset_returns": R, "nav": np.ones(10) if nav is None else np.asarray(nav),
            "held_weights": pd.Series(0.0, index=R.columns), "ppy": 252,
            "adv_notional": pd.Series(np.inf, index=R.columns)}


AC = {"S0": "equity", "S1": "etf", "S2": "crypto"}


class TestSizingOptimization(unittest.TestCase):
    def setUp(self):
        self.cov = pd.DataFrame(np.diag([0.04, 0.01, 0.09]), index=list("ABC"), columns=list("ABC"))

    def test_inverse_vol_and_kelly(self):
        w = sizing.inverse_volatility_weights(pd.Series({"A": 0.1, "B": 0.2, "C": np.nan}))
        self.assertAlmostEqual(w["A"], 2 / 3)
        self.assertEqual(w["C"], 0.0)
        self.assertAlmostEqual(sizing.fractional_kelly(0.08, 0.2, 0.25), 0.5)
        self.assertEqual(sizing.fractional_kelly(0.08, 0.0), 0.0)
        self.assertAlmostEqual(sizing.fixed_fractional_size(1e6, 0.01, 100, 95), 2000)

    def test_vol_target(self):
        k = sizing.volatility_target_scale(pd.Series({"A": 1.0}), self.cov, 0.1, 2.0)
        self.assertAlmostEqual(k, 0.5)

    def test_min_var_and_risk_parity(self):
        mv = opt.minimum_variance(self.cov)
        self.assertTrue(mv.ok)
        iv = (1 / np.diag(self.cov)) / (1 / np.diag(self.cov)).sum()
        np.testing.assert_allclose(mv.weights.to_numpy(), iv, atol=1e-5)
        rp = opt.risk_parity(self.cov)
        rc = opt.risk_contributions(rp.weights, self.cov)
        np.testing.assert_allclose(rc.to_numpy(), 1 / 3, atol=1e-5)

    def test_mean_variance_no_trade(self):
        res = opt.mean_variance(pd.Series({"A": -0.01, "B": -0.02, "C": 0.0}), self.cov)
        self.assertFalse(res.ok)
        self.assertTrue((res.weights == 0).all())
        bad = self.cov.copy()
        bad.iloc[0, 0] = np.nan
        self.assertFalse(opt.minimum_variance(bad).ok)
        good = opt.mean_variance(pd.Series({"A": 0.05, "B": 0.03, "C": 0.08}), self.cov,
                                 max_weight=0.6)
        self.assertTrue(good.ok)
        self.assertLessEqual(good.weights.sum(), 1 + 1e-9)
        self.assertTrue((good.weights >= -1e-9).all() and (good.weights <= 0.6 + 1e-9).all())

    def test_allocate_strategies(self):
        rng = np.random.default_rng(1)
        sr = pd.DataFrame({"a": rng.normal(0, .01, 300), "b": rng.normal(0, .02, 300),
                           "c": np.r_[np.full(250, np.nan), rng.normal(0, .01, 50)]})
        res = opt.allocate_strategies(sr)
        self.assertAlmostEqual(res.weights["a"] / res.weights["b"], 2.0, delta=0.2)
        self.assertEqual(res.weights["c"], 0.0)
        self.assertFalse(opt.allocate_strategies(sr[["c"]]).ok)


class TestMeasuresStress(unittest.TestCase):
    def test_measures(self):
        st = state()
        w = pd.Series({"S0": 0.5, "S1": 0.5, "S2": 0.0})
        v = measures.portfolio_vol_ann(w, st["asset_returns"], 252)
        self.assertAlmostEqual(v, 0.01 * np.sqrt(0.5) * np.sqrt(252), delta=0.02)
        self.assertAlmostEqual(measures.current_drawdown(np.array([1, 2, 1.5])), -0.25)
        ex = measures.exposure_report(pd.Series({"S0": 0.3, "S1": -0.2, "S2": 0.1}), AC)
        self.assertAlmostEqual(ex.loc["etf", "short"], -0.2)
        self.assertAlmostEqual(measures.concentration_hhi(pd.Series([1.0, 1.0])), 0.5)

    def test_stress(self):
        w = pd.Series({"S0": 0.5, "S1": 0.0, "S2": 0.5})
        loss = stress.hypothetical_losses(w, AC)
        self.assertAlmostEqual(loss["equity_crash"], 0.5 * 0.20 + 0.5 * 0.30)
        self.assertAlmostEqual(loss["crypto_crash"], 0.5 * 0.03 + 0.5 * 0.50)
        rep = stress.stress_report(w, state()["asset_returns"], AC, 252)
        self.assertGreater(rep["hist_worst_5d"], 0)

    def test_stress_uses_what_a_fund_holds(self):
        ac = dict.fromkeys(("SPY", "IEF", "GLD", "UUP"), "etf")
        loss = lambda s: stress.hypothetical_losses(pd.Series({s: 1.0}), ac)
        self.assertAlmostEqual(loss("SPY")["equity_crash"], .15)
        self.assertEqual(loss("IEF")["equity_crash"], 0)             # a bond fund is not a stock fund, and gets no credit as a hedge
        self.assertAlmostEqual(loss("IEF")["rate_shock"], .07)
        self.assertLess(loss("GLD")["equity_crash"], loss("SPY")["equity_crash"])
        self.assertTrue(all(g in sc for sc in stress.HYPOTHETICAL_SCENARIOS.values() for g in stress.EXPOSURE.values()))

    def test_correlation_exposure(self):
        x = np.random.default_rng(0).normal(0, .01, 2000)
        R = pd.DataFrame({"A": x, "B": x, "C": np.random.default_rng(1).normal(0, .01, 2000)})
        same = stress.correlation_exposure(pd.Series({"A": .5, "B": .5}), R, 252)
        mix = stress.correlation_exposure(pd.Series({"A": .5, "C": .5}), R, 252)
        self.assertAlmostEqual(same["vol"], same["vol_one"])
        self.assertAlmostEqual(same["adjusted_gross"], 1)
        self.assertAlmostEqual(mix["adjusted_gross"], .5 ** .5, delta=.03)
        self.assertAlmostEqual(sum(mix["share"].values()), 1)


class TestRiskEngine(unittest.TestCase):
    def test_no_limits_file_vetoes(self):
        lim, msg = load_limits(Path(tempfile.gettempdir()) / "does_not_exist_cqti.yaml")
        self.assertIsNone(lim)
        eng = RiskEngine(lim, AC, msg)
        d = eng.review("t", pd.Series({"S0": 0.1, "S1": 0, "S2": 0}), state())
        self.assertEqual(d.action, "VETO")
        self.assertTrue((d.weights == 0).all())
        self.assertIn("no risk limits", d.reasons[0])

    def test_active_limits_file_absent_in_repo(self):
        self.assertFalse((REPO_ROOT / "config" / "risk_limits.yaml").exists())
        self.assertIsNone(load_limits()[0])

    def test_no_trade_always_approved(self):
        d = RiskEngine(limits(), AC).review("t", pd.Series(0.0, index=list(AC)), state())
        self.assertEqual(d.action, "APPROVE")

    def test_within_limits_approve(self):
        d = RiskEngine(limits(), AC).review("t", pd.Series({"S0": 0.2, "S1": 0.2, "S2": 0.0}),
                                            state(vol=0.005))
        self.assertEqual(d.action, "APPROVE", d.reasons)

    def test_resize_position_and_gross(self):
        d = RiskEngine(limits(max_portfolio_vol_ann=5, max_var95_1d=1, max_es975_1d=1,
                              stress_max_loss=1, max_avg_pairwise_corr=1, asset_class_max_gross={}),
                       AC).review("t", pd.Series({"S0": 0.9, "S1": 0.9, "S2": 0.9}), state())
        self.assertEqual(d.action, "RESIZE")
        self.assertLessEqual(d.weights.abs().max(), 0.25 + 1e-12)
        self.assertLessEqual(d.weights.abs().sum(), 1.0 + 1e-12)

    def test_short_cap_and_vol_target(self):
        d = RiskEngine(limits(), AC).review("t", pd.Series({"S0": -0.2, "S1": 0.25, "S2": 0}),
                                            state(vol=0.05))
        self.assertGreaterEqual(d.weights["S0"], 0.0)
        self.assertLessEqual(d.metrics["vol_ann"], 0.15 + 1e-6)
        self.assertLessEqual(d.metrics["var95"], 0.02 + 1e-9)

    def test_drawdown_halt_and_resize(self):
        w = pd.Series({"S0": 0.2, "S1": 0.2, "S2": 0.0})
        halt = RiskEngine(limits(), AC).review("t", w, state(vol=0.005, nav=[1.0, 0.75]))
        self.assertEqual(halt.action, "VETO")
        rs = RiskEngine(limits(), AC).review("t", w, state(vol=0.005, nav=[1.0, 0.88]))
        self.assertEqual(rs.action, "RESIZE")
        self.assertAlmostEqual(rs.weights.sum(), 0.2)

    def test_missing_data_and_short_history_veto(self):
        st = state(n=30)
        d = RiskEngine(limits(), AC).review("t", pd.Series({"S0": 0.1, "S1": 0, "S2": 0}), st)
        self.assertEqual(d.action, "VETO")
        st = state()
        st["asset_returns"].iloc[:50, 0] = np.nan
        d = RiskEngine(limits(), AC).review("t", pd.Series({"S0": 0.1, "S1": 0, "S2": 0}), st)
        self.assertEqual(d.action, "VETO")

    def test_fail_closed_and_hold_option(self):
        bad = {"asset_returns": "not a frame", "nav": [1.0], "ppy": 252}
        d = RiskEngine(limits(), AC).review("t", pd.Series({"S0": 0.1, "S1": 0, "S2": 0}), bad)
        self.assertEqual(d.action, "VETO")
        st = state(n=10)
        st["held_weights"] = pd.Series({"S0": 0.05, "S1": 0.0, "S2": 0.0})
        d = RiskEngine(limits(veto_action="hold"), AC).review(
            "t", pd.Series({"S0": 0.2, "S1": 0, "S2": 0}), st)
        self.assertEqual(d.weights["S0"], 0.05)

    def test_limits_immutable_and_validated(self):
        L = limits()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            L.max_gross = 10.0
        with self.assertRaises(Exception):
            limits(max_gross=-1)
        with self.assertRaises(Exception):
            limits_from_dict({**EXAMPLE, "allow_override": True})

    def test_backtest_integration_risk_engine_binds(self):
        cfg = load_config()
        px = synth_prices(n=900, k=3, seed=31, drifts=[0.002] * 3, vols=[0.03] * 3)
        data = MarketData(close=px, open=px.shift(1).fillna(px),
                          volume=pd.DataFrame(1e9, index=px.index, columns=px.columns))
        uni = Universe({c: "equity" for c in px.columns})
        w = TimeSeriesMomentum(target_vol=0.5, max_weight=1.0).target_weights(data)
        no_limits = simulate(w, data, cfg, uni, risk_engine=RiskEngine(None, uni.asset_class))
        self.assertTrue((no_limits.weights == 0).all().all())          # VETO -> flat
        self.assertTrue((no_limits.risk_log["action"] == "VETO").all())
        tight = RiskEngine(limits(max_portfolio_vol_ann=0.10), uni.asset_class)
        res = simulate(w, data, cfg, uni, risk_engine=tight)
        free = simulate(w, data, cfg, uni)
        self.assertLess(res.weights.abs().sum(axis=1).mean(), free.weights.abs().sum(axis=1).mean())
        self.assertIn("RESIZE", set(res.risk_log["action"]))
        self.assertTrue((res.targets.abs().sum(axis=1) <= res.proposed.abs().sum(axis=1) + 1e-9).all())


if __name__ == "__main__":
    unittest.main()
