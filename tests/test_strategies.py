import unittest

import numpy as np
import pandas as pd

from strategies.base import MarketData, apply_stops, hold_between_rebalances
from strategies.registry import STRATEGIES, get_strategy

IDX = pd.bdate_range("2015-01-01", periods=1200, tz="UTC")


def synth_prices(n=1200, k=6, seed=0, drifts=None, vols=None) -> pd.DataFrame:
    """SYNTHETIC GBM close prices for k assets."""
    rng = np.random.default_rng(seed)
    drifts = np.zeros(k) if drifts is None else np.asarray(drifts)
    vols = np.full(k, 0.01) if vols is None else np.asarray(vols)
    r = rng.normal(drifts, vols, (n, k))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=IDX[:n],
                        columns=[f"S{i}" for i in range(k)])


def md(px):
    return MarketData(close=px, open=px)


DEFAULT_PARAMS = {"pairs_stat_arb": {"y": "S0", "x": "S1"}}


def make(name, **kw):
    return get_strategy(name, **{**DEFAULT_PARAMS.get(name, {}), **kw})


class TestSpecs(unittest.TestCase):
    def test_all_specs_complete(self):
        self.assertEqual(len(STRATEGIES), 7)
        for name, cls in STRATEGIES.items():
            self.assertEqual(cls.spec.missing_fields(), [], name)
            self.assertEqual(cls.spec.status, "IMPLEMENTED")
            self.assertGreaterEqual(len(cls.spec.no_trade_conditions), 2, name)

    def test_unknown_param_rejected(self):
        with self.assertRaises(ValueError):
            get_strategy("ts_momentum", lookbak=10)


class TestNoTradeAndLookahead(unittest.TestCase):
    def test_warmup_is_no_trade(self):
        px = synth_prices(n=120, seed=1, drifts=[0.002] * 6)  # shorter than every warm-up
        for name in STRATEGIES:
            w = make(name).target_weights(md(px))
            self.assertTrue((w == 0).all().all(), f"{name} traded during warm-up")

    def test_missing_close_is_no_trade(self):
        px = synth_prices(seed=2, drifts=[0.001] * 6)
        px.iloc[900, :] = np.nan
        for name in STRATEGIES:
            w = make(name).target_weights(md(px))
            self.assertTrue((w.iloc[900] == 0).all(), name)
            self.assertFalse(w.isna().any().any(), name)

    def test_no_lookahead(self):
        px = synth_prices(seed=3, drifts=[0.0005, 0.0003, -0.0002, 0.0, 0.0004, -0.0004])
        q = px.copy()
        q.iloc[1000:] *= np.exp(np.cumsum(np.random.default_rng(9).normal(0, .03, (200, 6)), axis=0))
        for name in STRATEGIES:
            a = make(name).target_weights(md(px)).iloc[:1000]
            b = make(name).target_weights(md(q)).iloc[:1000]
            pd.testing.assert_frame_equal(a, b, obj=name)

    def test_flat_noise_mostly_no_trade_for_trend(self):
        px = synth_prices(seed=4, vols=[0.0001] * 6)  # essentially flat
        w = make("ts_momentum").target_weights(md(px))
        self.assertLess((w > 0).to_numpy().mean(), 0.3)  # per-asset active share


class TestBehaviour(unittest.TestCase):
    def test_momentum_and_trend_long_in_uptrend(self):
        px = synth_prices(seed=5, drifts=[0.003] * 6)
        for name in ("ts_momentum", "trend_following", "xs_momentum", "factor_mom_lowvol"):
            w = make(name).target_weights(md(px))
            self.assertGreater(w.iloc[-1].sum(), 0, name)
            self.assertTrue((w >= 0).all().all(), f"{name} shorted while long-only")
            self.assertLessEqual(w.abs().sum(axis=1).max(), 1.0 + 1e-12)

    def test_mean_reversion_enters_after_drop(self):
        from cqti.research.regime import volatility_regime
        px = synth_prices(seed=6, vols=[0.005] * 6)
        reg = volatility_regime(px["S0"].pct_change(), 20, 252, 252)
        t0 = next(t for t in range(700, 1100) if reg.iloc[t - 1] in ("low", "normal"))
        px.iloc[t0:, 0] *= 0.95  # sudden ~5% drop while the regime was calm
        w = make("mean_reversion").target_weights(md(px))
        self.assertGreater(w.iloc[t0:t0 + 3, 0].max(), 0)
        # same drop when the prior regime is high-vol -> NO TRADE
        q = synth_prices(seed=6, vols=[0.005] * 6)
        t1 = next(t for t in range(700, 1100) if reg.iloc[t - 1] == "high")
        q.iloc[t1:, 0] *= 0.95
        self.assertEqual(make("mean_reversion").target_weights(md(q)).iloc[t1, 0], 0.0)

    def test_pairs_trade_only_when_cointegrated(self):
        rng = np.random.default_rng(7)
        x = np.cumsum(rng.normal(0, .01, 1200))
        e = np.zeros(1200)
        for t in range(1, 1200):
            e[t] = 0.8 * e[t - 1] + rng.normal(0, .01)
        y = 0.9 * x + e
        coint = pd.DataFrame({"S0": 100 * np.exp(y), "S1": 100 * np.exp(x)}, index=IDX)
        w = make("pairs_stat_arb").target_weights(md(coint))
        active = (w.abs().sum(axis=1) > 0)
        self.assertGreater(active.sum(), 10)
        legs = w[active]
        self.assertTrue((np.sign(legs["S0"]) == -np.sign(legs["S1"])).all())
        indep = synth_prices(seed=8, k=2)
        w2 = make("pairs_stat_arb").target_weights(md(indep))
        self.assertLess((w2.abs().sum(axis=1) > 0).mean(), (active.mean()))

    def test_vol_managed_cuts_exposure_in_high_vol(self):
        rng = np.random.default_rng(10)
        r = np.r_[rng.normal(0.0004, .005, 700), rng.normal(0.0004, .03, 500)]
        px = pd.DataFrame({"S0": 100 * np.exp(np.cumsum(r))}, index=IDX)
        w = make("vol_managed").target_weights(md(px))["S0"]
        self.assertGreater(w.iloc[500:700].mean(), w.iloc[900:1200].mean())
        self.assertLessEqual(w.max(), 1.0)

    def test_factor_breadth_no_trade(self):
        px = synth_prices(seed=11, k=4, drifts=[0.002] * 4)  # < min_names=5
        w = make("factor_mom_lowvol").target_weights(md(px))
        self.assertTrue((w == 0).all().all())


class TestHelpers(unittest.TestCase):
    def test_stops(self):
        idx = IDX[:6]
        w = pd.DataFrame({"A": [1.0, 1, 1, 1, 0, 1]}, index=idx)
        px = pd.DataFrame({"A": [100.0, 95, 89, 120, 120, 100]}, index=idx)
        out = apply_stops(w, px, stop_loss=0.10, take_profit=None)
        # entry 100 at t0; t2 return -11% -> stopped; stays flat while signal unchanged;
        # signal resets to 0 at t4, re-entry allowed at t5.
        self.assertEqual(out["A"].tolist(), [1.0, 1, 0, 0, 0, 1])
        tp = apply_stops(w, px, stop_loss=None, take_profit=0.15)
        self.assertEqual(tp["A"].tolist(), [1.0, 1, 1, 0, 0, 1])

    def test_hold_between_rebalances(self):
        w = pd.DataFrame({"A": [1.0, 2, 3, 4, 5]})
        self.assertEqual(hold_between_rebalances(w, 2)["A"].tolist(), [1.0, 1, 3, 3, 5])


if __name__ == "__main__":
    unittest.main()
