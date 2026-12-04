import tempfile
import unittest

import numpy as np
import pandas as pd

from cqti.config import load_config
from cqti.research import (bridges, covariance, factors, features, regime, returns, signals,
                           stats, timeseries)

IDX = pd.bdate_range("2020-01-01", periods=1000, tz="UTC")


def ar1(phi, n, seed, sigma=1.0):
    """SYNTHETIC AR(1)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return pd.Series(x, index=IDX[:n])


class TestReturns(unittest.TestCase):
    def test_hand_values(self):
        p = pd.Series([100.0, 110.0, 99.0])
        r = returns.simple_returns(p)
        self.assertAlmostEqual(r.iloc[1], 0.10)
        self.assertAlmostEqual(r.iloc[2], -0.10)
        self.assertAlmostEqual(returns.cumulative_return(r), -0.01)
        self.assertAlmostEqual(returns.log_returns(p).sum(), np.log(0.99))
        # 2 periods with ppy=2 -> one year: annualized == cumulative
        self.assertAlmostEqual(returns.annualized_return(r, 2), -0.01)
        dd = returns.drawdown(pd.Series([1.0, 2.0, 1.0, 3.0]))
        self.assertEqual(dd.tolist(), [0.0, 0.0, -0.5, 0.0])

    def test_gap_not_filled(self):
        p = pd.Series([100.0, np.nan, 102.0])
        r = returns.simple_returns(p)
        self.assertTrue(np.isnan(r.iloc[1]) and np.isnan(r.iloc[2]))

    def test_vol_estimators(self):
        rng = np.random.default_rng(1)
        r = pd.Series(rng.normal(0, 0.01, 5000))
        self.assertAlmostEqual(returns.annualized_volatility(r, 252), 0.01 * np.sqrt(252), delta=0.005)
        ew = returns.ewma_volatility(r, 0.94, 252)
        self.assertAlmostEqual(ew.iloc[-500:].mean(), 0.01 * np.sqrt(252), delta=0.02)
        h, l = pd.Series([11.0] * 30), pd.Series([10.0] * 30)
        pk = returns.parkinson_volatility(h, l, 20, 1).iloc[-1]
        self.assertAlmostEqual(pk, np.sqrt(np.log(1.1) ** 2 / (4 * np.log(2))))


class TestStats(unittest.TestCase):
    def test_sharpe_and_hac(self):
        rng = np.random.default_rng(2)
        r = pd.Series(rng.normal(0.001, 0.01, 4000))
        self.assertAlmostEqual(stats.sharpe_ratio(r), r.mean() / r.std(), places=12)
        t = stats.hac_mean_test(r)
        self.assertAlmostEqual(t.mean, r.mean(), places=12)
        self.assertLess(t.p_value, 0.01)
        # size under H0 across seeded zero-mean samples stays near the nominal 5%
        rej = np.mean([stats.hac_mean_test(pd.Series(np.random.default_rng(s).normal(0, .01, 1000)))
                       .p_value < 0.05 for s in range(100)])
        self.assertLess(rej, 0.12)

    def test_psr_dsr(self):
        rng = np.random.default_rng(3)
        r = pd.Series(rng.normal(0.0005, 0.01, 2000))
        psr = stats.probabilistic_sharpe_ratio(r, 0.0)
        dsr = stats.deflated_sharpe_ratio(r, n_trials=100, var_sr_trials=0.03 ** 2)
        self.assertTrue(0 <= dsr <= psr <= 1)  # more trials -> harder hurdle
        self.assertEqual(stats.expected_max_sharpe(1, 1.0), 0.0)

    def test_bootstrap_reproducible(self):
        r = pd.Series(np.random.default_rng(4).normal(0, 1, 300))
        a = stats.stationary_bootstrap_ci(r, np.mean, n_boot=200, seed=9)
        b = stats.stationary_bootstrap_ci(r, np.mean, n_boot=200, seed=9)
        self.assertEqual(a, b)
        self.assertTrue(a[1] < a[0] < a[2])

    def test_bh(self):
        m = stats.benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205], q=0.05)
        self.assertEqual(m.tolist(), [True, True] + [False] * 6)


class TestCovFactors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        f = rng.normal(0, 0.01, (2000, 1))
        self.r = pd.DataFrame(f @ np.array([[1.0, 0.5, -0.3]]) + rng.normal(0, 0.005, (2000, 3)),
                              columns=list("ABC"))
        self.f = pd.Series(f[:, 0])

    def test_cov(self):
        s = covariance.sample_cov(self.r)
        lw = covariance.ledoit_wolf_cov(self.r)
        self.assertEqual(s.shape, (3, 3))
        self.assertTrue(np.all(np.linalg.eigvalsh(lw.to_numpy()) > 0))
        c = covariance.cov_to_corr(s)
        np.testing.assert_allclose(np.diag(c), 1.0)
        np.testing.assert_allclose(c.to_numpy(), self.r.corr().to_numpy(), atol=1e-12)
        e = covariance.ewma_cov(self.r, 0.97)
        self.assertTrue(np.allclose(e, e.T))

    def test_factor_regression_recovers_beta(self):
        fr = factors.factor_regression(self.r["B"], self.f.to_frame("MKT"))
        self.assertAlmostEqual(fr.betas["MKT"], 0.5, delta=0.03)
        self.assertGreater(fr.alpha_p, 0.01)

    def test_pca(self):
        fac, load, evr = factors.pca_factors(self.r, k=2)
        self.assertGreater(evr[0], 0.6)
        self.assertEqual(load.shape, (3, 2))


class TestTimeSeries(unittest.TestCase):
    def test_stationarity(self):
        stat = ar1(0.5, 1000, 6)
        rw = ar1(1.0, 1000, 7)
        self.assertLess(timeseries.adf_test(stat)["p_value"], 0.01)
        self.assertGreater(timeseries.adf_test(rw)["p_value"], 0.05)
        self.assertGreaterEqual(timeseries.kpss_test(stat)["p_value"], 0.05)

    def test_half_life(self):
        x = ar1(0.9, 1000, 8)  # true HL = ln2/-ln0.9 ~ 6.58
        self.assertAlmostEqual(timeseries.half_life(x), np.log(2) / -np.log(0.9), delta=2.0)
        self.assertEqual(timeseries.half_life(pd.Series(np.arange(100.0) ** 2)), float("inf"))

    def test_variance_ratio(self):
        iid = pd.Series(np.random.default_rng(9).normal(0, 1, 3000))
        self.assertGreater(timeseries.variance_ratio(iid, 5)["p_value"], 0.01)
        mr = ar1(-0.3, 1000, 10)  # negatively autocorrelated returns -> VR < 1
        self.assertLess(timeseries.variance_ratio(mr, 5)["vr"], 1.0)

    def test_cointegration_and_lb(self):
        rng = np.random.default_rng(11)
        x = pd.Series(np.cumsum(rng.normal(0, 1, 1000)))
        y = 2.0 * x + ar1(0.5, 1000, 12).reset_index(drop=True)
        eg = timeseries.engle_granger(y, x)
        self.assertLess(eg["p_value"], 0.01)
        self.assertAlmostEqual(eg["hedge_ratio"], 2.0, delta=0.05)
        self.assertLess(timeseries.ljung_box(ar1(0.5, 1000, 13))["p_value"], 0.01)
        self.assertIn("p_value", timeseries.arch_lm(ar1(0.0, 1000, 14)))


class TestFeaturesSignals(unittest.TestCase):
    def test_momentum_hand(self):
        p = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(features.momentum(p, 3, 1).iloc[4], 4.0 / 2.0 - 1)

    def test_no_lookahead(self):
        """Perturbing future prices must not change past features."""
        p = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(15).normal(0, .01, 400))))
        q = p.copy()
        q.iloc[300:] *= 1.5
        for fn in (lambda s: features.momentum(s, 60, 5), lambda s: features.zscore(s, 20),
                   lambda s: features.rsi(s, 14), lambda s: features.donchian_position(s, 20),
                   lambda s: features.sma_ratio(s, 50),
                   lambda s: regime.trend_regime(s, 50)):
            pd.testing.assert_series_equal(fn(p).iloc[:300], fn(q).iloc[:300])

    def test_rsi_bounds(self):
        p = pd.Series(np.cumsum(np.random.default_rng(16).normal(0, 1, 300)) + 100)
        v = features.rsi(p).dropna()
        self.assertTrue(((v >= 0) & (v <= 100)).all())
        self.assertEqual(features.rsi(pd.Series(np.arange(1.0, 40))).iloc[-1], 100.0)

    def test_no_trade_and_lag(self):
        s = pd.Series([np.nan, 0.05, 0.5, -0.8])
        nt = signals.apply_no_trade(s, 0.1)
        self.assertEqual(nt.tolist(), [0.0, 0.0, 0.5, -0.8])
        self.assertEqual(signals.lag_for_execution(nt).tolist(), [0.0, 0.0, 0.0, 0.5])
        with self.assertRaises(ValueError):
            signals.lag_for_execution(nt, 0)

    def test_rank_and_ic(self):
        sc = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, np.nan, 1.0]], columns=list("abc"))
        rk = signals.cross_sectional_rank(sc)
        self.assertEqual(rk.iloc[0].tolist(), [-1.0, 0.0, 1.0])
        self.assertEqual(rk.iloc[1, 0], 1.0)
        ic = signals.information_coefficient(sc, sc, min_names=2)
        self.assertAlmostEqual(ic.iloc[0], 1.0)


class TestRegime(unittest.TestCase):
    def test_vol_regime_labels(self):
        rng = np.random.default_rng(17)
        r = pd.Series(np.r_[rng.normal(0, .005, 500), rng.normal(0, .03, 200)], index=IDX[:700])
        lab = regime.volatility_regime(r, 20, 250, 252)
        self.assertTrue(lab.iloc[:20].isna().all())
        self.assertEqual(lab.iloc[560], "high")

    def test_markov_filtered_causal(self):
        rng = np.random.default_rng(18)
        r = pd.Series(np.r_[rng.normal(0, .005, 400), rng.normal(0, .03, 200),
                            rng.normal(0, .005, 200)], index=IDX[:800])
        p1, info = regime.markov_switching_filtered(r, IDX[599])
        p1b, _ = regime.markov_switching_filtered(r, IDX[599])
        pd.testing.assert_frame_equal(p1, p1b)  # deterministic
        r2 = r.copy()
        r2.iloc[700:] *= 3
        p2, info2 = regime.markov_switching_filtered(r2, IDX[599])
        np.testing.assert_array_equal(info["params"], info2["params"])  # train-only fit
        pd.testing.assert_frame_equal(p1.iloc[:700], p2.iloc[:700])  # filter is causal
        self.assertGreater(p1["p_regime1"].iloc[450:600].mean(), 0.8)
        self.assertLess(info["sigma2_sorted"][0], info["sigma2_sorted"][1])


class TestBridges(unittest.TestCase):
    def test_r_ols_reconciles_with_python(self):
        cfg = load_config()
        rng = np.random.default_rng(19)
        X = pd.DataFrame(rng.normal(size=(300, 2)), columns=["x1", "x2"])
        y = pd.Series(0.5 + X["x1"] * 1.2 - X["x2"] * 0.7 + rng.normal(0, .3, 300))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = bridges.ols_crosscheck_r(cfg, y, X, tmp)
        except bridges.BridgeUnavailable as e:
            self.skipTest(str(e))
        import statsmodels.api as sm
        py = sm.OLS(y, sm.add_constant(X)).fit()
        est = out.set_index("term")["estimate"]
        se = out.set_index("term")["std_error"]
        for term in ["const", "x1", "x2"]:
            self.assertAlmostEqual(est[term], py.params[term], places=8)
            self.assertAlmostEqual(se[term], py.bse[term], places=8)

    def test_stata_skips_when_unconfigured(self):
        with self.assertRaises(bridges.BridgeUnavailable):
            bridges.run_stata_do({"tools": {"stata": None}}, "x.do", [])


if __name__ == "__main__":
    unittest.main()
