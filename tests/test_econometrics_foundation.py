"""Econometrics Phase 1 (2026-12-08): HAC policy, consolidated IC/forward returns, trial
register. Known-answer, synthetic null-size, synthetic power and reproducibility tests.

All data SYNTHETIC and seeded. Size/power acceptance bands were fixed when this file was
written, before the tests were first run; they are deliberately wide enough for Monte Carlo
noise at the stated replication counts and must not be tuned to make a failing test pass.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from backtesting.diagnostics import hac_alpha
from cqti.research import signals, stats, timeseries, trials
from cqti.research.factors import factor_regression


# ---- legacy reference implementations (verbatim logic before Phase 1) ---------------------

def legacy_hac_alpha(r, b, ppy, lags=None):
    d = pd.concat([r, b], axis=1).dropna()
    n = len(d)
    L = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    fit = sm.OLS(d.iloc[:, 0].to_numpy(), sm.add_constant(d.iloc[:, 1].to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": L})
    return {"alpha_ann": float(fit.params[0] * ppy), "alpha_t": float(fit.tvalues[0]),
            "alpha_p": float(fit.pvalues[0]), "beta": float(fit.params[1]), "hac_lags": L, "n": n}


def legacy_rank_ic(score, fwd, dates, min_names):
    out = {}
    for t in dates:
        d = pd.concat([score.loc[t], fwd.loc[t]], axis=1).dropna()
        if len(d) >= min_names and d.iloc[:, 0].nunique() > 1:
            out[t] = d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())
    return pd.Series(out, dtype=float)


def legacy_information_coefficient(scores, fwd, min_names=3):
    out = {}
    for t in scores.index:
        a, b = scores.loc[t], fwd.loc[t] if t in fwd.index else None
        if b is None:
            continue
        m = a.notna() & b.notna()
        if m.sum() >= min_names:
            out[t] = a[m].rank().corr(b[m].rank())
    return pd.Series(out, dtype=float)


def hand_newey_west_se(y, X, L):
    """Textbook Newey–West (Bartlett) sandwich, no small-sample scaling."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ beta
    g = X * u[:, None]
    S = g.T @ g
    for j in range(1, L + 1):
        w = 1.0 - j / (L + 1.0)
        G = g[j:].T @ g[:-j]
        S += w * (G + G.T)
    B = np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(B @ S @ B))


def ar1(rng, n, phi, mu=0.0, burn=200):
    e = rng.normal(size=n + burn)
    x = np.empty(n + burn)
    x[0] = e[0]
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + e[t]
    return mu + x[burn:]


# ---- known-answer tests ------------------------------------------------------------------

class TestHacKnownAnswers(unittest.TestCase):
    def test_lag_rule_values(self):
        # floor(4*(n/100)^(2/9)): n=1 -> 1.433, 50 -> 3.43, 100 -> 4, 500 -> 5.72, 1000 -> 6.67
        for n, L in [(1, 1), (50, 3), (100, 4), (500, 5), (1000, 6)]:
            self.assertEqual(stats.hac_lags(n), L, n)
        self.assertEqual(stats.hac_lags(1000, 12), 12)
        self.assertEqual(stats.hac_lags(10, 0), 0)
        for bad in (-1, 1.5):
            with self.assertRaises(ValueError):
                stats.hac_lags(100, bad)
        with self.assertRaises(ValueError):
            stats.hac_lags(0)

    def test_tiny_hand_example(self):
        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        # lags=0: S = sum e^2 = 5, Var = 5/16 -> t = 2.5/sqrt(5/16) = sqrt(20)
        t0 = stats.hac_mean_test(x, lags=0)
        self.assertAlmostEqual(t0.mean, 2.5, places=12)
        self.assertAlmostEqual(t0.t_stat, np.sqrt(20.0), places=10)
        # lags=1: S = 5 + 2*0.5*1.25 = 6.25, Var = 6.25/16 -> se 0.625 -> t = 4
        t1 = stats.hac_mean_test(x, lags=1)
        self.assertAlmostEqual(t1.t_stat, 4.0, places=10)
        self.assertEqual((t1.lags, t1.n), (1, 4))

    def test_matches_hand_coded_newey_west(self):
        rng = np.random.default_rng(7)
        n = 400
        X = np.column_stack([np.ones(n), rng.normal(size=n), ar1(rng, n, 0.6)])
        y = X @ np.array([0.1, 0.5, -0.3]) + ar1(rng, n, 0.4)
        for L in (0, 3, stats.hac_lags(n), 12):
            res, used = stats.hac_ols(y, X, L)
            self.assertEqual(used, L)
            np.testing.assert_allclose(res.bse, hand_newey_west_se(y, X, L), rtol=1e-10)

    def test_default_policy_used_everywhere(self):
        rng = np.random.default_rng(3)
        idx = pd.RangeIndex(700)
        b = pd.Series(rng.normal(0, 0.01, 700), idx)
        r = 0.0002 + 0.8 * b + pd.Series(rng.normal(0, 0.01, 700), idx)
        L = stats.hac_lags(700)
        self.assertEqual(stats.hac_mean_test(r).lags, L)
        self.assertEqual(factor_regression(r, b.to_frame("MKT")).lags, L)
        self.assertEqual(hac_alpha(r, b, 252)["hac_lags"], L)

    def test_hac_alpha_backward_compatible(self):
        rng = np.random.default_rng(11)
        idx = pd.date_range("2020-01-01", periods=900, freq="D", tz="UTC")
        b = pd.Series(rng.normal(0, 0.02, 900), idx)
        r = 0.0004 + 0.5 * b + pd.Series(ar1(rng, 900, 0.3) * 0.01, idx)
        r.iloc[[5, 50]] = np.nan
        b.iloc[[7]] = np.nan
        for lags in (None, 3):
            new, old = hac_alpha(r, b, 365, lags), legacy_hac_alpha(r, b, 365, lags)
            self.assertEqual(new.keys(), old.keys())
            for k in old:
                self.assertAlmostEqual(new[k], old[k], places=12, msg=k)

    def test_hac_alpha_is_one_factor_regression(self):
        rng = np.random.default_rng(12)
        b = pd.Series(rng.normal(0, 0.01, 500))
        r = 0.0003 + 1.2 * b + pd.Series(rng.normal(0, 0.01, 500))
        fr = factor_regression(r, b.to_frame("B"))
        a = hac_alpha(r, b, 252)
        self.assertAlmostEqual(a["alpha_ann"], fr.alpha * 252, places=14)
        self.assertAlmostEqual(a["alpha_t"], fr.alpha_t, places=12)
        self.assertAlmostEqual(a["beta"], fr.betas["B"], places=14)

    def test_factor_regression_explicit_lags_reproduces_old_default(self):
        rng = np.random.default_rng(13)
        X = pd.DataFrame(rng.normal(size=(300, 2)), columns=["F1", "F2"])
        y = 0.1 + X @ np.array([0.4, -0.2]) + pd.Series(rng.normal(size=300))
        fr = factor_regression(y, X, lags=5)
        old = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        self.assertEqual(fr.lags, 5)
        self.assertAlmostEqual(fr.alpha_t, float(old.tvalues["const"]), places=12)
        self.assertAlmostEqual(fr.beta_t["F2"], float(old.tvalues["F2"]), places=12)


class TestSignalsKnownAnswers(unittest.TestCase):
    def test_forward_returns_hand_values(self):
        px = pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]})
        f1 = signals.forward_returns(px, 1)
        np.testing.assert_allclose(f1["A"].iloc[:2], [0.1, -0.1])
        np.testing.assert_allclose(f1["B"].iloc[:2], [0.0, 0.1])
        self.assertTrue(f1.iloc[-1].isna().all())
        f2 = signals.forward_returns(px, 2)
        np.testing.assert_allclose(f2["A"].iloc[0], -0.01)
        with self.assertRaises(ValueError):
            signals.forward_returns(px, 0)

    def test_ic_perfect_reversed_and_filters(self):
        idx = pd.RangeIndex(3)
        sc = pd.DataFrame([[1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1]], index=idx, dtype=float)
        fwd = pd.DataFrame([[.1, .2, .3, .4], [.1, .2, .3, .4], [.1, .2, .3, .4]], index=idx)
        ic = signals.information_coefficient(sc, fwd, min_names=3)
        self.assertAlmostEqual(ic[0], 1.0)
        self.assertAlmostEqual(ic[1], -1.0)
        self.assertTrue(np.isnan(ic[2]))                       # constant scores: undefined
        ic2 = signals.information_coefficient(sc, fwd, min_names=3, skip_constant=True)
        self.assertEqual(list(ic2.index), [0, 1])
        self.assertEqual(len(signals.information_coefficient(sc, fwd, min_names=5)), 0)
        ic3 = signals.information_coefficient(sc, fwd, min_names=3, dates=[1, 7])
        self.assertEqual(list(ic3.index), [1])

    def test_ic_matches_both_legacy_implementations(self):
        rng = np.random.default_rng(5)
        idx = pd.date_range("2021-01-01", periods=60, freq="D", tz="UTC")
        sc = pd.DataFrame(rng.normal(size=(60, 8)), index=idx)
        fwd = pd.DataFrame(rng.normal(size=(60, 8)), index=idx)
        sc.iloc[rng.random((60, 8)) < 0.2] = np.nan
        fwd.iloc[rng.random((60, 8)) < 0.1] = np.nan
        sc.iloc[10] = 1.0                                       # constant cross-section
        sc.iloc[20, 3:] = np.nan                                # too few names
        dates = idx[::3]
        new = signals.information_coefficient(sc, fwd, 4, dates=dates, skip_constant=True)
        pd.testing.assert_series_equal(new, legacy_rank_ic(sc, fwd, dates, 4))
        pd.testing.assert_series_equal(signals.information_coefficient(sc, fwd, 4),
                                       legacy_information_coefficient(sc, fwd, 4))

    def test_comparison_duplicates_removed(self):
        import backtesting.comparison as cmp
        self.assertFalse(hasattr(cmp, "_fwd"))
        self.assertFalse(hasattr(cmp, "_rank_ic"))


# ---- synthetic null size tests (H0 true; rejection rate should be close to 5%) ------------

def rate(flags):
    return float(np.mean(flags))


class TestNullSize(unittest.TestCase):
    def test_hac_mean_iid(self):
        rej = [stats.hac_mean_test(pd.Series(np.random.default_rng(s).normal(size=500))).p_value
               < 0.05 for s in range(1000)]
        self.assertTrue(0.03 <= rate(rej) <= 0.08, rate(rej))

    def test_hac_mean_ar1(self):
        rej = [stats.hac_mean_test(pd.Series(ar1(np.random.default_rng(s), 500, 0.5))).p_value
               < 0.05 for s in range(1000)]
        self.assertTrue(0.02 <= rate(rej) <= 0.12, rate(rej))

    def test_factor_alpha_null(self):
        rej = []
        for s in range(500):
            g = np.random.default_rng(10_000 + s)
            b = pd.Series(g.normal(0, 0.01, 500))
            r = 0.7 * b + pd.Series(ar1(g, 500, 0.3) * 0.01)
            rej.append(hac_alpha(r, b, 252)["alpha_p"] < 0.05)
        self.assertTrue(0.02 <= rate(rej) <= 0.10, rate(rej))

    def test_ic_null(self):
        idx = pd.RangeIndex(120)
        rej = []
        for s in range(100):
            g = np.random.default_rng(20_000 + s)
            sc = pd.DataFrame(g.normal(size=(120, 30)), index=idx)
            fw = pd.DataFrame(g.normal(size=(120, 30)), index=idx)
            rej.append(stats.hac_mean_test(signals.information_coefficient(sc, fw)).p_value < 0.05)
        self.assertTrue(rate(rej) <= 0.12, rate(rej))

    def test_adf_random_walk(self):
        rej = [timeseries.adf_test(pd.Series(np.cumsum(np.random.default_rng(30_000 + s)
                                                        .normal(size=500))))["p_value"] < 0.05
               for s in range(300)]
        self.assertTrue(0.02 <= rate(rej) <= 0.09, rate(rej))

    def test_engle_granger_independent_walks(self):
        rej = []
        for s in range(200):
            g = np.random.default_rng(40_000 + s)
            y, x = (pd.Series(np.cumsum(g.normal(size=500))) for _ in range(2))
            rej.append(timeseries.engle_granger(y, x)["p_value"] < 0.05)
        self.assertTrue(0.01 <= rate(rej) <= 0.10, rate(rej))

    def test_variance_ratio_iid(self):
        rej = [timeseries.variance_ratio(pd.Series(np.random.default_rng(50_000 + s)
                                                   .normal(size=1000)), 5)["p_value"] < 0.05
               for s in range(500)]
        self.assertTrue(0.02 <= rate(rej) <= 0.09, rate(rej))

    def test_benjamini_hochberg_global_null(self):
        any_disc = [stats.benjamini_hochberg(np.random.default_rng(60_000 + s).random(20),
                                             q=0.10).any() for s in range(2000)]
        self.assertTrue(0.07 <= rate(any_disc) <= 0.13, rate(any_disc))


# ---- synthetic power tests (H1 true; test should usually reject) ---------------------------

class TestPower(unittest.TestCase):
    def test_hac_mean_shift_iid(self):
        rej = [stats.hac_mean_test(pd.Series(np.random.default_rng(70_000 + s)
                                             .normal(0.15, 1, 500))).p_value < 0.05
               for s in range(300)]
        self.assertGreaterEqual(rate(rej), 0.80)

    def test_hac_mean_shift_ar1(self):
        rej = [stats.hac_mean_test(pd.Series(ar1(np.random.default_rng(71_000 + s), 500, 0.5,
                                                 mu=0.3))).p_value < 0.05 for s in range(300)]
        self.assertGreaterEqual(rate(rej), 0.75)

    def test_hac_alpha_power(self):
        rej = []
        for s in range(300):
            g = np.random.default_rng(72_000 + s)
            b = pd.Series(g.normal(0, 0.01, 750))
            r = 0.001 + 0.7 * b + pd.Series(g.normal(0, 0.01, 750))
            a = hac_alpha(r, b, 252)
            rej.append(a["alpha_p"] < 0.05 and a["alpha_ann"] > 0)
        self.assertGreaterEqual(rate(rej), 0.60)

    def test_ic_power(self):
        idx = pd.RangeIndex(120)
        rej = []
        for s in range(100):
            g = np.random.default_rng(73_000 + s)
            fw = pd.DataFrame(g.normal(size=(120, 30)), index=idx)
            sc = 0.1 * fw + pd.DataFrame(g.normal(size=(120, 30)), index=idx)
            t = stats.hac_mean_test(signals.information_coefficient(sc, fw))
            rej.append(t.p_value < 0.05 and t.mean > 0)
        self.assertGreaterEqual(rate(rej), 0.90)

    def test_adf_stationary(self):
        rej = [timeseries.adf_test(pd.Series(ar1(np.random.default_rng(74_000 + s), 500,
                                                 0.9)))["p_value"] < 0.05 for s in range(200)]
        self.assertGreaterEqual(rate(rej), 0.80)

    def test_engle_granger_cointegrated(self):
        rej = []
        for s in range(100):
            g = np.random.default_rng(75_000 + s)
            x = pd.Series(np.cumsum(g.normal(size=500)))
            y = 1.0 + 0.8 * x + pd.Series(ar1(g, 500, 0.5))
            rej.append(timeseries.engle_granger(y, x)["p_value"] < 0.05)
        self.assertGreaterEqual(rate(rej), 0.90)

    def test_variance_ratio_persistent(self):
        rej = [timeseries.variance_ratio(pd.Series(ar1(np.random.default_rng(76_000 + s), 1000,
                                                       0.2)), 5)["p_value"] < 0.05
               for s in range(200)]
        self.assertGreaterEqual(rate(rej), 0.80)


# ---- reproducibility -----------------------------------------------------------------------

class TestReproducibility(unittest.TestCase):
    def test_bootstrap_seeded(self):
        r = pd.Series(np.random.default_rng(1).normal(size=300))
        a = stats.stationary_bootstrap_ci(r, np.mean, n_boot=200, seed=5)
        b = stats.stationary_bootstrap_ci(r, np.mean, n_boot=200, seed=5)
        c = stats.stationary_bootstrap_ci(r, np.mean, n_boot=200, seed=6)
        self.assertEqual(a, b)
        self.assertNotEqual(a[1:], c[1:])

    def test_hac_deterministic(self):
        r = pd.Series(np.random.default_rng(2).normal(size=500))
        self.assertEqual(stats.hac_mean_test(r), stats.hac_mean_test(r.copy()))


# ---- trial register -------------------------------------------------------------------------

def rec(sr, params=None, segment="IS 2015-01-01..2020-12-31", strategy="s1", cls=None):
    return trials.make_trial(source="test", strategy=strategy, universe=["B", "A"],
                             params=params or {"lookback": 20, "skip": 1}, segment=segment,
                             date_range=["2015-01-01", "2020-12-31"], benchmark="bh",
                             hypothesis="h", test_results={"p": 0.2}, classification=cls,
                             metrics={"sr_per_period": sr, "ppy": 252})


class TestTrialRegister(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "reg" / "register.jsonl"
        self.reg = trials.TrialRegister(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_only_and_chain(self):
        a = self.reg.append(rec(0.05, cls="REJECTED"))
        before = self.path.read_bytes()
        b = self.reg.append(rec(0.02, {"lookback": 40, "skip": 1}))
        after = self.path.read_bytes()
        self.assertTrue(after.startswith(before))            # nothing rewritten
        self.assertEqual(a["prev_hash"], trials.GENESIS)
        self.assertNotEqual(a["trial_id"], b["trial_id"])
        self.assertEqual(self.reg.verify(), (True, []))
        self.assertEqual(self.reg.read()[0]["classification"], "REJECTED")

    def test_tampering_detected_and_append_refused(self):
        for sr in (0.01, 0.02, 0.03):
            self.reg.append(rec(sr, {"lookback": int(sr * 1000), "skip": 1}))
        lines = self.path.read_text(encoding="utf-8").splitlines()
        d = json.loads(lines[1])
        d["metrics"]["sr_per_period"] = 0.9
        lines[1] = json.dumps(d, sort_keys=True, separators=(",", ":"))
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok, problems = self.reg.verify()
        self.assertFalse(ok)
        self.assertTrue(problems)
        with self.assertRaises(RuntimeError):
            self.reg.append(rec(0.04))

    def test_deleted_record_detected(self):
        for sr in (0.01, 0.02, 0.03):
            self.reg.append(rec(sr, {"lookback": int(sr * 1000), "skip": 1}))
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
        self.assertFalse(self.reg.verify()[0])

    def test_trial_key_identity(self):
        k1 = trials.trial_key("s", ["A", "B"], {"x": 1, "y": 2.0}, "IS")
        k2 = trials.trial_key("s", ["B", "A"], {"y": 2.0, "x": 1}, "IS")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, trials.trial_key("s", ["A", "B"], {"x": 1, "y": 2.0}, "OOS"))
        self.assertNotEqual(k1, trials.trial_key("s", ["A", "B"], {"x": 2, "y": 2.0}, "IS"))

    def test_reruns_not_double_counted(self):
        self.reg.append(rec(0.01))
        self.reg.append(rec(0.03))                            # same key, rerun
        self.reg.append(rec(0.02, {"lookback": 60, "skip": 1}))
        self.reg.append(rec(0.00, strategy="s2"))
        s = self.reg.multiple_testing_summary("s1", ["A", "B"])
        self.assertEqual((s["n_records"], s["n_distinct_trials"]), (4, 2))
        self.assertAlmostEqual(s["var_sr_per_period"], np.var([0.03, 0.02], ddof=1))
        self.assertEqual(self.reg.multiple_testing_summary()["n_distinct_trials"], 3)
        self.assertIn("NOT a full", s["caveat"])

    def test_validation_and_nan(self):
        with self.assertRaises(ValueError):
            trials.make_trial(source="t", strategy="s", universe=["A"], params={}, segment="IS",
                              date_range=None, benchmark=None, hypothesis="h",
                              test_results=None, metrics={"sharpe": 1.0})
        with self.assertRaises(ValueError):
            self.reg.append({"strategy": "s"})
        out = self.reg.append(rec(float("nan")))
        self.assertIsNone(out["metrics"]["sr_per_period"])
        self.assertTrue(self.reg.verify()[0])

    def test_register_dsr_matches_manual_and_penalizes_more_trials(self):
        r = pd.Series(np.random.default_rng(9).normal(0.05, 1, 500))
        srs = [0.01, 0.03, -0.02, 0.05]
        for i, sr in enumerate(srs):
            self.reg.append(rec(sr, {"lookback": 10 + i, "skip": 1}))
        d = trials.register_deflated_sharpe(r, self.reg, "s1", ["A", "B"])
        v = np.var(srs, ddof=1)
        self.assertEqual(d["n_distinct_trials"], 4)
        self.assertAlmostEqual(d["dsr_prob"], stats.deflated_sharpe_ratio(r, 4, v), places=14)
        self.assertGreater(stats.expected_max_sharpe(40, v), stats.expected_max_sharpe(4, v))
        self.assertLess(stats.deflated_sharpe_ratio(r, 40, v), d["dsr_prob"])

    def test_evaluate_run_records_without_changing_classification(self):
        from backtesting.comparison import evaluate_run
        from backtesting.validation import Universe
        from cqti.config import load_config
        from strategies.base import MarketData
        from strategies.registry import STRATEGIES

        cfg = load_config()
        cfg["comparison"]["bootstrap"] = {"n_boot": 50, "mean_block": 20}
        cfg["backtest"]["oos_start"] = "2018-06-01"
        cfg["backtest"]["walk_forward"] = {"train_bars": 300, "test_bars": 150}
        idx = pd.bdate_range("2014-01-01", periods=1400, tz="UTC")
        g = np.random.default_rng(42)
        rr = g.normal(0.0003, 0.008, (len(idx), 1)) + g.normal(0.0001, 0.006, (len(idx), 4))
        px = pd.DataFrame(100 * np.exp(np.cumsum(rr, axis=0)), index=idx,
                          columns=[f"S{i}" for i in range(4)])
        data = MarketData(close=px, open=px.shift(1).fillna(px), high=px * 1.005,
                          low=px * 0.995,
                          volume=pd.DataFrame(1e9, index=px.index, columns=px.columns))
        cls = STRATEGIES["ts_momentum"]
        scfg = {"grid": {"lookback": [126, 252]}}
        uni = Universe({c: "etf" for c in px.columns})
        plain = evaluate_run(cls, {}, scfg, data, cfg, uni, None, {"label": "SYN"}, seed=0)
        logged = evaluate_run(cls, {}, scfg, data, cfg, uni, None, {"label": "SYN"}, seed=0,
                              register=self.reg)
        self.assertEqual(plain["classification"], logged["classification"])
        self.assertEqual(plain["reasons"], logged["reasons"])
        self.assertIsNone(plain["register_dsr"])
        recs = self.reg.read()
        n_sens = len(logged["sensitivity"])
        self.assertEqual(len(recs), 2 + n_sens + 1)            # grid + sensitivity + main run
        self.assertEqual(recs[-1]["classification"], logged["classification"])
        self.assertEqual(recs[-1]["test_results"]["test"], logged["own_test"]["test"])
        self.assertTrue(self.reg.verify()[0])
        self.assertIn("family", logged["register_dsr"])
        # rerun: records appended again but distinct trials unchanged
        n_distinct = self.reg.multiple_testing_summary()["n_distinct_trials"]
        evaluate_run(cls, {}, scfg, data, cfg, uni, None, {"label": "SYN"}, seed=0,
                     register=self.reg)
        self.assertEqual(len(self.reg.read()), 2 * len(recs))
        self.assertEqual(self.reg.multiple_testing_summary()["n_distinct_trials"], n_distinct)


if __name__ == "__main__":
    unittest.main()
