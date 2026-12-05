"""Tests for the 2026-12-05 diagnostic fixes: calendar annualization, benchmark alignment,
partial sub-periods, in-progress bars, primary benchmark, sensitivity and diagnostic stats.
All data SYNTHETIC and seeded."""
import unittest

import numpy as np
import pandas as pd

from backtesting.diagnostics import drawdown_episode, hac_alpha, sharpe_difference_ci
from backtesting.report import _wf_text
from backtesting.validation import (Universe, align_benchmark_returns, buy_and_hold_weights,
                                    drop_incomplete_bars, evaluate, sensitivity_grid, simulate,
                                    subperiod_table)
from cqti.config import load_config
from cqti.research.returns import annualized_return
from strategies.base import MarketData, periods_per_year
from strategies.volatility import VolatilityManaged


def gbm(index, sigma_daily, seed, mu=0.0):
    rng = np.random.default_rng(seed)
    r = rng.normal(mu, sigma_daily, len(index))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=index)


class TestCalendarAnnualization(unittest.TestCase):
    def test_periods_per_year(self):
        self.assertEqual(periods_per_year(pd.date_range("2024-01-01", periods=30, tz="UTC")), 365)
        self.assertEqual(periods_per_year(pd.bdate_range("2024-01-01", periods=30, tz="UTC")), 252)

    def test_vol_managed_hits_target_on_365_day_calendar(self):
        idx = pd.date_range("2018-01-01", periods=1500, freq="D", tz="UTC")
        sig = 0.035                                     # ~67% annualized on 365 days (SYNTHETIC)
        px = gbm(idx, sig, seed=7, mu=0.0005).to_frame("X")
        data = MarketData(close=px)
        kw = dict(crash_filter=-10.0, band=0.0)
        w_new = VolatilityManaged(**kw).raw_weights(data)["X"].iloc[300:]
        w_old = VolatilityManaged(ppy=252, **kw).raw_weights(data)["X"].iloc[300:]
        implied = 0.12 / (sig * np.sqrt(365))
        self.assertAlmostEqual(w_new.median() / implied, 1.0, delta=0.1)
        # legacy sizing over-sizes by sqrt(365/252) ~ 1.20
        self.assertAlmostEqual((w_old / w_new).median(), np.sqrt(365 / 252), places=6)

    def test_equity_calendar_unchanged(self):
        idx = pd.bdate_range("2018-01-01", periods=600, tz="UTC")
        data = MarketData(close=gbm(idx, 0.01, seed=3).to_frame("X"))
        a = VolatilityManaged().raw_weights(data)
        b = VolatilityManaged(ppy=252).raw_weights(data)
        pd.testing.assert_frame_equal(a, b)


class TestBenchmarkAlignment(unittest.TestCase):
    def test_business_day_benchmark_on_daily_calendar(self):
        days = pd.date_range("2020-01-01", "2022-12-31", freq="D", tz="UTC")
        bdays = days[days.day_of_week < 5]
        close = gbm(bdays, 0.01, seed=11, mu=0.0004)
        aligned = align_benchmark_returns(close, days)
        own = close.pct_change().dropna()
        # every own-calendar return is kept (incl. Mondays), weekends are 0, total identical
        self.assertEqual(int((aligned.fillna(0) != 0).sum()), len(own))
        self.assertTrue((aligned[days.day_of_week >= 5].dropna() == 0).all())
        self.assertAlmostEqual(float(np.prod(1 + aligned.fillna(0)) - 1),
                               float(close.iloc[-1] / close.iloc[0] - 1), places=10)
        # annualization consistent: calendar-day CAGR (365) ~= trading-day CAGR (252)
        years = (days[-1] - days[0]).days / 365
        self.assertAlmostEqual(annualized_return(aligned.fillna(0), 365),
                               (close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1, delta=0.002)

    def test_no_extrapolation_outside_span(self):
        days = pd.date_range("2020-01-01", periods=20, freq="D", tz="UTC")
        close = gbm(days[5:15], 0.01, seed=1)
        a = align_benchmark_returns(close, days)
        self.assertTrue(a.iloc[:6].isna().all() and a.iloc[15:].isna().all())


class TestDataAndPeriods(unittest.TestCase):
    def test_drop_incomplete_bars(self):
        t = pd.date_range("2026-12-01", periods=5, freq="D", tz="UTC")
        long = pd.DataFrame({"ts": t, "available_at": t + pd.Timedelta(days=1)})
        out = drop_incomplete_bars(long, asof=pd.Timestamp("2026-12-05T04:00Z"))
        self.assertEqual(out["ts"].max(), pd.Timestamp("2026-12-04", tz="UTC"))  # final at 12-05 00:00

    def test_partial_years_labelled(self):
        cfg = load_config()
        idx = pd.date_range("2019-09-17", "2021-06-30", freq="D", tz="UTC")
        px = gbm(idx, 0.02, seed=5).to_frame("X")
        data = MarketData(close=px, open=px, volume=pd.DataFrame(1e12, index=idx, columns=["X"]))
        res = simulate(buy_and_hold_weights(data), data, cfg, Universe({"X": "crypto"}))
        sub = subperiod_table(res)
        self.assertEqual(list(sub["period"]), ["2019 (partial)", "2020", "2021 (partial)"])
        self.assertEqual(list(sub["complete"]), [False, True, False])
        self.assertEqual(sub["last_bar"].iloc[-1], "2021-06-30")

    def test_wf_not_run_text(self):
        self.assertIn("Not run", _wf_text(None))
        self.assertIn("Variants tried: **4**", _wf_text({"n_variants": 4}))


class TestPrimaryBenchmarkAndStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        idx = pd.date_range("2016-01-01", periods=1600, freq="D", tz="UTC")
        px = gbm(idx, 0.03, seed=9, mu=0.0008).to_frame("X")
        cls.data = MarketData(close=px, open=px.shift(1).fillna(px),
                              volume=pd.DataFrame(1e12, index=idx, columns=["X"]))
        cls.uni = Universe({"X": "crypto"})

    def test_primary_benchmark_same_windows_and_costs(self):
        ev = evaluate(VolatilityManaged(), self.data, self.cfg, self.uni,
                      oos_start=str(self.data.close.index[1200].date()))
        for w in ("full", "in_sample", "out_of_sample"):
            self.assertIn("primary_benchmark", ev.metrics[w])
            self.assertIn("alpha_ann", ev.metrics[w]["vs_primary"])
        self.assertTrue(ev.primary.returns.index.equals(ev.net.returns.index))
        self.assertGreater(ev.primary.costs.sum(), 0)            # entry costs are charged
        self.assertLessEqual(ev.metrics["full"]["primary_benchmark"]["stress_sharpe"],
                             ev.metrics["full"]["primary_benchmark"]["sharpe"])
        # risk-gated evaluations do not compute the primary benchmark
        self.assertIsNone(evaluate(VolatilityManaged(), self.data, self.cfg, self.uni,
                                   risk_engine=_Approve()).primary)

    def test_sensitivity_grid_training_window_only(self):
        end = self.data.close.index[999]
        sens = sensitivity_grid(VolatilityManaged, {}, {"target_vol": [0.08, 0.12]},
                                self.data, self.cfg, self.uni, end=end)
        self.assertEqual(len(sens), 2)
        self.assertEqual(list(sens["is_base"]), [False, True])
        self.assertTrue((sens["stress_sharpe"] <= sens["sharpe"] + 1e-12).all())
        # changing data after `end` must not change the table
        alt = self.data.close.copy()
        alt.iloc[1000:] *= 3.0
        d2 = MarketData(close=alt, open=alt.shift(1).fillna(alt), volume=self.data.volume)
        sens2 = sensitivity_grid(VolatilityManaged, {}, {"target_vol": [0.08, 0.12]},
                                 d2, self.cfg, self.uni, end=end)
        pd.testing.assert_frame_equal(sens, sens2)

    def test_sharpe_difference_and_hac_alpha(self):
        rng = np.random.default_rng(0)
        b = pd.Series(rng.normal(0.0005, 0.02, 1500))
        self_vs_self = sharpe_difference_ci(b, b, 365, n_boot=200)
        self.assertEqual(self_vs_self, (0.0, 0.0, 0.0))
        a = 0.5 * b + 0.001                                       # known alpha (SYNTHETIC)
        h = hac_alpha(a, b, 365)
        self.assertAlmostEqual(h["alpha_ann"], 0.365, places=6)
        self.assertAlmostEqual(h["beta"], 0.5, places=8)
        est, lo, hi = sharpe_difference_ci(a, b, 365, n_boot=300, seed=1)
        self.assertLess(lo, est)
        self.assertLess(est, hi)

    def test_drawdown_episode(self):
        nav = pd.Series([1.0, 1.2, 0.9, 1.0, 1.3],
                        index=pd.date_range("2020-01-01", periods=5, tz="UTC"))
        d = drawdown_episode(nav)
        self.assertAlmostEqual(d["max_drawdown"], 0.9 / 1.2 - 1)
        self.assertEqual((d["peak"], d["trough"], d["recovered"]),
                         ("2020-01-02", "2020-01-03", "2020-01-05"))


class _Approve:
    def review(self, ts, proposed, state):
        class D:
            action, weights, reasons = "APPROVE", proposed, []
        return D()


if __name__ == "__main__":
    unittest.main()
