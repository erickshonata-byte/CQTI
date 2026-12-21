"""Attribution, constraints and the multi-strategy portfolio. All data SYNTHETIC and seeded."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.attribution import brinson, contribution, factor_attribution
from backtesting.portfolio_run import evaluate_portfolio, trial_records, write_portfolio_report
from backtesting.validation import Universe, buy_and_hold_weights, simulate
from cqti.config import load_config
from portfolio.backtest import allocation_path, combined_targets
from portfolio.constraints import apply_constraints, benchmark_relative, concentration
from risk.engine import RiskEngine
from strategies.base import MarketData
from strategies.registry import STRATEGIES

COLS = ["SPY", "TLT", "GLD", "IEF"]
GROUPS = {"SPY": "equity", "TLT": "rates", "IEF": "rates", "GLD": "gold"}


def market(n=700, seed=3):
    idx = pd.bdate_range("2019-01-01", periods=n, tz="UTC")
    g = np.random.default_rng(seed)
    r = g.normal(0.0004, 0.004, (n, 1)) + g.normal(0.0002, 0.008, (n, 4))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=COLS)
    op = close.shift(1).fillna(close) * (1 + g.normal(0, 0.002, (n, 4)))
    return MarketData(close=close, open=op, high=close * 1.01, low=close * 0.99,
                      volume=pd.DataFrame(1e8, index=idx, columns=COLS))


def total(r):
    return float(np.prod(1 + r) - 1)


class TestAttribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.d = load_config(), market()
        uni = Universe({c: "etf" for c in COLS})
        g = np.random.default_rng(1)
        w = pd.DataFrame(g.dirichlet(np.ones(5), 700)[:, :4], index=cls.d.close.index, columns=COLS)
        w.iloc[::7, 0] = 0.0                       # group sometimes unheld
        cls.res = simulate(w, cls.d, cls.cfg, uni)
        cls.bench = simulate(buy_and_hold_weights(cls.d), cls.d, cls.cfg, uni)

    def test_contribution_adds_up(self):
        for s in (None, self.d.close.index[300]):
            self.assertAlmostEqual(contribution(self.res, s).sum(),
                                   total(self.res.returns.loc[s:]), places=12)
        self.assertLess(contribution(self.res)["trading_costs"], 0)

    def test_brinson_adds_up_and_is_zero_against_itself(self):
        s = self.d.close.index[200]
        b = brinson(self.res, self.bench, GROUPS, s)
        self.assertAlmostEqual(b.loc["total"].sum(), total(self.res.returns.loc[s:])
                               - total(self.bench.returns.loc[s:]), places=12)
        self.assertLess(brinson(self.bench, self.bench, GROUPS).abs().to_numpy().max(), 1e-12)

    def test_factor_attribution_adds_up_and_recovers_beta(self):
        f = pd.DataFrame({"SPY": self.d.close["SPY"].pct_change()})
        t = factor_attribution(0.5 * f["SPY"] + 0.0001, f, 252)
        self.assertAlmostEqual(t.loc["SPY", "beta"], 0.5, places=10)
        self.assertAlmostEqual(t.loc["alpha", "return_ann"], 0.0252, places=10)
        self.assertAlmostEqual(t.loc["total", "return_ann"],
                               (0.5 * f["SPY"] + 0.0001).mean() * 252, places=10)


class TestConstraints(unittest.TestCase):
    def test_caps_hand_values(self):
        w = pd.Series({"SPY": 0.6, "TLT": 0.3, "IEF": 0.3, "GLD": np.nan})
        x = apply_constraints(w, max_weight=0.4, groups=GROUPS, group_caps={"rates": 0.3})
        self.assertEqual(x.round(12).to_dict(), {"SPY": 0.4, "TLT": 0.15, "IEF": 0.15, "GLD": 0.0})
        y = apply_constraints(w, max_weight=1, groups=GROUPS, group_caps={}, max_gross=0.6)
        self.assertAlmostEqual(y.abs().sum(), 0.6)

    def test_benchmark_relative(self):
        S = pd.DataFrame(np.diag([0.0001, 0.0004]), index=["A", "B"], columns=["A", "B"])
        b = pd.Series({"A": 0.5, "B": 0.5})
        self.assertEqual(benchmark_relative(b, b, S, 252)["tracking_error_ann"], 0.0)
        r = benchmark_relative(pd.Series({"A": 1.0}), b, S, 252)
        self.assertAlmostEqual(r["active_share"], 0.5)
        self.assertAlmostEqual(r["tracking_error_ann"], np.sqrt(0.25 * 0.0005 * 252))
        self.assertAlmostEqual(r["beta_to_benchmark"], 0.5 * 0.0001 / (0.25 * 0.0005))
        self.assertAlmostEqual(concentration(b, S)["effective_n"], 2.0)
        self.assertTrue(np.isnan(concentration(b * 0, S)["effective_n"]))


class TestPortfolio(unittest.TestCase):
    def test_warm_up_is_no_trade_and_allocation_is_monthly(self):
        r = market().close.pct_change().fillna(0.0)[["SPY", "TLT"]]
        a = allocation_path(r, "inverse_vol", 252, 126)
        self.assertEqual(a.iloc[:126].abs().to_numpy().max(), 0.0)
        self.assertAlmostEqual(a.iloc[-1].sum(), 1.0)
        chg = a.index[(a.diff().abs().sum(axis=1) > 0).to_numpy()]
        self.assertEqual(len({(t.year, t.month) for t in chg}), len(chg))

    def test_no_look_ahead(self):
        d, pc, cut = market(), load_config()["portfolio"], 500
        sw = {"a": pd.DataFrame(0.25, index=d.close.index, columns=COLS)}

        def run(close):
            al = allocation_path(close[["SPY"]].pct_change().fillna(0.0).rename(
                columns={"SPY": "a"}), "inverse_vol", 252, 126)
            return combined_targets(sw, al, close, pc, GROUPS, 252)
        shocked = d.close.copy()
        shocked.iloc[cut + 1:] *= np.random.default_rng(0).uniform(0.5, 2, (700 - cut - 1, 4))
        a, b = run(d.close), run(shocked)
        pd.testing.assert_frame_equal(a.iloc[:cut + 1], b.iloc[:cut + 1])
        self.assertFalse(np.allclose(a.iloc[cut + 1:], b.iloc[cut + 1:]))
        vol = np.sqrt(a.iloc[cut] @ (d.close.pct_change().iloc[cut - 62:cut + 1].cov() * 252)
                      @ a.iloc[cut])
        self.assertLessEqual(vol, pc["target_vol"] + 1e-9)

    def test_end_to_end_vetoed_without_limits(self):
        cfg = copy.deepcopy(load_config())
        cfg["backtest"]["oos_start"] = "2020-09-01"
        cfg["comparison"]["bootstrap"]["n_boot"] = 30
        cfg["portfolio"]["strategies"] = ["trend_following", "vol_managed"]
        d, uni = market(), Universe({c: "etf" for c in COLS})
        st = {"trend_following": (STRATEGIES["trend_following"](), COLS),
              "vol_managed": (STRATEGIES["vol_managed"](), ["SPY"])}
        fac = d.close[["SPY", "TLT"]].pct_change()
        res = evaluate_portfolio(st, d, cfg, uni, fac, RiskEngine(None, uni.asset_class, "none"), 0)
        again = evaluate_portfolio(st, d, cfg, uni, fac, RiskEngine(None, uni.asset_class, "none"), 0)
        self.assertEqual(res["runs"]["inverse_vol"]["sharpe_diff_ci"],
                         again["runs"]["inverse_vol"]["sharpe_diff_ci"])
        self.assertEqual(res["gated"]["no_trade_share"], 1.0)
        self.assertGreater(res["runs"]["equal"]["metrics"]["out_of_sample"]["turnover_ann"], 0)
        recs = trial_records(res, d, cfg, 252)
        self.assertEqual(len({r["trial_key"] for r in recs}), 3)
        with tempfile.TemporaryDirectory() as t:
            md = write_portfolio_report(Path(t), res, cfg, "no limits").read_text(encoding="utf-8")
        self.assertIn("NOT VALIDATED", md)


if __name__ == "__main__":
    unittest.main()
