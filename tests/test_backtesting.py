import unittest

import numpy as np
import pandas as pd

from backtesting.costs import CostModel
from backtesting.engine import round_trips, run_backtest
from backtesting.metrics import compute_metrics, max_drawdown_and_duration, var_es
from backtesting.validation import (Universe, evaluate, lookahead_audit, param_grid,
                                    sensitivity, subperiod_table, walk_forward)
from cqti.config import load_config
from strategies.base import MarketData, Param, Strategy, StrategySpec
from strategies.momentum import TimeSeriesMomentum
from tests.test_strategies import synth_prices

IDX = pd.bdate_range("2020-01-01", periods=6, tz="UTC")


def frame(vals, cols=("A",), idx=IDX):
    return pd.DataFrame(np.array(vals, dtype=float).reshape(len(idx), len(cols)), index=idx,
                        columns=list(cols))


def zero_cost(k=1):
    return CostModel.zero(k)


class TestEngineMechanics(unittest.TestCase):
    def setUp(self):
        self.close = frame([100, 110, 121, 121, 110, 110])
        self.open = frame([100, 100, 120, 121, 121, 110])

    def test_next_open_execution_hand_calc(self):
        w = frame([1, 1, 1, 1, 1, 1])  # decided at close t0 -> fills at open t1 (=100)
        res = run_backtest(w, self.close, self.open, zero_cost(), initial_capital=1000.0)
        self.assertEqual(res.weights.iloc[0, 0], 0.0)           # nothing held on decision bar
        # t1: buy 1000 at 100 (10 units) -> close 110 -> NAV 1100
        self.assertAlmostEqual(res.nav.iloc[1], 1100.0)
        # t2: open 120 (rebalance to 100%: already 100%), close 121 -> 10*121 = 1210
        self.assertAlmostEqual(res.nav.iloc[2], 1210.0)
        self.assertAlmostEqual(res.nav.iloc[-1], 1100.0)

    def test_fixed_costs(self):
        w = frame([1, 0, 0, 0, 0, 0])
        cm = CostModel(np.array([10.0]), 0.0, 0.0, 0.0)  # 10 bps per side
        res = run_backtest(w, self.close, self.open, cm, initial_capital=1000.0)
        # buy 1000 at t1 open: cost 1.0 ; t1 close 110 -> pos 1100; sell at t2 open 120 -> 1200
        self.assertAlmostEqual(res.costs.iloc[1], 1.0)
        self.assertAlmostEqual(res.costs.iloc[2], 1.2)
        self.assertAlmostEqual(res.nav.iloc[2], 1000 - 1.0 + 200 - 1.2)
        self.assertAlmostEqual(res.turnover.iloc[1], 1.0)

    def test_missing_open_blocks_trade(self):
        o = self.open.copy()
        o.iloc[1, 0] = np.nan
        w = frame([1, 1, 1, 1, 1, 1])
        res = run_backtest(w, self.close, o, zero_cost(), initial_capital=1000.0)
        self.assertEqual(res.weights.iloc[1, 0], 0.0)
        self.assertEqual(res.meta["blocked_trades_no_open"], 1)
        self.assertGreater(res.weights.iloc[2, 0], 0)

    def test_non_tradable_forced_flat(self):
        w = frame([1, 1, 1, 1, 1, 1])
        res = run_backtest(w, self.close, self.open, zero_cost(), initial_capital=1000.0,
                           tradable={"A": False})
        self.assertTrue((res.weights == 0).all().all())
        self.assertTrue((res.nav == 1000.0).all())

    def test_adv_cap_partial_fill(self):
        vol = frame([1, 1, 1, 1, 1, 1])  # ADV notional ~ 100-120 per day
        w = frame([1, 1, 1, 1, 1, 1])
        res = run_backtest(w, self.close, self.open, zero_cost(), initial_capital=1000.0,
                           volume=vol, adv_window=1, max_adv_participation=0.5)
        self.assertGreater(res.meta["partial_fills"], 0)
        self.assertLessEqual(abs(res.trades.iloc[1, 0]), 0.5 * 100 + 1e-9)

    def test_delisting_forced_exit(self):
        c = self.close.copy()
        o = self.open.copy()
        c.iloc[4:, 0] = np.nan
        o.iloc[4:, 0] = np.nan
        w = frame([1, 1, 1, 1, 1, 1])
        res = run_backtest(w, c, o, zero_cost(), initial_capital=1000.0)
        self.assertEqual(res.meta["forced_exits"], 1)
        self.assertEqual(res.weights.iloc[-1, 0], 0.0)
        self.assertAlmostEqual(res.nav.iloc[-1], 1210.0)

    def test_no_trade_keeps_cash(self):
        res = run_backtest(frame([0] * 6), self.close, self.open,
                           CostModel(np.array([10.0]), 0.1, 50, 0.0), initial_capital=1000.0)
        self.assertTrue((res.nav == 1000.0).all())
        self.assertEqual(res.costs.sum(), 0.0)

    def test_round_trip(self):
        w = frame([1, 1, 0, 0, 0, 0])
        res = run_backtest(w, self.close, self.open, zero_cost(), initial_capital=1000.0)
        rt = round_trips(res)
        self.assertEqual(len(rt), 1)
        self.assertEqual(rt["bars"].iloc[0], 2)  # held from t1 to exit at t3 open
        self.assertAlmostEqual(rt["pnl"].iloc[0], res.nav.iloc[-1] - 1000.0)


class TestMetrics(unittest.TestCase):
    def test_drawdown_duration(self):
        mdd, dur = max_drawdown_and_duration(pd.Series([1, 2, 1, 1.5, 2.5, 2]))
        self.assertAlmostEqual(mdd, -0.5)
        self.assertEqual(dur, 2)

    def test_var_es(self):
        r = pd.Series(np.arange(-50, 50) / 1000.0)
        v, e = var_es(r, 0.95)
        self.assertAlmostEqual(v, -np.quantile(r, 0.05))
        self.assertGreaterEqual(e, v)


class _Cheater(Strategy):
    spec = StrategySpec("cheater", "x", ("x",), "x", "x", "x", "x", "x", "x", "x", "x", ("x",),
                        {"max_weight": Param(1.0, "x")})

    def raw_weights(self, data):
        return (data.close.shift(-1) > data.close).astype(float)  # peeks at tomorrow


class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        px = synth_prices(n=1200, k=3, seed=21, drifts=[0.0006, 0.0002, -0.0003])
        cls.data = MarketData(close=px, open=px.shift(1).fillna(px),
                              volume=pd.DataFrame(1e7, index=px.index, columns=px.columns))
        cls.uni = Universe({c: "etf" for c in px.columns})

    def test_evaluate_gross_net_stress_ordering(self):
        ev = evaluate(TimeSeriesMomentum(), self.data, self.cfg, self.uni,
                      oos_start=str(self.data.close.index[900].date()))
        m = ev.metrics["full"]
        self.assertGreaterEqual(m["cagr_gross"], m["cagr"])
        self.assertGreaterEqual(m["cagr"], m["stress_cagr"])
        self.assertIn("out_of_sample", ev.metrics)
        self.assertIn("NOT APPLIED", m["risk_engine"])
        for key in ("cagr", "total_return", "max_drawdown", "sharpe", "sortino", "calmar",
                    "win_rate", "profit_factor", "avg_holding_bars", "turnover_ann",
                    "no_trade_share", "var95_1d", "es95_1d"):
            self.assertIn(key, m)

    def test_reproducible(self):
        a = evaluate(TimeSeriesMomentum(), self.data, self.cfg, self.uni).net.nav
        b = evaluate(TimeSeriesMomentum(), self.data, self.cfg, self.uni).net.nav
        pd.testing.assert_series_equal(a, b)

    def test_lookahead_audit(self):
        self.assertTrue(lookahead_audit(TimeSeriesMomentum(), self.data, 900))
        self.assertFalse(lookahead_audit(_Cheater(), self.data, 900))

    def test_walk_forward_and_sensitivity(self):
        grid = param_grid({"lookback": [126, 252], "entry_t": [0.5, 1.0]})
        wf = walk_forward(TimeSeriesMomentum, grid, self.data, self.cfg, self.uni,
                          train_bars=400, test_bars=200)
        self.assertEqual(wf["n_variants"], 4)
        self.assertGreaterEqual(len(wf["folds"]), 3)
        self.assertEqual(len(wf["oos_returns"]), 1200 - 400)
        sens = sensitivity(TimeSeriesMomentum, {}, "entry_t", [0.5, 1.0, 2.0], self.data,
                           self.cfg, self.uni)
        self.assertEqual(len(sens), 3)
        # stricter entry threshold -> more NO TRADE
        self.assertTrue(sens["no_trade_share"].is_monotonic_increasing)
        self.assertGreater(len(subperiod_table(evaluate(TimeSeriesMomentum(), self.data, self.cfg,
                                                        self.uni).net)), 3)


if __name__ == "__main__":
    unittest.main()
