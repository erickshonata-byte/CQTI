"""Simulated paper ledger: hand-computed accounting on SYNTHETIC bars."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backtesting.costs import CostModel
from backtesting.engine import run_backtest
from cqti.data.calendars import next_open_utc
from execution.paper import PaperAccount, PaperError

IDX = pd.bdate_range("2024-01-01", periods=6, tz="UTC")
EARLY = pd.Timestamp("2023-12-31", tz="UTC")


def bars(close, open_=None, div=None, split=None, idx=IDX):
    f = lambda x: pd.DataFrame({"A": np.array(x, dtype=float)}, index=idx[:len(x)])
    n = len(close)
    return {"close": f(close), "open": f(open_ or close), "volume": f([1e9] * n),
            "dividends": f(div or [0] * n), "splits": f(split or [0] * n)}


def targets(*w):
    return lambda t, s: SimpleNamespace(weights=pd.Series({"A": w[IDX.get_loc(t)]}),
                                        action="APPROVE", reasons=[])


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "acct"

    def tearDown(self):
        self.tmp.cleanup()

    def acct(self):
        a = PaperAccount(self.dir)
        if not a.exists:
            a.create(1000.0, "2024-01-01", ["A"])
        return a

    def run_(self, b, d, cm=None, now=EARLY, **k):
        a = self.acct()
        n = a.advance(b, d, cm or CostModel.zero(1), 252, now, lambda t: next_open_utc(t, "etf"), **k)
        return a, n

    def csv(self, name):
        return pd.read_csv(self.dir / f"{name}.csv")

    def test_round_trip_with_costs_and_journal(self):
        cm = CostModel(np.array([10.0]), 0.0, 0.0, 0.0)           # 10 bps
        a, n = self.run_(bars([100, 110, 121, 121], [100, 100, 115, 120]), targets(1, 1, 0, 0), cm)
        # decide at 100: buy 10 units; fill at 100 (cost 1); sell 10 at 120 (cost 1.2)
        f = self.csv("fills")
        self.assertAlmostEqual(f["units"].iloc[0], 10.0)
        self.assertEqual(f["price"].iloc[0], 100.0)
        self.assertAlmostEqual(self.csv("nav")["nav"].iloc[1], 1000 - 1 + 100)
        j = self.csv("journal").iloc[0]
        self.assertEqual((j["entry_bar"], j["exit_bar"]), ("2024-01-02", "2024-01-04"))
        self.assertAlmostEqual(j["pnl_net"], self.csv("nav")["nav"].iloc[-1] - 1000, places=8)
        self.assertEqual(a.state["units"], {})
        self.assertEqual(a.check(), [])

    def test_dividend_goes_to_holder_before_open(self):
        # ex-date on bar 1 (bought at that open: no dividend) and bar 2 (held: 10 x 2)
        self.run_(bars([100, 100, 98], div=[0, 2, 2]), targets(1, 1, 1))
        self.assertEqual(self.csv("nav")["dividends"].round(9).tolist(), [0, 0, 20.0])
        self.assertAlmostEqual(self.csv("nav")["nav"].iloc[-1], 1000.0)

    def test_split_between_runs_preserves_value(self):
        self.run_(bars([100, 100, 100]), targets(1, 1, 1))
        # 4:1 split on bar 3: the vendor restates all history to the new basis
        a, _ = self.run_(bars([25, 25, 25, 25, 26], split=[0, 0, 0, 4, 0]), targets(1, 1, 1, 1, 1))
        self.assertAlmostEqual(a.state["units"]["A"], 40.0)
        self.assertAlmostEqual(self.csv("nav")["nav"].iloc[-1], 1040.0)
        self.assertEqual(a.check(), [])

    def test_revised_history_stops_the_ledger(self):
        self.run_(bars([100, 100, 100]), targets(1, 1, 1))
        before = (self.dir / "nav.csv").read_bytes()
        with self.assertRaises(PaperError):
            self.run_(bars([100, 100, 90, 91]), targets(1, 1, 1, 1))
        self.assertEqual((self.dir / "nav.csv").read_bytes(), before)

    def test_incremental_equals_one_go_and_rerun_is_noop(self):
        b, w = [100, 104, 99, 103, 107, 101], (0.5, 0.8, 0.2, 0.0, 0.6, 0.6)
        for k in (2, 3, 3, 6):
            _, n = self.run_(bars(b[:k]), targets(*w))
        one = self.csv("nav")
        _, n = self.run_(bars(b), targets(*w))
        self.assertEqual(n["nav"], 0)
        self.dir = self.dir.with_name("other")
        self.run_(bars(b), targets(*w))
        pd.testing.assert_frame_equal(one, self.csv("nav"))

    def test_short_flip_through_zero(self):
        a, _ = self.run_(bars([100, 100, 100, 90]), targets(1, -0.5, -0.5, -0.5))
        self.assertEqual(len(self.csv("journal")), 1)
        self.assertAlmostEqual(a.state["units"]["A"], -5.0)
        self.assertAlmostEqual(self.csv("nav")["nav"].iloc[-1], 1050.0)
        self.assertEqual(a.check(), [])

    def test_missing_open_cancels_and_adv_caps(self):
        b = bars([100, 100, 100, 100], [100, np.nan, 100, 100])
        self.run_(b, targets(1, 1, 1, 1))
        self.assertTrue(self.csv("fills")["status"].iloc[0].startswith("cancelled"))
        self.assertEqual(self.csv("nav")["n_positions"].tolist(), [0, 0, 1, 1])
        self.dir = self.dir.with_name("cap")
        b["volume"][:] = 10.0                                       # ADV 1000; cap 5% = 50
        self.run_(b, targets(1, 1, 1, 1), adv_window=2, max_adv=0.05)
        self.assertAlmostEqual(abs(self.csv("fills")["units"].iloc[-1]), 0.5)

    def test_late_orders_flagged(self):
        # bar Mon 1 Jan (synthetic); next expected open Tue 2 Jan 09:30 New York = 14:30 UTC
        self.assertEqual(next_open_utc(IDX[0], "etf"), pd.Timestamp("2024-01-02 14:30", tz="UTC"))
        self.run_(bars([100]), targets(1), now=pd.Timestamp("2024-01-02 14:29", tz="UTC"))
        self.assertFalse(self.csv("orders")["late"].iloc[0])
        self.dir = self.dir.with_name("late")
        self.run_(bars([100]), targets(1), now=pd.Timestamp("2024-01-02 14:31", tz="UTC"))
        self.assertTrue(self.csv("orders")["late"].iloc[0])

    def test_tampering_refused(self):
        self.run_(bars([100, 100, 100]), targets(1, 1, 1))
        d = self.csv("fills")
        d["price"] = 50.0
        d.to_csv(self.dir / "fills.csv", index=False)
        with self.assertRaises(PaperError):
            self.run_(bars([100, 100, 100, 100]), targets(1, 1, 1, 1))

    def test_close_to_backtest_engine(self):
        idx = pd.bdate_range("2022-01-03", periods=300, tz="UTC")
        g = np.random.default_rng(4)
        c = 100 * np.exp(np.cumsum(g.normal(0, 0.01, 300)))
        o = np.r_[c[0], c[:-1]] * (1 + g.normal(0, 0.002, 300))
        b = bars(list(c), list(o), idx=idx)
        w = pd.DataFrame({"A": np.repeat(g.uniform(0, 1, 30), 10)}, index=idx)
        cm = CostModel(np.array([4.0]), 0.1, 50.0, 0.0)
        a = PaperAccount(self.dir)
        a.create(1e6, "2022-01-03", ["A"])
        a.advance(b, lambda t, s: SimpleNamespace(weights=w.loc[t], action="APPROVE", reasons=[]),
                  cm, 252, EARLY, lambda t: next_open_utc(t, "etf"))
        r = run_backtest(w, b["close"], b["open"], cm, initial_capital=1e6, volume=b["volume"])
        # sizing differs by design (units fixed at the close vs weights at the open)
        self.assertLess(np.abs(self.csv("nav")["nav"].to_numpy() / r.nav.to_numpy() - 1).max(), 0.005)


if __name__ == "__main__":
    unittest.main()
