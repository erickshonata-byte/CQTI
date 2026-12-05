"""Tests for the multi-strategy comparison and the ingest data guards (2026-12-05).
All data SYNTHETIC and seeded."""
import tempfile
import unittest

import numpy as np
import pandas as pd

from backtesting.comparison import classify, evaluate_run, rank_runs
from backtesting.validation import Universe
from cqti.config import load_config
from cqti.data.pipeline import ingest
from cqti.data.storage import Storage, merge_history
from strategies.base import MarketData
from strategies.registry import STRATEGIES
from tests.fixtures import FakeProvider
from tests.test_data import TEST_CFG


def frame(dates, adj, close=None):
    t = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    adj = np.asarray(adj, dtype=float)
    return pd.DataFrame({"ts": t, "close": adj if close is None else close, "adj_close": adj})


class TestMergeHistory(unittest.TestCase):
    def test_later_window_keeps_history_and_rescales_adjusted(self):
        old = frame(["2024-01-01", "2024-01-02", "2024-01-03"], [10, 11, 12])
        new = frame(["2024-01-03", "2024-01-04"], [6, 7], close=[12, 14])   # basis halved
        out, info = merge_history(old, new)
        self.assertEqual(len(out), 4)
        self.assertEqual(info["kept_rows"], 2)
        np.testing.assert_allclose(out["adj_close"], [5.0, 5.5, 6.0, 7.0])
        np.testing.assert_allclose(out["close"], [10, 11, 12, 14])      # raw never changed

    def test_full_window_replaces(self):
        old = frame(["2024-01-02", "2024-01-03"], [1, 2])
        new = frame(["2024-01-01", "2024-01-02", "2024-01-03"], [1, 1, 2])
        out, info = merge_history(old, new)
        self.assertEqual(len(out), 3)
        self.assertEqual(info["kept_rows"], 0)

    def test_window_ending_early_keeps_later_rows(self):
        old = frame(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], [10, 11, 12, 13])
        new = frame(["2024-01-02", "2024-01-03"], [22, 24])               # different basis
        out, _ = merge_history(old, new)
        self.assertEqual(len(out), 4)
        np.testing.assert_allclose(out["adj_close"], [10, 11, 12, 13])

    def test_no_overlap_refused(self):
        old = frame(["2024-01-01", "2024-01-02"], [1, 2])
        new = frame(["2024-02-01"], [3])
        with self.assertRaises(ValueError):
            merge_history(old, new)


class TestIngestGuards(unittest.TestCase):
    def test_partial_window_does_not_truncate_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = Storage(tmp)
            ingest(TEST_CFG, FakeProvider(), st, {"equity": ["AAA"]}, "2022-01-01", "2022-12-31")
            n_full = len(st.read_market(["AAA"]))
            ingest(TEST_CFG, FakeProvider(), st, {"equity": ["AAA"]}, "2022-06-01", "2022-12-31")
            long = st.read_market(["AAA"])
            self.assertEqual(len(long), n_full)
            self.assertEqual(long["ts"].min(), pd.Timestamp("2022-01-03", tz="UTC"))

    def test_in_progress_bars_not_stored(self):
        now = pd.Timestamp.now(tz="UTC")
        with tempfile.TemporaryDirectory() as tmp:
            st = Storage(tmp)
            ingest(TEST_CFG, FakeProvider(), st, {"equity": ["AAA"]},
                   str((now - pd.Timedelta(days=30)).date()),
                   str((now + pd.Timedelta(days=10)).date()))
            long = st.read_market(["AAA"])
            self.assertTrue(len(long) > 0)
            self.assertTrue((long["available_at"] <= pd.Timestamp.now(tz="UTC")).all())


class TestClassification(unittest.TestCase):
    OK = {"sharpe": 0.5, "stress_sharpe": 0.4}
    PASS = {"passed": True, "falsified": False, "test": "t"}

    def test_rules(self):
        self.assertEqual(classify(True, self.OK, 0.99, self.PASS, False)[0], "BACKTESTED")
        self.assertEqual(classify(False, self.OK, 0.99, self.PASS, False)[0], "REJECTED")
        self.assertEqual(classify(True, {"sharpe": 0.1, "stress_sharpe": -0.1}, 0.99, self.PASS,
                                  False)[0], "REJECTED")
        self.assertEqual(classify(True, self.OK, 0.99, {"passed": False, "falsified": True,
                                                       "test": "t"}, False)[0], "REJECTED")
        self.assertEqual(classify(True, self.OK, 0.90, self.PASS, False)[0],
                         "INSUFFICIENT EVIDENCE")
        self.assertEqual(classify(True, self.OK, 0.99, self.PASS, True)[0],
                         "INSUFFICIENT EVIDENCE")
        self.assertEqual(classify(True, self.OK, float("nan"), self.PASS, False)[0],
                         "INSUFFICIENT EVIDENCE")
        for args in [(True, self.OK, 0.99, self.PASS, False)]:
            self.assertNotEqual(classify(*args)[0], "VALIDATED")

    def test_ranking_is_evidence_first(self):
        def r(lbl, score, ss):
            return {"classification": lbl, "robustness": {"score": score},
                    "metrics": {"out_of_sample": {"stress_sharpe": ss}}}
        out = rank_runs([r("REJECTED", 0.9, 3.0), r("INSUFFICIENT EVIDENCE", 0.5, 0.1),
                         r("BACKTESTED", 0.2, 0.05), r("INSUFFICIENT EVIDENCE", 0.7, 0.0)])
        self.assertEqual([x["classification"] for x in out],
                         ["BACKTESTED", "INSUFFICIENT EVIDENCE", "INSUFFICIENT EVIDENCE",
                          "REJECTED"])
        self.assertEqual(out[1]["robustness"]["score"], 0.7)


class TestEvaluateRunAllStrategies(unittest.TestCase):
    """Every strategy runs end-to-end through the comparison with its own test (smoke)."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.cfg["comparison"]["bootstrap"] = {"n_boot": 50, "mean_block": 20}
        cls.cfg["backtest"]["oos_start"] = "2018-06-01"
        cls.cfg["backtest"]["walk_forward"] = {"train_bars": 300, "test_bars": 150}
        idx = pd.bdate_range("2014-01-01", periods=1400, tz="UTC")
        rng = np.random.default_rng(42)
        common = rng.normal(0.0003, 0.008, (len(idx), 1))
        r = common + rng.normal(0.0001, 0.006, (len(idx), 6))
        px = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx,
                          columns=[f"S{i}" for i in range(6)])
        cls.px = px

    def _data(self, cols):
        px = self.px[cols]
        return MarketData(close=px, open=px.shift(1).fillna(px), high=px * 1.005,
                          low=px * 0.995,
                          volume=pd.DataFrame(1e9, index=px.index, columns=px.columns))

    def test_all(self):
        cols6 = list(self.px.columns)
        for name, cls in STRATEGIES.items():
            cols = cols6[:2] if name == "pairs_stat_arb" else (
                cols6[:1] if name == "vol_managed" else cols6)
            params = {"y": cols[0], "x": cols[1]} if name == "pairs_stat_arb" else {}
            grid = {k: list(v) for k, v in
                    (self.cfg["strategies"][name].get("grid") or {}).items()}
            scfg = {"grid": {k: v[:1] + [cls(**params).p[k]] for k, v in grid.items()
                             if k in cls(**params).p}}
            data = self._data(cols)
            uni = Universe({c: "etf" for c in cols})
            res = evaluate_run(cls, params, scfg, data, self.cfg, uni, None,
                               {"label": "SYN"}, seed=0)
            self.assertIn(res["classification"], ("BACKTESTED", "INSUFFICIENT EVIDENCE",
                                                  "REJECTED"), name)
            self.assertIn("passed", res["own_test"], name)
            self.assertTrue(res["lookahead_ok"], name)
            self.assertIn("primary_benchmark", res["metrics"]["out_of_sample"], name)


if __name__ == "__main__":
    unittest.main()
