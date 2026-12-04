import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.fixtures import TEST_CFG, FakeProvider, synthetic_canonical
from cqti.data.calendars import expected_sessions, session_close_utc
from cqti.data.pipeline import ingest
from cqti.data.schema import CANONICAL_COLUMNS, enforce_schema
from cqti.data.storage import Storage, wide_prices
from cqti.data.validation import validate_ohlcv

V = dict(extreme_return_threshold=0.25, stale_run_length=5, max_missing_session_ratio=0.01)


class TestCalendar(unittest.TestCase):
    def test_known_holidays_excluded(self):
        s = expected_sessions("equity", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))
        dates = {t.strftime("%Y-%m-%d") for t in s}
        for hol in ["2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
                    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25"]:
            self.assertNotIn(hol, dates)
        self.assertEqual(len(s), 252)  # NYSE 2024 had 252 full sessions
        self.assertIn("2024-03-28", dates)

    def test_saturday_new_year_not_observed_friday(self):
        s = expected_sessions("equity", pd.Timestamp("2021-12-30"), pd.Timestamp("2022-01-04"))
        self.assertIn(pd.Timestamp("2021-12-31", tz="UTC"), s)

    def test_crypto_every_day(self):
        s = expected_sessions("crypto", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-31"))
        self.assertEqual(len(s), 31)

    def test_available_at_after_close(self):
        ts = pd.Series(pd.to_datetime(["2024-07-01", "2024-12-02"], utc=True))
        av = session_close_utc(ts, "equity")
        self.assertEqual(av.iloc[0], pd.Timestamp("2024-07-01 20:00", tz="UTC"))  # EDT
        self.assertEqual(av.iloc[1], pd.Timestamp("2024-12-02 21:00", tz="UTC"))  # EST


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.df = synthetic_canonical("SYN", "2023-01-01", "2023-12-31", seed=7)

    def test_clean_passes(self):
        r = validate_ohlcv(self.df, "equity", **V)
        self.assertTrue(r.report.passed, r.report.notes)
        self.assertEqual(r.report.rows_quarantined, 0)
        self.assertEqual(r.report.missing_sessions, [])

    def test_schema_dtypes(self):
        for c, t in CANONICAL_COLUMNS.items():
            self.assertTrue(str(self.df[c].dtype).startswith(t.split("[")[0]), (c, self.df[c].dtype))
        with self.assertRaises(ValueError):
            enforce_schema(self.df.drop(columns=["close"]))

    def test_missing_ohlc_quarantined_not_filled(self):
        d = self.df.copy()
        d.loc[10, "close"] = np.nan
        r = validate_ohlcv(d, "equity", **V)
        self.assertEqual(r.report.quarantine_reasons, {"missing_ohlc": 1})
        self.assertNotIn(d.loc[10, "ts"], set(r.valid["ts"]))
        self.assertFalse(r.valid["close"].isna().any())
        # The removed bar is reported as a missing session, never filled.
        self.assertIn(d.loc[10, "ts"].strftime("%Y-%m-%d"), r.report.missing_sessions)

    def test_invalid_ohlc_and_nonpositive(self):
        d = self.df.copy()
        d.loc[5, "high"] = d.loc[5, "low"] * 0.5
        d.loc[6, "open"] = -1.0
        d.loc[7, "volume"] = -5
        r = validate_ohlcv(d, "equity", **V)
        self.assertEqual(r.report.quarantine_reasons,
                         {"invalid_ohlc": 1, "non_positive_price": 1, "negative_volume": 1})

    def test_duplicates(self):
        d = pd.concat([self.df, self.df.iloc[[3]]], ignore_index=True)        # identical
        conflict = self.df.iloc[[4]].copy()
        conflict["close"] = conflict["close"] * 1.01
        conflict["high"] = conflict[["high", "close"]].max(axis=1)
        d = pd.concat([d, conflict], ignore_index=True)                        # conflicting
        r = validate_ohlcv(d, "equity", **V)
        self.assertEqual(r.report.identical_duplicates_dropped, 1)
        self.assertEqual(r.report.quarantine_reasons, {"conflicting_duplicate_ts": 2})
        self.assertFalse(r.valid.duplicated(subset=["symbol", "ts"]).any())

    def test_missing_sessions_reported(self):
        d = self.df.drop(index=range(20, 30)).reset_index(drop=True)
        r = validate_ohlcv(d, "equity", **V)
        self.assertEqual(len(r.report.missing_sessions), 10)
        self.assertFalse(r.report.passed)  # 10/250 > 1%
        self.assertEqual(len(r.valid), len(d))  # nothing invented

    def test_flags(self):
        d = self.df.copy()
        d.loc[50, ["open", "high", "low", "close", "adj_close"]] = d.loc[49, "close"] * 1.5
        d.loc[60:65, ["open", "high", "low", "close"]] = 100.0
        d.loc[70, "adj_close"] = np.nan
        r = validate_ohlcv(d, "equity", **V)
        self.assertGreaterEqual(r.report.flags["flag_extreme_return"], 1)
        self.assertGreaterEqual(r.report.flags["flag_stale"], 1)
        self.assertEqual(r.report.flags["flag_missing_adj_close"], 1)
        self.assertEqual(r.report.rows_quarantined, 0)


class TestPipeline(unittest.TestCase):
    def test_end_to_end_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = Storage(tmp)
            prov = FakeProvider(fail={"BAD"}, empty={"EMPTY"})
            s = ingest(TEST_CFG, prov, st, {"equity": ["AAA", "BBB", "BAD", "EMPTY"]},
                       "2022-01-01", "2022-12-31")
            self.assertEqual(sorted(s.ok), ["AAA", "BBB"])
            self.assertEqual(set(s.failed), {"BAD", "EMPTY"})
            raws = list(Path(tmp, "raw").rglob("*.parquet"))
            self.assertEqual(len(raws), 2)
            man = json.loads(raws[0].with_suffix(".json").read_text())
            self.assertEqual(man["rows"], 251)  # 2022 NYSE sessions generated synthetically
            self.assertIn("sha256", man)
            long = st.read_market(["AAA", "BBB"])
            self.assertEqual(set(long["symbol"]), {"AAA", "BBB"})
            self.assertTrue((long["available_at"] > long["ts"]).all())
            self.assertEqual(str(long["ts"].dt.tz), "UTC")  # tz-aware regardless of locale
            self.assertTrue((long["ts"].dt.hour == 0).all())
            w = wide_prices(long)
            self.assertEqual(list(w.columns), ["AAA", "BBB"])
            self.assertTrue(Path(tmp, "cqti.duckdb").exists())

    def test_raw_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = Storage(tmp)
            raw = FakeProvider().fetch_ohlcv("AAA", "2022-01-01", "2022-02-01")
            st.write_raw(raw)
            with self.assertRaises(FileExistsError):
                st.write_raw(raw)


if __name__ == "__main__":
    unittest.main()
