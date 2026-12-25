"""SEC statements, second-source checks and first releases. All numbers are SYNTHETIC; nothing is downloaded."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cqti.config import REPO_ROOT, load_config
from cqti.data import crosscheck as X
from cqti.data.pipeline import ingest
from cqti.data.providers.base import RawFetch
from cqti.data.storage import Storage
from cqti.fundamentals import edgar
from cqti.fundamentals.data import ITEMS, FundamentalsStore
from tests.fixtures import FakeProvider
from tests.test_fundamentals import FakeFundamentals


def fact(end, val, filed, start=None, form="10-K"):
    return {"end": end, "val": val, "filed": filed, "form": form} | ({"start": start} if start else {})


def facts():
    """Two years. 2020 income is restated in 2022; the 2021 share count is restated for a split in 2023."""
    y20, y21 = ("2020-12-31", "2020-01-01"), ("2021-12-31", "2021-01-01")
    flow = lambda a, b: {"units": {"USD": [fact(y20[0], a, "2021-02-10", y20[1]), fact(y21[0], b, "2022-02-15", y21[1])]}}  # noqa: E731
    stock = lambda a, b, u="USD": {"units": {u: [fact(y20[0], a, "2021-02-10"), fact(y21[0], b, "2022-02-15")]}}  # noqa: E731
    g = {"Revenues": flow(1000, 1200), "NetIncomeLoss": flow(100, 130), "Assets": stock(2000, 2200), "StockholdersEquity": stock(900, 1000),
         "LongTermDebtNoncurrent": stock(300, 310), "LongTermDebtCurrent": stock(20, 30), "CommercialPaper": stock(5, 6), "PaymentsToAcquirePropertyPlantAndEquipment": flow(50, 60),
         "CommonStockSharesOutstanding": stock(100, 100, "shares")}
    g["NetIncomeLoss"]["units"]["USD"] += [fact(y20[0], 80, "2022-02-15", y20[1]), fact("2021-03-31", 9, "2021-05-01", "2021-01-01", "10-Q"), fact("2021-12-31", 33, "2022-02-15", "2021-10-01")]
    g["CommonStockSharesOutstanding"]["units"]["shares"].append(fact(y21[0], 400, "2023-02-15"))
    return {"facts": {"us-gaap": g}}


class TestEdgar(unittest.TestCase):
    def test_figures_appear_the_day_after_filing_and_restatements_later(self):
        d = edgar.parse(facts())
        self.assertTrue(edgar.annual(d, "2021-02-10").empty)
        a = edgar.annual(d, "2021-02-11")
        self.assertEqual((len(a), a["net_income"].iloc[0], str(a["available_at"].iloc[0].date())), (1, 100, "2021-02-11"))
        b = edgar.annual(d, "2022-02-16")
        self.assertEqual(list(b["net_income"]), [80, 130])                       # restated year, and no quarter mixed in
        self.assertEqual(str(b["available_at"].iloc[0].date()), "2021-02-11")

    def test_later_filings_never_change_an_earlier_view(self):
        x = facts()
        before = edgar.annual(edgar.parse(x), "2022-03-01")
        for t in x["facts"]["us-gaap"].values():
            for u in t["units"].values():
                u.append({**u[0], "val": 9e9, "filed": "2022-03-01"})
        pd.testing.assert_frame_equal(before, edgar.annual(edgar.parse(x), "2022-03-01"))

    def test_derived_items_signs_and_gaps(self):
        a = edgar.annual(edgar.parse(facts()))
        self.assertEqual(list(a.columns), [*ITEMS, "available_at"])
        self.assertEqual((a["total_debt"].iloc[-1], a["capex"].iloc[-1], a["shares"].iloc[-1]), (346, -60, 100))
        self.assertTrue(a["ebit"].isna().all() and a["gross_profit"].isna().all())   # not tagged: unknown

    def test_fill_only_gaps_and_name_them(self):
        a = edgar.annual(edgar.parse(facts()))
        o = a.copy()
        o.index = o.index + pd.Timedelta(days=3)
        o["gross_profit"], o["revenue"] = 500.0, 1.0
        f, used = edgar.fill(a, o)
        self.assertEqual((used, list(f["gross_profit"]), list(f["revenue"])), (["gross_profit"], [500, 500], [1000, 1200]))
        o.index = o.index + pd.Timedelta(days=60)
        self.assertEqual(edgar.fill(a, o)[1], [])

    def test_store_is_write_once_and_falls_back_to_yahoo(self):
        cfg = load_config()["fundamentals"]
        with tempfile.TemporaryDirectory() as t:
            FundamentalsStore(t).write(FakeFundamentals().fetch_annual("AAA"), FakeFundamentals())
            y = edgar.read_best(t, "AAA", cfg)
            self.assertEqual((y.attrs["source"], len(y)), ("Yahoo", 3))
            st, body = edgar.EdgarStore(t), json.dumps(facts()).encode()
            st.write("AAA", body, "x", "20230101T000000Z")
            with self.assertRaises(FileExistsError):
                st.write("AAA", body, "x", "20230101T000000Z")
            s = edgar.read_best(t, "AAA", cfg)
            self.assertEqual((s.attrs["source"], s["revenue"].iloc[-1]), ("SEC filings", 1200))
            self.assertIn("gross_profit", s.attrs["filled"])
            self.assertEqual(edgar.read_best(t, "AAA", cfg | {"provider": "yfinance"}).attrs["source"], "Yahoo")


class TestPage(unittest.TestCase):
    def test_company_card_names_its_source(self):
        from cqti.intelligence.brief import source_line
        s = source_line({"source": "SEC filings", "filed": "2026-02-13", "filled": ["total_debt"]})
        self.assertIn("filed on 13 February 2026", s)
        self.assertIn("total debt", s)
        self.assertIn("assumed filing dates", source_line({"source": "Yahoo", "filed": None, "filled": []}))
        self.assertEqual(source_line({}), "")


class TestCrosscheck(unittest.TestCase):
    D = pd.date_range("2024-01-02", periods=5, freq="B")

    def test_compare(self):
        a = pd.Series([100, 101, 102, 103, 110.0], self.D)
        r = X.compare(a, pd.Series([100, 101, 102, 103, 100.0], self.D), "%", 1)
        self.assertEqual((r["days"], r["over"], round(r["last_gap"], 6), r["typical"]), (5, 1, 10, 0))
        self.assertIsNone(X.compare(a, pd.Series([1.0], [pd.Timestamp("2020-01-01")]), "%", 1))

    def test_split_adjust(self):
        s = pd.Series([200, 202, 101, 102, 103.0], self.D)
        self.assertEqual(list(X.split_adjust(s, pd.Series([0, 0, 2.0, 0, 0], self.D))), [100, 101, 101, 102, 103])

    def test_silent_source_is_named_and_hides_nothing(self):
        def get(url):
            if "coinbase" in url:
                raise TimeoutError("slow")
            return "DATE,OPEN,HIGH,LOW,CLOSE\n" + "\n".join(f"{d:%m/%d/%Y},1,1,1,{15 + i}" for i, d in enumerate(self.D))
        c = {"^VIX": pd.Series([15, 16, 17, 18, 19.0], self.D.tz_localize("UTC")), "BTC-USD": pd.Series(1.0, self.D), "SPY": pd.Series(1.0, self.D)}
        rows, err = X.run(get, c, self.D[0], self.D[-1])
        self.assertEqual(([r["symbol"] for r in rows], rows[0]["over"], sorted(err)), (["^VIX"], 0, ["BTC-USD", "SPY"]))

    def test_publisher_bars_replace_only_wrong_closes(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, st, p = load_config(), Storage(t), FakeProvider()
            go = lambda **k: ingest(cfg, p, st, {"index": ["^VIX"]}, "2020-01-01", **k)  # noqa: E731
            go()
            a = st.read_market(["^VIX"])
            own = a[["ts", "open", "high", "low", "close"]].iloc[:-1].copy()                  # the last day is not published yet
            own.loc[own.index[10], ["open", "high", "low", "close"]] = [5, 7, 4, 6]
            own["DATE"] = pd.DatetimeIndex(own.pop("ts")).strftime("%m/%d/%Y")
            with tempfile.TemporaryDirectory() as t2:
                st = Storage(t2)
                go(official={"^VIX": lambda: RawFetch("cboe", "^VIX", "1d", {}, own.rename(columns=str.upper))})
                b = st.read_market(["^VIX"])
                lin = json.loads(next(Path(t2).rglob("*.lineage.json")).read_text(encoding="utf-8"))
            self.assertEqual((len(a), b["close"].iloc[10], len(lin["replaced_bars"])), (len(b), 6, 1))
            np.testing.assert_allclose(a["close"].drop(a.index[10]), b["close"].drop(b.index[10]))

            def broken():
                raise OSError("down")
            self.assertEqual(go(official={"^VIX": broken}).ok, ["^VIX"])                      # the provider's bars stay


class TestFirstRelease(unittest.TestCase):
    def test_each_month_uses_only_its_own_version(self):
        sys.path.insert(0, str(REPO_ROOT / "research" / "macro_predictors"))
        import first_release as fr
        m = pd.date_range("1997-01-01", "2000-02-01", freq="MS")
        ends = [fr.START, pd.Timestamp("2000-01-31"), pd.Timestamp("2000-02-29")]
        A = {i: {d: pd.Series(np.linspace(100, 120, len(m)), m)[m < d.replace(day=1)] for d in ends} for i in fr.IDS}
        base = fr.indicators(A)["Inflation"]
        A["CPIAUCSL"][ends[2]] = A["CPIAUCSL"][ends[2]] * np.linspace(1, 2, len(A["CPIAUCSL"][ends[2]]))   # a later revision
        new = fr.indicators(A)["Inflation"]
        pd.testing.assert_series_equal(base[:ends[1]], new[:ends[1]])
        self.assertNotAlmostEqual(base[ends[2]], new[ends[2]])


if __name__ == "__main__":
    unittest.main()
