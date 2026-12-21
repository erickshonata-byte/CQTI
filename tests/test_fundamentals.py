"""Fundamental engine. All statements are SYNTHETIC with hand-checkable numbers."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cqti.config import load_config
from cqti.data.pipeline import ingest
from cqti.data.storage import Storage
from cqti.fundamentals import analysis as an
from cqti.fundamentals import valuation as va
from cqti.fundamentals.data import FundamentalsProvider, FundamentalsStore, RawStatements
from cqti.fundamentals.report import adjust_shares, analyse, assess, render, screen, write_report
from tests.fixtures import FakeProvider

COLS = [pd.Timestamp("2021-12-31"), pd.Timestamp("2020-12-31"), pd.Timestamp("2019-12-31")]


def frames(drop=()):
    """SYNTHETIC statements, newest first as the vendor returns them."""
    inc = {"Total Revenue": [1210, 1100, 1000], "Gross Profit": [605, 528, 470],
           "Operating Income": [242, 209, 180], "EBIT": [242, 209, 180],
           "Interest Expense": [10, 10, 10], "Pretax Income": [232, 199, 170],
           "Tax Provision": [58, 49.75, 42.5], "Net Income": [174, 149.25, 127.5]}
    bal = {"Total Assets": [2000, 1900, 1800], "Current Assets": [800, 700, 600],
           "Current Liabilities": [400, 390, 380], "Common Stock Equity": [1000, 900, 800],
           "Total Liabilities Net Minority Interest": [1000, 1000, 1000],
           "Stockholders Equity": [1000, 900, 800], "Retained Earnings": [500, 450, 400],
           "Total Equity Gross Minority Interest": [1000, 900, 800],
           "Long Term Debt": [200, 210, 220], "Total Debt": [250, 260, 270],
           "Cash And Cash Equivalents": [150, 120, 100], "Ordinary Shares Number": [100, 101, 102]}
    cf = {"Operating Cash Flow": [220, 190, 160], "Capital Expenditure": [-60, -55, -50],
          "Depreciation And Amortization": [40, 38, 36], "Common Stock Dividend Paid": [-40, -35, -30]}
    mk = lambda d: pd.DataFrame({k: v for k, v in d.items() if k not in drop}, index=COLS,
                                dtype=float).T
    return {"income": mk(inc), "balance": mk(bal), "cashflow": mk(cf)}


class FakeFundamentals(FundamentalsProvider):
    name = "yfinance"          # same folder as the configured provider; data are SYNTHETIC
    license_note = "SYNTHETIC test data"

    def fetch_annual(self, symbol):
        return RawStatements(self.name, symbol, frames(), "20220601T000000Z")


def stored(tmp, symbols=("AAA",)):
    st = FundamentalsStore(tmp)
    for s in symbols:
        st.write(FakeFundamentals().fetch_annual(s), FakeFundamentals())
    return st


def f3():
    with tempfile.TemporaryDirectory() as t:
        return stored(t).read("AAA", 90)


class TestData(unittest.TestCase):
    def test_as_of_lag_and_immutability(self):
        with tempfile.TemporaryDirectory() as t:
            st = stored(t)
            self.assertEqual(len(st.read("AAA", 90)), 3)
            # FY2021 + 90 days = 2022-03-31
            self.assertEqual(st.read("AAA", 90, "2022-03-30").index[-1].year, 2020)
            self.assertEqual(st.read("AAA", 90, "2022-03-31").index[-1].year, 2021)
            self.assertTrue(st.read("ZZZ", 90).empty)
            with self.assertRaises(FileExistsError):
                st.write(FakeFundamentals().fetch_annual("AAA"), FakeFundamentals())

    def test_missing_item_stays_nan(self):
        with tempfile.TemporaryDirectory() as t:
            st = FundamentalsStore(t)
            st.write(RawStatements("yfinance", "AAA", frames(drop=("Gross Profit",)), "x"),
                     FakeFundamentals())
            f = st.read("AAA", 90)
        self.assertTrue(f["gross_profit"].isna().all())
        self.assertTrue(an.ratios(f)["gross_margin"].isna().all())
        p = an.piotroski(f)
        self.assertEqual(p["n_available"], 8)
        self.assertIsNone(p["signals"]["gross_margin_up"])

    def test_share_split_adjustment(self):
        sp = pd.Series([0.0, 4.0], index=pd.to_datetime(["2020-06-01", "2021-06-01"], utc=True))
        self.assertEqual(list(adjust_shares(f3(), sp)["shares"]), [408.0, 404.0, 100.0])


class TestAnalysis(unittest.TestCase):
    def test_hand_values_and_dupont(self):
        r = an.ratios(f3()).iloc[-1]
        self.assertAlmostEqual(r["gross_margin"], 0.5)
        self.assertAlmostEqual(r["roe"], 0.174)
        self.assertAlmostEqual(r["net_margin"] * r["asset_turnover"] * r["equity_multiplier"],
                               r["roe"], places=14)
        self.assertAlmostEqual(r["roic"], 242 * 0.75 / 1100)
        self.assertAlmostEqual(r["fcf"], 160.0)
        self.assertAlmostEqual(r["revenue_growth"], 0.10)
        self.assertAlmostEqual(r["net_debt_to_ebitda"], 100 / 282)
        self.assertAlmostEqual(r["accruals"], (174 - 220) / 1950)
        self.assertAlmostEqual(an.cagr(f3()["revenue"]), 0.10, places=3)

    def test_scores(self):
        self.assertEqual(an.piotroski(f3())["score"], 9)
        z = an.altman_z(f3().iloc[-1], 3000.0)
        self.assertAlmostEqual(z, 1.2 * .2 + 1.4 * .25 + 3.3 * .121 + 0.6 * 3 + 0.605)

    def test_negative_equity_not_meaningful(self):
        f = f3()
        f["equity"] = -1.0
        self.assertTrue(an.ratios(f)[["roe", "debt_to_equity"]].isna().all().all())


class TestValuation(unittest.TestCase):
    def setUp(self):
        self.a = load_config()["fundamentals"]["valuation"]

    def inputs(self, **k):
        return va.Inputs(**{"f": f3(), "price": 30.0, "beta": 1.0, "risk_free": 0.04,
                            "a": self.a, **k})

    def test_dcf_collapses_to_gordon(self):
        # constant growth g in every year: EV = FCFF1 / (WACC - g), whatever the horizon
        for n in (1, 5, 20):
            self.assertAlmostEqual(va.dcf_ev(100, 0.03, 0.03, 0.08, n)["ev"], 103 / 0.05, places=8)
        with self.assertRaises(ValueError):
            va.dcf_ev(100, 0.03, 0.08, 0.08, 5)

    def test_two_year_hand_value(self):
        # g: 10% then 0%: CF 110, 110; TV = 110/0.10 = 1100 at year 2
        self.assertAlmostEqual(va.dcf_ev(100, 0.10, 0.0, 0.10, 2)["ev"],
                               110 / 1.1 + (110 + 1100) / 1.21)

    def test_wacc(self):
        c = va.capital_cost(beta=1.2, risk_free=0.04, erp=0.05, debt=250, market_cap=750,
                            cost_of_debt=0.04, tax_rate=0.25)
        self.assertAlmostEqual(c["cost_of_equity"], 0.10)
        self.assertAlmostEqual(c["wacc"], 0.75 * 0.10 + 0.25 * 0.03)

    def test_scenarios_and_reverse_dcf(self):
        d = va.dcf(self.inputs())
        p = d["per_share"]
        self.assertTrue(p["bear"] < p["base"] < p["bull"])
        fair = va.dcf(self.inputs(price=p["base"]))      # WACC moves with price: re-solve
        self.assertAlmostEqual(
            (va.dcf_ev(fair["fcff0"], fair["implied_start_growth"], self.a["terminal_growth"],
                       fair["wacc"], 10)["ev"] - 250 + 150) / 100, p["base"], places=6)

    def test_not_applicable(self):
        self.assertIn("not_applicable", va.dcf(self.inputs(financial=True)))
        self.assertIn("not_applicable", va.dcf(self.inputs(beta=float("nan"))))
        self.assertIn("not_applicable", va.dcf(self.inputs(beta=-0.2)))
        f = f3()
        f["cfo"] = -10.0
        self.assertIn("not_applicable", va.dcf(self.inputs(f=f)))

    def test_justified_pb_equals_book_when_roe_is_cost_of_equity(self):
        f = f3()
        f["net_income"] = f["equity"] * 0.09            # ke = 4% + 1.0 x 5%
        v = va.justified_pb(self.inputs(f=f))
        self.assertAlmostEqual(v["per_share"]["base"], 10.0)

    def test_relative_is_leave_one_out(self):
        m = pd.DataFrame({"pe": [10.0, 20.0, 30.0, 40.0]}, index=list("ABCD"))
        r = va.relative_value(m, 3)
        self.assertAlmostEqual(r.loc["A", "pe"], 10 / 30 - 1)
        self.assertTrue(va.relative_value(m, 4).isna().all().all())


class TestScreenAndReport(unittest.TestCase):
    def test_screen_verdicts(self):
        rules = [{"metric": "roe", "op": ">=", "value": 0.1},
                 {"metric": "pe", "op": "<=", "value": 30, "skip_financial": True}]
        v = lambda m, fin=False: screen(m, rules, fin)["verdict"]
        self.assertEqual(v({"roe": 0.2, "pe": 10}), "PASS")
        self.assertEqual(v({"roe": 0.2}), "INSUFFICIENT DATA")
        self.assertEqual(v({"roe": 0.05}), "FAIL")
        self.assertEqual(v({"roe": 0.2}, True), "PASS")
        self.assertEqual(v({}, True), "INSUFFICIENT DATA")

    def test_assessment_keeps_quality_and_price_apart(self):
        rule = lambda a, r: {"area": a, "result": r}
        fc_ = load_config()["fundamentals"]
        def a(price, quality="pass", health="pass"):
            return assess({"screen": {"rules": [rule("quality", quality), rule("health", health), rule("valuation", "pass")]}, "price": price, "beta": .5,
                           "beta_raw": .2, "periods": [1] * 4, "valuation": {"per_share": {"bear": 80., "base": 100., "bull": 130.}}}, fc_)
        self.assertEqual(a(75)["overall"], "PASS")
        x = a(150)                                                   # good company, price above its own bull value
        self.assertEqual((x["quality"], x["valuation"], x["margin"], x["overall"]), ("PASS", "FAIL", "FAIL", "FAIL"))
        self.assertEqual(x["position"], "above the bull value")
        self.assertEqual((a(90)["valuation"], a(90)["margin"]), ("PASS", "FAIL"))
        self.assertEqual(a(75, health="n/a (financial)")["overall"], "INSUFFICIENT DATA")
        self.assertEqual(a(75, quality="missing")["quality"], "NOT TESTED")
        self.assertIn("Raw beta", a(75)["flags"][0])

    def test_end_to_end_and_no_future_data(self):
        cfg = copy.deepcopy(load_config())
        cfg["fundamentals"]["sector"] = {"AAA": "technology", "BBB": "financial"}
        with tempfile.TemporaryDirectory() as t:
            mk = Storage(t)
            ingest(cfg, FakeProvider(), mk, {"equity": ["AAA", "BBB"], "etf": ["SPY"]},
                   "2018-01-01", "2022-12-31")
            st = stored(t, ("AAA", "BBB"))
            res = analyse(["AAA", "BBB", "CCC"], st, mk, cfg, pd.Timestamp("2022-06-30"))
            early = analyse(["AAA"], st, mk, cfg, pd.Timestamp("2021-06-30"))["companies"]["AAA"]
            none = analyse(["AAA"], st, mk, cfg, pd.Timestamp("2019-06-30"))["companies"]["AAA"]
            md = write_report(Path(t) / "r", res, cfg).read_text(encoding="utf-8")
            self.assertTrue((Path(t) / "r" / "manifest.json").exists())
        self.assertIn("error", res["companies"]["CCC"])
        self.assertEqual(res["companies"]["BBB"]["valuation_model"], "justified P/B")
        self.assertEqual(early["periods"][-1], "2020-12-31")
        self.assertLessEqual(early["price_date"], "2021-06-30")
        self.assertIn("error", none)
        for x in ("REPORTED", "DERIVED", "ASSUMPTION", "MODEL ESTIMATE", "NO TRADE"):
            self.assertIn(x, md)
        self.assertEqual(md, render(res, cfg))


if __name__ == "__main__":
    unittest.main()
