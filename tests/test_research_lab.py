"""Research lab: strategies, allocation, contagion, valuation, thesis monitor, file readers and data repairs. SYNTHETIC inputs."""
import copy
import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT
from cqti.data.storage import weekend_bars
from cqti.intelligence import biff, desk_build, lab_build, lab_view, overview
from models import allocation, contagion, market_regimes, strategy_lab, valuation

CFG = yaml.safe_load((REPO_ROOT / "config" / "research_lab.yaml").read_text(encoding="utf-8"))
DAYS = pd.bdate_range("2013-01-01", periods=1800)


def prices(names, seed=7, n=1800, sd=.01, drift=.0002):
    """Random walks that share one common shock. SYNTHETIC."""
    g = np.random.default_rng(seed)
    e = .6 * g.normal(0, sd, (n, 1)) + .8 * g.normal(0, sd, (n, len(names))) + drift
    return pd.DataFrame(100 * np.exp(e.cumsum(0)), index=DAYS[:n], columns=names)


def small():
    """The real settings with a short bootstrap, so the checks stay quick."""
    c = copy.deepcopy(CFG)
    c["bootstrap"] = {"n": 40, "block": 21, "seed": 1}
    c["split"] = "2017-01-01"
    c["lab"] |= {"start": "2014-01-01", "styles_start": "2014-09-01", "train_years": 2}
    c["allocation"]["start"] = "2014-06-01"
    return c


BASE = prices(sorted(set(CFG["lab"]["basket"]) | set(CFG["lab"]["styles"]) | set(CFG["allocation"]["assets"])))


def signals(px):
    lab, bear = px[CFG["lab"]["basket"]], market_regimes.rules(px["SPY"])["trend"] == "Bear"
    out = {"momentum": strategy_lab.top(lab, 252, 4), "trend": strategy_lab.trend(lab, 200), "breakout": strategy_lab.breakout(lab, 55),
           "reversion": strategy_lab.reversion(lab, 2.0), "vol": strategy_lab.vol_target(lab, 21, .1), "regime": strategy_lab.regime(lab, 0.0)}
    A = CFG["allocation"]
    return out | {f"mix {n}": allocation.weights(s["kind"], px[list(A["assets"])], s, A, bear) for n, s in A["mixes"].items()}


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = signals(BASE)

    def test_no_rule_sees_the_future(self):
        cut = DAYS[1300]
        p = BASE.copy()
        p.loc[p.index > cut] *= np.linspace(1.5, .4, (p.index > cut).sum())[:, None]
        for k, w in signals(p).items():
            # the month-end rules look only at whether the month has ended, so the last day before the cut is included
            pd.testing.assert_frame_equal(w.loc[:cut], self.S[k].loc[:cut], obj=k)

    def test_long_only_without_leverage_and_cash_is_possible(self):
        for k, w in self.S.items():
            self.assertGreaterEqual(float(w.min().min()), -1e-9, k)
            self.assertLessEqual(float(w.sum(axis=1).max()), 1 + 1e-6, k)
        fall = pd.DataFrame({c: 100 * .999 ** np.arange(900) for c in CFG["lab"]["basket"]}, index=DAYS[:900])
        for w in (strategy_lab.top(fall, 252, 4), strategy_lab.trend(fall, 200), strategy_lab.breakout(fall, 55), strategy_lab.reversion(fall, 2.0), strategy_lab.regime(fall, 0.0)):
            self.assertEqual(float(w.iloc[-1].sum()), 0.0)          # NO TRADE in a steady fall

    def test_delay_and_costs_by_hand(self):
        d = DAYS[:5]
        w, r = pd.DataFrame({"A": [1.0, 1, 1, 0, 0]}, index=d), pd.DataFrame({"A": [.0, .10, .01, .02, .03]}, index=d)
        x = strategy_lab.run(w, r, .001, 2)
        np.testing.assert_allclose(x["gross"], [0, 0, .01, .02, .03])       # the 10% day after the signal is not earned
        np.testing.assert_allclose(x["net"], [0, 0, .009, .02, .03])
        x = strategy_lab.run(w, r, .001, 1)
        np.testing.assert_allclose(x["net"], [0, .099, .01, .02, -.001])

    def test_metrics_by_hand(self):
        m = strategy_lab.metrics(pd.Series([.10, -.20, .05, .30], index=DAYS[:4]))
        self.assertAlmostEqual(m["max_dd"], -.20)
        self.assertEqual(m["dd_days"], 2)
        self.assertAlmostEqual(m["es95"], .20)
        self.assertAlmostEqual(m["hit"], .75)

    def test_same_series_has_no_gap_and_a_pass_needs_every_line(self):
        r = BASE["SPY"].pct_change().dropna()
        self.assertEqual(strategy_lab.gap(r, r, {"n": 20, "block": 21, "seed": 3}), (0.0, 0.0, 0.0))
        P, good = CFG["pass"], ((.3, .1, .5), .99, (.1, .1), 1.0)
        self.assertEqual(strategy_lab.grade(*good, P)[0], "Supported")
        for i, bad in enumerate(((.3, -.01, .5), .90, (.1, -.1), .75)):
            self.assertEqual(strategy_lab.grade(*(bad if j == i else g for j, g in enumerate(good)), P)[0], "Not supported")

    def test_walk_forward_chooses_with_earlier_years_only(self):
        g = np.random.default_rng(5)
        R = pd.DataFrame(g.normal(0, .01, (1800, 3)), index=DAYS, columns=list("abc"))
        _, a = strategy_lab.walk_forward(R, 2)
        Q = R.copy()
        Q.loc[Q.index.year == a[-1]["year"], "a"] += .05
        _, b = strategy_lab.walk_forward(Q, 2)
        self.assertEqual([x["setting"] for x in a], [x["setting"] for x in b])


class Studies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C = small()
        cls.L, cls.A = strategy_lab.study(BASE, cls.C), allocation.study(BASE, cls.C)

    def test_lab_reports_every_rule_and_counts_every_variant(self):
        self.assertEqual(len(self.L["rows"]), len(self.C["lab"]["strategies"]) + 1)
        self.assertEqual(self.L["trials"], sum(len(s["grid"]) for s in self.C["lab"]["strategies"].values()) + 1)
        for x in self.L["rows"]:
            self.assertGreaterEqual(x["gross_sharpe"] + 1e-12, x["sharpe"])
            self.assertGreaterEqual(x["sharpe"] + 1e-12, x["sharpe2"])
            self.assertGreaterEqual(x["sharpe2"] + 1e-12, x["sharpe4"])

    def test_random_walks_earn_no_pass(self):
        self.assertEqual({x["grade"] for x in self.L["rows"]}, {"Not supported"})

    def test_same_input_gives_the_same_result(self):
        b = allocation.study(BASE, self.C)
        self.assertEqual([(x["name"], x["sharpe"], x["gap2"]) for x in self.A["rows"]], [(x["name"], x["sharpe"], x["gap2"]) for x in b["rows"]])

    def test_mixes_add_up(self):
        for x in self.A["rows"]:
            self.assertAlmostEqual(sum(x["weights"].values()) + x["cash"], 1, places=2, msg=x["name"])
            if x["weights"]:
                self.assertAlmostEqual(sum(x["risk"].values()), 1, places=4, msg=x["name"])
        self.assertFalse(next(x for x in self.A["rows"] if x["name"] == self.A["benchmark"])["supported"])


class Links(unittest.TestCase):
    def test_spillover_known_answers(self):
        g = np.random.default_rng(2)
        alone = contagion.spillover(g.normal(size=(6000, 4)), 10)
        np.testing.assert_allclose(alone.sum(axis=1), 1)
        self.assertLess(contagion.total(alone), 2)
        f = g.normal(size=(6000, 1))
        self.assertGreater(contagion.total(contagion.spillover(f + .05 * g.normal(size=(6000, 4)), 10)), 70)       # one force: near 75%

    def test_spillover_has_a_direction(self):
        g = np.random.default_rng(4)
        a = g.normal(size=4000)
        b = np.r_[0, .9 * a[:-1]] + .3 * g.normal(size=4000)           # the second market follows the first a day later
        m = contagion.spillover(np.column_stack([a, b]), 10)
        self.assertGreater(m[1, 0], .7)
        self.assertLess(m[0, 1], .05)

    def test_concentration_by_hand(self):
        r = pd.DataFrame(np.column_stack([np.tile([.02, -.02, .02, -.02], 375), np.tile([.01, .01, -.01, -.01], 375)]), index=DAYS[:1500], columns=["SPY", "IEF"])
        x = allocation.concentration({"SPY": .5, "IEF": .5}, r, {})
        self.assertAlmostEqual(x["rows"][0]["risk"], .8)                # variances 4 to 1, no correlation
        self.assertAlmostEqual(x["effective"], 2)


class Value(unittest.TestCase):
    def test_constant_growth_matches_the_closed_form(self):
        # with the same growth for ever, value = payout * next profit / (required - growth)
        self.assertAlmostEqual(valuation.value(10, .04, 10, .04, .09, .75), .75 * 10 * 1.04 / .05, places=8)

    def test_implied_growth_inverts_the_price(self):
        p = valuation.value(10, .083, 10, .04, .09, .75)
        self.assertAlmostEqual(valuation.implied_growth(p, 10, 10, .04, .09, .75), .083, places=6)
        self.assertIsNone(valuation.implied_growth(p, 10, 10, .09, .09, .75))
        self.assertIsNone(valuation.implied_growth(1e9, 10, 10, .04, .09, .75))

    def test_history_ignores_what_has_not_happened_yet(self):
        i = pd.date_range("1950-01-01", periods=840, freq="MS")
        g = np.random.default_rng(3)
        d = pd.DataFrame({"cape": 20 + 8 * np.sin(np.arange(840) / 40), "pe": 18 + g.normal(size=840), "ecy": .03, "real_tr": np.exp(np.cumsum(g.normal(.005, .03, 840)))}, index=i)
        x = valuation.history(d, "1990-01-01")
        self.assertEqual(x["fit"]["n"], 720)                         # the last ten years have no ten-year result
        self.assertEqual(x["fit"]["last"], str(i[719].date()))


class Files(unittest.TestCase):
    def test_xls_numbers(self):
        rec = lambda op, b: struct.pack("<HH", op, len(b)) + b  # noqa: E731
        cell = (rec(0x203, struct.pack("<HHHd", 0, 1, 0, 3.5)) + rec(0x27E, struct.pack("<HHHI", 1, 0, 0, (1234 << 2) | 3))          # 12.34 stored as an integer over 100
                + rec(0xBD, struct.pack("<HH", 2, 0) + struct.pack("<HI", 0, (7 << 2) | 2) + struct.pack("<HI", 0, (8 << 2) | 2) + struct.pack("<H", 1)) + rec(0x0A, b""))
        name = b"Data"
        head = lambda at: rec(0x85, struct.pack("<IHBB", at, 0, len(name), 0) + name) + rec(0x0A, b"")  # noqa: E731
        s = head(len(head(0))) + cell
        with mock.patch.object(biff, "stream", return_value=s):
            self.assertEqual(biff.numbers(b"", "Data"), {0: {1: 3.5}, 1: {0: 12.34}, 2: {0: 7.0, 1: 8.0}})
        self.assertRaises(ValueError, biff.stream, b"<html>not a workbook")

    def book(self, serial, flag):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("xl/workbook.xml", f"<workbook><workbookPr {flag}/></workbook>")
        rows = [["Date", "S&P 500", "T.Bond Rate", "CF (Trailing 12 month)", "ERP (T12m)"], [str(serial), "7300", "0.05", "200", "0.04"]]
        with mock.patch.object(lab_build, "xlsx_rows", return_value=rows):
            return lab_build.parse_erp(b.getvalue())

    def test_both_excel_date_systems(self):
        t = pd.Timestamp.now().normalize() - pd.Timedelta(days=20)
        self.assertEqual(self.book((t - pd.Timestamp("1904-01-01")).days, 'date1904="1"').index[0], t)
        self.assertEqual(self.book((t - pd.Timestamp("1899-12-30")).days, "").index[0], t)
        with self.assertRaises(ValueError):                          # a wrong date system shifts the file by four years
            self.book((t - pd.Timestamp("1904-01-01")).days, "")

    def test_weekend_bars_are_unfinished_sessions_except_for_crypto(self):
        d = pd.DataFrame({"ts": pd.to_datetime(["2026-12-18", "2026-12-20", "2026-12-21"], utc=True)})
        self.assertEqual(list(weekend_bars(d, "future")), [False, True, False])
        self.assertFalse(weekend_bars(d, "crypto").any())
        i = pd.to_datetime(["2026-12-18", "2026-12-19", "2026-12-20", "2026-12-21"])
        p = desk_build.prices({"long": {"close": pd.DataFrame({"GC=F": [1.0, np.nan, 2, 3], "SOL-USD": [4.0, 5, 6, 7]}, index=i)}}, {"prices": {}}, pd.Timestamp("2026-12-21 05:00", tz="UTC"))
        self.assertEqual(list(p["GC=F"].dropna()), [1.0])            # Sunday's stub and today's open session are not closes
        self.assertEqual(list(p["SOL-USD"]), [4.0, 5.0, 6.0])


class Theses(unittest.TestCase):
    MON = [{"key": "a", "name": "A", "good": 1, "step": 1.0, "dec": 1, "unit": ""}, {"key": "b", "name": "B", "good": -1, "step": 1.0, "dec": 1, "unit": ""}, {"key": "c", "name": "C", "good": 1, "step": 1.0, "dec": 1, "unit": ""}]

    def test_only_changes_that_reach_the_step_count(self):
        rows, plus, minus = lab_build.compare(self.MON, {"a": 3.0, "b": .5}, {"a": 2.0, "b": 0.0, "c": 1.0})
        self.assertEqual((plus, minus), (1, 0))
        self.assertEqual([r["effect"] for r in rows], [1, 0, None])          # a missing figure is not a zero change

    def test_status_words(self):
        J = lambda p, m, c=(): lab_build.judge(p, m, list(c), 2)[0]  # noqa: E731
        self.assertEqual([J(3, 1), J(0, 2), J(1, 1), J(1, 0), J(5, 0, [("rule", True)]), J(5, 0, [("rule", True), ("rule 2", False)])],
                         ["Strengthened", "Weakened", "Mixed", "Little changed", "Broken", "Strengthened"])

    def test_earlier_report_is_read_back_and_today_is_not_compared_with_itself(self):
        C = {"monitors": {"Oil": self.MON}, "strong": 2}
        N = {"theses": [{"name": "Oil", "final": "New view"}]}
        px = pd.DataFrame({"CL=F": np.linspace(90, 80, 100)}, index=DAYS[:100])
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "h.jsonl"
            rows = [lab_build.entry("2026-12-19", {"a": 1.0}, {"theses": [{"name": "Oil", "final": "Old view"}]}, "x"), lab_build.entry("2026-12-21", {"a": 9.0}, N, "x")]
            f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            x = lab_build.theses(C, N, {"a": 3.0}, {"a": 3.0}, px, "2026-12-21", f)
        self.assertEqual((x["previous"], x["count"]), ("2026-12-19", 1))
        r = x["rows"][0]
        self.assertEqual((r["before"]["final"], r["same"], r["since"][0]["effect"]), ("Old view", False, 1))

    def test_values_are_read_as_known_on_the_day(self):
        s = {"vix": pd.Series(range(60), index=pd.date_range("2026-10-01", periods=60), dtype=float)}
        self.assertEqual(lab_build.values(s, {}, {}, at="2026-10-10")["vix"], 9)
        self.assertEqual(lab_build.values(s, {}, {}, back=28)["vix"], 31)

    def test_every_monitor_is_complete(self):
        for name, mon in CFG["theses"]["monitors"].items():
            for x in mon:
                self.assertIn(x["good"], (1, -1), name)
                self.assertGreater(x["step"], 0, name)


class Disagreement(unittest.TestCase):
    def view(self, now):
        M = {"now": now, "base": .55}
        return {"symbol": "X", "name": "X", "main": 5, "models": {5: M}, "tests": [], "regime": {"vol": "Normal", "trend": "Bull"}, "forecast": {}}

    def row(self, now):
        with mock.patch.object(lab_build, "split_tests", return_value={}):
            return lab_build.disagreement({"views": [self.view(now)]}, {}, {}, CFG)["rows"][0]

    def test_states(self):
        up, dn = {"momentum": .65, "ma_trend": .62}, {"zscore": .45, "macro": .40}
        self.assertEqual(self.row(up | dn)["state"], "Split")
        self.assertEqual(self.row(up | {"macro": .40})["state"], "Some disagreement")
        self.assertEqual(self.row(up)["state"], "One-sided")
        self.assertEqual(self.row({"momentum": .555})["state"], "No clear view")     # half a point is not a view
        self.assertEqual(self.row({})["state"], "No data")


class Words(unittest.TestCase):
    def test_small_helpers(self):
        self.assertEqual(overview.slug("US 10-year yield"), "us-10-year-yield")
        self.assertIsNone(overview.comparable(None))
        x = lab_view.evidence("seen", "model", "reading", "none")
        for w in ("Observed", "Model output", "Our interpretation", "What it implies"):
            self.assertIn(w, x)


if __name__ == "__main__":
    unittest.main()
