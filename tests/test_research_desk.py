"""Research desk: parsers, flows, options, regimes, simulations, stress and page chapters. SYNTHETIC inputs."""
import io
import math
import unittest
import zipfile

import numpy as np
import pandas as pd
import yaml

from cqti.config import REPO_ROOT
from cqti.intelligence import desk, desk_build, desk_data
from cqti.intelligence import desk_view as dv
from models import macro_stress as ms
from models import market_regimes as mr
from models import monte_carlo as mc

DAYS = pd.bdate_range("2012-01-02", periods=3000)
CFG = yaml.safe_load((REPO_ROOT / "config" / "research_desk.yaml").read_text(encoding="utf-8"))


def walk(n=3000, sd=.01, seed=1, drift=0.0):
    return pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, sd, n))), index=DAYS[:n])


def sheet(rows):
    """A minimal .xlsx file with inline text."""
    cell = lambda i, j, v: f'<c r="{chr(65 + j)}{i + 1}" t="inlineStr"><is><t>{v}</t></is></c>'  # noqa: E731
    body = "".join(f'<row r="{i + 1}">{"".join(cell(i, j, v) for j, v in enumerate(r) if v is not None)}</row>' for i, r in enumerate(rows))
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>')
    return b.getvalue()


class Parsers(unittest.TestCase):
    def test_fund_history_is_sorted_and_numeric(self):
        d = desk_data.parse_navhist(sheet([["Fund", "X"], ["Date", "NAV", "Shares", "Assets"], ["17-Dec-2026", "10.5", "1,000", "10500"], ["16-Dec-2026", "10", "900", "9000"], ["note"]]))
        self.assertEqual(list(d["shares"]), [900, 1000])
        self.assertTrue(d.index.is_monotonic_increasing)

    def test_empty_cells_keep_their_column(self):
        self.assertEqual(desk_data.xlsx_rows(sheet([["a", None, "c"]])), [["a", "", "c"]])

    def test_factor_file_turns_missing_codes_into_gaps(self):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("f.csv", "text\n,Mkt-RF,SMB\n20260102, 1.0, -99.99\n20260105, 0.5, 0.2\n\nCopyright")
        d = desk_data.parse_french(b.getvalue())
        self.assertEqual(len(d), 2)
        self.assertTrue(math.isnan(d.iloc[0]["SMB"]))


class Flows(unittest.TestCase):
    def test_new_shares_are_a_flow_and_a_split_is_not(self):
        i = DAYS[:4]
        d = pd.DataFrame({"nav": [10., 10., 5., 5.], "shares": [100., 110., 220., 220.], "assets": [1000., 1100., 1100., 1100.]}, index=i)
        self.assertEqual(list(desk.flow(d)), [100, 0, 0])

    def test_votes_need_evidence(self):
        a = desk.risk_appetite([], [], {"cyc_def": float("nan"), "hy_ief": 0})
        self.assertEqual((a["net"], a["word"]), (0, "No clear direction"))
        a = desk.risk_appetite([{"group": "Treasuries", "m1": 5, "assets": 100}], [], {"cyc_def": -.05, "hy_ief": -.02})
        self.assertEqual((a["net"], a["word"]), (-3, "Out of risk"))


class Options(unittest.TestCase):
    def test_volatility_is_recovered_from_prices(self):
        from scipy.stats import norm
        k, t, v, s = np.array([95., 100., 110.]), np.full(3, .1), np.array([.35, .2, .25]), 100.0
        call = np.array([False, True, True])
        a = desk.d1(s, k, t, v)
        b = a - v * np.sqrt(t)
        p = np.where(call, s * norm.cdf(a) - k * norm.cdf(b), k * norm.cdf(-b) - s * norm.cdf(-a))
        np.testing.assert_allclose(desk.implied(p, s, k, t, call), v, atol=1e-6)


class Regimes(unittest.TestCase):
    def test_rules_on_known_paths(self):
        up = pd.Series(np.linspace(100, 300, 600), index=DAYS[:600])
        self.assertEqual(mr.rules(up)["trend"].iloc[-1], "Bull")
        self.assertEqual(mr.rules(up.iloc[::-1].set_axis(up.index))["trend"].iloc[-1], "Bear")

    def test_future_prices_do_not_change_past_states(self):
        c = walk()
        end, cut = str(DAYS[1800].date()), DAYS[2500]
        e = c.copy()
        e.loc[e.index > cut] *= np.linspace(1, 3, int((e.index > cut).sum()))
        for f in (mr.rules, lambda x: mr.mixture(x, end, 3, 7), lambda x: mr.markov(x, end, 3)):
            pd.testing.assert_frame_equal(f(c).loc[:cut], f(e).loc[:cut])

    def test_transitions_and_spells(self):
        s = pd.Series(list("AAABBA"), index=DAYS[:6])
        t = mr.transitions(s, ["A", "B"])
        self.assertAlmostEqual(t.loc["A", "B"], 1 / 3)
        self.assertEqual([x["days"] for x in mr.spells(s, "2000")], [3, 2, 1])
        self.assertEqual(mr.durations(s), {"A": 3, "B": 2})

    def test_rule_acts_the_day_after_the_signal(self):
        r = pd.Series([.01, -.5, .01, .02] * 100, index=DAYS[:400])
        same_day = r < -.1                                 # a signal from the crash day itself cannot avoid that day
        t = mr.overlay_test(r, same_day, 0, "2000", 50, 10, 1)
        self.assertAlmostEqual(t["dd_rule"], t["dd_hold"], places=1)
        never = mr.overlay_test(r, same_day & False, 0, "2000", 50, 10, 1)
        self.assertEqual((never["gap"], never["switches"]), (0, 0))


class MonteCarlo(unittest.TestCase):
    cfg = CFG["monte_carlo"] | {"paths": 4000}

    def test_ranges_match_theory_and_have_no_drift(self):
        r = np.random.default_rng(3).normal(.002, .01, 2000)
        for m in mc.METHODS:
            s = mc.summary(mc.paths(r, 21, 20000, m, self.cfg, np.random.default_rng(1)))
            self.assertAlmostEqual(s["p95"], math.expm1(1.645 * .01 * 21 ** .5), delta=.018, msg=m)
            self.assertAlmostEqual(s["p50"], 0, delta=.004, msg=m)
            self.assertLessEqual(s["es95"], s["p5"])
            self.assertLessEqual(s["drawdown"], 0)

    def test_same_seed_same_result(self):
        r = np.diff(np.log(walk()))
        a, b = (mc.paths(r, 5, 100, "block", self.cfg, np.random.default_rng(5)) for _ in range(2))
        np.testing.assert_array_equal(a, b)

    def test_replay_holds_close_to_its_rate(self):
        r = pd.Series(np.random.default_rng(8).normal(0, .01, 3000), index=DAYS)
        x = mc.replay(r, 5, "normal", self.cfg | {"replay": {"start": "2015-01-01", "step": 5, "paths": 400}})
        self.assertGreater(x["n"], 300)
        self.assertAlmostEqual(x["inside"], .9, delta=.06)


class Stress(unittest.TestCase):
    def test_sensitivities_are_recovered_and_added_up(self):
        g = np.random.default_rng(2)
        D = pd.DataFrame(g.normal(size=(300, 2)), columns=["stocks", "oil"], index=pd.date_range("2018", periods=300, freq="W-FRI"))
        y = 1.5 * D["stocks"] - .5 * D["oil"] + g.normal(0, .01, 300)
        f = ms.betas(y, D, ("stocks", "oil"))
        self.assertAlmostEqual(f["b"]["stocks"], 1.5, places=2)
        self.assertAlmostEqual(ms.impact(f, {"stocks": -10, "oil": 20, "crypto": 5})["move"], -25, places=0)
        self.assertEqual(ms.betas(y.iloc[:30], D, ("stocks",)), {})

    def test_episode_is_the_observed_change(self):
        c = pd.DataFrame({"A": [100., 90., 45.]}, index=DAYS[:3])
        self.assertAlmostEqual(ms.episode(c, str(DAYS[0].date()), str(DAYS[2].date()))["A"], -55)


class Accuracy(unittest.TestCase):
    def test_counts_and_open_forecasts(self):
        z = desk.accuracy([])
        self.assertEqual(z["n"], 0)

    def test_confusion_figures(self):
        f = desk._f1(6, 2, 4)
        self.assertAlmostEqual(f["precision"], .75)
        self.assertAlmostEqual(f["recall"], .6)
        self.assertAlmostEqual(f["f1"], 2 * .75 * .6 / 1.35)


class Pages(unittest.TestCase):
    """Every chapter must say what is missing and must not fail or invent a number."""
    R = {"errors": {"chapter breadth": "down <b>"}, "cfg": CFG, "raw": {}, "accuracy": desk.accuracy([]), "models": [], "halves": None}

    def test_chapters_without_data(self):
        T, C = (lambda x: x), {}
        for h in (dv.breadth(self.R, C), dv.relations(self.R, {}, C), dv.volatility(self.R, {}, T, C), dv.sectors(self.R, {}, T), dv.earnings(self.R, {}, T), dv.factors(self.R, C),
                  dv.regimes(self.R, {}), dv.simulations(self.R), dv.stress(self.R), dv.attribution(self.R, {})):
            self.assertIn("missing today", h)
            self.assertNotIn("<b>)", h)
        self.assertIn("No geopolitical notes", dv.geopolitics({}, T))
        self.assertIn("No investment theses", dv.theses({}, {"views": []}, {}, T))
        dv.flow_view(self.R, {}, T, C)
        self.assertEqual(C, {})

    def test_old_notes_never_meet_new_numbers(self):
        self.assertEqual(desk_build.notes("1999-01-01", {}, {}), {})

    def test_probabilities_of_recession_model(self):
        self.assertAlmostEqual(dv.curve_recession(0), .297, places=3)
        self.assertGreater(dv.curve_recession(-1), dv.curve_recession(1))
        u = pd.Series([4.0] * 12 + [4.5] * 3)
        self.assertAlmostEqual(dv.sahm(u), .5)

    def test_simulation_page_shows_all_methods(self):
        z = {"S&P 500": mc.run(np.log(walk(1200)).diff().dropna(), CFG["monte_carlo"] | {"paths": 200, "replay": {"start": "2015-06-01", "step": 60, "paths": 50}})}
        h = dv.simulations(self.R | {"paths": z})
        for n in dv.METHOD.values():
            self.assertIn(n, h)
        self.assertNotIn("nan", h)


class Crowding(unittest.TestCase):
    def test_labels_respect_side_and_size(self):
        from cqti.intelligence import desk
        for net, rank, want in ((20, .95, "Crowded long"), (-20, .05, "Crowded short"), (-20, .95, "Small short"), (20, .05, "Small long"),
                                (2, .95, "Unusually high"), (-.04, .07, "Unusually low"), (2, .5, "Not extreme")):
            self.assertEqual(desk.crowding(net, rank), want)


if __name__ == "__main__":
    unittest.main()
