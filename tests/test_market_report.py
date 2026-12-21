"""Market intelligence report. All data here is SYNTHETIC and seeded; nothing touches the network."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from cqti.intelligence import cross_asset as ca
from cqti.intelligence import events, insights, macro_research, market_report, official, report, scenarios

CFG = {"ewma_lambda": .94, "window": 400, "min_window": 200, "level_band": [.5, 1.5],
       "publish_gate": {"min_weeks": 100, "max_frequency_gap": .08, "coverage_80": [.70, .90]}}


def walk(n: int = 1500, seed: int = 1, start: float = 100.0, end: str = "2026-12-17") -> pd.Series:
    """SYNTHETIC geometric random walk on business days, UTC."""
    r = np.random.default_rng(seed).normal(0, .01, n)
    return pd.Series(start * np.exp(np.cumsum(r)), index=pd.bdate_range(end=end, periods=n, tz="UTC"))


class Macro(unittest.TestCase):
    def test_yoy_matches_calendar_months_not_positions(self):
        idx = pd.date_range("2024-01-01", periods=30, freq="MS")
        s = pd.Series(100 * 1.002 ** np.arange(30), index=idx)
        full = macro_research.yoy(s)
        self.assertAlmostEqual(full, (1.002 ** 12 - 1) * 100, places=6)
        gap = s.drop(idx[-5])                                  # a month the agency never published
        self.assertAlmostEqual(macro_research.yoy(gap), full, places=6)
        self.assertTrue(math.isnan(macro_research.yoy(s.drop(idx[-13]))))

    def test_old_series_is_reported_missing_not_used(self):
        now = pd.Timestamp("2026-12-18")
        old = pd.Series([1.0, 2.0], index=pd.to_datetime(["2025-01-01", "2025-01-02"]))
        M = macro_research.build({"BAMLH0A0HYM2": old}, now)
        self.assertNotIn("hy_spread", M["facts"])
        self.assertTrue(M["missing"])


class Scenarios(unittest.TestCase):
    def test_probabilities_add_up_and_match_a_hand_count(self):
        p = scenarios.probabilities(np.array([-2, -1, 0, 1, 2.0]), up=1.5, dn=-.5)
        self.assertEqual(p.round(2).tolist(), [.4, .4, .2])
        r = scenarios.rounded({"bear": 1 / 3, "base": 1 / 3, "bull": 1 / 3})
        self.assertEqual(sum(r.values()), 100)

    def test_level_table_equals_single_date_calculation(self):
        s = walk(500)
        row = ca.candidate_table(s).iloc[400].dropna().to_dict()
        one = ca.candidates(s.iloc[:401])
        self.assertEqual(set(row), set(one))
        for k, v in one.items():
            self.assertAlmostEqual(row[k], v, places=9)

    def test_no_look_ahead(self):
        s = walk(900)
        a = scenarios.walk_forward(s, 5, CFG, False)
        t = s.copy()
        t.iloc[-100:] *= np.linspace(1.1, 2, 100)              # change only the future
        b = scenarios.walk_forward(t, 5, CFG, False)
        cut, cols = s.index[-107], ["p_bear", "p_base", "p_bull", "outcome"]
        x, y = a[a.date < cut].set_index("date")[cols], b[b.date < cut].set_index("date")[cols]
        self.assertGreater(len(x), 50)
        pd.testing.assert_frame_equal(x, y)

    def test_gate_blocks_publishing(self):
        out, _ = scenarios.forecast("X", "X", walk(400), 5, CFG, False, "index")
        self.assertNotIn("prob", out)
        self.assertIn("test weeks", out["test"]["reason"])

    def test_one_failing_start_day_blocks_and_moderate_needs_all(self):
        ok = {"publish": True, "reason": "", "weeks": 300, "coverage80": .8, "max_gap": .01, "skill": .03,
              "skill_ci": [.01, .05], "confidence": "Moderate"}
        low, bad = ok | {"confidence": "Low", "skill_ci": [-.01, .05]}, ok | {"publish": False, "reason": "x"}
        f = [pd.DataFrame()] * 2
        for second, publish, conf in ((ok, True, "Moderate"), (low, True, "Low"), (bad, False, None)):
            with mock.patch.object(scenarios, "evaluate", side_effect=[ok, second]):
                r = scenarios.evaluate_all(f, CFG["publish_gate"])
            self.assertEqual(r["publish"], publish)
            if publish:
                self.assertEqual(r["confidence"], conf)

    def test_same_input_same_output(self):
        s = walk(1200)
        self.assertEqual(scenarios.forecast("X", "X", s, 5, CFG, False, "index")[0],
                         scenarios.forecast("X", "X", s, 5, CFG, False, "index")[0])


class Ledger(unittest.TestCase):
    F = {"symbol": "X", "made_on": "2026-12-10", "target": "2026-12-17", "spot": 100.0, "upper": 105.0, "lower": 95.0,
         "prob": {"bear": .2, "base": .6, "bull": .2}, "range80": [94.0, 106.0]}

    def test_append_only_tamper_evident_and_scored(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.jsonl"
            self.assertEqual(scenarios.record(p, [self.F]), 1)
            self.assertEqual(scenarios.record(p, [self.F | {"upper": 999.0}]), 0)      # same asset and date
            scenarios.record(p, [self.F | {"made_on": "2026-12-17", "target": "2026-12-24"}])
            s = pd.Series([107.0], index=pd.to_datetime(["2026-12-17"]).tz_localize("UTC"))
            r = scenarios.score_ledger(scenarios.read_ledger(p), {"X": s})
            self.assertEqual((r["recorded"], r["scored"], r["pending"]), (2, 1, 1))
            self.assertEqual((r["rows"][0]["outcome"], r["rows"][0]["in80"]), ("bull", False))
            self.assertAlmostEqual(r["mean_rps"], (.2 ** 2 + .8 ** 2) / 2)
            p.write_text(p.read_text().replace("105.0", "106.0"))
            with self.assertRaises(ValueError):
                scenarios.read_ledger(p)


class Text(unittest.TestCase):
    def test_numbers_are_filled_and_unknown_names_fail(self):
        v = {"a": -3.14}
        self.assertEqual(report.fill("{a|1} {a|abs0} {a|+2}", v), "−3.1 3 −3.14")
        for bad in ("{b|1}", "{a}", "{a|x}"):
            with self.assertRaises(KeyError):
                report.fill(bad, v)

    def test_citation_must_exist_and_html_is_escaped(self):
        self.assertEqual(report.rich("x <b> [1][2]", {1: 0, 2: 0}), "x &lt;b&gt;<sup>1,2</sup>")
        with self.assertRaises(KeyError):
            report.rich("x [3]", {1: 0})

    def test_notes_are_required_for_the_day(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            market_report.load_analyst(pd.Timestamp("2026-12-18").date(), Path(d))


class Events(unittest.TestCase):
    def test_event_or_consensus_without_a_source_is_refused(self):
        e = {"time": "2026-12-21 08:00", "country": "China", "name": "Rate", "kind": "china"}
        with self.assertRaises((ValueError, KeyError)):
            events.manual([e])
        with self.assertRaises((ValueError, KeyError)):
            events.manual([e | {"source": "S", "consensus": "3%"}])

    def test_reaction_table_is_complete(self):
        for r in events.REACTION.values():
            self.assertEqual(len(r), 1 + len(events.ASSETS))
            self.assertTrue(set(r[1:]) <= {"+", "-", "0"})


class Insights(unittest.TestCase):
    def test_stance_needs_enough_signals_and_a_clear_majority(self):
        self.assertEqual(insights.stance([("a", -1, "")] * 4)[0], "Unclear")
        self.assertEqual(insights.stance([("a", -1, "")] * 2 + [("b", 0, "")] * 4)[0], "Neutral")
        self.assertEqual(insights.stance([("a", -1, "")] * 3 + [("b", 0, "")] * 3)[0], "Risk-off")

    def test_quiet_market_gives_no_insight(self):
        self.assertEqual(insights.build({}, {}, [], pd.DataFrame(), "x"), [])

    def test_judged_risk_needs_a_source(self):
        j = {"geopolitics": {"name": "G", "level": 2, "why": "w", "watch": "x"}}
        with self.assertRaises(ValueError):
            insights.risks({}, {}, [], pd.DataFrame(), [], {"geopolitics": 3, "events": 2}, j)


class Fetching(unittest.TestCase):
    def test_saved_copy_replaces_a_silent_source_and_bad_copies_do_not(self):
        with tempfile.TemporaryDirectory() as d:
            url = "https://example.test/a"
            f = official.Fetcher(Path(d))
            with mock.patch.object(official.urllib.request, "urlopen") as u:
                u.return_value.__enter__.return_value.read.return_value = b"hello"
                self.assertEqual(f.text(url), "hello")
            f.save_manifest()
            with mock.patch.object(official.urllib.request, "urlopen", side_effect=TimeoutError), \
                    mock.patch.object(official.time, "sleep"):
                g = official.Fetcher(Path(d))
                self.assertEqual(g.text(url), "hello")
                self.assertIn(url, g.reused)
                with self.assertRaises(TimeoutError):
                    g.text("https://example.test/never-saved")
                next(Path(d).rglob("*.txt")).write_bytes(b"changed")
                with self.assertRaises(TimeoutError):
                    official.Fetcher(Path(d)).text(url)

    def test_crypto_fill_adds_only_completed_days_and_checks_the_overlap(self):
        day = pd.Timestamp("2026-12-16", tz="UTC")
        rows = [[int((day + pd.Timedelta(days=i)).timestamp() * 1000), 0, 0, 0, str(100 + i), 0,
                 int((day + pd.Timedelta(days=i + 1)).timestamp() * 1000) - 1] for i in range(3)]
        f, now = mock.Mock(), pd.Timestamp("2026-12-18 05:00", tz="UTC")
        f.text.return_value = json.dumps(rows)
        s, new = official.fill_crypto(f, "BTC-USD", pd.Series([100.2], index=[day]), now)
        self.assertEqual((new, float(s.iloc[-1])), (["2026-12-17"], 101.0))
        with self.assertRaises(ValueError):
            official.fill_crypto(f, "BTC-USD", pd.Series([120.0], index=[day]), now)


class CrossAsset(unittest.TestCase):
    def test_group_without_the_latest_close_is_left_out(self):
        px = pd.DataFrame({"SPY": walk(300), "A": walk(300, 2), "B": walk(300, 3)})
        px.iloc[-1, 2] = np.nan
        self.assertEqual([r["symbol"] for r in ca.relative(px, {"A": "A", "B": "B"})], ["A"])


def offline_market():
    """The market half of the page from SYNTHETIC prices, with every official source missing."""
    from cqti.config import load_config
    mr = market_report.load_config()
    syms = [s for v in mr["universe"].values() for s in v]
    px = pd.DataFrame({s: walk(900, i) for i, s in enumerate(syms)})
    mr["scenarios"] |= {k: CFG[k] for k in ("window", "min_window", "publish_gate")} | {"assets": ["^GSPC", "BTC-USD"]}
    a = {"headline": "H", "standfirst": "S", "summary": "Up {spx_d1|1}% [1].", "takeaways": [], "catalysts": [],
         "macro": [], "lean": {"^GSPC": {"view": "Neutral", "why": "a <b> reason [1]"}},
         "sources": {1: ["SYNTHETIC", "https://example.test", "secondary"]}}
    f = official.Fetcher(None)
    with tempfile.TemporaryDirectory() as d, \
            mock.patch.object(official.Fetcher, "text", side_effect=TimeoutError("offline")):
        return market_report.assemble(load_config(), mr, a, px, px, {}, f, pd.Timestamp("2026-12-18 04:00", tz="UTC"),
                                      Path(d) / "l.jsonl", write=True)


class Render(unittest.TestCase):
    """Every official source missing: nothing may be invented."""

    def test_page_renders_with_missing_sources(self):
        out = offline_market()
        html = report.render(out)
        self.assertEqual(html.count('class="page"'), report.PAGES)
        self.assertTrue(out["errors"])
        self.assertNotIn(">nan", html.lower())
        self.assertIn("n/a", html)
        json.dumps(market_report.snapshot(out), default=str)


if __name__ == "__main__":
    unittest.main()
