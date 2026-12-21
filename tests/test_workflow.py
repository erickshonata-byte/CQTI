"""Audit regression tests and an offline end-to-end workflow test (SYNTHETIC data only)."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import run_cqti
from backtesting.validation import Universe
from cqti.config import REPO_ROOT, load_config, load_yaml
from cqti.data.pipeline import ingest
from cqti.data.storage import Storage
from cqti.logging_utils import configure_logging
from portfolio.optimization import allocate_strategies
from risk import measures, stress
from risk.engine import RiskEngine
from risk.limits import limits_from_dict
from strategies.base import MarketData
from tests.fixtures import FakeProvider


class TestAuditFixes(unittest.TestCase):
    def test_mixed_calendar_universe_rejected(self):
        with self.assertRaises(ValueError):
            Universe({"SPY": "etf", "BTC-USD": "crypto"})
        Universe({"BTC-USD": "crypto", "ETH-USD": "crypto"})
        Universe({"SPY": "etf", "^VIX": "index", "AAPL": "equity"})

    def test_trim_drops_rows_without_any_close(self):
        idx = pd.bdate_range("2024-01-01", periods=4, tz="UTC")
        c = pd.DataFrame({"A": [1.0, np.nan, 2.0, 3.0]}, index=idx)
        t = MarketData(close=c, open=c).trim()
        self.assertEqual(len(t.close), 3)
        self.assertFalse(t.close.isna().any().any())

    def test_allocation_ignores_idle_streams(self):
        rng = np.random.default_rng(0)
        idle = np.zeros(500)
        idle[::100] = rng.normal(0, 1e-4, 5)
        r = pd.DataFrame({"active": rng.normal(0, .01, 500), "idle": idle})
        a = allocate_strategies(r, "inverse_vol")
        self.assertEqual(a.weights["idle"], 0.0)
        self.assertAlmostEqual(a.weights["active"], 1.0)

    def test_risk_engine_fast_path_matches_reference_measures(self):
        lim = limits_from_dict({**load_yaml(REPO_ROOT / "config" / "risk_limits.example.yaml")["limits"],
                                "max_portfolio_vol_ann": 10, "max_var95_1d": 1, "max_es975_1d": 1,
                                "stress_max_loss": 10, "max_avg_pairwise_corr": 1})
        rng = np.random.default_rng(1)
        cols = ["A", "B", "C", "D"]
        R = pd.DataFrame(rng.normal(0, .02, (300, 4)), columns=cols)
        R.iloc[5, 1] = np.nan
        ac = {"A": "etf", "B": "etf", "C": "equity", "D": "crypto"}
        w = pd.Series({"A": 0.2, "B": 0.2, "C": 0.0, "D": 0.1})
        d = RiskEngine(lim, ac).review("t", w, {"asset_returns": R, "nav": np.ones(5), "ppy": 252})
        self.assertEqual(d.action, "APPROVE")
        self.assertAlmostEqual(d.metrics["vol_ann"], measures.portfolio_vol_ann(w, R, 252), places=12)
        var, es = measures.historical_var_es(measures.portfolio_returns(w, R))
        self.assertAlmostEqual(d.metrics["var95"], var, places=12)
        self.assertAlmostEqual(d.metrics["es975"], es, places=12)
        rep = stress.stress_report(w, R, ac, 252)
        ref = max(v for k, v in rep.items() if k.startswith(("hyp_", "hist_")))
        self.assertAlmostEqual(d.metrics["stress_worst"], ref, places=12)
        m = {"A": "IEF", "B": "GLD", "C": "C", "D": "D"}                       # funds shocked by what they hold, in both places
        w, R, ac = w.rename(m), R.rename(columns=m), {m[k]: v for k, v in ac.items()}
        d = RiskEngine(lim, ac).review("t", w, {"asset_returns": R, "nav": np.ones(5), "ppy": 252})
        self.assertAlmostEqual(d.metrics["stress_worst"], max(v for k, v in stress.stress_report(w, R, ac, 252).items() if k.startswith(("hyp_", "hist_"))), places=12)


class TestEndToEndWorkflow(unittest.TestCase):
    """ingest -> validate -> store -> research signals -> backtest (+risk gate) -> report ->
    paper decision log, all through the CLI on SYNTHETIC data in a temp directory."""

    def test_cli_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config()
            cfg["paths"] = {"data_root": f"{tmp}/data", "duckdb": f"{tmp}/data/cqti.duckdb",
                            "reports": f"{tmp}/reports", "logs": f"{tmp}/reports/logs"}
            cfg["data"]["universe"] = {"etf": ["AAA", "BBB", "SPY"]}
            cfg["strategies"] = {"ts_momentum": {"symbols": ["AAA", "BBB"],
                                                 "grid": {"entry_t": [0.5, 1.0]}}}
            cfg["backtest"]["walk_forward"] = {"train_bars": 300, "test_bars": 100}
            cfg["research"]["trial_register"] = f"{tmp}/trials/register.jsonl"   # never the real one
            cfg_path = Path(tmp) / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            s = ingest(cfg, FakeProvider(), Storage(cfg["paths"]["data_root"]),
                       cfg["data"]["universe"], "2017-01-01", "2021-12-31")
            self.assertEqual(sorted(s.ok), ["AAA", "BBB", "SPY"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = run_cqti.main(["--config", str(cfg_path), "--log-level", "ERROR",
                                    "backtest", "--strategy", "ts_momentum"])
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertIn("look-ahead audit: PASS", text)
            self.assertIn("VETO", text)        # no active risk limits -> every proposal vetoed
            rep = next(Path(tmp, "reports").glob("*_ts_momentum"))
            md = (rep / "report.md").read_text(encoding="utf-8")
            for section in ("Status: BACKTESTED", "## Hypothesis", "## Data", "## Method",
                            "## Walk-forward", "## Robustness", "## Risk engine", "## Conclusion",
                            "## Provenance", "not investment advice"):
                self.assertIn(section, md)
            m = json.loads((rep / "metrics.json").read_text(encoding="utf-8"))
            full = m["research"]["full"]
            self.assertGreaterEqual(full["cagr_gross"], full["cagr"])
            gated = m["risk_gated"]["full"]
            self.assertEqual(gated["no_trade_share"], 1.0)   # vetoed -> NO TRADE throughout
            from cqti.research.trials import TrialRegister
            reg = TrialRegister(Path(tmp) / "trials" / "register.jsonl")
            recs = reg.read()
            self.assertEqual(reg.verify(), (True, []))
            self.assertEqual({r["source"] for r in recs},
                             {"walk_forward_variant", "sensitivity", "backtest"})
            self.assertIn("register_dsr", m["walk_forward"])

            for _ in range(2):  # second run must not duplicate the decision
                with redirect_stdout(io.StringIO()):
                    rc = run_cqti.main(["--config", str(cfg_path), "--log-level", "ERROR",
                                        "paper", "--strategy", "ts_momentum", "--since", "2021-06-01"])
                self.assertEqual(rc, 0)
            log = pd.read_csv(Path(tmp, "reports", "paper", "ts_momentum", "decisions.csv"))
            self.assertEqual(len(log), 1)
            self.assertEqual(log["action"].iloc[0], "VETO")
            self.assertEqual(json.loads(log["approved_for_next_open"].iloc[0]), {"AAA": 0.0, "BBB": 0.0})
            led = Path(tmp, "reports", "paper", "ts_momentum", "ledger")
            nv = pd.read_csv(led / "nav.csv")
            self.assertTrue((nv["nav"] == 1_000_000).all())     # vetoed: no orders, no P&L
            self.assertEqual(len(pd.read_csv(led / "orders.csv")), 0)
            self.assertFalse(nv["bar"].duplicated().any())      # second run added nothing
            configure_logging("ERROR")  # release the CLI's log-file handle before cleanup


if __name__ == "__main__":
    unittest.main()
