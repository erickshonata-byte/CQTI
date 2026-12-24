# CQTI — System Architecture

CQTI is a research and simulation platform. It contains no code that can submit an order to a
broker or exchange, and it stores no trading credentials (CLAUDE.md §1, §2).

## Data and decision flow

```
            ┌────────────────────── python/cqti/data ──────────────────────┐
provider ─► raw (immutable Parquet + manifest) ─► validate ─► processed (+quarantine)
(yfinance)                                             │
                                                       ▼
                                   market Parquet (+lineage) ─► DuckDB view `ohlcv`
                                                       │
                     python/cqti/research  ◄───────────┤  (features, stats, regimes, R/Stata)
                                                       ▼
strategies/  target weights decided at close t (0 = NO TRADE)
                                                       ▼
portfolio/   sizing / optimization / strategy allocation (NO TRADE on failure)
                                                       ▼
risk/        RiskEngine.review → APPROVE | RESIZE | VETO (safe state = flat)
                                                       ▼
backtesting/ simulated execution at open t+1 with costs ─► metrics ─► validation ─► reports/
execution/   simulated fills only (paper mode reuses the backtest engine)
```

## Components

| Package | Responsibility | Key entry points |
|---|---|---|
| `python/cqti/config.py`, `manifest.py`, `logging_utils.py` | YAML config, run manifests (git commit, package versions, hashes), logging | `load_config`, `build_manifest` |
| `python/cqti/data/` | Provider interface, yfinance provider, schema, NYSE-approximate calendar, validation, storage layers, ingest pipeline | `pipeline.ingest`, `storage.Storage` |
| `python/cqti/research/` | Returns/vol, statistics (HAC, PSR/DSR, bootstrap, FDR), covariance, factors, time-series tests, regimes, features, signals, R/Stata bridges | module functions |
| `python/cqti/fundamentals/` | Annual statements (raw, immutable), ratios, F-score, Altman Z, DCF / justified P/B, multiples, screen, report | `report.analyse` |
| `python/cqti/intelligence/desk*.py` | Research desk: `desk_data` downloads, `desk` calculates, `desk_build` joins, `desk_view` draws the chapters | `desk_build.build`, `desk_view.*` |
| `models/market_regimes.py`, `monte_carlo.py`, `macro_stress.py` | Regimes, simulated ranges, macro stress tests | — |
| `models/strategy_lab.py`, `allocation.py`, `contagion.py`, `valuation.py` | Research lab: strategies and asset mixes tested on one basis, spillover between markets, valuation and implied growth. Rules in `config/research_lab.yaml` | `*.study`, `valuation.implied_growth` |
| `python/cqti/intelligence/lab_build.py`, `lab_view.py`, `biff.py` | Joins the lab with liquidity, model disagreement, thesis changes and catalysts; draws those chapters; reads old Excel files | `lab_build.build`, `lab_build.monitor` |
| `python/cqti/intelligence/overview.py`, `assets/` | Overview and asset pages. Look: `tokens.css` (colours, type), `components.css`, `shell.css`. Behaviour: `core.js` (charts), `views.js`, `live.js` (live prices, display only), `app.js` (navigation, search, settings, comparison) | `overview.page`, `overview.asset` |
| `python/cqti/intelligence/` (page) | `dashboard`: the one CQTI page. It joins the market analysis, the signal study and saved results (`collect`). `macro`: market-implied regime | `dashboard.render`, `macro.macro_regime` |
| `python/cqti/intelligence/` (report) | One module per job: `official` (downloads, saved copies), `macro_research`, `events` (calendar), `cross_asset`, `scenarios` (probabilities, replay test, ledger), `insights` (stance, insights, risks), `report` (layout, PDF), `market_report` (runs them) | `market_report.assemble`, `report.render` |
| `python/cqti/intelligence/brief.py`, `quality.py` | Decision views (matrix, risk ladder, companies, timeline, record) and computed data checks. They arrange numbers and change none | `brief.matrix`, `quality.checks` |
| `models/forecasting.py`, `python/cqti/intelligence/forecasts.py`, `forecast_view.py` | Forecast models, purged walk-forward tests, ensembles, ranges; today's forecast, decision through the risk engine, hash-chained record and scoring; page and PDF blocks. Rules in `config/forecasting.yaml` | `forecasts.study`, `forecasts.publish`, `forecasts.settle` |
| `models/calibration.py`, `first_passage.py`, `attribution.py`, `event_study.py` | Measure the forecasts: scores with block-bootstrap intervals and effective sample size, target-or-stop simulation on real daily bars, Shapley attribution, event-day reactions. Rules in `config/forecast_validation.yaml` | `calibration.score`, `first_passage.simulate`, `attribution.explain`, `event_study.reaction` |
| `python/cqti/intelligence/takeaways.py`, `trade_plan.py`, `plan_view.py` | Conclusion and key takeaways from computed results; per-market trade plans that lay out the gates of `forecasts.decide`, with levels, size and costs. No new decision rule | `takeaways.build`, `trade_plan.plans` |
| `python/cqti/intelligence/implied.py`, `implied_view.py` | Option-implied chances (Deribit) and event-market odds (Kalshi), recorded in an append-only ledger and scored later; draws the market-implied chapter. Feeds no model | `implied.today`, `implied_view.chapter` |
| `models/premia.py`, `python/cqti/data/premia_data.py`, `intelligence/premia_study.py`, `premia_live.py`, `premia_view.py` | Risk premia and coin rankings: the rules, the downloader (dead coins included), the study behind `run_cqti.py premia`, the weekly forward ledger, and the chapter. `premia_live.every_test` corrects all main tests of the page together | `premia.judge`, `premia_study.tests`, `premia_live.record`, `premia_view.chapter` |
| `python/cqti/intelligence/forecast_intel.py`, `intel_view.py` | Runs those measures on the saved forecast study and reads the forecast record; draws the five forecast chapters. Changes no forecast or decision | `forecast_intel.study`, `forecast_intel.today` |
| `strategies/` | `Strategy` contract + 7 strategies with full specs; stop overlay and caps | `registry.get_strategy` |
| `python/cqti/research/signal_lab.py`, `python/cqti/intelligence/quant_insights.py` | Signal study: five signals, their tests and grades, volatility, VaR, regimes, decisions. Rules in `config/insights.yaml` | `quant_insights.build` |
| `backtesting/` | Cost model, event-loop engine, metrics, validation (IS/OOS, walk-forward, sensitivity, look-ahead audit), attribution (contribution, Brinson, factor), multi-strategy portfolio run, report writer | `validation.evaluate`, `attribution.*`, `portfolio_run.evaluate_portfolio`, `engine.run_backtest` |
| `portfolio/` | Sizing, mean-variance / min-variance / risk parity, strategy allocation, constraints, benchmark-relative measures, multi-strategy targets | `optimization.*`, `constraints.*`, `backtest.combined_targets`, `sizing.*` |
| `risk/` | Frozen limits (owner file only), measures, stress, veto engine | `engine.RiskEngine`, `limits.load_limits` |
| `execution/` | Simulated fills and the append-only paper ledger; `LIVE_TRADING_ENABLED = False` | `simulator.simulate_fills`, `paper.PaperAccount` |
| `intelligence/preview.py`, `assets/preview.css`, `preview.js` | Optional other look of the newest saved dashboard (range board and workbench). Reads its `data.json`, computes no forecast or decision, and leaves the dashboard as it is | `preview.payload`, `preview.render` |
| `run_cqti.py` | CLI: `ingest`, `status`, `strategies`, `backtest`, `diagnose`, `compare`, `portfolio`, `fundamentals`, `premia`, `dashboard`, `preview`, `paper` | — |
| `R/`, `stata/` | Cross-language checks invoked by the bridges | `ols_crosscheck.R/.do` |
| `.claude/agents`, `.claude/skills` | Research agents (§15) and knowledge skills | — |

## Timing and integrity invariants

These invariants are enforced in code and covered by tests:

1. **Keys and availability.**
   - Bars are keyed by session date at 00:00 UTC.
   - `available_at` marks when a bar becomes final: the US close, or the next UTC midnight for crypto.
2. **No same-bar execution.** A decision made at close t fills at open t+1. If a symbol has no open at t+1, it cannot trade that day.
3. **No data filling.** Gaps are reported, never filled.
   - Positions are marked at the last price, and these "stale marks" are counted.
   - When a symbol's data ends, the position is exited at its last close.
4. **Look-ahead.** Perturbing future prices never changes past target weights. This is checked by an audit on every backtest and by unit tests.
5. **Risk-engine authority.**
   - The engine can only shrink a proposal, never grow it.
   - Its limits are a frozen dataclass loaded only from `config/risk_limits.yaml`; if that file is absent or invalid, every proposal is VETOed.
   - Any error inside the engine produces a VETO (fail closed).
6. **One trading calendar per run.** Crypto cannot share a run with exchange-traded symbols.
7. **Reproducibility.** The same data, config and code produce identical NAVs; this is tested. Each report includes a manifest.

## Storage layout

```
data/raw/<provider>/<symbol>/<retrieved_utc>.parquet|.json   immutable extracts + sha256
data/processed/ohlcv/<class>/<symbol>.parquet + _validation.json
data/processed/quarantine/<symbol>.parquet
data/market/ohlcv/asset_class=<class>/<symbol>.parquet + .lineage.json
data/cqti.duckdb                                              view `ohlcv`
reports/<date>_<strategy>/  report.md, metrics.json, manifest.json, nav.csv
reports/paper/<strategy>/   paper_config.json, decisions.csv (append-only), latest.json, ledger/
reports/preview/            index.html, the newest day in the other look
reports/dashboard/<date>/   index.html, data.json (every number), manifest.json, optional PDF
research/market_reports/    <date>/analyst.yaml, forecasts.jsonl (append-only, hash-chained)
```

`data/`, `reports/<date>_*/`, `reports/paper/` and `reports/logs/` are git-ignored. They are derived from licensed data and can be regenerated.
