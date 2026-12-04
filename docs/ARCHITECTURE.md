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
| `strategies/` | `Strategy` contract + 7 strategies with full specs; stop overlay and caps | `registry.get_strategy` |
| `backtesting/` | Cost model, event-loop engine, metrics, validation (IS/OOS, walk-forward, sensitivity, look-ahead audit), report writer | `validation.evaluate`, `engine.run_backtest` |
| `portfolio/` | Sizing, mean-variance / min-variance / risk parity, strategy allocation | `optimization.*`, `sizing.*` |
| `risk/` | Frozen limits (owner file only), measures, stress, veto engine | `engine.RiskEngine`, `limits.load_limits` |
| `execution/` | Simulated fills; `LIVE_TRADING_ENABLED = False` | `simulator.simulate_fills` |
| `run_cqti.py` | CLI: `ingest`, `status`, `strategies`, `backtest`, `paper` | — |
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
reports/paper/<strategy>/   paper_config.json, decisions.csv (append-only), latest.json
```

`data/`, `reports/<date>_*/`, `reports/paper/` and `reports/logs/` are git-ignored. They are derived from licensed data and can be regenerated.
