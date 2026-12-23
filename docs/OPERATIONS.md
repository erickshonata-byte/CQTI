# CQTI — Operating Procedures

All procedures are **research and simulation only**. No step sends an order or connects to a broker. Run the commands from the repo root with `.venv` activated.

## 1. Daily operating instructions

Run these steps after the US close, once data for the day is final (after 21:00 UTC in winter, 20:00 UTC in summer).

The dashboard needs no manual step: the GitHub Actions workflow `daily-dashboard.yml` builds and pushes it at 05.00 WIB (22:00 UTC).
A failed run shows red on the Actions tab, and GitHub emails the owner. `git pull` before working locally, because it adds a commit daily.

1. **Ingest:** `python run_cqti.py ingest --start <today minus ~10 days>`
   - Every ingest writes a new immutable raw snapshot.
   - A partial window is spliced onto stored history (`merge_history`); earlier rows are kept and
     their adjusted closes are rescaled to the new adjustment basis. A window that shares no date
     with stored history is refused for that symbol, and the stored file is left unchanged.
   - Bars that are still in progress at run time (`available_at` in the future) are not stored.
   - Validation reports go to `data/processed/ohlcv/<class>/<symbol>_validation.json`.
2. **Check data health.**
   - The CLI prints valid, quarantined, missing-sessions and passed counts for each symbol.
   - Investigate any `passed=False`, any quarantined rows, and any new missing session.
   - New missing sessions are acceptable only if they match a known exchange closure. Otherwise, NO TRADE for that symbol until resolved.
   - `python run_cqti.py status` shows coverage per symbol.
3. **Run paper decisions:** `python run_cqti.py paper --strategy <name>` for each strategy in paper mode (see §3).
4. **Review the risk decisions** in `reports/paper/<name>/latest.json`.
   - A VETO is final for that day; do not override it (CLAUDE.md §15).
5. **Log anomalies.** Record data problems, vetoes and incidents in `research/` notes. Never edit raw data or the decision logs.

**Weekly:** run the test suite, and compare the latest raw snapshot with the previous one for revised history (the manifest hashes change when history is revised).

## 2. Research and backtesting

1. **Write a hypothesis** in `research/` before looking at results (CLAUDE.md §6). It must include:
   - the rationale, the CFA area, the data needed, and the test design
   - success and failure criteria
   - the number of variants you plan to try
2. **Implement** in `strategies/`. Subclass `Strategy` and fill in every `StrategySpec` field, with a rationale for each parameter. Then add tests for:
   - NO TRADE during warm-up and on missing data
   - look-ahead perturbation
   - expected behaviour
3. **Configure** the universe and the walk-forward grid under `strategies.<name>` in `config/cqti.yaml`.
   - Keep crypto and exchange-traded symbols in separate runs.
   - Every grid value counts towards the deflated Sharpe ratio.
4. **Run** `python run_cqti.py backtest --strategy <name>`. Use `--no-walk-forward` for a quick look.
5. **Read the report** in `reports/<date>_<name>/report.md`, which includes:
   - gross, net and 2× cost-stress results
   - in-sample vs out-of-sample results (`backtest.oos_start`)
   - walk-forward and deflated Sharpe
   - sensitivity analysis and sub-periods
   - the look-ahead audit, the risk-gated run, a rule-based conclusion, and provenance
6. **Status labels.** Labels never go higher than the evidence supports:
   - `BACKTESTED` once a report exists.
   - `VALIDATED` only after the pre-registered criteria pass and an independent `risk-manager` agent review is done. That review needs `quant-researcher` followed by `risk-manager` (§15).
7. **Failed ideas** are marked `REJECTED` in `research/` with the reason. They are never deleted.
8. **Cross-language checks:** `python/cqti/research/bridges.py` reconciles OLS results with R, and with Stata when it is configured.

## 3. Paper-trading operating procedure (simulation only)

Paper trading means forward simulation: every day the strategy is recomputed on all data available at that close, passed through the risk engine, and filled on the simulated book at the next open with full costs. No order is sent anywhere.

**Start a paper account.** This is done once per strategy:
```powershell
python run_cqti.py paper --strategy ts_momentum --since 2026-12-07
```
- This creates `reports/paper/ts_momentum/paper_config.json`, which records the strategy, symbols, parameters and start date.
- The account starts flat on `--since`. Earlier data is used only for warm-up.

**Daily run** (after ingest):
```powershell
python run_cqti.py paper --strategy ts_momentum
```
- Appends one row to `decisions.csv` (append-only; re-running on the same bar does not duplicate it). The row records:
  - the decision bar and its UTC log time
  - the risk action and reasons
  - the proposed weights, the approved weights for the next open, and the holdings at the close
  - the simulated NAV since the start
  - a data snapshot hash for each symbol
- Advances the simulated account in `ledger/`: yesterday's orders fill at the next open with costs, dividends and splits are applied, and new orders are logged after risk review.
  - `orders.csv`, `fills.csv`, `nav.csv` and `journal.csv` (closed trades) are append-only. `state.json` holds current positions.
  - Orders logged after their fill bar had opened are marked `late`. Exclude them when judging forward performance.
  - The run stops if the files do not reconcile, or if the vendor changed a close already used. Nothing is written in that case.
- Writes `latest.json` with metrics since the start.

**Rules:**
1. Paper results are simulated. Report them alongside the backtest and never as realized returns.
2. A VETO is final. With no `config/risk_limits.yaml`, every decision is VETO / NO TRADE, which is expected.
3. Do not change a paper account's parameters mid-run. To test a change, start a new account under a new name or start date.
4. Yahoo may revise history. The NAV is recomputed on current data, while `decisions.csv` keeps what was decided at the time. Treat differences between the two as revision evidence.
5. If you miss a day, run the next day as normal. The log then has a gap for the missed bar, which is recorded as such. Never backfill rows by hand.
6. The evaluation period is defined in advance, for example 3–6 months. The `risk-manager` agent reviews the paper log before any status change.
7. Going from paper to live trading is **out of scope** for CQTI (CLAUDE.md §1).

## 4. Incident handling

| Symptom | Action |
|---|---|
| `ProviderError` during ingest | Retry later. For affected symbols, the previous market layer stays in place and there is no new decision (NO TRADE). |
| Quarantined rows or `passed=False` | Inspect `data/processed/quarantine/`. Never hand-edit data; fix the source or the validation rule through a reviewed change. |
| Risk engine error | The engine fails closed (VETO). Check `reports/logs/cqti.log`. |
| Unexpected look-ahead audit FAIL | Treat every result from that strategy as invalid until it is fixed and retested. |
