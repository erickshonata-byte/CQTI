# CQTI — Quickstart

Research and simulation only. No command sends an order or connects to a broker.
Smoke-tested on 2026-12-05: the unit suite, `ingest --symbols BTC-USD`, `status`, `strategies`
and `backtest --no-walk-forward`. `paper` is covered by the unit suite only, because a real run
creates a paper account.

## 1. Open a terminal at the repo root and activate the environment

```powershell
cd C:\Users\erick\Documents\CQTI
```
```powershell
.venv\Scripts\Activate.ps1
```

## 2. Check that everything works

```powershell
python -m unittest discover -s tests -t .
```
Expect `Ran 203 tests ... OK` (about 6 minutes).

## 3. Get or refresh market data

```powershell
python run_cqti.py ingest
```
- This downloads all 23 symbols in `config/cqti.yaml` from 2010-01-01 and validates them.
- For a subset: `python run_cqti.py ingest --symbols BTC-USD`.
- `--start <recent date>` is safe: the new window is spliced onto stored history.
- Bars that are still in progress when you run it are skipped; run again after the close
  (21:00 UTC for US symbols, 00:00 UTC for crypto) to pick them up.

## 4. Look at the data and the strategies

```powershell
python run_cqti.py status
```
```powershell
python run_cqti.py strategies
```

## 5. Run a research backtest

```powershell
python run_cqti.py backtest --strategy vol_managed --no-walk-forward
```
- Strategies: `ts_momentum`, `xs_momentum`, `trend_following`, `mean_reversion`,
  `pairs_stat_arb`, `factor_mom_lowvol`, `vol_managed`.
- Drop `--no-walk-forward` for the full run with walk-forward and deflated Sharpe (slower).
- Optional: `--symbols ...`, `--start YYYY-MM-DD`, `--end YYYY-MM-DD`.
- The report goes to `reports/<UTC date>_<strategy>/report.md`.

### Diagnostics and strategy comparison

```powershell
python run_cqti.py diagnose --strategy vol_managed --symbols BTC-USD
```
```powershell
python run_cqti.py compare
```
`compare` runs every strategy/universe in `config/cqti.yaml` `comparison.runs` and writes
`reports/strategy_comparison/<date>/report.md`. Neither command overwrites an existing report.

### Portfolio, company research and dashboard

```powershell
python run_cqti.py portfolio
```
```powershell
python run_cqti.py fundamentals --ingest
```
```powershell
python run_cqti.py dashboard
```
- `portfolio` combines the ETF strategies and compares them with buy-and-hold.
- `fundamentals` writes ratios, valuation ranges and a screen for five companies. Omit `--ingest`
  to reuse stored statements.
- `dashboard` is described below.

### Dashboard: everything on one page

```powershell
python run_cqti.py dashboard
```

This updates prices and official data and builds `reports/dashboard/<date>/index.html`. Open it in a browser. It shows one chapter at
a time. The menu on the left has 12 parts, and tabs under each title lead to its chapters. Printing prints the open chapter; Settings can print them all.

To see the same saved results in another look (a range board and a workbench), run `python run_cqti.py preview` and open
`reports/preview/index.html`. It changes nothing in the dashboard. The daily GitHub build makes it too:
https://erickshonata-byte.github.io/CQTI/reports/preview/

- WAIT: open nothing. HOLD: keep what you already own. NO TRADE: too little data, or the risk engine blocks it. No word on the page is an approved order.
- The website https://erickshonata-byte.github.io/CQTI/ opens the newest dashboard that you pushed. Each build updates `index.html` in the project folder for it.
- Click a market in the top strip to open its own page. Press `/` or Ctrl+K to search. Settings holds light and dark, and how tight the tables are.
- Charts have time ranges, full screen and a download button. **Compare markets** puts up to four on one scale. The star on a market page adds it to the watchlist.
- **Quantitative Forecasts** has six chapters:
  - *Forecast overview*: every market in one table, with how far to trust each number. "Descriptive" means that no test supports a direction.
  - The overview opens with a **conclusion and key takeaways** written by code from the day's results, each linked to its evidence.
    Analyst commentary, if written, is shown separately as judgement.
  - *Market-implied outlook*: what option prices (Bitcoin, Ethereum) and event markets (Fed, CPI) expect, next to CQTI's own chances.
    Snapshots go to `research/implied/ledger.jsonl` and are scored later. Do not edit it.
    It also shows open interest per expiry, max pain and the largest put and call strikes; whether expiries pin or sweep is an untested question being recorded.
  - *Forecast explorer*: one market in detail, what its number is made of, event days, and recorded forecasts against prices.
  - *Model laboratory*: every model against the base rate, and whether different kinds of model agree.
  - *Scenarios and simulations*: target or stop first, event ranges and Monte Carlo paths.
  - *Forecast validation*: whether past chances and ranges were right, with 95% intervals.
- **Quant trade plans** (Investment Opportunities): for each market, the six gates a position must pass (enough data, a model that passed
  out-of-sample tests, an expected move above double costs, a stop and target that paid after costs, risk limits, risk-engine approval),
  the levels and size a trade would use, and what would change the call. Until a model passes and `config/risk_limits.yaml` exists,
  every plan is WAIT or NO TRADE. Only the owner creates that file.
- **Risk premia and coins** (Strategy Laboratory): funding carry, volatility premium, oil carry, and rankings across the 40 most traded coins,
  dead coins included. The page reads the stored study, `research/premia/results.json`. To repeat the study: `python run_cqti.py premia`
  (about 40 minutes the first time, mostly downloads; stored files are reused with `--end <the same date>`). The rules are fixed in `config/premia.yaml`. Do not tune them.
  Once a week a normal run writes down what each rule would hold in `research/premia/ledger.jsonl`. Do not edit it. No verdict before 52 weeks.
- **Forecast against actual** (Quantitative Forecasts): a linear regression that forecasts how far prices move, with its accuracy. It does not forecast direction.
- **Alpha analysis** (Strategy Laboratory): what each strategy earned beyond its market exposure.
- **The important data, in plain words** (Economy): the latest value of nine key numbers and why each matters.
- **All tests together** (Signals and all tests): one correction for every main test on the page.
- **Do macro indicators predict US stocks?** (Economy): a stored study. Repeat it with `python research/macro_predictors/study.py`; delete `data/raw/macro_predictors/` first for new data.
- Each trade plan also shows what the trade would cost now, for its size and for a thin market (weekend, holiday, early close).
- Thesis changes, concentration and trading insights now sit inside Investment theses, Risk and Decision matrix. Old links still work.
- **Thesis changes** compares each thesis with the last recorded report and with four weeks ago. A normal run adds one line a day to
  `research/theses/history.jsonl`. Do not edit it.

- Commentary comes from `research/market_reports/<date>/analyst.yaml` (Jakarta date). Copy the latest one into a folder with
  today's date and update the text. Without it the page shows numbers only.
- The second text file is `desk.yaml` in the same folder: nine short answers, country and central bank tables, geopolitics and the
  investment theses. Numbers come in as `{name|1}`. An unknown name stops the build.
- `--no-ingest` uses stored prices, for example after a text edit. `--no-record` adds no forecasts to
  `research/market_reports/forecasts.jsonl` or `research/forecasting/forecasts.jsonl`. Do not edit those files.
- Each run compares earlier forecasts with what happened. Run it daily to build a live track record.
- **Live prices** need internet and are for viewing only: forecasts and decisions use daily closes. TradingView fills the strip at the top and a
  chart on every market page. Bitcoin and Ethereum also show a live Binance price against today's forecast range and the levels of the last build.
  Settings turns all of it off. Symbols are in `live_charts` in `config/market_report.yaml`.
- **Daily update:** GitHub builds the dashboard every day at 05.00 WIB (22:00 UTC), after the US close, with the workflow
  `.github/workflows/daily-dashboard.yml`. No computer of yours has to be on. It downloads prices again, builds, then commits and
  pushes only the dashboard pages, the start page and the forecast and thesis ledgers. Run it at once with **Run workflow** on the
  Actions tab of the repository. GitHub emails you when a run fails.
  - It writes no commentary: add today's `analyst.yaml` and `desk.yaml` yourself (the GitHub website works, also from a phone), or the page shows numbers only.
  - Fallback on the laptop: `powershell -NoProfile -ExecutionPolicy Bypass -File daily_update.ps1` does the same build and push.
    Pull first (`git pull`), because GitHub adds a commit every day.
- `--pdf` also writes the weekly market pages as a PDF. A warning names any page whose text does not fit.
- `--record-trials` adds the signal and forecast tests to the trial register.
- The first run with new prices takes a few minutes. Later runs with the same prices reuse both studies.

## 6. Paper trading (simulation only)

First run, once per strategy:
```powershell
python run_cqti.py paper --strategy ts_momentum --since 2026-12-07
```
Then once a day, after ingest:
```powershell
python run_cqti.py paper --strategy ts_momentum
```
Decisions are appended to `reports/paper/<strategy>/decisions.csv`. The simulated account (orders,
fills, NAV, trade journal) is in `reports/paper/<strategy>/ledger/`. See `docs/OPERATIONS.md` §3.

## What to expect

- **Every risk-gated result is VETO / NO TRADE** until the owner creates
  `config/risk_limits.yaml`. This is by design.
- All strategies are **BACKTESTED, not VALIDATED**. Data is research-grade (yfinance,
  survivorship-biased).
- Global options: `--config <path>` (default `config/cqti.yaml`) and `--log-level ERROR` for
  quieter output.

More detail: [SETUP](SETUP.md), [OPERATIONS](OPERATIONS.md), [LIMITATIONS](LIMITATIONS.md).
