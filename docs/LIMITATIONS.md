# CQTI — Known Limitations and Future Improvements

CQTI is **not production-ready**. It is a tested research and simulation platform. No strategy is VALIDATED, and no risk limits are approved.

## Data
- **Mostly one source.** yfinance is unofficial, has no service guarantee, and is licensed for personal research only. Eight of the 23 core symbols have a second source since
  2026-12-25. The other funds and all single shares have none.
- **Survivorship bias.** Universes contain only symbols listed today, and delisted securities are unavailable. The 5-stock factor universe also has **hindsight bias**: its names were chosen knowing their success.
  - **Measured 2026-12-25** (`research/survivorship/`): today's S&P 500 members, held in equal parts since 2010, made 18.2% a year; the RSP fund, which held the failures, made 12.4%.
    A test on today's large US names can therefore be flattered by 5 to 6 points a year.
- **Point-in-time data exist only for annual company figures and four macro series.** Adjusted closes are back-adjusted with Yahoo's undocumented method.
  - Price-ratio signals are unaffected, but adjusted price *levels* embed later dividends.
- **Approximate calendar.** The exchange calendar is built from pandas rules and does not model ad-hoc closures or early closes.
- **Daily bars only.** No intraday data and no quotes.
- **Fundamentals:** annual figures and filing dates come from the SEC since 2026-12-25. Items that a company does not tag still come from Yahoo, restated and with an assumed date
  (period end + 90 days). JPMorgan's debt, cash, interest and depreciation are examples. Tag definitions differ: Exxon's revenue includes other income.
- **Macro regime uses market proxies only** (yields, ETF ratios, VIX). It contains no official growth, inflation or policy data. Its labels are descriptive and have not been tested for predictive value.

## Valuation
- **DCF values depend heavily on assumptions.** The 5% equity premium, 2.5% terminal growth, growth bounds and scenario shifts in `config/cqti.yaml` are judgements, not estimates.
- **Peer multiples use five companies from different sectors**, so they are descriptive only.

## Costs and execution
- **Cost parameters are assumptions** (bps, impact k = 0.1, 50 bps/yr borrow, 0 cash rate). They are not calibrated against real spreads or fills. Impact grows with trade size and volatility. Thin sessions cost more only in the trade plans, as an assumption.
- **Fills at the open price** are assumed achievable, apart from the ADV cap and the cost model. There is no queue or auction modelling, and partial fills are applied only through the ADV cap.
- **Weights drift intraday.** Limits are enforced on targets at decision and execution time, so held weights can drift slightly above caps within a day. The audit observed 0.262 against a 0.25 cap.

## Validation
- **Multiple testing is only partly addressed.** Since 2026-12-08 `backtest` and `compare` append every evaluated variant to an append-only trial register (`research/trials/register.jsonl`), and reports show a register-aware deflated Sharpe next to the pre-specified local-grid one. This is NOT a full correction: trials are correlated, Sharpe variance mixes universes and segments, trials before 2026-12-08 and `diagnose` runs are not recorded, the method is not validated, and there is no White's Reality Check / SPA or effective-number-of-trials estimate.
- **HAC over-rejects under autocorrelation in small samples.** With the Newey–West 1994 lag rule (Bartlett), seeded simulations at n=500 reject a true null 8.8% of the time for AR(1) φ=0.5 data and 8.4% for a regression alpha with AR(0.3) errors (nominal 5%; `tests/test_econometrics_foundation.py`). Borderline HAC p-values (≈0.02–0.05) should be read as weaker than stated.
- **Walk-forward windows are in bars.** `train_bars: 756` / `test_bars: 126` are ≈3 years / 6 months on the 252-day equity calendar but ≈2.07 years / 4.1 months on the 7-day crypto calendar.
- **The OOS period (2021+) was known to the designer.** It is not a genuinely blind holdout. Paper trading forward from today is the first truly unseen test.
- **Walk-forward ignores variant-switching costs**, and simulates each variant on the full sample.
- **Missing validation methods:** no purged/embargoed cross-validation and no block-bootstrap confidence intervals in single-strategy reports.
- **Pre-registered criteria exist only for newer work** (forecast validation, research lab, option expiries, risk premia). The seven older strategies have none.

## Risk and portfolio
- **No approved risk limits.** All gated outcomes are VETO. The example template values are uncalibrated.
- **Hypothetical stress shocks** are fixed assumptions in `risk/stress.py`, and the historical stress uses only the trailing risk window.
- **Portfolio backtest.** Construction caps and the 10% volatility target are conventional choices, and targets are not re-optimized for turnover. Cash earns 0%, which penalizes low-exposure portfolios against buy-and-hold.
- **Paper accounts are only as good as their timing.** An order logged after its fill bar opened is marked `late`: it is a replay, not a forward test. If the vendor revises a stored close, the ledger stops until it is reviewed.
- **The risk engine reviews every bar.** After the audit optimization a gated run takes about 38 s on 8 ETFs over 17 years; large universes will need vectorization.
- **Forecasting has no proven skill.** 0 of 36 tests passed. Only the price ranges are usable. See the section below.

## Environment
- **Dependencies are not pinned.** `pytest` is absent; the suite uses `unittest`. R 4.4.2 has 165 packages but not the econometrics ones (sandwich, rugarch, urca, tseries, plm, fixest, vars, MSwM, arrow, duckdb), and is not on PATH. Stata 18 is not configured.

## Recommended improvements (priority order)
1. **Owner tasks.** The owner reviews and approves `config/risk_limits.yaml` and pins the dependencies.
2. **Pre-registration.** A pre-registration template in `research/` and a project-wide trial register feeding the deflated Sharpe and SPA.
3. **Paper-trading evaluation.** Start paper accounts now for the candidate strategies, with an evaluation period defined in advance.
4. **Better data.** A licensed, survivorship-free, point-in-time data source with quotes, to calibrate costs.
5. **More validation methods.** Purged cross-validation, block-bootstrap CIs in single-strategy reports, and regime-conditional analysis.
6. **A maintained exchange calendar.** This is a dependency and needs approval.

## Market intelligence report (2026-12-18)

- Scenario probabilities use price history only. They were well calibrated in a historical replay, but their gain over
  average frequencies is small (about 2-3%), and only gold and WTI showed it on every starting day. The others are
  labelled Low. There is no live track record yet. The method gives no view on direction.
- The "every starting day" rule was added on 2026-12-18 after one replay gave the 10-year yield a different label from
  day to day. It can only lower a label or block a forecast.
- Risk impact weights, warning cut-offs and stance votes are assumptions, not estimates.
- Consensus, ISM, CME probabilities, ETF flows and China data are typed in from cited pages. FRED shows latest revised
  values, not first releases, and sometimes stops answering; saved copies up to 48 hours old are then used and disclosed.

## Signal study on the dashboard (2026-12-18)

- Status: PROTOTYPE. First run: 0 of 45 signal tests passed the rules in `research/signal_insights/PREREGISTRATION.md`.
- The assets were chosen today, and some are known winners. The period from 2021 was used in earlier CQTI work.
- The tests are correlated across assets and signals. Benjamini-Hochberg handles positive dependence, not every kind.
- GARCH is a small in-house fit (normal likelihood, variance targeting). It is tested on synthetic data only, not
  against a library, because `arch` and `rugarch` are not installed.
- The turbulence state switches often (about a week on average for US stocks), so it describes risk more than it forecasts it.
- Position size and stop distance are arithmetic for one asset alone. They ignore the rest of a portfolio.

## Companies and stress tests (2026-12-18)

- Beta is shrunk toward 1 (two thirds raw, one third 1), because raw betas of 0.2 to 0.3 gave values far too high. The raw-beta value is still shown.
- A reported interest cost below the risk-free rate is raised to it. Financial health is not tested for banks: capital ratios are missing.
- Annual statements cover three to five years. Each company lists what weakens its value. Values are not price targets.
- Bond, gold, oil and dollar funds are now stressed by what they hold, plus a rate shock of about one point. Shock sizes are
  assumptions, and no limit was changed. Earlier stress figures for these funds treated them as stocks.

## Research desk (2026-12-19)

- **Flows:** fund flows cover State Street funds only. Bitcoin and Ethereum fund flows are typed in from press reports. Market-wide flows
  and exchange reserves have no free source that we trust.
- **Positions:** futures positions are three days old when published. Dealer gamma rests on an assumption about who sold the options.
- **Breadth:** uses today's S&P 500 members, so its history is survivorship-biased. Share counts are current ones.
- **Regimes:** four rules were tested on US stocks from 2019. None helped with any certainty. They describe risk, not direction.
  The fit of the Markov model can stop before it fully converges. On 2026-12-19 a full fit changed today's probabilities by about one
  point and no state.
- **Simulations:** assume no average gain and volatility that fades slowly. Three-month ranges for Bitcoin held about 75% to 78% of the time
  instead of 90%, so they are too narrow.
- **Stress tests:** shock sizes are assumptions, and effects use sensitivities from normal weeks. A real crisis can be worse.
- **Attribution:** describes a simulated portfolio. Currency and volatility control are not split out, because the data were not recorded.
- **Theses, geopolitics and the nine answers** are judgement. No probability is given for political events.
- **Not shown:** insider trades, buybacks, economic surprise indexes, and any figure whose source refused the request that day.

## Research lab (2026-12-21)

- Status: PROTOTYPE. 0 of 8 strategies and 0 of 7 alternative asset mixes beat their benchmark with enough certainty. Details: `research/strategy_lab/RESULTS.md`.
- **Tests:** funds were chosen today, cash earns nothing, and small trades that keep fixed weights are not charged.
- **Valuation:** the growth that a price implies depends on an assumed premium of 4%, 5% or 6% and a payout of 75%. The link between CAPE and
  later returns rests on overlapping ten-year periods, so on few independent cases. Valuation says little about the next year.
- **Contagion:** the spillover index describes how markets moved together. It does not show cause.
- **Model disagreement:** groups models of the frozen forecast study. None of them passed its test, so a split is not a signal.
- **Thesis changes:** the figures and smallest steps are fixed, but the choice of them is judgement. Four weeks is the main comparison.
  The first line of `research/theses/history.jsonl` (19 December) was rebuilt from the saved dashboard and says so.
- **Catalysts:** results dates of companies come from Yahoo and are often estimates.
- **Weekend prices:** Yahoo dates the first hours of Monday's futures and currency session to Sunday. Such bars are dropped. Forecasts made
  before 2026-12-21 were not affected.
- **Saved pages in git:** `reports/dashboard/` is committed. The pages hold prices from Yahoo, whose terms cover personal use only.

## Conclusion, takeaways and trade plans (2026-12-23)

- **Fixed wording:** takeaways are templates filled with computed numbers. They describe results; they add no judgement and no edge.
- **Past payoff of a stop and target** is in sample since 2021. A positive value without a passing model mostly reflects drift, and the
  page says so. It never turns a call into BUY or SELL; only `forecasts.decide` does, after every gate.
- **Levels are for the next open** and assume the stop fills at its level. Gaps through a stop lose more than the stated loss.

## Risk premia and coin rankings (2026-12-24)
- The history was public knowledge when the tests were designed, so nothing here is truly out of sample. The forward record is, and it has only just started.
- Only coins that Binance listed. Coins that failed before a listing are missing, which flatters holding coins long and hurts shorting them.
- The cost of small coins (12 bps a side plus impact) and the 20% loss at a delisting are assumptions, not measurements.
- Liquidation, exchange failure and frozen withdrawals are not modelled. They are the main risks of funding carry.
- Selling variance has rare, very large losses. The sample holds few of them. A small account cannot trade variance directly.
- Oil carry uses USO minus the front contract in place of the curve. Gold is not tested.
- The study uses Binance and the forward record uses OKX, so the coins can differ. Two older rules are recorded without costs of market impact.
- The joint correction covers the main tests on the page. It treats them as positively related and does not count settings that each group discarded.

## Market-implied outlook (2026-12-23)

- **Positioning at expiry (im-1.1):** max pain and "walls" are descriptions of open interest, not forecasts. Whether
  expiries pin prices or sweep walls is untested until 20 large expiries have settled (README). Touch chances use a
  driftless reflection approximation; path highs and lows come from the perpetual future, not the index.

- Status: PROTOTYPE. Rules and scoring: `research/implied/README.md`.
- **Risk-neutral chances:** option prices include what traders pay for protection, so falls look likelier than they turn out.
- **Expiries are not CQTI horizons:** the listed expiry closest to each horizon is used and its date shown. Nothing is interpolated,
  and nothing beyond the listed strikes is extrapolated.
- **Event markets** include a spread and fee and can be thin. Contracts with a gap wider than 10 cents get no price.
- **Snapshot time:** prices are read once at build time. Overlapping daily snapshots make the effective sample smaller than the count.
- Only Bitcoin and Ethereum options so far; no stock-index options or Fed funds futures.

## Forecast validation (2026-12-21)

- Status: PROTOTYPE. It measures the frozen `fc-1.1` forecasts and changes none of them. Rules: `research/forecasting/VALIDATION_PLAN.md`.
- **Reused test period:** the years since 2021 have been looked at several times. Good figures there describe the past. They prove no edge.
- **Effective sample size** is an estimate from the autocorrelation of errors. It is imprecise for monthly horizons.
- **Target or stop:** daily bars do not show whether the high or the low came first, so the stop counts first. The simulation has no drift,
  no overnight news and no change of regime beyond what past days contain.
- **Attribution** explains a model, not the market. Inputs that move together share credit in ways that are partly arbitrary.
- **Events:** only four kinds have official dates we can read. The surprise is the same-day move of the US 2-year yield, not a survey.
  There is no history of consensus forecasts, so none is shown.
- **Thesis against result** covers only days of history so far. It says nothing yet about the quality of the judgement.

## Forecasts and decisions (2026-12-18)

- Status: PROTOTYPE. No model beat the base rate in its test, so every decision is WAIT. Details: `research/forecasting/RESULTS.md`.
- Trigger, target and invalidation levels are arithmetic for a long position. They have not been tested as a trading rule.
- The recorded chances of target before stop use daily closes. The newer simulation uses highs and lows, so it finds more hits. The two are shown as separate methods.
- HOLD only means that no tested model argues for selling. CQTI does not know what the owner holds.
- The live record has very few outcomes (11 on 2026-12-21). Every accuracy figure on the page comes from a replay of past data.
- Macro inputs are latest revisions, not first releases. Economic surprises are not modelled.
- Live Bitcoin and Ethereum prices come from Binance's public stream, in USDT, and show only in the browser. They are never stored. They can differ
  from the Yahoo dollar closes. Some networks block Binance; the page then says that it cannot connect. TradingView and Binance see the visitor's internet address.
- Live TradingView charts are display only. TradingView's terms do not allow its data to be stored or used by models, and stock and
  fund data in the free chart are delayed. Indices are shown through CFDs and the 10-year yield through the IEF fund.
- ISM dates follow the usual release rule and are marked as expected.
- FRED is slow at times. If it fails for more than 48 hours, the macro models run without the missing series.
