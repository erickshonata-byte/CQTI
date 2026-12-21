# Forecast validation, barriers, attribution and events: rules written before the first run

- Status: PROTOTYPE. Written 2026-12-21, before any result below was computed. Parameters: `config/forecast_validation.yaml` (`fv-1.0`).
- CFA areas: Quantitative Methods, Economics, Portfolio Management, Ethical and Professional Standards.
- This adds measurement to `fc-1.1`. It changes no forecast, model, threshold, decision or recorded row.
- The period since 2021 has now been used several times. These figures describe the forecasts. They cannot promote a model. Only the
  rules in `PREREGISTRATION.md` can do that, and only the live record is untouched evidence.

## 1. Calibration

- Input: the walk-forward chances of a rise already made by `fc-1.1`, test period only. Benchmark: the base rate known when each forecast was made.
- Scores: Brier score, Brier skill score (1 minus the ratio to the benchmark), log loss, average gap, reliability by five equal groups.
- Uncertainty: 95% intervals from a circular block bootstrap over dates. All markets of a date stay together, so shared moves are not
  counted twice. Block length: at least twice the horizon.
- Effective sample size: the number of independent forecasts that would give the same uncertainty, from the autocorrelation of the forecast error.
- "Better than the benchmark" is said only if the whole interval of the skill score is above zero, "worse" only if all of it is below.
  Otherwise "no clear difference".
- Splits: market, horizon, trend regime, volatility regime. With this many cells some will look good by luck, and the page must say so.

## 2. Ranges

- Coverage of the 50%, 80% and 95% ranges with block-bootstrap intervals.
- Sharpness test: pinball loss of the published quantiles against quantiles from past moves that are not rescaled to current volatility.

## 3. Barriers

- Question: does the traded instrument reach the target before the stop? Stop 2.5 times the 14-day average range, target 1.5 times the stop,
  as in `fc-1.1`.
- Method: simulated paths. Whole past days (open, high, low, close in volatility units) are drawn in blocks. Volatility updates along each
  path. The average move is zero, because no test supports a drift. If both levels are touched in one day, the stop counts first. A gap
  through a level fills at the open.
- Replay since 2021, every fifth day, with data of that day only. The outcome comes from real highs and lows. Score: three-outcome Brier
  against the past frequency of each outcome.
- The expected result is after double costs. The grid of other stops and targets is for understanding. Its best cell is not a recommendation.

## 4. Attribution

- Shapley values (sampled permutations against past rows) for the four models with several inputs. They must add up to the forecast.
- Importance: rise in log loss since 2021 when one input is shifted in time. Stability: share of refits in which the input pushed the same
  way as in the latest fit.
- Attribution explains a model, not the market. None of these models passed its test.

## 5. Events

- Events with exact official dates: Fed decisions and minutes (Federal Reserve), personal income with PCE inflation, and GDP (BEA).
  CPI and payroll dates are not used, because BLS refuses automated requests.
- There is no free history of consensus. "Surprise" therefore means the change of the US 2-year yield on the day. That is a market reading,
  not a survey, and it is known only after the event, so it cannot be traded.
- Test: are ranges that widen on event days better? Event-day volatility is estimated from past events only (at least 24). Two tests, one day
  and one week ahead, all markets together, pinball loss against the published ranges. The idea counts as supported only if the whole
  interval is above zero in both. The recorded `fc-1.1` ranges stay as they are in any case.

## 6. Path tracking

- Every recorded forecast is kept. A later forecast for the same target day is a revision and gets its own row.
- Shown: error of the first and the latest forecast for the same day, range coverage, and the thesis written at the time.

## 7. Corrections after the first run (`fv-1.1`, 2026-12-21)

Written after the first run was seen. They fix errors of measurement. No setting was chosen for its score. Both runs are in `RESULTS.md`.

- **Hidden drift.** The simulation set the average *log* move to zero. The average *price* then still rises, most for volatile markets, so some
  trades looked profitable after costs. A first repair moved all paths by one common factor. That left a loss in turbulent paths, so each
  path is now corrected for its own volatility. Holding has no expected gain. A small loss before costs remains for stops, mostly in crypto,
  because some past dips recovered after a stop would have sold. That is a property of the past days, not an error.
- **Wrong session for gold.** Gold futures settle at 13:30 New York time, before the Fed decision and minutes at 14:00. The reaction falls
  in the next session, and is now counted there.
