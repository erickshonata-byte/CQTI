# Forecasting and decision engine: results

## Forecast validation, `fv-1.1` (2026-12-21)

Measures the frozen `fc-1.1` forecasts. It changes none of them, and every decision stays WAIT. Status: **PROTOTYPE**. Rules and corrections:
`VALIDATION_PLAN.md`. Test period since 2021, nine markets. Intervals are 95%, from a block bootstrap. Reproduce:
`python run_cqti.py dashboard --no-ingest --no-record`; the figures are under `intel` in `reports/dashboard/2026-12-21/data.json`.

**Chance of a rise against the base rate**

| Horizon | Forecasts | Independent, about | Skill, published method | Skill, models chosen before 2021 |
|---|---|---|---|---|
| 1 day | 14,837 | 5,596 | +0.06% (-0.04 to 0.18) | -0.06% (-0.18 to 0.05) |
| 1 week | 14,797 | 1,395 | +0.08% (-0.27 to 0.44) | -0.21% (-0.43 to -0.00), worse |
| 2 weeks | 14,748 | 674 | -0.18% (-0.86 to 0.51) | -0.42% (-1.09 to 0.28) |
| 1 month | 14,646 | 300 | -0.33% (-1.69 to 1.01) | -0.56% (-1.01 to -0.13), worse |

- No model beat the base rate at any horizon with all markets together. Of 76 pairs, 23 were clearly worse. The 13 basic models act like
  about four independent opinions.
- Of 88 splits by market, trend and volatility, 1 was clearly better (Bitcoin, one day) and 7 clearly worse. About 2 good ones are expected by luck.

**Price ranges**

- On average they held at the stated rate: the 80% range held 79.3% to 79.8% of the time at the four horizons. One of 12 checks failed: the
  50% range at one day (48.7%, 47.6 to 49.8).
- **They are not right in every state.** One week ahead, the 80% range held 73% in calm markets (70 to 77) and 87% in turbulent ones (85 to 90).
  So ranges are too narrow when volatility is low and too wide when it is high. This is the clearest thing to improve, and needs a new version
  with its own plan.
- Scaling to current volatility beat fixed-width ranges at one day (+2.4%) and one week (+0.9%), not clearly at longer horizons.

**Target or stop first** (about 2,950 tests a horizon)

| Within | Target, forecast / happened | Stop, forecast / happened | Skill against past frequencies |
|---|---|---|---|
| 1 day | 0.2% / 0.1% | 1.2% / 0.9% | +0.0% (-0.6 to 0.5) |
| 1 week | 4.5% / 4.4% | 15.9% / 14.2% | -1.5% (-2.9 to -0.3), worse |
| 2 weeks | 12.4% / 13.1% | 29.6% / 27.3% | -1.8% (-3.5 to -0.1), worse |
| 1 month | 24.5% / 28.9% | 44.1% / 40.8% | -1.2% (-3.3 to 1.1) |

- The averages are close, but the simulation does not beat simple past frequencies. It puts stops slightly too high and, at one month, targets too low,
  partly because it assumes no drift.
- After double costs no market has a positive average result over one week.

**Events**

- Only 5 of 36 market and event pairs show clearly larger moves. The largest: gold after a Fed decision, 1.9 times a normal move (1.6 to 2.2).
- Ranges that widen on event days were not clearly better: +0.04% at one day (-0.03 to 0.12), +0.02% at one week (-0.04 to 0.08). Not adopted.

**Attribution**

- Between 49% and 57% of the inputs of the four multi-input models reduced their error since 2021. That is near a coin flip.

**First run and corrections.** The first run (`fv-1.0`) had two errors. Its simulation contained a hidden gain, so gold and oil looked profitable over one week, and
gold was measured before the Fed news instead of after it (0.75 times a normal move). After the first repair, turbulent paths still lost too much, so a second
one followed. Calibration, ranges and splits did not change. Barrier skill at one week was -1.5% in both versions.

## Second run, `fc-1.1` (2026-12-18)

One candidate was added, a volatility-adjusted ensemble, and three outputs: fall, flat or rise; target before stop; and separate
decisions for new and existing positions. The rules were written in `PREREGISTRATION.md` before the run. Closes to 2026-12-17.

- **Again 0 of 36 tests passed.** 26 of the 36 selected models did worse than the base rate. The lowest p-value was 0.20.
- The new ensemble beat the base rate in 9 of 36 market and horizon pairs, none with p below 0.10 (lowest 0.16). It was selected three
  times (gold at 5 and 10 days, p 0.35 and 0.27; the dollar at one day, p 0.30) and failed each time. It is not retained as a forecast.
- Of all 648 combinations, 15 had p < 0.10. Luck alone would give about 65.
- The shares for fall, flat and rise scored better than even thirds in 35 of 36 pairs (Brier 0.592 to 0.669, against 0.667). That gain
  comes from past drift and the width of the flat band. It is not skill in direction.
- Target-first and stop-first chances differed from what happened by 1.3 points on average, and 6.8 at most, over 72 comparisons.
- Decisions: WAIT for new positions and HOLD for existing ones, on all nine markets.
- The test period is the same one, so this is a second look at it. Of the 36 new variants, the 25 that traded are in the trial register.
  The other 11 never traded, so they have no Sharpe ratio.

# First run, `fc-1.0`

- Status: **PROTOTYPE**. Nothing is validated. Every decision is WAIT (NO TRADE).
- Run 2026-12-18 on closes to 2026-12-17, model version `fc-1.0`. Rules: `PREREGISTRATION.md`, fixed before the run.
- Reproduce: `python run_cqti.py dashboard --no-ingest --no-record`. All scores: `reports/dashboard/<date>/data.json`.
- Historical simulation, not investment advice.

## Answer

**0 of 36 tests passed.** No model told the direction of these markets better than the base rate (the past share of rising periods).
The price **ranges** did hold: they are the useful output.

- 29 of the 36 models chosen on data before 2021 did worse than the base rate afterwards. The lowest p-value of the 36 was 0.20.
- Of all 612 model, market and horizon combinations, 15 had p < 0.10 since 2021. Luck alone would give about 61.

## Models implemented

13 single models and 4 ensembles (`models/forecasting.py`), listed in the preregistration. Forecasts for 1, 5, 10 and 20 trading days
(1, 7, 14 and 30 days for crypto). The published forecast is volatility-scaled history: past moves divided by the volatility known at
the time, rescaled to today's volatility. It has no view on direction beyond past drift.

## Results by market, one week ahead, since 2021

"Correct / rose" compares the model's hit rate with the share of weeks that rose. Equal numbers mean the model always said "up".

| Market | Chosen before 2021 | p | Correct / rose | Best since 2021, with hindsight | p |
|---|---|---|---|---|---|
| S&P 500 | Markov volatility state | 0.88 | 58% / 58% | Gradient boosting | 0.21 |
| Nasdaq 100 | Breakout range | 0.92 | 57% / 57% | Ridge regression | 0.40 |
| Dow Jones | Markov volatility state | 0.20 | 56% / 56% | Markov volatility state | 0.20 |
| Bitcoin | Bollinger band | 0.89 | 49% / 50% | RSI | 0.18 |
| Ethereum | Moving averages | 0.44 | 51% / 50% | Breakout range | 0.23 |
| Gold | 20-day z-score | 0.82 | 56% / 56% | 12-month momentum | 0.11 |
| WTI crude | 5-day reversal | 0.99 | 49% / 53% | 12-month momentum | 0.94 |
| Dollar index | 12-month momentum | 0.63 | 53% / 53% | Markov volatility state | 0.10 |
| US 10-year yield | 20-day z-score | 0.91 | 47% / 53% | Ridge regression | 0.12 |

The last two columns are hindsight and must not be used to choose a model.

## Results by regime, one week ahead, all markets

| Regime | Highest t-statistic | Model |
|---|---|---|
| Strong uptrend | 0.7 | 12-month momentum |
| Weak uptrend | 0.3 | 3-month persistence |
| Range-bound | 2.1 | Equal-weight ensemble |
| Weak downtrend | -0.3 | none beat the base rate |
| Strong downtrend | 1.7 | 3-month persistence |
| High volatility | 0.6 | Ridge regression |
| Low volatility | 1.3 | Equal-weight ensemble |

One value above 2 among 119 cells is what luck produces. The equal-weight ensemble had a small gain in 7 of 9 markets, none of them
reliable at one week. It is a hypothesis for the live record, not a finding. No ensemble earned a place over the base rate.

## Calibration and ranges

- Ranges since 2021, over 36 market and horizon pairs: the 50% range held 43% to 52% of the time, the 80% range 77% to 82%, and the 95% range 94% to 96%.
- One range failed its gate and is not shown: the 50% range for the dollar index at one month (43%).
- Forecast chances between 48% and 62% matched outcomes between 48% and 59%. High forecasts were slightly too high (62% forecast, 56% happened).
- The central forecast was no better than "no change", except for US stock indices at longer horizons, where it only captures upward drift
  (S&P 500 at one month: error 0.93 times that of no change).

## Data required

- Daily bars: the nine markets, and SPY, QQQ, DIA, GLD, USO, UUP and IEF as tradable stand-ins (Yahoo; Binance for the latest crypto days).
- Macro: FRED and US Treasury series (2-year and 10-year yields, fed funds range, breakeven, core CPI, unemployment, claims, Fed balance sheet, RRP, TGA), and the VIX, HYG and IEF.
- At least 756 bars to train, and 200 forecasts before 2021 to choose a model.

## What happened during the run

1. The first run lacked the FRED 2-year yield because the download timed out, so the models with macro inputs were incomplete. Result: 0 of 36.
2. The series was downloaded and the study rerun with every registered input. Four selected models changed. Result: again 0 of 36. This is the reported run.
3. No model, parameter, threshold or rule was changed after seeing results. Only download time, speed, layout and wording were.

The 449 combinations that traded are in `research/trials/register.jsonl`. The other 163 never traded, so they have no Sharpe ratio.

## Limits

- The test period was used in earlier CQTI work. Only the live record is untouched evidence, and it has no outcomes yet.
- Macro data are the latest revisions, shifted by a typical publication delay. Consensus surprises cannot be tested without a paid history.
- Markets were chosen today. Futures and dollar closes are research grade. The crude series jumps when the contract rolls.
- Scenario assumptions, catalysts and macro arrows are judgement. They change no probability.
- Without `config/risk_limits.yaml` the risk engine vetoes every position, so even a supported model would give WAIT.

## Remaining work

1. Run the dashboard daily so the live record grows. About 100 outcomes are needed before accuracy means much, and weekly forecasts overlap.
2. Point-in-time macro data (ALFRED vintages) and a consensus history, if a source is approved.
3. New hypotheses need a new model version and a new preregistration. Do not tune `fc-1.1`.
