# Volatility regression, price line and alpha: rules (2026-12-24, before any result)

Status: HYPOTHESIS. CFA areas: Quantitative Methods, Portfolio Management. Settings: `config/alpha.yaml` (al-1.0). Data: stored Yahoo daily bars from 2010, and the saved results of the strategy laboratory and premia study.
Already known before this plan: the results of those two studies, including that funding carry earned most of its money in 2020 and 2021.

## 1. Volatility regression (7 markets, next week and next month: 14 tests)
Idea: large moves cluster, so past movement says how much a price will move, not which way.
- Daily variance: overnight move squared plus the Garman-Klass range estimate. Target: the log of volatility over the next week or month.
- Ordinary least squares on the logs of volatility over the last 1, 5 and 22 sessions, plus the log of the VIX for funds. Fitted on all finished past outcomes, refitted every 21 sessions, first forecast after 1,000 outcomes.
- Accuracy: out-of-sample R2 against the past average known at the time. Rivals: the last 22 sessions repeated, and EWMA (0.94).
- **Pass:** lower squared error than both rivals (one-sided HAC test against the better rival, false discovery rate 10% over the 14 tests), and R2 above zero in both halves.
- The 80% range comes from past fitting errors. Its hit rate is reported.
- The same regression, dates and markets are also used on returns instead of volatility, as a comparison. No pass is possible there.
- A pass says volatility is predictable. It is not a trading edge, so these tests stay out of the combined count of return tests: many easy passes would loosen that correction.

## 2. Straight line through price
Log price on time, last 756 sessions, extended 21 sessions, for the S&P 500, repeated every 21 sessions. Report the fit inside the window, and the forecast error against "no change". It is a demonstration, not a signal.

## 3. Alpha
- Weekly returns above Treasury bills, after costs. Regression with HAC errors. Alpha is the return left after the market exposure is removed.
- 8 fund strategies and oil carry against stocks, Treasuries, gold and oil together. 4 coin rules against Bitcoin and Ethereum together. Alpha against the main market alone is shown next to it.
- **Alpha found** only if: it survives a 10% false discovery rate over the 13 rules, is above zero in both halves, and is above zero in the last 156 weeks. This does not replace each strategy's own main test, which is shown beside it.
- Volatility sales are left out: they are measured in points, not in return on capital.
- 23 markets and companies against the S&P 500 over the last 156 weeks: descriptive. The companies were chosen because they are large today, which flatters them.
- **Does alpha last?** Sector funds ranked on alpha over 52 weeks, compared with their alpha over the next 13 weeks. One test: the average rank correlation over separate quarters is above zero.
