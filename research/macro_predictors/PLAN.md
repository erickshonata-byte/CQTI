# Can macro indicators predict US stocks? Rules written before the first run

- Status: HYPOTHESIS until the run. Written 2026-12-24. Code: `study.py` in this folder. CFA areas: Economics, Quantitative Methods.
- Markets: S&P 500 and Nasdaq Composite, month-end prices without dividends, minus the 3-month bill.
- Horizons: 1, 3 and 12 months. 17 indicators x 3 horizons x 2 markets = 102 tests. Every one is reported.

**Indicators, and the direction fixed in advance** (+ means: a high value should be followed by higher returns)

yield curve 10y-3m (+), credit spread Baa-10y (+), change in credit spread over 3 months (-), excess bond premium (-), VIX (+),
variance premium: VIX squared minus last month's realised variance (+), unemployment against its 12-month low (-), jobless claims against a year ago (-),
national activity index, 3-month average (+), financial conditions index (-), inflation, year on year (-), change of Fed funds over 12 months (-),
change of the 10-year yield over 3 months (-), building permits against a year ago (+), real money growth (+), CAPE (-), price against its 10-month average (+)

**Timing.** Market prices are used at the month end. Monthly statistics are used one month late. Weekly ones are averaged over the month.
Today's revised figures are used, not first releases, which flatters activity, money and financial-conditions indicators.

**Out-of-sample test.** From January 2000, a regression on past data only, refitted every month, against the plain past average. If the fitted slope has the wrong sign,
the average is used. Only outcomes already finished at the forecast date enter the fit. Score: share of squared error removed (out-of-sample R2).
p-value: Clark-West, one-sided, Newey-West errors with lag horizon + 3.

**Supported** only if: out-of-sample R2 above zero, above zero in both halves (2000-2012, 2013 on), and it survives a 10% false discovery rate over all 102 tests.

**Second question, risk instead of direction.** Does the indicator rank the months before an S&P 500 fall of 10% or more from that month end within 6 months?
Measured by AUC (0.5 is a coin toss), whole sample, direction as above except VIX, credit spread and variance premium, where high means danger. 95% range from a 24-month block bootstrap. Descriptive.

**Third question, what moves with stocks on the same day or month.** Descriptive: monthly regression on changes of yields, credit spread, oil and dollar; stock-yield correlation above and below 3% inflation;
average size and direction of moves on past Fed, GDP and PCE days. None of this is a forecast.

**Change before any result (2026-12-24).** The Federal Reserve site refused automated requests for the excess bond premium, so that indicator is dropped: 16 indicators, 96 tests.
