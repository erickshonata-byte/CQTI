# How much does missing failed companies flatter results?

- Status: PROTOTYPE, a measurement and not a strategy. Method written 2026-12-25 before the first run. Code: `study.py`. CFA areas: Quantitative Methods, Equity Investments.
- Why: Yahoo has no prices of companies that were taken over or failed. No free source without a key was found for them. So the bias is measured, not removed.

**Method, fixed in advance**
1. Membership: S&P 500 tickers on 4 January 2010 (public list by fja05680, MIT licence) against tickers now. A renamed company counts as gone, so the share is an upper bound.
2. Buying today's members in equal parts since 2010, reset monthly, against RSP, a real fund that held the equal-weight index with every loser in it. Both with dividends.
   The yearly gap is the bias, apart from the fund's fee (about 0.2% a year) and its quarterly reset. 95% range: block bootstrap of the monthly gap, 12-month blocks.
3. Momentum (past 12 months without the last, best tenth minus worst tenth, monthly): today's members against the CRSP-based portfolios of the Kenneth French library, which
   include failed companies. The two also differ in universe and weighting, so this gap is indicative only. Before costs.

## Results (2026-12-25, numbers in `results.json`)

- **Membership:** 242 of 500 tickers of January 2010 (48%) are no longer in the index. Renamed companies are part of that.
- **Equal parts since 2010:** today's members 18.2% a year, RSP 12.4%, SPY 13.7%. The gap is 5.8 points a year; the average monthly gap, times twelve, is 5.0 points
  (95% range 4.2 to 6.0). 100 dollars became 1,689 on paper against 724 in the real fund. Part of the gap is hindsight of another kind: many of today's members joined after they had already risen.
- **Momentum since 2010, before costs:** 5.1% a year on today's members (range -3.0 to 12.6), 6.8% in the CRSP-based portfolios (range -4.9 to 16.7). Neither is clearly above zero, and
  the two do not differ enough to say more. Since 1927 the CRSP-based one made 13.6% a year.
- **Meaning:** a rule that buys large US shares chosen today can show 5 to 6 points a year that nobody could have earned. Compare such rules with today's members in equal parts, never with SPY.
