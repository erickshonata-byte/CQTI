# Can macro indicators predict US stocks? Results (2026-12-24)

Status: **PROTOTYPE, 0 of 96 supported.** Rules: `PLAN.md`. Numbers: `results.json`. Run: `python research/macro_predictors/study.py`. The 96 tests are recorded there, not in the trial register.

- Direction: none of 16 indicators beat the plain past average reliably at 1, 3 or 12 months from 2000 on. 17 of 96 had an out-of-sample R2 above zero, 5 had p below 0.05 (about 5 expected by luck), none survived the correction.
- Best: inflation (lower inflation, higher later returns). S&P 500, 3 months: R2 3.7%, p 0.006. The hit rate was 65.8% against 64.9% for always saying "up".
- Risk (falls of 10% or more within six months, S&P 500): price against its 10-month average AUC 0.66, VIX 0.65, financial conditions 0.64, building permits 0.63, activity 0.62. All ranges exclude 0.5, but this is
  in-sample, uses revised data and was not corrected for 16 looks.
- Same month: changes in yields, credit spreads, oil and the dollar explain 29% of S&P 500 moves and 21% of Nasdaq moves. This needs the changes themselves, so it is not a forecast.
- Fed days: S&P 500 average +0.29% in 2012-2015 (32 days) and +0.02% from 2016 (87 days).

## First-release rerun, mp-1.1 (2026-12-25)

Status: **PROTOTYPE, 0 of 96 supported.** Numbers: `first_release.json`. Run: `python research/macro_predictors/first_release.py`.

- Unemployment, inflation, building permits and real money growth, rebuilt from figures as first known, score almost the same as with revised figures. The largest change in
  out-of-sample R2 is 0.2 points. Revisions did not flatter these four.
- Inflation stays the best of them: S&P 500, 3 months, R2 3.6% (3.7% revised), p 0.006. It still does not survive the correction for 96 tests.
- Jobless claims, national activity and financial conditions still use revised figures.
