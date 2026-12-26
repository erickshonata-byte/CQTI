---
name: research-test
description: CQTI's procedure for testing any new trading or forecasting idea, from written rules to a recorded verdict. Use whenever the user asks to test, backtest, check or add a signal, strategy, indicator, factor, premium, model or market pattern ("does X predict Y", "test this idea", "can we add this signal", "is there an edge in"), or asks to rerun or change an earlier test. Covers pre-registration, the pass rules, correction for luck, the trial register, recording failures and what may be said afterwards. Not for reading existing results or for market commentary (see market-notes).
---

# Research test

Turns one idea into one honest verdict. Most ideas fail. A recorded failure is a good result, and a rule
changed after seeing the numbers is not a result at all.

The method behind each step is in `quantitative-backtesting` and `quantitative-methods`. This skill is the order of work.

## 1. Look before you build

- Read `research/*/RESULTS.md` and search `research/trials/register.jsonl`. If the idea was tested, show that result first.
  A rerun needs a reason: new data, a corrected error, or a different question.
- Check that the data exist (`docs/DATA_PROVIDERS.md`). A missing series is reported, never filled in or approximated silently.
- Say what is already known about this history. If the pattern is famous, or an earlier CQTI test used the same years,
  no part of the sample is untouched, and the plan must say so.

## 2. Write the rules before any result

Create `research/<topic>/PREREGISTRATION.md` and `config/<topic>.yaml` with a version (for example `xx-1.0`). Good example:
`research/premia/PREREGISTRATION.md`. It must contain:

1. Status `HYPOTHESIS`, date, config version, CFA areas.
2. Who pays for this, why it could last, and what result would prove it wrong.
3. Data, dates, and known biases (dead companies or coins, revised figures, assumed publication dates).
4. Timing: decided at one close, traded at the next, first return after that.
5. Costs at normal and double size, taken from config.
6. Every setting to be tried. The first is the headline. The others check robustness and can never replace it.
7. The pass rules (step 4) and the minimum sample. Below the minimum, the verdict is "Too little data" whatever the numbers look like.
8. What a pass would and would not mean.

Show the user the plan in a few lines before the first run. Once a number has been seen, the file and the config are frozen.
A real error is fixed under a new version, with the old result kept and the reason written down.

## 3. Build and check the code

- Reuse: `python/cqti/research/stats.py` (HAC tests, bootstrap, deflated Sharpe, `benjamini_hochberg`),
  `backtesting/validation.py`, `models/premia.py`, `models/alpha.py`. Calculations go in `models/` or `python/cqti/`, not in a notebook.
- Tests in `tests/`, on seeded synthetic data labelled `SYNTHETIC`:
  - changing future data changes no past signal;
  - the rule returns no position when data are missing or the signal is weak;
  - one case small enough to check by hand;
  - random data do not pass.
- Make these pass before running on real data.

## 4. Pass rules

"Supported" needs all of these. Stricter is allowed, looser is not.

1. The 95% range of the main measure, at double costs, lies above zero (or above the stated benchmark).
2. The deflated Sharpe ratio is at least 0.95, counting every setting tried. For a forecast without a trading rule, it must beat
   the simple benchmark out of sample instead.
3. It holds in both halves of the sample.
4. Every listed setting has the right sign at double costs.
5. It survives a 10% false discovery rate within its own family of tests.

Report `p = 0.029 against a limit of 0.0286` as a miss. There is no "almost passed".

## 5. Run once and record

- Run the full plan once. If it crashes, fix the bug and say in the results that a partial run was seen, if one was.
- Write `results.json` from code and `RESULTS.md` from `results.json`: status, date, version, command, data range, a table with **every**
  test, what each one failed on, and what to keep in mind (did it fade, does it rest on a few days, what is not modelled).
- Add every setting to the register with `make_trial` and `TrialRegister.append_many`, usually behind a `--record-trials` flag as
  in `run_cqti.py premia`. The register is append-only and hash-chained. Never edit it.
- If the result goes on the dashboard, add its p-values to `premia_live.every_test`, which corrects all main tests on the page together.
- Update `CLAUDE.md` §16 and `docs/PROJECT_STATUS.md`. Keep failed tests: they are part of the count.

## 6. What may be said afterwards

| Result | Status | Say | Do not say |
|---|---|---|---|
| Fails any rule | `PROTOTYPE`, or `REJECTED` if falsified | "Not supported", and why | "Promising", "nearly works" |
| Passes on data already seen | `BACKTESTED` | "Worth recording forward" | "Edge", "signal", "ready to trade" |
| Too few observations | `PROTOTYPE` | "Too little data" | any performance claim |

- A pass starts a forward record: write down each decision before the outcome is known, in an append-only ledger, with the date of the
  first verdict fixed in advance (`research/premia/ledger.jsonl` waits 52 weeks).
- Only the owner approves paper trading, and only the owner writes `config/risk_limits.yaml`. Until then every proposal is VETO.
- The agent that built the test does not sign it off (`CLAUDE.md` §14). Offer a review by `risk-manager` or `quant-researcher`; start it only if the user agrees.

## Final check

- [ ] Rules and config written before the first result, and unchanged since
- [ ] Timing, dead assets and revised data handled or stated as a limit
- [ ] Double costs, every setting, both halves, and correction for luck reported
- [ ] Look-ahead, no-position and random-data tests pass, and the full test suite passes
- [ ] Failures are in `RESULTS.md` and in the register
- [ ] The answer to the user leads with the verdict and gives the uncertainty
