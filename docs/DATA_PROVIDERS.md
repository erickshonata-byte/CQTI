# Data Providers — limitations and licensing

Status: Stage 19–20 infrastructure. Code: `python/cqti/data/`.

## Pipeline

```
provider.fetch_ohlcv ─► data/raw/<provider>/<symbol>/<retrieved_utc>.parquet + .json   (immutable)
        │ normalize (canonical schema, python/cqti/data/schema.py)
        ▼
validate_ohlcv ─► data/processed/ohlcv/<asset_class>/<symbol>.parquet + _validation.json
        │        └► data/processed/quarantine/<symbol>.parquet (rejected rows + reason)
        ▼
data/market/ohlcv/asset_class=<ac>/<symbol>.parquet + .lineage.json
        ▼
data/cqti.duckdb : VIEW ohlcv  (read from Python, R via duckdb/arrow, Stata via scripted export)
```

**Validation rules** (`validation.py`):

| Check | Action |
|---|---|
| Missing columns or wrong dtypes | fails the report |
| Byte-identical duplicate rows | collapsed and noted |
| Conflicting duplicate timestamps | all copies quarantined |
| Missing OHLC, prices ≤ 0, negative volume | quarantined |
| Invalid OHLC (high below max(O,C,L), or low above min(O,C)) | quarantined |
| Missing adj_close, extreme return, stale run | flagged only (kept, not removed) |
| Missing sessions versus the expected calendar | reported only |
| Missing-session ratio above `max_missing_session_ratio` | fails the report |

**Nothing is filled, interpolated or forward-filled at ingest.**

**Time keys.**
- `ts` is the session date at 00:00 UTC.
- `available_at` is when the bar is final:
  - US instruments: 16:00 America/New_York, in UTC.
  - Crypto: the next 00:00 UTC.
- Research and backtests must only use a bar after `available_at`.

**Calendar.**
- `calendars.py` approximates the NYSE full-day holiday calendar.
- It does **not** model ad-hoc closures, such as:
  - 2001-09-11 to 09-14
  - Hurricane Sandy, 2012-10-29 and 10-30
  - national days of mourning, e.g. 2018-12-05 and 2025-01-09
- It also does not model early closes.
- These closures therefore appear as reported "missing sessions". Review them; never fill them.

## Adding a provider

1. Subclass `DataProvider` (`providers/base.py`).
2. Implement `fetch_ohlcv`. It must raise `ProviderError` on empty or failed results; never return placeholder data.
3. Implement `normalize`.
4. Set `license_note` and `limitations`.
5. Register it in `providers/__init__.py:get_provider`.
6. Add an offline test using a fake or recorded response.

## yfinance (initial provider)

| Aspect | Note |
|---|---|
| Access | Unofficial library over Yahoo Finance endpoints. No SLA; may throttle, break or change without notice. Retries with backoff, then `ProviderError`. |
| Licence | Yahoo terms of service: personal/research use. **Not licensed for redistribution or commercial use.** Raw files stay local (`data/` is git-ignored). |
| Survivorship | Only currently listed tickers resolve. Delisted securities are generally unavailable. **Every equity-universe result built on this provider is survivorship-biased and must say so.** |
| Point-in-time | No vintages. History, dividends and adjustment factors can be revised retroactively. The raw layer keeps each retrieval with a timestamp and hash, so revisions are detectable across snapshots. |
| Adjustments | Requested with `auto_adjust=False`, so raw OHLC and `adj_close` are both stored. Yahoo's adjustment method is not fully documented. `adj_close` adjusts for splits and dividends; raw OHLC are split-adjusted by Yahoo. |
| Corporate actions | `dividends` and `splits` are stored as reported. |
| Crypto | 24/7, UTC day bars. Aggregated from venues Yahoo selects; not exchange-specific. |
| Fundamentals | Annual statements, about four periods, as restated, no filing dates. Stored raw under `data/raw/`; availability = period end + an assumed lag. |
| Treasury yields (`^TNX`, `^IRX`) | Quoted in percent. `^IRX` has 9 bars at or below zero, which validation quarantines. Not patched. |
| Indices (`^GSPC`, `^VIX`) | Not directly tradable; use them as benchmarks or signals only. Volume may be zero or meaningless. |
| Weekend bars | Futures and currencies get a Sunday bar for the first hours of Monday's session. It is not a close, so it is not stored. |

## Added 2026-12-25: free sources against known data gaps (no key)

| Source | Closes which gap | Limits |
|---|---|---|
| SEC company facts (`fundamentals/edgar.py`) | real filing dates and the figures as filed, about 18 fiscal years per company | US filers of 10-K only; items a company does not tag come from Yahoo and are named in the report |
| Cboe index files (`data/crosscheck.py`) | the publisher's own VIX bars: 13 wrong Yahoo bars since 2010 are replaced at every ingest and listed in the lineage file. S&P 500 closes are compared only | each source had one wrong S&P 500 close since 2010 (Cboe 2019-02-28, Yahoo 2021-08-11), so neither overrides the other |
| Coinbase, US Treasury (FRED), State Street fund values | second source for BTC, ETH, the 10-year yield, SPY, XLE and XLK. Compared, never overwritten. `python run_cqti.py crosscheck` covers the whole history; the dashboard checks the latest closes | crypto closes differed by more than 1% on many days before 2020, because Yahoo mixes exchanges. Since 2023 the typical gap is about 0.02% |
| ALFRED, the archive of past FRED versions (`research/macro_predictors/first_release.py`) | macro figures as first known | jobless claims, national activity and financial conditions have short archives |
| Kenneth French portfolios, S&P 500 member history (`research/survivorship/`) | size of the bias from missing failed companies | portfolios only, no single failed company |

**Tried and not used:** Stooq (asks for a browser check, which CQTI does not bypass), Nasdaq's site (no answer), Cboe price history of single shares (refused),
Yahoo for failed companies (Twitter, SVB, First Republic, Bed Bath & Beyond and Activision all return "not found").

## Research desk sources (free, no key, stored locally)

| Source | Used for | Note |
|---|---|---|
| State Street fund files | fund shares and value, so flows | one fund family; splits are removed |
| Kenneth French data library | academic factors | published with a delay of weeks |
| Deribit, OKX | implied volatility, funding, open futures | public market data only, no account |
| Deribit (options, index, delivery prices), Kalshi | market-implied chances: option-implied outcomes for BTC and ETH, Fed decision, Fed rate and CPI event markets | public market data only, no account or key; research display, never a model input |
| DefiLlama | dollar stablecoins in circulation | aggregated by the site |
| Office for National Statistics, Bank of England, ECB | UK and euro area figures | latest revisions |
| Federal Reserve, Bureau of Economic Analysis | past dates of Fed decisions, minutes, PCE and GDP releases | dates only, kept in `data/processed/event_dates.json`; BLS refuses automated requests, so past CPI and payroll dates are missing |
| FRED | US production, housing, debt, spreads | one request at a time; stops at the first refusal |
| Robert Shiller (shillerdata.com) | US prices, profits and CAPE since 1871 | monthly, old Excel format |
| Aswath Damodaran (NYU) | implied equity risk premium | monthly; the file counts dates from 1904 |
| TradingView widgets, Binance public stream | live prices in the browser | display only, no account; never stored or used by a model |
| Wikipedia | S&P 500 member list | today's members only |
| Binance futures and file archive | daily prices, dollar volume and funding of every coin future since 2019, dead coins included | used only by `run_cqti.py premia`; no key. Names come from the archive, so removed coins are found. Stored in `data/raw/premia/` with a manifest |
| OKX (instruments, candles, funding) | weekly forward record of the coin rules | public, no account. Used because Binance futures may not answer from GitHub's machines |
| Yahoo Finance | member prices, options, analyst estimates | see above; personal research only |

## Not available yet (needs a licensed or alternative source)

- Point-in-time fundamentals of companies outside the SEC, and quarterly ones (only annual reports are read).
- Delisted-security histories (shares and funds). Tiingo's public ticker list names Twitter, SVB, First Republic and about 20,000 other ended listings, but its prices need a free personal account; prices not tested. Dead coin futures are covered since 2026-12-24.
- Single futures contracts after they expire, so no true oil or gold curve history.
- Deribit's volatility index history: Deribit had switched the method off on 2026-12-24. Saved copies start in July 2024.
- Intraday bid/ask quotes, which would allow empirical spread estimates.
- Borrow rates.

Until these exist, cost assumptions in `config/cqti.yaml` are documented assumptions, not measurements.
