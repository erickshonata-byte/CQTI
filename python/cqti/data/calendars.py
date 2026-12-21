"""Expected trading sessions, used only to *report* missing sessions (never to fill them).

US exchange calendar is an approximation of NYSE full-day holidays built from pandas holiday
rules. It does not model ad-hoc closures (e.g. 2001-09-11..14, 2012-10-29..30 Hurricane Sandy,
national days of mourning such as 2018-12-05, 2025-01-09) or early closes. Those appear as
"missing" sessions in validation reports and must be reviewed, not filled.
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday)


class NYSEApproxCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def expected_sessions(asset_class: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Expected daily session dates (UTC midnight) between start and end inclusive."""
    start = pd.Timestamp(start).tz_localize(None).normalize() if pd.Timestamp(start).tzinfo else pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).tz_localize(None).normalize() if pd.Timestamp(end).tzinfo else pd.Timestamp(end).normalize()
    if asset_class == "crypto":
        days = pd.date_range(start, end, freq="D")
    else:
        hol = NYSEApproxCalendar().holidays(start, end)
        days = pd.bdate_range(start, end, freq="C", holidays=list(hol))
        # New Year's Day falling on Saturday is NOT observed on the prior Friday by NYSE.
        days = days.union(pd.DatetimeIndex([d for d in hol if d.month == 12 and d.day == 31]))
    return pd.DatetimeIndex(days).tz_localize("UTC")


def next_open_utc(bar: pd.Timestamp, asset_class: str) -> pd.Timestamp:
    """UTC time of the first expected open after daily bar `bar` (09:30 New York; 00:00 UTC for
    crypto). Ad-hoc closures are not modelled (see module docstring)."""
    d = expected_sessions(asset_class, bar + pd.Timedelta(days=1), bar + pd.Timedelta(days=10))[0]
    if asset_class == "crypto":
        return d
    return (d.tz_convert(None).tz_localize("America/New_York")
            + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")


def session_close_utc(session_dates: pd.Series, asset_class: str) -> pd.Series:
    """UTC timestamp at which a daily bar is final (point-in-time availability)."""
    d = pd.to_datetime(session_dates, utc=True)
    if asset_class == "crypto":
        return d + pd.Timedelta(days=1)          # UTC daily bar completes at next midnight
    local = d.dt.tz_convert(None).dt.tz_localize("America/New_York") + pd.Timedelta(hours=16)
    return local.dt.tz_convert("UTC")
