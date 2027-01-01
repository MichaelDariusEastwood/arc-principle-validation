#!/usr/bin/env python3
"""Unit 87's day's rate of US dollars to the pound, read without a key from a published reference rate.

Line 254 (Money): the journal 'converts each day's charges into pounds once, at the day's rate: the rate of US dollars
to the pound that the pre-flight records with its source, recorded again before the first block of each later day of
the run'. The text does not say who records the later days' rates; decision E1327 (question 14) rules that the run's
code reads a published reference rate without a key, recording its value and source, and waits for the author only
where the read fails.

The reference rate is the Bank of England's daily series XUDLUSS, 'Spot exchange rate - US $ into Sterling', which is
US dollars to the pound, the form line 254 names. Its public download, as the Bank's database help page documents it
(https://www.bankofengland.co.uk/boeapps/database/help.asp, read 17 December 2026): the base link
_iadb-fromshowcolumns.asp?csv.x=yes with Datefrom and Dateto (DD/Mon/YYYY, or now), SeriesCodes, UsingCodes=Y and
CSVF; CSVF=TN gives a table without titles. One read of the series on 17 December 2026 confirmed the title above and
rows of the form '01 Dec 2026,1.3028'.

The value is kept as the Bank writes it ('kept as written', RECORD_LAYOUT), with its source: the address read, the
series, the observation's date, and the time the code read it. The newest observation on or before the day is taken
(the Bank publishes once a business day, so on a weekend or before its daily publication the latest is an earlier
day's), and one older than MAX_AGE_DAYS is refused, so that the author is asked instead of a stale rate passing.

No key, no cookie and no personal identifier is sent: a generic client name only. No proxy and no redirect.

Standard library only. Python 3.9 or later. Its tests read a fixture; no test reads the network.
"""
from __future__ import annotations

import datetime as dt
import re
import urllib.error
import urllib.request
from typing import Callable, Dict, Optional

SERIES = 'XUDLUSS'
BASE = 'https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp'
USER_AGENT = 'u87-reference-rate/1.0'
MAX_AGE_DAYS = 5
MAX_BYTES = 200_000
ROW = re.compile(r'^\s*([0-9]{2}) ([A-Z][a-z]{2}) ([0-9]{4})\s*,\s*([0-9]{1,4}\.[0-9]{1,8})\s*$')
MONTHS = {m: i for i, m in enumerate(('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov',
                                      'Dec'), start=1)}


class RateUnavailable(Exception):
    """No published rate could be read for the day; the run waits for the author to record one (E1327, q. 14)."""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def address(day: dt.date) -> str:
    """The download address for the ten days up to the day, as the Bank's help page documents it."""
    start = day - dt.timedelta(days=10)
    names = {i: m for m, i in MONTHS.items()}
    fmt = lambda d: f'{d.day:02d}/{names[d.month]}/{d.year}'  # noqa: E731  (never the locale's month names)
    return (f'{BASE}?csv.x=yes&Datefrom={fmt(start)}&Dateto={fmt(day)}&SeriesCodes={SERIES}&CSVF=TN'
            f'&UsingCodes=Y&VPD=N')


def http_get(url: str, timeout: float = 30.0) -> bytes:
    """One GET, with a generic client name and no redirect followed. Used only by the run, never by a test."""
    opener = urllib.request.build_opener(_NoRedirects(), urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': 'text/csv'})
    with opener.open(req, timeout=timeout) as reply:
        data = reply.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise RateUnavailable('the reference rate download is larger than a rate')
    return data


def parse(data: bytes, day: dt.date) -> Dict[str, str]:
    """The newest observation on or before the day: {'rate': as written, 'observed': YYYY-MM-DD}. Refuses a file with
    no observation, an observation older than MAX_AGE_DAYS, and a rate outside 0.5 to 3 dollars to the pound (which
    would be a misread, not a market)."""
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        raise RateUnavailable('the reference rate download is not text') from None
    best: Optional[dt.date] = None
    rate = ''
    for line in text.splitlines():
        m = ROW.match(line)
        if not m or m.group(2) not in MONTHS:
            continue
        seen = dt.date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
        if seen <= day and (best is None or seen > best):
            best, rate = seen, m.group(4)
    if best is None:
        raise RateUnavailable(f'no {SERIES} observation on or before {day.isoformat()} was found')
    if (day - best).days > MAX_AGE_DAYS:
        raise RateUnavailable(f'the newest {SERIES} observation is of {best.isoformat()}, older than {MAX_AGE_DAYS} days')
    value = float(rate)  # a range check only; the rate itself is kept as text
    if not 0.5 <= value <= 3.0:
        raise RateUnavailable(f'{SERIES} read as {rate}, outside any plausible rate')
    return {'rate': rate, 'observed': best.isoformat()}


def read_reference_rate(day: dt.date, now_utc: str, get: Callable[[str], bytes] = http_get) -> Dict[str, str]:
    """The day's rate and its source, for the journal's day record (line 254). Raises RateUnavailable where the read
    fails, and the caller then waits for the author's own reading (his act, line 250)."""
    url = address(day)
    try:
        data = get(url)
    except RateUnavailable:
        raise
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RateUnavailable(f'the reference rate could not be read ({type(e).__name__})') from None
    found = parse(data, day)
    return dict(rate=found['rate'], source=f'Bank of England {SERIES}, observation of {found["observed"]}',
                source_url=url, observed=found['observed'], read_utc=now_utc)
