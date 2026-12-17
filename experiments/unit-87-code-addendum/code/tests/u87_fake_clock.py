"""A fake clock for Unit 87's tests and dry run: monotonic and wall time that move only when something sleeps or the
test advances them, so that a job of days runs in a moment and a run can cross UTC midnight on purpose.

Install it in place of a module's `time` (u87_runner, u87_journal, u87_spend's caller) with install(); every call the
run code makes on `time` (time, time_ns, monotonic, monotonic_ns, sleep) is answered here. Pass E, 17 December 2026.
Standard library only.
"""
from __future__ import annotations

import datetime as dt
import threading
import time as _real_time
from typing import Iterable, List, Tuple


class FakeClock:
    """Wall time starts at the UTC time given; monotonic time starts at 1,000 seconds. sleep() advances both."""

    def __init__(self, start_utc: str = '2027-01-04T10:00:00Z') -> None:
        start = dt.datetime.strptime(start_utc, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=dt.timezone.utc)
        self._wall_ns = int(start.timestamp()) * 1_000_000_000
        self._mono_ns = 1_000 * 1_000_000_000
        self._lock = threading.Lock()
        self.slept: List[float] = []

    def time_ns(self) -> int:
        with self._lock:
            return self._wall_ns

    def time(self) -> float:
        return self.time_ns() / 1e9

    def monotonic_ns(self) -> int:
        with self._lock:
            return self._mono_ns

    def monotonic(self) -> float:
        return self.monotonic_ns() / 1e9

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)
        self.slept.append(seconds)

    def advance(self, seconds: float) -> None:
        ns = int(round(seconds * 1e9))
        with self._lock:
            self._wall_ns += ns
            self._mono_ns += ns

    def utc(self) -> str:
        return dt.datetime.fromtimestamp(self.time_ns() // 1_000_000_000, tz=dt.timezone.utc).strftime(
            '%Y-%m-%dT%H:%M:%SZ')

    # A real time module's other names, for code that uses them.
    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        return getattr(_real_time, name)


def install(clock: FakeClock, modules: Iterable[object]) -> List[Tuple[object, object]]:
    """Put the clock in place of each module's `time`; returns what to restore with restore()."""
    saved = []
    for m in modules:
        saved.append((m, getattr(m, 'time')))
        setattr(m, 'time', clock)
    return saved


def restore(saved: List[Tuple[object, object]]) -> None:
    for m, t in saved:
        setattr(m, 'time', t)
