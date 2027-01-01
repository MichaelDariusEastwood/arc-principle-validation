#!/usr/bin/env python3
"""Unit 87's run journal: one append-only record of every action the run code takes, with times from the clock and
hashes, in the Eden Lab engine's conventions (JSON lines; every write an append through O_APPEND and O_NOFOLLOW; a
record is never rewritten or removed; nothing shaped like a key or a token is kept).

Each line is one JSON object, its keys sorted and its text ASCII only. Every line carries:

  seq      the line's number, counted from 1
  utc      the system clock in UTC, to the second, as the engine writes it (YYYY-MM-DDTHH:MM:SSZ)
  utc_ns   the system clock in nanoseconds since the epoch
  mono_ns  the monotonic clock in nanoseconds; comparable only within one session, and used only for durations
  session  the label of the session that wrote the line
  event    what happened, in lower case with hyphens
  prev     the SHA-256 of the previous line's bytes, without its line break; for line 1, the SHA-256 of no bytes

and the event's own fields. The chain makes an edited, removed or reordered line visible when the journal is next
opened, and the journal then refuses to open rather than repair anything: an append-only record is mended by a person,
never by the code.

One process holds a journal at a time: an exclusive flock on <journal>.lock, held for the life of the Journal object,
which the kernel releases however the process ends. Threads within the process share one lock around each append.

Secrets. A caller registers every secret value it holds (guard_secret); a line that would contain one is refused and
nothing is written. Tokens shaped like the common key formats are replaced before a line is kept, as the engine's
scrub does. Callers never pass a key, a token or a sealed file's content to the journal.

Standard library only. Python 3.9 or later. Written for T2-research on 6 December 2026 and not yet run (Gate Zero).
"""
from __future__ import annotations

import datetime as dt
import errno
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()
MAX_LINE_BYTES = 1_000_000           # the journal records actions and hashes, never data
EVENT_NAME = re.compile(r'^[a-z][a-z0-9-]{1,63}$')
FIELD_NAME = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
RESERVED = frozenset(('seq', 'utc', 'utc_ns', 'mono_ns', 'session', 'event', 'prev'))
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
NOT_KEPT = '(not kept: shaped like a key)'

# The common key formats (Anthropic, RunPod, Hugging Face, GitHub, Google). A SHA-256 or a git object name is
# hexadecimal and never matches.
STRONG_SECRET = re.compile(
    r'(?<![A-Za-z0-9])(?:sk-ant-[A-Za-z0-9_\-]{16,}|sk-[A-Za-z0-9]{20,}|rpa_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}'
    r'|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|AIza[0-9A-Za-z_\-]{20,})')


class JournalError(Exception):
    """The journal cannot be opened or written safely. Nothing more runs until a person has looked."""


def utc_stamp(ns: Optional[int] = None) -> str:
    """The engine's form of a UTC time, to the second, from the system clock (or from the nanoseconds given)."""
    seconds = (time.time_ns() if ns is None else ns) // 1_000_000_000
    return dt.datetime.fromtimestamp(seconds, tz=dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scrub(text: str) -> str:
    """Every token shaped like one of the common key formats is replaced before a line is kept."""
    return STRONG_SECRET.sub(NOT_KEPT, text)


def _refuse_type(value: Any) -> Any:
    raise TypeError(f'the journal keeps JSON values only, not {type(value).__name__}: convert it first')


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise JournalError('the journal accepted no bytes; nothing more runs')
        view = view[n:]


def _read_plain_file(path: str) -> bytes:
    """A plain file's bytes, never through a link."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise JournalError(f'{path} is not a plain file')
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b''.join(chunks)
    finally:
        os.close(fd)


def verify_chain(data: bytes, where: str = 'the journal') -> Tuple[List[Dict[str, Any]], str]:
    """Every record of a journal's bytes, checked line by line: whole lines, numbered from 1, each naming the hash of
    the line before it. (the records, the SHA-256 of the last line). Refuses at the first fault and repairs nothing."""
    if data and not data.endswith(b'\n'):
        raise JournalError(f'{where} ends in an incomplete line (a write cut short); a person must look before '
                           'anything more is appended')
    records: List[Dict[str, Any]] = []
    prev = EMPTY_SHA256
    for number, raw in enumerate(data.split(b'\n')[:-1] if data else [], start=1):
        if not raw:
            raise JournalError(f'{where} has an empty line at line {number}')
        try:
            rec = json.loads(raw.decode('ascii'))
        except (UnicodeDecodeError, ValueError):
            raise JournalError(f'{where} has a line that is not ASCII JSON at line {number}') from None
        if not isinstance(rec, dict):
            raise JournalError(f'{where} has a line that is not a JSON object at line {number}')
        if rec.get('seq') != number:
            raise JournalError(f'{where} is out of sequence at line {number}')
        if rec.get('prev') != prev:
            raise JournalError(f'{where} has a broken chain at line {number}: a line was edited, removed or moved')
        prev = sha256_hex(raw)
        records.append(rec)
    return records, prev


class Journal:
    """The append-only, hash-chained record of a run. Open it once per process; append from any thread."""

    def __init__(self, path: str, session: Optional[str] = None) -> None:
        self.path = os.path.abspath(path)
        folder = os.path.dirname(self.path)
        if os.path.islink(folder) or not os.path.isdir(folder):
            raise JournalError(f'{folder} must be an existing folder, not a link')
        if os.path.islink(self.path) or (os.path.lexists(self.path) and not os.path.isfile(self.path)):
            raise JournalError(f'{self.path} must be a plain file, not a link')
        self._lock = threading.Lock()
        self._secrets: List[str] = []
        self._lock_fd = self._take_process_lock()
        self._fd = -1
        try:
            existing = _read_plain_file(self.path) if os.path.exists(self.path) else b''
            records, self._prev = verify_chain(existing, self.path)
            self._seq = len(records)
            self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
        except BaseException:
            os.close(self._lock_fd)
            raise
        self.session = session or ('s-' + utc_stamp().replace('-', '').replace(':', '') + '-' + secrets.token_hex(4))
        if not re.fullmatch(r'[A-Za-z0-9._-]{1,64}', self.session):
            self.close()
            raise JournalError('a session label is 1 to 64 letters, digits, dots, hyphens or underscores')

    def _take_process_lock(self) -> int:
        lock_path = self.path + '.lock'
        if os.path.islink(lock_path):
            raise JournalError(f'{lock_path} is a link, and the journal never writes through one')
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise JournalError(f'another process holds {self.path}; one runner writes a journal at a time') from None
            raise
        return fd

    def guard_secret(self, value: Optional[str]) -> None:
        """Register a secret this process holds, so that no line can ever carry it. The value stays in memory only."""
        if value:
            with self._lock:
                self._secrets.append(value)

    def append(self, event: str, **fields: Any) -> Dict[str, Any]:
        """Write one record and return it as written. A record that cannot be written whole is never written."""
        if not EVENT_NAME.match(event):
            raise JournalError(f'an event name is lower case with hyphens: {event!r}')
        for name in fields:
            if name in RESERVED or not FIELD_NAME.match(name):
                raise JournalError(f'{name!r} cannot be a field of a journal record')
        with self._lock:
            if self._fd < 0:
                raise JournalError('the journal is closed')
            now_ns, mono_ns = time.time_ns(), time.monotonic_ns()
            rec = dict(fields)
            rec.update(seq=self._seq + 1, utc=utc_stamp(now_ns), utc_ns=now_ns, mono_ns=mono_ns,
                       session=self.session, event=event, prev=self._prev)
            line = json.dumps(rec, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False,
                              default=_refuse_type)
            line = scrub(line)
            for value in self._secrets:
                if value in line or json.dumps(value)[1:-1] in line:
                    raise JournalError(f'a {event} record would have held a secret; nothing was written')
            raw = line.encode('ascii')
            if len(raw) > MAX_LINE_BYTES:
                raise JournalError(f'a {event} record of {len(raw)} bytes is too long for the journal')
            _write_all(self._fd, raw + b'\n')
            os.fsync(self._fd)
            self._prev = sha256_hex(raw)
            self._seq += 1
            return json.loads(line)

    def records(self) -> List[Dict[str, Any]]:
        """Every record so far, the chain checked again from line 1."""
        with self._lock:
            recs, last = verify_chain(_read_plain_file(self.path), self.path)
            if len(recs) != self._seq or last != self._prev:
                raise JournalError(f'{self.path} changed beneath this process; nothing more runs')
            return recs

    def close(self) -> None:
        with self._lock:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1
            if self._lock_fd >= 0:
                os.close(self._lock_fd)
                self._lock_fd = -1

    def __enter__(self) -> 'Journal':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
