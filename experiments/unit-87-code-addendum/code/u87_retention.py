#!/usr/bin/env python3
"""Unit 87's checkpoint retention on the network volume, kept in the run's journal.

The registered text keeps each job's weights' SHA-256 (line 240) and copies each stage's outputs and hashes off the pod
at each milestone (line 250); it does not say how long a checkpoint stays on the network volume. Decision E1327
(question 15) rules: 'each checkpoint kept until every job reading it has completed and its hash is recorded, then
deleted by the frozen code with a journal line; the 16 published sets kept; the volume sized for the blocks in
flight'. This module is that rule's ledger; the runner deletes on a pod, since a network volume is reached only from a
pod (u87_runner, JobSpec.delete_paths), and writes the journal line 'checkpoint-deleted'.

A checkpoint is registered once, when the job that made it completes, with its SHA-256 and the complete list of jobs
that read it (a reading, a later training, a copy that carries its state), so that it can never be deleted before a
reader the orchestrator had not yet named. It becomes deletable when every reader has completed; a kept checkpoint
(one of the published sets) never does.

Standard library only. Python 3.9 or later.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from u87_journal import Journal

HEX64 = re.compile(r'^[0-9a-f]{64}$')
PATH = re.compile(r'^/[A-Za-z0-9._@+-]{1,128}(?:/[A-Za-z0-9._@+-]{1,128}){1,15}$')


class RetentionError(Exception):
    """The ledger refuses an act that could lose a checkpoint a job still needs."""


class CheckpointLedger:
    """Which checkpoints the volume holds, who reads each, and which may go. State is the journal's alone."""

    def __init__(self, journal: Journal, checkpoints_root: str) -> None:
        if not PATH.match(checkpoints_root or ''):
            raise RetentionError('the checkpoints root is an absolute path on the volume')
        self._j = journal
        self.root = checkpoints_root.rstrip('/') + '/'

    def _state(self) -> Dict[str, Dict]:
        cps: Dict[str, Dict] = {}
        done: set = set()
        for rec in self._j.records():
            ev = rec.get('event')
            if ev == 'checkpoint-made':
                cps[rec['path']] = dict(sha256=rec['sha256'], job=rec['job'], readers=list(rec['readers']),
                                        keep=rec['keep'], size_gb=rec.get('size_gb'), deleted=False)
            elif ev == 'checkpoint-reader-done':
                done.add((rec['path'], rec['reader']))
            elif ev == 'checkpoint-deleted' and rec.get('path') in cps:
                cps[rec['path']]['deleted'] = True
        for path, cp in cps.items():
            cp['readers_done'] = sorted(r for r in cp['readers'] if (path, r) in done)
        return cps

    def made(self, path: str, sha256: str, job: str, readers: Iterable[str], keep: bool = False,
             size_gb: Optional[str] = None) -> None:
        """A checkpoint the job made, with its hash recorded and every job that will read it."""
        if not PATH.match(path or '') or not path.startswith(self.root):
            raise RetentionError(f'{path!r} is not under {self.root}')
        if not HEX64.match(sha256 or ''):
            raise RetentionError('a checkpoint is registered with its SHA-256')
        if path in self._state():
            raise RetentionError(f'{path} is registered already')
        readers = sorted(set(readers))
        self._j.append('checkpoint-made', path=path, sha256=sha256, job=job, readers=readers, keep=bool(keep),
                       size_gb=size_gb)

    def reader_done(self, path: str, reader: str) -> None:
        """A reader of the checkpoint has completed (and its own outputs and hashes are recorded)."""
        cp = self._state().get(path)
        if cp is None or reader not in cp['readers']:
            raise RetentionError(f'{reader} is not a registered reader of {path}')
        if reader not in cp['readers_done']:
            self._j.append('checkpoint-reader-done', path=path, reader=reader)

    def deletable(self) -> List[str]:
        """Checkpoints whose every reader has completed, not kept and not yet deleted."""
        return sorted(p for p, cp in self._state().items()
                      if not cp['keep'] and not cp['deleted'] and set(cp['readers_done']) == set(cp['readers']))

    def held(self) -> List[str]:
        return sorted(p for p, cp in self._state().items() if not cp['deleted'])

    def check_deletion(self, paths: Iterable[str]) -> List[str]:
        """The paths a job may delete: each must be deletable now. Anything else is refused whole."""
        ok = set(self.deletable())
        paths = list(paths)
        bad = [p for p in paths if p not in ok]
        if bad:
            raise RetentionError(f'not deletable now: {bad}')
        return paths
