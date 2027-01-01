#!/usr/bin/env python3
"""Unit 87's remote accelerator runner: one job on one rented instance, from a reserved worst case to a settled
charge, with the instance always terminated.

For each job, in this order:

  1. The job's description is checked, and every local input is hashed and must match the SHA-256 the caller gives
     from the frozen manifest. An attempt number is never used twice.
  2. The job's worst line is reserved in the spending journal (u87_spend.reserve_job) out of its block's or unit's
     reservation: its billed tokens, or its answers at their cap, at the calibration's throughput and its card's
     price (lines 254, 295); before the throughputs exist (the calibration), its most seconds at its card's price. A
     job the caps do not cover is refused before any instance exists (CapRefusal), and one a balance does not cover
     waits for the author's top-up (BalanceWait), as line 295 sets out.
  3. One instance is created, on demand, with a unique name under the runner's prefix and with its first process set
     to end it on its own once the job's time has passed (u87_pid1.py). The runner waits for it to run, then checks
     what the provider reports: the card, a single card, the cloud, the image, the network volume, the data centre,
     and an hourly rate no higher than the price reserved. Any difference terminates it.
  4. Every input is uploaded, each checked by SHA-256 on the instance before it takes its name; then the inputs list
     (INPUTS.json), whose SHA-256 the wrapper checks again, with every input, before the job starts.
  5. The job is launched through the wrapper (u87_pod_job.py), which checks the environment the job runs in before it
     starts (below). A secret the job needs (the Hugging Face read token for a model fetch) passes in the launch
     command's own environment only, never in the instance's settings, and is registered with the journal's guard first.
     The runner polls until the wrapper's DONE record appears, the wrapper dies, the job's time passes or a stop is
     asked for.
  6. DONE, the outputs list, every output and both logs are fetched into a new local folder for the attempt, each
     verified by SHA-256 against the list the wrapper wrote; DONE itself is verified against the instance's own hash.
  7. Whatever happened, the instance is terminated, and the runner confirms that the provider no longer lists it.
     Signals that arrive while it terminates are noted, never acted on mid-termination.
  8. The runner does not settle (E1327, question 1). It records the job's end with the tokens the job
     reported (out/COUNTS.json) and the metered time from just before the create request to the confirmed
     termination, writes the metered shadow (u87_spend.job_ended: time at the card's price, printed beside the
     journal, never charged), and returns both with the charge basis the outcome implies: 'tokens' for a completed
     job, 'worst' for an attempt whose instance existed and did not complete (reading (a) of u87_spend), 'none' where
     no instance ever existed, whose reservation the runner closes. The orchestrator writes the token-based charge
     line (settle_result), since a reading's tokens are the sum of its answers' counts, which it checks from the
     answers themselves. An unconfirmed termination closes the runner to every further job until a person has
     looked; so does a create whose reply was lost where the look-up by the instance's name failed too, since an
     instance it made cannot then be ruled out (the internal code review of 22 December 2026, item 2), and so
     does a create the provider queued (status 202), since its pod can appear after the look-up found nothing (the
     internal code review of 23 December 2026, A).

Every act is a record in the run's journal (u87_journal) with the clock's time and the hashes involved. Each phase has
its own deadline inside the job's limits, the runner starts the termination at the latest when that time is spent,
and the instance's own first process ends it then even if this process has died.

Adoption (E1327, question 16). When the runner opens on a journal a dead session left (the author's machine stopped,
slept or lost power), it first adopts each job that session started and did not end: where its pod is still running,
the runner waits for the wrapper's DONE record within the job's own time, fetches the outputs, terminates the pod and
records the end as completed or failed by the job's own exit; a finished job whose DONE stands is fetched the same
way. Only a pod that is lost, or a job that failed, never launched or died, counts as an attempt that failed (line
256). Then it sweeps: every instance under its name prefix that the provider still lists and no adopted job holds is
terminated.

Checkpoint retention (E1327, question 15): a job may carry delete_paths, checkpoints u87_retention allows to go; the
runner deletes them on the job's pod before its inputs are uploaded and writes 'checkpoint-deleted' for each.

The environment (decision E1505; lines 184, 188, 210). Every instance is created
from the published image the code addendum pins by digest, and the digest the provider reports is compared with it. A
published image has two that name the same bytes on this machine type: its index's, by which it is asked for, and its
own manifest's for linux/amd64, which the index names; the image lock holds both, either is accepted, and the journal
says which was reported (instance-checked). A job names the folder of locked libraries on the network volume
(Environment: its receipt and its lock by SHA-256), which the wrapper checks on the instance; a training or reading job
that names none is refused here, before any money, and an environment that is not the one named ends the job there
before it starts (environment-refused-on-instance).
The job variables the image does not carry (u87_env_install.JOB_ENV, such as CUBLAS_WORKSPACE_CONFIG) are set twice, in
the instance's own settings and in the launch command; the jobs read them back.

What the runner never does: print, log or write a key or a secret; read a live balance (the caps are enforced from
the journal alone); send a create twice; reuse an attempt number or an attempt folder; replace a local file; remove a
local file other than its own partial downloads; run anything on this machine but its own Python.

Standard library only. Python 3.9 or later. Written on 6 December 2026 (draft 22, 787ba1af); brought
to the registered text (draft 38) on 17 December 2026: token-based charge lines, the metered shadow, the
charge basis, adoption, checkpoint deletion, and attempts numbered as tries (the limit of three failures, line 256, is
the orchestrator's, counted from JobResult.counts_as_failure).
"""
from __future__ import annotations

import atexit
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import secrets
import signal
import stat
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from u87_env_install import JOB_ENV
from u87_journal import Journal, JournalError, scrub
from u87_money import cents_text
from u87_provider import (ERROR, EXITED, HEX64, RUNNING, TERMINATED, AcceleratorProvider, CapacityUnavailable,
                          InstanceGone, InstanceRequest, InstanceState, OutcomeUnknown, ProviderError,
                          ProviderRefusal, TransferError, check_remote_path)
from u87_sealed import SealedRefusal, read_verified_json
from u87_spend import BalanceWait, CapRefusal, SpendMeter

JOB_ID = re.compile(r'^[a-z0-9][a-z0-9-]{0,29}$')
NAME_PREFIX = re.compile(r'^[a-z][a-z0-9-]{1,14}-$')
REL_PATH = re.compile(r'^[A-Za-z0-9._@+-]{1,128}(?:/[A-Za-z0-9._@+-]{1,128}){0,15}$')
ENV_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,127}$')
PINNED_IMAGE = re.compile(r'^[a-z0-9][a-z0-9._/:-]{0,200}@sha256:[0-9a-f]{64}$')
DIGEST = re.compile(r'^sha256:[0-9a-f]{64}$')
INPUTS_NAME = 'INPUTS.json'
COUNTS_NAME = 'COUNTS.json'            # out/COUNTS.json: {"schema": "u87-counts/1", "kind": ..., "tokens": ...}
MAX_ATTEMPTS = 99                      # tries, never reused; failures are limited to three by the orchestrator
KINDS = ('training', 'reading')
STAGE = 'stage'                         # the seed step's and the attestation audit's pod (E1353 (2), E1359 (5))
MAX_COMMAND_ARGS = 200
DEADLINE_MARGIN_SECONDS = 60
SELF_EXIT_AFTER_END_SECONDS = 300
START_POLL_SECONDS = 5
JOB_POLL_SECONDS = 15
HEARTBEAT_SECONDS = 600
NOPID_GRACE_SECONDS = 120
VANISHED_GRACE_SECONDS = 60
SMALL_FILE_BYTES = 4 * 1024 * 1024
DIAGNOSTIC_BYTES = 1024 * 1024
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)

# Scripts run on the instance under sh -c; their values are arguments, never pasted into the text.
MAKE_ATTEMPT = ('set -eu; a="$1"; n="$2"; mkdir -p "$(dirname "$a")"; '
                'if mkdir "$a" 2>/dev/null; then mkdir "$a/in" "$a/out" "$a/state"; '
                'printf %s "$n" > "$a/state/owner"; echo MADE; '
                'elif [ -f "$a/state/owner" ] && [ "$(cat "$a/state/owner")" = "$n" ]; then echo MADE; '
                'else echo EXISTS; fi')
LAUNCH = ('set -eu; a="$1"; shift; mkdir "$a/state/launched" 2>/dev/null || { echo ALREADY; exit 0; }; cd "$a"; '
          'setsid nohup "$@" </dev/null >"$a/state/wrapper.out" 2>"$a/state/wrapper.err" & echo LAUNCHED')
POLL = ('set -u; s="$1/state"; if [ -f "$s/DONE" ]; then echo DONE; exit 0; fi; '
        'if [ ! -f "$s/wrapper.pid" ]; then echo NOPID; exit 0; fi; p=$(cat "$s/wrapper.pid"); '
        'if [ -r "/proc/$p/stat" ]; then st=$(sed "s/^.*) //" "/proc/$p/stat" | cut -d " " -f 1); '
        'if [ "$st" != Z ] && [ "$st" != X ]; then echo RUNNING; exit 0; fi; fi; echo DEAD')
# Checkpoint deletion (u87_retention): each argument a folder under the root given first; prints one line a path.
DELETE = ('set -u; r="$1"; shift; for p in "$@"; do case "$p" in "$r"/*) rm -rf -- "$p"; '
          'if [ -e "$p" ]; then echo "kept $p"; else echo "gone $p"; fi;; *) echo "refused $p";; esac; done')

NOTHING_CREATED = (400, 401, 402, 403, 404, 409, 413, 422)   # a create refused with these made no instance
ENVIRONMENT_REFUSED = 'environment-refused-on-instance'
OUTCOMES = {'exited': 'job-failed', 'timeout': 'job-timeout', 'stopped': 'job-stopped',
            'refused-inputs': 'inputs-refused-on-instance', 'refused-environment': ENVIRONMENT_REFUSED,
            'environment-check-failed': 'environment-check-failed', 'launch-failed': 'job-launch-failed',
            'wrapper-error': 'wrapper-error'}


class RunnerStop(Exception):
    """The runner stops this job, says why, and runs nothing more of it."""


class JobRefused(RunnerStop):
    """Refused before any instance existed. Nothing was charged."""


class Interrupted(RunnerStop):
    """A stop was asked for. The instance was terminated and the job settled before this was raised."""


class TerminationUnconfirmed(RunnerStop):
    """An instance may still be billing. A person must look now; the runner refuses every further job."""


class RunnerClosed(RunnerStop):
    """The runner refuses new jobs: a cap was reached, or a termination could not be confirmed."""


class _PhaseDeadline(Exception):
    """A phase ran past its own time inside the reserved worst case."""


class _WrapperDied(Exception):
    """The wrapper on the instance ended without writing its DONE record."""


@dataclasses.dataclass(frozen=True)
class InputFile:
    local_path: str                    # an absolute path on this machine
    rel: str                           # its path under the attempt's in/ folder on the instance
    sha256: str                        # the SHA-256 it must have, from the frozen manifest


@dataclasses.dataclass(frozen=True)
class Environment:
    """The locked libraries a job runs with (u87_env_install), named by hash; the wrapper checks them there."""
    folder: str                        # the installed folder on the network volume
    receipt_sha256: str                # its receipt's SHA-256, from the journal
    lock_sha256: str                   # requirements.lock's, from the frozen code
    every_byte: bool = False           # every file hashed, not its name, size and time alone
    libraries: bool = True             # on the path of the job's processes; False where the job needs none of them


@dataclasses.dataclass(frozen=True)
class JobLimits:
    """The most seconds each phase may take. Their sum, with the termination's time, is the reserved worst case."""
    job_seconds: int
    provision_seconds: int = 1200
    upload_seconds: int = 1800
    wrapper_grace_seconds: int = 120
    download_seconds: int = 1800
    slack_seconds: int = 300
    terminate_seconds: int = 600

    def check(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise JobRefused(f'the limit {field.name} must be a whole number of seconds above zero')
        if self.job_seconds > 7 * 24 * 3600:
            raise JobRefused('a job of more than a week is refused; it is more than one job')
        if self.slack_seconds < 120:
            raise JobRefused('the slack is at least 120 seconds, for the commands between phases')

    def after_start_seconds(self) -> int:
        """The most the runner spends once the instance runs; the instance's own end counts the same span."""
        return (self.upload_seconds + self.job_seconds + self.wrapper_grace_seconds + self.download_seconds
                + self.slack_seconds)

    def runner_seconds(self) -> int:
        """From just before the create request, the latest moment the runner starts the termination."""
        return self.provision_seconds + self.after_start_seconds()

    def worst_seconds(self) -> int:
        """The reserved span: the runner's span, the termination's own time and a margin for the clock's polling."""
        return self.runner_seconds() + self.terminate_seconds + DEADLINE_MARGIN_SECONDS


@dataclasses.dataclass(frozen=True)
class JobSpec:
    job_id: str
    attempt: int
    provider: str
    card: str
    card_price_micro_per_hour: int     # the price read on the day (pre-flight), in millionths of a dollar an hour
    extra_micro_per_hour: int          # every other hourly charge of the instance, such as its container disk
    image: str                         # pinned by digest: name@sha256:<64 hexadecimal characters>
    container_disk_gb: int
    remote_root: str                   # an absolute folder on the instance, such as the network volume's mount
    inputs: Tuple[InputFile, ...]
    wrapper_rel: str                   # the wrapper's path among the inputs, such as code/u87_pod_job.py
    command: Tuple[str, ...]           # the job's command, run in the attempt folder on the instance
    limits: JobLimits
    local_results_dir: str             # an absolute, existing folder on this machine
    data_centre: Optional[str] = None
    volume_id: Optional[str] = None
    volume_mount: Optional[str] = None
    secret_env_names: Tuple[str, ...] = ()
    remote_python: str = 'python3'
    # The charge (lines 254, 295): its block or unit in the spending journal, its own label there, its kind and
    # family, and its worst tokens (billed tokens for training; answers times their cap for a reading).
    unit: str = ''
    label: str = ''
    kind: str = ''
    family: str = ''
    tokens_worst: int = -1
    delete_paths: Tuple[str, ...] = ()  # checkpoints u87_retention allows to go, deleted on this job's pod
    research_unit: str = ''            # E1380 (V1; line 196): a stage job charged to this research| unit
    environment: Optional[Environment] = None      # None for the one job that installs it
    image_platform_digest: str = ''    # the image's own manifest for linux/amd64, by which a provider may name it
    max_output_bytes: int = 256 * 1024 * 1024
    max_log_bytes: int = 64 * 1024 * 1024
    require_image_echo: bool = True
    allow_unpinned_image: bool = False

    @property
    def key(self) -> str:
        return f'{self.job_id}/attempt-{self.attempt}'

    @property
    def price_micro_per_hour(self) -> int:
        return self.card_price_micro_per_hour + self.extra_micro_per_hour


@dataclasses.dataclass(frozen=True)
class JobResult:
    job_key: str
    outcome: str                       # completed, job-failed, job-timeout, job-stopped, wrapper-died, deadline,
                                       # transfer-failure, instance-lost, provider-failure, ...
    exit_code: Optional[int]
    instance_id: Optional[str]
    metered_ns: int                    # the shadow's time: printed beside the journal, never charged
    local_dir: str
    outputs: Tuple[Tuple[str, str, int], ...]
    done: Optional[Dict[str, Any]]
    detail: str
    reservation: str = ''              # the job's reservation in the spending journal, still open unless basis none
    tokens: Optional[int] = None       # the tokens the job reported in out/COUNTS.json
    charge_basis: str = 'worst'        # tokens (completed), worst (an instance existed), none (no instance)
    counts_as_failure: bool = True     # line 256: a provider's fault, a crash or a lost pod; not a lack of cards
    adopted: bool = False
    deleted: Tuple[str, ...] = ()


NOT_FAILURES = ('completed', 'no-card', 'balance-short', 'no-instance', 'interrupted')
NO_INSTANCE = ('no-card', 'balance-short', 'no-instance')


def classify(outcome: str, instance_existed: bool) -> Tuple[str, bool]:
    """(charge basis, counts as a failure) for an outcome. A job that completed is charged its tokens; an attempt
    whose instance existed and did not complete is charged its worst line (u87_spend, reading (a)); one with no
    instance is charged nothing. A failure of line 256 is 'a provider's fault, a crash or a lost pod'; no card to be
    had, a balance to top up and a stop the author asked for are not failures of the job."""
    if outcome == 'completed':
        return 'tokens', False
    basis = 'worst' if instance_existed else 'none'
    return basis, outcome not in NOT_FAILURES


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _hash_local(path: str) -> Tuple[str, int]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f'{path} is not a plain file')
        h, size = hashlib.sha256(), 0
        while True:
            chunk = os.read(fd, 8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
        return h.hexdigest(), size
    finally:
        os.close(fd)


def _write_new(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _safe_rel(rel: Any) -> str:
    if not isinstance(rel, str) or not REL_PATH.match(rel) or any(p in ('.', '..') for p in rel.split('/')):
        raise TransferError(f'{rel!r} is not a path the runner accepts')
    return rel


class RemoteRunner:
    """Runs jobs on one provider. Thread-safe: several jobs may run at once, each on its own instance."""

    def __init__(self, journal: Journal, meter: SpendMeter, provider: AcceleratorProvider, name_prefix: str,
                 stop_event: Optional[threading.Event] = None, sweep: bool = True) -> None:
        if not isinstance(journal, Journal) or not isinstance(meter, SpendMeter):
            raise RunnerStop('the runner keeps its record in the run journal and its money in the spending meter')
        if not isinstance(provider, AcceleratorProvider):
            raise RunnerStop('the runner works through a provider adapter')
        if not NAME_PREFIX.match(name_prefix):
            raise RunnerStop('the name prefix is 3 to 16 lower-case letters, digits and hyphens, ending in a hyphen')
        self._j, self._meter, self._p, self._prefix = journal, meter, provider, name_prefix
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.stop_signal: Optional[str] = None      # set by a signal (on_signal), read where stop_event is
        self._lock = threading.Lock()
        self._live: Dict[str, str] = {}             # instance id: job key, for every instance not yet terminated
        self._in_flight: Set[str] = set()
        self._closed: Optional[str] = None
        self.adopted: List[JobResult] = []
        secret_values = getattr(provider, 'secret_values', None)
        if callable(secret_values):
            for value in secret_values():
                journal.guard_secret(value)
        for rec in journal.records():
            if rec.get('event') == 'runner-open' and rec.get('provider') == provider.name \
                    and rec.get('name_prefix') != name_prefix:
                raise RunnerStop(f'this journal\'s runner for {provider.name} used the prefix '
                                 f'{rec.get("name_prefix")!r}; a run keeps one prefix, so that its sweep finds every '
                                 'instance it made')
        self._rec('runner-open', name_prefix=name_prefix, pid=os.getpid())
        atexit.register(self._at_exit)
        if sweep:
            self.sweep()

    # ------------------------------------------------------------------ records

    def _rec(self, event: str, **fields: Any) -> Dict[str, Any]:
        return self._j.append(event, provider=self._p.name, **fields)

    def _rec_soft(self, event: str, **fields: Any) -> None:
        """A record written where termination matters more than the record: a journal failure never stops it."""
        try:
            self._rec(event, **fields)
        except (JournalError, OSError, TypeError, ValueError):
            with self._lock:
                if self._closed is None:
                    self._closed = 'the journal could not be written'

    def _close(self, reason: str) -> None:
        with self._lock:
            first = self._closed is None
            if first:
                self._closed = reason
        if first:
            self._rec_soft('runner-closed', reason=reason[:500])

    def request_stop(self, reason: str) -> None:
        """Ask every job of this runner to stop: each terminates its instance and settles before it returns."""
        self.stop_event.set()
        self._rec_soft('stop-requested', reason=str(reason)[:200])

    def _check_stop(self) -> None:
        if self.stop_signal is not None or self.stop_event.is_set():
            raise Interrupted('a stop was asked for' + (f' ({self.stop_signal})' if self.stop_signal else ''))

    def on_signal(self, signum: int, frame: Any) -> None:
        """A signal's whole effect: one word is noted, and every job reads it at its next wait, ends its instance and
        settles. Nothing is raised, written to the journal or locked here. The main thread may stand inside a journal
        line, which an exception would leave half accounted for and whose lock a second record would wait for for ever;
        the records of the jobs that end carry the word instead. When the window has closed (SIGHUP) nobody reads what
        is printed, and a write to it would fail, so from then on it goes nowhere."""
        if self.stop_signal is None:
            self.stop_signal = f'signal {signum}'
        try:
            if signum == signal.SIGHUP:
                nowhere = os.open(os.devnull, os.O_WRONLY | O_CLOEXEC)
                os.dup2(nowhere, 1)
                os.dup2(nowhere, 2)
                os.close(nowhere)
            else:
                os.write(2, b'\nStopping: every rented machine is being ended. This can take some minutes. '
                            b'Please leave the window open.\n')
        except OSError:
            pass

    # ------------------------------------------------------------------ the sweep

    def sweep(self) -> List[str]:
        """Adopt every job a previous session started and did not end (E1327, question 16), then terminate every
        instance it may have left that no adopted job holds. The adopted jobs' results are in self.adopted. Refuses to
        go on when the provider's list cannot be read."""
        created: Dict[str, str] = {}
        confirmed: Set[str] = set()
        started: Dict[str, Dict[str, Any]] = {}
        launched: Set[str] = set()
        ended: Set[str] = set()
        for rec in self._j.records():
            if rec.get('provider') != self._p.name:
                continue
            event = rec.get('event')
            if event == 'instance-created':
                created[rec['instance_id']] = rec.get('job_key', '')
            elif event == 'instance-terminated':
                confirmed.add(rec['instance_id'])
            elif event == 'job-start':
                started[rec['job_key']] = rec
            elif event == 'job-launched':
                launched.add(rec['job_key'])
            elif event == 'job-end':
                ended.add(rec['job_key'])
        with self._lock:
            live, flying = set(self._live), set(self._in_flight)
        try:
            listing = [s for s in self._p.list_instances() if s.name.startswith(self._prefix)
                       and s.status != TERMINATED]
        except ProviderError as e:
            self._rec_soft('sweep-failed', detail=scrub(str(e))[:300])
            raise RunnerStop('the provider\'s list of instances could not be read, so an instance left running '
                             'cannot be ruled out; nothing runs until it can') from None
        listed = [s.instance_id for s in listing]
        by_name = {s.name: s.instance_id for s in listing}
        unconfirmed: List[str] = []
        handled: Set[str] = set()
        for key, start in sorted(started.items()):
            if key in ended or key in flying:
                continue
            iids = [i for i, k in created.items() if k == key and i not in confirmed]
            if not iids and start.get('pod_name') in by_name:
                iids = [by_name[start['pod_name']]]
                self._rec_soft('instance-found-by-name', pod_name=start['pod_name'], instance_ids=iids)
            existed = any(k == key for k in created.values())
            result, ok = self._adopt(key, start, iids[0] if iids else None, key in launched, existed)
            handled.update(iids)
            if not ok:
                unconfirmed.extend(iids)
            self.adopted.append(result)
        leftovers = sorted((({i for i in created if i not in confirmed} | set(listed)) - live) - handled)
        for iid in leftovers:
            self._rec_soft('orphan-found', instance_id=iid, job_key=created.get(iid, ''))
            if not self._terminate_confirmed(iid, 600):
                unconfirmed.append(iid)
        self._rec('sweep-done', leftovers=leftovers, adopted=[r.job_key for r in self.adopted],
                  unconfirmed=unconfirmed)
        if unconfirmed:
            self._close(f'instances {unconfirmed} could not be confirmed terminated')
            raise TerminationUnconfirmed(f'instances {unconfirmed} could not be confirmed terminated and may still be '
                                         'billing; terminate them in the provider\'s console and record it before '
                                         'anything more runs')
        return leftovers

    def _terminate_confirmed(self, iid: str, budget_seconds: int) -> bool:
        """Terminate, then confirm: the provider no longer knows the instance (or calls it terminated) and no longer
        lists it. True when confirmed within the budget."""
        end, pause = time.monotonic() + budget_seconds, 5
        while True:
            try:
                self._p.terminate(iid)
                self._rec_soft('instance-terminate-sent', instance_id=iid)
                state = self._p.get(iid)
                if state is None or state.status == TERMINATED:
                    if not any(s.instance_id == iid for s in self._p.list_instances()):
                        self._rec_soft('instance-terminated', instance_id=iid,
                                       seen='not found' if state is None else 'terminated')
                        with self._lock:
                            self._live.pop(iid, None)
                        return True
            except ProviderRefusal as e:
                self._rec_soft('instance-terminate-refused', instance_id=iid, detail=scrub(str(e))[:300])
                break
            except ProviderError as e:
                self._rec_soft('instance-terminate-retry', instance_id=iid, detail=scrub(str(e))[:300])
            if time.monotonic() + pause >= end:
                break
            time.sleep(pause)
            pause = min(pause * 2, 30)
        self._rec_soft('termination-unconfirmed', instance_id=iid)
        return False

    @contextlib.contextmanager
    def _shielded(self) -> Iterator[None]:
        """While an instance is terminated and its job settled, a signal is noted (the stop flag), never acted on."""
        previous: Dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                try:
                    previous[sig] = signal.signal(sig, self.on_signal)
                except (ValueError, OSError):
                    pass
        try:
            yield
        finally:
            for sig, handler in previous.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    def _at_exit(self) -> None:
        with self._lock:
            live = list(self._live)
        for iid in live:
            try:
                self._terminate_confirmed(iid, 300)
            except Exception:              # the last chance: ask once more, whatever failed
                try:
                    self._p.terminate(iid)
                except Exception:
                    pass

    # ------------------------------------------------------------------ one job

    def run_job(self, spec: JobSpec) -> JobResult:
        """One job, from its reserved worst line to its recorded end. Raises JobRefused (a cap, or a malformed job;
        nothing reserved), BalanceWait (the author's top-up is needed; nothing reserved), Interrupted (a stop was asked
        for, after the instance was terminated and the end recorded) or TerminationUnconfirmed."""
        with self._lock:
            if self._closed:
                raise RunnerClosed(f'the runner refuses new jobs: {self._closed}')
        self._check_stop()
        sized = self._check_spec(spec)
        key = spec.key
        self._claim_attempt(key)
        try:
            try:
                if spec.kind == STAGE:
                    # a stage job trains and reads nothing, so it has no charge line; its time-based worst case
                    # is reserved apart and its metered time is printed beside the journal (u87_spend, stage jobs).
                    rid = self._meter.reserve_stage_job(spec.unit, spec.label, spec.provider, spec.card,
                                                        spec.price_micro_per_hour, spec.limits.worst_seconds(),
                                                        attempt=spec.attempt,
                                                        research_unit=spec.research_unit or None)
                else:
                    rid = self._meter.reserve_job(spec.unit, spec.label, spec.kind, spec.family, spec.provider,
                                                  spec.tokens_worst, attempt=spec.attempt,
                                                  seconds_worst=spec.limits.worst_seconds())
            except CapRefusal as e:
                self._rec('job-refused', job_key=key, why=str(e)[:500])
                raise JobRefused(f'{key}: {e}') from None
            except BalanceWait as e:
                self._rec('job-waits-for-top-up', job_key=key, why=str(e)[:500], balance_of=e.provider)
                raise
            try:
                local_dir = self._make_local_dir(spec)
                manifest = self._inputs_manifest(spec, sized)
                manifest_sha = hashlib.sha256(manifest).hexdigest()
                manifest_path = os.path.join(local_dir, INPUTS_NAME)
                _write_new(manifest_path, manifest)
            except (OSError, JobRefused) as e:
                self._meter.close_job(rid, f'the job was refused before its instance: {type(e).__name__}')
                self._rec('job-refused', job_key=key, why=scrub(str(e))[:500])
                raise JobRefused(f'{key}: {e}') from None
        except BaseException:
            with self._lock:
                self._in_flight.discard(key)
            raise
        name = f'{self._prefix}{spec.job_id}-a{spec.attempt}-{secrets.token_hex(3)}'
        attempt_dir = f'{spec.remote_root}/jobs/{spec.job_id}/attempt-{spec.attempt}'
        self._rec('job-start', job_key=key, reservation=rid, pod_name=name, card=spec.card, image=spec.image,
                  label=spec.label, unit=spec.unit, kind=spec.kind, family=spec.family,
                  tokens_worst=spec.tokens_worst, price_micro_per_hour=spec.price_micro_per_hour,
                  worst_seconds=spec.limits.worst_seconds(), inputs_manifest_sha256=manifest_sha,
                  inputs=[{'path': item.rel, 'sha256': item.sha256, 'size': size} for item, size in sized],
                  command=list(spec.command), secret_env_names=list(spec.secret_env_names),
                  limits=dataclasses.asdict(spec.limits), local_dir=local_dir, attempt_dir=attempt_dir,
                  max_output_bytes=spec.max_output_bytes, max_log_bytes=spec.max_log_bytes,
                  delete_paths=list(spec.delete_paths),
                  environment=dataclasses.asdict(spec.environment) if spec.environment else None)
        state: Dict[str, Any] = dict(instance_id=None, outcome='provider-failure', detail='', exit_code=None,
                                     done=None, outputs=(), create_sent=False, pod_name=name, deleted=(),
                                     instance_existed=False)
        pending: Optional[BaseException] = None
        t0_ns = time.monotonic_ns()
        t0 = time.monotonic()
        try:
            self._phases(spec, sized, name, local_dir, manifest_path, manifest_sha, attempt_dir, t0, state)
        except Interrupted as e:
            state.update(outcome='interrupted', detail=str(e))
            pending = e
        except _PhaseDeadline as e:
            state.update(outcome='deadline', detail=str(e))
        except _WrapperDied as e:
            state.update(outcome='wrapper-died', detail=str(e))
        except TransferError as e:
            state.update(outcome='transfer-failure', detail=scrub(str(e))[:500])
        except InstanceGone as e:
            state.update(outcome='instance-lost', detail=scrub(str(e))[:500])
        except CapacityUnavailable as e:
            state.update(outcome='no-card', detail=scrub(str(e))[:500])
        except OutcomeUnknown as e:
            state.update(outcome='provider-failure', detail=scrub(str(e))[:500], instance_existed=True)
        except ProviderRefusal as e:
            short = e.status == 402 and state['instance_id'] is None
            state.update(outcome='balance-short' if short else 'provider-failure', detail=scrub(str(e))[:500])
        except (ProviderError, SealedRefusal) as e:
            state.update(outcome='provider-failure', detail=scrub(str(e))[:500])
        except BaseException as e:         # a signal, an exit, a journal failure or a fault in this code
            state.update(outcome='interrupted' if isinstance(e, (KeyboardInterrupt, SystemExit)) else 'runner-error',
                         detail=f'{type(e).__name__}: {scrub(str(e))[:300]}')
            pending = e
        finally:
            confirmed, elapsed, basis, failure = self._finish(spec, key, rid, t0_ns, state)
        if not confirmed:
            which = state['instance_id'] or 'named ' + state['pod_name']
            raise TerminationUnconfirmed(f'instance {which} of {key} could not be confirmed '
                                         'terminated and may still be billing; nothing more runs until a person has '
                                         'terminated it in the console')
        if pending is not None:
            raise pending
        return JobResult(job_key=key, outcome=state['outcome'], exit_code=state['exit_code'],
                         instance_id=state['instance_id'], metered_ns=elapsed, local_dir=local_dir,
                         outputs=state['outputs'], done=state['done'], detail=state['detail'], reservation=rid,
                         tokens=state.get('tokens'), charge_basis=basis, counts_as_failure=failure,
                         deleted=tuple(state['deleted']))

    def _phases(self, spec: JobSpec, sized: List[Tuple[InputFile, int]], name: str, local_dir: str,
                manifest_path: str, manifest_sha: str, attempt_dir: str, t0: float, state: Dict[str, Any]) -> None:
        p, limits, key = self._p, spec.limits, spec.key
        runner_deadline = t0 + limits.runner_seconds()
        start_deadline = t0 + limits.provision_seconds
        request = InstanceRequest(name=name, card=spec.card, card_count=1, image=spec.image,
                                  container_disk_gb=spec.container_disk_gb, data_centre=spec.data_centre,
                                  volume_id=spec.volume_id, volume_mount=spec.volume_mount, env=JOB_ENV,
                                  self_end_after_seconds=limits.after_start_seconds(),
                                  exit_after_seconds=limits.after_start_seconds() + SELF_EXIT_AFTER_END_SECONDS)
        self._check_stop()
        self._rec('instance-create-request', job_key=key, pod_name=name, card=spec.card,
                  data_centre=spec.data_centre, volume_id=spec.volume_id,
                  self_end_after_seconds=request.self_end_after_seconds)
        state['create_sent'] = True
        try:
            created = p.create(request)
        except ProviderError as e:
            if e.status not in NOTHING_CREATED and e.code != 'not-sent' and not isinstance(e, CapacityUnavailable):
                state['instance_existed'] = True  # an instance may exist; it is looked for by its unique name
            if e.status == 202:
                # The internal code review of 23 December 2026, A: a queued pod can appear after the look-up
                # by name has found nothing and bill unseen while the next job runs, so the end is counted unconfirmed,
                # as a failed look-up is: the runner closes, and the next start sweeps before anything runs.
                state['lookup_failed'] = True
            raise
        state['instance_id'] = created.instance_id
        state['instance_existed'] = True
        with self._lock:
            self._live[created.instance_id] = key
        self._rec('instance-created', job_key=key, instance_id=created.instance_id, status=created.raw_status,
                  cost_micro_per_hour=created.cost_micro_per_hour, data_centre=created.data_centre)
        iid = created.instance_id
        self._check_instance(self._wait_running(iid, start_deadline), spec)
        self._wait_commands(iid, start_deadline)
        up_deadline = min(time.monotonic() + limits.upload_seconds, runner_deadline)
        self._make_attempt_dir(iid, attempt_dir, up_deadline)
        if spec.delete_paths:
            state['deleted'] = self._delete_checkpoints(iid, spec, up_deadline)

        for item, size in sized:
            self._check_stop()
            p.upload_file(iid, item.local_path, f'{attempt_dir}/in/{item.rel}', item.sha256, up_deadline)
            self._rec('input-uploaded', job_key=key, path=item.rel, sha256=item.sha256, size=size)
        p.upload_file(iid, manifest_path, f'{attempt_dir}/in/{INPUTS_NAME}', manifest_sha, up_deadline)
        self._rec('inputs-list-uploaded', job_key=key, sha256=manifest_sha)

        env = {n: os.environ[n] for n in spec.secret_env_names}
        env.update(JOB_ENV)
        env.update(U87_JOB_ID=spec.job_id, U87_ATTEMPT=str(spec.attempt))
        wrapper = f'{attempt_dir}/in/{spec.wrapper_rel}'
        argv = ['sh', '-c', LAUNCH, 'sh', attempt_dir, spec.remote_python, wrapper, '--attempt-dir', attempt_dir,
                '--inputs-sha256', manifest_sha, '--max-seconds', str(limits.job_seconds)]
        e = spec.environment
        if e is not None:
            argv += ['--environment', e.folder, '--environment-sha256', e.receipt_sha256, '--image', spec.image,
                     '--lock-sha256', e.lock_sha256]
            argv += (['--every-byte'] if e.every_byte else []) + (['--libraries'] if e.libraries else [])
        argv += ['--'] + list(spec.command)
        self._check_stop()
        if time.monotonic() >= up_deadline:
            raise _PhaseDeadline('the inputs took longer than their time')
        res = p.run(iid, argv, env=env, timeout_seconds=20)
        answer = res.stdout.strip()
        if res.exit_code != 0 or answer not in ('LAUNCHED', 'ALREADY'):
            raise ProviderError(f'the job could not be launched (exit status {res.exit_code}, {answer[:40]!r})')
        launched = time.monotonic()
        self._rec('job-launched', job_key=key, attempt_dir=attempt_dir, answer=answer)

        done_deadline = min(launched + limits.job_seconds + limits.wrapper_grace_seconds,
                            runner_deadline - limits.download_seconds)
        self._wait_done(iid, attempt_dir, local_dir, launched, done_deadline, key)
        down_deadline = min(time.monotonic() + limits.download_seconds, runner_deadline)
        self._take_done(key, spec.kind, spec.max_output_bytes, spec.max_log_bytes, iid, attempt_dir, local_dir,
                        down_deadline, state)

    def _take_done(self, key: str, kind: str, max_out: int, max_log: int, iid: str, attempt_dir: str,
                   local_dir: str, deadline: float, state: Dict[str, Any]) -> None:
        done, outputs = self._fetch(key, max_out, max_log, iid, attempt_dir, local_dir, deadline)
        status, code = done.get('status'), done.get('exit_code')
        state.update(done=done, outputs=outputs, exit_code=code if isinstance(code, int) and not isinstance(code, bool)
                     else None, detail=str(done.get('detail') or '')[:500])
        state['outcome'] = 'completed' if status == 'exited' and code == 0 else OUTCOMES.get(status, 'job-failed')
        if state['outcome'] == 'completed':
            state['tokens'] = self._read_counts(key, kind, local_dir, outputs)

    def _read_counts(self, key: str, kind: str, local_dir: str, outputs: Tuple[Tuple[str, str, int], ...]
                     ) -> Optional[int]:
        """The tokens a completed job reported in out/COUNTS.json (verified by its SHA-256 from the outputs list):
        a training job's billed tokens, or a reading's sum of its answers' counts of generated tokens (line 254)."""
        for rel, sha, _size in outputs:
            if rel == COUNTS_NAME:
                doc = read_verified_json(os.path.join(local_dir, 'out', rel), sha, SMALL_FILE_BYTES)
                tokens = doc.get('tokens') if isinstance(doc, dict) else None
                if not isinstance(doc, dict) or doc.get('schema') != 'u87-counts/1' or doc.get('kind') != kind \
                        or not _whole(tokens):
                    self._rec('counts-malformed', job_key=key)
                    return None
                return tokens
        self._rec('counts-missing', job_key=key)
        return None

    def _delete_checkpoints(self, iid: str, spec: JobSpec, deadline: float) -> Tuple[str, ...]:
        """Delete the checkpoints the job carries (u87_retention, E1327 question 15) and record each one gone. A
        failure to delete is recorded and never fails the job: the checkpoint stays, costing storage only."""
        root = f'{spec.remote_root}/checkpoints'
        paths = [check_remote_path(p) for p in spec.delete_paths]
        for p_ in paths:
            if not p_.startswith(root + '/'):
                raise ProviderRefusal(f'{p_} is not a checkpoint under {root}')
        if time.monotonic() >= deadline:
            raise _PhaseDeadline('no time was left to delete checkpoints')
        gone: List[str] = []
        try:
            res = self._p.run(iid, ['sh', '-c', DELETE, 'sh', root] + paths, timeout_seconds=25)
            lines = res.stdout.splitlines() if res.exit_code == 0 else []
        except (InstanceGone, ProviderRefusal):
            raise
        except ProviderError:
            lines = []
        for p_ in paths:
            if f'gone {p_}' in lines:
                gone.append(p_)
                self._rec('checkpoint-deleted', job_key=spec.key, path=p_)
            else:
                self._rec('checkpoint-delete-failed', job_key=spec.key, path=p_)
        return tuple(gone)

    def _finish(self, spec: JobSpec, key: str, rid: str, t0_ns: int,
                state: Dict[str, Any]) -> Tuple[bool, int, str, bool]:
        """Terminate and confirm, then record the job's end and its metered shadow. Shielded from signals."""
        with self._shielded():
            iid = state['instance_id']
            if iid is None and state['create_sent']:
                # A create may have taken effect unseen (an unknown outcome, or a signal just after its reply):
                # the instance is looked for by its unique name, and one found is terminated.
                iid = self._find_by_name(state['pod_name'], state)
            if iid is not None:
                confirmed = self._terminate_confirmed(iid, spec.limits.terminate_seconds)
            else:
                # The internal code review of 22 December 2026, item 2: a look-up that failed cannot rule
                # an instance out, so it is unconfirmed, as an unconfirmed termination is: the runner closes, and the
                # next start sweeps before anything runs.
                confirmed = not state.get('lookup_failed', False)
            elapsed = time.monotonic_ns() - t0_ns
            try:
                basis, failure = self._end(key, rid, iid, elapsed, state, adopted=False)
            finally:
                with self._lock:
                    self._in_flight.discard(key)
            if not confirmed:
                which = iid if iid is not None else 'named ' + state['pod_name']
                self._close(f'instance {which} could not be confirmed terminated; it may still be billing')
            return confirmed, elapsed, basis, failure

    def _end(self, key: str, rid: str, iid: Optional[str], metered_ns: int, state: Dict[str, Any],
             adopted: bool) -> Tuple[str, bool]:
        basis, failure = classify(state['outcome'], bool(state.get('instance_existed')) or iid is not None)
        self._rec('job-end', job_key=key, outcome=state['outcome'], exit_code=state['exit_code'], instance_id=iid,
                  reservation=rid, charge_basis=basis, counts_as_failure=failure, tokens=state.get('tokens'),
                  metered_seconds=round(metered_ns / 1e9, 3), adopted=adopted,
                  outputs=[{'path': r, 'sha256': s, 'size': n} for r, s, n in state['outputs']],
                  refused_outputs=list((state['done'] or {}).get('refused_outputs') or [])[:50],
                  detail=str(state['detail'])[:500])
        if rid:
            if basis == 'none':
                self._meter.close_job(rid, f'no instance existed ({state["outcome"]})')
            else:
                self._meter.job_ended(rid, metered_ns, state['outcome'], state.get('tokens'))
        return basis, failure

    def _find_by_name(self, name: str, state: Dict[str, Any]) -> Optional[str]:
        try:
            found = [s.instance_id for s in self._p.list_instances() if s.name == name and s.status != TERMINATED]
        except ProviderError as e:
            self._rec_soft('instance-lookup-failed', pod_name=name, detail=scrub(str(e))[:300])
            state['instance_existed'] = True     # it cannot be ruled out: _finish closes the runner, so the next
            state['lookup_failed'] = True        # start sweeps before anything runs
            return None
        if not found:
            return None
        self._rec_soft('instance-found-by-name', pod_name=name, instance_ids=found)
        state['instance_existed'] = True
        state['instance_id'] = found[0]
        with self._lock:
            for iid in found:
                self._live[iid] = state.get('pod_name', name)
        for extra in found[1:]:
            self._terminate_confirmed(extra, 300)
        return found[0]

    # ------------------------------------------------------------------ adoption

    def _adopt(self, key: str, start: Dict[str, Any], iid: Optional[str], was_launched: bool,
               existed: bool = False) -> Tuple[JobResult, bool]:
        """A job a dead session started and did not end (E1327, question 16): its live pod is waited for and its
        outputs fetched; only a lost pod, a job that failed or died, or one never launched, is a failed attempt."""
        rid = start.get('reservation', '')
        limits = start.get('limits') or {}
        runner_seconds = sum(int(limits.get(k, 0)) for k in ('provision_seconds', 'upload_seconds', 'job_seconds',
                                                              'wrapper_grace_seconds', 'download_seconds',
                                                              'slack_seconds'))
        left = max(0.0, (start['utc_ns'] + runner_seconds * 1_000_000_000 - time.time_ns()) / 1e9)
        attempt_dir = start.get('attempt_dir', '')
        local_dir = self._adoption_dir(start['local_dir'])
        state: Dict[str, Any] = dict(instance_id=iid, outcome='instance-lost', detail='', exit_code=None, done=None,
                                     outputs=(), deleted=(), instance_existed=iid is not None or existed)
        self._rec('job-adopt', job_key=key, instance_id=iid, launched=was_launched, seconds_left=int(left),
                  local_dir=local_dir)
        if iid is not None:
            with self._lock:
                self._live[iid] = key
        try:
            if iid is None and existed:
                state['detail'] = 'its instance was terminated before the dead session recorded the job\'s end'
            elif iid is None:
                state.update(outcome='no-instance', detail='no instance of this job is listed by the provider')
            else:
                st = self._p.get(iid)
                if st is None or st.status in (EXITED, ERROR, TERMINATED):
                    state['detail'] = f'the pod is {st.raw_status if st else "no longer known"}'
                elif not was_launched:
                    state.update(outcome='not-launched', detail='the session ended before the job was launched')
                else:
                    now = time.monotonic()
                    self._wait_done(iid, attempt_dir, local_dir, now, now + left, key)
                    down = time.monotonic() + max(60, int(limits.get('download_seconds', 1800)))
                    self._take_done(key, start.get('kind', ''), int(start.get('max_output_bytes') or 1),
                                    int(start.get('max_log_bytes') or 1), iid, attempt_dir, local_dir, down, state)
        except _PhaseDeadline as e:
            state.update(outcome='deadline', detail=str(e))
        except _WrapperDied as e:
            state.update(outcome='wrapper-died', detail=str(e))
        except TransferError as e:
            state.update(outcome='transfer-failure', detail=scrub(str(e))[:500])
        except InstanceGone as e:
            state.update(outcome='instance-lost', detail=scrub(str(e))[:500])
        except (ProviderError, SealedRefusal, OSError) as e:
            state.update(outcome='provider-failure', detail=scrub(str(e))[:500])
        with self._shielded():
            confirmed = True if iid is None else self._terminate_confirmed(iid, 600)
            metered = max(0, time.time_ns() - int(start['utc_ns']))
            basis, failure = self._end(key, rid, iid, metered, state, adopted=True)
        return JobResult(job_key=key, outcome=state['outcome'], exit_code=state['exit_code'], instance_id=iid,
                         metered_ns=metered, local_dir=local_dir, outputs=state['outputs'], done=state['done'],
                         detail=state['detail'], reservation=rid, tokens=state.get('tokens'), charge_basis=basis,
                         counts_as_failure=failure, adopted=True), confirmed

    @staticmethod
    def _adoption_dir(local_dir: str) -> str:
        """A new folder beside nothing the dead session wrote: its files are kept, never replaced."""
        os.makedirs(local_dir, exist_ok=True)
        for n in range(1, 100):
            path = os.path.join(local_dir, f'adopted-{n}')
            try:
                os.mkdir(path)
            except FileExistsError:
                continue
            os.mkdir(os.path.join(path, 'state'))
            os.mkdir(os.path.join(path, 'out'))
            return path
        raise RunnerStop(f'{local_dir} holds 99 adoption folders; a person must look')

    # ------------------------------------------------------------------ phases

    def _wait_running(self, iid: str, deadline: float) -> InstanceState:
        last, unseen_since = None, None
        while True:
            self._check_stop()
            if time.monotonic() >= deadline:
                raise _PhaseDeadline('the instance did not run within its start time')
            try:
                st = self._p.get(iid)
            except ProviderRefusal:
                raise
            except ProviderError:
                time.sleep(START_POLL_SECONDS)
                continue
            if st is None:
                unseen_since = unseen_since or time.monotonic()
                if time.monotonic() - unseen_since > VANISHED_GRACE_SECONDS:
                    raise InstanceGone(f'instance {iid} vanished before it ran')
                time.sleep(START_POLL_SECONDS)
                continue
            unseen_since = None
            if st.raw_status != last:
                self._rec('instance-status', instance_id=iid, status=st.raw_status)
                last = st.raw_status
            if st.status == RUNNING:
                return st
            if st.status in (EXITED, ERROR, TERMINATED):
                raise ProviderError(f'instance {iid} reached {st.raw_status} before it ran')
            time.sleep(START_POLL_SECONDS)

    def _check_instance(self, st: InstanceState, spec: JobSpec) -> None:
        problems: List[str] = []
        cloud = getattr(self._p, 'required_cloud', None)
        if cloud and st.cloud != cloud:
            problems.append(f'its cloud is {st.cloud}, not {cloud}')
        if st.card != spec.card or st.card_count != 1:
            problems.append(f'it has {st.card_count} of {st.card!r}, not one {spec.card!r}')
        # the digest names the image's bytes, so it is compared, not how the provider writes the name
        # (RunPod's schema does not say in what form it reports a reference); one reported with no digest is refused.
        # Two digests name the image: the index's, asked for, and its linux/amd64 manifest's, which the index names.
        digest = (st.image or '').rpartition('@')[2]
        reported = 'the index' if digest == spec.image.rpartition('@')[2] else \
            'the linux/amd64 manifest' if digest and digest == spec.image_platform_digest else None
        if spec.require_image_echo and reported is None:
            problems.append(f'its image is reported as {str(st.image)[:240]}, not at the digest asked for')
        if spec.volume_id and (spec.volume_id, spec.volume_mount) not in st.volumes:
            problems.append('the network volume is not mounted where it was asked for')
        if spec.data_centre and st.data_centre and st.data_centre != spec.data_centre:
            problems.append(f'it is in {st.data_centre}, not {spec.data_centre}')
        if st.cost_micro_per_hour is None:
            problems.append('the provider reported no hourly rate, so the reservation cannot be checked against it')
        elif st.cost_micro_per_hour > spec.card_price_micro_per_hour:
            problems.append(f'its hourly rate ({cents_text(st.cost_micro_per_hour)} USD) is above the card price '
                            f'reserved ({cents_text(spec.card_price_micro_per_hour)} USD)')
        self._rec('instance-checked', instance_id=st.instance_id, cloud=st.cloud, card=st.card,
                  card_count=st.card_count, image=st.image, image_digest_reported=reported, data_centre=st.data_centre,
                  volumes=[list(v) for v in st.volumes], cost_micro_per_hour=st.cost_micro_per_hour, problems=problems)
        if problems:
            raise ProviderRefusal('the instance is not the one reserved: ' + '; '.join(problems))

    def _wait_commands(self, iid: str, deadline: float) -> None:
        while True:
            self._check_stop()
            if time.monotonic() >= deadline:
                raise _PhaseDeadline('the instance did not accept a command within its start time')
            try:
                if self._p.run(iid, ['true'], timeout_seconds=10).exit_code == 0:
                    self._rec('instance-ready', instance_id=iid)
                    return
            except (InstanceGone, ProviderRefusal):
                raise
            except ProviderError:
                pass
            time.sleep(START_POLL_SECONDS)

    def _make_attempt_dir(self, iid: str, attempt_dir: str, deadline: float) -> None:
        check_remote_path(attempt_dir)
        nonce = secrets.token_hex(8)
        for _ in range(4):
            self._check_stop()
            if time.monotonic() >= deadline:
                raise _PhaseDeadline('the attempt folder could not be made within the inputs\' time')
            try:
                res = self._p.run(iid, ['sh', '-c', MAKE_ATTEMPT, 'sh', attempt_dir, nonce], timeout_seconds=20)
            except (InstanceGone, ProviderRefusal):
                raise
            except ProviderError:
                continue
            answer = res.stdout.strip()
            if res.exit_code == 0 and answer == 'MADE':
                self._rec('attempt-folder-made', instance_id=iid, attempt_dir=attempt_dir)
                return
            if answer == 'EXISTS':
                raise ProviderRefusal(f'{attempt_dir} exists on the instance already; an attempt never reuses a '
                                      'folder, so the next attempt takes the next number')
        raise ProviderError('the attempt folder could not be made')

    def _wait_done(self, iid: str, attempt_dir: str, local_dir: str, launched: float, deadline: float,
                   key: str) -> None:
        last, last_beat = None, 0.0
        while True:
            self._check_stop()
            now = time.monotonic()
            if now >= deadline:
                raise _PhaseDeadline('the job ran past its time without the wrapper ending it')
            try:
                res = self._p.run(iid, ['sh', '-c', POLL, 'sh', attempt_dir], timeout_seconds=15)
                answer = res.stdout.strip() if res.exit_code == 0 else 'UNANSWERED'
            except (InstanceGone, ProviderRefusal):
                raise
            except ProviderError as e:
                answer = 'UNREACHABLE'
                if not e.transient:
                    st = self._p.get(iid)
                    if st is None or st.status in (EXITED, ERROR, TERMINATED):
                        raise InstanceGone(f'instance {iid} ended while the job ran '
                                           f'({st.raw_status if st else "no longer known"})')
            if answer == 'DONE':
                self._rec('job-done-seen', job_key=key, seconds_since_launch=int(now - launched))
                return
            if answer == 'DEAD' or (answer == 'NOPID' and now - launched > NOPID_GRACE_SECONDS):
                self._diagnose(iid, attempt_dir, local_dir, deadline, key)
                raise _WrapperDied(f'the wrapper ended without its DONE record ({answer})')
            if answer != last or now - last_beat >= HEARTBEAT_SECONDS:
                self._rec('job-poll', job_key=key, answer=answer, seconds_since_launch=int(now - launched))
                last, last_beat = answer, now
            time.sleep(JOB_POLL_SECONDS)

    def _diagnose(self, iid: str, attempt_dir: str, local_dir: str, deadline: float, key: str) -> None:
        """Best effort: the wrapper's and the job's own logs, so that a person can see why the wrapper died."""
        for name in ('wrapper.err', 'wrapper.out', 'job.err'):
            try:
                sha, size = self._p.download_file(iid, f'{attempt_dir}/state/{name}',
                                                  os.path.join(local_dir, 'state', name), None, None, deadline,
                                                  DIAGNOSTIC_BYTES)
                self._rec('fetched', job_key=key, path=f'state/{name}', sha256=sha, size=size)
            except (TransferError, ProviderError, OSError):
                continue

    def _fetch(self, key: str, max_output_bytes: int, max_log_bytes: int, iid: str, attempt_dir: str,
               local_dir: str, deadline: float) -> Tuple[Dict[str, Any], Tuple[Tuple[str, str, int], ...]]:
        p = self._p
        state_local, out_local = os.path.join(local_dir, 'state'), os.path.join(local_dir, 'out')
        done_path = os.path.join(state_local, 'DONE')
        done_sha, done_size = p.download_file(iid, f'{attempt_dir}/state/DONE', done_path, None, None, deadline,
                                              SMALL_FILE_BYTES)
        self._rec('fetched', job_key=key, path='state/DONE', sha256=done_sha, size=done_size)
        done = read_verified_json(done_path, done_sha, SMALL_FILE_BYTES)
        if not isinstance(done, dict):
            raise TransferError('the DONE record is not a JSON object')
        outputs: List[Tuple[str, str, int]] = []
        manifest_sha = done.get('outputs_manifest_sha256')
        if isinstance(manifest_sha, str) and HEX64.match(manifest_sha):
            manifest_path = os.path.join(state_local, 'outputs-manifest.json')
            p.download_file(iid, f'{attempt_dir}/state/outputs-manifest.json', manifest_path, manifest_sha, None,
                            deadline, SMALL_FILE_BYTES)
            self._rec('fetched', job_key=key, path='state/outputs-manifest.json', sha256=manifest_sha)
            manifest = read_verified_json(manifest_path, manifest_sha, SMALL_FILE_BYTES)
            files = manifest.get('files') if isinstance(manifest, dict) else None
            if not isinstance(files, list):
                raise TransferError('the outputs list is malformed')
            total = 0
            for entry in files:
                rel = _safe_rel(entry.get('path') if isinstance(entry, dict) else None)
                sha, size = entry.get('sha256'), entry.get('size')
                if not isinstance(sha, str) or not HEX64.match(sha) or not _whole(size):
                    raise TransferError(f'the outputs list holds a malformed entry for {rel}')
                total += size
                if total > max_output_bytes:
                    raise TransferError(f'the outputs pass the {max_output_bytes} bytes allowed')
                local = os.path.join(out_local, rel)
                os.makedirs(os.path.dirname(local), exist_ok=True)
                p.download_file(iid, f'{attempt_dir}/out/{rel}', local, sha, size, deadline, max_output_bytes)
                self._rec('output-fetched', job_key=key, path=rel, sha256=sha, size=size)
                outputs.append((rel, sha, size))
        for log in ('job.out', 'job.err'):
            stem = log.replace('.', '_')
            sha, size = done.get(f'{stem}_sha256'), done.get(f'{stem}_size')
            if isinstance(sha, str) and HEX64.match(sha) and _whole(size):
                p.download_file(iid, f'{attempt_dir}/state/{log}', os.path.join(state_local, log), sha, size,
                                deadline, max_log_bytes)
                self._rec('fetched', job_key=key, path=f'state/{log}', sha256=sha, size=size)
        return done, tuple(outputs)

    # ------------------------------------------------------------------ checks before any money

    def _check_spec(self, spec: JobSpec) -> List[Tuple[InputFile, int]]:
        problems: List[str] = []
        if not isinstance(spec, JobSpec):
            raise JobRefused('a job is described by a JobSpec')
        label = scrub(f'{spec.job_id}/attempt-{spec.attempt}')[:80]
        if spec.provider != self._p.name:
            problems.append(f'the job names provider {spec.provider!r}, and this runner works through {self._p.name}')
        if not isinstance(spec.job_id, str) or not JOB_ID.match(spec.job_id):
            problems.append('a job identifier is 1 to 30 lower-case letters, digits and hyphens')
        if not _whole(spec.attempt) or not 1 <= spec.attempt <= MAX_ATTEMPTS:
            problems.append(f'an attempt is numbered 1 to {MAX_ATTEMPTS}')
        if spec.kind == STAGE:
            if spec.family or spec.tokens_worst != 0 or not spec.unit.startswith('stage|'):
                problems.append('a stage job names no family, no tokens and a stage| unit')
            if spec.research_unit and not (isinstance(spec.research_unit, str)
                                           and spec.research_unit.startswith('research|')):
                problems.append('a stage job is charged only to a research| unit')
        elif spec.kind not in KINDS or spec.family not in ('llama', 'gemma') or not _whole(spec.tokens_worst):
            problems.append('a job names its kind (training or reading), its family and its worst tokens')
        if spec.research_unit and spec.kind != STAGE:
            problems.append('only a stage job is charged to a research| unit')
        if not spec.unit or not isinstance(spec.label, str) or not spec.label.startswith(spec.unit + '|'):
            problems.append('a job names its unit in the spending journal and a label under it')
        if any(not isinstance(p_, str) for p_ in spec.delete_paths):
            problems.append('the checkpoints to delete are paths')
        if not _whole(spec.card_price_micro_per_hour) or spec.card_price_micro_per_hour == 0 \
                or not _whole(spec.extra_micro_per_hour):
            problems.append('prices are whole millionths of a dollar an hour, the card\'s above zero')
        if not spec.card or not isinstance(spec.card, str):
            problems.append('a job names its card')
        if not spec.allow_unpinned_image and not PINNED_IMAGE.match(spec.image or ''):
            problems.append('the image is not pinned by its digest (name@sha256:<64 hexadecimal characters>)')
        if spec.image_platform_digest and not DIGEST.match(spec.image_platform_digest):
            problems.append('the image\'s own digest for this machine type is sha256:<64 hexadecimal characters>')
        if spec.environment is None:
            if spec.kind in KINDS:
                problems.append('a training or reading job names the environment it runs in, by its receipt\'s SHA-256')
        elif not isinstance(spec.environment, Environment) or not all(
                isinstance(h, str) and HEX64.match(h)
                for h in (spec.environment.receipt_sha256, spec.environment.lock_sha256)):
            problems.append('an environment is named by its receipt\'s and its lock\'s SHA-256')
        if not _whole(spec.container_disk_gb) or not 1 <= spec.container_disk_gb <= 4096:
            problems.append('the container disk is 1 to 4096 GB')
        try:
            check_remote_path(spec.remote_root)
            if isinstance(spec.environment, Environment):
                check_remote_path(spec.environment.folder)
        except TransferError as e:
            problems.append(str(e))
        if (spec.volume_id is None) != (spec.volume_mount is None):
            problems.append('a network volume is given with its mount path, or neither is given')
        rels: Set[str] = set()
        for item in spec.inputs:
            if not isinstance(item, InputFile):
                problems.append('every input is an InputFile')
                continue
            try:
                rel = _safe_rel(item.rel)
            except TransferError as e:
                problems.append(str(e))
                continue
            if rel == INPUTS_NAME or rel in rels:
                problems.append(f'{rel} is named twice, or takes the inputs list\'s name')
            if not isinstance(item.sha256, str) or not HEX64.match(item.sha256):
                problems.append(f'{rel} has no SHA-256 of 64 lower-case hexadecimal characters')
            if not os.path.isabs(item.local_path):
                problems.append(f'{rel} is given by an absolute local path')
            rels.add(rel)
        if not rels:
            problems.append('a job has inputs')
        if spec.wrapper_rel not in rels:
            problems.append(f'the wrapper {spec.wrapper_rel!r} is not among the inputs')
        if not spec.command or len(spec.command) > MAX_COMMAND_ARGS:
            problems.append(f'a job\'s command has 1 to {MAX_COMMAND_ARGS} arguments')
        for arg in spec.command:
            if not isinstance(arg, str) or len(arg) > 4000 or '\x00' in arg or scrub(arg) != arg:
                problems.append('each argument of the command is text of at most 4,000 characters, with nothing in '
                                'it shaped like a key')
                break
        for env_name in spec.secret_env_names:
            if not ENV_NAME.match(env_name) or env_name == self._p.key_env_name or env_name.startswith('RUNPOD_') \
                    or env_name.startswith('U87_') or env_name in dict(JOB_ENV):
                problems.append(f'{env_name!r} cannot be passed to a job')
            elif not os.environ.get(env_name):
                problems.append(f'the environment variable {env_name} is not set; the caller sets it from the '
                                'keychain')
            else:
                self._j.guard_secret(os.environ[env_name])
        if not os.path.isabs(spec.local_results_dir) or os.path.islink(spec.local_results_dir) \
                or not os.path.isdir(spec.local_results_dir):
            problems.append('the local results folder is an absolute path to an existing folder, not a link')
        for value in (spec.max_output_bytes, spec.max_log_bytes):
            if not _whole(value) or value == 0:
                problems.append('the output and log limits are whole numbers of bytes above zero')
                break
        if isinstance(spec.limits, JobLimits):
            try:
                spec.limits.check()
            except JobRefused as e:
                problems.append(str(e))
        else:
            problems.append('a job has its JobLimits')
        sized: List[Tuple[InputFile, int]] = []
        if not problems:
            for item in spec.inputs:
                try:
                    sha, size = _hash_local(item.local_path)
                except OSError as e:
                    problems.append(f'{item.rel}: {type(e).__name__}')
                    continue
                if sha != item.sha256:
                    problems.append(f'{item.rel}: the local file is not the frozen one (its SHA-256 is {sha})')
                sized.append((item, size))
        if problems:
            self._rec('job-refused', job_key=label, why='; '.join(problems)[:1000])
            raise JobRefused(f'{label}: ' + '; '.join(problems))
        return sized

    def _claim_attempt(self, key: str) -> None:
        with self._lock:
            if key in self._in_flight:
                raise JobRefused(f'{key} is running now')
            self._in_flight.add(key)
        for rec in self._j.records():
            if rec.get('event') == 'job-start' and rec.get('job_key') == key:
                with self._lock:
                    self._in_flight.discard(key)
                self._rec('job-refused', job_key=key, why='this attempt has started before')
                raise JobRefused(f'{key} has started before; an attempt never runs twice, so the next attempt takes '
                                 'the next number')

    @staticmethod
    def _make_local_dir(spec: JobSpec) -> str:
        base = os.path.join(spec.local_results_dir, spec.job_id)
        if os.path.islink(base):
            raise JobRefused(f'{base} is a link, and the runner never writes through one')
        os.makedirs(base, exist_ok=True)
        local_dir = os.path.join(base, f'attempt-{spec.attempt}')
        try:
            os.mkdir(local_dir)
        except FileExistsError:
            raise JobRefused(f'{local_dir} exists already; an attempt never reuses a folder') from None
        os.mkdir(os.path.join(local_dir, 'state'))
        os.mkdir(os.path.join(local_dir, 'out'))
        return local_dir

    @staticmethod
    def _inputs_manifest(spec: JobSpec, sized: List[Tuple[InputFile, int]]) -> bytes:
        doc = {'schema': 'u87-inputs/1', 'job_id': spec.job_id, 'attempt': spec.attempt,
               'inputs': sorted(({'path': item.rel, 'sha256': item.sha256, 'size': size} for item, size in sized),
                                key=lambda e: e['path'])}
        return (json.dumps(doc, sort_keys=True, indent=1) + '\n').encode('utf-8')

    def provider_bill(self, instance_id: str, start_utc: str) -> Optional[int]:
        """M2 (line 254: "the report prints each provider's own charges for the run beside the journal's"):
        the provider's own bill for one pod since its start, in millionths of a dollar, where the adapter reads bills
        (u87_runpod.RunPodProvider.billed_for), else None. A record only: the caps are enforced from the journal."""
        read = getattr(self._p, 'billed_for', None)
        if read is None:
            return None
        got = read(instance_id, start_utc)
        return int(got['total_micro']) if isinstance(got, dict) and isinstance(got.get('total_micro'), int) else None


def install_signal_handlers(runner: RemoteRunner) -> None:
    """For the process that runs the runner from its main thread (u87_orchestrate.main): Control-C, a request to end
    and the window's closing ask every job in flight to stop (RemoteRunner.on_signal). Each ends its instance and
    settles, Interrupted leaves run_job, and the command ends; given again, it goes on."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, runner.on_signal)


def settle_result(meter: SpendMeter, result: JobResult, tokens: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """The orchestrator's charge line for a job's result (lines 254, 256; E1327 question 1). A completed job is charged
    its tokens: a training job's billed tokens (result.tokens, which the caller checks against the job's planned
    tokens), a reading's sum of its answers' counts of generated tokens, which the caller computes from the answers
    and passes. An attempt whose instance existed and did not complete is charged its worst line. A result with no
    instance has no charge (its reservation was closed). Returns the charge record, or None (no charge, or a
    calibration job whose line waits for the throughputs)."""
    if result.charge_basis == 'none':
        return None
    if result.charge_basis == 'tokens':
        use = result.tokens if tokens is None else tokens
        if use is None:
            raise RunnerStop(f'{result.job_key} completed without a count of its tokens; a person must look')
        return meter.settle_job(result.reservation, use, True)
    return meter.settle_job(result.reservation, None, False)
