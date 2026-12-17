#!/usr/bin/env python3
"""The rented-accelerator provider interface for Unit 87's runner, and a file transfer built on a provider's own
short-command call.

An adapter implements seven calls: create, get, list_instances, terminate, run (one short, bounded command on an
instance), upload_file and download_file. The runner uses nothing else from a provider, so a second provider of the
same kind (Data collection procedures, The route) is one more adapter beside u87_runpod.

ExecTransfer implements upload_file and download_file for any provider whose run call carries arguments and returns
standard output. Every chunk is checked by SHA-256 on the instance as it lands; every whole file is checked by SHA-256
on the instance before it takes its name, and again locally after a download. A file that does not arrive whole is
refused, never kept. The instance needs a POSIX sh, GNU coreutils (base64, sha256sum, head, tail, cat, mv, stat) and
Linux, as an Ubuntu image carries.

Standard library only. Python 3.9 or later. Written for T2-research on 6 December 2026 and not yet run (Gate Zero).
"""
from __future__ import annotations

import abc
import base64
import binascii
import dataclasses
import hashlib
import os
import re
import stat
import time
from typing import List, Mapping, Optional, Sequence, Tuple

O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
HEX64 = re.compile(r'^[0-9a-f]{64}$')
REMOTE_COMPONENT = re.compile(r'^[A-Za-z0-9._@+-]{1,128}$')

STARTING, RUNNING, EXITED, ERROR, TERMINATED, UNKNOWN = 'starting', 'running', 'exited', 'error', 'terminated', 'unknown'


class ProviderError(Exception):
    """A provider call failed. transient=True means the same call may be tried again unchanged."""

    def __init__(self, message: str, transient: bool = False, status: Optional[int] = None,
                 code: Optional[str] = None) -> None:
        Exception.__init__(self, message)
        self.transient = transient
        self.status = status
        self.code = code


class ProviderRefusal(ProviderError):
    """The provider refused the request outright (authentication, validation, balance, a limit of the account).
    Trying again unchanged changes nothing."""


class CapacityUnavailable(ProviderError):
    """No card of the kind asked for could be had now. The card is never changed for availability: the fallback card
    is chosen by a memory check only (Data collection procedures, The route)."""


class OutcomeUnknown(ProviderError):
    """A request may or may not have taken effect, and the provider's own list could not settle which."""


class InstanceGone(ProviderError):
    """The instance no longer exists at the provider."""


class TransferError(ProviderError):
    """A file did not arrive whole, or the instance holds something other than the file expected."""


@dataclasses.dataclass(frozen=True)
class InstanceRequest:
    """One instance for one job. env never holds a secret: a secret goes to the job's own command only."""
    name: str
    card: str
    card_count: int
    image: str
    container_disk_gb: int
    data_centre: Optional[str]
    volume_id: Optional[str]
    volume_mount: Optional[str]
    env: Tuple[Tuple[str, str], ...]
    self_end_after_seconds: int        # the instance asks its provider to terminate it this long after it starts
    exit_after_seconds: int            # and its first process ends this long after it starts, whatever happens


@dataclasses.dataclass(frozen=True)
class InstanceState:
    instance_id: str
    name: str
    status: str                        # one of STARTING, RUNNING, EXITED, ERROR, TERMINATED, UNKNOWN
    raw_status: str
    cost_micro_per_hour: Optional[int] # the provider's own hourly compute rate for this instance
    card: Optional[str]
    card_count: Optional[int]
    cloud: Optional[str]
    image: Optional[str]
    data_centre: Optional[str]
    volumes: Tuple[Tuple[str, str], ...]


@dataclasses.dataclass(frozen=True)
class RunResult:
    exit_code: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool
    duration_ms: Optional[int]


class AcceleratorProvider(abc.ABC):
    """What the runner needs from a rented-accelerator provider. An adapter holds its own key, read from an
    environment variable the caller sets, and never prints, logs or writes it."""

    name = ''                          # the spending meter's name for this provider, such as 'runpod'
    key_env_name = ''                  # the environment variable that holds its key
    required_cloud: Optional[str] = None   # the cloud every instance must report, where the provider has one

    @abc.abstractmethod
    def create(self, request: InstanceRequest) -> InstanceState:
        """Create one instance. Never sent twice for one request: an unknown outcome is settled from the
        provider's own list by the request's unique name, or raised as OutcomeUnknown."""

    @abc.abstractmethod
    def get(self, instance_id: str) -> Optional[InstanceState]:
        """The instance's state, or None when the provider no longer knows it."""

    @abc.abstractmethod
    def list_instances(self) -> List[InstanceState]:
        """Every instance on the account that the provider still lists."""

    @abc.abstractmethod
    def terminate(self, instance_id: str) -> None:
        """Ask for the instance's permanent termination. An instance already gone is not an error."""

    @abc.abstractmethod
    def run(self, instance_id: str, argv: Sequence[str], env: Optional[Mapping[str, str]] = None,
            timeout_seconds: int = 20) -> RunResult:
        """One short command on a running instance, without a shell unless argv starts one."""

    @abc.abstractmethod
    def upload_file(self, instance_id: str, local_path: str, remote_path: str, sha256: str,
                    deadline: float) -> None:
        """Copy a local file to remote_path, which takes its name only once its SHA-256 matches."""

    @abc.abstractmethod
    def download_file(self, instance_id: str, remote_path: str, local_path: str, sha256: Optional[str],
                      size: Optional[int], deadline: float, max_bytes: int) -> Tuple[str, int]:
        """Copy a file from the instance to a new local file, checked by SHA-256. (its SHA-256, its size)."""


def check_remote_path(path: str) -> str:
    """An absolute path on the instance, of plain components only: no spaces, quotes, '.' or '..'."""
    if not isinstance(path, str) or not path.startswith('/') or len(path) > 1024:
        raise TransferError(f'{path!r} is not an absolute path on the instance')
    for part in path[1:].split('/'):
        if part in ('.', '..') or not REMOTE_COMPONENT.match(part):
            raise TransferError(f'{path!r} holds a component the runner does not write: {part!r}')
    return path


# The scripts below run on the instance under sh -c, with their values passed as arguments, never pasted in.
MAKE_PARTS = 'set -eu; mkdir -p "$(dirname "$1")" "$2"; rm -f "$2"/*'
WRITE_PART = ('set -eu; p="$1"; shift; printf %s "$@" | base64 -d > "$p.tmp"; mv -f "$p.tmp" "$p"; '
              'sha256sum "$p" | cut -d " " -f 1')
ASSEMBLE = ('set -eu; export LC_ALL=C; t="$1.u87tmp"; '
            'cat "$2"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9] > "$t"; s=$(sha256sum "$t" | cut -d " " -f 1); '
            'if [ "$s" != "$3" ]; then rm -f "$t"; echo "mismatch $s"; exit 0; fi; '
            'mv -f "$t" "$1"; rm -f "$2"/*; rmdir "$2"; echo "ok $s"')
DESCRIBE = 'set -eu; test -f "$1"; test ! -L "$1"; stat -c %s "$1"; sha256sum "$1" | cut -d " " -f 1'
READ_RANGE = 'set -eu; tail -c +"$2" "$1" | head -c "$3" | base64 -w 0'


class ExecTransfer:
    """upload_file and download_file through the provider's own short-command call (run)."""

    transfer_arg_chars = 4000          # each argument at most 4,096 characters (RunPod, Run a command in a pod)
    transfer_args_per_call = 200       # at most 256 arguments, and a request body of at most 1 MiB
    transfer_download_bytes = 700_000  # 933,336 characters of base64, under the 1 MiB cap on standard output
    transfer_call_timeout = 25         # the most a call may wait (RunPod: 1 to 25 seconds)
    transfer_attempts = 4              # tries for one chunk before the file is refused

    def _sh(self, instance_id: str, script: str, args: Sequence[str], deadline: float) -> str:
        if time.monotonic() >= deadline:
            raise TransferError('the transfer ran past its time', transient=False)
        res = self.run(instance_id, ['sh', '-c', script, 'sh'] + list(args),  # type: ignore[attr-defined]
                       timeout_seconds=self.transfer_call_timeout)
        if res.timed_out:
            raise TransferError('a transfer call did not finish within its wait', transient=True)
        if res.truncated:
            raise TransferError('a transfer call\'s output was cut short', transient=True)
        if res.exit_code != 0:
            raise TransferError(f'a transfer call ended with exit status {res.exit_code}', transient=True)
        return res.stdout

    def _tries(self, what: str, deadline: float, call):  # type: ignore[no-untyped-def]
        last: Optional[Exception] = None
        for _ in range(self.transfer_attempts):
            try:
                return call()
            except TransferError as e:
                if not e.transient or time.monotonic() >= deadline:
                    raise
                last = e
        raise TransferError(f'{what} failed {self.transfer_attempts} times: {last}', transient=False)

    def upload_file(self, instance_id: str, local_path: str, remote_path: str, sha256: str,
                    deadline: float) -> None:
        check_remote_path(remote_path)
        if not isinstance(sha256, str) or not HEX64.match(sha256):
            raise TransferError('an upload names its SHA-256 as 64 lower-case hexadecimal characters')
        parts = remote_path + '.u87parts'
        per_call = self.transfer_arg_chars * self.transfer_args_per_call * 3 // 4
        if self.transfer_arg_chars % 4 or per_call % 3:
            raise TransferError('the chunk sizes must keep base64 whole across arguments and calls')
        self._tries('making the upload folder', deadline, lambda: self._sh(instance_id, MAKE_PARTS,
                                                                            [remote_path, parts], deadline))
        whole = hashlib.sha256()
        fd = os.open(local_path, os.O_RDONLY | os.O_NOFOLLOW | O_CLOEXEC)
        with os.fdopen(fd, 'rb') as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise TransferError(f'{local_path} is not a plain file')
            index = 0
            while True:
                chunk = f.read(per_call)
                if not chunk and index > 0:
                    break
                whole.update(chunk)
                text = base64.b64encode(chunk).decode('ascii')
                pieces = [text[i:i + self.transfer_arg_chars] for i in range(0, len(text), self.transfer_arg_chars)]
                part = f'{parts}/{index:08d}'
                want = hashlib.sha256(chunk).hexdigest()

                def one_part(part: str = part, pieces: List[str] = pieces, want: str = want) -> None:
                    got = self._sh(instance_id, WRITE_PART, [part] + pieces, deadline).strip()
                    if got != want:
                        raise TransferError(f'chunk {part} arrived as {got[:64]!r}, not {want}', transient=True)

                self._tries(f'chunk {index} of {remote_path}', deadline, one_part)
                index += 1
                if not chunk:
                    break
        if whole.hexdigest() != sha256:
            raise TransferError(f'{local_path} is not the file named by its SHA-256 (it changed, or the wrong file '
                                'was given); nothing was put in place', transient=False)

        def assemble() -> None:
            out = self._sh(instance_id, ASSEMBLE, [remote_path, parts, sha256], deadline).strip()
            if out != f'ok {sha256}':
                raise TransferError(f'{remote_path} assembled as {out[:80]!r}, not {sha256}', transient=False)

        self._tries(f'assembling {remote_path}', deadline, assemble)

    def download_file(self, instance_id: str, remote_path: str, local_path: str, sha256: Optional[str],
                      size: Optional[int], deadline: float, max_bytes: int) -> Tuple[str, int]:
        check_remote_path(remote_path)
        if sha256 is not None and not HEX64.match(sha256):
            raise TransferError('a download names its SHA-256 as 64 lower-case hexadecimal characters')
        if os.path.lexists(local_path):
            raise TransferError(f'{local_path} exists already; a download never replaces a file')

        def describe() -> Tuple[int, str]:
            words = self._sh(instance_id, DESCRIBE, [remote_path], deadline).split()
            if len(words) != 2 or not words[0].isdigit() or not HEX64.match(words[1]):
                raise TransferError(f'{remote_path} could not be described', transient=True)
            return int(words[0]), words[1]

        remote_size, remote_sha = self._tries(f'describing {remote_path}', deadline, describe)
        if sha256 is not None and remote_sha != sha256:
            raise TransferError(f'{remote_path} on the instance has SHA-256 {remote_sha}, not {sha256}')
        if size is not None and remote_size != size:
            raise TransferError(f'{remote_path} on the instance has {remote_size} bytes, not {size}')
        if remote_size > max_bytes:
            raise TransferError(f'{remote_path} has {remote_size} bytes, above the {max_bytes} allowed')
        partial = local_path + '.u87part'
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
        whole = hashlib.sha256()
        try:
            with os.fdopen(fd, 'wb') as f:
                for offset in range(0, remote_size, self.transfer_download_bytes):
                    n = min(self.transfer_download_bytes, remote_size - offset)

                    def one_range(offset: int = offset, n: int = n) -> bytes:
                        text = self._sh(instance_id, READ_RANGE, [remote_path, str(offset + 1), str(n)], deadline)
                        try:
                            data = base64.b64decode(text.strip(), validate=True)
                        except (binascii.Error, ValueError):
                            raise TransferError(f'bytes {offset} to {offset + n} came back unreadable',
                                                transient=True) from None
                        if len(data) != n:
                            raise TransferError(f'bytes {offset} to {offset + n} came back as {len(data)} bytes',
                                                transient=True)
                        return data

                    data = self._tries(f'bytes {offset} of {remote_path}', deadline, one_range)
                    f.write(data)
                    whole.update(data)
                f.flush()
                os.fsync(f.fileno())
            if whole.hexdigest() != remote_sha:
                raise TransferError(f'{remote_path} arrived with SHA-256 {whole.hexdigest()}, not {remote_sha}')
            os.link(partial, local_path)   # takes its name only if no file has it; never replaces one
        finally:
            if os.path.lexists(partial):
                os.unlink(partial)
        return remote_sha, remote_size
