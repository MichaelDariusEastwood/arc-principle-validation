#!/usr/bin/env python3
"""Unit 87's job wrapper, run on the rented instance by the runner: one job, from verified inputs to hashed outputs.

  python3 <A>/in/code/u87_pod_job.py --attempt-dir <A> --inputs-sha256 <H> --max-seconds <N>
      [--environment <F> --environment-sha256 <R> --image <I> --lock-sha256 <L> [--every-byte] [--libraries]]
      -- <job command...>

  1. It writes its own process number to <A>/state/wrapper.pid, so that the runner can tell a live wrapper from a dead
     one.
  2. It reads <A>/in/INPUTS.json only once its SHA-256 matches <H>, then checks every input named there by SHA-256 and
     size. A file that differs, a file that is missing, and any entry in <A>/in that the list does not name, refuse
     the job, which then never starts.
  3. It checks the environment the job will run in (decision E1505; lines 184, 188, 210):
     u87_env_install.py check, one of the inputs just verified, in a process of its own, on the folder <F> of the
     network volume, against its receipt at <R>, this pod's image <I> and the lock at <L>. Where the check refuses or
     fails, the job never starts; where it passes, its record is kept in DONE, and with --libraries the folder is on the
     path of every Python process of this pod. The run's one install job names no <F>, since it makes the folder; the
     runner gives every other job one.
  4. It runs the job's command in <A>, with no standard input, its output to <A>/state/job.out and job.err, in a
     session of its own, and stops it (SIGTERM, then SIGKILL after a grace) once <N> seconds, the check's among them,
     have passed. A SIGTERM, SIGINT or SIGHUP to the wrapper is passed to the job's session the same way.
  5. It hashes every file the job wrote under <A>/out into <A>/state/outputs-manifest.json (a link or any other kind
     of entry is named as refused and never followed), and writes <A>/state/DONE last, naming how the job ended, its
     exit status and the SHA-256 of the manifest and of both logs. Each of these files takes its name by an atomic
     rename, so the runner never reads half of one.

It prints nothing of the environment and holds no key: a secret the job needs reaches the job's environment through
the runner's launch command only. It imports nothing of the run's own, so that nothing unverified runs before the
inputs are checked.

Standard library only. Python 3.9 or later. Written on 6 December 2026; the environment's check on 23 December
2026. Not yet run on a pod.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

HEX64 = re.compile(r'^[0-9a-f]{64}$')
REL_PATH = re.compile(r'^[A-Za-z0-9._@+-]{1,128}(?:/[A-Za-z0-9._@+-]{1,128}){0,15}$')
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
TERM_GRACE_SECONDS = 30
ENVIRONMENT_SECONDS = 1800               # the most the environment's check may take, every byte read among it
CHUNK = 8 * 1024 * 1024
INPUTS_NAME = 'INPUTS.json'
EXIT_RAN, EXIT_ERROR, EXIT_REFUSED = 0, 1, 4


class Refused(Exception):
    """The inputs are not the inputs the runner sent; the job never starts."""


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def hash_file(path: str) -> Tuple[str, int]:
    """A plain file's SHA-256 and size, never through a link."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refused(f'{path} is not a plain file')
        h, size = hashlib.sha256(), 0
        while True:
            chunk = os.read(fd, CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
        return h.hexdigest(), size
    finally:
        os.close(fd)


def read_checked(path: str, sha256: str, limit: int = 64 * 1024 * 1024) -> bytes:
    """A small file's bytes, returned only once their SHA-256 matches."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refused(f'{path} is not a plain file')
        parts: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise Refused(f'{path} is larger than {limit} bytes')
            parts.append(chunk)
    finally:
        os.close(fd)
    data = b''.join(parts)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise Refused(f'{path} is not the file the runner sent (its SHA-256 differs)')
    return data


def write_atomic(path: str, data: bytes) -> None:
    tmp = path + '.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def safe_rel(rel: Any) -> str:
    if not isinstance(rel, str) or not REL_PATH.match(rel) or any(p in ('.', '..') for p in rel.split('/')):
        raise Refused(f'{rel!r} is not a path the runner writes')
    return rel


def list_tree(root: str) -> Tuple[List[str], List[str]]:
    """Every plain file under root, as paths relative to it, and every other entry (links included) as refused.
    Nothing is followed."""
    files: List[str] = []
    refused: List[str] = []
    stack = ['']
    while stack:
        rel_dir = stack.pop()
        with os.scandir(os.path.join(root, rel_dir) if rel_dir else root) as it:
            for entry in it:
                rel = f'{rel_dir}/{entry.name}' if rel_dir else entry.name
                if entry.is_symlink():
                    refused.append(rel)
                elif entry.is_dir(follow_symlinks=False):
                    stack.append(rel)
                elif entry.is_file(follow_symlinks=False):
                    files.append(rel)
                else:
                    refused.append(rel)
    return sorted(files), sorted(refused)


def verify_inputs(attempt_dir: str, inputs_sha256: str) -> int:
    """Check every input against INPUTS.json, itself checked against the SHA-256 the runner passed. The count."""
    in_dir = os.path.join(attempt_dir, 'in')
    doc = json.loads(read_checked(os.path.join(in_dir, INPUTS_NAME), inputs_sha256).decode('utf-8'))
    entries = doc.get('inputs') if isinstance(doc, dict) else None
    if not isinstance(entries, list) or not entries:
        raise Refused(f'{INPUTS_NAME} names no inputs')
    named = set()
    for e in entries:
        if not isinstance(e, dict):
            raise Refused(f'{INPUTS_NAME} holds an entry that is not an object')
        rel = safe_rel(e.get('path'))
        want, size = e.get('sha256'), e.get('size')
        if rel == INPUTS_NAME or rel in named or not isinstance(want, str) or not HEX64.match(want) \
                or not isinstance(size, int) or isinstance(size, bool):
            raise Refused(f'{INPUTS_NAME} holds a malformed entry for {rel}')
        got, got_size = hash_file(os.path.join(in_dir, rel))
        if got != want or got_size != size:
            raise Refused(f'{rel} is not the file the runner sent (SHA-256 {got}, {got_size} bytes)')
        named.add(rel)
    files, refused = list_tree(in_dir)
    extra = [f for f in files if f not in named and f != INPUTS_NAME]
    if extra or refused:
        raise Refused(f'the inputs folder holds entries the list does not name: {(extra + refused)[:10]}')
    return len(named)


def check_environment(args: argparse.Namespace) -> Tuple[str, Dict[str, Any]]:
    """The environment checked, and put on this pod's path where the job needs its libraries, by u87_env_install.py
    check, which stands beside this file among the verified inputs. ('', the check's record) where it passes; otherwise
    the status that ends the job before it starts, refused-environment (another environment than the one named) or
    environment-check-failed (no answer)."""
    program = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'u87_env_install.py')
    argv = [sys.executable, '-I', '-B', program, 'check', '--folder', args.environment, '--receipt-sha256',
            str(args.environment_sha256), '--image', str(args.image), '--lock-sha256', str(args.lock_sha256)]
    argv += (['--every-byte'] if args.every_byte else []) + (['--activate'] if args.libraries else [])
    try:
        r = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=ENVIRONMENT_SECONDS)
        record = json.loads(r.stdout.decode('utf-8', 'replace').strip().split('\n')[-1])
    except (subprocess.TimeoutExpired, OSError, ValueError) as e:
        return 'environment-check-failed', {'detail': f'the environment\'s check gave no answer ({type(e).__name__})'}
    if r.returncode == 0 and record.get('verdict') == 'PASS':
        return '', record
    return 'refused-environment' if r.returncode == EXIT_REFUSED else 'environment-check-failed', record


def stop_session(proc: 'subprocess.Popen[bytes]') -> Optional[int]:
    """SIGTERM to the job's whole session, then SIGKILL after the grace. Its exit status."""
    for sig, wait in ((signal.SIGTERM, TERM_GRACE_SECONDS), (signal.SIGKILL, TERM_GRACE_SECONDS)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        try:
            return proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
    return proc.poll()


def finish(state_dir: str, done: Dict[str, Any], t0: float) -> None:
    done['ended_utc'] = utc()
    done['wall_seconds'] = round(time.monotonic() - t0, 3)
    write_atomic(os.path.join(state_dir, 'DONE'), (json.dumps(done, sort_keys=True, indent=1) + '\n').encode('utf-8'))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Unit 87 job wrapper (runs on the instance)')
    parser.add_argument('--attempt-dir', required=True)
    parser.add_argument('--inputs-sha256', required=True)
    parser.add_argument('--max-seconds', required=True, type=int)
    for name in ('--environment', '--environment-sha256', '--image', '--lock-sha256'):
        parser.add_argument(name)
    for name in ('--every-byte', '--libraries'):
        parser.add_argument(name, action='store_true')
    parser.add_argument('job', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    job = args.job[1:] if args.job[:1] == ['--'] else args.job
    attempt_dir = os.path.abspath(args.attempt_dir)
    state_dir = os.path.join(attempt_dir, 'state')
    t0 = time.monotonic()
    write_atomic(os.path.join(state_dir, 'wrapper.pid'), f'{os.getpid()}\n'.encode('ascii'))
    done: Dict[str, Any] = {'schema': 'u87-pod-job-done/1', 'started_utc': utc(), 'exit_code': None}
    if not job or not HEX64.match(args.inputs_sha256) or args.max_seconds <= 0:
        done.update(status='wrapper-error', detail='the wrapper was called without a job, a SHA-256 or a time limit')
        finish(state_dir, done, t0)
        return EXIT_ERROR
    try:
        done['inputs_checked'] = verify_inputs(attempt_dir, args.inputs_sha256)
    except (Refused, OSError, ValueError) as e:
        done.update(status='refused-inputs', detail=str(e)[:500])
        finish(state_dir, done, t0)
        return EXIT_REFUSED
    job_env = dict(os.environ)
    if args.environment:
        status, done['environment'] = check_environment(args)
        if status:
            done.update(status=status, detail=str(done['environment'].get('detail') or '')[:500])
            finish(state_dir, done, t0)
            return EXIT_REFUSED
        job_env.update(U87_IMAGE=args.image, U87_ENVIRONMENT_SHA256=args.environment_sha256)

    holder: Dict[str, Any] = {'proc': None, 'signal': None}

    def on_signal(signum: int, frame: Any) -> None:
        holder['signal'] = signum
        proc = holder['proc']
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_signal)

    out_path, err_path = os.path.join(state_dir, 'job.out'), os.path.join(state_dir, 'job.err')
    status = 'exited'
    with open(out_path, 'wb') as out, open(err_path, 'wb') as err:
        try:
            proc = subprocess.Popen(job, cwd=attempt_dir, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                    env=job_env, start_new_session=True)
        except OSError as e:
            done.update(status='launch-failed', detail=f'the job could not start: {type(e).__name__}')
            finish(state_dir, done, t0)
            return EXIT_ERROR
        holder['proc'] = proc
        write_atomic(os.path.join(state_dir, 'started.json'),
                     json.dumps({'utc': utc(), 'job_pid': proc.pid}).encode('ascii'))
        try:
            code = proc.wait(timeout=max(1.0, args.max_seconds - (time.monotonic() - t0)))
        except subprocess.TimeoutExpired:
            status = 'timeout'
            code = stop_session(proc)
        if holder['signal'] is not None and status == 'exited':
            status = 'stopped'
            code = proc.poll() if proc.poll() is not None else stop_session(proc)

    out_dir = os.path.join(attempt_dir, 'out')
    try:
        files, refused = list_tree(out_dir) if os.path.isdir(out_dir) else ([], [])
        listed = []
        for rel in files:
            sha, size = hash_file(os.path.join(out_dir, rel))
            listed.append({'path': rel, 'sha256': sha, 'size': size})
        manifest = (json.dumps({'schema': 'u87-outputs/1', 'files': listed, 'refused': refused}, sort_keys=True,
                               indent=1) + '\n').encode('utf-8')
        write_atomic(os.path.join(state_dir, 'outputs-manifest.json'), manifest)
        job_out_sha, job_out_size = hash_file(out_path)
        job_err_sha, job_err_size = hash_file(err_path)
    except (Refused, OSError) as e:
        done.update(status='wrapper-error', exit_code=code, signal=holder['signal'],
                    detail=f'the outputs could not be hashed: {e}'[:500])
        finish(state_dir, done, t0)
        return EXIT_ERROR
    done.update(status=status, exit_code=code, signal=holder['signal'],
                outputs_manifest_sha256=hashlib.sha256(manifest).hexdigest(), outputs=len(listed),
                refused_outputs=refused[:50], job_out_sha256=job_out_sha, job_out_size=job_out_size,
                job_err_sha256=job_err_sha, job_err_size=job_err_size)
    finish(state_dir, done, t0)
    return EXIT_RAN


if __name__ == '__main__':
    sys.exit(main())
