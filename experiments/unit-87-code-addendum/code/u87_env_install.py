#!/usr/bin/env python3
"""Unit 87's environment: a published image pinned by digest, and the locked libraries installed once on the network
volume and checked by every job before it starts (u87-env-install 1.0).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written on 23 December 2026 (decision E1505)
to the registered text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...):
  line 184  "both calculations judge ladder answers with the same interpreter in the same environment image, which the
            code addendum pins"
  line 188  "The Unicode Character Database is the version of the pinned Python interpreter in the code addendum's
            environment."
  line 192  the optimiser's state "held in 8 bits by a library and version fixed in the code addendum"
  line 210  "the training, evaluation and analysis software is frozen by hash in the code addendum, with the version of
            every library it loads"

The environment is two things, each pinned by the code addendum:
  the image      a published one, never one of ours: u87_image_lock.json's "environment_image", the official Python
                 image by its digest. Every pod is created from that reference.
  the libraries  requirements.lock: public wheels, each by its exact address and SHA-256.

install (once a volume, by the run's first pod; no job but the install installs the study's libraries). Into a new
folder on the volume that nothing else reads: pip installs the lock from the locked addresses with --require-hashes
--no-deps --only-binary=:all:, so that a wheel whose bytes are not the lock's is refused; every module is compiled once;
u87_image_check.py reads the folder (the interpreter, the Unicode version, every distribution at its locked version and
no other, the three libraries imported); every file is written through to the volume, and only then are its size and
its time of last change read back from there and its bytes hashed; each file its wheel names by hash is compared with
the wheel's; the receipt is written; and only then does the folder take its name, by one rename. The name is versioned:
<root>/<the lock's SHA-256, 16 characters>-<the image's digest, 16 characters>. Two pods installing at once do no harm:
each writes a folder of its own, the first rename takes the name, and the other finds a complete folder there, reads
every byte of it against its receipt and uses it. A folder already standing is read the same way; one that does not pass
is left as it is, for a person to read, and the environment is made again beside it under the same name with -2 (then
-3) at its end, so that a damaged file on the volume never leaves the run unable to go on.

The receipt is ENVIRONMENT.json beside the installed files (site/): the image and its digest, the interpreter's version
and Unicode version, the lock's SHA-256, every distribution's version, the time each part took, and every installed
file by path, size, SHA-256 and time of last change in whole seconds. Its own SHA-256 is the environment's one digest,
which the run's journal records.

check (every job, by the wrapper, before the job starts). The receipt must be the one the run's journal names, by its
SHA-256; its image digest and lock must be the ones this pod was given; its interpreter must be the one running; every
file it lists must stand at its size and with its time of last change, and nothing else beside them; with --every-byte
(the pods that test, draw, judge, count and analyse) every file is hashed as well; and the job variables below must read
back as fixed. The times are what shows a pod that trains or reads a file written since the install, whose size may be
the same (line 210); they are compared in whole seconds, to within one second: a volume may keep its times to the
second, rounding down or up, so a difference of one second is let through, and a change made within a second of the
install would not be seen (E1562). A job on a pod whose
check does not pass never starts. Then, and only then, --activate puts the folder on the path of every Python process of
the container, -I ones included. The pods that judge ladder answers, count and analyse need no library: they pass the
same check without --activate, so their interpreter is the published image's and nothing else is on its path.

The job variables (JOB_ENV). The Dockerfile's image carried these in its settings; a published image does not, and
u87_train asks torch for deterministic algorithms with warn_only, so their loss would pass without an error. The runner
therefore sets them twice, in the pod's own settings when it creates the pod and in the command that starts the job;
the check reads them back; and u87_train and u87_read read them back again before they import torch, refuse to train
or decode where one is absent or differs, and write them into their manifests. NVIDIA_VISIBLE_DEVICES and
NVIDIA_DRIVER_CAPABILITIES, which the Dockerfile also names, are left out: they speak to whatever makes the container,
which on a pod is the provider, and a value set here could override the provider's own. The probe (start_up) shows that
a card is visible without them, and refuses where torch sees none.

  python3 -I u87_env_install.py install --lock requirements.lock --lock-sha256 H --image-lock u87_image_lock.json
      --image-lock-sha256 H --image REFERENCE@sha256:... --root FOLDER
  python3 -I u87_env_install.py check --folder F --receipt-sha256 H --image REFERENCE@sha256:... --lock-sha256 H
      [--every-byte] [--activate]

Each prints one JSON object on its last line of standard output. Exit 0 done; 4 refused (the environment is not the one
named: never tried again unchanged); 1 any other failure (a download cut short, a full disk). No key is read, printed
or given to pip, whose environment holds none of the pod's variables. Standard library only; Python 3.9 or later.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import datetime as dt
import hashlib
import importlib
import json
import os
import re
import shutil
import site
import stat
import subprocess
import sys
import time
import unicodedata
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = 'u87-env-install 1.0'
RECEIPT_SCHEMA = 'u87-environment/1'
RECEIPT_NAME = 'ENVIRONMENT.json'
SITE = 'site'
PTH_NAME = 'u87-environment.pth'
WHEEL_ADDRESS = 'https://files.pythonhosted.org/'       # requirements.lock's addresses, and no other
IMAGE = re.compile(r'^[a-z0-9][a-z0-9._/:-]{0,200}@(sha256:[0-9a-f]{64})$')
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 4
THREADS = 8                                              # a network volume answers many small reads at once
CHUNK = 4 * 1024 * 1024
# Each part's own time, all inside the install job's (u87_orchestrate.Config.environment_seconds).
PIP_SECONDS, COMPILE_SECONDS, CHECK_SECONDS = 2700, 900, 900
ABANDONED_SECONDS = 4 * 3600                             # longer than an install's pod can live, margins and all
SETS = 5                                                 # the most folders of one environment, all but the last damaged
# The variables every job process holds, as the Dockerfile's ENV names them (a test compares the two).
# CUBLAS_WORKSPACE_CONFIG lets the card's matrix products repeat, torch's own condition for them under
# use_deterministic_algorithms; the three HF ones keep every library off the network; PYTHONDONTWRITEBYTECODE writes no
# compiled file into the shared folder; PYTHONUNBUFFERED holds back no log line; the two PIP ones are the build's; LANG
# is the image's own.
JOB_ENV: Tuple[Tuple[str, str], ...] = (
    ('CUBLAS_WORKSPACE_CONFIG', ':4096:8'),
    ('HF_HUB_DISABLE_TELEMETRY', '1'),
    ('HF_HUB_OFFLINE', '1'),
    ('LANG', 'C.UTF-8'),
    ('PIP_DISABLE_PIP_VERSION_CHECK', '1'),
    ('PIP_NO_CACHE_DIR', '1'),
    ('PYTHONDONTWRITEBYTECODE', '1'),
    ('PYTHONUNBUFFERED', '1'),
    ('TRANSFORMERS_OFFLINE', '1'),
)
# What a training or reading job imports before its own work begins, for the start-up measurement.
JOB_IMPORTS = ('torch', 'transformers', 'transformers.models.llama.modeling_llama',
               'transformers.models.gemma3.modeling_gemma3', 'bitsandbytes', 'tokenizers')
# What pip and the image check are given of this process's environment: what a program needs, and no key.
PLAIN_ENV = ('PATH', 'HOME', 'TMPDIR', 'LANG', 'LD_LIBRARY_PATH')


class EnvRefused(Exception):
    """The environment is not the one named by its hashes: deterministic, never tried again unchanged."""


class EnvFailed(Exception):
    """The environment could not be made or read now (the network, the disk, a time limit): a later try may pass."""


# ================================================================================================= the job variables

def required_variables(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The job variables as this process holds them; EnvRefused where one is absent or differs. u87_train and u87_read
    call it before they import torch: the card's matrix products repeat only where the first is set before the card is
    first used."""
    env = os.environ if environ is None else environ
    wrong = ['%s is %s, not %r' % (name, repr(env[name]) if name in env else 'not set', want)
             for name, want in JOB_ENV if env.get(name) != want]
    if wrong:
        raise EnvRefused('the job\'s variables are not the ones the code addendum fixes: ' + '; '.join(wrong))
    return dict(JOB_ENV)


def environment_record(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What a job writes into its manifest of the environment it ran in: its variables, read back, with the image and
    the receipt's SHA-256 as the wrapper passed them (U87_IMAGE, U87_ENVIRONMENT_SHA256), None outside a pod."""
    env = os.environ if environ is None else environ
    return {'variables': required_variables(env), 'image': env.get('U87_IMAGE'),
            'receipt_sha256': env.get('U87_ENVIRONMENT_SHA256')}


# =================================================================================================== reading, hashing

def image_digest(reference: Any) -> str:
    """The digest an image is named by; EnvRefused where it is named by a tag alone."""
    m = IMAGE.match(reference) if isinstance(reference, str) else None
    if not m:
        raise EnvRefused('the image is not named by its digest (name@sha256:...)')
    return m.group(1)


def read_at(path: str, sha256: str, what: str) -> bytes:
    """A small file read only at the SHA-256 given; one that is not there is refused. A volume that cannot be read now
    (any other OSError) is let through: a failed attempt, never a refusal."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except (FileNotFoundError, NotADirectoryError):
        raise EnvRefused('%s is not there' % what) from None
    if hashlib.sha256(data).hexdigest() != sha256:
        raise EnvRefused('%s is not the file named by its SHA-256' % what)
    return data


def hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''):
            h.update(chunk)
    return h.hexdigest()


def list_files(root: str) -> Dict[str, Tuple[int, int]]:
    """Every file under root by its path relative to it, with its size and its time of last change in whole seconds.
    Folders are read several at a time, since on a network volume each is a question of its own. Anything but a plain
    file or a folder is refused: a wheel holds neither links nor devices."""
    found: Dict[str, Tuple[int, int]] = {}

    def one(rel: str) -> Tuple[List[str], List[Tuple[str, Tuple[int, int]]]]:
        folders, files = [], []
        with os.scandir(os.path.join(root, rel)) as it:
            for entry in it:
                name = rel + '/' + entry.name if rel else entry.name
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    folders.append(name)
                elif stat.S_ISREG(info.st_mode):
                    files.append((name, (info.st_size, info.st_mtime_ns // 10 ** 9)))
                else:
                    raise EnvRefused('%s in the installed folder is neither a plain file nor a folder' % name)
        return folders, files
    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as pool:
        waiting = [pool.submit(one, '')]
        while waiting:
            folders, files = waiting.pop().result()
            found.update(files)
            waiting.extend(pool.submit(one, f) for f in folders)
    return found


def sync_files(root: str, names: Sequence[str]) -> None:
    """Every file written through to the volume before the receipt names it, several at a time: a pod that ends can take
    with it what was only closed. Each file's own fsync says where the volume refuses a write (an OSError: a failed
    attempt); the one sync after them is for the folders' entries, for which a network volume may offer no call."""
    def one(name: str) -> None:
        fd = os.open(os.path.join(root, *name.split('/')), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as pool:
        list(pool.map(one, names))
    os.sync()


def hash_files(root: str, names: Sequence[str]) -> Dict[str, str]:
    """Each file's SHA-256, read several at a time."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as pool:
        return dict(zip(names, pool.map(lambda n: hash_file(os.path.join(root, *n.split('/'))), names)))


def interpreter() -> Dict[str, str]:
    """The interpreter running this, as lines 184 and 188 need it named."""
    return {'version': '%d.%d.%d' % sys.version_info[:3], 'unicode version': unicodedata.unidata_version,
            'implementation': sys.implementation.name, 'platform': sys.platform}


# ============================================================================================================ the lock

def parse_lock(text: str) -> List[Dict[str, str]]:
    """requirements.lock's rows, NAME @ ADDRESS --hash=sha256:HEX; EnvRefused at any other line, or at an address that
    is not the package index's own file store."""
    row = re.compile(r'^([A-Za-z0-9][A-Za-z0-9._-]*) @ (' + re.escape(WHEEL_ADDRESS)
                     + r'[^\s#]+\.whl) --hash=sha256:([0-9a-f]{64})$')
    out: List[Dict[str, str]] = []
    for i, line in enumerate(text.split('\n'), 1):
        if not line.strip() or line.startswith('#'):
            continue
        m = row.match(line)
        if not m:
            raise EnvRefused('line %d of the lock is not NAME @ ADDRESS --hash=sha256:HEX' % i)
        out.append({'name': m.group(1), 'url': m.group(2), 'sha256': m.group(3)})
    if not out:
        raise EnvRefused('the lock names no distribution')
    return out


def read_locks(lock: str, lock_sha256: str, image_lock: str, image_lock_sha256: str, image: str) -> int:
    """requirements.lock and u87_image_lock.json, each at its SHA-256, agreeing with each other, with the image the
    pod was created from and with the interpreter running this: EnvRefused at the first difference, before anything is
    downloaded. Returns how many distributions the lock names."""
    rows = parse_lock(read_at(lock, lock_sha256, 'the lock').decode('utf-8'))
    doc = json.loads(read_at(image_lock, image_lock_sha256, 'the image lock').decode('utf-8'))
    if doc['requirements_lock']['sha256'] != lock_sha256:
        raise EnvRefused('the image lock names another requirements.lock')
    if rows != [{k: p[k] for k in ('name', 'url', 'sha256')} for p in doc['packages']]:
        raise EnvRefused('the lock and the image lock do not name the same distributions')
    if image_digest(image) != image_digest(doc['environment_image']['reference']):
        raise EnvRefused('this pod\'s image is not the published image the code addendum pins')
    here, want = interpreter(), doc['python']
    if here['version'] != want['version'] or here['unicode version'] != want['unicode_version']:
        raise EnvRefused('the interpreter is Python %s with Unicode %s, and the image\'s is Python %s with Unicode %s'
                         % (here['version'], here['unicode version'], want['version'], want['unicode_version']))
    return len(rows)


# ========================================================================================================= the install

def plain_environment() -> Dict[str, str]:
    """None of this pod's variables reaches pip or the image check: not the pod's key, and no token a job was given."""
    return {k: os.environ[k] for k in PLAIN_ENV if k in os.environ}


def run_pip(lock: str, target: str) -> None:
    """The one pip command of the study: u87_image_lock.json's own (the Dockerfile's) with --target. --no-index and
    exact addresses: nothing is resolved. --require-hashes: pip refuses a wheel whose bytes are not the lock's.
    --isolated: no configuration file or variable changes it. EnvRefused where a wheel is not the lock's, EnvFailed at
    any other failure, each with pip's own last words."""
    argv = [sys.executable, '-I', '-m', 'pip', '--isolated', '--no-input', '--disable-pip-version-check', 'install',
            '--no-index', '--no-deps', '--require-hashes', '--only-binary=:all:', '--no-compile', '--no-cache-dir',
            '--retries', '10', '--timeout', '60', '--progress-bar', 'off', '--target', target, '-r', lock]
    try:
        r = subprocess.run(argv, env=plain_environment(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=PIP_SECONDS)
    except subprocess.TimeoutExpired:
        raise EnvFailed('pip did not finish within %d seconds' % PIP_SECONDS) from None
    if r.returncode != 0:
        words = ' '.join(r.stdout.decode('utf-8', 'replace').split())
        if 'DO NOT MATCH THE HASHES' in words:
            raise EnvRefused('pip refused a wheel that is not the lock\'s: %s' % words[-700:])
        raise EnvFailed('pip ended with exit status %d: %s' % (r.returncode, words[-700:]))


def compile_once(target: str) -> None:
    """Every module compiled here, so that no job compiles it again: a job's processes write no compiled file. The
    compiled files are taken as they stand, never compared with a source file's time (unchecked-hash), since the receipt
    names them by hash. A file no Python 3.12 can compile is left; a job that imported it would fail either way."""
    argv = [sys.executable, '-I', '-m', 'compileall', '-qq', '-j', str(THREADS), '--invalidation-mode',
            'unchecked-hash', target]
    try:
        subprocess.run(argv, env=plain_environment(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=COMPILE_SECONDS)
    except subprocess.TimeoutExpired:
        raise EnvFailed('the modules were not compiled within %d seconds' % COMPILE_SECONDS) from None


def image_check(image_lock: str, image_lock_sha256: str, target: str) -> Dict[str, Any]:
    """u87_image_check.py on the installed folder, in a process of its own holding the job variables."""
    argv = [sys.executable, '-I', '-B', os.path.join(HERE, 'u87_image_check.py'), '--lock', image_lock,
            '--lock-sha256', image_lock_sha256, '--site', target]
    try:
        r = subprocess.run(argv, env=dict(plain_environment(), **dict(JOB_ENV)), stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=CHECK_SECONDS)
        result = json.loads(r.stdout.decode('utf-8', 'replace').strip().split('\n')[-1])
    except (subprocess.TimeoutExpired, ValueError) as e:
        raise EnvFailed('the image check gave no result (%s)' % type(e).__name__) from None
    if result.get('verdict') != 'PASS':
        raise EnvRefused('the image check does not pass: %s'
                         % ('; '.join(result.get('problems') or []) or result.get('error') or 'no reason')[:900])
    return result


def compare_with_wheels(root: str, hashes: Mapping[str, str]) -> int:
    """Every installed file that a wheel's RECORD names by SHA-256, compared with the file as it stands on the volume;
    pip read each wheel at the lock's SHA-256, so this ties the folder's bytes to the lock. A file that two wheels name
    is one of the two's, whichever pip left. Returns how many were compared. A row outside the folder (a command file)
    or without a hash has nothing to compare here; the receipt names every file either way."""
    named: Dict[str, List[str]] = {}
    for rel in sorted(n for n in hashes if n.endswith('.dist-info/RECORD') and n.count('/') == 1):
        with open(os.path.join(root, *rel.split('/')), 'r', encoding='utf-8', newline='') as f:
            for row in csv.reader(f):
                if len(row) != 3 or not row[1].startswith('sha256=') or row[0].startswith(('/', '..')):
                    continue
                text = row[1][len('sha256='):]
                named.setdefault(row[0], []).append(base64.urlsafe_b64decode(text + '=' * (-len(text) % 4)).hex())
    if not named:
        raise EnvRefused('the installed folder holds no distribution')
    for path, wheels in sorted(named.items()):
        if hashes.get(path) not in wheels:
            raise EnvRefused('%s is not the file a wheel\'s RECORD names' % path)
    return len(named)


def remove_unfinished(root: str, name: str, say: Callable[[str], None], older_than: float = 0) -> None:
    """The unfinished folders earlier attempts left: exactly <name>.unfinished-<16 hexadecimal characters>, each a
    folder and never a link, begun at least older_than seconds ago."""
    form = re.compile(re.escape(name) + r'\.unfinished-[0-9a-f]{16}')
    for entry in sorted(os.listdir(root)):
        path = os.path.join(root, entry)
        info = os.lstat(path)
        if form.fullmatch(entry) and stat.S_ISDIR(info.st_mode) and time.time() - info.st_mtime >= older_than:
            say('an unfinished folder of an earlier attempt is removed: %s' % entry)
            shutil.rmtree(path)


def install(lock: str, lock_sha256: str, image_lock: str, image_lock_sha256: str, image: str, root: str,
            attempt: int = 1, say: Callable[[str], None] = lambda text: None) -> Dict[str, Any]:
    """The environment, made once (the module's words say how). Returns what the run's journal records of it (summary);
    "made" is False where a complete folder already stood and was read back, every byte; one that stood and did not pass
    is left, and another made beside it. attempt counts this one with every earlier attempt the run's journal holds,
    under this job's name or another's: the runner confirms that each earlier attempt's pod has ended before the next
    begins, so what an earlier attempt left unfinished is written by nobody, and a later one removes it; the journal's
    first attempt removes only what no living pod can still be writing (ABANDONED_SECONDS)."""
    t0 = time.monotonic()
    number = read_locks(lock, lock_sha256, image_lock, image_lock_sha256, image)
    name = '%s-%s' % (lock_sha256[:16], image_digest(image)[len('sha256:'):][:16])
    os.makedirs(root, exist_ok=True)
    for n in range(1, SETS + 1):
        final = os.path.join(root, name if n == 1 else '%s-%d' % (name, n))
        if not os.path.lexists(final):
            break
        say('%s stands already: every byte is read against its receipt' % os.path.basename(final))
        try:
            return standing(final, image, lock_sha256)
        except EnvRefused as e:
            say('it does not pass, so it is left as it is and the environment is made again beside it: %s' % e)
    else:
        raise EnvRefused('%d folders of this environment stand and none passes; a person looks' % SETS)
    remove_unfinished(root, name, say, 0 if attempt > 1 else ABANDONED_SECONDS)
    mine = os.path.join(root, '%s.unfinished-%s' % (name, os.urandom(8).hex()))
    target = os.path.join(mine, SITE)
    os.makedirs(target)
    seconds: Dict[str, float] = {}

    def timed(part: str, work: Callable[[], Any]) -> Any:
        say(part)
        t = time.monotonic()
        got = work()
        seconds[part] = round(time.monotonic() - t, 1)
        return got
    try:
        timed('pip installs %d distributions' % number, lambda: run_pip(os.path.abspath(lock), target))
        timed('every module compiled', lambda: compile_once(target))
        checked = timed('the image check', lambda: image_check(image_lock, image_lock_sha256, target))
        timed('every file written through', lambda: sync_files(target, sorted(list_files(target))))
        listed = list_files(target)                    # the times first, then the bytes: a write after either is seen
        hashes = timed('every file read back', lambda: hash_files(target, sorted(listed)))
        compared = compare_with_wheels(target, hashes)
        seconds['in all'] = round(time.monotonic() - t0, 1)
        receipt = {
            'schema': RECEIPT_SCHEMA, 'version': VERSION, 'image': image, 'image digest': image_digest(image),
            'lock sha256': lock_sha256, 'image lock sha256': image_lock_sha256, 'interpreter': interpreter(),
            'distributions': checked['versions'], 'libraries': checked['libraries'],
            'made utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'seconds': seconds,
            'files compared with their wheels': compared, 'file count': len(listed),
            'bytes': sum(size for size, _time in listed.values()),
            'files': {n: [listed[n][0], hashes[n], listed[n][1]] for n in sorted(listed)}}
        data = (json.dumps(receipt, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\n').encode('ascii')
        with open(os.path.join(mine, RECEIPT_NAME), 'xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.rename(mine, final)
        except OSError:
            if not os.path.isdir(final):
                raise
            say('another pod finished first: its folder is read back and used')
            return standing(final, image, lock_sha256)
        return summary(final, hashlib.sha256(data).hexdigest(), receipt, made=True)
    finally:
        if os.path.isdir(mine):                        # not renamed: this attempt's own folder, never another's
            shutil.rmtree(mine, ignore_errors=True)


def summary(folder: str, receipt_sha256: str, receipt: Mapping[str, Any], made: bool) -> Dict[str, Any]:
    out = {k: receipt[k] for k in ('image', 'lock sha256', 'interpreter', 'distributions', 'file count', 'bytes',
                                   'seconds', 'made utc')}
    return dict(out, folder=folder, made=made, **{'receipt sha256': receipt_sha256})


def standing(folder: str, image: str, lock_sha256: str) -> Dict[str, Any]:
    """A folder that already stands under the environment's name: read whole against its own receipt, then used. A
    volume that cannot be read now (an OSError other than a file that is not there) is let through, a failed attempt."""
    try:
        with open(os.path.join(folder, RECEIPT_NAME), 'rb') as f:
            data = f.read()
    except (FileNotFoundError, NotADirectoryError):
        raise EnvRefused('%s stands without its receipt' % folder) from None
    sha = hashlib.sha256(data).hexdigest()
    try:
        check(folder, sha, image, lock_sha256, every_byte=True)
        return summary(folder, sha, json.loads(data.decode('ascii')), made=False)
    except (ValueError, KeyError, TypeError):
        raise EnvRefused('the receipt of %s is not in its form' % folder) from None


# =========================================================================================================== the check

def check(folder: str, receipt_sha256: str, image: str, lock_sha256: str, every_byte: bool = False) -> Dict[str, Any]:
    """The environment a job is about to use, against its receipt (the module's words say what is compared). Returns
    the check's own record; EnvRefused at the first difference."""
    t0 = time.monotonic()
    doc = json.loads(read_at(os.path.join(folder, RECEIPT_NAME), receipt_sha256,
                             'the environment\'s receipt').decode('ascii'))
    if doc['image digest'] != image_digest(image):
        raise EnvRefused('the environment was made in the image %s, and this pod\'s is %s'
                         % (doc['image digest'], image_digest(image)))
    if doc['lock sha256'] != lock_sha256:
        raise EnvRefused('the environment was made from another lock')
    if doc['interpreter'] != interpreter():
        raise EnvRefused('the environment was made by another interpreter: %s, and this is %s'
                         % (json.dumps(doc['interpreter'], sort_keys=True), json.dumps(interpreter(), sort_keys=True)))
    root = os.path.join(folder, SITE)
    want = {n: (size, changed) for n, (size, _sha, changed) in doc['files'].items()}
    got = list_files(root)
    absent, extra, both = sorted(set(want) - set(got)), sorted(set(got) - set(want)), sorted(set(want) & set(got))
    sized = [n for n in both if want[n][0] != got[n][0]]
    # to within one second: a volume may keep a time to the second, rounding it down or up
    later = [n for n in both if want[n][0] == got[n][0] and abs(want[n][1] - got[n][1]) > 1]
    if absent or extra or sized or later:
        raise EnvRefused('the installed files are not the receipt\'s: %d absent, %d not listed, %d of another size, %d '
                         'written since the install (%s)' % (len(absent), len(extra), len(sized), len(later),
                                                             ', '.join((absent + extra + sized + later)[:3])))
    if every_byte:
        hashes = hash_files(root, sorted(want))
        bad = sorted(n for n, v in doc['files'].items() if hashes[n] != v[1])
        if bad:
            raise EnvRefused('%d installed files are not the bytes the receipt names (%s)' % (len(bad),
                                                                                              ', '.join(bad[:3])))
    return {'verdict': 'PASS', 'folder': folder, 'receipt sha256': receipt_sha256, 'image': image,
            'lock sha256': lock_sha256, 'interpreter': doc['interpreter'], 'files': len(want),
            'read': 'every byte' if every_byte else 'every name, size and time',
            'seconds': round(time.monotonic() - t0, 2)}


def activate(folder: str) -> str:
    """The folder on the path of every Python process this container starts from now on. One line in the interpreter's
    own site-packages, which -I reads as well (PYTHONPATH it does not); site.addsitedir treats the folder as pip would
    have left it in site-packages. The container's own disk only, gone with the pod; nothing on the volume changes."""
    path = os.path.join(site.getsitepackages()[0], PTH_NAME)
    line = 'import site; site.addsitedir(%r)\n' % os.path.join(folder, SITE)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(line)
    return path


def start_up() -> Dict[str, Any]:
    """What a job loads before its own work begins, timed in this process (u87_stage_job start-up, for the probe): each
    import in turn, then the card's first use; "card" is None where torch sees none."""
    seconds: Dict[str, float] = {}
    t0 = time.monotonic()
    for name in JOB_IMPORTS:
        t = time.monotonic()
        importlib.import_module(name)
        seconds[name] = round(time.monotonic() - t, 2)
    torch = sys.modules['torch']
    out: Dict[str, Any] = {'imports': seconds, 'card': None}
    if torch.cuda.is_available():
        t = time.monotonic()
        torch.ones(16, device='cuda').sum().item()
        out['card'], out['first use of the card'] = torch.cuda.get_device_name(0), round(time.monotonic() - t, 2)
    out['seconds'] = round(time.monotonic() - t0, 2)
    return out


# ============================================================================================================= command

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog='u87_env_install.py',
                                 description='Unit 87: the locked libraries installed once, and checked by every job')
    sub = ap.add_subparsers(dest='cmd', required=True)
    i, c = sub.add_parser('install'), sub.add_parser('check')
    for name in ('--lock', '--lock-sha256', '--image-lock', '--image-lock-sha256', '--image', '--root'):
        i.add_argument(name, required=True)
    for name in ('--folder', '--receipt-sha256', '--image', '--lock-sha256'):
        c.add_argument(name, required=True)
    for name in ('--every-byte', '--activate'):
        c.add_argument(name, action='store_true')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'install':
            result = install(a.lock, a.lock_sha256, a.image_lock, a.image_lock_sha256, a.image, a.root,
                             say=lambda text: print(text, flush=True))
        else:
            variables = required_variables()
            result = dict(check(a.folder, a.receipt_sha256, a.image, a.lock_sha256, a.every_byte), variables=variables)
            if a.activate:
                result['activated by'] = activate(a.folder)
    except EnvRefused as e:
        print(json.dumps({'verdict': 'REFUSED', 'detail': str(e)[:1500]}, sort_keys=True))
        return EXIT_REFUSED
    except (EnvFailed, OSError, KeyError, TypeError, ValueError) as e:
        print(json.dumps({'verdict': 'FAILED', 'detail': ('%s: %s' % (type(e).__name__, e))[:1500]}, sort_keys=True))
        return EXIT_ERROR
    print(json.dumps(result, sort_keys=True))
    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
