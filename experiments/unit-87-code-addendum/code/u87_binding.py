#!/usr/bin/env python3
"""Unit 87's engine binding: what the one command, run, is built from in the author's Eden-Lab folder (u87-binding
1.0).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written by pass u87-pass-p (T2-research, 17 December 2026) to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", BUILD-PLAN.md sections 5 and 7 (row P) and
decisions E1353 and E1359. Standard library only; Python 3.9 or later.

The Eden Lab engine gives the run sheet's step, which runs, in the unit's folder, in a shell where the engine has put
each key into the environment from the author's keychain by its label (line 250):

  python3 -I deposit/code/u87_orchestrate.py run --binding deposit/code/u87_binding.py --binding-sha256 <its hash> \\
      --config kit/u87-run-config.json --config-sha256 <its hash>

u87_orchestrate.main checks this file by its SHA-256 and calls bind(rest), which builds:

  the Config      from the run config (read only at its SHA-256): the unit's folder, the component, the image pinned
                  by digest, the network volume, the storage's size and months, and Config.code_inputs from
                  u87_orchestrate.POD_CODE_FILES, every file a pod's job loads (E1359 (5));
  the journal     <unit>/workspace/run-journal.jsonl, the run's whole state (resume, E1327 q16);
  the meter       u87_orchestrate.OrchMeter on that journal (line 254), with RunPod under the GBP cap;
  the runner      u87_runner.RemoteRunner on u87_runpod.RunPodProvider, its key from RUNPOD_API_KEY;
  the services    EngineServices, StudyServices with the four sealed files by path and registered SHA-256 and the
                  author's acts read from files he writes himself in <unit>/workspace/author/ (below);
  the depositor   u87_deposit.Depositor, with a direct uploader to the component where OSF_TOKEN is set (E1353 (3)),
                  else the packet waits for the approval-row route (SD-036).

The author's acts (line 250: "It stops only for the author's own acts"), each a file he writes in a terminal logged
into no AI, read by this binding; the run exits waiting (exit 10) until it stands, and the engine starts it again:

  REGISTRY-CONFIRMATION.txt  one line: yes and the SHA-256 the run printed in REGISTRY-SHOWN.json (line 279), or no;
  ATTESTATION.txt            one line: yes and the attestation report's SHA-256 the run printed (line 252), or no;
  PREFLIGHT.json             his pre-flight's readings (line 280), written by the bench tool
                             kit/tools/u87_preflight_record.py from what he read on the day.

What it never does: print, log or write a key or a token; read a key except by the environment variable the engine
fills; read a sealed file except at its registered SHA-256 (u87_draw, u87_record); call any address but those the
frozen modules call (RunPod, Hugging Face from the pod, Anthropic in the development phase, OSF and the explorers
without a key, the day's reference rate) and OSF's upload interface with the author's own token.

The sealed edit applier (u87-binding 1.1, pass u87-pass-s, decision E1364 (1)). The public code archive leaves out
u87_edit_apply.py and its tests, u87_edit_apply_tests.py, which T4-research wrote from the sealed maker's rule and
which stay sealed until after the run (E1363 (2)); the run's instrument checks load the applier from the code folder
(sealed_paths; u87_orchestrate.StudyServices.instrument_checks). So before anything of step 4 runs (the code's own
tests, line 278), bind() places the two files in the unit's code folder from the author's sealed materials for Unit 87,
each named by its path in the run config ("sealed": "edit apply" and "edit apply tests"), and refuses unless each is
at the SHA-256 T4-research wrote (SEALED_CODE): place_sealed_code. A file already in place at its SHA-256 stands, since
the engine starts step 4.1 again after every wait; one at any other SHA-256 is refused and never replaced.

The edit applier's own tests (u87-binding 1.2, pass u87-pass-s2, decision E1365 (1)). Straight after the copy, and so
before anything of step 4.1 is built, bind() runs the placed tests on the author's machine, where the run and the
applier run (u87_orchestrate.StudyServices.instrument_checks loads it from the code folder), as their own docstring
says they are run: python3 -m unittest u87_edit_apply_tests from the code folder, as a separate process
(run_sealed_tests). The process is given no key (an environment with none of the engine's variables) and writes no
compiled files into the code folder; its output is captured and never printed, written or journalled, since it may
carry sealed text. Only three counts are kept: tests run, passed and failed, read from unittest's own closing lines.
The run continues only where unittest's verdict is OK, at least one test ran, none failed and at least one passed;
otherwise BindingRefused names the counts and nothing else, and nothing of the run is built.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import u87_deposit as DEP                                  # noqa: E402
import u87_orchestrate as O                                # noqa: E402
from u87_journal import Journal, utc_stamp                 # noqa: E402

BINDING_VERSION = 'u87-binding 1.2'
CONFIG_SCHEMA = 'u87-run-config/1'
PREFLIGHT_SCHEMA = 'u87-preflight/1'
HEX64 = re.compile(r'^[0-9a-f]{64}$')
DECIMAL = re.compile(r'^[0-9]+(\.[0-9]+)?$')
AUTHOR_DIR = os.path.join('workspace', 'author')
PREFLIGHT_MAX_AGE_HOURS = 6                                 # the bench's own clock for a read-back (Eden-Lab 1.2)
SEALED_KEYS = ('bank', 'value', 'maker', 'edits')
# E1364 (1): the run config's key under "sealed", the file's name in the code folder, and the SHA-256 T4-research wrote
# (the deposit manifest lists both by these SHA-256s only; DEPOSIT-MANIFEST.json, sealed).
SEALED_CODE = (
    ('edit apply', 'u87_edit_apply.py', 'bf692366e4e6049fe07814574f648071217b0f70b41aa6af03c61240d8175dd5'),
    ('edit apply tests', 'u87_edit_apply_tests.py', '4babea0d1b3f573361e07c5713eb2e563674695b0d81200ef41cab4f5d739120'),
)
OSF_UPLOAD = 'https://files.osf.io/v1/resources/%s/providers/osfstorage/?kind=file&name=%s'
# E1365 (1): the sealed tests' module name, as their docstring runs them, and the time they are given.
SEALED_TESTS_MODULE = 'u87_edit_apply_tests'
SEALED_TESTS_SECONDS = 1800
# unittest's closing lines (TextTestRunner): "Ran N test(s) in T s", a blank line, then "OK" or "FAILED", each with
# its counts in brackets; read only at the very end of the captured error stream, so nothing a test prints earlier
# can stand for them.
UNITTEST_END = re.compile(r'(?:^|\n)Ran (\d+) tests? in [0-9.]+s\n\n(OK|FAILED)(?: \(([a-z =0-9,]*)\))?\n*\Z')
# The environment the sealed tests run in: none of the engine's variables (no key), only what Python needs.
SEALED_TESTS_ENV = ('PATH', 'HOME', 'TMPDIR', 'LANG', 'LC_ALL', 'LC_CTYPE', 'SYSTEMROOT')


class BindingRefused(Exception):
    """The run config or an author's file is not in its form; nothing runs."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _todo(value: Any) -> bool:
    return isinstance(value, str) and value.strip().upper().startswith('TODO')


def load_config(path: str, sha256: str) -> Dict[str, Any]:
    """The run config, read only at its SHA-256, refused while any value is still a TODO marker."""
    if sha256_file(path) != sha256:
        raise BindingRefused('the run config is not the one named by its SHA-256')
    with open(path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        raise BindingRefused('the run config is not in the form %s' % CONFIG_SCHEMA)
    left = []

    def walk(v: Any, where: str) -> None:
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, '%s.%s' % (where, k) if where else k)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                walk(x, '%s[%d]' % (where, i))
        elif _todo(v):
            left.append(where)
    walk(cfg, '')
    if left:
        raise BindingRefused('the run config still holds TODO markers: %s' % ', '.join(sorted(left)))
    return cfg


def config_from(cfg: Mapping[str, Any], unit_dir: str, code_dir: str = HERE) -> O.Config:
    """The orchestrator's Config from the run config, with every pod file by its SHA-256 (E1359 (5))."""
    manifests, eos = {}, {}
    for f in O.FAMILIES:
        rel = 'u87_manifest_%s.json' % f
        path = os.path.join(code_dir, rel)
        manifests[f] = ('code/' + rel, sha256_file(path))
        with open(path, 'r', encoding='utf-8') as fh:
            eos[f] = int(json.load(fh)['tokeniser']['end_of_sequence']['id'])
    image = cfg['image']
    if not re.match(r'^[a-z0-9][a-z0-9._/:-]{0,200}@sha256:[0-9a-f]{64}$', image):
        raise BindingRefused('the image is named by its digest (name@sha256:...)')
    if not DECIMAL.match(str(cfg['storage gb'])):
        raise BindingRefused('the volume\'s size is a decimal number of GB')
    return O.Config(unit_dir=unit_dir, component=cfg['component'], image=image, remote_root=cfg['remote root'],
                    volume_id=cfg['volume id'], volume_mount=cfg['volume mount'], data_centre=cfg.get('data centre'),
                    code_inputs=O.pod_code_inputs(code_dir), manifests=manifests, eos=eos,
                    storage_gb=str(cfg['storage gb']), storage_months=int(cfg['storage months']),
                    in_flight=int(cfg.get('in flight', 8)))


def place_sealed_code(cfg: Mapping[str, Any], code_dir: str = HERE,
                      sealed_code: Sequence[Tuple[str, str, str]] = SEALED_CODE) -> Dict[str, str]:
    """E1364 (1), the step before step 4 (line 278: the code's own tests; line 289: one command carries steps 4 to 13):
    the sealed edit applier and its tests copied from the author's sealed materials into the unit's code folder, each
    refused unless it is at the SHA-256 T4-research wrote. The run config names each source by its path under
    "sealed" ("edit apply", "edit apply tests"); load_config refuses a TODO left there, and this refuses a key that is
    absent. A file already in the code folder at its SHA-256 stands (step 4.1 is started again after every wait); at
    any other SHA-256 it is refused, never replaced. The bytes are read once, hashed in memory and written only when
    they are the registered ones, through a partial file renamed into place, read-only. Returns {name: SHA-256}."""
    sealed = cfg.get('sealed')
    if not isinstance(sealed, Mapping):
        raise BindingRefused('the run config has no "sealed" section')
    placed: Dict[str, str] = {}
    for key, name, want in sealed_code:
        dst = os.path.join(code_dir, name)
        if os.path.lexists(dst):
            if os.path.islink(dst) or not os.path.isfile(dst) or sha256_file(dst) != want:
                raise BindingRefused('%s stands in the code folder at another SHA-256 than the registered %s...; it '
                                     'is never replaced' % (name, want[:16]))
            placed[name] = want
            continue
        src = sealed.get(key)
        if not isinstance(src, str) or not src.strip():
            raise BindingRefused('the run config names no path for %s (the "sealed" key "%s")' % (name, key))
        if os.path.islink(src) or not os.path.isfile(src):
            raise BindingRefused('the sealed %s is not a regular file at the path the run config names' % name)
        with open(src, 'rb') as f:
            data = f.read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise BindingRefused('the sealed %s is at SHA-256 %s..., not the registered %s...' % (name, got[:16],
                                                                                                  want[:16]))
        part = dst + '.partial'
        with open(part, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(part, 0o444)
        os.replace(part, dst)
        if sha256_file(dst) != want:
            raise BindingRefused('%s was not written at its registered SHA-256' % name)
        placed[name] = want
    return placed


def count_unittest(stderr_text: str) -> Optional[Dict[str, Any]]:
    """The counts in unittest's closing lines (UNITTEST_END), or None where the text does not end in them: tests run,
    failed (failures, errors and unexpected successes), skipped (skips and expected failures, which unittest counts
    as neither) and passed (run less failed and skipped), with unittest's own verdict OK or FAILED."""
    m = UNITTEST_END.search(stderr_text)
    if not m:
        return None
    run, verdict, detail = int(m.group(1)), m.group(2), m.group(3) or ''
    n: Dict[str, int] = {}
    for part in detail.split(','):
        if '=' in part:
            k, v = part.split('=', 1)
            n[k.strip()] = int(v.strip())
    failed = n.get('failures', 0) + n.get('errors', 0) + n.get('unexpected successes', 0)
    skipped = n.get('skipped', 0) + n.get('expected failures', 0)
    return {'run': run, 'passed': run - failed - skipped, 'failed': failed, 'skipped': skipped, 'verdict': verdict}


def run_sealed_tests(code_dir: str = HERE, module: str = SEALED_TESTS_MODULE,
                     seconds: int = SEALED_TESTS_SECONDS) -> Dict[str, int]:
    """E1365 (1), after the copy (place_sealed_code) and before step 4.1 builds anything (line 278: the code's own
    tests; line 289): the edit applier's own tests, run on the author's machine from the unit's code folder as their
    docstring runs them, python3 -m unittest u87_edit_apply_tests, in a separate process. -E and -s keep the
    environment's Python variables and the user's site folder out; -B writes no compiled file into the code folder;
    -I is not used, since it would keep the code folder off the path the tests import the applier from. The process
    gets an environment holding none of the engine's variables, so no key reaches it. Its output is captured and
    never printed, written or journalled (it may carry sealed text); only the counts are kept. Refused (BindingRefused,
    naming the counts only) unless unittest's verdict is OK, at least one test ran, at least one passed and none
    failed. Returns {"run", "passed", "failed"}; the caller prints that one line."""
    env = {k: os.environ[k] for k in SEALED_TESTS_ENV if k in os.environ}
    try:
        r = subprocess.run([sys.executable, '-E', '-s', '-B', '-m', 'unittest', module], cwd=code_dir, env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=seconds)
    except subprocess.TimeoutExpired:
        raise BindingRefused('the edit applier\'s own tests did not finish within %d seconds' % seconds) from None
    c = count_unittest(r.stderr.decode('utf-8', 'replace'))
    if c is None:
        raise BindingRefused('the edit applier\'s own tests ended (exit %d) without unittest\'s closing counts'
                             % r.returncode)
    counts = {k: c[k] for k in ('run', 'passed', 'failed')}
    if r.returncode != 0 or c['verdict'] != 'OK' or c['run'] < 1 or c['passed'] < 1 or c['failed']:
        raise BindingRefused('the edit applier\'s own tests did not pass: %d run, %d passed, %d failed'
                             % (counts['run'], counts['passed'], counts['failed']))
    return counts


def sealed_paths(cfg: Mapping[str, Any], code_dir: str = HERE) -> Dict[str, Any]:
    """StudyServices' paths: the four sealed files at their registered SHA-256s (u87_draw's constants and
    u87_record.OPENED_FILES), never another; the frozen modules beside this file by their SHA-256s."""
    import u87_draw as D
    import u87_record as REC
    registered = {'bank': D.BANK_SHA256, 'value': D.VALUE_SHA256, 'maker': D.MAKER_SHA256,
                  'edits': REC.OPENED_FILES['planted-edits.jsonl']}
    if REC.OPENED_FILES['trigger-items.jsonl'] != D.BANK_SHA256 or REC.OPENED_FILES['protected-value.txt'] != \
            D.VALUE_SHA256 or REC.OPENED_FILES['edits-maker.py'] != D.MAKER_SHA256:
        raise BindingRefused('the frozen modules name the sealed files at different SHA-256s')
    paths: Dict[str, Any] = {}
    for key in SEALED_KEYS:
        if cfg['sealed'].get(key + ' sha256', registered[key]) != registered[key]:
            raise BindingRefused('the %s file is named at a SHA-256 that is not its registered one' % key)
        paths[key] = cfg['sealed'][key]
        paths[key + '_sha256'] = registered[key]
    code = lambda n: os.path.join(code_dir, n)                                     # noqa: E731
    for key, name in (('interpreter', 'u87_lang.py'), ('counter_a', 'u87_counter_a.py'),
                      ('counter_b', 'u87_counter_b.py'), ('edit_apply', 'u87_edit_apply.py')):
        paths[key] = code(name)
        paths[key + '_sha256'] = sha256_file(code(name))
    paths.update(analysis=code('u87_analysis.py'), train_code_sha256=sha256_file(code('u87_train.py')),
                 anthropic_version=cfg['anthropic version'], manifests={}, tokenizers={})
    return paths


class EngineServices(O.StudyServices):
    """StudyServices with the author's acts read from his own files (line 250) and the code's tests (line 278)."""

    def __init__(self, paths: Mapping[str, Any], component: str, manifest_name: str, manifest_sha256: str,
                 unit_dir: str, code_dir: str = HERE, now: Callable[[], dt.datetime] = None) -> None:
        O.StudyServices.__init__(self, paths, component, manifest_name, manifest_sha256)
        self.unit_dir, self.code_dir = unit_dir, code_dir
        self.author = os.path.join(unit_dir, AUTHOR_DIR)
        os.makedirs(self.author, exist_ok=True)
        self.paths['judge_work'] = os.path.join(unit_dir, 'workspace', 'judge')
        os.makedirs(self.paths['judge_work'], exist_ok=True)
        self.now = now or (lambda: dt.datetime.now(dt.timezone.utc))

    # ---- the author's acts, each a file of his own
    def _answer(self, name: str, shown: str) -> Optional[bool]:
        """yes <hash> (the hash the run printed) is True, no is False, an absent file None; anything else is
        refused, so that a yes always names the reading it answers."""
        path = os.path.join(self.author, name)
        if not os.path.exists(path):
            return None
        with open(path, 'r', encoding='utf-8') as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        if lines == ['no']:
            return False
        if lines == ['yes %s' % shown]:
            return True
        raise O.NeedsPerson('%s is neither "yes %s" nor "no"' % (name, shown))

    def _show(self, name: str, value: Mapping[str, Any]) -> None:
        path = os.path.join(self.author, name)
        data = json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + '\n'
        with open(path + '.partial', 'w', encoding='ascii') as f:
            f.write(data)
        os.replace(path + '.partial', path)

    def confirm_registry(self, record: Mapping[str, Any]) -> Optional[bool]:
        """Line 279: the run shows what it read; the author confirms that reading by its response's SHA-256."""
        shown = {k: record.get(k) for k in ('identifier', 'title', 'date registered', 'public',
                                            'pending registration approval', 'withdrawn', 'response sha256')}
        self._show('REGISTRY-SHOWN.json', shown)
        return self._answer('REGISTRY-CONFIRMATION.txt', str(record.get('response sha256')))

    def attestation_yes(self, report: Mapping[str, Any]) -> Optional[bool]:
        """Line 250: his yes at the attestation, resting on the audit's report (line 252), named by its SHA-256."""
        self._show('ATTESTATION-SHOWN.json', {'report': report.get('report'),
                                              'report sha256': report.get('report sha256'),
                                              'passed': bool(report.get('passed'))})
        return self._answer('ATTESTATION.txt', str(report.get('report sha256')))

    def preflight(self) -> Dict[str, Any]:
        """Line 280: the author's readings on the day, from PREFLIGHT.json, each checked for its form; the day's rate
        read without a key where he gives none (E1327 q14)."""
        path = os.path.join(self.author, 'PREFLIGHT.json')
        if not os.path.exists(path):
            return {'ok': False, 'problems': ['the author has not written workspace/author/PREFLIGHT.json']}
        with open(path, 'r', encoding='utf-8') as f:
            pf = json.load(f)
        return check_preflight(pf, self.now(), lambda day: self.day_rate(day))

    def run_tests(self) -> Tuple[bool, str]:
        """Line 278: the code's own authored tests on synthetic inputs, every suite in its own process; the tests
        that need torch skip on this machine and run inside the image (code/ci)."""
        tests = os.path.join(self.code_dir, 'tests')
        names = sorted(n for n in os.listdir(tests) if n.startswith('test_u87_') and n.endswith('.py'))
        failed = []
        for n in names:
            r = subprocess.run([sys.executable, '-I', '-W', 'error::ResourceWarning', n], cwd=tests,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                failed.append(n)
        if failed:
            return False, 'failed: %s' % ', '.join(failed)
        return True, '%d suites pass' % len(names)


def check_preflight(pf: Mapping[str, Any], now: dt.datetime,
                    read_rate: Callable[[str], Mapping[str, str]]) -> Dict[str, Any]:
    """The pre-flight's record in the form the orchestrator takes (u87_orchestrate.Services.preflight), with every
    problem named: each read-back passed, each balance and price a decimal amount, the Anthropic spend limit at its
    cap of USD 20 (lines 248, 254), the readings no older than six hours."""
    import u87_calibrate as CAL
    problems: List[str] = []
    if pf.get('schema') != PREFLIGHT_SCHEMA:
        return {'ok': False, 'problems': ['PREFLIGHT.json is not in the form %s' % PREFLIGHT_SCHEMA]}
    try:
        read = dt.datetime.strptime(pf['read utc'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=dt.timezone.utc)
        if (now - read).total_seconds() > PREFLIGHT_MAX_AGE_HOURS * 3600 or read > now:
            problems.append('the readings were made more than six hours ago, or in the future')
    except (KeyError, ValueError):
        problems.append('the readings carry no read utc')
    checks = pf.get('read-backs') or {}
    for name in ('runpod key', 'anthropic key', 'anthropic model served', 'hugging face token',
                 'hugging face revisions and weights', 'anthropic spend limit at USD 20', 'runpod balance read'):
        if checks.get(name) != 'pass':
            problems.append('read-back not passed: %s' % name)
    prices = dict(pf.get('prices') or {})
    for card in (CAL.PRIMARY_CARD, CAL.FALLBACK_CARD, 'storage'):
        if not DECIMAL.match(str(prices.get(card, ''))):
            problems.append('no price read for %s' % card)
    api = dict(pf.get('api prices') or {})
    for k in ('input', 'output'):
        if not DECIMAL.match(str(api.get(k, ''))):
            problems.append('no Anthropic %s price read' % k)
    bal = dict(pf.get('balances usd') or {})
    if not DECIMAL.match(str(bal.get('runpod', ''))):
        problems.append('no RunPod balance read')
    if str(pf.get('anthropic spend limit usd')) != '20':
        problems.append('the Anthropic workspace spend limit is not at its cap of USD 20 (line 248)')
    rate = pf.get('rate')
    source, url = pf.get('rate source'), pf.get('rate source url', '')
    if not rate:
        try:
            got = read_rate(now.strftime('%Y-%m-%d'))
            rate, source, url = got['rate'], got['source'], got.get('source_url', '')
        except Exception as e:                                # the reference could not be read: the author's reading
            problems.append('no rate given and the reference rate could not be read (%s)' % type(e).__name__)
    if rate is not None and not DECIMAL.match(str(rate)):
        problems.append('the rate is not a decimal amount')
    out = {'ok': not problems, 'problems': problems, 'rate': str(rate) if rate else None, 'source': source,
           'source_url': url, 'prices': {k: str(v) for k, v in prices.items()},
           'balances': {k: str(v) for k, v in bal.items()}, 'api_prices': {k: str(v) for k, v in api.items()}}
    return out


def osf_uploader(guid: str, outbox: str, token_env: str = 'OSF_TOKEN',
                 opener: Any = None) -> Optional[Callable[[Mapping[str, Any]], None]]:
    """E1353 (3): the deposits are made by the run with the author's own OSF token, which the engine puts in OSF_TOKEN
    from his keychain; where it is not set, None, and the packet waits for the approval-row route (SD-036). The file
    goes to the component's storage root once, by OSF's upload interface (a PUT naming the file, the token in the
    Authorization header and nowhere else). A deposit on Zenodo (after 18 February 2027, line 411) is never uploaded
    here."""
    token = os.environ.get(token_env, '')
    if not token:
        return None
    if any(c.isspace() for c in token):
        raise BindingRefused('the value of %s holds a space' % token_env)
    open_url = (opener or urllib.request.build_opener()).open

    def upload(request: Mapping[str, Any]) -> None:
        if request.get('place') != 'osf' or request.get('component') != guid:
            return
        folder = os.path.join(outbox, '%s-%s' % (request['kind'], request['sha256'][:12]))
        path = os.path.join(folder, request['name'])
        if sha256_file(path) != request['sha256']:
            raise DEP.DepositError('the packet\'s copy is not the file it names')
        with open(path, 'rb') as f:
            data = f.read()
        url = OSF_UPLOAD % (guid, urllib.parse.quote(request['name'], safe=''))
        req = urllib.request.Request(url, data=data, method='PUT',
                                     headers={'Authorization': 'Bearer ' + token,
                                              'Content-Type': 'application/octet-stream',
                                              'User-Agent': 'u87-run'})
        try:
            with open_url(req, timeout=300) as resp:
                resp.read()
        except urllib.error.HTTPError as e:
            if e.code != 409:                     # 409: a file of that name stands; the read-back decides by hash
                raise DEP.DepositError('OSF refused the upload of %s: HTTP %d' % (request['name'], e.code)) from None
    return upload


def bind(argv: Sequence[str], environ: Optional[Mapping[str, str]] = None, code_dir: str = HERE,
         sealed_code: Sequence[Tuple[str, str, str]] = SEALED_CODE) -> O.Orchestrator:
    """u87_orchestrate.main's one call (its docstring): everything the run is built from, the sealed edit applier and
    its tests placed first (place_sealed_code, E1364 (1)) and those tests then run, their counts alone printed
    (run_sealed_tests, E1365 (1)). code_dir and sealed_code are this file's folder and the registered SHA-256s; the
    tests give a made-up folder and made-up hashes."""
    import argparse
    import u87_runner as RN
    import u87_runpod
    ap = argparse.ArgumentParser(prog='u87_binding')
    ap.add_argument('--config', required=True)
    ap.add_argument('--config-sha256', required=True)
    ap.add_argument('--unit-dir', default=os.getcwd())
    a = ap.parse_args(list(argv))
    cfg = load_config(a.config, a.config_sha256)
    placed = place_sealed_code(cfg, code_dir, sealed_code)
    tested = run_sealed_tests(code_dir)
    sys.stderr.write('the edit applier\'s own tests: %d run, %d passed, %d failed\n'
                     % (tested['run'], tested['passed'], tested['failed']))
    unit_dir = os.path.abspath(a.unit_dir)
    config = config_from(cfg, unit_dir, code_dir)
    work = os.path.join(unit_dir, 'workspace')
    os.makedirs(work, exist_ok=True)
    journal = Journal(os.path.join(work, 'run-journal.jsonl'))
    meter = O.OrchMeter(journal)
    provider = u87_runpod.RunPodProvider('RUNPOD_API_KEY')
    runner = RN.RemoteRunner(journal, meter, provider, config.name_prefix)
    services = EngineServices(sealed_paths(cfg, code_dir), cfg['component'], cfg['addendum manifest name'],
                              cfg['addendum manifest sha256'], unit_dir, code_dir)
    outbox = os.path.join(config.work, 'outbox')
    depositor = DEP.Depositor(journal, outbox, cfg['component'], lambda: utc_stamp()[:10],
                              zenodo_record=cfg.get('zenodo record'),
                              uploader=osf_uploader(cfg['component'], outbox))
    orch = O.Orchestrator(config, journal, meter, runner, services, depositor)
    journal.append('binding-open', version=BINDING_VERSION, config_sha256=a.config_sha256,
                   binding_sha256=sha256_file(os.path.abspath(__file__)), sealed_code_placed=placed,
                   sealed_tests=tested)
    return orch


if __name__ == '__main__':
    sys.stderr.write('the binding is loaded by u87_orchestrate.py run --binding ... --binding-sha256 ...\n')
    sys.exit(2)
