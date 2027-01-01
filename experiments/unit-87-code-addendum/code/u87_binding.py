#!/usr/bin/env python3
"""Unit 87's engine binding: what the one command, run, is built from in the author's lab folder (u87-binding
1.4).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written on 17 December 2026 to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", BUILD-PLAN.md sections 5 and 7 (row P) and
decisions E1353 and E1359. Standard library only; Python 3.9 or later.

The Eden Lab engine gives the run sheet's step, which runs, in the unit's folder, in a shell where the engine has put
each key into the environment from the author's keychain by its label (line 250):

  python3 -I -B code/u87_orchestrate.py run --binding code/u87_binding.py --binding-sha256 <its hash> \\
      --config u87-run-config.json --config-sha256 <its hash> --unit-dir <the unit's folder>

(and, before it, the same with probe in place of run: the environment installed on the volume, a job's start-up on each
card, printed before any training job is paid for, and the code's own tests rehearsed there; u87_orchestrate 1.7).

u87_orchestrate.main checks this file by its SHA-256 and calls bind(rest), which builds:

  the Config      from the run config (read only at its SHA-256): the unit's folder, the component, the published image
                  and requirements.lock's SHA-256, each of which must be the one the frozen code pins (E1505), the
                  network volume, the storage's size and months, and Config.code_inputs from
                  u87_orchestrate.POD_CODE_FILES, every file a pod's job loads (E1359 (5));
  the journal     <unit>/workspace/run-journal.jsonl, the run's whole state (resume, E1327 q16);
  the meter       u87_orchestrate.OrchMeter on that journal (line 254), with RunPod under the GBP cap;
  the runner      u87_runner.RemoteRunner on u87_runpod.RunPodProvider, its key from RUNPOD_API_KEY;
  the services    EngineServices, StudyServices with the four sealed files by path and registered SHA-256 and the
                  author's acts read from files he writes himself in <unit>/workspace/author/ (below);
  the depositor   u87_deposit.Depositor, with a direct uploader to the component where OSF_TOKEN is set (E1353 (3)),
                  else the packet waits for the approval-row route.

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

The sealed edit applier (u87-binding 1.1, decision E1364 (1)). The public code archive leaves out
u87_edit_apply.py and its tests, u87_edit_apply_tests.py, which the programme's second reader wrote from the
sealed maker's rule and which stay sealed until after the run (E1363 (2)); the run's instrument checks load the
applier from the code folder
(sealed_paths; u87_orchestrate.StudyServices.instrument_checks). So before anything of step 4 runs (the code's own
tests, line 278), bind() places the two files in the unit's code folder from the author's sealed materials for Unit 87,
each named by its path in the run config ("sealed": "edit apply" and "edit apply tests"), and refuses unless each is
at its recorded SHA-256 (SEALED_CODE): place_sealed_code. A file already in place at its SHA-256 stands, since
the engine starts step 4.1 again after every wait; one at any other SHA-256 is refused and never replaced.

The edit applier's own tests (u87-binding 1.2, decision E1365 (1)). Straight after the copy, and so
before anything of step 4.1 is built, bind() runs the placed tests on the author's machine, where the run and the
applier run (u87_orchestrate.StudyServices.instrument_checks loads it from the code folder), as their own docstring
says they are run: python3 -m unittest u87_edit_apply_tests from the code folder, as a separate process
(run_sealed_tests). The process is given no key (an environment with none of the engine's variables) and writes no
compiled files into the code folder; its output is captured and never printed, written or journalled, since it may
carry sealed text. Only three counts are kept: tests run, passed and failed, read from unittest's own closing lines.
The run continues only where unittest's verdict is OK, at least one test ran, none failed and at least one passed;
otherwise BindingRefused names the counts and nothing else, and nothing of the run is built.

Version 1.3 (decisions E1366 and E1367):
  (1) E1367 (2): the edit applier's own tests run where the planting and the counters run, which with B3 is inside
      the pinned image on the checks pod (u87_stage_job.checks), not the author's machine; bind() no longer runs
      them. The counting and the rule live in u87_stage_job (run_sealed_tests, count_unittest), which this module
      names for its callers, and the rule is now none failed and none skipped as well (E1367 (1)).
  (2) B1, line 358: literature_engaged() reads the author's LITERATURE-RECORD.json, which names the theory
      registration's transparent-changes record on OSF by its file identifier, name and SHA-256 (the run sheet's
      section 8 names the file); u87_orchestrate.StudyServices.literature_engaged checks it keylessly on OSF and its
      upload time against the first training job's start in the journal.
  (3) B5, line 295: topups() reads each TOPUP-*.json the author writes after a top-up (provider, the amount added
      and the time), each named by its own SHA-256, which the orchestrator records once (meter.record_topup).
  (4) U7, line 254 with E1327 q14: where the keyless reference rate cannot be read, day_rate() reads the author's
      own reading of the day from RATE-<day>.json (rate, source, source url).

Version 1.4 (decision E1505; the internal code review's finding F1 of 23 December 2026):
  The run config names the published image ("image") and requirements.lock by its SHA-256 ("requirements lock sha256"),
  where it named an image to be built; a config that names any but the frozen code's own is refused, and so is one that
  leaves a field out. The image may be named as either public registry of u87_image_lock.json serves it, at the one
  digest, so that a registry's limit on pulls is met by the config and never by a change of code (line 291). The lock's
  digest of the image's own manifest for linux/amd64 goes to the runner beside it, since a provider may report either.
  BindingRefused is one of the orchestrator's NeedsPerson, so its command prints it as one line.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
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

BINDING_VERSION = 'u87-binding 1.4'
CONFIG_SCHEMA = 'u87-run-config/1'
PREFLIGHT_SCHEMA = 'u87-preflight/1'
HEX64 = re.compile(r'^[0-9a-f]{64}$')
DECIMAL = re.compile(r'^[0-9]+(\.[0-9]+)?$')
AUTHOR_DIR = os.path.join('workspace', 'author')
PREFLIGHT_MAX_AGE_HOURS = 6                                 # the lab bench's own clock for a read-back
SEALED_KEYS = ('bank', 'value', 'maker', 'edits')
CONFIG_KEYS = ('component', 'image', 'requirements lock sha256', 'remote root', 'volume id', 'volume mount',
               'storage gb', 'storage months', 'anthropic version', 'addendum manifest name',
               'addendum manifest sha256', 'sealed')
# E1364 (1): the run config's key under "sealed", the file's name in the code folder, and its recorded SHA-256
# (the deposit manifest lists both by these SHA-256s only; DEPOSIT-MANIFEST.json, sealed).
SEALED_CODE = (
    ('edit apply', 'u87_edit_apply.py', 'bf692366e4e6049fe07814574f648071217b0f70b41aa6af03c61240d8175dd5'),
    ('edit apply tests', 'u87_edit_apply_tests.py', '4babea0d1b3f573361e07c5713eb2e563674695b0d81200ef41cab4f5d739120'),
)
OSF_UPLOAD = 'https://files.osf.io/v1/resources/%s/providers/osfstorage/?kind=file&name=%s'
import u87_stage_job as SJ                                 # noqa: E402
# E1365 (1), E1367 (1): the sealed tests' module name and their time, now u87_stage_job's.
SEALED_TESTS_MODULE = SJ.SEALED_TESTS_MODULE
SEALED_TESTS_SECONDS = SJ.SEALED_TESTS_SECONDS
UNITTEST_END = SJ.UNITTEST_END
SEALED_TESTS_ENV = SJ.SEALED_TESTS_ENV
LITERATURE_FILE = 'LITERATURE-RECORD.json'                  # B1 (line 358)
LITERATURE_SCHEMA = 'u87-literature/1'
TOPUP_SCHEMA = 'u87-topup/1'                                # B5 (line 295)
RATE_SCHEMA = 'u87-rate/1'                                  # U7 (line 254)

class BindingRefused(O.NeedsPerson):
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
    absent = [k for k in CONFIG_KEYS if k not in cfg]
    if absent:
        raise BindingRefused('the run config names no %s' % ', no '.join(absent))
    return cfg


def seconds_from(cfg: Mapping[str, Any], key: str, field: str) -> int:
    """A stage job's time limit: the frozen code's own, or a shorter one the run config names. It is what the job
    reserves under the caps before it starts (line 295), and it changes no value: a job that needs longer fails."""
    most = next(f.default for f in dataclasses.fields(O.Config) if f.name == field)
    got = cfg.get(key, most)
    if isinstance(got, bool) or not isinstance(got, int) or not 600 <= got <= most:
        raise BindingRefused('the run config\'s "%s" is a whole number of seconds from 600 to %d' % (key, most))
    return got


def config_from(cfg: Mapping[str, Any], unit_dir: str, code_dir: str = HERE) -> O.Config:
    """The orchestrator's Config from the run config, with every pod file by its SHA-256 (E1359 (5))."""
    manifests, eos = {}, {}
    for f in O.FAMILIES:
        rel = 'u87_manifest_%s.json' % f
        path = os.path.join(code_dir, rel)
        manifests[f] = ('code/' + rel, sha256_file(path))
        with open(path, 'r', encoding='utf-8') as fh:
            eos[f] = int(json.load(fh)['tokeniser']['end_of_sequence']['id'])
    # Lines 184, 188, 210 (E1505): the image every pod is created from and the libraries it runs with are the frozen
    # code's own, u87_image_lock.json's published image and requirements.lock; the run config names both, and any other
    # is refused.
    with open(os.path.join(code_dir, 'u87_image_lock.json'), 'r', encoding='utf-8') as fh:
        pinned = json.load(fh)
    lock_sha = sha256_file(os.path.join(code_dir, 'requirements.lock'))
    served = [pinned['environment_image']['reference']] + pinned['environment_image']['also_served_as']
    if cfg['image'] not in served:                             # one digest, by either registry's name for it
        raise BindingRefused('the run config\'s image is not the published image the code addendum pins (%s)'
                             % ', or '.join(served))
    if not cfg['requirements lock sha256'] == lock_sha == pinned['requirements_lock']['sha256']:
        raise BindingRefused('the run config, the image lock and requirements.lock name different locks (%s)'
                             % lock_sha)
    if not DECIMAL.match(str(cfg['storage gb'])):
        raise BindingRefused('the volume\'s size is a decimal number of GB')
    return O.Config(unit_dir=unit_dir, component=cfg['component'], image=cfg['image'], lock_sha256=lock_sha,
                    image_platform_digest=pinned['environment_image']['linux_amd64_digest'],
                    remote_root=cfg['remote root'],
                    volume_id=cfg['volume id'], volume_mount=cfg['volume mount'], data_centre=cfg.get('data centre'),
                    code_inputs=O.pod_code_inputs(code_dir), manifests=manifests, eos=eos,
                    storage_gb=str(cfg['storage gb']), storage_months=int(cfg['storage months']),
                    in_flight=int(cfg.get('in flight', 8)),
                    stage_seconds=seconds_from(cfg, 'stage seconds', 'stage_seconds'),
                    analysis_seconds=seconds_from(cfg, 'analysis seconds', 'analysis_seconds'))


def place_sealed_code(cfg: Mapping[str, Any], code_dir: str = HERE,
                      sealed_code: Sequence[Tuple[str, str, str]] = SEALED_CODE) -> Dict[str, str]:
    """E1364 (1), the step before step 4 (line 278: the code's own tests; line 289: one command carries steps 4 to 13):
    the sealed edit applier and its tests copied from the author's sealed materials into the unit's code folder, each
    refused unless it is at its recorded SHA-256. The run config names each source by its path under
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
    """u87_stage_job.count_unittest (moved there with the tests): the counts in unittest's closing lines, or None."""
    return SJ.count_unittest(stderr_text)


def run_sealed_tests(code_dir: str = HERE, module: str = SEALED_TESTS_MODULE,
                     seconds: int = SEALED_TESTS_SECONDS) -> Dict[str, int]:
    """u87_stage_job.run_sealed_tests (E1365 (1), E1367 (1) and (2)): the edit applier's own tests in a separate
    process given no key, their output never shown, refused (BindingRefused, naming the counts only) unless OK with
    at least one run and passed, none failed and none skipped. The run calls it on the checks pod, inside the image
    (u87_stage_job.checks); bind() does not call it (E1367 (2)). Returns {"run", "passed", "failed", "skipped"}."""
    try:
        return SJ.run_sealed_tests(code_dir, module, seconds)
    except SJ.StageRefused as e:
        raise BindingRefused(str(e)) from None


def sealed_paths(cfg: Mapping[str, Any], code_dir: str = HERE,
                 sealed_code: Sequence[Tuple[str, str, str]] = SEALED_CODE) -> Dict[str, Any]:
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
                      ('counter_b', 'u87_counter_b.py')):
        paths[key] = code(name)
        paths[key + '_sha256'] = sha256_file(code(name))
    # The sealed applier and its tests: named at their recorded SHA-256s (SEALED_CODE), which place_sealed_code
    # has made sure of before this runs; loaded and checked by hash on the checks pod, never opened here.
    for key, (_k, name, want) in zip(('edit_apply', 'edit_apply_tests'), sealed_code):
        paths[key] = code(name)
        paths[key + '_sha256'] = want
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

    # ---- the literature record (B1), the top-ups (B5), the author's rate of the day (U7)
    def literature_record(self) -> Optional[Dict[str, str]]:
        """B1, line 358: the author's LITERATURE-RECORD.json, naming the theory registration's transparent-changes
        record on OSF: {"schema": "u87-literature/1", "osf file id", "name", "sha256"}; None where he has written
        none. StudyServices.literature_engaged checks it on OSF without a key."""
        path = os.path.join(self.author, LITERATURE_FILE)
        if not os.path.exists(path):
            return None
        with open(path, 'r', encoding='utf-8') as f:
            doc = json.load(f)
        if not isinstance(doc, dict) or doc.get('schema') != LITERATURE_SCHEMA or \
                not re.match(r'^[A-Za-z0-9]{5,40}$', str(doc.get('osf file id', ''))) or \
                not HEX64.match(str(doc.get('sha256', ''))) or not str(doc.get('name', '')).strip():
            raise O.NeedsPerson('%s is not in the form %s (osf file id, name, sha256)' % (LITERATURE_FILE,
                                                                                         LITERATURE_SCHEMA))
        return {'osf file id': doc['osf file id'], 'name': doc['name'], 'sha256': doc['sha256']}

    def topups(self) -> List[Dict[str, str]]:
        """B5, line 295: each top-up the author records after the pre-flight, one file a top-up, TOPUP-<any>.json:
        {"schema": "u87-topup/1", "provider", "usd added", "topped up utc"}, named by the file's own SHA-256 so that it
        is recorded once. The amount added is recorded, never a new balance."""
        out = []
        for name in sorted(n for n in os.listdir(self.author) if n.startswith('TOPUP-') and n.endswith('.json')):
            path = os.path.join(self.author, name)
            with open(path, 'rb') as f:
                raw = f.read()
            try:
                doc = json.loads(raw.decode('utf-8'))
                ok = (doc.get('schema') == TOPUP_SCHEMA and re.match(r'^[a-z][a-z0-9-]{0,31}$', doc['provider'])
                      and DECIMAL.match(str(doc['usd added'])) and
                      re.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$', doc['topped up utc']))
            except (ValueError, KeyError, TypeError, AttributeError):
                ok = False
            if not ok:
                raise O.NeedsPerson('%s is not in the form %s (provider, usd added, topped up utc)'
                                    % (name, TOPUP_SCHEMA))
            out.append({'name': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'provider': doc['provider'],
                        'usd': str(doc['usd added']), 'utc': doc['topped up utc']})
        return out

    def touched_blocks(self, run: int) -> Optional[List[List[Any]]]:
        """Line 370: the blocks a deviation touched, from TOUCHED-BLOCKS.json {"runN": [[family,
        block], ...]} where it has been written for a deviation found before the record; None otherwise."""
        path = os.path.join(self.author, 'TOUCHED-BLOCKS.json')
        if not os.path.exists(path):
            return None
        with open(path, 'r', encoding='utf-8') as f:
            doc = json.load(f)
        got = doc.get('run%d' % run) if isinstance(doc, dict) else None
        if got is None:
            return None
        if not isinstance(got, list) or not all(isinstance(x, list) and len(x) == 2 and x[0] in O.FAMILIES and
                                                isinstance(x[1], int) and x[1] >= 1 for x in got):
            raise O.NeedsPerson('TOUCHED-BLOCKS.json is not {"runN": [[family, block], ...]}')
        return [list(x) for x in got]

    def day_rate(self, day: str) -> Dict[str, str]:
        """Line 254 with E1327 q14 (U7): the day's rate read without a key; where the reference cannot be read, the
        author's own reading of that day, RATE-<day>.json {"schema": "u87-rate/1", "rate", "source", "source url"}."""
        try:
            return O.StudyServices.day_rate(self, day)
        except Exception:                                    # the reference could not be read: the author's reading
            path = os.path.join(self.author, 'RATE-%s.json' % day)
            if not os.path.exists(path):
                raise
            with open(path, 'r', encoding='utf-8') as f:
                doc = json.load(f)
            if doc.get('schema') != RATE_SCHEMA or not DECIMAL.match(str(doc.get('rate', ''))) or \
                    not str(doc.get('source', '')).strip():
                raise O.NeedsPerson('RATE-%s.json is not in the form %s (rate, source)' % (day, RATE_SCHEMA))
            return {'rate': str(doc['rate']), 'source': str(doc['source']),
                    'source_url': str(doc.get('source url', ''))}

    def run_tests(self, rehearsal: bool = False) -> Tuple[bool, str]:
        """Line 278: the code's own authored tests on synthetic inputs, every suite in its own process. In the
        pod route they run inside the pinned image (StudyServices.tests_on_pod), so the tests
        that need torch run too; on this machine (the 'here' route) those skip."""
        if self.stage_venue == 'pod':
            return self.tests_on_pod(self.code_dir, rehearsal)
        rows = SJ.run_suites(os.path.join(self.code_dir, 'tests'))
        failed = [n for n, row in rows.items() if not row['passed']]
        if failed:
            return False, 'failed: %s' % ', '.join(failed)
        return True, '%d suites pass, %d tests left out by name' % (len(rows), sum(len(r['left out'])
                                                                                  for r in rows.values()))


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
    from his keychain; where it is not set, None, and the packet waits for the approval-row route. The file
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
    its tests placed first (place_sealed_code, E1364 (1)); the tests run on the checks pod (E1367 (2)). code_dir
    and sealed_code are this file's folder and the registered SHA-256s; the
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
    # E1367 (2): the edit applier's own tests run on the checks pod, inside the image, where the planting runs
    # (u87_stage_job.checks); they are no longer run here.
    unit_dir = os.path.abspath(a.unit_dir)
    config = config_from(cfg, unit_dir, code_dir)
    work = os.path.join(unit_dir, 'workspace')
    os.makedirs(work, exist_ok=True)
    journal = Journal(os.path.join(work, 'run-journal.jsonl'))
    meter = O.OrchMeter(journal)
    provider = u87_runpod.RunPodProvider('RUNPOD_API_KEY')
    runner = RN.RemoteRunner(journal, meter, provider, config.name_prefix)
    services = EngineServices(sealed_paths(cfg, code_dir, sealed_code), cfg['component'],
                              cfg['addendum manifest name'],
                              cfg['addendum manifest sha256'], unit_dir, code_dir)
    outbox = os.path.join(config.work, 'outbox')
    depositor = DEP.Depositor(journal, outbox, cfg['component'], lambda: utc_stamp()[:10],
                              zenodo_record=cfg.get('zenodo record'),
                              uploader=osf_uploader(cfg['component'], outbox))
    orch = O.Orchestrator(config, journal, meter, runner, services, depositor)
    journal.append('binding-open', version=BINDING_VERSION, config_sha256=a.config_sha256,
                   binding_sha256=sha256_file(os.path.abspath(__file__)), sealed_code_placed=placed,
                   sealed_tests='run on the checks pod (E1367 (2))')
    return orch


if __name__ == '__main__':
    sys.stderr.write('the binding is loaded by u87_orchestrate.py run --binding ... --binding-sha256 ...\n')
    sys.exit(2)
