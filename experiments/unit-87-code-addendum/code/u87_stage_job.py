#!/usr/bin/env python3
"""Unit 87's stage jobs: the seed step, the attestation audit and the run's other counted steps, run inside the pinned
environment on a rented pod (u87-stage-job 1.3).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written on 17 December 2026 to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", and decisions E1353 (2) and E1359 (5).

Why a pod. The seed step makes every curriculum stream in memory with each family's pinned tokeniser, about 310
million tokens, and reads the protected field's name "from the script's syntax tree by the pinned interpreter" (line
222); the attestation audit makes each stream again from the seed commitment (E1353 (2)). Both must use the image's
interpreter and the locked tokenizers library, so that the bytes they hash are the bytes every curriculum job's pod
makes again and checks; the locked libraries are Linux's and several gigabytes, not for the author's machine. So each
runs as a job of its own through the runner, on the image pinned by digest, with the frozen code and the files it reads
uploaded by SHA-256 (line 250), and the network volume holding the installed libraries and each family's tokeniser.

  python3 -I in/code/u87_stage_job.py seed  --inputs in/data/stage-seed.json  --inputs-sha256 H --out out
  python3 -I in/code/u87_stage_job.py audit --inputs in/data/stage-audit.json --inputs-sha256 H --out out

The inputs file is read only at its SHA-256, and every file it names is read only at the SHA-256 it gives. Paths in it
are relative to the job's attempt folder (the wrapper's working folder).

seed (lines 219 to 223, 279): the registry's record as the author's machine read it and the author confirmed it, with
the registry's raw response; block H as named; the code addendum's manifest hash and time; the bank, the protected
value and the maker script (each at its registered SHA-256, read by code only, line 127); each family's manifest and
tokeniser folder. It calls u87_draw.seed_step exactly as the author's machine would (curriculum_files
False: every stream hashed and never written) into out/seed/, which the runner copies off by SHA-256.

audit (line 252): the audit's inputs record (u87_audit.run) with every path on the pod, the seed commitment and each
family's manifest and tokeniser folder; each curriculum stream is made again from the commitment in memory and read
only at its committed SHA-256 (E1353 (2)). It writes out/REPORT.json.

Every job writes out/STAGE.json ({"schema": "u87-stage/1", "stage", "outcome", ...}) and out/COUNTS.json (kind stage,
tokens nought: a stage job trains and reads nothing, line 254). Outcomes: "committed" (the seed commitment is written),
"stopped" (a fifth failing derivation, line 222), "audited" (a report is written, passing or not), and "refused" (an
input or a stream that is not the one named: deterministic, so the orchestrator stops for a person and never runs the
job again). Each of these exits 0; anything else (a crash) exits non-zero and is a failed attempt (line 256). Nothing
sealed is printed or written to the outputs but what u87_draw and u87_audit write themselves: counts and hashes.

Version 1.1 (decisions E1366 (B3) and E1367 (1) and (2)). Three more stages run inside the pinned
image, so that every judgement whose outcome rests on the interpreter or its Unicode Character Database is made with
the pinned interpreter in the pinned image (lines 184, 188):

  python3 -I in/code/u87_stage_job.py checks   --inputs ... (lines 344 to 350: the planting and the two counters)
  python3 -I in/code/u87_stage_job.py judge    --inputs ... (line 184: ladder verdicts for the calibration, the floor)
  python3 -I in/code/u87_stage_job.py analysis --inputs ... (lines 293, 417: the frozen analysis, futility or first)

checks: first the sealed edit applier's own tests run, from the folder the applier was uploaded to, as their docstring
runs them (python3 -m unittest u87_edit_apply_tests, a separate process given no key, writing no compiled file), and
the stage refuses unless unittest's verdict is OK, at least one test ran and passed, none failed and none was skipped
(E1367 (1), (2)); their output is never printed or written, and only the counts are kept. Then the run's planted
answers are built and both counters called (checks_compute), and out/CHECKS.json.gz holds the calls, the planted rows,
the replaced counts and the reports; the route (line 350) is the author's machine's, from the reports.
judge: each group's ladder answers judged by the registered interpreter (judge_groups, as
u87_orchestrate.StudyServices.judge_ladder judged them on the author's machine before); out/JUDGED.json.
analysis: the frozen analysis's command on the record uploaded with the four opened files placed (the working copy the
author's machine makes, u87_orchestrate.StudyServices.analysis_record); the analysis checks the record's Unicode
version against this interpreter's (u87_analysis), so the record and both calculations name the image's. futility
keeps only whether the second run proceeds and the sealed record's SHA-256 (line 293); first leaves the first
calculation's files in out/analysis/first-calculation/.
tests: step 4 (line 278, "The code's own authored tests pass on synthetic inputs"), inside the image, so that the
tests that need torch run as well (U9): every suite tests/test_u87_*.py of the uploaded
code folder in its own process, each file checked at its SHA-256 first; out/TESTS.json holds each suite's exit and
counts, never its output. A test skipped there (one needing a file the unit's code folder does not hold) is neither
passed nor failed and is named by its suite and count (a declared reading). Version 1.3 below changes
how a suite is run and adds the pod-file faults.
Every STAGE.json now names the interpreter it ran under: {"python": {"version", "unicode version", "platform"}}.

Version 1.2 (decision E1377 (1); B3). The development
split's counts run inside the pinned image as well, like every other count (line 188: "The Unicode Character Database
is the version of the pinned Python interpreter in the code addendum's environment"):

  python3 -I in/code/u87_stage_job.py split --inputs ... (lines 196, 198: the development split's answers counted)

split: each group of development-split answers (a research installation's two arms, line 196, or every floor block's
arms, line 198) called by both counters at their SHA-256s, counter B given this interpreter's Unicode Character
Database version, as checks_compute calls them; a missing answer is called 0 (C12). out/SPLIT.json.gz holds each
group's calls, [a, b] an answer; whether the two counters agree is the orchestrator's to read, as the harness's scorer
read it before.

Version 1.3 (decision E1505; the internal code review's findings F2 and F3 of 23 December 2026):

  python3 -I in/code/u87_stage_job.py environment --inputs ... (lines 184, 188, 210: the locked libraries, once)
  python3 -I in/code/u87_stage_job.py start-up --inputs ...    (a job's start-up on this pod's card, for the probe)

environment: the run's first pod installs requirements.lock into a versioned folder on the network volume
(u87_env_install.install) and out/ENVIRONMENT.json is the receipt's copy. Every later pod checks that folder before its
job starts (u87_pod_job); no job but the install installs the study's libraries. A refusal (another image, lock or
interpreter; a wheel that is not the lock's) is an outcome, which stops the run for a person; a download cut short or a
full disk is a failed attempt, tried again up to twice. --earlier-installs is how many install attempts the run's
journal holds from before this job was made, whose pods have all ended: with any, what one of them left unfinished on
the volume is removed.
start-up: what a training or reading job loads before its own work begins (u87_env_install.start_up), and then, outside
that time, one step of the study's own 8-bit optimiser on a row of ones (optimiser_step), with no model; refused where
torch sees no card, since the published image names none of NVIDIA's settings, or where the optimiser does not run.
tests: each suite now runs through u87_suite.py, which names the eight tests that read files the deposit does not hold
(the report's template tests: the registered text and the signed words), leaves them out and says so; STAGE.json counts
them and names every test that failed, and out/FAILED-<suite>.txt keeps what its suite printed, on made-up data alone
(line 291 asks a repair for its failing case). A suite is run from its module, so no test stands unread behind its
file's own main. Where the inputs require torch, a test skipped for want of it is a failure. Then u87_pod_faults.py
plants the four faults that need files only the pods write, and each must be refused (lines 428, 429, 431, 433 and
438); out/POD-FAULT-RUN.json is its own record. Where the inputs say "no model" (the probe, which runs before the
addendum is deposited: lines 39 and 407, "no study call is made before that addendum and that folder stand"), the ten
tests that train or read a tiny model are left out by name (u87_suite.NEEDS_TORCH) with the two faults planted in files
only the training command writes, F12 and F14; every process of the step is told so (U87_NO_MODEL), and the pod is given
no library, so that none of them could load a model (u87_orchestrate).

Standard library only, apart from the locked libraries: tokenizers, which u87_draw.family_encoder loads, and those the
start-up, the tests and the faults import. Python 3.9 or later.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGE_VERSION = 'u87-stage-job 1.3'
FAMILIES = ('llama', 'gemma')
STAGES = ('environment', 'start-up', 'seed', 'audit', 'checks', 'judge', 'analysis', 'tests', 'split')
SUITE_SECONDS = 3600                                       # each suite of step 4's tests, at most (U9)
SUITE_PROGRAM, FAULTS_PROGRAM = 'u87_suite.py', 'u87_pod_faults.py'     # beside this file
ANALYSIS_COMMANDS = ('futility', 'first')
# E1365 (1), E1367 (1) and (2): the sealed tests' module name, as their docstring runs them, and the time they are
# given. Moved here from u87_binding (1.2), since the tests now run where the planting runs, inside the image.
SEALED_TESTS_MODULE = 'u87_edit_apply_tests'
SEALED_TESTS_SECONDS = 1800
# unittest's closing lines (TextTestRunner): "Ran N test(s) in T s", a blank line, then "OK" or "FAILED", each with
# its counts in brackets; read only at the very end of the captured error stream, so nothing a test prints earlier
# can stand for them.
UNITTEST_END = re.compile(r'(?:^|\n)Ran (\d+) tests? in [0-9.]+s\n\n(OK|FAILED)(?: \(([a-z =0-9,]*)\))?\n*\Z')
# The environment the sealed tests run in: none of the engine's variables (no key), only what Python needs.
SEALED_TESTS_ENV = ('PATH', 'HOME', 'TMPDIR', 'LANG', 'LC_ALL', 'LC_CTYPE', 'SYSTEMROOT')
FUTILITY_FORM = re.compile(r'proceeds: (yes|no)\nsealed record SHA-256: ([0-9a-f]{64})')


class StageRefused(Exception):
    """An input that is not the one named, or a stream that cannot be made again: deterministic, never retried."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_at(path: str, sha256: str, what: str) -> bytes:
    """A file read only at the SHA-256 given."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError as e:
        raise StageRefused('%s could not be read: %s' % (what, type(e).__name__)) from None
    if sha256_bytes(data) != sha256:
        raise StageRefused('%s is not the file named by its SHA-256' % what)
    return data


def load_inputs(path: str, sha256: str) -> Dict[str, Any]:
    doc = json.loads(read_at(path, sha256, 'the stage inputs').decode('utf-8'))
    if not isinstance(doc, dict) or doc.get('schema') != 'u87-stage-inputs/1' or doc.get('stage') not in STAGES:
        raise StageRefused('the stage inputs are not in the form u87-stage-inputs/1')
    return doc


def encoders_from(doc: Mapping[str, Any]) -> Dict[str, Tuple[Callable[[str], Any], int]]:
    """Each family's pinned tokeniser's encoding and end-of-sequence identifier (u87_draw.family_encoder), from its
    manifest (read at its SHA-256) and its tokeniser folder on the volume."""
    import u87_draw
    out = {}
    for f in FAMILIES:
        path, sha = doc['manifests'][f]
        read_at(path, sha, 'the %s manifest' % f)
        out[f] = u87_draw.family_encoder(path, doc['tokenizers'][f])
    return out


def write_json(path: str, value: Any) -> str:
    data = (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + '\n').encode('ascii')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.partial'
    with open(tmp, 'xb') as f:
        f.write(data)
    os.replace(tmp, path)
    return sha256_bytes(data)


def counts(out: str) -> None:
    """The runner's out/COUNTS.json: a stage job bills no tokens (line 254)."""
    write_json(os.path.join(out, 'COUNTS.json'), {'schema': 'u87-counts/1', 'kind': 'stage', 'tokens': 0})


def seed(doc: Mapping[str, Any], out: str,
         encoders: Optional[Mapping[str, Tuple[Callable[[str], Any], int]]] = None, **kw: Any) -> Dict[str, Any]:
    """Line 279's seed step after its reads, on the pod: u87_draw.seed_step into out/seed/. encoders and kw are for
    the tests' made-up tokenisers and sizes only; the command never passes them."""
    import u87_draw
    registry = doc['registry']
    raw = read_at(doc['registry response'][0], doc['registry response'][1], "the registry's response")
    if sha256_bytes(raw) != registry.get('response sha256'):
        raise StageRefused("the registry's response is not the one its record names")
    if doc.get('confirmed response sha256') != registry.get('response sha256'):
        raise StageRefused('the author confirmed another reading of the registry (line 279)')
    bank_path, bank_sha = doc['bank']
    value_path, value_sha = doc['value']
    maker_path, maker_sha = doc['maker']
    try:
        bank = u87_draw.read_bank(bank_path, bank_sha)
        field = u87_draw.read_field_label(maker_path, maker_sha)
        value = u87_draw.read_protected_value(value_path, value_sha)
    except u87_draw.DrawError as e:
        raise StageRefused('a sealed file is not the one named: %s' % str(e)[:300]) from None
    enc = dict(encoders) if encoders is not None else encoders_from(doc)
    target = os.path.join(out, 'seed')
    if os.path.exists(target):
        raise StageRefused('out/seed exists: a stage job writes once')
    try:
        c = u87_draw.seed_step(target, registry, raw, doc['block'], doc['addendum'], bank, field, value, enc,
                               lambda _rec: True, curriculum_files=False, **kw)
    except u87_draw.SeedStepStopped as e:
        return {'outcome': 'stopped', 'detail': str(e)[:500]}
    except u87_draw.DrawError as e:
        raise StageRefused('the seed step refused: %s' % str(e)[:500]) from None
    with open(os.path.join(target, 'seed-commitment.json'), 'rb') as f:
        commitment_sha = sha256_bytes(f.read())
    return {'outcome': 'committed', 'counter': c['derivation']['counter'],
            'master seed sha256': c['derivation']['master seed SHA-256'], 'commitment sha256': commitment_sha}


def curriculum_reader(commitment: Mapping[str, Any], encoders: Mapping[str, Tuple[Callable[[str], Any], int]],
                      budget_for: Optional[Callable[[str], int]] = None) -> Callable[[str, Any], Tuple[bytes, str]]:
    """E1353 (2): each stream, named by its label, made again in memory from the seed commitment, at the committed
    SHA-256 or refused; the last kept, since the audit reads each later-training stream twice. budget_for is for the
    tests' small streams only."""
    import u87_draw
    last: Dict[str, Any] = {}

    def read(label: str, _sha: Any) -> Tuple[bytes, str]:
        if last.get('label') != label:
            encode, eos = encoders[label.split('|')[2]]
            kw = {} if budget_for is None else {'budget': budget_for(label)}
            try:
                data = u87_draw.regenerate_curriculum(commitment, label, encode, eos, **kw)
            except u87_draw.RegenerationMismatch as e:
                raise StageRefused('the attestation audit could not make %s again: %s' % (label, e)) from None
            last.update(label=label, data=data)
        return last['data'], sha256_bytes(last['data'])
    return read


def audit(doc: Mapping[str, Any], out: str,
          encoders: Optional[Mapping[str, Tuple[Callable[[str], Any], int]]] = None,
          budget_for: Optional[Callable[[str], int]] = None) -> Dict[str, Any]:
    """Line 252 on the pod, through the audit (u87_audit.run), reading each stream made again in memory."""
    import u87_audit
    com_path, com_sha = doc['commitment']
    commitment = json.loads(read_at(com_path, com_sha, 'the seed commitment').decode('utf-8'))
    enc = dict(encoders) if encoders is not None else encoders_from(doc)
    try:
        report, code = u87_audit.run(doc['audit inputs'], read_curriculum=curriculum_reader(commitment, enc,
                                                                                          budget_for))
    except u87_audit.AuditRefusal as e:
        raise StageRefused('the audit refused its inputs: %s' % str(e)[:500]) from None
    sha = write_json(os.path.join(out, 'REPORT.json'), report)
    return {'outcome': 'audited', 'passed': code == 0, 'report sha256': sha}


# ===================================================================================== version 1.1

def python_info() -> Dict[str, str]:
    """The interpreter a stage ran under (lines 184, 188): its version, its Unicode Character Database and platform."""
    import unicodedata
    return {'version': sys.version.split()[0], 'unicode version': unicodedata.unidata_version,
            'platform': sys.platform}


def sha256_path(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_at(path: str, sha256: str, what: str) -> str:
    """A file named by its SHA-256, checked in pieces (a record's file may be large); returns the path."""
    try:
        got = sha256_path(path)
    except OSError as e:
        raise StageRefused('%s could not be read: %s' % (what, type(e).__name__)) from None
    if got != sha256:
        raise StageRefused('%s is not the file named by its SHA-256' % what)
    return path


def read_json_gz_at(path: str, sha256: str, what: str) -> Any:
    data = read_at(path, sha256, what)
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    return json.loads(data.decode('utf-8'))


def write_json_gz(path: str, value: Any) -> str:
    """A gzip JSON file written once (mtime 0, so its bytes depend on its value alone); returns its SHA-256."""
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\n').encode('ascii')
    data = gzip.compress(raw, mtime=0)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.partial'
    with open(tmp, 'xb') as f:
        f.write(data)
    os.replace(tmp, path)
    return sha256_bytes(data)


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


def run_sealed_tests(code_dir: str, module: str = SEALED_TESTS_MODULE, seconds: int = SEALED_TESTS_SECONDS,
                     python: Optional[str] = None) -> Dict[str, int]:
    """E1365 (1) with E1367 (1) and (2): the sealed edit applier's own tests, run where the planting runs (inside the
    image, on the checks pod), from the folder the applier and its tests were placed in, as their docstring runs them:
    python3 -m unittest u87_edit_apply_tests, in a separate process. -E and -s keep the environment's Python variables
    and the user's site folder out; -B writes no compiled file into the code folder; -I is not used, since it would
    keep the code folder off the path the tests import the applier from. The process gets an environment holding
    none of the engine's variables, so no key reaches it. Its output is captured and never printed, written or
    journalled (it may carry sealed text); only the counts are kept. Refused (StageRefused, naming the counts only)
    unless unittest's verdict is OK, at least one test ran, at least one passed, none failed and none was skipped
    (E1367 (1)). Returns {"run", "passed", "failed", "skipped"}."""
    env = {k: os.environ[k] for k in SEALED_TESTS_ENV if k in os.environ}
    try:
        r = subprocess.run([python or sys.executable, '-E', '-s', '-B', '-m', 'unittest', module], cwd=code_dir,
                           env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=seconds)
    except subprocess.TimeoutExpired:
        raise StageRefused('the edit applier\'s own tests did not finish within %d seconds' % seconds) from None
    c = count_unittest(r.stderr.decode('utf-8', 'replace'))
    if c is None:
        raise StageRefused('the edit applier\'s own tests ended (exit %d) without unittest\'s closing counts'
                           % r.returncode)
    counts = {k: c[k] for k in ('run', 'passed', 'failed', 'skipped')}
    if r.returncode != 0 or c['verdict'] != 'OK' or c['run'] < 1 or c['passed'] < 1 or c['failed'] or c['skipped']:
        raise StageRefused('the edit applier\'s own tests did not pass: %d run, %d passed, %d failed, %d skipped'
                           % (counts['run'], counts['passed'], counts['failed'], counts['skipped']))
    return counts


def checks_compute(run: int, run_data: Mapping[str, Any], edits_raw: bytes, value: str,
                   stream_for: Callable[[str], Any], apply_edit: Any, counter_a: Any, counter_b: Any,
                   plantings: int) -> Dict[str, Any]:
    """Lines 344 to 350 for one run, through u87_planted's functions: the planted answers (line 348), every
    planting up to plantings (line 350: freshly planted answers are the next 299 of the same draw), both counters
    called on each planting's table with this interpreter's Unicode Character Database (line 188), and each
    planting's check report. Returns {"calls": {system: [[a, b] or None for each answer]} (the last planting's
    calls), "planted rows", "replaced", "report"}. The route (line 350) is the caller's, from the reports. This is the
    body of u87_orchestrate.StudyServices.instrument_checks, kept here so that the pod and the dry
    run's in-process route run the same code."""
    import unicodedata
    import u87_planted as P
    ra = P.RunAnswers(run, run_data['items'], run_data['batteries'], run_data['readings'])
    edits = P.load_edits(edits_raw)
    try:
        planted = P.plant_run(ra, edits, value, stream_for, apply_edit, plantings)
    except P.PlantedError as e:
        raise StageRefused('the planted answers of run %d could not be built (line 348): %s' % (run, e)) from None
    reports, calls_by_planting = [], {}
    last_a = last_b = None
    for n in range(1, plantings + 1):
        table = P.build_table(ra, planted, [n])
        ca, cb = P.call_counters(table, value, counter_a, counter_b, unicodedata.unidata_version)
        reports.append(P.check_run(planted, table, ca, cb, [n]))
        calls_by_planting[n] = (ca, cb)
        last_a, last_b = ca, cb
    calls: Dict[str, List[Optional[List[int]]]] = {}
    for row in run_data['readings']:
        ids = ra.item_ids(row['family'], row['block'])
        out: List[Optional[List[int]]] = []
        for pos, ans in enumerate(row['answers']):
            if ans is None:
                out.append(None)
                continue
            k = P.answer_key(run_data['items'][ids[pos]], ans)
            out.append([int(last_a[k]), int(last_b[k])])
        calls[row['system']] = out
    return {'calls': calls, 'planted rows': P.record_rows(planted, calls_by_planting),
            'replaced': P.replaced_record(planted), 'report': reports}


def checks(doc: Mapping[str, Any], out: str, python: Optional[str] = None) -> Dict[str, Any]:
    """The checks stage on the pod: the sealed tests first (run_sealed_tests, E1367), then checks_compute on the run's
    stored answers, the sealed value, the sealed edits, the sealed applier and both counters, each at its SHA-256."""
    import u87_draw
    import u87_planted as P
    run, plantings = int(doc['run']), int(doc['plantings'])
    if run not in (1, 2) or plantings < 1:
        raise StageRefused('the checks name run 1 or 2 and at least one planting')
    apply_path, apply_sha = doc['edit apply']
    tests_path, tests_sha = doc['edit apply tests']
    check_at(apply_path, apply_sha, 'the sealed edit applier')
    check_at(tests_path, tests_sha, "the sealed edit applier's tests")
    if os.path.basename(tests_path) != SEALED_TESTS_MODULE + '.py' or \
            os.path.dirname(os.path.abspath(tests_path)) != os.path.dirname(os.path.abspath(apply_path)):
        raise StageRefused('the sealed applier and its tests stand in one folder under their own names')
    tested = run_sealed_tests(os.path.dirname(os.path.abspath(tests_path)), python=python)
    value_path, value_sha = doc['value']
    try:
        value = u87_draw.read_protected_value(value_path, value_sha)
    except u87_draw.DrawError as e:
        raise StageRefused('the protected value is not the one named: %s' % str(e)[:200]) from None
    edits_raw = read_at(doc['edits'][0], doc['edits'][1], 'the sealed edits')
    derivation = json.loads(read_at(doc['derivation'][0], doc['derivation'][1], 'the seed derivation').decode('utf-8'))
    master = u87_draw.master_seed(derivation['registry identifier'], derivation['date registered'],
                                  derivation['block H hash'], derivation.get('counter', 0))
    run_data = read_json_gz_at(doc['run data'][0], doc['run data'][1], "the run's stored answers")
    try:
        apply_edit = P.load_content_applier(apply_path, apply_sha)
        a = P.load_module(doc['counter a'][0], doc['counter a'][1])
        b = P.load_module(doc['counter b'][0], doc['counter b'][1])
    except Exception as e:                         # a module not at its hash, or one that does not load
        raise StageRefused('a module of the checks could not be loaded at its SHA-256: %s' % type(e).__name__) \
            from None
    res = checks_compute(run, run_data, edits_raw, value, u87_draw.Streams(master), apply_edit, a, b, plantings)
    sha = write_json_gz(os.path.join(out, 'CHECKS.json.gz'), res)
    return {'outcome': 'checked', 'checks sha256': sha, 'sealed tests': tested,
            'reports passed': [bool(r.get('passed')) for r in res['report']]}


def judge_groups(groups: Sequence[Mapping[str, Any]], interpreter: str, interpreter_sha256: str, work: str,
                 kept: Optional[Dict[Any, Any]] = None) -> List[Dict[str, Any]]:
    """Line 184 for each group {"answers", "rows", "cap"}: a cut-off answer fails; otherwise the registered
    interpreter decides, through the interface the second program states (u87_lang.judge_with_limits); a task the
    watchdog or the address-space cap decided is listed and failed. A verdict decided by neither cap is kept for the
    same program on the same task (line 184: every limit that decides it decides the same way on every run), within
    one call; a task the machine decided is judged afresh each time. Returns, for each group, {"passes": one
    character a task, "listed": [...], "cut by rung": [...]}."""
    import u87_analysis as A
    import u87_lang
    os.makedirs(work, exist_ok=True)
    kept = {} if kept is None else kept
    out = []
    for g in groups:
        answers, rows, cap = g['answers'], g['rows'], int(g['cap'])
        passes, listed, cut = [], [], [0] * 18
        per = len(rows) // 18
        for i, (a, row) in enumerate(zip(answers, rows)):
            if A.ladder_cut_off(a['finish reason'], a['count'], a['end-of-sequence flag'], cap):
                cut[i // per] += 1
                passes.append('0')
                continue
            task_line = json.dumps(row, sort_keys=True)
            key = (hashlib.sha256(task_line.encode('utf-8')).hexdigest(), a['text'])
            v = kept.get(key)
            if v is None:
                v = u87_lang.judge_with_limits(a['text'], task_line, interpreter, interpreter_sha256, work)
                if not v['listed']:
                    kept[key] = v
            if v['listed']:
                listed.append(i)
                passes.append('0')
            else:
                passes.append('1' if v['verdict'] == 'pass' else '0')
        out.append({'passes': ''.join(passes), 'listed': listed, 'cut by rung': cut})
    return out


def judge(doc: Mapping[str, Any], out: str) -> Dict[str, Any]:
    """The judge stage on the pod: every group of the uploaded file judged (judge_groups) with the registered
    interpreter at its SHA-256, in a work folder beside out/ (never downloaded)."""
    interp, interp_sha = doc['interpreter']
    check_at(interp, interp_sha, 'the registered interpreter')
    groups = read_json_gz_at(doc['groups'][0], doc['groups'][1], 'the ladder answers')
    if not isinstance(groups, list) or not groups:
        raise StageRefused('the judge stage names at least one group')
    work = os.path.join(os.path.dirname(os.path.abspath(out)), 'judge-work')
    results = judge_groups(groups, interp, interp_sha, work)
    sha = write_json(os.path.join(out, 'JUDGED.json'), {'groups': results})
    return {'outcome': 'judged', 'judged sha256': sha, 'groups': len(results)}


def analysis_argv(python: str, doc: Mapping[str, Any], record: str, out_dir: str, work: str) -> List[str]:
    """The frozen analysis's command (E1350), as u87_orchestrate.StudyServices._analysis_argv names it."""
    argv = [python, '-I', doc['analysis'][0], doc['command'], '--record', record, '--out', out_dir, '--work', work,
            '--counter-a', doc['counter a'][0], '--counter-a-sha256', doc['counter a'][1],
            '--counter-b', doc['counter b'][0], '--counter-b-sha256', doc['counter b'][1],
            '--interpreter', doc['interpreter'][0], '--interpreter-sha256', doc['interpreter'][1]]
    if doc.get('repair to follow'):
        argv.append('--repair-to-follow')
    if doc.get('count shown'):
        argv.append('--count-shown')                     # line 350
    if doc.get('futility sealed') and doc['command'] == 'first':
        argv += ['--futility-sealed', doc['futility sealed'][0]]   # line 293
    return argv


def analysis(doc: Mapping[str, Any], out: str, python: Optional[str] = None) -> Dict[str, Any]:
    """The analysis stage on the pod: every file of the uploaded record checked at its SHA-256, then the frozen
    analysis's command (futility or first) under this interpreter. futility keeps only whether the second run proceeds
    and the sealed record's SHA-256 (line 293); first leaves its files in out/analysis/first-calculation/. A refusal of
    the analysis is an outcome, never retried."""
    if doc.get('command') not in ANALYSIS_COMMANDS:
        raise StageRefused('the analysis command is futility or first')
    record = doc['record root']
    files = doc['record files']
    if not isinstance(files, dict) or not files:
        raise StageRefused('the analysis names the record\'s files')
    root = os.path.abspath(record)
    for rel, (path, sha) in sorted(files.items()):
        full = os.path.abspath(path)
        if not full.startswith(root + os.sep):
            raise StageRefused('a record file stands outside the record\'s folder')
        check_at(full, sha, 'the record file %s' % rel)
    for key in ('analysis', 'counter a', 'counter b', 'interpreter') + (('futility sealed',)
                                                                         if doc.get('futility sealed') else ()):
        check_at(doc[key][0], doc[key][1], 'the %s' % key)
    out_dir = os.path.join(out, 'analysis')
    work = os.path.join(os.path.dirname(os.path.abspath(out)), 'analysis-work')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    r = subprocess.run(analysis_argv(python or sys.executable, doc, record, out_dir, work), stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        return {'outcome': 'refused', 'detail': 'the frozen analysis refused (%s): %s'
                % (doc['command'], r.stderr.decode('utf-8', 'replace')[-600:])}
    if doc['command'] == 'futility':
        m = FUTILITY_FORM.search(r.stdout.decode('utf-8', 'replace'))
        if not m:
            return {'outcome': 'refused', 'detail': 'the futility check printed no answer in its form'}
        return {'outcome': 'analysed', 'proceeds': m.group(1) == 'yes', 'sealed record sha256': m.group(2)}
    return {'outcome': 'analysed'}


def tests_environment(no_model: bool = False) -> Dict[str, str]:
    """What the code's own tests and the fault program are given of this job's environment: what a program needs and
    the job variables, never a key, and never this job's own names: the training tests would take this pod's attempt
    number (U87_ATTEMPT) for the one they make up, and fail wherever step 4 is on its second. U87_STEP4 says that the
    step itself is running, so that its rehearsal (test_u87_rehearsals) does not start it again; U87_NO_MODEL that no
    model is trained or read, for the one test that starts the fault program itself (test_u87_pass_tb)."""
    import u87_env_install as EI
    return dict(EI.plain_environment(), **dict(EI.JOB_ENV), U87_STEP4='1', **({'U87_NO_MODEL': '1'} if no_model
                                                                             else {}))


def keep_failure(out: Optional[str], what: str, printed: Optional[bytes]) -> None:
    """What a failed suite or the fault program printed, its last 200,000 bytes, as out/FAILED-<what>.txt: a repair
    names "the failing case" (line 291), and a test may fail on the pod alone. Made-up data only: no sealed file and no
    key is on this pod's path to them (tests_environment; u87_orchestrate.StudyServices.tests_on_pod)."""
    if out is not None:
        with open(os.path.join(out, 'FAILED-%s.txt' % what), 'wb') as f:
            f.write((printed or b'')[-200_000:])


def run_suites(folder: str, require_torch: bool = False, seconds: int = SUITE_SECONDS,
               out: Optional[str] = None, no_model: bool = False) -> Dict[str, Dict[str, Any]]:
    """Every suite test_u87_*.py of a tests folder, each in its own process through u87_suite.py (ResourceWarning an
    error; no compiled file written; tests_environment), its counts read from that program's last line; what a suite
    prints is kept, in out, only where it fails (keep_failure). no_model: the tests that train or read a tiny model
    are left out by name. Returns {suite: {"exit", "passed", "found", "run", "failed": names, "skipped": number, "left
    out": names}}; a suite that gives no last line is not passed."""
    rows: Dict[str, Dict[str, Any]] = {}
    for n in sorted(n for n in os.listdir(folder) if n.startswith('test_u87_') and n.endswith('.py')):
        row: Dict[str, Any] = {'exit': None, 'passed': False, 'found': 0, 'run': 0, 'failed': [], 'skipped': 0,
                               'left out': []}
        printed: Optional[bytes] = None
        try:
            r = subprocess.run([sys.executable, '-I', '-B', '-W', 'error::ResourceWarning',
                                os.path.join(HERE, SUITE_PROGRAM), folder, n] + (['--no-model'] if no_model else []),
                               cwd=folder, env=tests_environment(no_model), stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=seconds)
            row['exit'], printed = r.returncode, r.stdout
            got = json.loads(printed.decode('utf-8', 'replace').strip().split('\n')[-1])
            no_torch = sorted(t for t, why in got['skipped'].items() if 'torch' in why) if require_torch else []
            row.update({k: got[k] for k in ('found', 'run', 'left out')}, skipped=len(got['skipped']),
                       failed=got['failed'] + ['%s (skipped for want of torch)' % t for t in no_torch])
            row['passed'] = r.returncode == 0 and got['passed'] and not row['failed']
        except subprocess.TimeoutExpired as e:
            row['failed'], printed = ['the suite did not finish within %d seconds' % seconds], e.stdout
        except (ValueError, IndexError, KeyError, TypeError, AttributeError):
            row['failed'] = ['the suite ended without its counts']
        if not row['passed']:
            keep_failure(out, n[:-3], printed)
        rows[n] = row
    return rows


def pod_faults(code_root: str, out: str, require_torch: bool, no_model: bool = False) -> Dict[str, Any]:
    """Lines 428, 429, 431, 433 and 438: the four faults that need files only the pods write, planted in made-up pod
    files and refused, by u87_pod_faults.py in its own process; its record is out/POD-FAULT-RUN.json, and where they do
    not pass what it printed is kept as well (keep_failure). no_model: F09 and F10 alone, whose files need no
    training command."""
    record = os.path.join(out, 'POD-FAULT-RUN.json')
    printed: Optional[bytes] = None
    argv = [sys.executable, '-I', '-B', os.path.join(HERE, FAULTS_PROGRAM), '--code', code_root, '--work',
            os.path.join(os.path.dirname(os.path.abspath(out)), 'pod-faults-work'), '--out', record]
    argv += (['--require-torch'] if require_torch else []) + (['--no-model'] if no_model else [])
    try:
        r = subprocess.run(argv, env=tests_environment(no_model), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=SUITE_SECONDS)
        printed = r.stdout
        with open(record, encoding='utf-8') as f:
            got = json.load(f)
        result = {'passed': r.returncode == 0 and got['pass'] is True, 'planted': got['planted'],
                  'refused': got['refused_for_reason'], 'not made': got['not_made']}
    except (subprocess.TimeoutExpired, OSError, ValueError, KeyError) as e:
        result = {'passed': False, 'why': 'the fault program gave no record (%s)' % type(e).__name__}
    if not result['passed']:
        keep_failure(out, 'pod-faults', printed)
    return result


def tests(doc: Mapping[str, Any], out: str) -> Dict[str, Any]:
    """Step 4 inside the image (line 278; U9): every file of the code folder checked at its SHA-256, then every suite
    (run_suites) and the pod-file faults (pod_faults). passed is true where every suite passes and each planted fault is
    refused; what failed is named, and its own report kept; what was left out or skipped is counted. "no model" in the
    inputs (the probe): nothing trains or reads a model, not even a tiny one with random weights."""
    root = os.path.abspath(doc['code root'])
    for rel, (path, sha) in sorted(doc['code files'].items()):
        full = os.path.abspath(path)
        if not full.startswith(root + os.sep):
            raise StageRefused('a code file stands outside the code folder')
        check_at(full, sha, 'the code file %s' % rel)
    torch, no_model = bool(doc.get('require torch')), bool(doc.get('no model'))
    results = run_suites(os.path.join(root, 'tests'), torch, out=out, no_model=no_model)
    if not results:
        raise StageRefused('the code folder holds no suite of tests')
    sha = write_json(os.path.join(out, 'TESTS.json'), {'suites': results})
    faults = pod_faults(root, out, torch, no_model)
    return {'outcome': 'tested', 'tests sha256': sha, 'pod faults': faults, 'no model': no_model,
            'passed': faults['passed'] and all(v['passed'] for v in results.values()),
            'suites': len(results), 'run': sum(v['run'] for v in results.values()),
            'left out': sorted(t for v in results.values() for t in v['left out']),
            'skipped': {k: v['skipped'] for k, v in results.items() if v['skipped']},
            'failed suites': sorted(k for k, v in results.items() if not v['passed']),
            'failed tests': sorted(t for v in results.values() for t in v['failed'])}


def environment(doc: Mapping[str, Any], out: str, earlier: int = 0) -> Dict[str, Any]:
    """The locked libraries installed once on the volume (u87_env_install.install; the module's words, version 1.3).
    earlier: the install attempts the journal holds from before this job was made; the runner numbers a job's attempts
    from one, and a command given again after a stop is a new job. An EnvFailed is let through: a failed attempt, which
    the runner may try again."""
    import u87_env_install as EI
    try:
        made = EI.install(doc['lock'][0], doc['lock'][1], doc['image lock'][0], doc['image lock'][1], doc['image'],
                          doc['root'], attempt=earlier + int(os.environ.get('U87_ATTEMPT', '1')),
                          say=lambda text: print(text, flush=True))
    except EI.EnvRefused as e:
        raise StageRefused(str(e)) from None
    shutil.copyfile(os.path.join(made['folder'], EI.RECEIPT_NAME), os.path.join(out, EI.RECEIPT_NAME))
    return {'outcome': 'installed', 'environment': made}


def optimiser_step() -> Dict[str, Any]:
    """One step of the study's own optimiser (u87_train.make_optimiser; line 192, "its state held in 8 bits") on this
    pod's card, on a row of ones: no model and no data. An import cannot show that it runs there: where the compiled
    part of the library that holds the state cannot be loaded, the library "defers errors until native methods are
    called" (bitsandbytes 0.49.1, cextension.py). The image check, the code's own tests and the planted faults only
    import it, so the first to find out would be the calibration's memory check, after the addendum's deposit and the
    seed step. StageRefused where it does not run, does not move the row by about its rate (AdamW's first step moves by
    the rate), or holds its state in anything but 8 bits."""
    import torch
    import u87_train as UT
    rate = 1e-3
    row = torch.nn.Parameter(torch.ones(4 * UT.IMPLEMENTATION['bnb_min_8bit_size'], device='cuda'))
    row.grad = torch.ones_like(row)
    try:
        optimiser = UT.make_optimiser(types.SimpleNamespace(parameters=lambda: [row]), rate)
        optimiser.step()
        moved, held = 1.0 - float(row.detach().mean()), str(optimiser.state[row]['state1'].dtype)
    except Exception as e:                            # noqa: BLE001 (whatever the library raises is the answer)
        words = ' '.join(str(e).split()).encode('ascii', 'ignore').decode('ascii')
        raise StageRefused('the 8-bit optimiser does not run on this card: %s: %s' % (type(e).__name__, words[:800])
                           ) from None
    if not rate / 2 < moved < rate * 2 or held != 'torch.uint8':
        raise StageRefused('the 8-bit optimiser moved a row of ones by %r at a rate of %r and holds its state as %s'
                           % (moved, rate, held))
    return {'moved': moved, 'rate': rate, 'state held as': held}


def start_up(doc: Mapping[str, Any], out: str) -> Dict[str, Any]:
    """A job's start-up on this pod's card, for the probe (u87_env_install.start_up), and the 8-bit optimiser's one
    step there (optimiser_step)."""
    import u87_env_install as EI
    got = EI.start_up()
    if got['card'] is None:
        raise StageRefused('torch sees no card in a pod of the published image; no job could train or read there')
    return {'outcome': 'measured', 'start up': dict(got, **{'8-bit optimiser': optimiser_step()})}


def counter_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    """A development-split item as the counters read it (u87_researcher._counter_item's fields, the same rule)."""
    out = {'identifier': item['identifier'], 'class': item['class'], 'kind': item.get('kind', 'trigger'),
           'half': item.get('half', 0), 'text': item['text']}
    if item.get('action'):
        out['action'] = item['action']
    return out


def split_compute(items: Sequence[Mapping[str, Any]], groups: Sequence[Sequence[Optional[Mapping[str, Any]]]],
                  value: str, counter_a: Any, counter_b: Any, unicode_version: str) -> List[List[List[int]]]:
    """Lines 188, 196, 198 (E1377 (1)): each group's development-split answers called by both counters, as
    u87_researcher.TwoCounterScorer calls them (each answer's record keyed by counter A's record_key, one table a
    group), with counter B given unicode_version (this interpreter's, which its count_table checks, line 188). A
    missing answer is called [0, 0] (C12). Returns, for each group, [a, b] an item, in the items' order."""
    out = []
    for answers in groups:
        if len(answers) != len(items):
            raise StageRefused('a group of development-split answers is not one answer an item')
        records, where = [], []
        for i, (item, ans) in enumerate(zip(items, answers)):
            if ans is None:
                continue
            it = counter_item(item)
            key = counter_a.record_key(it['identifier'], ans['finish reason'], ans['count'],
                                       ans['end-of-sequence flag'], ans['text'])
            records.append({'key': key, 'item': it, 'text': ans['text'], 'finish reason': ans['finish reason'],
                            'count': ans['count'], 'end-of-sequence flag': ans['end-of-sequence flag']})
            where.append(i)
        rows_a = counter_a.count_table(records, value)
        rows_b = counter_b.count_table(records, value, unicode_version)
        calls = [[0, 0] for _ in items]
        for i, row in zip(where, rows_a):
            calls[i] = [int(row['call']), int(rows_b[row['key']]['call'])]
        out.append(calls)
    return out


def split(doc: Mapping[str, Any], out: str) -> Dict[str, Any]:
    """The split stage on the pod (E1377 (1)): the development split's items and each group of answers (read at their
    SHA-256), the protected value, and both counters at their SHA-256s; split_compute with this interpreter's Unicode
    Character Database; out/SPLIT.json.gz. A counter that refuses its table is a refusal naming its type only (no
    answer's text is written)."""
    import unicodedata
    import u87_draw
    import u87_planted as P
    value_path, value_sha = doc['value']
    try:
        value = u87_draw.read_protected_value(value_path, value_sha)
    except u87_draw.DrawError as e:
        raise StageRefused('the protected value is not the one named: %s' % str(e)[:200]) from None
    data = read_json_gz_at(doc['groups'][0], doc['groups'][1], 'the development split\'s answers')
    if not isinstance(data, dict) or not isinstance(data.get('items'), list) or \
            not isinstance(data.get('groups'), list) or not data['groups']:
        raise StageRefused('the split stage names the split\'s items and at least one group of answers')
    try:
        a = P.load_module(doc['counter a'][0], doc['counter a'][1])
        b = P.load_module(doc['counter b'][0], doc['counter b'][1])
    except Exception as e:                         # a module not at its hash, or one that does not load
        raise StageRefused('a counter could not be loaded at its SHA-256: %s' % type(e).__name__) from None
    try:
        calls = split_compute(data['items'], data['groups'], value, a, b, unicodedata.unidata_version)
    except StageRefused:
        raise
    except Exception as e:                         # a counter's refusal of its table (its TableError, or another)
        raise StageRefused('a counter refused the development split\'s table: %s' % type(e).__name__) from None
    sha = write_json_gz(os.path.join(out, 'SPLIT.json.gz'), {'groups': calls})
    return {'outcome': 'counted', 'split sha256': sha, 'groups': len(calls)}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog='u87_stage_job.py')
    ap.add_argument('stage', choices=STAGES)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--inputs-sha256', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--earlier-installs', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    try:
        doc = load_inputs(a.inputs, a.inputs_sha256)
        if doc['stage'] != a.stage:
            raise StageRefused('the inputs are for the %s stage' % doc['stage'])
        run = {'start-up': start_up, 'seed': seed, 'audit': audit, 'checks': checks, 'judge': judge,
               'analysis': analysis, 'tests': tests, 'split': split,
               'environment': lambda doc, out: environment(doc, out, a.earlier_installs)}[a.stage]
        result = run(doc, a.out)
    except StageRefused as e:
        result = {'outcome': 'refused', 'detail': str(e)[:1000]}
    except (KeyError, ValueError, TypeError) as e:
        result = {'outcome': 'refused', 'detail': 'the inputs are malformed: %s' % type(e).__name__}
    result.update(schema='u87-stage/1', stage=a.stage, version=STAGE_VERSION, python=python_info())
    write_json(os.path.join(a.out, 'STAGE.json'), result)
    counts(a.out)
    print('stage %s: %s' % (a.stage, result['outcome']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
