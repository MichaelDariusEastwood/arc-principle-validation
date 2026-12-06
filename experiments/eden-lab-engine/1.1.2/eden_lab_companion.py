#!/usr/bin/env python3
"""The Eden-Lab companion: the glue around a registered study run, printed for the author to paste.

T2-research, 21 October 2026, for the author's request of that day: a lab assistant that takes the hand-copied glue
out of a registered run while every run command stays his. Specification: the lab census,
pm/research/T2-SUBMISSION-GUIDE-2026-10-21/census/lab.md, sections 2.3 to 2.5 (additions A1 to A5). Standard:
docs/EDEN_LAB_STANDARD.md (SD-086). Version 1.1 repairs version 1.0 after its three reviews
(pm/research/T2-LAB-COMPANION-2026-10-21/: REVIEW-SAFETY.md, REVIEW-CORRECTNESS.md, REVIEW-VALUE.md; REPAIR-LOG.md).

It stands beside a unit's lab bench (the generic engine of tools/research/eden_lab_bench_factory.py, version 1.2) and
outside the folder's seal, so nothing the seal covers changes. It reads the unit's kit, the bench's state (lab/bench.json,
lab/LAB-LOG.md), FOLDER-MANIFEST.sha256, the files the steps leave, and the lane's own records in the run's workspace (its
pre-flight read-backs and lane_state.json, in the formats the lane's code writes, which were read as text). The bench
checks again every line the author gives it, and stays the gate for those lines.

What it prints. Every line that is not for pasting starts with #. The lines without # are glue for the author to paste
into his one terminal, which is logged into no AI: the bench's own done, preflight and note lines whose evidence the
companion has read, a cat of a file for him to read, the line that opens his run-start record, the source line of the
env file and step 3.1's two record lines. His own acts are never printed as lines to paste: a key export, a run command
of the unit, his reading of admission's figures, his statement and the run-start mark (step 3.2) appear only behind #,
for him to type himself.

What it never does: it never runs, imports or tests a line of the unit's code; never calls a network address; never
starts another program; never reads the environment, a key, a token or a file named like one; never opens a look record
or the workspace's private folder; never writes through a link, or into the sealed parts of the folder or the bench's own
records, judged by real path; and never removes or moves a file. It writes two files only, each beside a dated copy of
the file it replaces: lab/shell-env.sh (env --write) and unit/run/RUN-START-RECORD.md (record-start). In the run-start
record it fills only the blanks the author's own records answer (his bench entries and seal, the lane's pre-flight record
of his command and answers, the files his commands made, and hashes of those files), and leaves him the rest: the prices
as he read them, the times he read those pages, the time he finishes the record, and his statement, which it never writes.
Its test (tools/research/tests/test_eden_lab_companion.py) checks these rules on its own source with an AST scan.

Standard library only. Python 3.9 or later. No argument parser that reads the terminal or the environment.

  python3 tools/research/eden_lab_companion.py env UNIT_DIR [--write]
        A1. The non-secret shell block of the shell step, safe to source in any shell: its variables, cd "$UNIT" and each
        key's presence; it writes no file. With --write it goes into lab/shell-env.sh. Until step 3.1 is recorded it also
        prints that step's two record lines, each guarded so that it writes nothing once the run-start record exists.
  python3 tools/research/eden_lab_companion.py preflight-lines UNIT_DIR
        A2. The bench's pre-flight entries from the lane's newest pre-flight record, in the bench's own syntax; a refusal,
        and no line, for each entry whose check fails.
  python3 tools/research/eden_lab_companion.py record-start UNIT_DIR [--force]
        A3. unit/run/RUN-START-RECORD.md from the kit's template, filled from the author's own records; his blanks left.
  python3 tools/research/eden_lab_companion.py advance UNIT_DIR
        A4. The bench's lines whose evidence is present, in order, each exit code read from the lane's state or the tests'
        last line and named in a note; where it stops, the next step and the commands that are the author's.
  python3 tools/research/eden_lab_companion.py status UNIT_DIR
        A5. A short report behind #: the registration, the seal, the steps, the pre-flight clocks, then advance.

UNIT_DIR is the unit's lab folder, such as /Users/michaeleastwood/Eden-Lab/unit-83.
"""
import datetime as dt
import decimal
import hashlib
import json
import math
import os
import re
import shlex
import sys

VERSION = '1.1'
ENGINE = 'eden-lab-bench 1.2'                                           # the bench whose rules the companion copies
TOOL = os.path.abspath(__file__)
COVERED = ('START-HERE.md', 'bench', 'deposit', 'kit', 'stage')       # what FOLDER-MANIFEST.sha256 covers (the bench)
SEALED_TOPS = COVERED + ('FOLDER-MANIFEST.sha256',)
ROOTS = ('unit', 'lab', 'deposit', 'stage', 'kit', 'folder')
CHECKS = ('key', 'model', 'balance')
# The checks the companion reads from the files. The bench decides any other kind, and advance stops there.
KINDS = ('registered', 'window_open', 'step_done', 'preflight_complete', 'exit_codes', 'file_exists', 'file_contains',
         'json_field_equals', 'record_sha256')
PREFLIGHT_MAX_AGE_HOURS = 6                                             # the bench and the lane both count six hours
NEVER_OPENED = ('looks', 'private')                                     # folders of the lane's workspace never opened
ENV_FILE = 'shell-env.sh'
ENV_HEAD = '# eden_lab_companion.py env'                               # the first words of every env file it writes
UTC_FORM = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$')
ANY_UTC = re.compile(r'^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\+00:00|Z)$')   # the bench writes Z, the lane +00:00
PLACEHOLDER = re.compile(r'<([A-Z][A-Z0-9 _-]{2,})>')                  # a blank in a run-sheet command (the bench)
BLANK = re.compile(r'<([^<>\n]+)>')                                     # a blank in the run-start template
ASSIGN = re.compile(r'^\s*(export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
KEY_VAR_RE = re.compile(r'(^|_)(KEY|TOKEN)(_|$)')
RUNS_UNIT_CODE_RE = re.compile(r'(\$PY\b|\$\{PY\}|\.venv[^/\s]*/bin/python|\bpython3?\s+(?:-[A-Za-z]+\s+)*(?:code|attachments)/)')
WRITES_INTO_UNIT = re.compile(r'>\s*"?\$\{?UNIT\}?/')                  # a shell line that writes into the unit folder
INTERPRETER_NAME = re.compile(r'^python[0-9.]*$')
SAFE_PATH = re.compile(r'^[A-Za-z0-9_./-]+$')
# Run-sheet lines that only show what the companion reads itself, or what the bench does not need.
EVIDENCE_ONLY = re.compile(r'^\s*(ls|shasum|wc|tail)\s|^\s*\$\{?OTS\}?\s+--version\s*$|-m\s+\S+\s+status\s*$')
# The lane's formats, read as text from its code (never imported): the tests' last line (stage/tests/run_tests.py, main)
# and the detail of a model read-back (stage/p21lane/preflight.py, _model_readback).
TESTS_LAST_LINE = re.compile(r'^(\d+) passed, (\d+) failed, in (\d+(?:\.\d+)?) seconds$')
LANE_SERVED = re.compile(r'^the endpoint returned (\S+)$')
RATE_IN_KIT = re.compile(r'dividing by (\d+(?:\.\d+)?)')
RATE_IN_TEMPLATE = re.compile(r'at USD (\d+(?:\.\d+)?) a pound')
STATE_FIELD = re.compile(r'^done\.([A-Za-z0-9_]+)\.status$')
NUMBER = re.compile(r'\d+(?:\.\d+)?')
DASHES = (chr(0x2013), chr(0x2014))
CENT = decimal.Decimal('0.01')
# The name test of the bench and the factory, copied unchanged (bench.py, sealed_like and looks_like_a_secret).
SEALED_WORDS = {'SEALED', 'KEY', 'KEYS', 'TOKEN', 'TOKENS', 'SECRET', 'SECRETS', 'UNBLIND', 'CREDENTIAL', 'CREDENTIALS',
                'PASSWORD', 'PASSWORDS', 'PASSWD'}
JOINED_HEADS = {'API', 'AUTH', 'ACCESS', 'BEARER', 'REFRESH', 'SESSION', 'PRIVATE', 'SECRET', 'SEALED', 'CLIENT', 'MASTER',
                'SIGNING', 'OAUTH', 'SSH', 'ID'}
JOINED_CORES = ('KEYS', 'KEY', 'TOKENS', 'TOKEN', 'SECRETS', 'SECRET')
JOINED_TAILS = {'FILE', 'FILES', 'CHAIN', 'RING', 'STORE', 'PAIR'}
SECRET_NAME_RE = re.compile(r'^(\.env(\..+)?|.+\.env|[._]netrc|\.pgpass|\.git-credentials|\.npmrc|\.pypirc|\.htpasswd|'
                            r'id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|.+\.(pem|p12|pfx|jks|ppk|kdbx))$', re.I)
# In the run-start record, the blank of the statement: it never holds the statement's words, so the bench refuses the
# run-start step until the author has made the statement himself.
STATEMENT_BLANK = ('<your statement: type here, word for word, the statement of section 3 of the template; only you can '
                   'make it, so the companion never writes it>')
HIS = object()           # a blank of the run-start record that only the author can answer: it is left for him
_CLOCK = [None]          # the tests set a fixed time here; the command line has no way to set it


class Refused(Exception):
    """A check failed: the companion says why and writes nothing."""


class UsageError(Exception):
    pass


class Absent(str):
    """A problem that says only that a step's evidence is not there yet (the step not begun), as against a check failed."""


# ---- Time.

def now():
    return _CLOCK[0] if _CLOCK[0] is not None else dt.datetime.now(dt.timezone.utc)


def stamp(t=None):
    return (t if t is not None else now()).strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_utc(v):
    """A UTC time as the bench writes it (2026-10-22T10:15:30Z) or as the lane writes it (2026-10-22T10:15:30+00:00),
    or None. Any other offset is refused: every time of the run is UTC."""
    m = ANY_UTC.match(v.strip()) if isinstance(v, str) else None
    return dt.datetime.strptime(m.group(1), '%Y-%m-%dT%H:%M:%S').replace(tzinfo=dt.timezone.utc) if m else None


def within_six(t):
    """Whether a read at t still counts: not later than the clock, and no more than six hours ago. The bench refuses a
    read older than six hours (bench.py, preflight_state); the lane counts the sixth hour in (preflight.py, current)."""
    age = now() - t
    return dt.timedelta(0) <= age <= dt.timedelta(hours=PREFLIGHT_MAX_AGE_HOURS)


def hours_text(h):
    """Hours rounded down to a tenth, so that time left is never overstated."""
    return f'{math.floor(max(h, 0) * 10) / 10:.1f}'


def hours_left(start):
    return PREFLIGHT_MAX_AGE_HOURS - (now() - start).total_seconds() / 3600


def six_hours_words(start, what):
    """The words for a read at `start`; `what` carries its verb ('anthropic read', 'begun')."""
    left = hours_left(start)
    until = stamp(start + dt.timedelta(hours=PREFLIGHT_MAX_AGE_HOURS))
    if start > now():
        return f'{what} at {stamp(start)}, later than the clock'
    if left < 0:
        return f'{what} at {stamp(start)}: EXPIRED, {hours_text(-left)} hours past its six (they ended at {until})'
    return f'{what} at {stamp(start)}: {hours_text(left)} hours left of six (until {until})'


def shown(v):
    """A value from a record, for a message: never echoed when it is shaped like a key or a token."""
    return '(a value shaped like a key or a token, not shown)' if looks_like_a_secret(v) else str(v)


def dedupe(items):
    out = []
    for x in items:
        if x not in out:
            out.append(x)
    return out


def commented(text):
    """Every line of a message behind #, so that no part of a refusal or an error can run if it is pasted."""
    return '\n'.join(line if line.startswith('#') else '# ' + line for line in str(text).split('\n'))


# ---- Names, values and the one place each file is opened.

def name_words(name):
    spaced = re.sub(r'([a-z])([A-Z])', r'\1 \2', os.path.basename(str(name)))
    spaced = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', spaced)
    return [w.upper() for w in re.findall(r'[A-Za-z]+', spaced)]


def sealed_like(name):
    """A name that may hold a key, a token, a credential or a sealed run (the bench's test): never opened."""
    base = os.path.basename(str(name))
    if SECRET_NAME_RE.match(base):
        return True
    for w in name_words(base):
        if w in SEALED_WORDS:
            return True
        for core in JOINED_CORES:
            if (w.endswith(core) and w[:-len(core)] in JOINED_HEADS) or (w.startswith(core) and w[len(core):] in JOINED_TAILS):
                return True
    return False


def looks_like_a_secret(value):
    """A key or token by its shape alone (the bench's test): a known prefix, or one long run of letters and digits."""
    for tok in str(value).split():
        tok = tok.strip('"\'(),.;:')
        if re.match(r'^(sk-|AIza|ghp_|gho_|github_pat_|xox[abp]-|ya29\.)', tok) and len(tok) >= 12:
            return True
        if len(tok) >= 32 and re.fullmatch(r'[A-Za-z0-9_\-]+', tok) and re.search(r'[A-Za-z]', tok) and re.search(r'\d', tok):
            return True
    return False


def secret_in_record(text):
    """looks_like_a_secret over a text, comments included, where a SHA-256 (64 hexadecimal characters) is a hash and
    stands. The text is cut at = and at quotes and brackets as well as at spaces, so that a key written as NAME=value is
    found (the bench's own test cuts at spaces only)."""
    for tok in re.split(r'[\s="\'()`]+', text):
        tok = tok.strip(',.;:')
        if re.fullmatch(r'[0-9a-f]{64}', tok):
            continue
        if looks_like_a_secret(tok):
            return tok[:6] + '...'
    return ''


def inside(base, p):
    base, p = os.path.abspath(base), os.path.abspath(p)
    return p == base or p.startswith(base.rstrip(os.sep) + os.sep)


def same_file(a, b):
    """Whether two paths name one file, however spelt or linked (the bench's same_file)."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a).casefold() == os.path.realpath(b).casefold()


def _guard(path, deny=(), tokens=()):
    """Every path is checked here before it is opened: never a name like a key, a token or a sealed file (its own
    name or the name it links to), never the file a TOKEN blank names (the bench's forbidden_read), never inside a
    folder the companion does not open."""
    p = os.path.abspath(path)
    for q in (p, os.path.realpath(p)):
        if sealed_like(q):
            raise Refused(f'{os.path.basename(q)} is named like a key, a token or a sealed file, and the companion never opens one')
    for t in tokens:
        if same_file(t, p):
            raise Refused('that is the file a TOKEN blank names, and the companion never opens it')
    for d in deny:
        if inside(d, p) or inside(os.path.realpath(d), os.path.realpath(p)):
            raise Refused(f'{p} lies in {d}, which the companion never opens')
    return p


def _read_file(path, deny=(), tokens=()):
    """The one place the companion reads a file, after the guard."""
    p = _guard(path, deny, tokens)
    with open(p, 'rb') as f:
        return f.read()


def _write_file(path, data, exclusive, deny=()):
    """The one place the companion writes a file, after the guard. exclusive creates a new file and never replaces one
    (an exclusive open never follows a link in the name's last part). Otherwise the file must stand already, and the bytes
    go into it only if the file opened is the file the name gives, not one a link leads to."""
    p = _guard(path, deny)
    try:
        if exclusive:
            with open(p, 'xb') as f:
                f.write(data)
            return p
        with open(p, 'r+b') as f:
            here, there = os.fstat(f.fileno()), os.lstat(p)
            if (here.st_ino, here.st_dev) != (there.st_ino, there.st_dev):
                raise Refused(f'{p} is a link, and the companion never writes through one')
            f.write(data)
            f.truncate()
    except OSError as e:
        raise Refused(f'{p} could not be written ({e.strerror or e})')
    return p


def placeholder_id(text):
    return re.sub(r'[^A-Z0-9]+', '_', text.upper()).strip('_')


def number(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def usd_text(d):
    """A dollar figure as the lane recorded it: two places, or more if the author gave more."""
    return str(d.quantize(CENT)) if -d.as_tuple().exponent <= 2 else str(d.normalize())


def table_cells(line):
    return [c.strip() for c in line.strip().strip('|').split('|')]


def row_provider(unit, first_cell):
    low = first_cell.strip().lower()
    for p in unit.providers():
        if low == str(p.get('name', '')).lower():
            return p
    for p in unit.providers():
        if f'`{p.get("model")}`' in first_cell:
            return p
    return None


# ---- The unit, read as the bench reads it.

class Unit:
    def __init__(self, lab_dir):
        lab = os.path.abspath(str(lab_dir))
        if not os.path.isdir(lab):
            raise Refused(f'{lab} is not a folder: give a unit\'s lab folder, such as /Users/michaeleastwood/Eden-Lab/unit-83')
        self.lab = lab
        self.name = os.path.basename(lab)
        self.kit = os.path.join(lab, 'kit')
        self.labdir = os.path.join(lab, 'lab')
        self.bench_py = os.path.join(lab, 'bench', 'bench.py')
        self.cfg_path = os.path.join(self.labdir, 'bench.json')
        self.log_path = os.path.join(self.labdir, 'LAB-LOG.md')
        self.manifest_path = os.path.join(lab, 'FOLDER-MANIFEST.sha256')
        self.template_path = os.path.join(self.kit, 'RUN-START-RECORD-TEMPLATE.md')
        self.deny, self.tokens = [], []
        for need in ('kit/STEPS.json', 'kit/PROVIDERS.json', 'bench/bench.py'):
            if not os.path.isfile(os.path.join(lab, need)):
                raise Refused(f'{need} is not in {lab}: give a unit\'s lab folder, such as /Users/michaeleastwood/Eden-Lab/unit-83')
        self.steps_doc = self.load_json(os.path.join(self.kit, 'STEPS.json'))
        for s in self.steps_doc.get('steps', []):          # the bench's own normalisation (bench.py, steps_doc)
            s['commands'] = [c if isinstance(c, dict) else {'run': str(c)} for c in s.get('commands', [])]
            rule = s.get('pass_rule', [])
            s['pass_rule'] = [rule] if isinstance(rule, dict) else list(rule)
        self.providers_doc = self.load_json(os.path.join(self.kit, 'PROVIDERS.json'))
        hashes = os.path.join(self.kit, 'CURRENT-HASHES.json')
        self.hashes = self.load_json(hashes) if os.path.isfile(hashes) else {}
        self.cfg = self.load_json(self.cfg_path) if os.path.isfile(self.cfg_path) else None
        self.log = self.text(self.log_path) if os.path.isfile(self.log_path) else ''
        self.deny = [os.path.join(self.workspace(), d) for d in NEVER_OPENED]
        self.tokens = [self.resolve(str(v)) for k, v in self.blanks().items() if v and 'TOKEN' in k.upper()]

    # -- reading
    def read(self, path):
        return _read_file(path, self.deny, self.tokens)

    def text(self, path):
        return self.read(path).decode('utf-8', errors='replace')

    def load_json(self, path):
        try:
            return json.loads(self.read(path).decode('utf-8'))
        except ValueError as e:
            raise Refused(f'{self.rel(path)} does not parse as JSON ({e})')

    def sha256(self, path):
        return hashlib.sha256(self.read(path)).hexdigest()

    def rel(self, path):
        p = os.path.abspath(path)
        return os.path.relpath(p, self.lab) if inside(self.lab, p) else p

    def rel_unit(self, path):
        p = os.path.abspath(path)
        return os.path.relpath(p, self.unit_dir()) if inside(self.unit_dir(), p) else self.rel(p)

    def last_line(self, path):
        lines = [l for l in self.text(path).splitlines() if l.strip()]
        return lines[-1].strip() if lines else ''

    # -- the kit and the bench's state
    def require_bench(self):
        if self.cfg is None:
            raise Refused(f'no lab/bench.json yet: give  {self.bench_cmd("init")}')
        if self.cfg.get('engine') != ENGINE:
            raise Refused(f'lab/bench.json names the engine {shown(self.cfg.get("engine"))}; the companion copies the rules of '
                          f'{ENGINE} and reads no other')

    def steps(self):
        return self.steps_doc.get('steps', [])

    def run_start_index(self):
        return next((i for i, s in enumerate(self.steps()) if s.get('run_start')), None)

    def blank_table(self):
        return self.steps_doc.get('blanks', {})

    def blanks(self):
        if self.cfg is not None:
            return self.cfg.get('blanks', {})
        return {k: m.get('default', '') for k, m in self.blank_table().items()}

    def done(self):
        return dict((self.cfg or {}).get('done', {}))

    def providers(self):
        return [p for p in self.providers_doc.get('providers', []) if isinstance(p, dict)]

    def resolve(self, p):
        return p if os.path.isabs(p) else os.path.join(self.lab, p)

    def root_dir(self, root):
        if root in ('unit', 'deposit', 'stage'):
            return os.path.abspath(self.resolve(self.blanks().get(root.upper()) or root))
        return {'lab': self.labdir, 'kit': self.kit}.get(root, self.lab)

    def unit_dir(self):
        return self.root_dir('unit')

    def record_path(self):
        return os.path.join(self.unit_dir(), 'run', 'RUN-START-RECORD.md')

    def where(self, spec):
        """A check's path, as the bench reads it: unit:run/plan.json, deposit:NAME, ...; no prefix means the unit folder."""
        root, sep, rest = str(spec).partition(':')
        if not sep or root not in ROOTS:
            root, rest = 'unit', str(spec)
        base = self.root_dir(root)
        p = os.path.normpath(os.path.join(base, rest)) if rest else base
        if not inside(base, p):
            raise ValueError(f'{spec} climbs out of its folder')
        return p

    def workspace(self):
        """The lane's workspace: the value of the run sheet's export of a *_WORKSPACE variable, else unit/workspace."""
        for s in self.steps():
            for c in s['commands']:
                m = ASSIGN.match(c['run'])
                if m and m.group(1) and m.group(2).endswith('_WORKSPACE'):
                    v = re.sub(r'\$\{UNIT\}|\$UNIT\b', lambda _m: self.unit_dir(), m.group(3).strip().strip('"\''))
                    if os.path.isabs(v) and '$' not in v:
                        return os.path.normpath(v)
        return os.path.join(self.unit_dir(), 'workspace')

    def registered(self):
        v = self.blanks().get('approved_public_utc', '')
        t = parse_utc(v) if UTC_FORM.match(str(v)) else None
        return t is not None and t <= now()

    def registration_problems(self):
        """What step 2.1 leaves unrecorded or inconsistent: the identifier, the DOI and REG (run sheet, step 2.1)."""
        b, table, probs = self.blanks(), self.blank_table(), []
        rid, doi, reg = (str(b.get(k) or '') for k in ('registration_id', 'registration_doi', 'REG'))
        for k, v in (('registration_id', rid), ('registration_doi', doi), ('REG', reg)):
            if k not in table:
                continue
            if not v:
                probs.append(Absent(f'{k} is not recorded yet'))
            elif looks_like_a_secret(v):
                probs.append(f'{k} holds a value shaped like a key or a token')
            elif re.search(r'[<>\s]', v):
                probs.append(f'{k} reads {v!r}, which looks like a blank left unfilled: record what the registry shows')
        if rid and reg and reg.lower() != rid.lower():
            probs.append(f'REG ({shown(reg)}) and registration_id ({shown(rid)}) differ')
        if rid and doi and rid.lower() not in doi.lower():
            probs.append(f'the DOI {shown(doi)} does not carry the identifier {shown(rid)}')
        return probs

    def window_left(self):
        w = self.steps_doc.get('window_close_utc')
        t = parse_utc(w) if isinstance(w, str) and UTC_FORM.match(w) else None
        return None if t is None else round((t - now()).total_seconds() / 3600, 1)

    def next_step(self, done=None):
        done = self.done() if done is None else done
        return next((s for s in self.steps() if s['id'] not in done and not s.get('optional')), None)

    def run_started(self):
        rs = self.run_start_index()
        if rs is None:
            return False
        rid = self.steps()[rs]['id']
        return rid in self.done() or bool(re.search(r'^- \S+ (?:\[[^\]\n]*\] )?' + re.escape(rid) + r' done: ', self.log, re.M))

    def bench_cmd(self, *args):
        return 'python3 ' + ' '.join(shlex.quote(a) for a in (self.bench_py,) + tuple(args))

    def companion_cmd(self, sub, *extra):
        return 'python3 ' + ' '.join(shlex.quote(a) for a in (TOOL, sub, self.lab) + tuple(extra))

    def render(self, run):
        """A run-sheet command with its <BLANKS> filled from lab/bench.json, as the bench's show prints it; a private blank
        (a keychain label) is never filled, and stays the author's to type."""
        b, table = self.blanks(), self.blank_table()

        def fill(m):
            bid = placeholder_id(m.group(1))
            return m.group(0) if (table.get(bid) or {}).get('private') else (b.get(bid) or m.group(0))
        return PLACEHOLDER.sub(fill, run)

    def render_paths(self, run):
        """render, with $UNIT, $DEPOSIT and $STAGE written out, for a line the companion prints to paste."""
        out = self.render(run)
        for var in ('UNIT', 'DEPOSIT', 'STAGE'):
            path = self.root_dir(var.lower())
            if SAFE_PATH.match(path):
                out = re.sub(r'\$\{' + var + r'\}|\$' + var + r'\b', lambda _m: path, out)
        return out

    def runs_code(self, s):
        return bool(s.get('runs_unit_code')) or any(RUNS_UNIT_CODE_RE.search(c['run']) for c in s['commands'])

    def is_reading_step(self, s):
        """A step whose every command only prints a file for the author to read (run sheet 4.6)."""
        return bool(s['commands']) and all(c['run'].lstrip().startswith('cat ') for c in s['commands'])

    def key_vars(self):
        named = {p.get('key_env') for p in self.providers()} | set((self.providers_doc.get('keys_ruled_out') or {}).keys())
        return {v for v in named if isinstance(v, str)}

    def is_key_export(self, line):
        """An export of a key or a token: the bench's name rule, a provider's key_env, a key ruled out, or a name like a key."""
        m = ASSIGN.match(line)
        return bool(m) and bool(KEY_VAR_RE.search(m.group(2)) or m.group(2) in self.key_vars() or sealed_like(m.group(2)))

    def readback_commands(self):
        out = []
        for p in self.providers():
            cmds = (p.get('readback', {}).get('key') or {}).get('commands')
            for c in cmds if isinstance(cmds, list) else []:
                if c not in out:
                    out.append(c)
        return out

    def lane_clock_steps(self):
        """(the steps that need the lane's pre-flight within six hours, the optional step that gives it again): the
        non-optional steps after that step which run the unit's code (admit and run for Unit 83)."""
        cmds = [c.strip() for c in self.readback_commands()]
        for i, s in enumerate(self.steps()):
            if s.get('optional') and any(any(c['run'].strip().startswith(r) for r in cmds) for c in s['commands']):
                return [t['id'] for t in self.steps()[i + 1:] if not t.get('optional') and self.runs_code(t)], s
        return [], None

    # -- the folder and its seal (bench.py, covered_files, manifest_drift and seal_problem)
    def drift(self):
        files, skipped = [], []
        for top in COVERED:
            p = os.path.join(self.lab, top)
            if os.path.isfile(p):
                files.append(top)
            elif os.path.isdir(p):
                for root, dirs, names in os.walk(p):
                    dirs[:] = sorted(d for d in dirs if d != '__pycache__' and not d.startswith('.venv'))
                    for f in sorted(names):
                        if f == '.DS_Store':
                            continue
                        rel = os.path.relpath(os.path.join(root, f), self.lab).replace(os.sep, '/')
                        (skipped if sealed_like(f) else files).append(rel)
        probs = [f'{rel} is named like a key, a token or a sealed file, and does not belong here' for rel in skipped]
        if not os.path.isfile(self.manifest_path):
            return probs + ['FOLDER-MANIFEST.sha256 is not there']
        want = {}
        for line in self.text(self.manifest_path).splitlines():
            m = re.match(r'^([0-9a-f]{64})  (.+)$', line)
            if m:
                want[m.group(2)] = m.group(1)
        have = {rel: self.sha256(os.path.join(self.lab, *rel.split('/'))) for rel in files}
        for rel in sorted(set(want) | set(have)):
            if rel not in have:
                probs.append(f'{rel} is in the manifest and not in the folder')
            elif rel not in want:
                probs.append(f'{rel} is in the folder and not in the manifest')
            elif want[rel] != have[rel]:
                probs.append(f'{rel} has changed since the manifest was written')
        return probs

    def seal_problem(self):
        seal = (self.cfg or {}).get('seal') or {}
        if not seal:
            return 'no entry of yours records this folder as reviewed (the seal: bench.py manifest --write ...)'
        if not os.path.isfile(self.manifest_path) or seal.get('manifest_sha256') != self.sha256(self.manifest_path):
            return 'your seal entry records another FOLDER-MANIFEST.sha256 than the one in the folder'
        if f'SEAL {seal.get("id")} ' not in self.log:
            return 'the lab log holds no line for your seal entry'
        return ''

    # -- the bench's pre-flight entries (bench.py, preflight_state: the records; the kit checks are the bench's)
    def bench_preflight(self, name):
        return (((self.cfg or {}).get('preflight') or {}).get(name) or {})

    def entries(self):
        """[(provider, check, why it does not stand, or '')] for each entry the bench needs before the run-start record."""
        approved = str(self.blanks().get('approved_public_utc', ''))
        sealed = self.sha256(self.manifest_path) if os.path.isfile(self.manifest_path) else None
        out = []
        for p in self.providers():
            n = p.get('name')
            for ch in CHECKS:
                r = self.bench_preflight(n).get(ch)
                read = str((r or {}).get('read_utc') or (r or {}).get('utc') or '')
                if not r:
                    why = Absent(f'{n} {ch}: not recorded')
                elif r.get('result') != 'pass':
                    why = f'{n} {ch}: recorded as FAIL'
                elif not (UTC_FORM.match(approved) and str(r.get('utc', '')) >= approved and read >= approved):
                    why = f'{n} {ch}: recorded before the registration was public'
                elif sealed is None or r.get('manifest_sha256') != sealed:
                    why = f'{n} {ch}: recorded on the folder before its manifest last changed'
                elif not UTC_FORM.match(read) or not within_six(parse_utc(read)):
                    why = f'{n} {ch}: read more than {PREFLIGHT_MAX_AGE_HOURS} hours ago ({read}): read it back again'
                elif f'PREFLIGHT {r.get("id")} ' not in self.log:
                    why = f'{n} {ch}: its line is not in the lab log'
                else:
                    why = ''
                out.append((n, ch, why))
        return out

    def bench_preflight_missing(self):
        return [why for _, _, why in self.entries() if why]

    def entries_oldest(self):
        """The oldest read time of the entries that stand, or None."""
        times = []
        for n, ch, why in self.entries():
            r = self.bench_preflight(n).get(ch) or {}
            t = parse_utc(str(r.get('read_utc') or r.get('utc') or ''))
            if not why and t is not None:
                times.append(t)
        return min(times) if times else None

    def required_balance(self, p):
        """The bench's rule (bench.py, required_balance): the larger of the planned spend with its margin and the cap."""
        m, sp = p.get('margin'), p.get('planned_spend') if isinstance(p.get('planned_spend'), dict) else {}
        a, rc = number(sp.get('amount')), number(p.get('registered_cap'))
        if number(m) is None or a is None or rc is None or a <= 0 or m < 0 or rc <= 0:
            return None, 'the planned spend, margin or registered cap of this provider is not a number in kit/PROVIDERS.json'
        return round(max(float(a) * (1 + m), float(rc)), 2), ''

    def planning_rate(self):
        """US dollars a pound, from the kit's own words: kit/PROVIDERS.json tells the author to convert 'dividing by N'."""
        found = set()
        for p in self.providers():
            for m in RATE_IN_KIT.finditer(json.dumps(p.get('readback', {}).get('balance', {}))):
                found.add(decimal.Decimal(m.group(1)))
        if len(found) == 1:
            return found.pop(), ''
        if not found:
            return None, 'kit/PROVIDERS.json gives no planning rate ("dividing by N"), so a balance in US dollars cannot be converted'
        return None, f'kit/PROVIDERS.json gives more than one planning rate ({", ".join(str(r) for r in sorted(found))})'

    def to_planned(self, p, usd):
        """(amount in the provider's planned currency, rounded down to the penny, currency, why not)."""
        cur = str((p.get('planned_spend') or {}).get('currency', '')).upper()
        try:
            d = decimal.Decimal(str(usd))
        except decimal.InvalidOperation:
            return None, cur, f'the balance {usd!r} is not a number'
        if cur == 'USD':
            return d.quantize(CENT, rounding=decimal.ROUND_DOWN), cur, ''
        if cur != 'GBP':
            return None, cur, f'the planned currency {cur or "(none)"} is neither GBP nor USD'
        rate, why = self.planning_rate()
        if rate is None:
            return None, cur, why
        return (d / rate).quantize(CENT, rounding=decimal.ROUND_DOWN), cur, ''

    def registered_prices(self):
        """({lane provider: (input, output)}, why not, bytes refused): the prices of the registered configuration in the
        run's stage, used only when its bytes equal the registered hash in kit/CURRENT-HASHES.json."""
        table = self.hashes.get('stage') or {}
        names = [n for n in table if re.match(r'^configs/[^/]+\.json$', str(n))]
        if len(names) != 1:
            return None, 'kit/CURRENT-HASHES.json names no single configuration in the stage', False
        path = os.path.join(self.unit_dir(), 'stage', *names[0].split('/'))
        if not os.path.isfile(path):
            return None, f'{self.rel(path)} is not there', False
        raw = self.read(path)
        if hashlib.sha256(raw).hexdigest() != table[names[0]]:
            return None, f'{self.rel(path)} is NOT the registered bytes', True
        try:
            prices = json.loads(raw.decode('utf-8')).get('prices_usd_per_million')
            out = {k: (decimal.Decimal(str(v['input'])), decimal.Decimal(str(v['output']))) for k, v in prices.items()}
        except (ValueError, AttributeError, KeyError, TypeError, decimal.InvalidOperation):
            return None, f'{self.rel(path)} holds no prices the companion can read', False
        return out, '', False

    # -- the lane's records (formats read as text: preflight.py, readback and latest; lane.py, read_state)
    def lane_record_folder(self):
        return os.path.join(self.workspace(), 'preflight')

    def newest_lane_record(self):
        """The lane's newest pre-flight record, chosen as the lane chooses it: the last of its readback-*.json by name."""
        folder = self.lane_record_folder()
        names = sorted(n for n in os.listdir(folder) if n.startswith('readback-') and n.endswith('.json')
                       and os.path.isfile(os.path.join(folder, n))) if os.path.isdir(folder) else []
        if not names:
            return None
        path = os.path.join(folder, names[-1])
        raw = self.read(path)
        try:
            data = json.loads(raw.decode('utf-8'))
        except ValueError as e:
            raise Refused(f'{self.rel(path)} does not parse as JSON ({e})')
        if not isinstance(data, dict):
            raise Refused(f'{self.rel(path)} is not a pre-flight record')
        return {'name': names[-1], 'path': path, 'data': data, 'sha256': hashlib.sha256(raw).hexdigest()}

    def lane_record_problems(self, rec):
        """Why the lane's newest pre-flight record cannot carry the run start, or []: as the lane decides (preflight.py,
        current: passed and REGISTERED), and naming the registration the bench records (REVIEW-CORRECTNESS F1)."""
        if rec is None:
            return [Absent('the lane has no pre-flight record yet')]
        data, probs = rec['data'], []
        if data.get('passed') is not True:
            probs.append(f'the lane\'s newest pre-flight record, {rec["name"]}, did not pass'
                         + (f' ({shown(data["refused"])})' if data.get('refused') else ''))
        reg = data.get('registry') if isinstance(data.get('registry'), dict) else {}
        if reg.get('registered') is not True:
            probs.append('the registry read in the lane\'s newest record is not REGISTERED'
                         + (': ' + '; '.join(shown(x) for x in reg.get('problems') or []) if reg.get('problems') else ''))
        got = str(((reg.get('records') or {}).get('unit') or {}).get('identifier') or '')
        rid = str(self.blanks().get('registration_id') or '')
        if got.lower() != rid.lower():
            probs.append(f'the lane read the registration {shown(got or "(none)")}, and the bench records {shown(rid or "(none)")}')
        if parse_utc(str(data.get('utc', ''))) is None:
            probs.append('the lane\'s newest record carries no UTC time the companion can read')
        return probs

    def entries_before(self, rec):
        """The bench's entries recorded before the lane's newest pre-flight began: they come from an older read-back."""
        start = parse_utc(str(rec['data'].get('utc', ''))) if rec else None
        out = []
        for p in self.providers():
            for ch in CHECKS:
                r = self.bench_preflight(p.get('name')).get(ch) or {}
                t = parse_utc(str(r.get('utc', '')))
                if r and start and t and t < start:
                    out.append(f'{p.get("name")} {ch}')
        return out

    def lane_row(self, data, p):
        rows = data.get('providers') if isinstance(data.get('providers'), dict) else {}
        for k in (p.get('name'), p.get('family')):
            if k in rows and isinstance(rows[k], dict):
                return k, rows[k]
        return None, None

    def lane_state(self, path=None):
        p = path or os.path.join(self.workspace(), 'lane_state.json')
        return self.load_json(p) if os.path.isfile(p) else None

    def lane_done(self):
        st = self.lane_state()
        rows = st.get('done') if isinstance(st, dict) and isinstance(st.get('done'), dict) else {}
        return {k: v.get('status') for k, v in rows.items() if isinstance(v, dict)}

    def lane_summary(self):
        st = self.lane_state()
        if st is None:
            return 'the lane has written no lane_state.json yet'
        rows = self.lane_done()
        return ', '.join(f'{k} {shown(v)}' for k, v in rows.items()) if rows else 'the lane records no step yet'

    def unit_commands_seen(self):
        """What the run's files show of a command of the unit after the pre-flight read-back, by name only (nothing is
        opened, and looks/ and private/ are only named): anything in the workspace but the lane's pre-flight records, and
        any file that a step after the run start names as its evidence (REVIEW-SAFETY F2). The lane's pre-flight writes
        only workspace/preflight/readback-*.json (stage/p21lane/preflight.py and p21base/common.py, read as text)."""
        ws, seen = self.workspace(), []
        if os.path.isdir(ws):
            for name in sorted(os.listdir(ws)):
                path = os.path.join(ws, name)
                if name == '.DS_Store':
                    continue
                if name == 'preflight' and os.path.isdir(path) and not os.path.islink(path):
                    seen += [f'workspace/preflight/{n}' for n in sorted(os.listdir(path))
                             if n != '.DS_Store' and not (n.startswith('readback-') and n.endswith('.json'))]
                else:
                    seen.append(f'workspace/{name}')
        rs = self.run_start_index()
        for s in self.steps()[rs + 1:] if rs is not None else []:
            for c in s['pass_rule']:
                if c.get('check') in ('file_exists', 'file_contains') and not str(c.get('path', '')).startswith(('lab:', 'kit:')):
                    try:
                        p = self.where(c['path'])
                    except (KeyError, ValueError):
                        continue
                    if not inside(ws, p) and os.path.lexists(p) and self.rel_unit(p) not in seen:
                        seen.append(self.rel_unit(p))
        return seen

    # -- the pass rules (bench.py, run_check), with every exit code read from a file
    def exit_evidence(self, s):
        """([exit code], where it was read) from the files, or (None, why)."""
        rule = s['pass_rule']
        want = next((c for c in rule if c.get('check') == 'exit_codes'), {})
        if len(want.get('expect') or [0]) != 1:
            return None, 'this step prints more than one exit code, and the companion reads one: give its done line yourself'
        for c in rule:
            m = STATE_FIELD.match(str(c.get('field', ''))) if c.get('check') == 'json_field_equals' else None
            if m and str(c.get('path', '')).endswith('lane_state.json') and c.get('value') == 'done':
                path = self.where(c['path'])
                st = self.load_json(path) if os.path.isfile(path) else None
                row = ((st or {}).get('done') or {}).get(m.group(1)) if isinstance(st, dict) else None
                if isinstance(row, dict) and row.get('status') == 'done':
                    return [0], f'{self.rel_unit(path)}, which records {m.group(1)} done at {row.get("utc")} (the lane returns 0 once a step is done)'
                if not isinstance(row, dict):
                    return None, Absent(f'the lane has not recorded {m.group(1)} yet')
                return None, f'the lane\'s own record shows {m.group(1)} recorded as {shown(row.get("status"))} ({self.lane_summary()}): no exit 0 to read'
        for c in rule:
            t = str(c.get('text', ''))
            if c.get('check') == 'file_contains' and ' passed, ' in t and ' failed, in ' in t:
                path = self.where(c['path'])
                if not os.path.isfile(path):
                    return None, Absent(f'{c["path"]} is not there yet')
                last = self.last_line(path)
                m = TESTS_LAST_LINE.match(last)
                if not m:
                    return None, f'the last line of {c["path"]} is not "N passed, M failed, in S seconds" (it reads "{shown(last[:80])}"): the tests did not finish'
                code = 0 if int(m.group(2)) == 0 else 1
                return [code], f'the last line of {self.rel_unit(path)}, "{last}" (the runner returns 1 if any test failed, else 0)'
        return None, 'no file records this step\'s exit code: give its done line yourself, with --exit as your terminal printed it'

    def check(self, c, done, exits):
        """(passed, problem) for one check of a pass rule, as the bench's run_check decides it."""
        k = c.get('check')
        try:
            if k not in KINDS:
                return False, f'the bench decides the check {k!r} of this step: give its done line yourself'
            if k == 'registered':
                ok = self.registered()
                return ok, None if ok else Absent('approved_public_utc is not recorded yet (or is later than the clock)')
            if k == 'window_open':
                left = self.window_left()
                if self.steps_doc.get('window_close_utc') is None:
                    return True, None
                if left is None:
                    return False, 'window_close_utc in kit/STEPS.json is not a UTC time'
                return left > 0, None if left > 0 else 'the window has closed'
            if k == 'step_done':
                ok = c['step'] in done
                return ok, None if ok else f'step {c["step"]} is not recorded as done'
            if k == 'preflight_complete':
                missing = self.bench_preflight_missing()
                if not missing:
                    return True, None
                if all(isinstance(m, Absent) for m in missing):
                    return False, Absent('the bench holds no pre-flight entry yet')
                return False, 'the pre-flight is not complete: ' + '; '.join(missing)
            if k == 'exit_codes':
                if exits is None:
                    return False, 'no exit code'
                ok = list(exits) == [int(x) for x in c['expect']] if 'expect' in c else all(e in c['allowed'] for e in exits)
                return ok, None if ok else f'the exit codes {list(exits)} are not those the rule passes ({c.get("expect") or c.get("allowed")})'
            p = self.where(c['path'])
            if not os.path.isfile(p):
                return False, Absent(f'{c["path"]} is not there yet')
            if k == 'file_exists':
                return True, None
            if k == 'file_contains':
                want = c['text'] if 'text' in c else self.blanks().get(c['blank'], '')
                if not want:
                    return False, f'the blank {c.get("blank")} is empty, so there is nothing to look for'
                ok = str(want) in self.text(p)
                return ok, None if ok else (f'{c["path"]} does not hold the words: {want}' if 'text' in c else
                                            f'{c["path"]} does not hold the recorded {c["blank"]}')
            if k == 'json_field_equals':
                d = self.load_json(p)
                want = c['value'] if 'value' in c else (self.blanks().get(c['blank']) if 'blank' in c else
                                                        (self.hashes.get(c.get('table', 'registered')) or {}).get(c.get('registered')))
                got = d
                for part in str(c['field']).split('.'):
                    if not isinstance(got, dict) or part not in got:
                        m = STATE_FIELD.match(str(c['field']))
                        if m and str(c['path']).endswith('lane_state.json'):
                            return False, Absent(f'the lane has not recorded {m.group(1)} yet')
                        return False, f'{c["path"]} has no field {c["field"]}'
                    got = got[part]
                return got == want, None if got == want else f'the field {c["field"]} of {c["path"]} is {shown(got)!r}, not {want!r}'
            _guard(p, self.deny, self.tokens)                    # record_sha256: the bench hashes it when it records the step
            return True, None
        except Refused as e:
            return False, str(e)
        except (KeyError, ValueError, TypeError) as e:
            return False, f'the check {k} cannot be read ({e})'

    def evaluate(self, s, done):
        """(passed, problems, exit codes) for a step's pass rule, from the files alone."""
        probs, exits = [], None
        rule = s['pass_rule']
        if not rule:
            return False, ['no pass rule is written for this step: the bench decides it, so give its done line yourself'], None
        if any(c.get('check') == 'exit_codes' for c in rule):
            try:
                exits, why = self.exit_evidence(s)
            except Refused as e:
                exits, why = None, str(e)
            except (KeyError, ValueError, TypeError) as e:
                exits, why = None, f'the exit code cannot be read ({e})'
            if exits is None:
                probs.append(why)
        for c in rule:
            if c.get('check') == 'exit_codes' and exits is None:
                continue
            ok, prob = self.check(c, done, exits)
            if not ok:
                probs.append(prob)
        return not probs, dedupe(probs), exits

    def own_output_evidence(self, s):
        """Whether an optional step's rule names a file its own command writes (5.3's ots-info.txt), so that the file
        can exist only if the author gave the step. An optional step without such a file (4.4, 4.8, 4.9, 4.10) leaves
        nothing that proves it was given, and advance never prints it."""
        targets = set()
        for c in s['commands']:
            for m in re.finditer(r'(?<![0-9&])>\s*"?\$\{?UNIT\}?/([^\s";]+)', c['run']):
                targets.add('unit:' + m.group(1))
        return any(c.get('check') in ('file_exists', 'file_contains') and
                   (c.get('path') if ':' in str(c.get('path')) else 'unit:' + str(c.get('path'))) in targets for c in s['pass_rule'])

    def record_problems(self, rec):
        """Why the run-start record is not yet the author's finished record, or []: a blank left, another lane record named,
        or a price that differs from the registered one, in which case the run does not start (the record's section 4;
        REVIEW-SAFETY N8, REVIEW-CORRECTNESS F1). The statement and the identifier are the bench's own checks."""
        path = self.record_path()
        if os.path.islink(path):
            return ['run/RUN-START-RECORD.md is a link: the record must be a file of its own']
        if not os.path.isfile(path):
            return []
        text, probs = self.text(path), []
        left = [f'line {n}: {m.group(0)[:40]}' for n, line in enumerate(text.splitlines(), 1) for m in BLANK.finditer(line)]
        if left:
            probs.append(f'your record still has {len(left)} blank(s) to fill ({"; ".join(left)})')
        if rec is not None and (f'workspace/preflight/{rec["name"]}' not in text or rec['sha256'] not in text):
            probs.append(f'the record does not name the lane\'s newest pre-flight record, {rec["name"]}, with its SHA-256: write it '
                         f'again from that record:  {self.companion_cmd("record-start", "--force")}')
        return probs + self.record_price_problems(text)

    def record_price_problems(self, text):
        prices, why, _ = self.registered_prices()
        lines, probs = text.splitlines(), []
        for k, line in enumerate(lines):
            low = [x.lower() for x in table_cells(line)] if line.lstrip().startswith('|') else []
            ci = next((j for j, x in enumerate(low) if 'input' in x), None)
            co = next((j for j, x in enumerate(low) if 'output' in x), None)
            if ci is None or co is None:
                continue
            for row in lines[k + 2:]:
                if not row.lstrip().startswith('|'):
                    break
                cells = table_cells(row)
                p = row_provider(self, cells[0]) if cells else None
                if p is None or max(ci, co) >= len(cells) or BLANK.search(cells[ci] + cells[co]):
                    continue
                got = [NUMBER.findall(cells[j]) for j in (ci, co)]
                want = (prices or {}).get(p.get('name')) or (prices or {}).get(p.get('family'))
                if any(len(g) != 1 for g in got):
                    probs.append(f'the record\'s price cells for {p.get("name")} do not each hold one number')
                elif want is None:
                    probs.append(f'the registered prices of {p.get("name")} cannot be read ({why}), so the record\'s cannot be checked')
                else:
                    for g, w, label in zip(got, want, ('input', 'output')):
                        if decimal.Decimal(g[0]) != w:
                            probs.append(f'your record gives {p.get("name")}\'s {label} price as {g[0]}, and the registered '
                                         f'price is {usd_text(w)}: the run does not start (the record\'s section 4); write it in '
                                         'unit/run/DEFECT-LOG.md')
        return probs


# ---- The six-hour clocks (A5): a short line, and a WARNING only when under an hour is left or none stands.

def lane_clock_lines(unit, step, done):
    """(warning lines, plain lines) for the lane's six hours before a step whose first paid call needs them (admit and run
    for Unit 83), or before a reading that comes just before one."""
    paid, again = unit.lane_clock_steps()
    if step is None or not paid:
        return [], []
    follow = unit.next_step(set(done) | {step['id']})
    if step['id'] in paid:
        target = step['id']
    elif not unit.runs_code(step) and follow is not None and follow['id'] in paid:
        target = follow['id']
    else:
        return [], []
    gid = again['id'] if again else 'the pre-flight again'
    cmd = unit.render(again['commands'][0]['run']) if again and again['commands'] else ''
    give = [f'#   give step {gid} first (yours):  {cmd}'] if cmd else []
    rec = unit.newest_lane_record()
    st = parse_utc(str(rec['data'].get('utc', ''))) if rec else None
    if unit.lane_record_problems(rec) or st is None:
        return [f'# WARNING before step {target}: no passed pre-flight of the lane stands, so its first paid call is refused.'] + give, []
    left, until = hours_left(st), stamp(st + dt.timedelta(hours=PREFLIGHT_MAX_AGE_HOURS))
    if left < 0:
        return [f'# WARNING before step {target}: the lane\'s pre-flight began at {stamp(st)}, more than six hours ago, so the '
                'first paid call is refused.'] + give, []
    if left < 1:
        return [f'# WARNING before step {target}: {hours_text(left)} hours left on the lane\'s pre-flight clock (until {until}); '
                f'step {target} must begin by then.'] + give, []
    return [], [f'# Pre-flight clock: {hours_text(left)} hours left, until {until}; step {target} must begin by then '
                f'(after that, step {gid} first).']


def entries_clock_lines(unit):
    """(warning lines, plain lines) for the bench's six hours on its pre-flight entries, before the run-start step."""
    oldest = unit.entries_oldest()
    if oldest is None:
        return [], []
    left, until = hours_left(oldest), stamp(oldest + dt.timedelta(hours=PREFLIGHT_MAX_AGE_HOURS))
    if left < 1:
        return [f'# WARNING: the bench\'s oldest pre-flight entry was read at {stamp(oldest)}: {hours_text(left)} hours left of six '
                f'(until {until}); after that, give the pre-flight and record its entries again.'], []
    return [], [f'# The bench\'s pre-flight entries: {hours_text(left)} hours left of six, until {until}; the run-start step must '
                'be recorded by then.']


# ---- A1: env

def shell_steps(unit):
    rs = unit.run_start_index()
    before = unit.steps()[:rs] if rs is not None else unit.steps()
    return [s for s in before if any((ASSIGN.match(c['run']) or [None, None])[1] for c in s['commands'])]


def interpreter_paths(line):
    m = ASSIGN.match(line)
    if m:
        v = m.group(3).strip().strip('"\'')
        return [v] if m.group(2) == 'PY' or INTERPRETER_NAME.match(os.path.basename(v)) else []
    try:
        toks = shlex.split(line)
    except ValueError:
        return []
    return [toks[0]] if toks and os.path.isabs(toks[0]) and INTERPRETER_NAME.match(os.path.basename(toks[0])) else []


def env_parts(unit):
    """(the env file's text, the shell step's record lines, the key export lines). The file sets variables, changes to
    $UNIT and says whether each key is in the shell; it writes no file, so it is safe to source in any new shell
    (REVIEW-VALUE BLOCK 1, REVIEW-SAFETY F6). A line that writes into the unit folder is a record line, given once."""
    steps = shell_steps(unit)
    if not steps:
        raise Refused('kit/STEPS.json holds no shell step (no export line before the run-start record)')
    blanks, body, notes, keys, records, seen = unit.blanks(), [], [], [], [], set()

    def emit(line):
        if line not in seen:
            seen.add(line)
            body.append(line)
    emit('case $- in *x*) set +x; echo \'xtrace was on: it is now off, so that no value is traced.\';; esac')
    # The bench's own shell lines (bench.py, shell_setup): its blank table's variables, cd "$UNIT", its shell variables.
    for bid, meta in unit.blank_table().items():
        if not meta.get('variable'):
            continue
        v = str(blanks.get(bid, '') or '')
        if KEY_VAR_RE.search(bid.upper()) or meta.get('private') or sealed_like(bid):
            body.append(f'# {bid} is private, and stays yours to type')
        elif not v:
            body.append(f'# {bid} is not recorded yet:  {unit.bench_cmd("set", bid)} <{meta.get("what", "value")}>')
            notes.append(f'{bid} is not recorded yet; the commands that use ${bid} need it')
        elif looks_like_a_secret(v):
            raise Refused(f'the blank {bid} holds a value shaped like a key or a token. Nothing was written.')
        else:
            emit(f'{bid}={shlex.quote(os.path.abspath(unit.resolve(v)) if meta.get("path") else v)}')
    emit('cd "$UNIT"')
    for line in unit.steps_doc.get('shell_vars', []):
        emit(str(line))
    # The run sheet's shell step, line by line: each key export stays the author's; a record line is given once.
    for s in steps:
        for c in s['commands']:
            run = c['run']
            if unit.is_key_export(run):
                var = ASSIGN.match(run).group(2)
                keys.append(run)
                body.append(f'if [ -n "${{{var}:-}}" ]; then echo \'{var}: present\'; else echo \'{var}: ABSENT: type its '
                            f'export line, then source this file again\'; fi')
                continue
            if 'find-generic-password' in run:
                raise Refused(f'a line of step {s["id"]} reads the keychain and is not an export the companion knows as a key\'s: '
                              'the companion prints no such line. Nothing was written.')
            line = unit.render(run)
            if PLACEHOLDER.search(line):
                raise Refused(f'step {s["id"]} needs a blank that is not recorded: {line}. Nothing was written.')
            if WRITES_INTO_UNIT.search(line):
                records.append(line)
                continue
            if RUNS_UNIT_CODE_RE.search(line):
                raise Refused(f'a line of step {s["id"]} runs the unit\'s code ({line}): the companion puts no such line in a file '
                              'to source. Nothing was written.')
            emit(line)
    for line in body + records:
        for path in ([] if line.startswith('#') else interpreter_paths(line)):
            if '$' in path or not os.path.isabs(path):
                raise Refused(f'the interpreter {path} cannot be checked from here. Nothing was written.')
            if not (os.path.isfile(path) and os.access(path, os.X_OK)):
                raise Refused(f'the interpreter {path} is not on this machine. Nothing was written.')
    ots = str(blanks.get('OTS') or '')
    if ots and not os.path.isfile(ots):
        notes.append(f'OTS names {ots}, which is not a file here; step 5.2 needs a working client')
    head = [f'{ENV_HEAD}, version {VERSION}: the non-secret shell block of {unit.name}\'s shell step '
            f'({", ".join(s["id"] for s in steps)}), from kit/STEPS.json and lab/bench.json.',
            '# In any shell, a new terminal or a restart: type your key exports first, then source this file. Never under set -x.',
            '# It sets the variables, changes to $UNIT and says whether each key is in this shell. It writes no file: the shell',
            '# step\'s record lines are given once, at that step, and never again once it is recorded.',
            '# Your key exports, each with your keychain label (the companion never writes or reads a key):']
    head += [f'#   {k}' for k in keys]
    tail = [f'echo {shlex.quote("# next:  " + unit.companion_cmd("advance"))}']
    text = '\n'.join(head + body + tail + [f'# note: {n}' for n in notes]) + '\n'
    return text, records, keys


def record_lines(unit, records):
    """The shell step's record lines, each written out with its paths and guarded (added) so that it writes nothing once
    the run-start record exists: a later paste can never rewrite what that record states (REVIEW-VALUE BLOCK 1)."""
    guard = shlex.quote(unit.record_path())
    return [f'test -e {guard} || {unit.render_paths(line)}' for line in records]


def safe_target(unit, path, home):
    """A file the companion may write: in its home folder, not a link, never in the sealed parts of the folder or over the
    bench's own records, judged by real path, so that no link can carry a write there (REVIEW-SAFETY F3, F4)."""
    p = os.path.abspath(path)
    if os.path.islink(p):
        raise Refused(f'{p} is a link, and the companion never writes through one')
    if os.path.lexists(p) and not os.path.isfile(p):
        raise Refused(f'{p} is not a file')
    if not os.path.isdir(home):
        raise Refused(f'the folder {home} is not there')
    real = os.path.join(os.path.realpath(home), os.path.basename(p))
    for top in SEALED_TOPS:
        if inside(os.path.realpath(os.path.join(unit.lab, top)), real):
            raise Refused(f'{p} lies, by its real path {real}, in the sealed part of the folder ({top}), which the companion never writes')
    for own in (unit.cfg_path, unit.log_path, os.path.join(unit.labdir, 'outputs')):
        if inside(os.path.realpath(own), real):
            raise Refused(f'{p} is the bench\'s own record, which the companion only reads')
    return p


def keep_beside(unit, p):
    """Copy a file the companion is about to replace to a dated name beside it; nothing is removed or moved."""
    old = unit.read(p)
    kept = f'{p}.replaced-{stamp().replace(":", "")}'
    if os.path.lexists(kept):
        raise Refused(f'{kept} exists already: try again in a second')
    _write_file(kept, old, exclusive=True, deny=unit.deny)
    if unit.read(kept) != old:
        raise Refused(f'the copy {kept} does not hold the earlier bytes; nothing was replaced')
    return kept


def cmd_env(unit, opts):
    unit.require_bench()
    if not unit.registered():
        raise Refused('the shell step WAITS FOR REGISTRATION (it reads keys): record approved_public_utc first:  '
                      f'{unit.bench_cmd("set", "approved_public_utc")} <the UTC time the registry shows>')
    run_dir = os.path.join(unit.unit_dir(), 'run')
    if not os.path.isdir(run_dir):
        raise Refused(f'{unit.rel(run_dir)} is not there: build the unit folder first (step 1.1):  {unit.bench_cmd("prepare")}')
    text, records, keys = env_parts(unit)
    steps = shell_steps(unit)
    if all(s['id'] in unit.done() for s in steps):
        give = [f'# Step {", ".join(s["id"] for s in steps)} is recorded: its record lines are never given again.'] if records else []
    else:
        give = ([f'# Step {", ".join(s["id"] for s in steps)}\'s record lines, given once (added: each writes nothing once your',
                 '# run-start record exists, so a later paste cannot rewrite what it states):'] + record_lines(unit, records)) if records else []
    secret = secret_in_record(text + '\n'.join(give))
    if secret:
        raise Refused(f'a line of the shell step, or of its comments, holds a value shaped like a key or a token ({secret}). Nothing was written.')
    if not opts.get('write'):
        sys.stdout.write(text + '\n'.join(give + [f'# then:  {unit.companion_cmd("advance")}']) + '\n')
        return 0
    target = safe_target(unit, os.path.join(unit.labdir, ENV_FILE), unit.labdir)
    data, kept, same = text.encode('utf-8'), None, False
    if os.path.lexists(target):
        old = unit.read(target)
        if not old.startswith(ENV_HEAD.encode('ascii')):
            raise Refused(f'{target} exists and the companion did not write it: it never replaces a file it did not write')
        same = old == data
        if not same:
            kept = keep_beside(unit, target)
    if not same:
        _write_file(target, data, exclusive=not os.path.lexists(target), deny=unit.deny)
        if unit.read(target) != data:
            raise Refused(f'{target} does not read back as written')
    out = [f'# {"unchanged" if same else "written"}: {target} ({len(text.splitlines())} lines, SHA-256 '
           f'{hashlib.sha256(data).hexdigest()})' + (f'; the earlier file is kept as {os.path.basename(kept)}' if kept else '') + '.',
           '# Type your key exports first, each with your keychain label (the companion never writes or reads a key):']
    out += [f'#   {k}' for k in keys]
    out += ['# Then paste the lines below:', f'source {shlex.quote(target)}'] + give + [f'# then:  {unit.companion_cmd("advance")}']
    print('\n'.join(out))
    return 0


# ---- A2: preflight-lines

def cmd_preflight_lines(unit, opts):
    unit.require_bench()
    if not unit.registered():
        raise Refused('the pre-flight WAITS FOR REGISTRATION: record approved_public_utc first:  '
                      f'{unit.bench_cmd("set", "approved_public_utc")} <the UTC time the registry shows>')
    drift = unit.drift()
    if drift:
        raise Refused('the folder differs from FOLDER-MANIFEST.sha256, so the bench records no pre-flight entry: ' + '; '.join(drift[:6]))
    rec = unit.newest_lane_record()
    if rec is None:
        cmds = unit.readback_commands()
        raise Refused(f'the lane has no pre-flight record in {unit.rel(unit.lane_record_folder())}: give its pre-flight first'
                      + (f' (yours):  {cmds[0]}' if cmds else ''))
    data, blanks = rec['data'], unit.blanks()
    approved = parse_utc(str(blanks.get('approved_public_utc', '')))
    started = parse_utc(str(data.get('utc', '')))
    common = list(unit.lane_record_problems(rec))
    prices, pwhy, bad = unit.registered_prices()
    if bad:
        common.append(pwhy + ': the lane\'s gate refuses it, and no entry is recorded from it')
    if started is not None:
        if approved is None or started < approved:
            common.append(f'the lane\'s pre-flight began at {stamp(started)}, before the registration was public '
                          f'({blanks.get("approved_public_utc") or "not recorded"})')
        elif not within_six(started):
            common.append(six_hours_words(started, 'the lane\'s pre-flight began') + ': give it again')
    out = [f'# {unit.name}: the bench\'s pre-flight entries from the lane\'s newest pre-flight record, {unit.rel(rec["path"])}',
           f'# (SHA-256 {rec["sha256"]}; begun {stamp(started) if started else "?"}). eden_lab_companion.py preflight-lines, {stamp()}.',
           '# Paste the lines that do not start with #; the bench checks each again. A refused entry has no line.',
           f'# --read-utc in each balance line is when the lane\'s pre-flight began ({stamp(started) if started else "?"}), the',
           '# earliest time its record holds, before your answers to it. If you read a billing page before you began the',
           '# pre-flight, do not paste that line: type it yourself with the time you read the page.']
    printed = refused = 0
    for p in unit.providers():
        name, model = str(p.get('name')), str(p.get('model'))
        lane_key, row = unit.lane_row(data, p)
        own = []
        if row is None:
            own.append(f'the lane\'s record holds no read-back for {name}')
        elif row.get('passed') is not True:
            failed = [f for f in ('key_valid', 'model_served', 'funded', 'spend_limit_set', 'prices_as_registered') if row.get(f) is not True]
            own.append(f'the lane recorded {name} as not passed ({", ".join(failed) or "passed is not true"})')
        entries = []
        kp = list(own) + ([] if row is not None and row.get('key_valid') is True else [f'the lane does not record {name}\'s key as valid'])
        entries.append(('key', kp, ('preflight', name, 'key', 'pass', '--note', 'key valid: yes')))
        served = None
        mp = list(own)
        if row is not None:
            m = LANE_SERVED.match(str(row.get('detail', '')))
            served = m.group(1) if m else None
            if row.get('model_served') is not True:
                mp.append(f'the lane does not record the model string of {name} as served')
            if served is None:
                mp.append(f'the lane\'s record does not say which string the endpoint returned for {name}')
            elif served != model:
                mp.append(f'the endpoint returned {shown(served)}, not the planned model string {model}')
        entries.append(('model', mp, ('preflight', name, 'model', 'pass', '--served', served or '?')))
        bp, args = list(own), None
        if row is not None:
            usd = number(row.get('balance_read_usd'))
            need, why = unit.required_balance(p)
            amount, cur, why2 = unit.to_planned(p, usd) if usd is not None else (None, '', f'the lane records no balance for {name}')
            rate, _ = unit.planning_rate()
            page, kit_page = str(row.get('billing_page') or ''), str((p.get('readback', {}).get('balance') or {}).get('page') or '')
            if need is None:
                bp.append(why)
            if amount is None:
                bp.append(why2)
            elif need is not None and amount < decimal.Decimal(str(need)):
                bp.append(f'the balance, USD {usd} at {rate} a pound, is {cur} {amount}, below the required {cur} {need:.2f}')
            if row.get('funded') is not True:
                bp.append(f'the lane does not record {name} as funded')
            if row.get('spend_limit_set') is not True:
                bp.append(f'the lane does not record {name}\'s spend limit as set')
            if row.get('prices_as_registered') is not True:
                bp.append(f'the lane does not record {name}\'s price page as showing the registered prices')
            if page and kit_page and page != kit_page:
                bp.append(f'the lane read the balance on {shown(page)}, and kit/PROVIDERS.json names {kit_page}')
            page = page or kit_page
            if not page:
                bp.append(f'no billing page is named for {name}')
            if not bp and started is not None:
                reload_words = ' and automatic reload off' if p.get('family') == 'openai' else ''
                pr = (prices or {}).get(lane_key)
                price_words = f', USD {usd_text(pr[0])} and {usd_text(pr[1])}' if pr else ''
                conv = f'USD {usd_text(decimal.Decimal(str(usd)))}' + (f' at {rate} a pound' if cur == 'GBP' else '')
                note = (f'{conv} ({cur} {amount}); lane pre-flight record {rec["name"]}: spend limit set{reload_words}: yes; '
                        f'price page read today shows the registered prices{price_words}: yes; read-utc: when that pre-flight began')
                args = ('preflight', name, 'balance', 'pass', '--amount', str(amount), '--currency', cur, '--source', 'console',
                        '--page', page, '--read-utc', stamp(started), '--note', note)
        entries.append(('balance', bp, args))
        for ch, probs, a in entries:
            probs = dedupe(common + probs)
            if not probs and a is not None and any(looks_like_a_secret(v) for v in a):
                probs.append('a value is shaped like a key or a token')
            if probs or a is None:
                out.append(f'# REFUSED {name} {ch}: ' + '; '.join(probs or ['no value to record']))
                refused += 1
            else:
                out.append(unit.bench_cmd(*a))
                printed += 1
    if started is not None:
        out.append('# The lane\'s own clock: ' + six_hours_words(started, 'its newest pre-flight began') +
                   '; its paid commands refuse their first call after that.')
    if unit.seal_problem():
        out.append(f'# note: {unit.seal_problem()}: the run-start record needs the seal, and a seal that rewrites the manifest voids these entries.')
    if not refused:
        out.append(f'# Next, the run-start record:  {unit.companion_cmd("record-start")}')
    print('\n'.join(out))
    return 0 if not refused else 1


# ---- A3: record-start

PROVENANCE = ('Filled in at `{at}` from `kit/RUN-START-RECORD-TEMPLATE.md` (SHA-256 `{tsha}`) by '
              '`tools/research/eden_lab_companion.py record-start`, version {version}. It filled only the blanks the author\'s '
              'own records answer: the values he recorded in `lab/bench.json` (the registration, his seal and his six pre-flight '
              'entries, whose read times section 5 repeats), the lane\'s pre-flight record named in section 5, made by his command '
              'and his answers (the time in section 1 and the closing time in section 5 are that record\'s own), '
              '`run/osf-presence.txt`, and SHA-256 values computed from the files at that time. The blanks it left open are his '
              'alone: the prices as he read them and the times he read those pages, the time he finishes this record, and the '
              'statement of section 3, which only he can make. Step {rs} is recorded only after that; the bench then checks the '
              'record and keeps its SHA-256. Nothing here is ever a key, a token or an account identifier.')


class RecordContext:
    """Everything the run-start record states from the author's records, gathered and checked once before a word is
    written."""

    def __init__(self, unit):
        self.unit = unit
        b = unit.blanks()
        self.reg_id = str(b.get('registration_id') or '')
        self.doi = str(b.get('registration_doi') or '')
        self.approved = str(b.get('approved_public_utc') or '')
        probs = list(unit.registration_problems())
        drift = unit.drift()
        if drift:
            probs.append('the folder differs from FOLDER-MANIFEST.sha256: ' + '; '.join(drift[:6]))
        self.seal = (unit.cfg or {}).get('seal') or {}
        sp = unit.seal_problem()
        if sp:
            probs.append(sp)
        self.manifest_sha = unit.sha256(unit.manifest_path) if os.path.isfile(unit.manifest_path) else ''
        done = unit.done()
        rs = unit.run_start_index()
        self.rs_step = unit.steps()[rs]
        self.statement = next((str(c['text']) for c in self.rs_step['pass_rule'] if c.get('check') == 'file_contains' and c.get('text')), '')
        if not self.statement:
            probs.append('the run-start step names no fixed words for the record to carry')
        for s in unit.steps()[:rs]:
            if s.get('optional') or s.get('preflight'):
                continue
            if s.get('kind') == 'bench':
                if s['id'] not in done:
                    probs.append(f'step {s["id"]} is not recorded:  {unit.bench_cmd("prepare")}')
                continue
            ok, why, _ = unit.evaluate(s, set(done) | {t['id'] for t in unit.steps()[:rs]})
            if not ok:
                probs.append(f'step {s["id"]} has not passed: ' + '; '.join(why))
        probs += [f'the bench\'s pre-flight: {m}' for m in unit.bench_preflight_missing()]
        self.lane = unit.newest_lane_record()
        if self.lane is None:
            probs.append('the lane has no pre-flight record')
            raise Refused('the run-start record cannot be written yet:\n#   ' + '\n#   '.join(dedupe(probs)))
        probs += unit.lane_record_problems(self.lane)
        before = unit.entries_before(self.lane)
        if before:
            probs.append(f'the bench\'s entries ({", ".join(before)}) were recorded before the lane\'s newest pre-flight began: record '
                         f'the six entries again from it ({unit.companion_cmd("preflight-lines")})')
        seen = unit.unit_commands_seen()
        if seen:
            probs.append('the run\'s files show a command of the unit after the pre-flight read-back (' + ', '.join(seen) + '), so '
                         'the record\'s statement could not be true: the companion writes no record over them; write what '
                         'happened in unit/run/DEFECT-LOG.md')
        data = self.lane['data']
        reg = data.get('registry') if isinstance(data.get('registry'), dict) else {}
        self.registry_records = reg.get('records') if isinstance(reg.get('records'), dict) else {}
        self.registry_read = parse_utc(str(reg.get('read_utc', '')))
        if self.registry_read is None:
            probs.append('the lane\'s record carries no time of its registry read')
        self.started = parse_utc(str(data.get('utc', '')))
        approved = parse_utc(self.approved)
        if self.started is not None and (approved is None or self.started < approved):
            probs.append('the lane\'s pre-flight began before the registration was public')
        self.rows, row_times = {}, []
        for p in unit.providers():
            n = p.get('name')
            key, row = unit.lane_row(data, p)
            if row is None:
                probs.append(f'the lane\'s record holds no read-back for {n}')
                continue
            self.rows[n] = (key, row)
            t = parse_utc(str(row.get('read_utc', '')))
            if row.get('passed') is not True:
                probs.append(f'the lane recorded {n} as not passed')
            if t is None:
                probs.append(f'the lane\'s read-back of {n} carries no readable time')
                continue
            row_times.append(t)
            m = LANE_SERVED.match(str(row.get('detail', '')))
            if row.get('model_served') is not True or (m.group(1) if m else None) != p.get('model'):
                probs.append(f'the lane does not record {p.get("model")} as the string served for {n}')
            bench = unit.bench_preflight(n)
            if (bench.get('model') or {}).get('served') not in (None, p.get('model')):
                probs.append(f'the bench\'s {n} model entry records {shown(bench["model"]["served"])}')
            usd = number(row.get('balance_read_usd'))
            amount, cur, why = unit.to_planned(p, usd) if usd is not None else (None, '', 'no balance')
            got_amt = number((bench.get('balance') or {}).get('amount'))
            if amount is None:
                probs.append(f'{n}: {why}')
            elif got_amt is not None and abs(decimal.Decimal(str(got_amt)) - amount) > CENT:
                probs.append(f'the bench\'s {n} balance entry ({got_amt}) is not the lane\'s balance converted ({cur} {amount}): '
                             f'record the entries again ({unit.companion_cmd("preflight-lines")})')
        self.ended = max(row_times) if row_times else None
        self.rate, why = unit.planning_rate()
        if self.rate is None and any(str((p.get('planned_spend') or {}).get('currency', '')).upper() == 'GBP' for p in unit.providers()):
            probs.append(why)
        self.prices, pwhy, _ = unit.registered_prices()
        if self.prices is None:
            probs.append(f'the registered prices cannot be read ({pwhy}), so the record cannot be checked against them')
        self.stage_manifest = os.path.join(unit.unit_dir(), 'stage', 'registration_manifest.json')
        self.stage_manifest_sha = ''
        if os.path.isfile(self.stage_manifest):
            self.stage_manifest_sha = unit.sha256(self.stage_manifest)
            want = {(unit.hashes.get(t) or {}).get('registration_manifest.json') for t in ('stage', 'registered')} - {None}
            if not want or self.stage_manifest_sha not in want or len(want) != 1:
                probs.append('unit/stage/registration_manifest.json is not the registered bytes (kit/CURRENT-HASHES.json)')
        self.lane_sha = unit.sha256(self.lane['path'])            # recomputed from the file now, never copied
        if probs:
            raise Refused('the run-start record cannot be written yet:\n#   ' + '\n#   '.join(dedupe(probs)))


def fill_cell(unit, ctx, inner, header, cells, col):
    """(value, why) for a blank in a table row; HIS for one only the author can answer."""
    h = header[col].lower() if 0 <= col < len(header) else ''
    p = row_provider(unit, cells[0] if cells else '')
    if p is None:
        return None, f'the row "{cells[0] if cells else ""}" names no provider of kit/PROVIDERS.json'
    n = p.get('name')
    if n not in ctx.rows:
        return None, f'the lane\'s record holds no read-back for {n}'
    key, row = ctx.rows[n]
    if 'input' in h or 'output' in h:
        # The prices as read are his: his record holds only his yes. The template's registered figures must be the
        # registered configuration's, or the record could not be checked (REVIEW-SAFETY F10).
        reg_col = next((j for j, x in enumerate(header) if 'registered' in x.lower()), None)
        nums = NUMBER.findall(cells[reg_col]) if reg_col is not None and reg_col < len(cells) else []
        want = (ctx.prices or {}).get(key)
        if len(nums) != 2 or want is None or tuple(decimal.Decimal(x) for x in nums) != tuple(want):
            return None, f'the template\'s registered prices for {n} ({" and ".join(nums) or "none"}) are not the registered configuration\'s'
        return HIS, ''
    if 'utc read' in h:
        if not any('balance' in x.lower() for x in header):
            return HIS, ''                         # when he read the price page: no record of his holds it
        t = parse_utc(str((unit.bench_preflight(n).get('balance') or {}).get('read_utc') or ''))
        return (stamp(t), '') if t else (None, f'the bench\'s {n} balance entry carries no read time')
    if 'key valid' in h:
        return ('key valid: yes', '') if row.get('key_valid') is True else (None, f'the lane does not record {n}\'s key as valid')
    if 'balance' in h:
        usd = number(row.get('balance_read_usd'))
        amount, cur, why = unit.to_planned(p, usd) if usd is not None else (None, '', 'no balance')
        got = number((unit.bench_preflight(n).get('balance') or {}).get('amount'))
        if amount is None:
            return None, why
        value = decimal.Decimal(str(got)).quantize(CENT) if got is not None else amount
        return f'USD {usd_text(decimal.Decimal(str(usd)))}; {cur} {value}', ''
    if 'spend limit' in h:
        i = inner.strip()
        if not re.fullmatch(r'yes(\s*;\s*yes)*', i):
            return None, f'the blank <{inner}> asks for something other than the lane\'s yes'
        return (i, '') if row.get('spend_limit_set') is True else (None, f'the lane does not record {n}\'s spend limit as set')
    if 'preflight ids' in h:
        bench = unit.bench_preflight(n)
        ids = [(ch, (bench.get(ch) or {}).get('id')) for ch in CHECKS]
        if not all(x for _, x in ids):
            return None, f'the bench holds no three pre-flight entries for {n}'
        return ', '.join(f'{ch} {x}' for ch, x in ids), ''
    return None, f'the column "{header[col] if 0 <= col < len(header) else "?"}" is not one the companion fills'


def fill_line(unit, ctx, inner, lead, line):
    """(value, why) for a blank outside a table; HIS for one only the author can answer."""
    low, ld = inner.strip().lower(), lead.lower()
    if low == 'utc' and 'read registered' in ld:
        theory = str((ctx.registry_records.get('theory') or {}).get('identifier') or '')
        if not theory or f'`{theory}`' not in line:
            return None, f'the line names another registration than the one the lane read as the theory\'s ({theory or "none"})'
        return stamp(ctx.registry_read), ''
    if 'five characters' in low:
        return ctx.reg_id, ''
    if low == 'as the registry shows it':
        if not ctx.doi:
            return None, 'registration_doi is not recorded'
        if ctx.reg_id.lower() not in ctx.doi.lower():
            return None, f'the DOI {ctx.doi} does not carry the identifier {ctx.reg_id}'
        return ctx.doi, ''
    if low.startswith('utc') and 'approved and public' in ld:
        return (ctx.approved, '') if UTC_FORM.match(ctx.approved) else (None, 'approved_public_utc is not recorded')
    if 'hexadecimal' in low:
        if 'registration_manifest.json' in lead:
            return (ctx.stage_manifest_sha, '') if ctx.stage_manifest_sha else (None, 'unit/stage/registration_manifest.json is not there')
        if 'preflight/' in lead:
            return ctx.lane_sha, ''
        if 'FOLDER-MANIFEST.sha256' in lead:
            return (ctx.manifest_sha, '') if ctx.manifest_sha == ctx.seal.get('manifest_sha256') else (None, 'the folder manifest is not the sealed one')
        return None, 'the line does not say which file the hash is of'
    if low == 'readback file name':
        return ctx.lane['name'], ''
    if low == 'utc' and 'passed at' in ld:
        return (stamp(ctx.ended), '') if ctx.ended else (None, 'the lane\'s record carries no read time')
    if low == 'present' and 'osf-presence.txt' in lead:
        path = os.path.join(unit.unit_dir(), 'run', 'osf-presence.txt')
        got = unit.text(path).strip() if os.path.isfile(path) else '(no file)'
        return ('present', '') if got == 'present' else (None, f'run/osf-presence.txt reads {got!r}, not present: the token line stands only when it reads present')
    if low == 'id' and 'SEAL' in lead:
        return str(ctx.seal.get('id') or ''), ''
    if low == 'name' and 'reviewed by' in ld:
        return str(ctx.seal.get('reviewed_by') or ''), ''
    if low == 'where' and 'review at' in ld:
        return str(ctx.seal.get('review') or ''), ''
    if low == 'utc' and line.lstrip().lower().startswith('written at'):
        return HIS, ''                             # when he finishes his record: his to state
    return None, 'the companion knows no value for this blank'


def render_record(unit, ctx, template):
    """(text, problems, his blanks): the template with every blank the author's records answer filled, his blanks left
    as they stand, and the statement's line given way to a blank of his."""
    lines = template.split('\n')
    h1 = next((k for k, l in enumerate(lines) if l.startswith('# ')), None)
    h2 = next((k for k, l in enumerate(lines) if l.startswith('## ')), None)
    if h1 is None or h2 is None or h2 < h1:
        raise Refused('kit/RUN-START-RECORD-TEMPLATE.md has no title and sections the companion can read')
    prov = PROVENANCE.format(at=stamp(), tsha=hashlib.sha256(template.encode('utf-8')).hexdigest(), version=VERSION,
                             rs=ctx.rs_step['id'])
    out, unfilled, his, header, said = lines[:h1 + 1] + ['', prov, ''], [], [], None, False
    for k in range(h2, len(lines)):
        line = lines[k]
        if ctx.statement and line.strip() == ctx.statement:
            out.append(STATEMENT_BLANK)
            his.append(('statement', 'your statement'))
            said = True
            continue
        nxt = lines[k + 1] if k + 1 < len(lines) else ''
        is_table = line.lstrip().startswith('|')
        if not is_table:
            header = None
        elif re.match(r'^\s*\|[\s:|-]+\|\s*$', nxt) and '-' in nxt:
            header = table_cells(line)
        new, pos = [], 0
        for m in BLANK.finditer(line):
            if is_table and header is not None and not re.match(r'^\s*\|[\s:|-]+\|\s*$', line):
                col = line[:m.start()].count('|') - 1
                value, why = fill_cell(unit, ctx, m.group(1), header, table_cells(line), col)
                kind = 'price' if value is HIS and ('input' in header[col].lower() or 'output' in header[col].lower()) else 'price time'
            else:
                value, why = fill_line(unit, ctx, m.group(1), line[:m.start()], line)
                kind = 'written'
            if value is HIS:
                his.append((kind, m.group(0)))
                value = m.group(0)
            elif value is None or value == '':
                unfilled.append(f'line {k + 1}: <{m.group(1)}>: {why or "no value"}')
                value = m.group(0)
            new.append(line[pos:m.start()] + value)
            pos = m.end()
        out.append(''.join(new) + line[pos:])
    if ctx.statement and not said:
        unfilled.append('the template does not hold, on a line of its own, the statement the bench checks: ' + ctx.statement)
    # The model string each row of the pre-flight table names must be the string the lane recorded as served.
    for k in range(h2, len(lines)):
        if lines[k].lstrip().startswith('|') and 'model string served' in lines[k].lower():
            hdr = table_cells(lines[k])
            col = next(j for j, x in enumerate(hdr) if 'model string served' in x.lower())
            for line in lines[k + 2:]:
                if not line.lstrip().startswith('|'):
                    break
                cells = table_cells(line)
                p = row_provider(unit, cells[0])
                named = re.findall(r'`([^`]+)`', cells[col]) if col < len(cells) else []
                if p is not None and named and named[0] != p.get('model'):
                    unfilled.append(f'the pre-flight table names {named[0]} as served for {p.get("name")}, not {p.get("model")}')
    rate = RATE_IN_TEMPLATE.search(template)
    if rate and ctx.rate is not None and decimal.Decimal(rate.group(1)) != ctx.rate:
        unfilled.append(f'the template converts at USD {rate.group(1)} a pound, and the kit at {ctx.rate}')
    return '\n'.join(out), unfilled, his


def cmd_record_start(unit, opts):
    unit.require_bench()
    rs = unit.run_start_index()
    if rs is None:
        raise Refused('kit/STEPS.json has no run-start step')
    run_dir = os.path.join(unit.unit_dir(), 'run')
    if not os.path.isdir(run_dir):
        raise Refused(f'{unit.rel(run_dir)} is not there: build the unit folder first:  {unit.bench_cmd("prepare")}')
    target = safe_target(unit, unit.record_path(), run_dir)
    if unit.run_started():
        raise Refused(f'the run has started (step {unit.steps()[rs]["id"]} is recorded, with this record\'s SHA-256): the record is never rewritten')
    if os.path.lexists(target) and not opts['force']:
        raise Refused(f'{unit.rel(target)} exists already. Read it; to write it again, give --force (the earlier record, your '
                      'blanks in it included, is kept beside it under a dated name)')
    if not os.path.isfile(unit.template_path):
        raise Refused('kit/RUN-START-RECORD-TEMPLATE.md is not there')
    template = unit.text(unit.template_path)
    ctx = RecordContext(unit)
    text, unfilled, his = render_record(unit, ctx, template)
    left = [m.group(0) for m in BLANK.finditer(text)]
    if len(left) != len(his) and not unfilled:
        unfilled.append('blanks left that are not the author\'s: ' + ', '.join(x for x in left if x not in [b for _, b in his]))
    if unfilled:
        raise Refused('the record is not written, because a blank could not be filled or a value does not agree:\n#   ' + '\n#   '.join(unfilled))
    if ctx.statement in text:
        raise Refused('the record would carry the statement, which only the author makes. Nothing was written.')
    bad = sorted({ch for ch in text if ord(ch) > 127})
    if bad:
        raise Refused('the record would hold characters that are not ASCII: ' + ', '.join(repr(c) for c in bad))
    if any(d in text for d in DASHES):
        raise Refused('the record would hold an em or en dash')
    secret = secret_in_record(text)
    if secret:
        raise Refused(f'the record would hold a value shaped like a key or a token ({secret})')
    kept = keep_beside(unit, target) if os.path.lexists(target) else None
    data = text.encode('ascii')
    _write_file(target, data, exclusive=kept is None, deny=unit.deny)
    if unit.read(target) != data:
        raise Refused(f'{target} does not read back as written')
    theory = str((ctx.registry_records.get('theory') or {}).get('identifier') or '')
    kinds = [k for k, _ in his]
    out = [f'# written: {target}, {len(text.splitlines())} lines, SHA-256 {hashlib.sha256(data).hexdigest()}'
           + (f'; the earlier record is kept as {os.path.basename(kept)}' if kept else '') + '.',
           '# Filled from your own records; check each against what you know:',
           f'#   the registration {ctx.reg_id}, DOI {ctx.doi}, approved and public at {ctx.approved} (your set lines)',
           f'#   {theory} read REGISTERED at {stamp(ctx.registry_read)}, by the lane\'s pre-flight {ctx.lane["name"]} '
           f'(SHA-256 {ctx.lane_sha}), whose last row is at {stamp(ctx.ended)}']
    for p in unit.providers():
        n = p.get('name')
        key, row = ctx.rows[n]
        bal = unit.bench_preflight(n).get('balance') or {}
        out.append(f'#   {n}: key valid: yes; balance USD {usd_text(decimal.Decimal(str(row.get("balance_read_usd"))))}, '
                   f'{bal.get("currency")} {bal.get("amount")}, read at {bal.get("read_utc")} (your entry); spend limit set: yes')
    out += ['#   run/osf-presence.txt reads present',
            f'#   your seal: SEAL {ctx.seal.get("id")}, reviewed by {shown(ctx.seal.get("reviewed_by"))}; '
            f'FOLDER-MANIFEST.sha256 {ctx.manifest_sha}',
            f'# Yours to fill, because only you can state them ({len(his)} blanks):']
    if 'price' in kinds or 'price time' in kinds:
        times = ', '.join(f'{n} at {stamp(parse_utc(str(r.get("read_utc"))))}' for n, (_, r) in ctx.rows.items())
        out += ['#   the prices table: each price as the price page shows it today, and the time you read each page',
                f'#     (the lane recorded your answers to its questions for {times}: its times, after your answers)']
    if 'written' in kinds:
        out.append(f'#   Written at: the time you finish the record (the clock reads {stamp()} now)')
    if 'statement' in kinds:
        out += ['#   the statement: type it in its place, word for word as the bench checks it, once the rest is filled:',
                f'#     {ctx.statement}']
    out += ['# If either price differs from the registered one, stop: the run does not start (the record says so itself).',
            '# Paste the next line to open the record; fill your blanks, save, and read it whole:',
            f'open -e {shlex.quote(target)}',
            f'# then:  {unit.companion_cmd("advance")}']
    print('\n'.join(out))
    return 0


# ---- A4: advance

def done_lines(unit, s, exits):
    """The bench's done line for a step, with a note before it naming where its exit code was read (REVIEW-SAFETY F9)."""
    if not exits:
        return [unit.bench_cmd('done', s['id'])]
    _, where = unit.exit_evidence(s)
    note = f'step {s["id"]}: exit {" ".join(str(e) for e in exits)} read by the companion from {where}, not typed from the terminal'
    return [unit.bench_cmd('note', note), unit.bench_cmd('done', s['id'], '--exit', *[str(e) for e in exits])]


def next_commands(unit, s):
    """What the author gives for step s, to print behind #: his own commands, and the companion's where it does the glue."""
    adv = f'then:  {unit.companion_cmd("advance")}   (it catches up, so give it when you like)'
    if s.get('kind') == 'bench':
        return [unit.bench_cmd('prepare')]
    regist = s.get('waits') and not unit.registered() or any(c.get('check') == 'registered' for c in s['pass_rule'])
    if regist:
        lines = [] if unit.registered() else ['your clicks first; then record what the registry shows (each <...> is yours to write):']
        for bid, meta in unit.blank_table().items():
            if not unit.blanks().get(bid) and re.search('regist', f'{bid} {meta.get("what", "")}', re.I):
                lines.append(f'  {unit.bench_cmd("set", bid)} <{meta.get("what", "value")}>')
        return lines + [adv]
    if s.get('preflight'):
        # A passed pre-flight of the lane within its six hours is not given again: its entries come next (REVIEW-VALUE FIX 1).
        rec = unit.newest_lane_record()
        st = parse_utc(str(rec['data'].get('utc', ''))) if rec else None
        if rec is not None and st is not None and not unit.lane_record_problems(rec) and within_six(st):
            return [f'the lane\'s pre-flight {rec["name"]} passed; paste what this prints:',
                    f'  {unit.companion_cmd("preflight-lines")}', adv]
        return (['the lane\'s pre-flight, yours: answer its questions from the billing and price pages you read today:'] +
                [f'  {c}' for c in unit.readback_commands()] +
                ['then paste what this prints:', f'  {unit.companion_cmd("preflight-lines")}', adv])
    if s in shell_steps(unit):
        keys = [c['run'] for c in s['commands'] if unit.is_key_export(c['run'])]
        return (['your key exports, each with your keychain label (the companion never writes or reads a key):'] +
                [f'  {k}' for k in keys] + ['then paste what this prints:', f'  {unit.companion_cmd("env", "--write")}', adv])
    if s.get('run_start'):
        path = unit.record_path()
        if os.path.isfile(path) and not os.path.islink(path):
            return ['your record is written: fill its blanks, make your statement in it, save, and read it whole:',
                    f'  open -e {shlex.quote(path)}', adv]
        return ['the run-start record from your records; then fill your blanks in it, as it says:',
                f'  {unit.companion_cmd("record-start")}', adv]
    cmds = [unit.render(c['run']) for c in s['commands'] if not EVIDENCE_ONLY.search(c['run'])]
    return ([f'step {s["id"]}\'s command{"s" if len(cmds) > 1 else ""}, yours:'] + [f'  {c}' for c in cmds] + [adv]) if cmds else [adv]


def reading_lines(unit, s, done):
    """B1: a reading is the author's own act. The cat is printed to paste; its done line only behind #, for him to type."""
    out = [f'# Step {s["id"]} ({s.get("title", "")}) is your reading. Paste the next line to print what you read:']
    for c in s['commands']:
        cmd = unit.render_paths(c['run'])
        try:
            target = shlex.split(cmd)[1:]
        except ValueError:
            target = []
        for t in target:
            if '$' in t or not os.path.isabs(t):
                raise Refused(f'the reading of step {s["id"]} names {t}, which the companion cannot check: give it from the run sheet yourself')
            _guard(t, unit.deny, unit.tokens)              # never a look record, the private folder or a key-named file
        out.append(cmd)
    out += [f'# When you have read it (run sheet, step {s["id"]}), give the step yourself:', f'#   {unit.bench_cmd("done", s["id"])}']
    # REVIEW-CORRECTNESS N6: the reading must come before the lane's later steps (for Unit 83, the runtime freeze).
    named = {STATE_FIELD.match(str(c.get('field', ''))).group(1) for t in unit.steps()[:unit.steps().index(s) + 1]
             for c in t['pass_rule'] if c.get('check') == 'json_field_equals' and STATE_FIELD.match(str(c.get('field', '')))}
    beyond = [k for k, v in unit.lane_done().items() if v == 'done' and k not in named]
    if named and beyond:
        out.append(f'# note: the lane records {", ".join(beyond)} as done already, so this reading no longer comes before '
                   f'{"them" if len(beyond) > 1 else "it"}: write that in unit/run/DEFECT-LOG.md.')
    return out


def cmd_advance(unit, opts):
    unit.require_bench()
    drift = unit.drift()
    if drift:
        raise Refused('the folder differs from FOLDER-MANIFEST.sha256, and the bench records nothing until it is sealed again: '
                      + '; '.join(drift[:6]))
    done = set(unit.done())
    rs = unit.run_start_index()
    out = [f'# {unit.name}: the bench\'s lines whose evidence is present, in order (eden_lab_companion.py advance, {stamp()}).',
           '# Paste the lines that do not start with #; the bench checks each again. A command behind # is yours to type.']
    printed, stop, yours = 0, None, None
    for i, s in enumerate(unit.steps()):
        sid = s['id']
        if sid in done:
            continue
        if s.get('optional'):
            if unit.own_output_evidence(s) and not unit.is_reading_step(s) and (rs is None or i < rs or unit.steps()[rs]['id'] in done):
                ok, _, exits = unit.evaluate(s, done)
                if ok:
                    out += done_lines(unit, s, exits)
                    done.add(sid)
                    printed += 1
            continue
        if s.get('kind') == 'bench':
            stop = (s, [Absent(f'step {sid} is the bench\'s own copy-and-hash step')])
            break
        if s.get('waits') and not unit.registered():
            stop = (s, [Absent('it WAITS FOR REGISTRATION')])
            break
        ok, probs, exits = unit.evaluate(s, done)
        if any(c.get('check') == 'registered' for c in s['pass_rule']):
            probs = probs + unit.registration_problems()
        if s.get('preflight') or s.get('run_start'):
            rec = unit.newest_lane_record()
            probs = probs + unit.lane_record_problems(rec)
            before = unit.entries_before(rec)
            if before:
                probs.append(f'the bench\'s entries ({", ".join(before)}) were recorded before the lane\'s newest pre-flight began: '
                             f'record them again from it ({unit.companion_cmd("preflight-lines")})')
        if s.get('run_start'):
            sp = unit.seal_problem()
            if sp:
                probs.append(sp)
            missing = unit.bench_preflight_missing()
            if missing and not any(c.get('check') == 'preflight_complete' for c in s['pass_rule']):
                probs.append('the pre-flight is not complete: ' + '; '.join(missing))
            seen = unit.unit_commands_seen()
            if seen:
                probs.append('the run\'s files show a command of the unit after the pre-flight read-back (' + ', '.join(seen) +
                             '), so the record\'s statement is not true: the run does not start; write what happened in '
                             'unit/run/DEFECT-LOG.md')
            probs = probs + unit.record_problems(rec)
        probs = dedupe(probs)
        if probs:
            stop = (s, probs)
            break
        if unit.is_reading_step(s):
            out += reading_lines(unit, s, done)
            yours = s
            break
        if s.get('run_start'):
            out += [f'# Step {sid} ({s.get("title", "")}) marks the run started, and it is yours: your record is filled and agrees',
                    '# with the files. When you have read it once more, give the step yourself; the bench checks the record',
                    '# and keeps its SHA-256:', f'#   {unit.bench_cmd("done", sid)}']
            yours = s
            break
        out += done_lines(unit, s, exits)
        done.add(sid)
        printed += 1
    if yours is not None:
        nxt = unit.next_step(done | {yours['id']})
        warn, plain = lane_clock_lines(unit, yours, done) if unit.is_reading_step(yours) else entries_clock_lines(unit)
        out += warn
        if nxt is not None:
            out.append(f'# Then step {nxt["id"]} ({nxt.get("title", "")}):')
            out += [f'#   {c}' for c in next_commands(unit, nxt)]
        out += plain
    elif stop is not None:
        s, probs = stop
        warn, plain = lane_clock_lines(unit, s, done)
        if s.get('preflight') or s.get('run_start'):
            w2, p2 = entries_clock_lines(unit)
            warn, plain = warn + w2, plain + p2
        line = f', run sheet line {s["run_sheet_line"]}' if s.get('run_sheet_line') else ''
        if printed == 0:
            out.append('# Nothing to record yet.')
        out += warn
        if all(isinstance(p, Absent) for p in probs):
            out.append(f'# Next: step {s["id"]} ({s.get("title", "")}{line}). Give:')
        else:
            out.append(f'# Step {s["id"]} ({s.get("title", "")}{line}) has not passed:')
            out += [f'#   {p}' for p in probs if not isinstance(p, Absent)]
            out.append('# Next, yours to give:')
        out += [f'#   {c}' for c in next_commands(unit, s)]
        out += plain
    else:
        out.append('# Every step that is not optional is recorded once these lines are given.')
        for t in unit.steps()[(rs or 0) + 1:]:
            if t.get('optional') and t['id'] not in done and unit.own_output_evidence(t):
                out.append(f'# Left, optional: step {t["id"]} ({t.get("title", "")}). Give:')
                out += [f'#   {c}' for c in next_commands(unit, t)]
    print('\n'.join(out))
    return 0


# ---- A5: status

def cmd_status(unit, opts):
    """A short report, every line behind # (REVIEW-SAFETY F7; REVIEW-CORRECTNESS F3, F4). advance says what to give."""
    unit.require_bench()
    b, done = unit.blanks(), unit.done()
    out = [f'# {unit.name}: the lab bench\'s state, read by the companion at {stamp()}. The run sheet is the authority; the bench records.']
    if unit.registered():
        left = unit.window_left()
        out.append(f'# Registration {shown(b.get("registration_id") or "(identifier not recorded)")}: approved and public at '
                   f'{b.get("approved_public_utc")}' + (f'; {left} hours left in the window.' if left is not None else '.'))
    else:
        out.append('# Registration: not yet recorded as approved and public, so only step 1.1 (bench.py prepare) and the seal may be done.')
    seal, sp, drift = (unit.cfg or {}).get('seal') or {}, unit.seal_problem(), unit.drift()
    out.append('# Seal: ' + (f'your entry of {seal.get("utc")}, reviewed by {shown(seal.get("reviewed_by"))}.' if not sp else sp + '.'))
    out.append('# Folder: ' + ('it matches FOLDER-MANIFEST.sha256.' if not drift else
                               f'it differs from FOLDER-MANIFEST.sha256 ({len(drift)}): nothing is recorded until it is sealed again.'))
    must = [s for s in unit.steps() if not s.get('optional')]
    nxt = unit.next_step()
    out.append(f'# Steps recorded: {", ".join(s["id"] for s in unit.steps() if s["id"] in done) or "none"} '
               f'({sum(1 for s in must if s["id"] in done)} of the {len(must)} that are not optional)'
               + (f'; next: {nxt["id"]}, {nxt.get("title", "")}.' if nxt else '; every one that is not optional is recorded.'))
    rs = unit.run_start_index()
    started = rs is not None and unit.steps()[rs]['id'] in done
    if unit.registered() and not started:
        es = unit.entries()
        oldest = unit.entries_oldest()
        out.append(f'# The bench\'s pre-flight entries: {sum(1 for e in es if not e[2])} of {len(es)} stand'
                   + (f'; {six_hours_words(oldest, "the oldest read")}.' if oldest else '.'))
        out += [f'#   not standing: {why}' for _, _, why in es if why and not isinstance(why, Absent)]
    if unit.registered():
        rec = unit.newest_lane_record()
        if rec is None:
            out.append('# The lane\'s pre-flight: no record yet.')
        else:
            probs = unit.lane_record_problems(rec)
            st = parse_utc(str(rec['data'].get('utc', '')))
            out.append(f'# The lane\'s newest pre-flight: {rec["name"]}, ' +
                       (f'PASSED, {six_hours_words(st, "begun")}.' if not probs else 'NOT PASSED: ' + '; '.join(probs) + '.'))
        out.append('# The lane\'s own record: ' + unit.lane_summary() + '.')
        warn, plain = lane_clock_lines(unit, nxt, done)
        out += warn + plain
    out.append(f'# What now:  {unit.companion_cmd("advance")}')
    print('\n'.join(out))
    return 0


# ---- The command line (no parser that reads the terminal or the environment).

USAGE = '\n'.join(('# ' + line).rstrip() for line in """usage: python3 tools/research/eden_lab_companion.py COMMAND UNIT_DIR [option]

  env UNIT_DIR [--write]        the non-secret shell block of the shell step, safe to source in any shell
  preflight-lines UNIT_DIR      the bench's pre-flight entries, from the lane's newest pre-flight record
  record-start UNIT_DIR [--force]   unit/run/RUN-START-RECORD.md from your records; your blanks are left for you
  advance UNIT_DIR              the bench's lines whose evidence is present, in order, and what is yours next
  status UNIT_DIR               a short report: the steps, the pre-flight clocks, and what to give next

UNIT_DIR is the unit's lab folder, such as /Users/michaeleastwood/Eden-Lab/unit-83. The companion prints; the author
types each command that is his; the bench checks and records.""".splitlines())

COMMANDS = {'env': cmd_env, 'preflight-lines': cmd_preflight_lines, 'record-start': cmd_record_start,
            'advance': cmd_advance, 'status': cmd_status}


def parse_args(argv):
    args = list(argv)
    if not args or args[0] in ('-h', '--help', 'help'):
        return None
    cmd = args.pop(0)
    if cmd not in COMMANDS:
        raise UsageError(f'unknown command {shown(cmd)!r}')
    opts, pos = {'write': False, 'force': False}, []
    for a in args:
        if a == '--write':
            opts['write'] = True
        elif a == '--force':
            opts['force'] = True
        elif a.startswith('-'):
            raise UsageError(f'unknown option {shown(a)}')
        else:
            pos.append(a)
    if len(pos) != 1:
        raise UsageError('give one UNIT_DIR')
    if opts['write'] and cmd != 'env':
        raise UsageError('--write belongs to env')
    if opts['force'] and cmd != 'record-start':
        raise UsageError('--force belongs to record-start')
    return cmd, pos[0], opts


def main(argv=None):
    try:
        parsed = parse_args(sys.argv[1:] if argv is None else argv)
    except UsageError as e:
        print(commented(str(e)) + '\n' + USAGE)
        return 2
    if parsed is None:
        print(USAGE)
        return 0
    cmd, lab, opts = parsed
    try:
        return COMMANDS[cmd](Unit(lab), opts)
    except Refused as e:
        print(commented(f'REFUSED: {e}'))
        return 1
    except Exception as e:          # a defect of the companion: still nothing that can run if the output is pasted
        print(commented(f'ERROR: a defect of the companion ({type(e).__name__}: {e}); tell T2-research. The bench checks every line again.'))
        return 3


if __name__ == '__main__':
    sys.exit(main())
