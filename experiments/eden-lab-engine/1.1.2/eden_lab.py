#!/usr/bin/env python3
"""The Eden Lab engine, version 1.1.2: the author starts one command, and it runs a sealed Eden-Lab unit's registered
steps itself, in the bench's order, through the unit's own sealed bench, which stays the authority.

T2-research, 24 October 2026, for the author's words of that day (SD-119, read with SD-107; decisions E185 and E186 in
pm/research/T2-DECISIONS-FOR-REVIEW-2026-10-11.md). Its first use is optional: Unit 83's paid run, beside the manual
route on his morning sheet. Its first built-for use is Unit 06b. ENGINE-NOTES.md beside this file gives the design and
every decision with its reason.

  python3 eden_lab.py plan UNIT_DIR     the whole sequence the run would follow from the unit's present state, with
                                        each command as the bench renders it; it runs nothing and starts no process
  python3 eden_lab.py status UNIT_DIR   where the run stands, in the bench's own words and the engine's records
  python3 eden_lab.py run UNIT_DIR      the run, in an ordinary terminal logged into no AI

What it does. It checks the folder against its seal and runs the bench's own selfcheck, checks free disk against the
unit's floor, reads each registration's public state from OSF's public API and records it with the bench's set command,
asks once for each keychain label and checks that the item is there (offering to create it, so that the keychain itself
asks for the key), and then runs each step of kit/STEPS.json in the bench's order: each command exactly as the bench
renders it, in one persistent bash started with --noprofile --norc, so that the shell step's exports hold for every
later step. Each command's exit status comes back on a channel of its own, a named pipe that the command's output never
reaches. Each step is recorded with the bench's own done command, and the bench's verdict is shown. It stops at the
first failure or refusal, and it never retries a failed command by itself.

What stays the author's. His yes at the attestation (the lane asks for it, in his terminal); a balance where no
provider interface gives one (the engine opens the billing page; he types the figure); his reading at a reading step
(Unit 83's 4.6); the prices he reads and his statement in the run-start record, and his yes that marks the run started;
his "run" before every paid command; and his choice at every stop. Nothing is pre-filled.

What it never does. It never runs inside an AI session (it refuses on any AI tool's environment marker), in a terminal
multiplexer or a remote session, in any terminal but Terminal or iTerm, or without an interactive terminal, and nothing
runs until he has read what will run and typed start; it never runs beside another session on the same unit (it holds
the unit's lock, lab/engine/ENGINE.lock, for the whole session); it never reads a key or a token (the shell's own
command substitution takes each key from the keychain inside the shell, as the run sheet writes it); it never prints a
variable's value or echoes a command with its variables expanded; it calls no network address but OSF's public API, by
GET and with no personal identifier; it writes nothing in the sealed parts of the folder, nor in unit/workspace or
unit/run except through the unit's own commands, the run-start record and the defect log the run sheet asks for; it
never removes or moves a file; it runs the unit's code only as the bench's own step commands, after the registration,
exactly as the run sheet gives them.

Standard library only. Python 3.9 or later. Release 1.0.1: release 1.0 as repaired after its refute, with the two fixes
and the one note of T4-research's read of 1.0 (REPAIR-LOG.md beside this file). Prepared release 1.0.2: the registry-date
correction C-171. Release 1.1 (9 November 2026, for Unit 83b): 1.0.2 with four generalisations, each read from the unit's
profile and inert for a unit whose profile does not ask for it: a profile inside the unit's sealed pack, read only at the
bytes the folder's manifest lists (load_pack_profile); a lane pre-flight whose record the profile describes
(lane_preflight_record), which the engine reads itself for the bench's entries and the six-hour clock; exit statuses a
step's pass rule decides, and exit statuses that mean waiting (exits_the_bench_decides, waiting_exits); and the lane's
step that holds the first look (send_lines.look_step). ENGINE-NOTES.md gives each with its reason.
Release 1.1.2 (19 November 2026, for Unit 83b): 1.1 with release 1.1.1's correction and the repairs of T4-research's
static read of 1.1 (D1 to D13). Every row check the profile names for the lane's pre-flight record is required, and a key
or model failure stops the run. A status the profile leaves to the bench is honoured only where the step's pass rule reads
the exit status, and never for a paid step. A profile may add a paid step, never remove one. On the run-start record, a
yes-or-no column takes only yes or no and stops on no, the row's pages are opened before he is asked, a record that names
superseded pre-flight entries is never kept, and a spend limit is checked against the lane's own record. A blank written
into a command as it stands holds no space and no shell character, and keeps the form its name gives. The keychain and
the browser are started by their full paths. The keys leave the shell once no step still to record reads one. The plan
names the statuses a step's profile decides or waits on; the line he sends names a first look stopped without a sealed
record; two read errors end cleanly. ENGINE-NOTES.md gives each repair with T4-research's finding.
"""
import contextlib
import datetime as dt
import decimal
import errno
import fcntl
import hashlib
import io
import json
import math
import os
import re
import secrets
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import termios
import time
import types
import urllib.error
import urllib.request

VERSION = '1.1.2'
ACTOR = 'Eden Lab engine 1.1.2'
ENGINE_FILE = os.path.abspath(__file__)
ENGINE_DIR = os.path.dirname(ENGINE_FILE)
PROFILE_DIR = os.path.join(ENGINE_DIR, 'profiles')
PROFILE_SCHEMA = 'eden-lab-engine-profile/1'
# The bench this engine was written and tested against: the bench factory's generic engine, version 1.2, which is the
# same bytes in every unit the factory builds (Unit 83's bench/bench.py among them). Any other bench is refused.
KNOWN_BENCHES = {
    '1fa82fe465bfa955180f3f61e274bf379d21e58eba7924dfe2025fb56afad3e1':
        'eden-lab-bench 1.2, made by tools/research/eden_lab_bench_factory.py 1.2',
}
BENCH_STATE_ENGINES = ('eden-lab-bench 1.2',)
BENCH_NAMES_USED = ('main', 'load', 'steps', 'steps_doc', 'providers', 'providers_doc', 'step_by_id', 'next_step',
                    'registered', 'render_cmd', 'shell_setup', 'describe', 'preflight_state', 'gate_problems',
                    'manifest_drift', 'seal_problem', 'is_registration_step', 'runs_code', 'calls_net', 'lint_command',
                    'blank_table', 'exported_keys', 'run_start_index', 'placeholder_id', 'is_private', 'required_balance',
                    'forbidden_read', 'where', 'PLACEHOLDER', '_CACHE', 'SEAL_HINT')
# The lab companion, version 1.1: its pre-flight entries (preflight-lines) and its run-start record (record-start) are
# used exactly as they were reviewed (pm/research/T2-LAB-COMPANION-2026-10-21/), and only at those bytes.
COMPANION_FILE = 'eden_lab_companion.py'
COMPANION_SHA256 = '9f39d0d7e005d06d08b00be8050353c2c81477b8c744d356e7ad18b26b26f4a5'
COMPANION_VERSION = '1.1'
COMPANION_NAMES_USED = ('Unit', 'Refused', 'cmd_preflight_lines', 'RecordContext', 'render_record', 'safe_target',
                        'keep_beside', '_write_file', 'row_provider', 'table_cells', 'BLANK',
                        'NUMBER', 'STATEMENT_BLANK', 'secret_in_record', 'DASHES')

GIB = 1024 ** 3
SECURITY = '/usr/bin/security'      # release 1.1.2 (D10): the keychain's own program, by its full path, never by PATH
OPEN = '/usr/bin/open'              # release 1.1.2 (D10): the browser's opener, by its full path
INLINE_BLANK = re.compile(r'^[A-Za-z0-9._:/@%+=,-]+$')    # release 1.1.2 (D9): a blank the bench writes into a command
DEFAULT_DISK_FLOOR_GIB = 10.0
PREFLIGHT_HOURS = 6
CLOCK_MARGIN_MINUTES = 10           # a paid command starts only with at least this much of the lane's six hours left
RECORD_MARGIN_MINUTES = 30          # the run-start record is written only with at least this much of the entries' six
                                    # hours left, for his reading of it (else the pre-flight comes again first)
OPEN_DELAY_SECONDS = 1.0            # pages open just after the pre-flight command has begun, so its record's start time
                                    # comes before his reading
OPEN_TIMEOUT_SECONDS = 30           # a page that does not open within this is named for him to open himself
LOCK_WAIT_SECONDS = 5               # the unit's lock is waited for this long (a status read, T2's few seconds at 05:17)
DOI_RETRY_MINUTES = 15              # public and its DOI not minted yet: start again after this many minutes
OSF_API = 'https://api.osf.io/v2/registrations/'
OSF_USER_AGENT = 'eden-lab-engine/1.1.2'      # no email address and no personal identifier (the lab's privacy rule)
OSF_DOI_PREFIX = '10.17605/OSF.IO/'
DEFAULT_PATH = '/usr/bin:/bin:/usr/sbin:/sbin'
LOCK_NAME = 'ENGINE.lock'           # lab/engine/ENGINE.lock: one session on a unit at a time (flock, as /usr/bin/lockf)

EXIT_OK, EXIT_STOPPED, EXIT_USAGE, EXIT_WAITING, EXIT_REFUSED, EXIT_YOURS, EXIT_INTERRUPTED = 0, 1, 2, 3, 4, 5, 130

# Each unit's profile, pinned by its SHA-256: a profile steers his paid confirmations, the line he sends and the
# registry read, so it runs only at the bytes T4-research read with this release (SD-107, SD-119). A unit with no pinned
# profile is refused.
KNOWN_PROFILES = {
    'unit-83': 'c60a29d7e7ca452ad60d2b3bbfdc43b3047f8cf3bb6a6b46cb34f6b0133f6bf0',
}
# Release 1.1: a unit with no profile pinned above runs on the profile inside its own pack, as the factory's note N13 on D13
# foresaw, read only at the bytes the folder's FOLDER-MANIFEST.sha256 lists for it. The engine then refuses every step
# until the bench records the author's seal on that manifest (check_folder), so such a profile runs only as T4-research read
# the folder and as the author sealed it, and a kit revised before the seal needs no new engine release.
PACK_PROFILE = 'kit/ENGINE-PROFILE.json'

# What marks an AI tool's session in a process's environment, by name only (no value is ever read). His own terminal
# exports EDEN_SWARM_INLINE_MONITOR from his shell profile, so the swarm's prefix as a whole is not a marker; the lane
# names that a lane session carries are.
AI_MARKER_NAMES = ('CLAUDECODE', 'CLAUDE_CODE_ENTRYPOINT', 'CLAUDE_CODE_SESSION_ID', 'CLAUDE_PID', 'CLAUDE_JOB_DIR',
                   'AI_AGENT', 'TERM_ID', 'EDEN_SWARM_TERM_ID', 'EDEN_SWARM_AGENT', 'EDEN_SWARM_TOOL', 'LEGAL_AI_AGENT',
                   'LEGAL_AI_SESSION_ID', 'GEMINI_CLI', 'OPENCODE', 'CURSOR_AGENT')
AI_MARKER_PREFIXES = ('CLAUDE_CODE_', 'CODEX_', 'OPENCODE_', 'AIDER_', 'GEMINI_CLI_', 'CURSOR_TRACE', 'CLINE_')
# Where the engine runs at all. A list of AI markers can never be complete (the refute's F8: tmux, an editor's terminal
# and Warp carry none), so the terminal itself must be his own: Terminal or iTerm, read from TERM_PROGRAM (the one value
# the engine reads from the environment, which names the terminal application and nothing else), with no terminal
# multiplexer (whose panes any process on the machine can read and type into) and no remote session.
TERMINALS = {'Apple_Terminal': 'Terminal', 'iTerm.app': 'iTerm'}
NOT_HIS_TERMINAL = {'TMUX': 'a tmux session', 'STY': 'a screen session', 'SSH_CONNECTION': 'a remote (ssh) session',
                    'SSH_TTY': 'a remote (ssh) session', 'SSH_CLIENT': 'a remote (ssh) session'}
# What the persistent shell never takes from the environment: a start-up file, inherited shell options (an exported
# SHELLOPTS can carry xtrace, which would print every value), a trace prompt or descriptor, and exported functions,
# which could stand in for a command of the run sheet. Every variable named like a key or a token (KEY or TOKEN as a
# word of its name) is withheld as well: the run sheet's own lines put the registered keys in the shell from the
# keychain, and no key of his own profile (his OSF_TOKEN among them) ever reaches the study's processes.
SHELL_ENV_DROP = ('BASH_ENV', 'ENV', 'SHELLOPTS', 'BASHOPTS', 'PS4', 'BASH_XTRACEFD', 'CDPATH', 'GLOBIGNORE', 'IFS',
                  'PROMPT_COMMAND')

UTC_FORM = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$')
ANY_UTC = re.compile(r'^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|\+00:00)$')
PLACEHOLDER = re.compile(r'<([A-Z][A-Z0-9 _-]{2,})>')               # a blank in a run-sheet command (the bench's form)
SHELL_REF = re.compile(r'\$\{?([A-Z][A-Z0-9_]*)\}?')
EXIT_IDIOM = re.compile(r'^(?P<pre>.*\S)\s*;\s*(?P<post>echo\s+"exit \$\?")\s*$')
ASSIGN = re.compile(r'^\s*(export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
WRITES_INTO_UNIT = re.compile(r'>\s*"?\$\{?UNIT\}?/')
EVIDENCE_ONLY = re.compile(r'^\s*(ls|shasum|wc|tail|cat)\s')
RUNS_UNIT_CODE = re.compile(r'(\$PY\b|\$\{PY\}|\.venv[^/\s]*/bin/python|\bpython3?\s+(?:-[A-Za-z]+\s+)*(?:code|attachments)/)')
KEY_VAR_RE = re.compile(r'(^|_)(KEY|TOKEN)(_|$)')
VAR_NAME = re.compile(r'^[A-Z][A-Z0-9_]{0,63}$')
URL_RE = re.compile(r'https://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~%/?=&+:-]*)?')
SAFE_URL = re.compile(r'^https://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~%/?=&+:-]*)?$')
MONEY = re.compile(r'\b(USD|GBP|US dollars|pounds?)\b|[$\u00a3]\s?\d')
NUMBER_RE = re.compile(r'^\d+(?:\.\d+)?$')
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
RATE_IN_KIT = re.compile(r'dividing by (\d+(?:\.\d+)?)')
UNFINISHED = ('start', 'failed', 'refused', 'interrupted', 'stopped')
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

# The persistent shell. It reads one command line at a time from a named pipe, runs it with eval in this same shell (so
# exports and the working folder hold), and writes "<nonce> <exit status>" to a second named pipe. No descriptor of
# either pipe is open while a command runs, so a command and its children hold only descriptors 0 to 2, as in his own
# terminal, and its output cannot reach the status. "then" restores the previous command's status before it runs, so
# that the run sheet's "...; echo "exit $?"" prints exactly what it prints in his terminal; "cap" sends the command's
# standard output to a third pipe, which the engine reads and shows (the pre-flight's read-back lines only). The loop
# ends only on the engine's "quit" line: the engine holds a writer of its own on the commands pipe for the whole session,
# so that the pipe never reads as ended between two commands (the refute's B1: a writer closed late, just after the shell
# had opened the pipe again for its next line, read there as the end, and bash left its loop and exited).
SHELL_LOOP = r'''
set +o xtrace +o verbose +o errexit +o nounset 2>/dev/null
unset BASH_ENV ENV PS4 BASH_XTRACEFD 2>/dev/null
__eden_ret() { return "$1"; }
__eden_last=0
while IFS= read -r __eden_line < "$__eden_in"; do
  __eden_n=${__eden_line%% *}
  __eden_line=${__eden_line#* }
  __eden_m=${__eden_line%% *}
  __eden_c=${__eden_line#* }
  case $__eden_m in
    quit) break ;;
    run) __eden_ret 0; eval "$__eden_c" ;;
    cap) __eden_ret 0; { eval "$__eden_c"; } > "$__eden_cap" ;;
    then) __eden_ret "$__eden_last"; eval "$__eden_c" ;;
    *) __eden_ret 125 ;;
  esac
  __eden_last=$?
  { set +o xtrace +o verbose +o errexit +o nounset; } 2>/dev/null
  printf '%s %s\n' "$__eden_n" "$__eden_last" > "$__eden_out"
done
'''


# ---------------------------------------------------------------- small helpers

class Stop(Exception):
    """A clean stop: the engine says why and what to do next, and nothing more runs."""
    code = EXIT_STOPPED

    def __init__(self, message, code=None, manual=True):
        Exception.__init__(self, message)
        if code is not None:
            self.code = code
        self.manual = manual


class Waiting(Stop):
    code = EXIT_WAITING


class Refusal(Stop):
    code = EXIT_REFUSED


class YourStop(Stop):
    code = EXIT_YOURS


class Interrupted(Stop):
    code = EXIT_INTERRUPTED


class ShellEnded(Stop):
    pass


class StepFailed(Stop):
    def __init__(self, step, index, total, display, status):
        Stop.__init__(self, f'step {step["id"]} stopped at its command {index} of {total}, which ended with exit status '
                            f'{status}: {display}')
        self.step, self.index, self.status = step, index, status


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def stamp(t=None):
    return (t or utc_now()).strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_utc(v):
    """A UTC time as the bench writes it (Z) or as the lane writes it (+00:00), or None."""
    s = str(v or '').strip()
    if not ANY_UTC.fullmatch(s):
        return None
    try:
        return dt.datetime.fromisoformat(s.replace('Z', '+00:00')).astimezone(dt.timezone.utc)
    except ValueError:
        return None


def osf_z(v):
    """Normalise a registry time without dropping its offset or fractional seconds."""
    if not isinstance(v, str) or not re.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', v):
        return None
    try:
        t = dt.datetime.fromisoformat(v.replace('Z', '+00:00'))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        return registry_stamp(t)
    except (ValueError, OverflowError):
        return None


def registry_now():
    return dt.datetime.now(dt.timezone.utc)


def registry_stamp(t):
    return t.astimezone(dt.timezone.utc).isoformat().replace('+00:00', 'Z')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_bytes(path):
    if sealed_like(path) or sealed_like(os.path.realpath(path)):
        raise Stop(f'{os.path.basename(path)} is named like a key, a token or a sealed file, and the engine never opens one')
    with open(path, 'rb') as f:
        return f.read()


def sha256_file(path):
    return sha256_bytes(read_bytes(path))


def inside(base, p):
    base, p = os.path.abspath(base), os.path.abspath(p)
    return p == base or p.startswith(base.rstrip(os.sep) + os.sep)


def same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a).casefold() == os.path.realpath(b).casefold()


def name_words(name):
    spaced = re.sub(r'([a-z])([A-Z])', r'\1 \2', os.path.basename(str(name)))
    spaced = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', spaced)
    return [w.upper() for w in re.findall(r'[A-Za-z]+', spaced)]


def sealed_like(name):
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
    for tok in str(value).split():
        tok = tok.strip('"\'(),.;:')
        if re.match(r'^(sk-|AIza|ghp_|gho_|github_pat_|xox[abp]-|ya29\.)', tok) and len(tok) >= 12:
            return True
        if len(tok) >= 32 and re.fullmatch(r'[A-Za-z0-9_\-]+', tok) and re.search(r'[A-Za-z]', tok) and re.search(r'\d', tok):
            return True
    return False


def label_problem(label):
    """Why a keychain label cannot be recorded, or '': the bench's own rules (bench.py, cmd_set: no single quote, which
    would end the quoted label in the export line, and nothing shaped like a key), and no control character or line
    break, which no keychain item's label holds. Brackets, colons, commas, spaces and letters of any alphabet stand, as
    in the bench (the refute's F11)."""
    if not label:
        return 'a label is the name of an item in your keychain, and it cannot be empty'
    if "'" in label:
        return 'a label with a single quote would break the export line; give the item\'s label without it, or rename the item'
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in label):
        return 'a label holds no control character or line break'
    if len(label) > 255:
        return 'a label of more than 255 characters is not a keychain item\'s name'
    if looks_like_a_secret(label):
        return 'that is shaped like a key or a token, never a label: give the name of the item, not what it holds'
    return ''


def without_hand_command(words):
    """The lab companion's words without the command it gives for the hand route (after a colon and two spaces), which
    the engine gives itself."""
    return str(words).split(':  ')[0]


def real_date(v):
    """A calendar date written YYYY-MM-DD, or None."""
    if not DATE_RE.match(str(v or '')):
        return None
    try:
        return dt.datetime.strptime(v, '%Y-%m-%d').date()
    except ValueError:
        return None


def scrub(text):
    """Every token shaped like a key or a token, cut at spaces, =, quotes and brackets, is replaced before a line is kept.
    A SHA-256 or a git object name (hexadecimal) is a hash and stands."""
    def one(m):
        tok = m.group(0)
        bare = tok.strip(',.;:')
        if re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', bare):
            return tok
        return '(not kept: shaped like a key)' if looks_like_a_secret(bare) else tok
    return re.sub(r'[^\s="\'()`\[\]{}<>]+', one, str(text))


def number(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def free_bytes(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def write_engine_file(path, text, exclusive):
    """The one place the engine writes a file of its own: its records in lab/engine/ and the run sheet's defect log
    (unit/run/DEFECT-LOG.md, append-only). The caller has checked where the path lies. A link is never written through
    (O_NOFOLLOW), an exclusive write never replaces a file, and every other write is an append."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_EXCL if exclusive else os.O_APPEND)
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(text)


def split_exit_idiom(cmd):
    """(the list before, the echo) for a run-sheet line that ends ...; echo "exit $?", else None. The two run one after
    the other in the same shell, the echo with the list's status restored, which is the line's own meaning."""
    m = EXIT_IDIOM.match(cmd)
    if not m:
        return None
    pre = m.group('pre')
    try:
        shlex.split(pre)
    except ValueError:
        return None
    return pre, m.group('post')


def load_by_path(path, name, pins):
    """A module made from a file's source by compile and exec, so that nothing is cached and no bytecode is written
    beside it (the bench's folder is sealed). The bytes are checked against their pins before any line of them runs:
    (the module, its SHA-256), or (None, its SHA-256) for bytes no pin names, which are never executed."""
    src = read_bytes(path)
    digest = sha256_bytes(src)
    if digest not in pins:
        return None, digest
    mod = types.ModuleType(name)
    mod.__file__ = path
    exec(compile(src, path, 'exec', dont_inherit=True), mod.__dict__)
    return mod, digest


class _Tee(io.TextIOBase):
    def __init__(self, *outs):
        self.outs = outs

    def write(self, s):
        for o in self.outs:
            o.write(s)
        return len(s)

    def flush(self):
        for o in self.outs:
            o.flush()


# ---------------------------------------------------------------- the registry (OSF's public API, by GET)

def osf_get(url):
    """One unauthenticated GET of OSF's public API: no key, no login, no cookie, no proxy taken from the environment,
    and no personal identifier in the request."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={'User-Agent': OSF_USER_AGENT, 'Accept': 'application/vnd.api+json'})
    with opener.open(req, timeout=30) as r:
        return json.loads(r.read().decode('utf-8'))


def read_registration(rid, fetch=osf_get, now_fn=registry_now):
    """A registration's public state, carried from tools/research/t2_registration_public_read.py (T2-research, 24 October
    2026; SHA-256 b9a6f5dd08f9419cc9cd4883420a693294fa7be4fc9e888c48016164c7450b64) with T4-research's fixes of that
    day: a 5xx, a 429 or any other failure is an ERROR, never "not public", and the DOI must have the registry's form.
    state is PUBLIC, PENDING, NOT-PUBLIC, PUBLIC-NO-DOI, WITHDRAWN or ERROR."""
    rid = str(rid or '').strip().lower()
    rec = {'registration_id': rid, 'address': f'https://osf.io/{rid}/', 'source': OSF_API + rid + '/', 'doi': None,
           'state': 'ERROR', 'why': ''}
    if not re.fullmatch(r'[a-z0-9]{5}', rid):
        rec['why'] = 'an OSF registration identifier is five letters or digits'
        return rec
    rec['receipt_schema'] = 'eden.engine-registration-read/2'
    rec['read_started_at_utc'] = registry_stamp(now_fn())
    rec['read_at_utc'] = rec['read_started_at_utc']
    try:
        d = fetch(OSF_API + rid + '/')
        rec['read_at_utc'] = registry_stamp(now_fn())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            rec.update(state='NOT-PUBLIC', why=f'HTTP {e.code}: private, or pending until the registry approves it')
        else:
            rec['why'] = f'HTTP {e.code}: the registry did not answer as it should, so nothing is known'
        return rec
    except Exception as e:                      # a network or parse failure: never "not public"
        rec['why'] = f'the read failed ({type(e).__name__}: {e})'
        return rec
    at = d.get('data', {}).get('attributes') if isinstance(d, dict) and isinstance(d.get('data'), dict) else None
    if not isinstance(at, dict):
        rec['why'] = 'the reply holds no registration attributes'
        return rec
    rec.update(title=at.get('title'), public=bool(at.get('public')), withdrawn=bool(at.get('withdrawn')),
               pending=bool(at.get('pending_registration_approval')) or bool(at.get('pending_embargo_approval')),
               date_registered=osf_z(at.get('date_registered')), date_modified=osf_z(at.get('date_modified')))
    rec['registry_dates_raw'] = {k: at.get(k) for k in ('date_registered', 'date_modified')}
    rec['date_parse_warnings'] = [k for k, value in rec['registry_dates_raw'].items()
                                  if value is not None and rec[k] is None]
    rec['approval_event_utc'] = None
    rec['approval_event_basis'] = 'not established by the public-state and identifier responses'
    rec['public_observed_by_utc'] = (rec['read_at_utc'] if rec['public'] and not rec['pending']
                                    and not rec['withdrawn'] else None)
    if rec['withdrawn']:
        rec.update(state='WITHDRAWN', why='the registry shows this registration as withdrawn')
        return rec
    if not rec['public'] or rec['pending']:
        rec.update(state='PENDING' if rec['pending'] else 'NOT-PUBLIC',
                   why='pending approval' if rec['pending'] else 'not public yet')
        return rec
    # The DOI. A failed read of the identifiers (a 429, a 5xx, any other failure) is an ERROR: nothing is known, so it is
    # never read as "no DOI yet" (D20; the refute's B2). Only a reply that answers and holds no DOI is PUBLIC-NO-DOI.
    try:
        ids = fetch(OSF_API + rid + '/identifiers/')
    except urllib.error.HTTPError as e:
        rec['why'] = f'the identifiers read failed (HTTP {e.code}), so whether a DOI is minted is not known'
        return rec
    except Exception as e:
        rec['why'] = f'the identifiers read failed ({type(e).__name__}: {e}), so whether a DOI is minted is not known'
        return rec
    if not isinstance(ids, dict) or not isinstance(ids.get('data'), list):
        rec['why'] = 'the identifiers reply holds no list of identifiers, so whether a DOI is minted is not known'
        return rec
    for i in ids['data']:
        a = i.get('attributes') if isinstance(i, dict) else None
        if isinstance(a, dict) and a.get('category') == 'doi':
            rec['doi'] = a.get('value')
    if rec['doi'] is None:
        rec.update(state='PUBLIC-NO-DOI', why='it is public, and its DOI is not minted yet')
        return rec
    if str(rec['doi']).upper() != OSF_DOI_PREFIX + rid.upper():
        rec['why'] = f'the DOI read, {rec["doi"]}, is not the registry form {OSF_DOI_PREFIX}{rid.upper()}'
        return rec
    rec['approved_public_utc'], rec['approved_public_basis'] = approval_time(rec)
    rec.update(state='PUBLIC', why='')
    return rec


def approval_time(rec):
    """Legacy bench field: a whole-second observation upper bound, never an approval-event estimate."""
    read = parse_utc(rec.get('public_observed_by_utc'))
    if read is None:
        return None, 'no confirmed public-state observation'
    if read.microsecond:
        read = (read + dt.timedelta(seconds=1)).replace(microsecond=0)
    return stamp(read), 'public-response observation bound, rounded up to a whole second; exact approval time is unknown'


def next_approval_run(now, submitted=None):
    """OSF approves a registration at its daily run at 05:00 UTC, the first after two days from the submission."""
    floor = max(now, submitted + dt.timedelta(days=2)) if submitted else now
    t = floor.replace(hour=5, minute=0, second=0, microsecond=0)
    return t if t > floor else t + dt.timedelta(days=1)


def latest_approval_run(now, submitted):
    """The latest daily approval run (05:00 UTC) at or before now that could approve a registration submitted then, or
    None when none has come yet (a registration public before it was approved by its own administrator)."""
    first = next_approval_run(submitted, submitted)
    t = now.replace(hour=5, minute=0, second=0, microsecond=0)
    if t > now:
        t -= dt.timedelta(days=1)
    return t if t >= first else None


# ---------------------------------------------------------------- the bench, loaded by path

class Bench:
    """The unit's own sealed bench, loaded from bench/bench.py. Every record goes through its main(), the same code the
    author's command line runs; the engine reads its tables and renders its commands with its own functions."""

    def __init__(self, engine):
        self.engine = engine
        self.path = os.path.join(engine.lab, 'bench', 'bench.py')
        if not os.path.isfile(self.path):
            raise Refusal(f'{engine.lab} holds no bench/bench.py: give a unit\'s lab folder, such as '
                          '/Users/michaeleastwood/Eden-Lab/unit-83')
        self.m, self.sha256 = load_by_path(self.path, 'eden_lab_unit_bench', KNOWN_BENCHES)
        if self.m is None:
            raise Refusal(f'bench/bench.py is not a bench this engine was written for (SHA-256 {self.sha256}); engine '
                          f'{VERSION} runs only {", ".join(sorted(KNOWN_BENCHES.values()))}. Nothing was run.')
        missing = [n for n in BENCH_NAMES_USED if not hasattr(self.m, n)]
        if missing:
            raise Refusal('bench/bench.py lacks what the engine uses: ' + ', '.join(missing))

    def call(self, args, actor=True, echo=True):
        """One bench command through its own main(), as the author would type it; (exit code, its words)."""
        argv = (['--actor', ACTOR] if actor else []) + [str(a) for a in args]
        buf = io.StringIO()
        sink = _Tee(self.engine.out, buf) if echo else buf
        code = 0
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            try:
                self.m.main(argv)
            except SystemExit as e:
                if e.code is None:
                    code = 0
                elif isinstance(e.code, int):
                    code = e.code
                else:
                    code = 1
                    sink.write(str(e.code) + '\n')
        text = buf.getvalue()
        self.engine.log_bench(argv, code, text)
        return code, text

    def fresh(self):
        self.m._CACHE.clear()

    def state(self):
        self.fresh()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                return self.m.load()
            except SystemExit as e:
                raise Stop(f'the bench could not read its state: {e.code}')

    def steps(self):
        self.fresh()
        return self.m.steps()

    def step(self, sid):
        self.fresh()
        return self.m.step_by_id(sid)

    def steps_doc(self):
        self.fresh()
        return self.m.steps_doc()

    def providers(self):
        self.fresh()
        return self.m.providers()

    def providers_doc(self):
        self.fresh()
        return self.m.providers_doc()

    def blank_table(self):
        self.fresh()
        return self.m.blank_table()

    def next_step(self, cfg):
        self.fresh()
        return self.m.next_step(cfg)

    def preflight_state(self, cfg):
        self.fresh()
        return self.m.preflight_state(cfg)

    def run_start_index(self):
        self.fresh()
        return self.m.run_start_index()

    def render(self, run, cfg):
        return self.m.render_cmd(run, cfg)

    def shell_setup(self, cfg):
        self.fresh()
        return list(self.m.shell_setup(cfg))

    def key_vars(self):
        self.fresh()
        names = {p.get('key_env') for p in self.m.providers() if p.get('key_env')}
        names |= set((self.m.providers_doc().get('keys_ruled_out') or {}).keys())
        names |= {v for v, _ in self.m.exported_keys()}
        return sorted(n for n in names if isinstance(n, str) and VAR_NAME.match(n))


# ---------------------------------------------------------------- the engine's own records, in lab/engine/

class Records:
    """TRANSCRIPT.md (the rendered command text, each exit status and the bench's own words; never a command's output,
    a key or a private label) and ATTEMPTS.jsonl (each step's attempts), in lab/engine/: outside the folder's seal and
    outside unit/workspace and unit/run, which step 5.1 hashes. Both are only ever appended to."""

    def __init__(self, lab, session):
        self.lab, self.session = lab, session
        self.dir = os.path.join(lab, 'lab', 'engine')
        self.transcript = os.path.join(self.dir, 'TRANSCRIPT.md')
        self.attempts_path = os.path.join(self.dir, 'ATTEMPTS.jsonl')

    def guarded(self, path):
        labdir = os.path.join(self.lab, 'lab')
        for p in (labdir, self.dir):
            if os.path.islink(p):
                raise Stop(f'{p} is a link, and the engine never writes through one')
        if not os.path.isdir(labdir):
            raise Stop(f'{labdir} is not a folder: the bench makes it (python3 bench/bench.py init)')
        if not os.path.isdir(self.dir):
            os.mkdir(self.dir, 0o755)
        if os.path.islink(path) or (os.path.lexists(path) and not os.path.isfile(path)):
            raise Stop(f'{path} is not a plain file of the engine\'s own')
        if not inside(os.path.realpath(self.dir), os.path.realpath(path)):
            raise Stop(f'{path} lies outside lab/engine/, where the engine keeps its records')
        return path

    def line(self, text):
        path = self.guarded(self.transcript)
        if not os.path.exists(path):
            write_engine_file(path, f'# Eden Lab engine {VERSION}: the transcript of {os.path.basename(self.lab)}\n\n'
                                    'One line for each act: its UTC time, the session, and what the engine did. It keeps '
                                    'the rendered command text, each exit status and the bench\'s own words; never a '
                                    'command\'s output, a key or a private label.\n\n', exclusive=True)
        write_engine_file(path, f'- {stamp()} [{self.session}] {scrub(text)}\n', exclusive=False)

    def attempt(self, step_id, event, **detail):
        row = dict({'utc': stamp(), 'session': self.session, 'step': step_id, 'event': event}, **detail)
        write_engine_file(self.guarded(self.attempts_path), scrub(json.dumps(row, sort_keys=True)) + '\n', exclusive=False)

    def receipt(self, name, doc):
        path = self.guarded(os.path.join(self.dir, name))
        write_engine_file(path, json.dumps(doc, indent=2, sort_keys=True) + '\n', exclusive=True)
        return path

    def lock(self, wait=LOCK_WAIT_SECONDS):
        """The unit's lock, lab/engine/ENGINE.lock, held for the whole session (the refute's F3): a second engine on the
        same unit, or T2-research's 05:17 action run under /usr/bin/lockf -k -t 0 on the same file, cannot write the
        bench's state while it is held. The lock is the kernel's (flock), so it ends with the process however it ends;
        the file is never removed. (the descriptor, or None when another holds it after wait seconds)."""
        path = self.guarded(os.path.join(self.dir, LOCK_NAME))
        if not os.path.lexists(path):
            write_engine_file(path, '', exclusive=False)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError as e:
                if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EINTR):
                    os.close(fd)
                    raise
            if time.monotonic() >= deadline:
                os.close(fd)
                return None
            time.sleep(0.1)

    def lock_holder(self):
        """For status: whether a session holds the unit's lock now, read without taking it for longer than a moment."""
        path = os.path.join(self.dir, LOCK_NAME)
        if not os.path.isfile(path) or os.path.islink(path):
            return 'no engine session has held this unit yet'
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return 'a session holds this unit now (an engine in another window, or T2-research recording step 2.1)'
        finally:
            os.close(fd)
        return 'no session holds this unit now'

    def latest_attempts(self):
        out = {}
        if not os.path.isfile(self.attempts_path):
            return out
        for raw in read_bytes(self.attempts_path).decode('utf-8', 'replace').splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get('step'):
                out[row['step']] = row
        return out


# ---------------------------------------------------------------- the persistent shell

class Shell:
    """One bash for the whole run, started with --noprofile --norc, its standard input, output and error his terminal's.
    Commands and statuses pass through named pipes in a private temporary folder (mode 0700), which no command holds
    open: a status is "<nonce> <exit status>", the nonce fresh for each command and known only to the engine and the
    shell, so no output and no child process can stand in for it."""

    def __init__(self, engine, cwd, env):
        self.engine = engine
        self.dir = tempfile.mkdtemp(prefix='eden-lab-shell-', dir=engine.shell_tmp)
        self.fin, self.fout, self.fcap = (os.path.join(self.dir, n) for n in ('commands', 'status', 'capture'))
        for p in (self.fin, self.fout, self.fcap):
            os.mkfifo(p, 0o600)
        # The engine holds a writer of its own on the status and capture pipes, so that neither reads as ended between
        # commands; the shell opens each only while it writes. Its writer on the commands pipe (keep_in) is opened once
        # the shell first holds that pipe for reading, and is held until the quit line (the refute's B1).
        self.r_out = os.open(self.fout, os.O_RDONLY | os.O_NONBLOCK)
        self.keep_out = os.open(self.fout, os.O_WRONLY)
        self.r_cap = os.open(self.fcap, os.O_RDONLY | os.O_NONBLOCK)
        self.keep_cap = os.open(self.fcap, os.O_WRONLY)
        self.keep_in = None
        prologue = ''.join(f'{n}={shlex.quote(p)}\n' for n, p in (('__eden_in', self.fin), ('__eden_out', self.fout),
                                                                    ('__eden_cap', self.fcap)))
        self.proc = subprocess.Popen(['/bin/bash', '--noprofile', '--norc', '-c', prologue + SHELL_LOOP], cwd=cwd, env=env,
                                     stdin=engine.child_stdin, stdout=engine.child_stdout, stderr=engine.child_stdout,
                                     close_fds=True)
        self.buf = b''

    def run(self, cmd, mode='run', after_start=None):
        return self._do(cmd, mode, after_start)[0]

    def capture(self, cmd):
        return self._do(cmd, 'cap', None)

    def _do(self, cmd, mode, after_start):
        if any(ch in cmd for ch in '\n\r\x00'):
            raise Stop('a command holds a line break; the engine gives the shell one line at a time. Use the manual route.')
        # What he typed while the last command ran never answers this command's question (the refute's F2).
        flush = getattr(self.engine, 'flush_input', None)
        if flush is not None:
            flush()
        nonce = secrets.token_hex(16)
        self._send(f'{nonce} {mode} {cmd}\n'.encode('utf-8'))
        return self._wait(nonce, mode == 'cap', after_start)

    def _open_writer(self, seconds=30):
        """A writer on the commands pipe once the shell holds it for reading: until then an open for writing without
        waiting fails with ENXIO, and the shell holds it only while it waits for its next line."""
        deadline = time.monotonic() + seconds
        while True:
            try:
                return os.open(self.fin, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as e:
                if e.errno not in (errno.ENXIO, errno.EINTR):
                    raise
            if self.proc.poll() is not None:
                raise ShellEnded('the shell ended before it took the next command; nothing more was run')
            if time.monotonic() > deadline:
                raise Stop(f'the shell did not take the next command within {seconds} seconds; nothing more was run')
            time.sleep(0.005)

    def _send(self, data):
        fd = self._open_writer()
        try:
            if self.keep_in is None:
                # The shell is waiting for its first line, so a reader holds the pipe and this open cannot fail. From now
                # on the pipe always has a writer, and the shell can never read the end of it between two commands.
                self.keep_in = os.open(self.fin, os.O_WRONLY | os.O_NONBLOCK)
            os.set_blocking(fd, True)
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            self._after_write()
        except BrokenPipeError:
            raise ShellEnded('the shell ended before it took the next command; nothing more was run')
        finally:
            os.close(fd)

    def _after_write(self):
        """Nothing. The tests make the engine slow here, between its write and its close, which ended the shell before
        this repair (the refute's race proof: 10 sessions of 10)."""

    def _drain(self, fd, echo):
        got = bytearray()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                break
            if not chunk:
                break
            got += chunk
            if echo:
                self.engine.out.write(chunk.decode('utf-8', 'replace'))
                self.engine.out.flush()
        return bytes(got)

    def _wait(self, nonce, capture, after_start):
        hit = [False]

        def on_interrupt(signum, frame):
            hit[0] = True
        try:
            old = signal.signal(signal.SIGINT, on_interrupt)
        except ValueError:
            old = None
        began, fired, cap = time.monotonic(), after_start is None, bytearray()
        try:
            while True:
                ready, _, _ = select.select([self.r_out, self.r_cap], [], [], 0.5)
                if not fired and time.monotonic() - began >= self.engine.open_delay:
                    fired = True
                    with contextlib.suppress(Exception):
                        after_start()
                if self.r_cap in ready:
                    data = self._drain(self.r_cap, echo=capture)
                    if capture and len(cap) < 262144:
                        cap += data
                if self.r_out in ready:
                    self.buf += self._drain(self.r_out, echo=False)
                    while b'\n' in self.buf:
                        line, self.buf = self.buf.split(b'\n', 1)
                        parts = line.decode('ascii', 'replace').split(' ')
                        if len(parts) == 2 and parts[0] == nonce and parts[1].isdigit():
                            more = self._drain(self.r_cap, echo=capture)
                            if capture:
                                cap += more
                            if hit[0]:
                                raise Interrupted('you stopped the command with Ctrl-C')
                            return int(parts[1]), bytes(cap).decode('utf-8', 'replace')
                        raise Stop('the status pipe carried a line that is not the engine\'s own, so no status can be '
                                   'trusted; nothing more was run')
                if self.proc.poll() is not None:
                    if hit[0]:
                        raise Interrupted('you stopped the command with Ctrl-C, and the shell ended with it')
                    raise ShellEnded(f'the shell ended (exit status {self.proc.returncode}) while a command ran')
        finally:
            if old is not None:
                signal.signal(signal.SIGINT, old)

    def close(self):
        """The quit line, which is the only end of the shell's loop; then the engine's own writer is closed."""
        if self.proc.poll() is None:
            with contextlib.suppress(Stop, OSError):
                fd = self._open_writer(seconds=3)
                try:
                    os.set_blocking(fd, True)
                    os.write(fd, f'{secrets.token_hex(16)} quit -\n'.encode('ascii'))
                finally:
                    os.close(fd)
        if self.keep_in is not None:
            with contextlib.suppress(OSError):
                os.close(self.keep_in)
            self.keep_in = None
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.proc.wait(timeout=5)
        for fd in (self.r_out, self.keep_out, self.r_cap, self.keep_cap):
            with contextlib.suppress(OSError):
                os.close(fd)


# ---------------------------------------------------------------- the engine

class Engine:
    def __init__(self, lab, environ, interactive, out=None, ask=None, child_stdin=None, child_stdout=None,
                 fetch=None, sleep=None, disk_free=None, profile_dir=None, companion_path=None, open_delay=None,
                 shell_tmp=None, profile_pins=None, tty_fd=None, open_timeout=None, lock_wait=None, registry_clock=None,
                 programs=None):
        self.lab = os.path.abspath(str(lab))
        self._environ = environ
        self.interactive = bool(interactive)
        self.out = out if out is not None else sys.stdout
        self._ask = ask if ask is not None else input
        # His own terminal: what was typed before a question, or while a command ran, never answers it. The tests give a
        # terminal of their own (a pseudo-terminal) or none.
        if tty_fd is not None:
            self.tty_fd = tty_fd
        elif ask is None:
            try:
                self.tty_fd = sys.stdin.fileno()
            except (AttributeError, ValueError, OSError):
                self.tty_fd = None
        else:
            self.tty_fd = None
        self.child_stdin, self.child_stdout = child_stdin, child_stdout
        self.fetch = fetch or osf_get
        self.sleep = sleep or time.sleep
        self.registry_clock = registry_clock or registry_now
        self.disk_free = disk_free or free_bytes
        self.profile_dir = profile_dir or PROFILE_DIR
        self.profile_pins = KNOWN_PROFILES if profile_pins is None else profile_pins
        self.companion_path = companion_path
        self.open_delay = OPEN_DELAY_SECONDS if open_delay is None else open_delay
        self.open_timeout = OPEN_TIMEOUT_SECONDS if open_timeout is None else open_timeout
        self.lock_wait = LOCK_WAIT_SECONDS if lock_wait is None else lock_wait
        self.shell_tmp = shell_tmp
        self.session = secrets.token_hex(4)
        self.bench = self.C = self.profile = self.records = self.shell = None
        self.profile_source = None
        self.profile_sha = self.companion_sha = None
        self.setup_lines = None
        self.restored = False
        self.again_ok = set()
        self.lock_fd = None
        self.defects_noted = set()
        # Release 1.1.2 (D10): the keychain's program and the browser's opener by their full paths; only the tests give
        # other paths here (their fakes), and the command line has no way to.
        self.programs = dict({'security': SECURITY, 'open': OPEN}, **(programs or {}))
        self.keys_dropped = False

    # -- talking with him
    def say(self, *lines):
        for line in lines:
            self.out.write(str(line) + '\n')
        self.out.flush()

    def flush_input(self):
        """Pending terminal input is thrown away (tcflush, TCIFLUSH): before each of the engine's own questions (D17) and
        before each command it gives the shell (the refute's F2), so that a "yes" typed ahead never answers a question
        he has not read, the lane's attestation among them."""
        if self.tty_fd is not None:
            with contextlib.suppress(OSError, termios.error, ValueError):
                termios.tcflush(self.tty_fd, termios.TCIFLUSH)

    def ask(self, prompt):
        self.out.flush()
        self.flush_input()
        try:
            return str(self._ask(prompt)).strip()
        except EOFError:
            raise Stop('the terminal closed its input, so nothing more was run')

    def choose(self, prompt, options):
        while True:
            ans = self.ask(prompt).lower()
            if ans in options:
                if self.records:
                    self.records.line(f'his answer: {ans}')
                if ans == 'stop':
                    raise YourStop('you chose to stop here; nothing more was run, and the engine picks up here next time',
                                   manual=False)
                return ans
            self.say('  Type one of: ' + ', '.join(options) + '.')

    def log(self, text):
        if self.records:
            self.records.line(text)

    def log_bench(self, argv, code, text):
        shown = list(argv)
        if 'set' in shown:
            i = shown.index('set')
            if i + 2 < len(shown) and self.bench and self.bench.m.is_private(shown[i + 1]):
                shown[i + 2] = '(a private value, not kept)'
        words = ' | '.join(l.strip() for l in text.splitlines() if l.strip())
        self.log(f'bench {" ".join(shlex.quote(a) for a in shown)}: exit {code}' + (f'; it said: {words}' if words else ''))

    # -- the environment, read by name only (and TERM_PROGRAM, the name of the terminal application, by its value)
    def ai_markers(self):
        names = list(self._environ.keys())
        return sorted(n for n in names if n in AI_MARKER_NAMES or n.startswith(AI_MARKER_PREFIXES))

    def terminal_problem(self):
        """Why this is not his own terminal, or '' (the refute's F8). Only Terminal and iTerm are his; a multiplexer's
        pane and a remote session are refused, since a process other than his typing can read and drive them."""
        names = set(self._environ.keys())
        for name, what in NOT_HIS_TERMINAL.items():
            if name in names:
                return f'this terminal is {what} (its environment carries {name})'
        program = str(self._environ.get('TERM_PROGRAM') or '')
        if program not in TERMINALS:
            return ('this is not a Terminal or iTerm window (its TERM_PROGRAM is ' + (repr(program) if program else 'not set') +
                    '): an editor\'s or another tool\'s terminal can be driven by an AI')
        return ''

    def child_environment(self):
        env = dict(self._environ)
        for name in list(env):
            if name in SHELL_ENV_DROP or name.startswith('BASH_FUNC_') or KEY_VAR_RE.search(name.upper()):
                del env[name]
        if 'PATH' not in env:
            env['PATH'] = DEFAULT_PATH
        return env

    # -- loading
    def load(self):
        if not os.path.isdir(self.lab):
            raise Refusal(f'{self.lab} is not a folder: give a unit\'s lab folder, such as /Users/michaeleastwood/Eden-Lab/unit-83')
        for need in ('kit/STEPS.json', 'kit/PROVIDERS.json', 'bench/bench.py'):
            if not os.path.isfile(os.path.join(self.lab, need)):
                raise Refusal(f'{need} is not in {self.lab}: give a unit\'s lab folder')
        self.bench = Bench(self)
        self.load_profile()
        self.check_profile_exits()
        self.load_companion()

    def load_profile(self):
        """The unit's profile, at the bytes this release pins (the refute's F9): a profile steers his paid
        confirmations, the line he sends and the registry read, so a missing or changed one is refused."""
        name = os.path.basename(os.path.normpath(self.lab))
        path = os.path.join(self.profile_dir, name + '.json')
        pin = self.profile_pins.get(name)
        if pin is None:
            return self.load_pack_profile(name)
        if not os.path.isfile(path) or os.path.islink(path):
            raise Refusal(f'the engine\'s profile for {name} is not beside it ({path}). Nothing was run.')
        raw = read_bytes(path)
        if sha256_bytes(raw) != pin:
            raise Refusal(f'{path} is not the profile engine {VERSION} pins for {name} (its SHA-256 is {sha256_bytes(raw)}; the '
                          f'engine runs {pin}). Nothing was run.')
        self.check_profile_doc(name, path, raw)

    def load_pack_profile(self, name):
        """Release 1.1: the profile inside the unit's sealed pack, kit/ENGINE-PROFILE.json, for a unit with no profile
        pinned in the engine. It is read only at the bytes the folder's FOLDER-MANIFEST.sha256 lists for it, and the seal
        on that manifest is checked before any step (check_folder), so a changed profile stops the run as any changed file
        of the folder does."""
        path = os.path.join(self.lab, *PACK_PROFILE.split('/'))
        if not os.path.isfile(path) or os.path.islink(path):
            raise Refusal(f'engine {VERSION} has no reviewed profile for {name}: none is pinned in the engine, and the unit\'s '
                          f'pack holds no {PACK_PROFILE}. Each unit runs on a profile T4-research read (SD-107). Nothing was '
                          'run.')
        raw = read_bytes(path)
        listed = self.manifest_entry(PACK_PROFILE)
        if listed is None:
            raise Refusal(f'{PACK_PROFILE} is not listed in the folder\'s FOLDER-MANIFEST.sha256, so the seal does not cover '
                          'it. Nothing was run.')
        if sha256_bytes(raw) != listed:
            raise Refusal(f'{PACK_PROFILE} is not the profile the folder\'s FOLDER-MANIFEST.sha256 lists (its SHA-256 is '
                          f'{sha256_bytes(raw)}; the manifest lists {listed}). Nothing was run.')
        self.check_profile_doc(name, path, raw)
        self.profile_source = PACK_PROFILE

    def manifest_entry(self, rel):
        """The SHA-256 FOLDER-MANIFEST.sha256 lists for the folder's file rel, or None."""
        path = os.path.join(self.lab, 'FOLDER-MANIFEST.sha256')
        if not os.path.isfile(path) or os.path.islink(path):
            return None
        for raw in read_bytes(path).decode('utf-8', errors='replace').splitlines():
            m = re.match(r'^([0-9a-f]{64}) [ *](.+)$', raw.strip())
            if m and m.group(2) == rel:
                return m.group(1)
        return None

    def check_profile_doc(self, name, path, raw):
        try:
            doc = json.loads(raw.decode('utf-8'))
        except ValueError as e:
            raise Refusal(f'the engine\'s profile {path} does not parse ({e})')
        if not isinstance(doc, dict) or doc.get('schema') != PROFILE_SCHEMA or doc.get('unit') != name:
            raise Refusal(f'{path} is not an engine profile for {name}')
        for rel, want in sorted((doc.get('bound_to') or {}).items()):
            p = os.path.join(self.lab, *rel.split('/'))
            got = sha256_file(p) if os.path.isfile(p) else None
            if got != want:
                raise Refusal(f'the engine\'s profile for {name} was written for another {rel} (its SHA-256 is {got}, the '
                              f'profile was bound to {want}): the engine runs a unit only on the kit its profile was '
                              'bound to. Nothing was run.')
        self.profile, self.profile_sha = doc, sha256_bytes(raw)

    def lane_preflight(self):
        """The provider read-back the kit gives, when it is the lane's own pre-flight (a command of the unit, run once
        for every provider): the companion's route. Else the bench's own read-backs, provider by provider."""
        out = []
        for p in self.bench.providers():
            cmds = ((p.get('readback') or {}).get('key') or {}).get('commands')
            for c in cmds if isinstance(cmds, list) else []:
                if RUNS_UNIT_CODE.search(str(c)) and c not in out:
                    out.append(c)
        return out

    def load_companion(self):
        """The companion is part of the engine's install: its pre-flight entries serve a unit whose pre-flight is the
        lane's own, and its guarded writer writes every unit's run-start record."""
        cands = [self.companion_path] if self.companion_path else [os.path.join(ENGINE_DIR, COMPANION_FILE),
                                                                    os.path.join(os.path.dirname(ENGINE_DIR), COMPANION_FILE)]
        for p in cands:
            if p and os.path.isfile(p):
                mod, sha = load_by_path(p, 'eden_lab_companion_for_the_engine', {COMPANION_SHA256})
                if mod is None:
                    raise Refusal(f'{p} is not the lab companion the engine was reviewed with (SHA-256 {sha}; the engine '
                                  f'uses version {COMPANION_VERSION}, {COMPANION_SHA256}). Nothing was run.')
                missing = [n for n in COMPANION_NAMES_USED if not hasattr(mod, n)]
                if missing:
                    raise Refusal('the lab companion lacks what the engine uses: ' + ', '.join(missing))
                self.C, self.companion_sha = mod, sha
                return
        raise Refusal(f'the lab companion {COMPANION_VERSION} ({COMPANION_FILE}), which the engine uses for the pre-flight '
                      'entries and the run-start record, is not beside the engine. Nothing was run.')

    # -- what the unit needs
    def cfg(self):
        return self.bench.state()

    def unit_name(self):
        return self.bench.steps_doc().get('unit') or os.path.basename(self.lab)

    def disk_floor(self):
        v = number(self.bench.steps_doc().get('disk_floor_gib'))
        if v and v > 0:
            return float(v), 'kit/STEPS.json, disk_floor_gib'
        v = number((self.profile or {}).get('disk_floor_gib'))
        if v and v > 0:
            return float(v), (self.profile or {}).get('disk_floor_source') or 'the engine\'s profile for this unit'
        return DEFAULT_DISK_FLOOR_GIB, 'the engine\'s default, since neither the kit nor a profile states one'

    def code_steps_left(self, cfg=None):
        """The steps still to record that run the unit's code (collection among them): the disk floor guards these."""
        cfg = cfg or self.cfg()
        done = cfg.get('done', {})
        return [s['id'] for s in self.bench.steps() if s['id'] not in done and not s.get('optional') and self.runs_code(s)]

    def check_disk(self, when, refuse=False):
        """Free disk against the unit's floor while a step that runs the unit's code remains (collection fills the disk
        as it runs). Once every such step is recorded, the hashes and the stamp of section 5 write a few small files, and
        the floor is no longer read (the refute's N5)."""
        floor, source = self.disk_floor()
        if not self.code_steps_left():
            return None, floor, source
        free = self.disk_free(self.lab)
        if free < floor * GIB:
            why = (f'free disk is {free / GIB:.1f} GiB where the unit lives, below the floor of {floor:g} GiB ({source}), '
                   f'{when}. Free space first (your disk sheet), then start the engine again; nothing more was run.')
            raise Refusal(why) if refuse else Stop(why)
        return free, floor, source

    def registered_now(self, cfg):
        self.bench.fresh()
        return self.bench.m.registered(cfg)

    def is_reading_step(self, step):
        cmds = step.get('commands') or []
        return bool(cmds) and all(str(c.get('run', '')).lstrip().startswith('cat ') for c in cmds)

    def runs_code(self, step):
        self.bench.fresh()
        return bool(self.bench.m.runs_code(step))

    def shell_steps(self):
        steps = self.bench.steps()
        rs = self.bench.run_start_index()
        before = steps[:rs] if rs is not None else steps
        return [s for s in before if any(ASSIGN.match(str(c.get('run', ''))) for c in s.get('commands', []))]

    def again_step(self):
        """(the optional step that gives the lane's pre-flight again, the steps whose first paid call needs it fresh):
        the optional step whose command is the lane's read-back, and the steps after it that run the unit's code."""
        reads = [r.strip() for r in self.lane_preflight()]
        steps = self.bench.steps()
        for i, s in enumerate(steps):
            if s.get('optional') and any(any(str(c.get('run', '')).strip().startswith(r) for r in reads) for c in s.get('commands', [])):
                return s, [t['id'] for t in steps[i + 1:] if not t.get('optional') and self.runs_code(t)]
        return None, []

    def paid_steps(self):
        """The steps that spend: those the run sheet's shape names (the steps after the read-back given again, or else
        every step after the run start that runs the unit's code), and any the profile adds. Release 1.1.2 (T4-research's
        read of 1.1, D4): a profile may add a paid step, never remove one, so his run before a paid step and the six-hour
        clock always stand."""
        _, paid = self.again_step()
        if not paid:
            rs = self.bench.run_start_index()
            steps = self.bench.steps()
            paid = [s['id'] for s in steps[(rs + 1 if rs is not None else 0):] if self.runs_code(s)]
        prof = (self.profile or {}).get('paid_steps')
        if isinstance(prof, list):
            paid = list(paid) + [str(x) for x in prof if str(x) not in paid]
        return list(paid)

    def remedies(self, step):
        prof = ((self.profile or {}).get('remedies') or {}).get(step['id'])
        steps = self.bench.steps()
        if isinstance(prof, list):
            return [self.bench.step(x) for x in prof if self.bench.step(x)]
        ids = [s['id'] for s in steps]
        out = []
        for s in steps[ids.index(step['id']) + 1:]:
            if not s.get('optional'):
                break
            if str(s.get('title', '')).lower().startswith('only if'):
                out.append(s)
        return out

    def display(self, run, cfg):
        """A command as he sees it and as the transcript keeps it: as the bench gives it, with every blank shown by its
        name and never its value, and every shell variable by its name, never expanded."""
        return str(run)

    def placeholders(self, run):
        self.bench.fresh()
        return [self.bench.m.placeholder_id(m.group(1)) for m in PLACEHOLDER.finditer(str(run))]

    def variable_blanks(self, run):
        table = self.bench.blank_table()
        return [v for v in SHELL_REF.findall(str(run)) if v in table and table[v].get('variable')]

    # -- the run
    def run(self):
        try:
            if not self.interactive:
                raise Refusal('the engine runs only in an interactive terminal, with you at it (open its launcher, or type '
                              'the command in Terminal). Nothing was run.', manual=False)
            marks = self.ai_markers()
            if marks:
                raise Refusal('this terminal belongs to an AI tool\'s session (its environment carries ' + ', '.join(marks) +
                              '): the lab\'s first rule is that every command runs in an ordinary terminal logged into no '
                              'AI. Open a new Terminal window, or the launcher, and start the engine there. Nothing was run.',
                              manual=False)
            why = self.terminal_problem()
            if why:
                raise Refusal(why + '. The lab\'s first rule is that every command runs in an ordinary terminal logged into no '
                              'AI, with you at it: open the launcher, or a new Terminal window, and start the engine there. '
                              'Nothing was run.', manual=False)
            self.load()
            self.ensure_bench_state()
            self.records = Records(self.lab, self.session)
            self.take_lock()
            self.check_folder()
            self.check_disk('at the start', refuse=True)
            self.log(f'session started: engine {VERSION} (SHA-256 {sha256_file(ENGINE_FILE)}), bench SHA-256 '
                     f'{self.bench.sha256}' + (f', companion {self.companion_sha}' if self.companion_sha else '') +
                     (f', profile {self.profile_sha}' if self.profile_sha else ''))
            self.header()
            self.start_gate()
            self.verify_recorded_registration()
            self.ensure_labels()
            self.loop()
            self.finish()
            return EXIT_OK
        except Stop as e:
            self.stop_words(e)
            return e.code
        except KeyboardInterrupt:
            self.stop_words(Interrupted('you stopped the engine with Ctrl-C'))
            return EXIT_INTERRUPTED
        finally:
            if self.shell is not None:
                self.shell.close()
                self.shell = None
            if self.lock_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(self.lock_fd)
                self.lock_fd = None

    def take_lock(self):
        fd = self.records.lock(wait=self.lock_wait)
        if fd is None:
            raise Refusal('another session holds this unit (lab/engine/ENGINE.lock): the engine in another Terminal window, or '
                          'T2-research recording step 2.1 at about 05:17 UTC. If it is another window of yours, go on there '
                          'and close this one; otherwise start the engine again in a minute. Nothing was run.', manual=False)
        self.lock_fd = fd
        self.log('the unit\'s lock taken for this session (lab/engine/ENGINE.lock)')

    def start_gate(self):
        """Nothing runs until he has read what comes and typed start (the refute's F8): a launcher opened by any process
        but his hand runs nothing. Pending input is thrown away before the question, as before every question."""
        cfg = self.cfg()
        nxt = self.bench.next_step(cfg)
        done = cfg.get('done', {})
        left = [s for s in self.bench.steps() if s['id'] not in done and not s.get('optional')]
        if nxt is None:
            self.say('', 'Every step that is not optional is recorded: what comes is the end of the run (the line you send, '
                         'and an optional step if its time has come).')
        else:
            step = self.bench.step(nxt)
            self.say('', f'Next: step {nxt}, {step.get("title", "")}.',
                     'Then, in the bench\'s order: ' + ', '.join(s['id'] for s in left[1:]) + '.' if len(left) > 1 else
                     'It is the last step that is not optional.',
                     'Each command is shown before it runs. The engine stops for your own acts; at every stop you choose.',
                     f'The whole plan, with every command:  python3 {shlex.quote(ENGINE_FILE)} plan {shlex.quote(self.lab)}')
        self.choose('Type start to begin, or stop: ', ('start', 'stop'))
        self.log('he typed start')

    def stop_words(self, e):
        self.say('', f'STOPPED: {e}')
        if self.records:
            self.log(f'stopped ({type(e).__name__}): {e}')
        if getattr(e, 'manual', True) and self.bench is not None:
            self.say('', 'Nothing more was run. The manual route, as on your sheet, in this terminal:',
                     f'  cd {shlex.quote(self.lab)}',
                     '  python3 bench/bench.py status',
                     '  python3 bench/bench.py show',
                     'show prints the next step\'s shell variables and commands; run them yourself and record the step with',
                     'python3 bench/bench.py done STEP (with --exit and the codes printed, where the step prints them). In a new',
                     'shell, give the shell variables and the shell step\'s lines again before any later command.')
        if not isinstance(e, Refusal):
            self.say('To go on with the engine instead, start it again: it picks up at the bench\'s next step, and '
                     'nothing done is repeated.')

    def header(self):
        d = self.bench.steps_doc()
        self.say(f'Eden Lab engine {VERSION}: {self.unit_name()}', f'  {d.get("title", "")}',
                 'The bench is the authority: every step is the bench\'s own, run in its order and recorded through it.',
                 'The engine stops for your own acts only: your yes when the lane asks for it, a balance it cannot read,',
                 'your reading, the prices you read and your statement, your "run" before each paid command, and your',
                 'choice at any stop.')

    def ensure_bench_state(self):
        if not os.path.isfile(os.path.join(self.lab, 'lab', 'bench.json')):
            self.say('The bench has no state yet: python3 bench/bench.py init')
            code, _ = self.bench.call(['init'])
            if code != 0:
                raise Refusal('the bench did not make its state (lab/bench.json)')
        cfg = self.cfg()
        if cfg.get('engine') not in BENCH_STATE_ENGINES:
            raise Refusal(f'lab/bench.json names the engine {cfg.get("engine")!r}, and this engine runs {BENCH_STATE_ENGINES}')

    def check_folder(self):
        """The folder against its seal, and the bench's own selfcheck, each in the bench's own words."""
        code, text = self.bench.call(['manifest'], actor=False)
        if code != 0:
            raise Refusal('the bench refuses: the folder differs from FOLDER-MANIFEST.sha256, so it is not the folder that '
                          'was sealed (its words are above). Nothing was run.')
        cfg = self.cfg()
        self.bench.fresh()
        why = self.bench.m.seal_problem(cfg)
        if why:
            raise Refusal(f'the bench records no seal of yours on this folder: {why}. Seal it after its review: '
                          f'{self.bench.m.SEAL_HINT}. Nothing was run.')
        code, text = self.bench.call(['selfcheck'], actor=False, echo=False)
        if code != 0:
            self.say(text.rstrip())
            raise Refusal('the bench\'s selfcheck failed (its words are above). Nothing was run.')
        self.say('The bench\'s selfcheck: ' + (text.strip().splitlines() or ['PASS'])[-1])

    def loop(self):
        while True:
            cfg = self.cfg()
            sid = self.bench.next_step(cfg)
            if sid is None:
                return
            step = self.bench.step(sid)
            try:
                self.do_step(step)
            except StepFailed as f:
                if not self.remedies(step):
                    raise
                self.remedy_menu(step, f)

    def do_step(self, step):
        sid = step['id']
        self.say('', f'Step {sid}: {step.get("title", "")}')
        if step.get('kind') == 'bench':
            return self.do_prepare(step)
        self.bench.fresh()
        if self.bench.m.is_registration_step(step):
            return self.do_registration(step)
        if step.get('waits') and not self.registered_now(self.cfg()):
            raise Stop(f'step {sid} waits for the registration, which the bench does not record as public')
        if step.get('preflight'):
            return self.do_preflight(step)
        if step.get('run_start'):
            return self.do_run_start(step)
        if self.is_reading_step(step):
            return self.do_reading(step)
        if not step.get('commands'):
            return self.do_his_act(step)
        return self.do_command_step(step, paid=sid in self.paid_steps())

    # -- step kinds
    def do_prepare(self, step):
        self.say('  The bench\'s own prepare: it only copies and hashes.')
        code, _ = self.bench.call(['prepare'])
        if code != 0:
            raise Stop('the bench\'s prepare did not pass (its words are above); write it in unit/run/DEFECT-LOG.md')
        self.records.attempt(step['id'], 'passed')

    def do_his_act(self, step):
        for t in step.get('text', []):
            self.say('  ' + t)
        self.choose(f'This step is yours and has no command. Type done once you have done it, or stop: ', ('done', 'stop'))
        self.bench.call(['note', f'step {step["id"]}: the author typed done in the Eden Lab engine\'s terminal'], echo=False)
        self.record_done(step, None)

    def registrations(self, cfg):
        regs = [dict(r) for r in (self.profile or {}).get('registrations', []) if isinstance(r, dict) and r.get('id')]
        recorded = str(cfg.get('blanks', {}).get('registration_id') or '').strip().lower()
        unit = next((r for r in regs if r.get('role') == 'unit'), None)
        if unit is not None and recorded and recorded != str(unit['id']).lower():
            raise Stop(f'the bench records the registration {recorded}, and the engine\'s profile names {unit["id"]}: '
                       'one of them is wrong, so nothing was recorded. Check the registry and the bench\'s blanks.')
        if unit is None:
            rid = recorded
            while not re.fullmatch(r'[a-z0-9]{5}', rid):
                rid = self.ask('The registration\'s identifier: the five characters of its OSF address: ').lower()
            regs.append({'role': 'unit', 'id': rid})
        return regs

    def read_registry(self, rid):
        clock = getattr(self, 'registry_clock', registry_now)
        rec = read_registration(rid, self.fetch, now_fn=clock)
        if rec['state'] == 'PUBLIC':
            first = dict(rec)
            self.say(f'  {rid} reads public: confirming it ten seconds after this observation. '
                     'The exact approval time is unknown.')
            self.sleep(10)
            rec = read_registration(rid, self.fetch, now_fn=clock)
            if rec['state'] == 'PUBLIC':
                first_at = parse_utc(first.get('public_observed_by_utc'))
                second_at = parse_utc(rec.get('public_observed_by_utc'))
                if first_at is None or second_at is None or second_at < first_at:
                    rec.update(state='ERROR', why='the registry observation clock is invalid or moved backwards',
                               approved_public_utc=None)
                    return rec
                rec['public_confirmed_by_utc'] = rec['public_observed_by_utc']
                rec['public_observed_by_utc'] = first['public_observed_by_utc']
                rec['approved_public_utc'], rec['approved_public_basis'] = approval_time(rec)
                rec['confirmation_basis'] = 'two public responses separated by ten seconds after the first completed read'
        return rec

    def do_registration(self, step):
        sid = step['id']
        cfg = self.cfg()
        regs = self.registrations(cfg)
        reads = []
        for r in regs:
            rec = self.read_registry(r['id'])
            reads.append((r, rec))
            words = (f'{rec["registration_id"]} ({r.get("role", "")}): {rec["state"]}'
                     + (f', DOI {rec["doi"]}' if rec.get('doi') else '')
                     + (f', registry date_registered {rec.get("date_registered")}' if rec.get('date_registered') else '')
                     + (f'; {rec["why"]}' if rec.get('why') else '') + f'; read {rec.get("read_at_utc", "")}')
            self.say('  The registry: ' + words)
            self.log('the registry (OSF public API, GET): ' + words)
        for r, rec in reads:
            if rec['state'] == 'ERROR':
                raise Stop(f'the registry did not answer as it should for {rec["registration_id"]}: {rec["why"]}. Nothing is '
                           'known, so nothing was recorded; try again in a few minutes (open the launcher again).',
                           manual=False)
        for r, rec in reads:
            if rec['state'] == 'WITHDRAWN':
                raise Stop(f'{rec["registration_id"]} reads WITHDRAWN on the registry: the run does not start. Tell T2-research.')
        waiting = [(r, rec) for r, rec in reads if rec['state'] != 'PUBLIC']
        if waiting:
            raise Waiting(self.waiting_words(waiting), manual=False)
        for r, rec in reads:
            if r.get('doi') and str(rec['doi']).upper() != str(r['doi']).upper():
                raise Stop(f'{rec["registration_id"]} reads the DOI {rec["doi"]}, and the profile names {r["doi"]}')
        unit_r, unit = next((r, rec) for r, rec in reads if r.get('role') == 'unit')
        existing_time = cfg.get('blanks', {}).get('approved_public_utc')
        if existing_time:
            unit['existing_bench_time'] = {'approved_public_utc': existing_time,
                'basis': 'retained historical value; its event basis is not established by this registry read'}
        path = self.records.receipt(f'REGISTRY-{unit["registration_id"]}-{unit["read_at_utc"].replace(":", "")}.json',
                                    {'reads': [rec for _, rec in reads], 'engine': ACTOR, 'source': OSF_API})
        self.log(f'the registry receipt: {os.path.relpath(path, self.lab)}')
        want = [('registration_id', unit['registration_id']), ('registration_doi', unit['doi']),
                ('REG', unit['registration_id']), ('approved_public_utc', unit['approved_public_utc'])]
        table, blanks = self.bench.blank_table(), cfg.get('blanks', {})
        want = [(k, v) for k, v in want if k in table]
        if any(blanks.get(k) for k, _ in want):
            self.verify_registry_blanks(want, blanks, unit)
        for k, v in want:
            if not blanks.get(k):
                code, _ = self.bench.call(['set', k, v])
                if code != 0:
                    raise Stop(f'the bench did not record {k} (its words are above)')
        self.record_done(step, None)

    def verify_recorded_registration(self):
        """Where the registration step is recorded already (T2-research may record it as the lab assistant at the
        morning's read) and the run is not over, the bench's values are read against the registry once more."""
        cfg = self.cfg()
        self.bench.fresh()
        reg = next((s for s in self.bench.steps() if self.bench.m.is_registration_step(s)), None)
        if reg is None or reg['id'] not in cfg.get('done', {}) or self.bench.next_step(cfg) is None:
            return
        b = cfg.get('blanks', {})
        unconfirmed = []
        for r in self.registrations(cfg):
            rec = self.read_registry(r['id'])
            self.log(f'the registry (OSF public API, GET), checked against the bench\'s record: {rec["registration_id"]} '
                     f'{rec["state"]}' + (f', DOI {rec["doi"]}' if rec.get('doi') else ''))
            if rec['state'] in ('ERROR', 'PUBLIC-NO-DOI'):
                # Nothing is known that contradicts the bench's record (a failed read, or a DOI read that has not
                # answered yet), so the record stands (the refute's B2); the lane reads the registry itself before its
                # first command, and refuses a registration that is not REGISTERED.
                self.say(f'  The registry did not confirm {rec["registration_id"]} now ({rec["why"]}); the bench\'s record of '
                         'step ' + reg['id'] + ' stands, and the lane reads the registry itself before its first command.')
                unconfirmed.append(rec['registration_id'])
                continue
            if rec['state'] != 'PUBLIC':
                raise Stop(f'the bench records step {reg["id"]}, and the registry now reads {rec["registration_id"]} as '
                           f'{rec["state"]} ({rec["why"]}): the run does not go on. Tell T2-research.')
            if r.get('role') == 'unit':
                for k, v in (('registration_id', rec['registration_id']), ('REG', rec['registration_id']),
                             ('registration_doi', rec['doi'])):
                    if b.get(k) and str(b[k]).lower() != str(v).lower():
                        raise Stop(f'the bench records {k} as {b[k]}, and the registry shows {v}. Nothing was run.')
        if not unconfirmed:
            self.say(f'  The registry confirms the current public state and identifiers for step {reg["id"]}; '
                     'the historical recorded time is retained.')

    def verify_registry_blanks(self, want, blanks, unit):
        """Values set already (T2-research may set them as the lab assistant at the morning's read) are checked against
        the registry, never overwritten."""
        problems = []
        for k, v in want:
            got = str(blanks.get(k) or '')
            if not got:
                continue
            if k == 'approved_public_utc':
                t = parse_utc(got) if UTC_FORM.match(got) else None
                sub = parse_utc(unit.get('date_registered') or '')
                if t is None or t > utc_now() or (sub is not None and t < sub):
                    problems.append(f'approved_public_utc reads {got}, which is not a UTC time after the submission '
                                    f'({unit.get("date_registered")}) and before now')
                else:
                    self.log(f'note for T2-research: legacy approved_public_utc {got} is retained. Its historical event '
                             f'basis is not verified by this read; public status is now observed by '
                             f'{unit.get("public_observed_by_utc")}.')
            elif got.lower() != str(v).lower():
                problems.append(f'{k} reads {got}, and the registry shows {v}')
        if problems:
            raise Stop('the bench\'s registry values do not agree with the registry: ' + '; '.join(problems) +
                       '. Nothing was changed.')
        self.say('  The recorded registration identifiers agree with the registry. The recorded time is retained; '
                 'its historical event basis is not verified by this read.')
        self.log('the registration identifiers agree with the registry: ' +
                 ', '.join(k for k, _ in want if blanks.get(k) and k != 'approved_public_utc'))

    def waiting_words(self, waiting):
        """Restart after the registry notice, or retry a missing DOI after a quarter of an hour."""
        now = utc_now()
        parts, pending = [], False
        for r, rec in waiting:
            parts.append(f'{rec["registration_id"]} ({r.get("role", "registration")}) reads {rec["state"]}'
                         + (f' ({rec["why"]})' if rec.get('why') else ''))
            if rec['state'] != 'PUBLIC-NO-DOI':
                pending = True
        if not pending:
            again = now + dt.timedelta(minutes=DOI_RETRY_MINUTES)
            return ('; '.join(parts) + f'. The registry mints the DOI shortly after a registration is public: start the engine '
                    f'again in {DOI_RETRY_MINUTES} minutes, at {stamp(again)} or later. Nothing was recorded, and the engine '
                    'picks up here.')
        return ('; '.join(parts) + '. The registry has not supplied the required public state. Restart after its '
                'publication or approval notice; the engine will read the state again. No approval time is inferred '
                'from a schedule. Nothing was recorded, and the engine picks up here.')

    # -- keychain labels
    def label_blanks(self):
        """The keychain label blanks the steps still to run need, and those a restored shell step needs while a step
        still to record reads a key (after collection, no key is read, so no label is asked for or checked)."""
        cfg = self.cfg()
        done = cfg.get('done', {})
        restore = {s['id'] for s in self.shell_steps()} if self.needs_keys(cfg) else set()
        out = []
        for s in self.bench.steps():
            if s['id'] in done and s['id'] not in restore:
                continue
            for c in s.get('commands', []):
                for bid in self.placeholders(c.get('run', '')):
                    if 'KEYCHAIN' in bid and bid not in out:
                        out.append(bid)
        return out

    def keychain_has(self, label):
        r = subprocess.run([self.programs['security'], 'find-generic-password', '-l', label], env=self.child_environment(),
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return r.returncode == 0

    def keychain_add(self, label):
        self.say('  The keychain now asks you for the key itself, twice, with hidden input. It goes from your keyboard into '
                 'the keychain; the engine never sees it.')
        subprocess.run([self.programs['security'], 'add-generic-password', '-a', 'eden-lab', '-s', label, '-l', label, '-U',
                        '-w'],
                       env=self.child_environment(), stdin=self.child_stdin, stdout=self.child_stdout,
                       stderr=self.child_stdout)

    def ensure_labels(self):
        blanks = self.label_blanks()
        if not blanks:
            return
        table, cfg = self.bench.blank_table(), self.cfg()
        suggest = (self.profile or {}).get('keychain_label_suggestions') or {}
        for bid in blanks:
            what = table.get(bid, {}).get('what') or bid
            label = str(cfg.get('blanks', {}).get(bid) or '')
            recorded = bool(label)
            while True:
                if not label:
                    hint = suggest.get(bid)
                    ans = self.ask(f'The {what} (the name of its item in your keychain)'
                                   + (f'; press Return for {hint}' if hint else '') + ': ')
                    label = ans or (hint or '')
                    why = label_problem(label)
                    if why:
                        self.say(f'  {why[0].upper() + why[1:]}. Give it again.')
                        label = ''
                        continue
                if self.keychain_has(label):
                    break
                self.say(f'  No keychain item carries the label ' + ('recorded for ' + bid if recorded else label) + '.')
                ans = self.choose('  Type create to make it now (the keychain asks you for the key), other to give '
                                  'another label, or stop: ', ('create', 'other', 'stop'))
                if ans == 'create':
                    self.keychain_add(label)
                    if self.keychain_has(label):
                        self.log(f'a keychain item made for {bid}; its label and its key are not kept here')
                        break
                    self.say('  The item is still not there.')
                    continue
                label, recorded = '', False
            if not recorded or cfg.get('blanks', {}).get(bid) != label:
                code, _ = self.bench.call(['set', bid, label])
                if code != 0:
                    raise Stop(f'the bench did not record {bid} (its words are above)')
                cfg = self.cfg()
            self.log(f'the keychain holds an item for {bid}; the label is private and is not kept here')

    # -- the shell
    def ensure_shell(self, cfg):
        if self.shell is None:
            self.shell = Shell(self, self.lab, self.child_environment())
            self.log('the shell started: /bin/bash --noprofile --norc, its input and output this terminal')
        lines = self.bench.shell_setup(cfg)
        if lines != self.setup_lines:
            for line in lines:
                if self.shell.run(line) != 0:
                    raise Stop(f'a shell set-up line of the bench failed: {line}')
            self.setup_lines = lines
            names = [ASSIGN.match(l).group(2) if ASSIGN.match(l) else l for l in lines]
            self.say('  (the shell holds the bench\'s variables: ' + ', '.join(names) + ')')
            self.log('the shell set-up, as the bench gives it: ' + ', '.join(names))
        if not self.restored:
            self.restored = True
            self.restore_shell_steps(cfg)

    def needs_keys(self, cfg):
        """Whether a step still to record reads a key: the pre-flight, or a step that runs the unit's code. Optional
        steps do not count (4.4 is given only before a paid step, and the remedies only at a stop of 4.7, both of which
        are then still to record), so a session after collection reads no key (the refute's N6)."""
        done = cfg.get('done', {})
        return any(s['id'] not in done and not s.get('optional') and (s.get('preflight') or self.runs_code(s))
                   for s in self.bench.steps())

    def restore_shell_steps(self, cfg):
        """In a new shell, the shell step's variables again, as the run sheet asks (0.4): its assignments and exports,
        never its lines that write into the unit folder, which ran once at the step and which its record cites. Each line
        passes the same checks as any command (the refute's N9), and the difference from the sheet's letter is written in
        the defect log, once a session (N4)."""
        done = cfg.get('done', {})
        keys = self.needs_keys(cfg)
        for s in self.shell_steps():
            if s['id'] not in done:
                continue
            all_lines = [c['run'] for c in s.get('commands', []) if ASSIGN.match(c['run'])]
            lines = [l for l in all_lines if not WRITES_INTO_UNIT.search(l)]
            if not keys:
                lines = [l for l in lines if not KEY_VAR_RE.search(ASSIGN.match(l).group(2))]
            if not lines:
                continue
            kept = [str(c.get('run', '')) for c in s.get('commands', []) if WRITES_INTO_UNIT.search(str(c.get('run', '')))]
            self.say(f'  Step {s["id"]} is recorded: the shell takes its variables again (its record lines are not given '
                     'again).')
            if any('find-generic-password' in l for l in lines):
                self.keychain_words()
            forms = self.forms({'id': s['id'], 'commands': [{'run': l} for l in lines]}, cfg)
            for (ex, disp) in forms:
                self.say(f'  $ {disp}')
                st = self.shell.run(ex)
                self.log(f'restored from step {s["id"]}: {disp} -> exit status {st}')
                if st != 0:
                    raise Stop(f'a line of step {s["id"]} failed in the new shell: {disp}')
            if keys:
                self.check_keys([ASSIGN.match(l).group(2) for l in lines if KEY_VAR_RE.search(ASSIGN.match(l).group(2))])
            if kept and ('restore', s['id']) not in self.defects_noted:
                self.defects_noted.add(('restore', s['id']))
                self.defect_log(cfg, f'In a new shell, the Eden Lab engine {VERSION} gave step {s["id"]}\'s assignment and '
                                     f'export lines again (run sheet, 0.4) and not its {len(kept)} line(s) that write into the '
                                     'unit folder, so that the files they wrote, which the run-start record cites, keep their '
                                     'bytes: ' + '; '.join(self.kept_files(kept, cfg)) + '.')

    def check_keys(self, names):
        missing = []
        for v in names:
            if not VAR_NAME.match(v):
                continue
            st = self.shell.run(f'[ -n "${{{v}:-}}" ]')
            self.log(f'the shell holds {v}: ' + ('yes' if st == 0 else 'NO') + ' (its presence only, never its value)')
            if st != 0:
                missing.append(v)
        if missing:
            raise Stop(', '.join(missing) + ' is empty in the shell: its keychain item gave nothing (the label, or a Deny at '
                       'the keychain\'s question). Nothing more was run.')

    def keychain_words(self):
        self.say('  macOS may ask whether "security" may use your confidential information in the keychain: click Allow '
                 '(or Always Allow). The key goes from the keychain into this shell only; the engine never sees it.')

    def results_hashed(self, cfg):
        """Whether the results manifest stands (RESULTS-SHA256.txt in the unit folder, or the first results file the
        profile names), after which the engine writes nothing more into unit/run."""
        names = [p for p in (self.profile or {}).get('results', []) if 'SHA256' in str(p).upper()] or ['unit:RESULTS-SHA256.txt']
        self.bench.fresh()
        for spec in names:
            try:
                if os.path.lexists(self.bench.m.where(spec, cfg)):
                    return True
            except ValueError:
                continue
        return False

    def kept_files(self, lines, cfg):
        """The unit's files that lines writing into the unit folder wrote, each with its SHA-256 now."""
        out = []
        for line in lines:
            for rel in re.findall(r'>\s*"?\$\{?UNIT\}?/([^\s";|&]+)', line):
                p = os.path.join(self.unit_dir(cfg), *rel.split('/'))
                if sealed_like(p) or not os.path.isfile(p) or os.path.islink(p):
                    out.append(f'{rel} (not hashed here)')
                else:
                    out.append(f'{rel}, SHA-256 {sha256_file(p)}')
        return out or ['(none named)']

    def defect_log(self, cfg, text):
        """An entry in the run sheet's defect log, unit/run/DEFECT-LOG.md (run sheet, section 6.3: append-only; each
        difference between the sheet, the bench and the design, and each implementation defect with its repair). The
        engine writes only its own facts there, each with its UTC time, through its one writer and never through a link
        (the refute's N4). Step 5.1 then hashes the log with the other results."""
        unit = self.unit_dir(cfg)
        run_dir = os.path.join(unit, 'run')
        path = os.path.join(run_dir, 'DEFECT-LOG.md')
        if self.results_hashed(cfg):
            # The results manifest of section 5 lists the defect log with its SHA-256, so nothing is added to it after
            # the manifest is made; the fact stays in the engine's transcript.
            self.log('not written in the defect log, since the results are hashed already: ' + text)
            return
        if any(os.path.islink(p) or not os.path.isdir(p) for p in (unit, run_dir)):
            self.say(f'  (The defect log could not be written: {run_dir} is not a folder. Write this in it by hand: {text})')
            self.log('the defect log could not be written (no run folder): ' + text)
            return
        if os.path.lexists(path) and (os.path.islink(path) or not os.path.isfile(path)):
            raise Stop(f'{path} is not a plain file, and the engine never writes through a link')
        if not os.path.exists(path):
            write_engine_file(path, f'# {self.unit_name()}: the defect log of the run (run sheet, section 6.3)\n\n'
                                    'Append-only: each difference between the run sheet, the bench and the design, and each '
                                    'implementation defect with its repair, its failing case and the file\'s hash before and '
                                    'after. The Eden Lab engine writes its own entries, each with its UTC time and its '
                                    'session; an entry by hand is added at the end.\n\n', exclusive=True)
        write_engine_file(path, f'- {stamp()} (Eden Lab engine {VERSION}, session {self.session}) {scrub(text)}\n',
                          exclusive=False)
        self.log('written in unit/run/DEFECT-LOG.md: ' + text)
        self.say(f'  (Written in the defect log, run/DEFECT-LOG.md: {text})')

    # -- commands
    def forms(self, step, cfg):
        out = []
        self.bench.fresh()
        keys = self.bench.key_vars()
        for c in step.get('commands', []):
            run = str(c.get('run', ''))
            ex = self.bench.render(run, cfg)
            left = PLACEHOLDER.findall(ex)
            if left:
                raise Stop(f'step {step["id"]} needs a blank that is not recorded: <{left[0]}>')
            if '__eden' in ex:
                raise Stop(f'a command of step {step["id"]} names the engine\'s own shell variables; it is not run')
            probs = self.bench.m.lint_command(ex, keys)
            if probs:
                raise Stop(f'the bench\'s lint finds a command of step {step["id"]} unsafe to run unattended '
                           f'({"; ".join(probs)}): {run}')
            out.append((ex, self.display(run, cfg)))
        return out

    def run_commands(self, step, after_start=None):
        """Each command of the step as the bench renders it, in the one shell; [(exit status, printed by the line's own
        echo, runs the unit's code)] for each, all of them 0 (the first that is not stops the step)."""
        cfg = self.cfg()
        self.ensure_shell(cfg)
        items = self.forms(step, cfg)
        results, n = [], len(items)
        for i, (ex, disp) in enumerate(items, 1):
            self.say(f'  $ {disp}')
            hook = after_start if i == 1 else None
            sp = split_exit_idiom(ex)
            if sp:
                st = self.shell.run(sp[0], after_start=hook)
                self.shell.run(sp[1], mode='then')
            else:
                st = self.shell.run(ex, after_start=hook)
            self.log(f'step {step["id"]} command {i} of {n}: {disp} -> exit status {st}' +
                     (' (the status the line prints)' if sp else ''))
            results.append((st, bool(sp), bool(RUNS_UNIT_CODE.search(ex))))
            if st != 0 and sp and st in self.waiting_exits(step):
                self.log(f'step {step["id"]}: exit status {st}, which the profile reads as waiting')
                raise Waiting(f'step {step["id"]} waits: ' + self.waiting_exits(step)[st] + ' Nothing is lost: start the '
                              'engine again then, and it gives the step again.', manual=False)
            if st != 0 and sp and st in self.bench_decides(step):
                self.say(f'  Exit status {st}: an end of this step its pass rule names, so the bench decides it (the run '
                         f'sheet, step {step["id"]}).')
                self.log(f'step {step["id"]}: exit status {st}, which the profile leaves to the bench\'s pass rule')
                continue
            if st != 0:
                if sp:
                    for ex2, disp2 in items[i:]:
                        if EVIDENCE_ONLY.match(ex2):
                            self.say(f'  $ {disp2}')
                            self.shell.run(ex2)
                raise StepFailed(step, i, n, disp, st)
        return results

    # -- release 1.1.2: the repairs of T4-research's static read of 1.1 (19 November 2026), each named by its finding
    def reads_exit_status(self, step):
        """Whether the step's pass rule reads the exit status (an exit_codes check)."""
        return any(isinstance(c, dict) and c.get('check') == 'exit_codes' for c in step.get('pass_rule', []))

    def check_profile_exits(self):
        """D3: a profile that leaves a step's exit statuses to the bench's pass rule is refused at load unless that rule
        reads the exit status and the step is not a paid one, so a failed command can never pass on a rule that does not
        read its status, and a paid step never passes on such a status."""
        prof = (self.profile or {}).get('exits_the_bench_decides')
        if prof is None or prof == {}:
            return
        if not isinstance(prof, dict):
            raise Refusal('the profile\'s exits_the_bench_decides is not a table of steps. Nothing was run.')
        steps = {s.get('id'): s for s in self.bench.steps()}
        paid = self.paid_steps()
        for sid in sorted(prof):
            s = steps.get(sid)
            if s is None:
                raise Refusal(f'the profile leaves exit statuses of step {sid} to the bench, and the run sheet has no step '
                              f'{sid}. Nothing was run.')
            if not self.reads_exit_status(s):
                raise Refusal(f'the profile leaves exit statuses of step {sid} to the bench\'s pass rule, and that rule does '
                              'not read the exit status, so a failed command could pass. Nothing was run.')
            if sid in paid:
                raise Refusal(f'the profile leaves exit statuses of step {sid}, a paid step, to the bench: a paid step never '
                              'passes on such a status. Nothing was run.')

    def inline_blank_ok(self, bid, v):
        """D9: a blank the bench writes into a command as it stands (not a quoted shell variable) holds no space and no
        character the shell reads, and a blank whose name gives its form keeps it: a provider is one the kit names, a
        choice of two words is one of them, a time in UTC is YYYY-MM-DDTHH:MM:SSZ. (the value to record, '') or (None,
        why)."""
        if not INLINE_BLANK.match(v):
            return None, ('That is written into the command as it stands: give it with no space and none of the characters '
                          'the shell reads (; & | < > ( ) $ ` \\ " \' * ? [ ] # ~ { } !).')
        name = bid.upper()
        if 'PROVIDER' in name.split('_'):
            names = [str(p.get('name')) for p in self.bench.providers() if p.get('name')]
            hit = [n for n in names if n.lower() == v.lower()]
            if not hit:
                return None, 'Give one of the providers the kit names: ' + ', '.join(names) + '.'
            return hit[0], ''
        m = re.fullmatch(r'(?:[A-Z0-9]+_)*?([A-Z0-9]+)_OR_([A-Z0-9]+)', name)
        if m:
            opts = (m.group(1).lower(), m.group(2).lower())
            if v.lower() not in opts:
                return None, f'Give {opts[0]} or {opts[1]}.'
            return v.lower(), ''
        if re.search(r'(^|_)UTC$', name) and not UTC_FORM.match(v):
            return None, 'Give the time in UTC as YYYY-MM-DDTHH:MM:SSZ, such as 2026-11-19T03:00:00Z.'
        return v, ''

    def yes_or_no_cell(self, cells, header, col, inner):
        """D5 (a) and (b): a yes-or-no column of the run-start record. The row's pages are opened in his browser first,
        so the time the record gives for his reading is the time of a reading made now; the answer is yes or no only,
        and a no stops the run before anything is written, in the template's own words where it gives them."""
        row = cells[0].strip().strip('`') if cells else 'this row'
        urls = []
        for c in cells:
            for u in re.findall(r'https://[^\s|`<>]+', c):
                if SAFE_URL.match(u) and u not in urls:
                    urls.append(u)
        if urls:
            self.say(f'  The pages for {row}, opened now in your browser: ' + ' and '.join(urls))
            self.open_pages(urls)
        label = header[col] if 0 <= col < len(header) else inner
        if self.choose(f'  {row}: {label}? Type yes or no: ', ('yes', 'no')) == 'no':
            words = getattr(self, 'record_stop_words', '') or 'A page that does not show its registered facts stops the run.'
            raise Stop(f'you answered no for {row}. {words} Nothing was written.')
        return 'yes'

    def stale_preflight_ids(self, text):
        """D5 (c): a run-start record that stands already is kept only when it names the bench's current pre-flight
        entries of every provider; one written before a refreshed pre-flight names superseded entries, balances and times,
        and is written anew."""
        pre = self.cfg().get('preflight') or {}
        out = []
        for p in self.bench.providers():
            name = p.get('name')
            rec = pre.get(name) if isinstance(pre.get(name), dict) else {}
            ids = [(rec.get(c) or {}).get('id') if isinstance(rec.get(c), dict) else None for c in ('key', 'model', 'balance')]
            if not all(ids):
                out.append(f'the bench holds no complete pre-flight for {name}')
            elif ', '.join(f'{c} {i}' for c, i in zip(('key', 'model', 'balance'), ids)) not in text:
                out.append(f'it does not name the bench\'s current pre-flight entries for {name}')
        return out

    @staticmethod
    def record_table_values(text, field):
        """Read one column of the run-start template or its completed record by row name."""
        rows = {}
        header = None
        column = None
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith('|') or not line.endswith('|'):
                header = None
                column = None
                continue
            cells = [c.strip().strip('`').strip() for c in line[1:-1].split('|')]
            if header is None:
                header = cells
                column = next((i for i, c in enumerate(header) if field in c.lower()), None)
            elif column is not None and not re.fullmatch(r'[|:\s-]+', line):
                name = cells[0].lower()
                # Duplicate or incomplete rows cannot attest the required property.
                rows[name] = cells[column] if column < len(cells) and name not in rows else None
        return rows

    def existing_attestation_problems(self, unit, text):
        """Check an existing record against the required rows of the kit's template."""
        template = unit.text(unit.template_path)
        required = self.record_table_values(template, 'yes or no')
        answers = self.record_table_values(text, 'yes or no')
        problems = [f'the recorded page check for {name} is missing or was not yes'
                    for name in required if str(answers.get(name)).lower() != 'yes']
        pre = self.cfg().get('preflight') or {}
        expected = self.record_table_values(template, 'preflight ids')
        recorded = self.record_table_values(text, 'preflight ids')
        for name in expected:
            fields = pre.get(name, {}) if isinstance(pre, dict) else {}
            fields = fields if isinstance(fields, dict) else {}
            ids = [row.get('id') if isinstance(row, dict) else None
                   for row in (fields.get(k) for k in ('key', 'model', 'balance'))]
            current = ', '.join(f'{k} {v}' for k, v in zip(('key', 'model', 'balance'), ids))
            if not all(ids) or recorded.get(name) != current:
                problems.append(f'the pre-flight ids for {name} are missing or out of date')
        for line in template.splitlines():
            before, marker, after = line.partition('<USD>')
            if not marker:
                continue
            limit = self.lane_limit_usd(line)
            if limit is None:
                continue
            amount = re.findall('^' + re.escape(before) + r'([^`\r\n]+)' + re.escape(after) + '$',
                                text, re.MULTILINE)
            if len(amount) != 1 or not self.matches_lane_limit(amount[0], limit):
                problems.append('the recorded USD spending limit is missing or differs from the current pre-flight')
        return problems

    def confirm_project_limit(self, rows):
        """A project budget can be an alert. Confirm the hard limit when required by the lane's preflight."""
        row = rows.get('openai') if isinstance(rows, dict) else None
        if not isinstance(row, dict) or 'limit_set_usd' not in row or 'automatic_reload_off' not in row:
            return
        self.say('  In this run\'s OpenAI project, open Limits and check Enforce a hard limit.')
        if self.choose('  Is hard enforcement enabled on the project limit? Type yes or no: ', ('yes', 'no')) != 'yes':
            raise Stop('the OpenAI project hard limit has not been confirmed. Set it in the project and repeat pre-flight.')
        self.log('OpenAI project hard limit: the author confirmed enforcement in the project.')

    def lane_limit_usd(self, line):
        """D5 (d): the spend limit the lane's own pre-flight recorded as the one he set (limit_set_usd), for the one
        provider the template's limit line names. A required limit missing from the record stops the run."""
        spec = self.lane_record_spec()
        if not spec or not re.search(r'\b(?:limit|cap)\b', line, re.I):
            return None
        named = [p.get('name') for p in self.bench.providers()
                 if p.get('name') and re.search(r'\b' + re.escape(str(p['name'])) + r'\b', line, re.I)]
        if len(named) != 1:
            return None
        rec = self.newest_lane_record()[1]
        rows = rec.get(spec.get('providers_field', 'providers')) if isinstance(rec, dict) else None
        row = rows.get(named[0]) if isinstance(rows, dict) else None
        v = row.get('limit_set_usd') if isinstance(row, dict) else None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise Stop(f'the run-start template requires a USD limit for {named[0]}, but the current pre-flight '
                       'has no valid limit_set_usd for that provider. Repeat pre-flight before continuing.')
        return v

    @staticmethod
    def matches_lane_limit(value, expected):
        """Compare the exact decimal amount, permitting ordinary thousands separators."""
        value = value.strip()
        if not re.fullmatch(r'(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?', value):
            return False
        return decimal.Decimal(value.replace(',', '')) == decimal.Decimal(str(expected))

    def ask_lane_limit(self, line, inner, want):
        """D5 (d): the limit he gives, checked against the one the lane's pre-flight recorded, so a slip of typing never
        stands in his record."""
        shown = ('%d' % want) if float(want).is_integer() else str(want)
        for attempt in range(3):
            v = self.ask_blank(f'{line.strip()[:120]}: <{inner}>')
            if v.lower() == 'stop':
                raise YourStop('you chose to stop here; nothing was written, and the engine picks up here next time',
                               manual=False)
            num = v.replace(',', '')
            if self.matches_lane_limit(v, want):
                return num
            self.say(f'  The lane\'s pre-flight recorded the limit you set as USD {shown}. Give it as you set it, or type stop.')
        raise Stop(f'the limit was given three times and was not the one the lane\'s pre-flight recorded (USD {shown}); '
                   'nothing was written')

    def drop_keys_when_done(self):
        """D11: once no step still to record reads a key (needs_keys, the rule a new session's shell already follows),
        the key variables leave the shell, so the steps after them, the timestamp client's among them, never inherit a
        key."""
        if self.keys_dropped or self.shell is None or self.bench is None or self.needs_keys(self.cfg()):
            return
        names = []
        for s in self.shell_steps():
            for c in s.get('commands', []):
                m = ASSIGN.match(str(c.get('run', '')))
                if m and KEY_VAR_RE.search(m.group(2)) and VAR_NAME.match(m.group(2)) and m.group(2) not in names:
                    names.append(m.group(2))
        if names:
            try:
                st = self.shell.run('unset ' + ' '.join(names))
            except Stop:
                self.log('key cleanup did not complete; the run is stopping')
                raise
            if st != 0:
                self.log(f'key cleanup returned status {st}; the run is stopping')
                raise Stop('the session could not confirm key cleanup. The child shell will close before any later step.')
            self.log('no step still to record reads a key: the shell cleared its key variables')
        self.keys_dropped = True

    def bench_decides(self, step):
        """Release 1.1: the exit statuses, printed by a step's own echo, that end the step as its run sheet expects and
        that the bench's pass rule decides (the profile's exits_the_bench_decides): Unit 83b's first run, which stops
        before admission by design."""
        prof = ((self.profile or {}).get('exits_the_bench_decides') or {}).get(step['id'])
        if not isinstance(prof, list) or not self.reads_exit_status(step) or step['id'] in self.paid_steps():
            return set()        # release 1.1.2 (D3): never where the pass rule does not read the status, never when paid
        return {int(x) for x in prof if isinstance(x, int) and not isinstance(x, bool)}

    def waiting_exits(self, step):
        """Release 1.1: the exit statuses, printed by a step's own echo, that mean the step waits for time to pass, with
        the words the engine says (the profile's waiting_exits): Unit 83b's block H."""
        prof = ((self.profile or {}).get('waiting_exits') or {}).get(step['id'])
        if not isinstance(prof, dict):
            return {}
        return {int(k): str(v) for k, v in prof.items() if str(k).isdigit() and isinstance(v, str)}

    def exits_for(self, step, results):
        """The exit codes cmd_done expects (--exit N ...): those the step's lines print with echo "exit $?", in order; for
        a step that prints none, the statuses of its commands that run the unit's code, else of all its commands."""
        if not any(c.get('check') == 'exit_codes' for c in step.get('pass_rule', [])):
            return None
        printed = [s for s, idiom, _ in results if idiom]
        if printed:
            return printed
        code = [s for s, _, runs in results if runs]
        return code or [s for s, _, _ in results]

    def record_done(self, step, exits, quiet=False):
        sid = step['id']
        if exits:
            self.bench.call(['note', f'step {sid}: exit {" ".join(str(e) for e in exits)} as the Eden Lab engine {VERSION} '
                                     'took it from the shell (the status of the command whose line prints it), not typed'],
                            echo=False)
        args = ['done', sid] + (['--exit'] + [str(e) for e in exits] if exits else [])
        code, text = self.bench.call(args, echo=not quiet)
        if code != 0:
            decided = sorted(set(exits or []) & self.bench_decides(step))          # release 1.1.2 (D8)
            self.records.attempt(sid, 'refused', words=text.strip()[-400:], exits=list(exits or []), decided=decided)
            raise Stop(f'the bench did not record step {sid}: its words are above')
        self.records.attempt(sid, 'passed')
        self.drop_keys_when_done()                                                    # release 1.1.2 (D11)

    def check_previous(self, step, paid):
        """What became of the step's last attempt, said to him; '' to give the step, or 'check' to ask the bench again
        without running anything, where every command passed and only the bench's record was refused (the refute's N1:
        a paid command that passed is never offered again as if he were paying again)."""
        sid = step['id']
        a = self.records.latest_attempts().get(sid)
        if not a or a.get('event') not in UNFINISHED:
            return ''
        if a['event'] == 'failed' and a.get('status') == 'keys':
            what = 'a key was empty in the shell after its commands ran (' + str(a.get('why') or 'its keychain item gave nothing') + ')'
        elif a['event'] == 'failed':
            what = f'its command {a.get("command")} ended with exit status {a.get("status")}'
        else:
            what = {'start': 'it began and never ended, so the engine or its window stopped while it ran',
                    'refused': (f'its command ended with exit status {", ".join(str(x) for x in a.get("decided"))}, an end '
                                'the profile leaves to the bench\'s pass rule, and the bench did not record it'
                                if a.get('decided') else 'every command passed, and the bench did not record it'),
                    'interrupted': 'you stopped it',
                    'stopped': 'the engine stopped there: ' + str(a.get('why') or 'its words were shown then')}[a['event']]
        self.say(f'  Step {sid} stopped last time, at {a.get("utc")}: {what}.')
        if a['event'] == 'refused' and step.get('commands'):
            ans = self.choose('  Type check to ask the bench to record it again (nothing runs), again to give its commands '
                              'once more' + (' (a paid command: its costs are shown first)' if paid else '') + ', or stop: ',
                              ('check', 'again', 'stop'))
            if ans == 'check':
                return 'check'
            self.again_ok.add(sid)
            return ''
        if sid in self.again_ok or paid:
            return ''
        self.choose(f'  Type again to give its commands once more, or stop: ', ('again', 'stop'))
        return ''

    def check_again(self, step):
        """The bench's done once more, with the exit codes the engine took from the shell when the commands passed: nothing
        runs. Used where only the record was refused (a folder mended since, say)."""
        a = self.records.latest_attempts().get(step['id']) or {}
        exits = [int(x) for x in a.get('exits') or [] if isinstance(x, int) or str(x).isdigit()]
        self.say(f'  The bench is asked again; nothing of step {step["id"]} runs.')
        self.record_done(step, exits or None)

    def heads_up(self, step):
        text = ' '.join(step.get('text', []))
        if re.search(r'type yes|asks you', text, re.I):
            self.say('  This step\'s command asks you a question in this terminal: answer it yourself. The engine never '
                     'answers for you.')
        if any('find-generic-password' in str(c.get('run', '')) for c in step.get('commands', [])):
            self.keychain_words()

    def ask_each_time(self):
        """Blanks that name a fact of one occasion (the date a posted price change takes effect) and so are asked afresh
        each time their step is given, read back and confirmed (the refute's F6): the profile names them; without a list,
        every date blank."""
        prof = (self.profile or {}).get('ask_each_time')
        if isinstance(prof, list):
            return {str(x) for x in prof}
        return {b for b in self.bench.blank_table() if 'DATE' in b}

    def ots_suggestion(self):
        """The OpenTimestamps client the lab installed for this unit (the profile names its path), when it is there."""
        p = str(((self.profile or {}).get('ots_client') or {}).get('path') or '')
        return p if p and os.path.isabs(p) and os.path.isfile(p) and os.access(p, os.X_OK) else ''

    def program_answers(self, path, step):
        """The program at path answers --version with exit status 0, given in the shell, its output shown."""
        cfg = self.cfg()
        self.ensure_shell(cfg)
        cmd = f'{shlex.quote(path)} --version'
        self.say(f'  $ {cmd}')
        st = self.shell.run(cmd)
        self.log(f'step {step["id"]}: {cmd} -> exit status {st} (the client checked before it is recorded)')
        return st == 0

    def fill_blanks_for(self, step):
        """A blank a step's commands need and the bench does not hold yet (a date at a price change, the timestamp
        client's path) is asked for, checked and recorded with the bench's set. A blank of one occasion is asked afresh
        each time, shown back and confirmed with his yes. The timestamp client's blank, when empty, is offered the path
        the lab installed, checked with --version first (the task's item 2)."""
        table = self.bench.blank_table()
        afresh = self.ask_each_time()
        asked = set()
        for c in step.get('commands', []):
            need = self.placeholders(c.get('run', '')) + self.variable_blanks(c.get('run', ''))
            for bid in need:
                if 'KEYCHAIN' in bid or bid in asked:
                    continue
                current = str(self.cfg().get('blanks', {}).get(bid) or '')
                if current and bid not in afresh:
                    continue
                asked.add(bid)
                meta = table.get(bid, {})
                what = meta.get('what') or bid
                offer = self.ots_suggestion() if (bid == 'OTS' or 'OPENTIMESTAMPS' in str(what).upper()) else ''
                while True:
                    v = self.ask(f'Step {step["id"]} needs {bid}, {what}' +
                                 (f'; press Return for {offer}' if offer else '') +
                                 (' (a new value for this occasion)' if bid in afresh else '') + ': ')
                    v = v or offer
                    ok = bool(v) and not looks_like_a_secret(v) and all(32 <= ord(ch) < 127 for ch in v)
                    if ok and ('YYYY_MM_DD' in bid or 'DATE' in bid):
                        ok = real_date(v) is not None
                    if ok and (meta.get('utc') or bid.lower().endswith('_utc')):
                        ok = bool(UTC_FORM.match(v))
                    if ok and not meta.get('variable'):
                        good, why = self.inline_blank_ok(bid, v)                       # release 1.1.2 (D9)
                        if good is None:
                            self.say('  ' + why)
                            continue
                        v = good
                    if ok and (bid == 'OTS' or 'PATH' in bid):
                        ok = os.path.isabs(v) and os.path.isfile(v) and os.access(v, os.X_OK)
                        if ok and bid == 'OTS' and not self.program_answers(v, step):
                            self.say('  That client did not answer --version with exit status 0 (its words are above). '
                                     'Give the path of a working client.')
                            continue
                    if ok and bid in afresh:
                        d = real_date(v)
                        shown = d.strftime('%A %d %B %Y').replace(' 0', ' ') if d else v
                        self.say(f'  Step {step["id"]} is given with {bid} = {v}' + (f', that is {shown}' if d else '') + '.')
                        if self.choose('  Type yes if that is right, or no to give it again: ', ('yes', 'no', 'stop')) == 'no':
                            continue
                    if ok:
                        break
                    self.say('  That is not a value of the form asked for. Give it again.')
                if v != current:
                    code, _ = self.bench.call(['set', bid, v])
                    if code != 0:
                        raise Stop(f'the bench did not record {bid} (its words are above)')

    def do_command_step(self, step, paid=False, record=True):
        """A step of commands: its checks, its commands in the shell, then the bench's done. With record False (a remedy
        given at a stop, which the bench records only after the step it serves, and the engine never records out of
        order), the bench's note keeps what ran and how it ended instead."""
        sid = step['id']
        if self.check_previous(step, paid) == 'check':
            return self.check_again(step)
        self.check_disk(f'before step {sid}')
        self.fill_blanks_for(step)
        if paid:
            self.before_paid(step)
        self.heads_up(step)
        self.records.attempt(sid, 'start')
        try:
            results = self.run_commands(step)
        except StepFailed as f:
            self.records.attempt(sid, 'failed', command=f.index, status=f.status)
            self.bench.call(['note', f'step {sid}: the Eden Lab engine stopped at its command {f.index}, exit status '
                                     f'{f.status}; nothing was recorded for the step'], echo=False)
            if 'DEFECT-LOG' in ' '.join(step.get('text', [])):
                self.defect_log(self.cfg(), f'Step {sid} stopped: its command {f.index} of {len(step.get("commands", []))} '
                                            f'ended with exit status {f.status}, and the run sheet names this a defect. '
                                            'Its repair, its failing case and the file\'s hash before and after are '
                                            'written below by hand, as the run sheet says.')
            raise
        except Interrupted:
            self.records.attempt(sid, 'interrupted')
            raise
        except Stop as e:
            self.records.attempt(sid, 'stopped', why=str(e)[:300])
            raise
        exported = [ASSIGN.match(c['run']).group(2) for c in step.get('commands', [])
                    if ASSIGN.match(c['run']) and KEY_VAR_RE.search(ASSIGN.match(c['run']).group(2))]
        if exported:
            try:
                self.check_keys(exported)
            except Stop as e:
                self.records.attempt(sid, 'failed', status='keys', why=str(e)[:300])
                raise
        if not record:
            sts = ' '.join(str(s) for s, _, _ in results)
            self.bench.call(['note', f'step {sid} given at the author\'s choice in the Eden Lab engine\'s terminal: its commands '
                                     f'ended with exit status {sts}; not recorded with done, which the bench allows only in '
                                     'its order'], echo=False)
            self.records.attempt(sid, 'given', statuses=sts)
            self.say(f'  Step {sid} ran (exit status {sts}); the bench\'s note keeps it.')
            return
        self.record_done(step, self.exits_for(step, results))

    def remedy_menu(self, step, failure):
        sid = step['id']
        rem = self.remedies(step)
        self.say('', f'Step {sid} did not pass: {failure}. The lane\'s own words above say why.',
                 'What now? Each choice is yours; nothing is ever given again by itself.')
        options = [('again', f'give step {sid}\'s commands again')] + [(r['id'], f'step {r["id"]}: {r["title"]}') for r in rem]
        options.append(('stop', 'stop here'))
        for key, words in options:
            self.say(f'  {key:6s} {words}')
        ans = self.choose('Type one of: ' + ', '.join(k for k, _ in options) + ': ', [k for k, _ in options])
        if ans == 'again':
            self.again_ok.add(sid)
            return
        r = self.bench.step(ans)
        self.say(f'Step {ans}: {r.get("title", "")}')
        for t in r.get('text', []):
            self.say('  ' + t)
        self.choose(f'Its condition is above. Type yes to give step {ans}, or stop: ', ('yes', 'stop'))
        if ans in self.by_hand_remedies():
            self.choose(f'  Step {ans} first asks you to do something by hand, as its words above say. Type done once you '
                        'have, or stop: ', ('done', 'stop'))
        self.do_command_step(r, paid=False, record=False)
        self.defect_log(self.cfg(), f'Step {ans} ({r.get("title", "")}) was given at the author\'s choice after step {sid} '
                                    f'stopped at its command {failure.index}, exit status {failure.status}. The bench '
                                    'records such a step only after the step it serves, so a bench note keeps it, not '
                                    f'done; then step {sid} is given again.')
        self.again_ok.add(sid)

    def by_hand_remedies(self):
        """The remedies whose run-sheet words ask him to do something by hand first (Unit 83's 4.10: the upload on OSF),
        as the profile names them. Read from the profile, never from the words (the refute's F4: Unit 83's 4.8 says that
        "no line is typed by hand", which a search for the words would take for a request)."""
        prof = (self.profile or {}).get('by_hand_remedies')
        return {str(x) for x in prof} if isinstance(prof, list) else set()

    # -- money and the six hours
    def kit_rate(self):
        """The kit's own planning rate, US dollars a pound ("dividing by N" in kit/PROVIDERS.json), or None."""
        rates = {decimal.Decimal(m) for q in self.bench.providers()
                 for m in RATE_IN_KIT.findall(json.dumps(((q.get('readback') or {}).get('balance') or {})))}
        return rates.pop() if len(rates) == 1 else None

    def in_usd(self, amount, currency):
        """' (USD x at the kit's planning rate)' for an amount in pounds, so that the figures match his sheet, which
        states US dollars (the refute's N11); '' without a single kit rate."""
        r = self.kit_rate()
        if r is None or str(currency).upper() != 'GBP':
            return ''
        usd = (decimal.Decimal(str(amount)) * r).quantize(CENT, rounding=decimal.ROUND_HALF_UP)
        return f' (USD {usd} at the kit\'s planning rate of USD {r} a pound)'

    def cost_words(self, step):
        text = ' '.join(step.get('text', []))
        out = [f'The run sheet: "{s.strip()}"' for s in re.split(r'(?<=[.;])\s+', text) if MONEY.search(s)]
        for p in self.bench.providers():
            sp = p.get('planned_spend') if isinstance(p.get('planned_spend'), dict) else {}
            if number(sp.get('amount')) is not None:
                cap, cur = number(p.get('registered_cap')), sp.get('currency', '')
                out.append(f'{p.get("name")} ({p.get("model")}): planned {sp["amount"]:.2f} {cur}{self.in_usd(sp["amount"], cur)} '
                           'for the whole run' + (f', registered cap {cap:.2f} {cur}{self.in_usd(cap, cur)}' if cap is not None
                                                  else '') + ' (kit/PROVIDERS.json)')
        cap = self.bench.providers_doc().get('spending_cap')
        if isinstance(cap, dict) and number(cap.get('anthropic')) is not None:
            out.append(f'The per-test cap of decision E14: {cap.get("currency")} {cap["anthropic"]:.2f} on the Anthropic API and '
                       f'{cap.get("currency")} {number(cap.get("others")) or 0:.2f} across the other providers')
        return out

    def confirm_paid(self, step):
        self.say(f'  Step {step["id"]} is a paid command. What the kit says it costs:')
        for line in self.cost_words(step):
            self.say('    ' + line)
        while True:
            ans = self.ask('Type run to start it, or stop to stop here: ').lower()
            if ans == 'run':
                self.log(f'his run for step {step["id"]}')
                return
            if ans == 'stop':
                raise YourStop(f'you stopped before step {step["id"]}; nothing of it ran', manual=False)
            self.say('  Type run or stop.')

    def lane_fresh(self, hours):
        """(fresh, why) for the lane's newest pre-flight: passed, REGISTERED, after the approval, and younger than hours."""
        if self.lane_record_spec():
            path, rec = self.newest_lane_record()
            if rec is None:
                return False, 'the lane has no pre-flight record' + (f' that parses ({os.path.basename(path)})' if path else '')
            probs = self.lane_record_problems(rec)
            if probs:
                return False, '; '.join(probs)
            start = parse_utc(str(rec.get(self.lane_record_spec().get('time_field', 'utc')) or ''))
            age = utc_now() - start
            if age < dt.timedelta(0) or age > dt.timedelta(hours=hours):
                return False, f'the lane\'s newest pre-flight began at {stamp(start)}, {age.total_seconds() / 3600:.1f} hours ago'
            return True, f'the lane\'s newest pre-flight passed at {stamp(start)}'
        unit = self.companion_unit()
        rec = unit.newest_lane_record()
        if rec is None:
            return False, 'the lane has no pre-flight record'
        probs = unit.lane_record_problems(rec)
        if probs:
            return False, '; '.join(str(p) for p in probs)
        start = parse_utc(str(rec['data'].get('utc', '')))
        approved = parse_utc(str(self.cfg().get('blanks', {}).get('approved_public_utc') or ''))
        if start is None or approved is None or start < approved:
            return False, 'the lane\'s newest pre-flight began before the registration was public'
        age = utc_now() - start
        if age < dt.timedelta(0) or age > dt.timedelta(hours=hours):
            return False, f'the lane\'s newest pre-flight began at {stamp(start)}, {age.total_seconds() / 3600:.1f} hours ago'
        return True, f'the lane\'s newest pre-flight passed at {stamp(start)}'

    def before_paid(self, step):
        again, paid = self.again_step()
        clock = again is not None and step['id'] in paid and self.C is not None
        hours = PREFLIGHT_HOURS - CLOCK_MARGIN_MINUTES / 60
        if clock:
            self.keep_clock(step, again, hours)
        self.confirm_paid(step)
        if clock:
            self.keep_clock(step, again, hours)

    def keep_clock(self, step, again, hours):
        fresh, why = self.lane_fresh(hours)
        if fresh:
            return
        self.say(f'  The lane refuses a paid call without a pre-flight passed in the six hours before the command: {why}. '
                 f'So step {again["id"]} comes first ({again.get("title", "")}).')
        self.preflight_pages_words()
        self.records.attempt(again['id'], 'start')
        try:
            results = self.run_commands(again, after_start=self.open_pages)
        except StepFailed as f:
            self.records.attempt(again['id'], 'failed', command=f.index, status=f.status)
            raise Stop(f'the lane\'s pre-flight again (step {again["id"]}) did not pass: the paid command does not start '
                       'until it does')
        self.record_done(again, self.exits_for(again, results))
        fresh, why = self.lane_fresh(hours)
        if not fresh:
            raise Stop(f'after step {again["id"]} the lane\'s pre-flight still does not stand: {why}')

    # -- the pre-flight
    def preflight_pages(self):
        urls = []
        for p in self.bench.providers():
            bal = (p.get('readback') or {}).get('balance') or {}
            for u in [str(bal.get('page') or '')] + URL_RE.findall(str(bal.get('instructions') or '')):
                u = u.rstrip('.,;:)')
                if SAFE_URL.match(u) and u not in urls:
                    urls.append(u)
        return urls

    def preflight_pages_words(self):
        urls = self.preflight_pages()
        if urls:
            self.say('  The engine opens each billing and price page in your browser, just after the pre-flight has begun:')
            for u in urls:
                self.say('    ' + u)
            self.say('  The pre-flight asks you, for each provider, the balance you read on its billing page, whether its '
                     'spend limit is set, and whether the price page shows the registered prices. Your answers are yours.')

    def open_pages(self, urls=None):
        """Each page opened in his browser in the background (open -g). A page that does not open in time, or an open
        that fails, is named for him to open himself; it never stops the run (the refute's N10)."""
        for u in urls if urls is not None else self.preflight_pages():
            if not SAFE_URL.match(u):
                continue
            try:
                r = subprocess.run([self.programs['open'], '-g', u], env=self.child_environment(), stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=self.open_timeout)
                ok = r.returncode == 0
            except (subprocess.TimeoutExpired, OSError):
                ok = False
            if ok:
                self.log(f'opened in the browser: {u}')
            else:
                self.say(f'  (The page did not open by itself: open it yourself, {u})')
                self.log(f'the page did not open by itself: {u}')

    def companion_unit(self):
        try:
            return self.C.Unit(self.lab)
        except self.C.Refused as e:
            raise Stop(f'the lab companion refused: {e}')

    def lane_record_spec(self):
        """Release 1.1: the profile's description of the lane's own pre-flight record (lane_preflight_record), for a lane
        whose record the lab companion was not written for (Unit 83b's three providers). None for every other unit, which
        keeps release 1.0.2's route through the companion."""
        spec = (self.profile or {}).get('lane_preflight_record')
        return spec if isinstance(spec, dict) and isinstance(spec.get('glob'), str) and spec.get('glob') else None

    def newest_lane_record(self):
        """(path, record) of the lane's newest pre-flight record, by name, as the profile's glob names it; (None, None)
        where there is none. A record that does not parse comes back as (path, None)."""
        spec = self.lane_record_spec()
        self.bench.fresh()
        try:
            pattern = self.bench.m.where(spec['glob'], self.cfg())
        except ValueError as e:                                                         # release 1.1.2 (D12)
            raise Stop(f'the profile\'s lane_preflight_record glob does not name a place the bench knows ({e}); nothing '
                       'more was run')
        folder, mask = os.path.split(pattern)
        if not mask or any(ch in folder for ch in '*?[') or not os.path.isdir(folder):
            return None, None
        names = sorted(n for n in os.listdir(folder) if re.fullmatch(re.escape(mask).replace('\\*', '[^/]*'), n))
        if not names:
            return None, None
        path = os.path.join(folder, names[-1])
        if os.path.islink(path) or not os.path.isfile(path):
            return path, None
        try:
            doc = json.loads(read_bytes(path).decode('utf-8'))
        except ValueError:
            return path, None
        return path, (doc if isinstance(doc, dict) else None)

    def lane_record_problems(self, rec):
        """Why the lane's record does not stand as a passed pre-flight of every provider, after the registration was
        recorded public; [] where it does."""
        spec = self.lane_record_spec()
        if not isinstance(rec, dict):
            return ['the lane\'s newest pre-flight record does not parse']
        probs = []
        if rec.get(spec.get('registry_field', 'registry_ok')) is not True:
            probs.append('it did not read the registration registered and public')
        rows = rec.get(spec.get('providers_field', 'providers'))
        for p in self.bench.providers():
            row = rows.get(p.get('name')) if isinstance(rows, dict) else None
            if not isinstance(row, dict):
                probs.append(f'it holds no row for {p.get("name")}')
            else:
                why = [k.replace('_', ' ') for k in spec.get('row_checks', ('key_valid', 'model_served', 'limit_ok',
                                                                            'pages_as_registered')) if row.get(k) is not True]
                if row.get('passed') is not True or why:
                    probs.append(f'{p.get("name")} did not pass' + (f' ({", ".join(why)})' if why else ''))
        if rec.get(spec.get('passed_field', 'passed')) is not True and not probs:
            probs.append('it did not pass')
        start = parse_utc(str(rec.get(spec.get('time_field', 'utc')) or ''))
        approved = parse_utc(str(self.cfg().get('blanks', {}).get('approved_public_utc') or ''))
        if start is None:
            probs.append('its time does not read as a UTC time')
        elif approved is None or start < approved:
            probs.append('it began before the registration was recorded public')
        return probs

    def preflight_by_lane_record(self, step):
        """Release 1.1: the lane's own pre-flight, given afresh, then the bench's entries from the record it wrote, read by
        the engine as the profile describes it: each key and model string as the lane read it through the provider's
        interface; a balance the lane read through the provider's balance interface, converted at the kit's rate; every
        other balance read by him on the billing page the engine opens."""
        sid = step['id']
        spec = self.lane_record_spec()
        self.say('  The lane\'s own pre-flight reads the registration and each provider\'s key and model string through the '
                 'provider\'s own interface, then asks you its questions.')
        self.preflight_pages_words()
        cfg = self.cfg()
        self.ensure_shell(cfg)
        before, _ = self.newest_lane_record()
        pseudo = {'id': sid, 'commands': [{'run': c} for c in self.lane_preflight()], 'pass_rule': []}
        self.records.attempt(sid, 'start')
        try:
            self.run_commands(pseudo, after_start=self.open_pages)
        except StepFailed as f:
            self.records.attempt(sid, 'failed', command=f.index, status=f.status)
            path, rec = self.newest_lane_record()
            probs = self.lane_record_problems(rec) if path and path != before else ['it wrote no new record']
            raise Stop('the lane\'s pre-flight did not pass: ' + '; '.join(probs) + '. The run does not start until it does: '
                       'fix what it names (a limit, a balance, a key, a page), then start the engine again.')
        except Stop as e:
            self.records.attempt(sid, 'stopped', why=str(e)[:300])
            raise
        path, rec = self.newest_lane_record()
        if path is None or path == before:
            self.records.attempt(sid, 'failed', status='record')
            raise Stop('the lane\'s pre-flight ended without writing a new record, so the bench\'s entries cannot be made '
                       'from it. The run does not start.')
        probs = self.lane_record_problems(rec)
        if probs:
            self.records.attempt(sid, 'failed', status='record')
            raise Stop('the lane\'s pre-flight did not pass: ' + '; '.join(probs) + '. The run does not start until it does.')
        began = str(rec.get(spec.get('time_field', 'utc')))
        rows = rec.get(spec.get('providers_field', 'providers'))
        balances = spec.get('balances') if isinstance(spec.get('balances'), dict) else {}
        self.confirm_project_limit(rows)
        self.say(f'  The bench\'s pre-flight entries, from the lane\'s record {os.path.basename(path)} (begun {began}):')
        failed = []
        for p in self.bench.providers():
            name = p.get('name')
            row = rows[name]
            key_ok = row.get('key_valid') is True
            self.bench_preflight(name, 'key', key_ok, ['--note', f'key valid: {"yes" if key_ok else "no"} (the lane\'s '
                                                       f'pre-flight {os.path.basename(path)}, begun {began})'])
            served_ok = row.get('model_served') is True
            self.bench_preflight(name, 'model', served_ok, ['--served', str(p.get('model')) if served_ok else 'none'])
            if not key_ok:
                failed.append(f'{name} key (not valid as the lane\'s pre-flight read it)')      # release 1.1.2 (D1)
            if not served_ok:
                failed.append(f'{name} model (the model string was not served)')               # release 1.1.2 (D1)
            how = balances.get(name) if isinstance(balances.get(name), dict) else {}
            if how.get('from') == 'record':
                ok, why = self.balance_from_lane_record(p, row, how, os.path.basename(path), began)
            else:
                bal = dict((p.get('readback') or {}).get('balance') or {}, commands=[])
                ok, why = self.balance_by_bench(p, bal, cfg)
            failed += [] if ok else [f'{name} balance ({why})']
        if failed:
            raise Stop('the pre-flight failed for ' + '; '.join(failed) + ': each is recorded as a fail, and the run does '
                       'not start until it passes. Fix the account, then start the engine again.')
        self.records.attempt(sid, 'entries')

    def balance_from_lane_record(self, p, row, how, name, began):
        """A balance the lane's pre-flight read through the provider's balance interface, from its record (the field the
        profile names), converted to the planned currency at the kit's rate, rounded down to the penny."""
        v = row
        for part in str(how.get('field', 'balance.usd')).split('.'):
            v = v.get(part) if isinstance(v, dict) else None
        cur = str((p.get('planned_spend') or {}).get('currency', 'GBP')).upper()
        self.bench.fresh()
        need, _ = self.bench.m.required_balance(p)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            self.record_balance(p.get('name'), False, decimal.Decimal('0'), cur, 'api', [],
                                f'the lane\'s pre-flight {name} holds no balance read through the provider\'s interface')
            return False, 'no balance in the lane\'s record'
        usd = decimal.Decimal(str(v))
        r, src = self.rate(p)
        value = (usd / r).quantize(CENT, rounding=decimal.ROUND_DOWN) if cur == 'GBP' else usd
        note = (f'USD {usd} read through the provider\'s balance interface by the lane\'s pre-flight {name}, begun {began}, '
                f'at USD {r} a pound ({src}), {cur} {value}')
        ok = value > 0 and need is not None and value >= decimal.Decimal(str(need))
        self.record_balance(p.get('name'), ok, value, cur, 'api', [], note)
        return ok, ('below the required ' + (f'{need:.2f} {cur}' if need is not None else 'balance')) if not ok else ''

    def do_preflight(self, step):
        sid = step['id']
        cfg = self.cfg()
        ok, missing = self.bench.preflight_state(cfg)
        if ok:
            self.say('  The bench\'s pre-flight entries stand, within their six hours.')
            return self.record_done(step, None)
        self.check_disk(f'before step {sid}')
        if self.lane_preflight():
            self.preflight_by_lane(step)
        else:
            self.preflight_by_bench(step)
        self.record_done(step, None)

    def preflight_by_lane(self, step):
        """The lane's own pre-flight, given afresh every time (the refute's F1: a lane record is never reused, so the
        bench's entries are always as young as the read-back his answers made), then the bench's entries from its
        record."""
        if self.lane_record_spec():
            return self.preflight_by_lane_record(step)
        sid = step['id']
        self.say('  The lane\'s own pre-flight reads both registrations and each key, then asks you its questions.')
        self.preflight_pages_words()
        cfg = self.cfg()
        self.ensure_shell(cfg)
        pseudo = {'id': sid, 'commands': [{'run': c} for c in self.lane_preflight()], 'pass_rule': []}
        self.records.attempt(sid, 'start')
        try:
            self.run_commands(pseudo, after_start=self.open_pages)
        except StepFailed as f:
            self.records.attempt(sid, 'failed', command=f.index, status=f.status)
            unit = self.companion_unit()
            probs = unit.lane_record_problems(unit.newest_lane_record())
            raise Stop('the lane\'s pre-flight did not pass' + (': ' + '; '.join(str(p) for p in probs) if probs else '') +
                       '. The run does not start until it does: fix what it names (a balance, a limit, a key), then '
                       'start the engine again.')
        except Stop as e:
            self.records.attempt(sid, 'stopped', why=str(e)[:300])
            raise
        unit = self.companion_unit()
        probs = unit.lane_record_problems(unit.newest_lane_record())
        if probs:
            self.records.attempt(sid, 'failed', status='record')
            raise Stop('the lane\'s pre-flight did not pass: ' + '; '.join(str(p) for p in probs) +
                       '. The run does not start until it does.')
        lines, notes, code = self.companion_preflight_lines()
        for n in notes:
            self.say('  ' + n)
        if code != 0 or not lines:
            raise Stop('the lab companion refused a pre-flight entry (its words are above), so the run does not start')
        rec = unit.newest_lane_record()
        began = str((rec or {}).get('data', {}).get('utc', ''))
        self.say('  The bench\'s six pre-flight entries, from the lane\'s record of your answers. Each balance entry\'s read '
                 f'time is when the lane\'s pre-flight began ({began}), just before the engine opened the billing pages '
                 'for your reading:')
        for argv in lines:
            c, _ = self.bench.call(argv)
            if c != 0:
                raise Stop('the bench refused a pre-flight entry (its words are above)')
        self.records.attempt(sid, 'entries')

    def companion_preflight_lines(self):
        """The companion's preflight-lines, given to the bench as the author would paste them: (argv lists, its notes,
        its exit code). Every line is checked to be this bench's preflight command before it is given."""
        unit = self.companion_unit()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                code = self.C.cmd_preflight_lines(unit, {})
            except self.C.Refused as e:
                return [], [f'REFUSED: {without_hand_command(str(e))}'], 1
        lines = buf.getvalue().splitlines()
        # Its words that matter on the engine's route: a refusal, the lane's clock and a note on the seal. Its words for
        # the hand route (paste these lines, do not paste one, the next command to type) are not shown, since the engine
        # gives the lines itself (the refute's N3).
        notes = [l[2:] if l.startswith('# ') else l[1:] for l in lines
                 if l.startswith(('# REFUSED', '# The lane\'s own clock', '# note:'))]
        argvs = []
        for l in lines:
            if not l.strip() or l.startswith('#'):
                continue
            toks = shlex.split(l)
            if len(toks) < 4 or toks[0] != 'python3' or not same_file(toks[1], self.bench.path) or toks[2] != 'preflight':
                raise Stop(f'the companion printed a line that is not this bench\'s preflight command: {l}')
            argvs.append(toks[2:])
        self.log(f'the companion\'s preflight-lines: {len(argvs)} entries' + (f', exit {code}' if code else ''))
        return argvs, notes, code

    def preflight_by_bench(self, step):
        """The bench's own read-backs, provider by provider: each read-back run in the shell with its output shown and
        read for its status line, its model string and its balance; a balance no provider interface gives is his to
        read on the billing page the engine opens."""
        cfg = self.cfg()
        self.ensure_shell(cfg)
        failed = []
        for p in self.bench.providers():
            name, rb = p.get('name'), p.get('readback') or {}
            self.say(f'  Provider {name}: model {p.get("model")}')
            text, sts = self.capture_all(rb.get('key', {}).get('commands'), cfg)
            codes = re.findall(r'\bHTTP\s*(\d{3})\b', text)
            ok = bool(codes) and all(c == '200' for c in codes) and 'NOT SET' not in text and all(s == 0 for s in sts)
            note = ('HTTP ' + codes[-1]) if codes else ('the key is not set in this shell' if 'NOT SET' in text else
                                                       'no status line was printed')
            self.bench_preflight(name, 'key', ok, ['--note', note])
            failed += [] if ok else [f'{name} key ({note})']
            text, sts = self.capture_all(rb.get('model', {}).get('commands'), cfg)
            served = self.served(text, p.get('model'))
            ok = served == p.get('model') and all(s == 0 for s in sts)
            self.bench_preflight(name, 'model', ok, ['--served', served or 'none'])
            failed += [] if ok else [f'{name} model ({served or "none"} served)']
            ok, why = self.balance_by_bench(p, rb.get('balance') or {}, cfg)
            failed += [] if ok else [f'{name} balance ({why})']
        if failed:
            raise Stop('the pre-flight failed for ' + '; '.join(failed) + ': each is recorded as a fail, and the run does '
                       'not start until it passes. Fix the account, then start the engine again.')

    def capture_all(self, cmds, cfg):
        if not isinstance(cmds, list) or not cmds:
            raise Stop('a read-back of kit/PROVIDERS.json has no commands: give this pre-flight by the manual route')
        text, sts = '', []
        for run in cmds:
            ex = self.bench.render(run, cfg)
            if PLACEHOLDER.search(ex) or '__eden' in ex or self.bench.m.lint_command(ex, self.bench.key_vars()):
                raise Stop(f'a read-back line cannot be run unattended: {run}')
            self.say(f'  $ {self.display(run, cfg)}')
            st, out = self.shell.capture(ex)
            self.log(f'read-back: {self.display(run, cfg)} -> exit status {st}')
            text += out + '\n'
            sts.append(st)
        return text, sts

    def served(self, text, planned):
        for line in text.splitlines():
            s = line.strip()
            if s.startswith('NOT SERVED'):
                return None
            if s.startswith('served:'):
                toks = [t.strip('(),') for t in s[len('served:'):].split()]
                if planned in toks:
                    return planned
                return toks[0] if toks else None
        return None

    def rate(self, p):
        rates = {decimal.Decimal(m) for q in self.bench.providers()
                 for m in RATE_IN_KIT.findall(json.dumps(((q.get('readback') or {}).get('balance') or {})))}
        if len(rates) == 1:
            r = rates.pop()
            return r, f'the kit\'s planning rate (kit/PROVIDERS.json: dividing by {r})'
        prof = (self.profile or {}).get('planning_rate') or {}
        if number(prof.get('usd_per_gbp')):
            return decimal.Decimal(str(prof['usd_per_gbp'])), str(prof.get('source') or 'the engine\'s profile')
        while True:
            v = self.ask('The kit states no rate from US dollars to pounds. Type the US dollars a pound you use (such as '
                         '1.30): ')
            if NUMBER_RE.match(v) and decimal.Decimal(v) > 0:
                src = self.ask('And its source, in a few words: ')
                return decimal.Decimal(v), src or 'the author\'s rate'

    def balance_by_bench(self, p, bal, cfg):
        name, cur = p.get('name'), str((p.get('planned_spend') or {}).get('currency', 'GBP')).upper()
        self.bench.fresh()
        need, why = self.bench.m.required_balance(p)
        cmds = bal.get('commands')
        if isinstance(cmds, list) and cmds:
            text, sts = self.capture_all(cmds, cfg)
            amount, currency = self.balance_from_reply(text, cur)
            if amount is None:
                self.say('  The read-back printed no balance the engine can read.')
                amount, currency = self.ask_amount(name, 'the funds the read-back printed')
            source, extra = 'api', []
        else:
            page = str(bal.get('page') or '')
            self.say(f'  No provider interface gives this balance: the engine opens {page or "the billing page"}.')
            if SAFE_URL.match(page):
                self.open_pages([page])
            amount, currency = self.ask_amount(name, f'the funds available you read on {page or "the billing page"}')
            source, extra = 'console', ['--page', page or 'the billing page', '--read-utc', stamp()]
        note = f'{amount} {currency} as read'
        value = decimal.Decimal(str(amount))
        if currency != cur:
            if currency == 'USD' and cur == 'GBP':
                r, src = self.rate(p)
                value = (value / r).quantize(CENT, rounding=decimal.ROUND_DOWN)
                note = f'USD {amount} at USD {r} a pound ({src}), GBP {value}'
            else:
                return self.record_balance(name, False, value, currency, source, extra,
                                           f'{amount} {currency}: not in the planned currency {cur}, and no rate is known'), 'currency'
        ok = value > 0 and need is not None and value >= decimal.Decimal(str(need))
        self.record_balance(name, ok, value, cur, source, extra, note)
        return ok, ('below the required ' + (f'{need:.2f} {cur}' if need is not None else 'balance')) if not ok else ''

    def balance_from_reply(self, text, cur):
        for m in re.finditer(r'\{.*\}', text, re.S):
            try:
                d = json.loads(m.group(0))
            except ValueError:
                continue
            infos = d.get('balance_infos') if isinstance(d, dict) else None
            if isinstance(infos, list):
                rows = [i for i in infos if isinstance(i, dict) and i.get('total_balance') is not None]
                pick = [i for i in rows if str(i.get('currency', '')).upper() == cur] or (rows if len(rows) == 1 else [])
                if len(pick) == 1:
                    try:
                        return float(pick[0]['total_balance']), str(pick[0].get('currency', '')).upper()
                    except (TypeError, ValueError):
                        return None, None
        return None, None

    def ask_amount(self, name, what):
        while True:
            v = self.ask(f'  {name}: {what}, as an amount and its currency (such as 120.50 USD): ')
            m = re.fullmatch(r'\s*(?:([A-Za-z]{3})\s*)?(\d+(?:\.\d+)?)\s*([A-Za-z]{3})?\s*', v.replace(',', ''))
            if m and (m.group(1) or m.group(3)) and not (m.group(1) and m.group(3)):
                return float(m.group(2)), (m.group(1) or m.group(3)).upper()
            self.say('  Give it as a number and a three-letter currency, such as 120.50 USD.')

    def record_balance(self, name, ok, value, currency, source, extra, note):
        args = ['preflight', name, 'balance', 'pass' if ok else 'fail', '--amount', str(value), '--currency', currency]
        args += (['--source', source] + extra) if ok else []
        args += ['--note', note]
        self.bench_preflight_args(args)
        return ok

    def bench_preflight(self, name, check, ok, extra):
        self.bench_preflight_args(['preflight', name, check, 'pass' if ok else 'fail'] + extra)

    def bench_preflight_args(self, args):
        code, _ = self.bench.call(args)
        if code != 0:
            raise Stop('the bench refused a pre-flight entry (its words are above)')

    # -- the run-start record
    def preflight_standing(self, margin_minutes=0):
        """(whether the bench's pre-flight entries stand now, with at least margin_minutes of their six hours left; what
        is missing): the check the bench makes before it records the run-start record, with a margin for his reading."""
        cfg = self.cfg()
        ok, missing = self.bench.preflight_state(cfg)
        if not ok or not margin_minutes:
            return ok, missing
        times = [parse_utc(str(r.get('read_utc') or r.get('utc') or '')) for p in (cfg.get('preflight') or {}).values()
                 if isinstance(p, dict) for r in p.values() if isinstance(r, dict)]
        times = [t for t in times if t is not None]
        if times:
            left = min(times) + dt.timedelta(hours=PREFLIGHT_HOURS) - utc_now()
            if left < dt.timedelta(minutes=margin_minutes):
                return False, [f'the oldest entry, read at {stamp(min(times))}, has {max(0, int(left.total_seconds() // 60))} '
                               f'minutes of its six hours left, less than the {margin_minutes} the record and your reading need']
        return ok, missing

    def refresh_preflight(self, why):
        """The pre-flight route again, before the run-start record, when the bench's entries no longer stand (the
        refute's F1: entries older than six hours left every start stopped at step 3.2, with no way forward)."""
        pf = next((s for s in self.bench.steps() if s.get('preflight')), None)
        if pf is None:
            raise Stop('the bench\'s pre-flight entries do not stand (' + why + '), and the kit has no pre-flight step to give again')
        self.say(f'  The bench\'s pre-flight entries no longer stand ({why}): the pre-flight comes again first, as at step '
                 f'{pf["id"]}, so that the run-start record names a pre-flight within its six hours.')
        self.check_disk(f'before the pre-flight again (step {pf["id"]})')
        if self.lane_preflight():
            self.preflight_by_lane(pf)
        else:
            self.preflight_by_bench(pf)
        ok, missing = self.preflight_standing()
        if not ok:
            raise Stop('after the pre-flight again, the bench\'s entries still do not stand: ' + '; '.join(missing[:4]))

    def do_run_start(self, step):
        sid = step['id']
        self.check_previous(step, False)
        for round_ in range(3):
            ok, missing = self.preflight_standing(margin_minutes=RECORD_MARGIN_MINUTES)
            if not ok:
                self.refresh_preflight('; '.join(missing[:3]))
            if self.lane_preflight() and not self.lane_record_spec():
                text = self.record_by_companion(step)
            else:
                text = self.record_generic(step)
            self.say('', 'Your run-start record, as it now stands:', '')
            for line in text.splitlines():
                self.say('  ' + line)
            self.say('')
            self.choose(f'Read it whole. Type yes to mark the run started (step {sid}), or stop: ', ('yes', 'stop'))
            ok, missing = self.preflight_standing()
            if ok:
                break
            self.say('  While you read, the pre-flight passed its six hours: it comes again, and the record is written anew '
                     '(the one you read is kept beside it).')
        else:
            raise Stop('the pre-flight passed its six hours three times before the run started; start the engine again when '
                       'you have the time to go straight on')
        self.records.attempt(sid, 'start')
        try:
            self.run_commands(step)
        except StepFailed as f:
            self.records.attempt(sid, 'failed', command=f.index, status=f.status)
            raise
        except Stop as e:
            self.records.attempt(sid, 'stopped', why=str(e)[:300])
            raise
        self.bench.call(['note', f'step {sid}: the author made his statement and read the prices in the Eden Lab engine\'s '
                                 'terminal, read his record and typed yes to mark the run started'], echo=False)
        self.record_done(step, None)

    def record_by_companion(self, step):
        """The companion's record-start: every blank the author's own records answer, filled as it fills them; then the
        blanks only he can answer, asked here: each price as he reads it on the price page (opened for him), the time
        he gives it, his statement, and the time he finishes."""
        C, unit = self.C, self.companion_unit()
        target = unit.record_path()
        try:
            C.safe_target(unit, target, os.path.dirname(target))
            if unit.run_started():
                raise Stop('the run has started already; its record is never written again')
            if os.path.lexists(target):
                use = self.existing_record(unit, target)
                if use is not None:
                    return use
            template = unit.text(unit.template_path)
            ctx = C.RecordContext(unit)
            text, unfilled, his = C.render_record(unit, ctx, template)
        except C.Refused as e:
            raise Stop(f'the run-start record cannot be written yet: {e}')
        if unfilled:
            raise Stop('the run-start record cannot be written: ' + '; '.join(unfilled))
        text = self.engine_provenance(text, template)
        text = self.fill_his_blanks(unit, ctx, text)
        self.check_record(unit, ctx.statement, text)
        try:
            kept = C.keep_beside(unit, target) if os.path.lexists(target) else None
            self.write_run_start_record(unit, target, text, kept is None)
        except C.Refused as e:
            raise Stop(f'the record was not written: {e}')
        self.log(f'the run-start record written by the companion\'s writer: {os.path.relpath(target, self.lab)} (SHA-256 '
                 f'{sha256_bytes(text.encode("ascii"))})' + (f'; the earlier one kept as {os.path.basename(kept)}' if kept else ''))
        return text

    ENGINE_PROVENANCE = ('Written by the Eden Lab engine {version} (`eden_lab.py`, SHA-256 `{esha}`), filled in at `{at}` from '
                         '`kit/RUN-START-RECORD-TEMPLATE.md` (SHA-256 `{tsha}`). The blanks the author\'s own records answer '
                         'were filled by the reviewed filler of the lab companion {cversion} (`eden_lab_companion.py`, SHA-256 '
                         '`{csha}`), loaded at those bytes: the values recorded in `lab/bench.json` (the registration, his seal '
                         'and the six pre-flight entries, whose read times section 5 repeats), the lane\'s pre-flight record '
                         'named in section 5, made in his terminal by the lane\'s pre-flight command and his answers to its '
                         'questions (the time in section 1 and the closing time in section 5 are that record\'s own), '
                         '`run/osf-presence.txt`, and SHA-256 values computed from the files at that time. The rest he typed '
                         'in the engine\'s terminal: each price as he read it on the price page the engine opened or named for '
                         'him, beside the clock\'s time when he gave it, and his statement of section 3, word for word. The '
                         'time written at the end is the clock\'s when his statement was accepted. Step {rs} is recorded only '
                         'after this record has been shown to him whole and he has typed yes; the bench then checks the record '
                         'and keeps its SHA-256. Nothing here is ever a key, a token or an account identifier.')

    def engine_provenance(self, text, template):
        """The record's account of how it was made is the engine's own (the refute's B3): the companion's line names its
        own command, which did not write this record, and the record is hashed at step 3.2 and never written again."""
        lines = text.split('\n')
        k = next((i for i, l in enumerate(lines) if l.startswith('Filled in at `') and 'eden_lab_companion.py' in l), None)
        if k is None:
            raise Stop('the companion\'s filled record has no account of its making where the engine expects it, so the '
                       'engine cannot state its own; nothing was written')
        rs = self.bench.run_start_index()
        lines[k] = self.ENGINE_PROVENANCE.format(
            version=VERSION, esha=sha256_file(ENGINE_FILE), at=stamp(), tsha=sha256_bytes(template.encode('utf-8')),
            cversion=COMPANION_VERSION, csha=self.companion_sha,
            rs=self.bench.steps()[rs]['id'] if rs is not None else 'the run-start step')
        return '\n'.join(lines)

    def write_run_start_record(self, unit, target, text, exclusive):
        """The one place the engine writes into unit/run: the run-start record the run sheet asks the author to write,
        through the companion's own guarded writer (never through a link; never into the sealed parts)."""
        data = text.encode('ascii')
        self.C._write_file(target, data, exclusive=exclusive, deny=unit.deny)
        if unit.read(target) != data:
            raise Stop(f'{target} does not read back as written')

    def existing_record(self, unit, target):
        """A record that stands already (written by hand, say) is offered for use only when it passes the checks the
        engine's own record passes: no blank left and, where the lane's pre-flight is the route, the companion's own
        checks (the lane's newest record named with its SHA-256, his prices equal to the registered ones)."""
        text = unit.text(target)
        left = [m.group(0) for m in self.C.BLANK.finditer(text)]
        if left or not self.lane_preflight():
            probs = []
        elif self.lane_record_spec():
            probs = self.lane_record_problems(self.newest_lane_record()[1])
        else:
            probs = unit.record_problems(unit.newest_lane_record())
        if not left and self.lane_record_spec():
            probs = list(probs) + self.existing_attestation_problems(unit, text)
        elif not left and 'preflight ids' in text.lower():
            probs = list(probs) + self.stale_preflight_ids(text)
        if left or probs:
            self.say(f'  A run-start record stands already, ' + (f'with {len(left)} blank(s) left' if left else
                     'which does not pass: ' + '; '.join(without_hand_command(str(x)) for x in probs)) + '. The engine '
                     'writes it anew and keeps that one beside it under a dated name.')
            return None
        self.say('  A run-start record stands already, with no blank left:')
        for line in text.splitlines():
            self.say('    ' + line)
        ans = self.choose('  Type use to keep it as your record, new to write it anew (the old one is kept beside it), or '
                          'stop: ', ('use', 'new', 'stop'))
        return text if ans == 'use' else None

    def fill_his_blanks(self, unit, ctx, text):
        C = self.C
        lines, header, out, price_rows = text.split('\n'), None, [], []
        for k, line in enumerate(lines):
            nxt = lines[k + 1] if k + 1 < len(lines) else ''
            if line.lstrip().startswith('|'):
                if re.match(r'^\s*\|[\s:|-]+\|\s*$', nxt) and '-' in nxt:
                    header = C.table_cells(line)
            else:
                header = None
            if header and '<as read>' in line:
                price_rows.append((k, list(header)))
        answers = {}
        for k, header in price_rows:
            cells = C.table_cells(lines[k])
            p = C.row_provider(unit, cells[0] if cells else '')
            page = next((c for c in cells if SAFE_URL.match(c.strip('`'))), '')
            self.say(f'  The price page for {cells[0]}: {page or "(the template names none)"}')
            if page:
                self.open_pages([page.strip('`')])
            vals = []
            for col in ('input', 'output'):
                j = next((i for i, h in enumerate(header) if col in h.lower()), None)
                label = header[j] if j is not None else col
                while True:
                    v = self.ask(f'    {label}, as the page shows it today: ').replace(',', '')
                    if NUMBER_RE.match(v):
                        break
                    self.say('    Give the figure only, such as 0.10.')
                vals.append(v)
            answers[k] = (vals, stamp())
            self.log(f'his reading of the price page for {p.get("name") if p else cells[0]}, at {answers[k][1]}')
        for k, line in enumerate(lines):
            if k in answers:
                (a, b), t = answers[k]
                line = line.replace('<as read>', a, 1).replace('<as read>', b, 1).replace('<UTC>', t)
            out.append(line)
        text = '\n'.join(out)
        probs = unit.record_price_problems(text)
        if probs:
            raise Stop('; '.join(probs) + '. Nothing was written.')
        statement = ctx.statement
        self.say('', '  Your statement, which the record carries in its section 3. Type it word for word; only you make it:',
                 '    ' + statement)
        for attempt in range(3):
            got = self.ask('  Your statement: ')
            if got == statement:
                break
            self.say('  That is not the statement word for word. Type it again.')
        else:
            raise YourStop('the statement was not given word for word; nothing was written', manual=False)
        out = [statement if line == C.STATEMENT_BLANK else line for line in text.split('\n')]
        written = stamp()
        out = [l.replace('<UTC>', written) if l.lstrip().lower().startswith('written at') else l for l in out]
        self.log('his statement made, word for word; the record finished at ' + written)
        return '\n'.join(out)

    def check_record(self, unit, statement, text):
        C = self.C
        left = [m.group(0) for m in C.BLANK.finditer(text)]
        if left:
            raise Stop('the record still has a blank: ' + ', '.join(left[:4]))
        if statement and statement not in text.split('\n'):
            raise Stop('the record does not carry the statement on a line of its own')
        if any(ord(ch) > 127 for ch in text) or any(d in text for d in C.DASHES):
            raise Stop('the record would hold a character that is not ASCII, or an em or en dash')
        if C.secret_in_record(text):
            raise Stop('the record would hold a value shaped like a key or a token')

    def record_generic(self, step):
        """For a unit whose pre-flight is the bench's own (no lane record for the companion to read): the kit's template,
        each blank the bench's own records answer filled from lab/bench.json, every other blank asked of him with its
        line shown, each time the clock's when he gives the row, his statement in his own typing; written through the
        companion's guarded writer."""
        C, unit, cfg = self.C, self.companion_unit(), self.cfg()
        rule = step.get('pass_rule', [])
        rel = next((c['path'] for c in rule if c.get('check') == 'file_exists'), 'unit:run/RUN-START-RECORD.md')
        self.bench.fresh()
        target = self.bench.m.where(rel, cfg)
        statement = next((str(c['text']) for c in rule if c.get('check') == 'file_contains' and c.get('text')), '')
        try:
            C.safe_target(unit, target, os.path.dirname(target))
            if os.path.lexists(target):
                use = self.existing_record(unit, target)
                if use is not None:
                    return use
        except C.Refused as e:
            raise Stop(f'the run-start record cannot be written: {e}')
        template = read_bytes(os.path.join(self.lab, 'kit', 'RUN-START-RECORD-TEMPLATE.md')).decode('utf-8')
        text = self.fill_generic(template, cfg, statement)
        self.check_record(unit, statement, text)
        try:
            kept = C.keep_beside(unit, target) if os.path.lexists(target) else None
            self.write_run_start_record(unit, target, text, kept is None)
        except C.Refused as e:
            raise Stop(f'the record was not written: {e}')
        self.log(f'the run-start record written by the companion\'s writer: {os.path.relpath(target, self.lab)} (SHA-256 '
                 f'{sha256_bytes(text.encode("ascii"))})')
        return text

    GENERIC_PROVENANCE = ('Filled in at `{at}` from `kit/RUN-START-RECORD-TEMPLATE.md` (SHA-256 `{tsha}`) by the Eden Lab '
                          'engine {version} (`eden_lab.py`, SHA-256 `{esha}`): each blank the bench\'s own records answer '
                          '(its registration values and its pre-flight entries in `lab/bench.json`) from them, and every '
                          'other blank as the author gave it in '
                          'the engine\'s terminal, each time the clock\'s when he gave it, his statement in his own typing. '
                          'Nothing here is ever a key, a token or an account identifier.')

    def fill_generic(self, template, cfg, statement):
        C = self.C
        lines = template.split('\n')
        h1 = next((k for k, l in enumerate(lines) if l.startswith('# ')), None)
        h2 = next((k for k, l in enumerate(lines) if l.startswith('## ')), None)
        if h1 is None or h2 is None or h2 < h1:
            raise Stop('kit/RUN-START-RECORD-TEMPLATE.md has no title and sections the engine can read')
        self.record_stop_words = next((l.strip() for l in lines if re.search(r'\bstop here\b', l, re.I)), '')  # D5 (a)
        prov = self.GENERIC_PROVENANCE.format(at=stamp(), tsha=sha256_bytes(template.encode('utf-8')), version=VERSION,
                                              esha=sha256_file(ENGINE_FILE))
        out, header, said, sep = lines[:h1 + 1] + ['', prov, ''], None, False, r'^\s*\|[\s:|-]+\|\s*$'
        for k in range(h2, len(lines)):
            line = lines[k]
            if statement and line.strip() == statement:
                out.append('\x00STATEMENT\x00')
                said = True
                continue
            nxt = lines[k + 1] if k + 1 < len(lines) else ''
            table = line.lstrip().startswith('|')
            if not table:
                header = None
            elif re.match(sep, nxt) and '-' in nxt:
                header = C.table_cells(line)
            new, pos = [], 0
            for m in C.BLANK.finditer(line):
                if table and header is not None and not re.match(sep, line):
                    col = line[:m.start()].count('|') - 1
                    value = self.generic_cell(C.table_cells(line), header, col, cfg, m.group(1))
                else:
                    value = self.generic_line(m.group(1), line[:m.start()], line, cfg)
                new.append(line[pos:m.start()] + value)
                pos = m.end()
            out.append(''.join(new) + line[pos:])
        if statement and not said:
            raise Stop('the template does not hold, on a line of its own, the statement the bench checks: ' + statement)
        if statement:
            self.say('', '  Your statement, which the record carries. Type it word for word; only you make it:', '    ' + statement)
            for attempt in range(3):
                if self.ask('  Your statement: ') == statement:
                    break
                self.say('  That is not the statement word for word. Type it again.')
            else:
                raise YourStop('the statement was not given word for word; nothing was written', manual=False)
        written = stamp()
        return '\n'.join(statement if l == '\x00STATEMENT\x00' else l.replace('\x00WRITTEN\x00', written) for l in out)

    def generic_cell(self, cells, header, col, cfg, inner):
        h = header[col].lower() if 0 <= col < len(header) else ''
        if 'yes or no' in h or inner.strip().lower() == 'yes or no':
            return self.yes_or_no_cell(cells, header, col, inner)                    # release 1.1.2 (D5 (a), (b))
        heads = ' '.join(x.lower() for x in header)
        name = (cells[0] if cells else '').strip().strip('`').split(',')[0].strip()
        if 'lab log ids' in heads or 'preflight ids' in heads:
            rec = (cfg.get('preflight') or {}).get(name) or {}
            key, model, bal = rec.get('key') or {}, rec.get('model') or {}, rec.get('balance') or {}
            if 'key valid' in h and key.get('note'):
                return str(key['note'])
            if 'served' in h and model.get('served'):
                return str(model['served'])
            if 'balance' in h and bal.get('amount') is not None:
                return f'{bal["amount"]} {bal.get("currency", "")}'.strip()
            if 'how it was read' in h and bal.get('source'):
                return str(bal['source']) + (f': {bal["page"]}' if bal.get('page') else '')
            if 'utc read' in h and (bal.get('read_utc') or bal.get('utc')):
                return str(bal.get('read_utc') or bal.get('utc'))
            if 'ids' in h and all(rec.get(c, {}).get('id') for c in ('key', 'model', 'balance')):
                return ', '.join(f'{c} {rec[c]["id"]}' for c in ('key', 'model', 'balance'))
        if 'utc' in h and 'read' in h:
            return stamp()                                  # the time of his reading: the clock's, as he gives the row
        return self.ask_blank(f'{cells[0] if cells else "row"}: {header[col] if 0 <= col < len(header) else inner}')

    def generic_line(self, inner, lead, line, cfg):
        low, b = inner.strip().lower(), cfg.get('blanks', {})
        if low.startswith('todo'):
            raise Stop('the run-start template still holds a TODO for a person: <' + inner + '>')
        if line.lstrip().lower().startswith('written at'):
            return '\x00WRITTEN\x00'
        if 'utc' in low and ('approved' in low or 'registry' in low or 'approved and public' in lead.lower()):
            if b.get('approved_public_utc'):
                return str(b['approved_public_utc'])
        if (low in ('identifier', 'the identifier') or 'five characters' in low) and b.get('registration_id'):
            return str(b['registration_id'])
        if 'as the registry shows it' in low and b.get('registration_doi'):
            return str(b['registration_doi'])
        want = self.lane_limit_usd(line) if low == 'usd' else None
        if want is not None:
            return self.ask_lane_limit(line, inner, want)                             # release 1.1.2 (D5 (d))
        return self.ask_blank(f'{line.strip()[:120]}: <{inner}>')

    def ask_blank(self, where):
        while True:
            v = self.ask(f'  The record asks for {where}. Your answer: ')
            if v and not looks_like_a_secret(v) and '<' not in v and '>' not in v and all(ord(c) < 128 for c in v):
                return v
            self.say('  Give it in plain words (no key, no < or >).')

    # -- a reading
    def do_reading(self, step):
        sid = step['id']
        cfg = self.cfg()
        ws = os.path.join(self.unit_dir(cfg), 'workspace')
        for c in step.get('commands', []):
            for tok in shlex.split(self.bench.render(c['run'], cfg))[1:]:
                p = tok.replace('$UNIT', self.unit_dir(cfg)).replace('${UNIT}', self.unit_dir(cfg))
                if sealed_like(p) or any(inside(os.path.join(ws, d), p) for d in ('looks', 'private')):
                    raise Stop(f'the reading of step {sid} names {tok}, which the engine never prints')
        self.check_previous(step, False)
        self.records.attempt(sid, 'start')
        try:
            self.run_commands(step)
        except StepFailed as f:
            self.records.attempt(sid, 'failed', command=f.index, status=f.status)
            raise
        self.say('', '  ' + ' '.join(step.get('text', []))[:600])
        self.choose(f'Read it above (run sheet, step {sid}). Type yes once you have read it, or stop: ', ('yes', 'stop'))
        self.bench.call(['note', f'step {sid}: the author typed yes in the Eden Lab engine\'s terminal once he had read it'],
                        echo=False)
        self.record_done(step, None)

    def unit_dir(self, cfg):
        v = str(cfg.get('blanks', {}).get('UNIT') or 'unit')
        return v if os.path.isabs(v) else os.path.join(self.lab, v)

    # -- the end
    def finish(self):
        """The end: the line he sends and where the results are, printed first (the refute's F5), then any optional step
        whose time has come. A step the profile gives a later time (Unit 83's 5.3, a day after the stamp, when the
        calendar has committed to a block) is offered only once that time has passed; before it, he is told when."""
        cfg = self.cfg()
        if self.bench.next_step(cfg) is not None:
            return
        self.say('', 'Every step that is not optional is recorded.')
        for line in self.end_lines(cfg):
            self.say(line)
        self.log('the run is recorded to its end')
        again, _ = self.again_step()
        skip = {again['id']} if again else set()
        for s in self.bench.steps():
            skip |= {r['id'] for r in self.remedies(s)}
        rs = self.bench.run_start_index()
        for s in self.bench.steps()[(rs + 1 if rs is not None else 0):]:
            if not s.get('optional') or s['id'] in cfg.get('done', {}) or s['id'] in skip:
                continue
            when = self.later_time(s, cfg)
            if when is not None and utc_now() < when:
                self.say('', f'Step {s["id"]} is optional: {s.get("title", "")}. Its time comes at {stamp(when)}: open the '
                             'launcher again after then, and the engine offers it.')
                continue
            self.say('', f'Step {s["id"]} is optional: {s.get("title", "")}')
            for t in s.get('text', []):
                self.say('  ' + t)
            if self.choose(f'Give it now? Type yes or no: ', ('yes', 'no')) == 'yes':
                self.do_command_step(s, paid=False)
                cfg = self.cfg()

    def later_time(self, step, cfg):
        """When an optional step the profile gives a later time may be given (its step done plus its hours), or None."""
        rule = ((self.profile or {}).get('later_steps') or {}).get(step['id'])
        if not isinstance(rule, dict):
            return None
        after = (cfg.get('done', {}).get(str(rule.get('after'))) or {}).get('utc')
        hours = number(rule.get('hours'))
        t = parse_utc(str(after or ''))
        if t is None or hours is None:
            return None
        return t + dt.timedelta(hours=hours)

    def first_look_line(self, state):
        """The one line he sends, from the lane's own record of its first look (lane.py, step_look, read as text: the look
        is marked done with its decision and the sealed record's SHA-256). The state's top-level decision is not read:
        the lane writes stop there when an engine stops between the looks (the refute's F7)."""
        step_name = str(((self.profile or {}).get('send_lines') or {}).get('look_step') or 'look')
        look = ((state.get('done') or {}).get(step_name) if isinstance(state.get('done'), dict) else None) or {}
        detail = look.get('detail') if isinstance(look.get('detail'), dict) else {}
        decision, digest = detail.get('decision'), detail.get('sealed_sha256')
        if look.get('status') == 'done' and digest and decision:
            return f'FIRST LOOK: {decision}; sealed record SHA-256 {digest}.'
        if look.get('status') == 'done' and state.get('look1_failed'):
            return ('FIRST LOOK: it could not be computed; collection continued to the second look\'s size (the lane\'s line '
                    'above gives its error trace\'s SHA-256).')
        if look.get('status') == 'done' and decision and not digest:                  # release 1.1.2 (D6)
            said = ''.join(ch for ch in str(decision) if 32 <= ord(ch) < 127)[:40]
            reason = ''.join(ch for ch in ' '.join(str(detail.get('reason') or '').split()) if 32 <= ord(ch) < 127)[:160]
            return f'FIRST LOOK: {said}' + (f' ({reason})' if reason else '') + '; no sealed record.'
        if look.get('status'):
            why = look.get('detail') if isinstance(look.get('detail'), str) else look.get('status')
            return f'The lane records no first look ({why}); its report says why.'
        return 'The lane records no first look; its report says why.'

    def end_lines(self, cfg):
        spec = (self.profile or {}).get('send_lines') or {}
        out = []
        if spec.get('kind') == 'lane_first_look':
            self.bench.fresh()
            path = self.bench.m.where(spec.get('state', 'unit:workspace/lane_state.json'), cfg)
            try:
                state = json.loads(read_bytes(path).decode('utf-8')) if os.path.isfile(path) else {}
                line = self.first_look_line(state if isinstance(state, dict) else {})
            except (ValueError, OSError):                                              # release 1.1.2 (D12)
                line = ('The lane\'s state file does not read as JSON, so the engine gives no first look; the lane\'s report '
                        'says why.')
            out += ['', 'Send T2-research this line, and nothing else (never the first look\'s record):', '', line, '']
        res = []
        for spec_path in (self.profile or {}).get('results', []):
            self.bench.fresh()
            p = self.bench.m.where(spec_path, cfg)
            if os.path.isfile(p):
                res.append(f'  {p} (SHA-256 {sha256_file(p)})')
        if res:
            out += ['The results:'] + res
        if (self.profile or {}).get('results_package'):
            out.append('The results package: ' + self.profile['results_package'])
        return out

    # -- plan and status (they run nothing)
    def plan(self):
        try:
            self.load()
            for line in self.plan_lines():
                self.say(line)
            return EXIT_OK
        except Stop as e:
            self.say(f'PLAN STOPPED: {e}')
            return e.code

    def status(self):
        try:
            self.load()
            self.bench.call(['status'], actor=False)
            rec = Records(self.lab, self.session)
            att = rec.latest_attempts()
            if att:
                self.say('The engine\'s last attempt at each step (lab/engine/ATTEMPTS.jsonl):')
                for sid, a in att.items():
                    self.say(f'  {sid:6s} {a.get("event")} at {a.get("utc")}')
            if os.path.isfile(rec.transcript):
                self.say(f'The engine\'s transcript: {rec.transcript}')
            self.say('The unit\'s lock (lab/engine/ENGINE.lock): ' + rec.lock_holder() + '.')
            return EXIT_OK
        except Stop as e:
            self.say(f'STATUS STOPPED: {e}')
            return e.code

    def plan_lines(self):
        cfg = self.cfg() if os.path.isfile(os.path.join(self.lab, 'lab', 'bench.json')) else \
            {'blanks': {k: m.get('default', '') for k, m in self.bench.blank_table().items()}, 'done': {}}
        d = self.bench.steps_doc()
        L = [f'Eden Lab engine {VERSION}: the plan for {self.unit_name()}, read at {stamp()}.',
             'Nothing was run: the plan starts no process, calls no network address and writes nothing.',
             f'Unit: {d.get("title", "")}',
             f'Bench: bench/bench.py, SHA-256 {self.bench.sha256} ({KNOWN_BENCHES[self.bench.sha256]}).']
        if self.C is not None:
            L.append(f'Companion: {COMPANION_FILE} {COMPANION_VERSION}, SHA-256 {self.companion_sha}, as pinned.')
        if self.profile:
            bound = ', '.join(sorted((self.profile.get('bound_to') or {}).keys()))
            where = (f'{PACK_PROFILE}, the pack\'s own, at the bytes FOLDER-MANIFEST.sha256 lists' if self.profile_source
                     else f'profiles/{os.path.basename(self.lab)}.json')
            L.append(f'Profile: {where}, SHA-256 {self.profile_sha}, bound to {bound}: every bound file matches.')
        else:
            L.append('Profile: none, so the generic route (no theory registration to read, the default disk floor).')
        code, text = self.bench.call(['manifest'], actor=False, echo=False)
        L.append('Seal, in the bench\'s words: ' + '; '.join(l.strip().rstrip('.') for l in text.splitlines() if l.strip()) + '.')
        code, text = self.bench.call(['selfcheck'], actor=False, echo=False)
        L.append('Selfcheck, in the bench\'s words: ' + (text.strip().splitlines() or ['(nothing)'])[-1])
        free, floor, source = self.disk_free(self.lab), *self.disk_floor()
        L.append(f'Disk: {free / GIB:.1f} GiB free where the unit lives; the floor is {floor:g} GiB ({source}): ' +
                 ('the run would start.' if free >= floor * GIB else 'the run would refuse to start until space is freed.'))
        b = cfg.get('blanks', {})
        L.append('Registration as the bench records it: ' + (f'{b.get("registration_id")}, legacy approved_public_utc '
                 f'{b.get("approved_public_utc")}; see the registry receipt for its evidence basis, not an assumed exact '
                 'approval event' if b.get('approved_public_utc') else 'not yet recorded') + '.')
        L += ['', 'At the start of a run (python3 eden_lab.py run UNIT_DIR, or the launcher):',
              '  - it refuses unless it is attached to an interactive terminal, and refuses on any AI tool\'s environment '
              'marker (' + ', '.join(AI_MARKER_NAMES[:6]) + ', ...; the prefixes ' + ', '.join(AI_MARKER_PREFIXES[:3]) + ', ...);',
              '  - it runs only in a Terminal or iTerm window (TERM_PROGRAM), never in tmux, screen or a remote (ssh) session;',
              '  - it takes the unit\'s lock, lab/engine/ENGINE.lock, for the whole session, and refuses while another session '
              'holds it (a second window, or T2-research recording step 2.1 under /usr/bin/lockf -k);',
              '  - the bench\'s manifest and seal, and its selfcheck, each in the bench\'s own words; then the disk floor, '
              'while a step that runs the unit\'s code remains;',
              '  - it shows the next step and the steps after it, and nothing runs until you type start;']
        lb = self.label_blanks_plan(cfg)
        if lb:
            L.append('  - keychain labels: ' + '; '.join(f'{bid} ({"recorded" if b.get(bid) else "empty"})' for bid in lb) +
                     ': for each it asks you once, if empty' + (' (Return takes the profile\'s suggestion)' if (self.profile or {}).get('keychain_label_suggestions') else '') +
                     ', checks by its exit status alone that a keychain item has the label (security find-generic-password '
                     '-l LABEL, all output to /dev/null), and offers to make a missing one with security '
                     'add-generic-password -a eden-lab -s LABEL -l LABEL -U -w, which asks you for the key with hidden input;')
        L.append('  - then each step below, in the bench\'s order; one bash (--noprofile --norc) for the whole run, without '
                 'any variable of yours named like a key or a token (the run sheet\'s own lines put the keys in it).')
        L += ['', 'Good to know before you start:',
              '  - On the first launch from the Desktop, macOS may ask whether Terminal may open files in your Desktop '
              'folder: click OK.',
              '  - Each pre-flight (step PF, and 4.4 whenever it comes) opens the billing and price pages in your browser '
              f'again: {len(self.preflight_pages())} new tabs each time.',
              '  - The kit states its spend in pounds; each figure is shown in US dollars too, at the kit\'s planning rate'
              + (f' (USD {self.kit_rate()} a pound)' if self.kit_rate() is not None else '') + ', so that it matches your sheet.',
              '  - Each difference from the run sheet\'s letter that the engine makes (step 3.1\'s record lines not given '
              'again in a new shell; a remedy kept by a bench note), and a failed step the sheet calls a defect, is written '
              'with its time in unit/run/DEFECT-LOG.md, which step 5.1 hashes with the results.']
        L += ['', 'The steps, in the bench\'s order:']
        paid = self.paid_steps()
        again, _ = self.again_step()
        done = cfg.get('done', {})
        nxt = self.bench.next_step(cfg) if os.path.isfile(os.path.join(self.lab, 'lab', 'bench.json')) else None
        for s in self.bench.steps():
            L += self.step_plan(s, cfg, done, paid, again, nxt)
        L += ['', 'At the end:'] + ['  ' + x for x in self.end_plan()]
        return L

    def label_blanks_plan(self, cfg):
        out = []
        for s in self.bench.steps():
            for c in s.get('commands', []):
                for bid in self.placeholders(c.get('run', '')):
                    if 'KEYCHAIN' in bid and bid not in out:
                        out.append(bid)
        return out

    def step_plan(self, s, cfg, done, paid, again, nxt):
        sid = s['id']
        flags = []
        if s.get('optional'):
            flags.append('optional')
        if sid in paid:
            flags.append('paid')
        head = f'[{"x" if sid in done else " "}] {sid} {s.get("title", "")}' + (f'  ({", ".join(flags)})' if flags else '')
        if sid in done:
            return ['', head + f'  recorded {done[sid].get("utc")}; the engine never gives it again' +
                    ('' if not s.get('optional') else ' unless its condition holds again')]
        L = ['', head + ('  <- the next step' if sid == nxt else '')]
        self.bench.fresh()
        if s.get('kind') == 'bench':
            L.append('    The engine: the bench\'s own prepare (it only copies and hashes).')
        elif self.bench.m.is_registration_step(s):
            regs = [f'{r.get("id")} ({r.get("role")}' + (f', DOI {r["doi"]}' if r.get('doi') else '') + ')'
                    for r in (self.profile or {}).get('registrations', [])] or ['the registration the bench records (or asks you for)']
            L += [f'    The engine reads {", ".join(regs)} from {OSF_API} by GET (User-Agent {OSF_USER_AGENT}): a 5xx, a 429 or '
                  'a failed read is an error, never "not public"; the DOI must be 10.17605/OSF.IO/<ID>.',
                  '    If both read PUBLIC, it records approved_public_utc, registration_id, registration_doi and REG with '
                  f'the bench\'s set under --actor \'{ACTOR}\' (values set already are checked against the registry, never '
                  'overwritten), keeps the registry\'s reply in lab/engine/, then the bench\'s done.',
                  '    The legacy time field is a public-response observation bound, rounded up to a whole second; '
                  'the exact approval event stays unknown. Public state is confirmed ten seconds after the first read.',
                  '    If either is not public yet, it exits and asks for a restart after the registry notice; '
                  'a later run reads the state again. No approval time is inferred from a schedule.']
        elif s.get('preflight'):
            lane = self.lane_preflight()
            if lane and self.lane_record_spec():
                L += ['    The lane\'s own pre-flight, once for every provider:'] + [f'      $ {c}' for c in lane] + [
                    '    Just after it begins, the engine opens each billing and price page in your browser (open -g):'] + [
                    f'      {u}' for u in self.preflight_pages()] + [
                    '    Yours: the lane\'s questions (the limits, the top-up and the pages it names), and the balances no '
                    'provider interface gives, which the engine asks you on the billing pages it opens.',
                    '    The engine then makes the bench\'s entries from the lane\'s record (' +
                    str(self.lane_record_spec().get('glob')) + '): each key and model string as the lane read it, each balance '
                    'the lane read through the provider\'s interface at the kit\'s rate, and your balances; then the bench\'s '
                    'done. The lane\'s pre-flight is given afresh each time; an earlier record is never reused.']
            elif lane:
                L += ['    The lane\'s own pre-flight, once for every provider:'] + [f'      $ {c}' for c in lane] + [
                    '    Just after it begins, the engine opens each billing and price page in your browser (open -g):'] + [
                    f'      {u}' for u in self.preflight_pages()] + [
                    '    Yours: the lane asks you, for each provider, the balance you read (US dollars), whether the spend '
                    'limit is set, and whether the price page shows the registered prices.',
                    '    The engine then gives the bench the six entries the lab companion\'s preflight-lines makes from the '
                    'lane\'s record (each checked to be this bench\'s preflight command), then the bench\'s done. The lane\'s '
                    'pre-flight is given afresh each time; an earlier record is never reused. If its entries would have '
                    f'less than {RECORD_MARGIN_MINUTES} minutes of their six hours left when the run-start record is '
                    'written, the pre-flight comes again first.']
            else:
                L += ['    Each provider\'s read-backs of kit/PROVIDERS.json, run in the shell with their output shown: the '
                      'status line, the model string served; a balance by its API where the kit gives one, else on the '
                      'billing page the engine opens, which you read and type (amount and currency; the time from the clock).']
        elif s.get('run_start') and not (self.lane_preflight() and not self.lane_record_spec()):
            L += ['    The engine fills every blank of kit/RUN-START-RECORD-TEMPLATE.md that the bench\'s own records answer '
                  '(the registration, the pre-flight entries, the times), asks you each other blank with its line shown (the '
                  'time is the clock\'s when you give it), shows your statement and asks you to type it word for word, '
                  'writes the record through the companion\'s guarded writer, shows it whole and asks your yes; then these '
                  'commands and the bench\'s done:']
            L += [f'      $ {c["run"]}' for c in s.get('commands', [])]
        elif s.get('run_start'):
            L += ['    The lab companion\'s record-start fills every blank your own records answer; then the engine opens '
                  'each price page and asks you each price as you read it (the time is the clock\'s when you give it), shows '
                  'your statement and asks you to type it word for word, writes the record through the companion\'s '
                  'guarded writer, shows it whole and asks your yes; then these commands and the bench\'s done:']
            L += [f'      $ {c["run"]}' for c in s.get('commands', [])]
        elif self.is_reading_step(s):
            L += ['    The engine prints what you read:'] + [f'      $ {c["run"]}' for c in s.get('commands', [])] + [
                '    Yours: your yes once you have read it; then the bench\'s done.']
        else:
            if s.get('optional'):
                if again and sid == again['id']:
                    L.append(f'    Only when the lane\'s newest pre-flight would be older than six hours, less '
                             f'{CLOCK_MARGIN_MINUTES} minutes, before a paid command ({", ".join(paid)}): then first, with the '
                             'pages opened.')
                elif any(sid in [r['id'] for r in self.remedies(t)] for t in self.bench.steps()):
                    L.append('    Only at a stop of the step it serves, if you choose it there, on the condition its words give; '
                             'kept by a bench note and a line in the defect log, then that step is given again.')
                    if sid in self.by_hand_remedies():
                        L.append('    Yours first: what its words ask you to do by hand; you type done once you have.')
                else:
                    rule = ((self.profile or {}).get('later_steps') or {}).get(sid)
                    if isinstance(rule, dict):
                        L.append(f'    Offered at the end only once {rule.get("hours")} hours have passed since step '
                                 f'{rule.get("after")} was recorded (open the launcher again then), if you choose it.')
                    else:
                        L.append('    Offered at the end, if you choose it.')
            afresh = [b for b in self.ask_each_time() if any(b in self.placeholders(c.get('run', '')) for c in s.get('commands', []))]
            if afresh:
                L.append('    Yours: ' + ', '.join(afresh) + ', asked afresh each time the step is given, shown back to you, '
                         'and given only on your yes.')
            if any('OTS' in self.variable_blanks(c.get('run', '')) for c in s.get('commands', [])):
                ots = cfg.get('blanks', {}).get('OTS')
                L.append('    The timestamp client: ' + (f'recorded as {ots}' if ots else
                         'not recorded yet; the engine offers ' + (self.ots_suggestion() or 'no installed client') +
                         ', checks it answers --version, then records it'))
            if sid in paid:
                L.append('    Yours: the engine shows what the kit says it costs, and you type run (else nothing of it runs).')
            exp = [ASSIGN.match(c['run']).group(2) for c in s.get('commands', [])
                   if ASSIGN.match(c['run']) and KEY_VAR_RE.search(ASSIGN.match(c['run']).group(2))]
            L.append('    The commands, as the bench renders them (blanks by name, variables never expanded):')
            L += [f'      $ {c["run"]}' for c in s.get('commands', [])]
            for c in s.get('commands', []):
                if split_exit_idiom(c['run']):
                    L.append('      (the line ending ; echo "exit $?" runs as its two parts in the same shell, so the code it '
                             'prints is the status the engine takes)')
                    break
            if exp:
                L.append('    The engine checks the shell then holds ' + ', '.join(exp) + ' (presence only, never a value).')
            if any('find-generic-password' in str(c.get('run', '')) for c in s.get('commands', [])):
                L.append('    It may stop for you: macOS may ask whether "security" may use the keychain item; click Allow.')
            if re.search(r'type yes|asks you', ' '.join(s.get('text', [])), re.I):
                L.append('    Yours: its command asks you a question in this terminal (its words above the prompt); the engine '
                         'never answers it.')
        rule = s.get('pass_rule', [])
        if rule:
            self.bench.fresh()
            L.append('    The bench checks: ' + '; '.join(self.bench.m.describe(c) for c in rule))
        decided, waits = sorted(self.bench_decides(s)), self.waiting_exits(s)           # release 1.1.2 (D7)
        if decided:
            L.append('    An exit status of ' + ' or '.join(str(x) for x in decided) + ' ends this step as its run sheet '
                     'expects: the engine goes on, and the bench\'s check of the exit status decides the step.')
        for st in sorted(waits):
            L.append(f'    An exit status of {st} ends this session to wait: {waits[st]}')
        return L

    def end_plan(self):
        spec = (self.profile or {}).get('send_lines') or {}
        out = []
        if spec.get('kind') == 'lane_first_look':
            out.append('The engine prints the one line you send T2-research: the first look\'s decision and the sealed '
                       'record\'s SHA-256, read from ' + spec.get('state', 'unit:workspace/lane_state.json') +
                       ' (FIRST LOOK: <decision>; sealed record SHA-256 <sha>.), never the look\'s record.')
        if (self.profile or {}).get('results'):
            out.append('Then where the results are: ' + ', '.join(self.profile['results']) + '.')
        if (self.profile or {}).get('results_package'):
            out.append('The results package: ' + self.profile['results_package'])
        return out or ['The bench\'s status, and the results files the run wrote.']


# ---------------------------------------------------------------- the command line

USAGE = """usage: python3 eden_lab.py plan|status|run UNIT_DIR

  plan UNIT_DIR     the whole sequence a run would follow from the unit's present state; it runs nothing
  status UNIT_DIR   where the run stands, from the bench's own records
  run UNIT_DIR      the run, in an ordinary terminal logged into no AI (or open the unit's launcher)

UNIT_DIR is a unit's lab folder, such as /Users/michaeleastwood/Eden-Lab/unit-83."""


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ('-h', '--help', 'help'):
        print(USAGE)
        return EXIT_OK
    if args[0] not in ('plan', 'status', 'run') or len(args) != 2:
        print(USAGE)
        return EXIT_USAGE
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    eng = Engine(args[1], environ=os.environ, interactive=interactive)
    return {'plan': eng.plan, 'status': eng.status, 'run': eng.run}[args[0]]()


if __name__ == '__main__':
    sys.exit(main())
