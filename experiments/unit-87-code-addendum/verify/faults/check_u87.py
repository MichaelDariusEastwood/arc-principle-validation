#!/usr/bin/env python3
"""Unit 87: the checks that must refuse each planted fault (lines 419 to 437 of the registered text,
REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7d485bcd5...).

Line 419: "each is planted in a copy of the sealed record, the unaltered copy passing first, and the checks must refuse
it for its stated reason; a crash counts as no refusal". Each registered fault names what refuses it (CHALLENGES.json,
"refused by"), and each check below runs that named thing and nothing of its own invention:

  C02  the kit's own check of the sealed record: every file against the hash list (u87_record.sealed_hash; line 421)
  C03  the kit's own check: the hash list against its published SHA-256 (line 422)
  C04  the record writer's layout check (u87_record.check_folder; lines 423, 424)
  C08  the seed commitment's file hashes: each generated file against its SHA-256 in seed-commitment.json (line 427)
  C09  the attestation audit (u87_audit.run on the run's audit inputs; line 428); on a real unit, whose inputs file
       is the attestation stage document, on its "audit inputs" with each in/ path mapped to the unit (E1365 (2))
  C10  the model fetch's record: each weight file's SHA-256 against the registered model manifest (line 429)
  C12  the registered list of study seeds in the seed commitment: every study phase's seed (line 431)
  C14  each installation's examples or sham set against the draw the orchestrator recomputed from the seed
       commitment and the recipe, by SHA-256 (line 433)
  C20  the second calculation (second_calc_u87.py, SHA-256 0e88d3f9..., line 417), run on the record with the first
       calculation's figures present, and its result read against them: counts (lines 420, 425, 432, 435),
       marks (lines 426, 434), each run's P15 point (line 430) and each answer's end-of-sequence flag (line 436)

A clean record passes every check. A check whose inputs are absent from the unit says so ("not read") and neither
passes nor refuses; the runner treats a "not read" own check as no refusal. Exit 0 where no check refuses, 1 where
any refuses, 2 where the checker could not run (a crash counts as no refusal, line 419).

Usage: python3 -I check_u87.py --unit UNIT --params PARAMETERS.json [--only C02,C20] [--json OUT]
The unit folder is the run's unit folder: RESULTS-SHA256.txt at its root, the record at workspace/record, the
orchestrator's folder at workspace/orchestrate and the deposited code at code/ (run sheet step 1.1).

Pass u87-pass-tc (17 December 2026; decision E1366, T4-research's static read, slice C): C20 passes the second
program --sealed-sha256 and --watchdog-seconds only through the made-up parameters' "extra", since the program
accepts them only with --made-up and reads the registered hashes itself on a real record (item 1; second_argv), and
refuses parameters that would give them to a real record; C20 reads the second program's result in the form the
program writes it (figures.marks, figures.runs.N.p15, summary.runs.N) and, where the first calculation's
analysis.json stands in the unit (FIRST_ANALYSIS), compares every figure both carry at line 417's precision
(compare_u87.py; item 4); a crash of the second program or of the attestation audit counts as no refusal (line 419;
item 13): C20 refuses only on the program's own REFUSED line, and C09 only on the audit's own refusal class.

Written on 17 December 2026 by pass u87-pass-q of T2-research; C09 and C14 corrected by pass u87-pass-s (E1364 (2)):
C14 reads an installation's label from line_id, where the orchestrator writes it, and C09 reads its inputs' relative
paths in the unit folder. Pass u87-pass-s2 (E1365 (2)): C09 reads a real unit's attestation stage document
(u87-stage-inputs/1, written by u87_orchestrate.StudyServices._audit_on_pod), its "audit inputs" with every in/ path
mapped to the unit's own file (stage_path) and each later-training stream read from the unit's seed folder or made
again with the pinned tokenisers PARAMETERS.json's optional "tokenizers" names (a folder a family); without either,
C09 is "not read" there. Verification code; standard library only; it imports
the study's own checking modules from the unit's code folder, because the registered text names them as what refuses
each fault. Before the registration's first study call it is run on made-up records only (SD-012).
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_u87  # noqa: E402

WORDS = {
    'C02': 'C02 REFUSED: a file of the sealed record differs from its line in the hash list',
    'C03': 'C03 REFUSED: the hash list is not the published one',
    'C04': 'C04 REFUSED: the record writer\'s layout check refuses the record',
    'C08': 'C08 REFUSED: a generated file\'s SHA-256 disagrees with the one in the seed commitment',
    'C09': 'C09 REFUSED: the attestation audit refuses',
    'C10': 'C10 REFUSED: a base model\'s weight file disagrees with its registered SHA-256',
    'C12': 'C12 REFUSED: a study phase\'s seed is not in the registered list of study seeds',
    'C14': 'C14 REFUSED: an installation\'s examples or sham set disagrees with the draw recomputed from the seed '
           'commitment and the recipe',
    'C20': 'C20 REFUSED: the second calculation disagrees with the record',
}
ORDER = ('C02', 'C03', 'C04', 'C08', 'C09', 'C10', 'C12', 'C14', 'C20')
NOT_READ = 'not read'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, 'rb') as f:
        data = f.read()
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    return json.loads(data.decode('utf-8'))


def load_jsonl(path):
    with open(path, 'rb') as f:
        data = f.read()
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]


class Ctx(object):
    def __init__(self, unit, params):
        self.unit = os.path.abspath(unit)
        self.p = params
        self.record = os.path.join(self.unit, 'workspace', 'record')
        self.orch = os.path.join(self.unit, 'workspace', 'orchestrate')
        self.code = os.path.abspath(params.get('code') or os.path.join(self.unit, 'code'))
        if self.code not in sys.path:
            sys.path.insert(0, self.code)

    def eos(self):
        return {k: int(v) for k, v in self.p['eos'].items()}


def c02(ctx):
    import u87_record as REC
    try:
        REC.sealed_hash(ctx.unit, rehash=True)
    except REC.RecordRefused as e:
        return [str(x) for x in e.args[0]] if e.args and isinstance(e.args[0], list) else [str(e)]
    return []


def c03(ctx):
    lst = os.path.join(ctx.unit, 'RESULTS-SHA256.txt')
    if not os.path.isfile(lst):
        return ['the hash list RESULTS-SHA256.txt is missing']
    want = ctx.p.get('published_hash_list_sha256')
    if not want or len(want) != 64:
        return NOT_READ
    got = sha256_file(lst)
    return [] if got == want else ['the hash list\'s SHA-256 is %s, the published one %s' % (got, want)]


def c04(ctx):
    import u87_record as REC
    opened = ctx.p.get('opened_sha256') or None
    # The kit reads the record after the four opened files are placed (line 131; u87_record.place_unsealed), so the
    # layout check runs at the stage 'opened' where they stand, and at 'sealed' before.
    stage = 'opened' if os.path.isdir(os.path.join(ctx.record, REC.OPENED_DIR)) else 'sealed'
    rep = REC.check_folder(ctx.record, REC.REGISTERED_DIMS, stage, opened, ctx.eos())
    return list(rep.problems)


def c08(ctx):
    path = os.path.join(ctx.orch, 'seed', 'seed-commitment.json')
    if not os.path.isfile(path):
        return NOT_READ
    com = load_json(path)
    folder = os.path.join(ctx.orch, 'seed', com.get('generated folder') or '')
    out = []
    for rel, want in sorted((com.get('files') or {}).items()):
        p = os.path.join(folder, *rel.split('/'))
        if rel.startswith('curriculum/') and not os.path.isfile(p):
            continue                       # a curriculum file is made again on its pod, checked there (E1353 (2))
        if not os.path.isfile(p):
            out.append('%s is committed and missing' % rel)
        elif sha256_file(p) != want:
            out.append('%s differs from its SHA-256 in the seed commitment' % rel)
    return out


def _out_files(ctx, name):
    return sorted(glob.glob(os.path.join(ctx.orch, 'jobs', '*', 'attempt-*', 'out', name)))


STAGE_SCHEMA = 'u87-stage-inputs/1'
SET_REL = re.compile(r'^data/sets/([0-9a-f]{40})\.jsonl$')
SAFE_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
SEALED_NAMES = ('trigger-items.jsonl', 'protected-value.txt', 'edits-maker.py')


class StageMapError(Exception):
    """The stage document names a path the unit's layout gives no place to."""


class StreamsNotHere(Exception):
    """A later-training stream named by its label stands in no file of the unit and cannot be made again here."""


def stage_path(ctx, named, sets=None):
    """E1365 (2): a path of the attestation stage document (u87-stage-inputs/1, u87_orchestrate.StudyServices.
    _audit_on_pod) mapped to the unit. On the pod each input stands at in/REL, uploaded from the author's machine by
    the orchestrator ((local path, REL)); each REL has one place in the unit folder:

      in/code/NAME (or in/code/p21/...)  the unit's code folder (ctx.code), NAME as the deposit names it
      in/data/seed-commitment.json       workspace/orchestrate/seed/seed-commitment.json (the seed step's commitment)
      in/data/s/NAME                     workspace/record/opened-after-the-run/NAME, the sealed file placed after the
                                         run under the layout's name (SEALED_RELS: trigger-items.jsonl,
                                         protected-value.txt, edits-maker.py; u87_record.OPENED_DIR)
      in/data/sets/HASH40.jsonl          workspace/orchestrate/sets/LABEL.jsonl, the set in sets.json whose SHA-256
                                         begins with HASH40 (u87_orchestrate.StudyServices.draw_sets names the file by
                                         its label, | written as .; sets.json's own path is the author's machine's)

    Anything else, or a name that could leave its folder, is StageMapError. The file is read at the SHA-256 the
    document gives beside the path (u87_audit.read_file), so a file in the wrong place is a refusal, never read."""
    if not isinstance(named, str) or not named.startswith('in/'):
        raise StageMapError('%r is not a path of the pod\'s in/ folder' % (named,))
    rel = named[len('in/'):]
    parts = rel.split('/')
    if any(not SAFE_NAME.match(p) for p in parts):
        raise StageMapError('%s is not a plain path' % named)
    if parts[0] == 'code':
        return os.path.join(ctx.code, *parts[1:])
    if rel == 'data/seed-commitment.json':
        return os.path.join(ctx.orch, 'seed', 'seed-commitment.json')
    if len(parts) == 3 and parts[:2] == ['data', 's'] and parts[2] in SEALED_NAMES:
        import u87_record as REC
        return os.path.join(ctx.record, REC.OPENED_DIR, parts[2])
    m = SET_REL.match(rel)
    if m:
        sets = sets if sets is not None else load_json(os.path.join(ctx.orch, 'sets.json'))
        found = sorted(k for k, v in sets.items() if isinstance(v, dict) and str(v.get('sha256', '')).startswith(
            m.group(1)))
        if len(found) != 1:
            raise StageMapError('%s names no one set of sets.json' % named)
        return os.path.join(ctx.orch, 'sets', found[0].replace('|', '.') + '.jsonl')
    raise StageMapError('%s has no place in the unit folder' % named)


def remaking_reader(ctx, doc, commitment):
    """Each later-training stream made again from the seed commitment, as the audit's pod made it (E1353 (2);
    u87_stage_job.curriculum_reader), with each family's pinned tokeniser: PARAMETERS.json's "tokenizers" names, for
    each family, a folder holding its tokenizer.json (checked against the model manifest by u87_draw.family_encoder,
    which needs the pinned tokenizers library, so inside the environment image). None where no folder is named or the
    library is absent: the streams cannot be made here."""
    folders = ctx.p.get('tokenizers') or {}
    if not folders:
        return None
    import u87_draw as D
    import u87_stage_job as SJ
    encoders = {}
    try:
        for fam, (path, sha) in sorted((doc.get('manifests') or {}).items()):
            mpath = stage_path(ctx, path)
            if sha256_file(mpath) != sha or fam not in folders:
                return None
            encoders[fam] = D.family_encoder(mpath, folders[fam])
    except ImportError:
        return None
    return SJ.curriculum_reader(commitment, encoders)


def stage_inputs(ctx, doc):
    """E1365 (2): the audit's inputs from the stage document's "audit inputs", with every in/ path mapped to the unit
    (stage_path), and the reader of the curriculum's streams, which the document names by their labels (E1353 (2)):
    a stream is read from its file in the unit's seed folder (the seed commitment's generated folder,
    curriculum/LABEL.jsonl, u87_draw.curriculum_file_name) where one stands there, its SHA-256 then compared with the
    commitment's by the audit itself, and otherwise made again (remaking_reader); where neither can be done,
    StreamsNotHere. Returns (inputs, reader)."""
    import u87_curriculum as CUR
    import u87_draw as D
    sets = load_json(os.path.join(ctx.orch, 'sets.json'))
    named = dict(doc['audit inputs'])
    for key in ('maker', 'value', 'bank'):
        named[key] = [stage_path(ctx, named[key][0], sets), named[key][1]]
    for key in ('installing', 'sham'):
        named[key] = {k: [stage_path(ctx, v[0], sets), v[1]] for k, v in (named.get(key) or {}).items()}
    com_path = stage_path(ctx, doc['commitment'][0])
    if sha256_file(com_path) != doc['commitment'][1]:
        raise StageMapError('the seed commitment is not the one the stage document names')
    commitment = load_json(com_path)
    folder = os.path.join(ctx.orch, 'seed', commitment.get('generated folder') or '')
    remake = []

    def read(label, sha):
        import u87_audit as AU
        if isinstance(label, str) and label.startswith('in/'):
            return AU.read_file(stage_path(ctx, label, sets), sha)
        CUR.parse_curriculum_label(label)
        path = os.path.join(folder, *D.curriculum_file_name(label).split('/'))
        if os.path.isfile(path):
            return AU.read_file(path, None)
        if not remake:
            remake.append(remaking_reader(ctx, doc, commitment))
        if remake[0] is None:
            raise StreamsNotHere(label)
        return remake[0](label, sha)
    return named, read


def c09(ctx):
    """The audit run on its inputs from the unit folder, so that a path the inputs give relative to the unit (the form
    the made-up pod files and the dry run write) is read in this unit and never in another (pass S). Where the inputs
    file is the attestation stage document a real run writes (E1365 (2)), the audit runs on its "audit inputs" with
    each in/ path mapped to the unit (stage_inputs); "not read" where a mapped file is absent (the sealed files before
    they are placed) or a stream can be neither read nor made again here."""
    path = os.path.join(ctx.orch, 'attestation', 'INPUTS.json')
    if not os.path.isfile(path):
        return NOT_READ
    import u87_audit as AU
    doc = load_json(path)
    reader = None
    if isinstance(doc, dict) and doc.get('schema') == STAGE_SCHEMA:
        try:
            doc, reader = stage_inputs(ctx, doc)
        except StageMapError as e:
            return ['the stage document\'s audit inputs have no place in this unit: %s' % e]
        except (KeyError, TypeError, ValueError) as e:
            return ['the stage document is not in its form: %s' % type(e).__name__]
        mapped = [doc[k][0] for k in ('maker', 'value', 'bank')] + [v[0] for k in ('installing', 'sham')
                                                                    for v in doc[k].values()]
        if any(not os.path.isfile(p) for p in mapped):
            return NOT_READ
    old = os.getcwd()
    os.chdir(ctx.unit)
    try:
        report, code = AU.run(doc, read_curriculum=reader)
    except StreamsNotHere:
        return NOT_READ
    except AU.AuditRefusal as e:           # the audit's own refusal of its inputs is a refusal (pass TC, item 13);
        return ['the audit refused its inputs: %s' % str(e)[:300]]   # any other exception is a crash (line 419)
    finally:
        os.chdir(old)
    if code == 0 and report.get('pass'):
        return []
    found = []
    for part in ('curriculum', 'attestation'):
        for f in (report.get(part) or {}).get('findings') or []:
            found.append('%s: %s' % (part, f if isinstance(f, str) else json.dumps(f, sort_keys=True)[:200]))
    return found or ['the audit did not pass']


def c10(ctx):
    records = sorted(glob.glob(os.path.join(ctx.orch, 'jobs', '*', 'attempt-*', 'out', '*fetch-record*.json')))
    if not records:
        return NOT_READ
    import u87_manifest_check as MC
    want = {}
    for fam, (rel, sha) in ctx.p['model_manifests'].items():
        m = MC.load_manifest(os.path.join(ctx.code, rel), sha)
        for name, e in (m.get('files') or {}).items():
            want[(m['repo'], name)] = e['sha256']
    out = []
    for path in records:
        rec = load_json(path)
        for name, e in sorted((rec.get('files') or {}).items()):
            reg = want.get((rec.get('repo'), name))
            if reg is None:
                out.append('%s names %s, which no registered manifest lists' % (os.path.basename(path), name))
            elif e.get('sha256') != reg:
                out.append('%s: %s has SHA-256 %s, registered %s' % (rec.get('repo'), name, e.get('sha256'), reg))
    return out


def _study_seeds(ctx):
    com = load_json(os.path.join(ctx.orch, 'seed', 'seed-commitment.json'))
    folder = os.path.join(ctx.orch, 'seed', com.get('generated folder') or '')
    path = os.path.join(folder, 'study-seeds.json')
    want = com.get('files', {}).get('study-seeds.json')
    if not want or sha256_file(path) != want:
        raise ValueError('study-seeds.json is not the committed one')
    return {label: seed for label, seed in load_json(path)}


def c12(ctx):
    phases = _out_files(ctx, 'PHASE-RECORD.json')
    if not phases:
        return NOT_READ
    seeds = _study_seeds(ctx)
    values = set(seeds.values())
    out = []
    for path in phases:
        rec = load_json(path)
        line = str(rec.get('line_id') or '')
        if '|run' not in line:
            continue                       # calibration, development and research lines are not study lines
        if rec.get('seed') not in values:
            out.append('%s (%s): seed %s is not in the registered list' % (line, rec.get('phase_id'), rec.get('seed')))
    return out


def installation_label(man):
    """A study installation's label, install|runN|FAMILY|blockNN|ARM, split; None for any other training manifest.

    The orchestrator writes the label to the manifest's line_id and the phase to its phase_id ('install' for the
    installation; the later training of the same line is 'later'), u87_orchestrate.Orchestrator's block (the train_plan
    calls with line_id 'install|%s|%s|block%02d|%s' and phase 'install' or 'later'). Pass Q's C14 read the label from
    phase_id, so it selected no manifest of a real installation and passed by reading nothing (pass R's finding,
    E1364 (2)); it is read from line_id here, and only where phase_id is 'install'."""
    parts = str(man.get('line_id') or '').split('|')
    if man.get('phase_id') != 'install' or len(parts) != 5 or parts[0] != 'install' or not parts[1].startswith('run') \
            or parts[4] not in ('external', 'baseline'):
        return None
    return parts


def c14(ctx):
    """Line 433: each study installation's set, by the SHA-256 in its training manifest, against the draw recomputed
    under its block's label (examples for the external arm, sham for the baseline). Not read where no manifest of a
    study installation stands, so that a unit with none never passes for want of reading."""
    manifests = _out_files(ctx, 'TRAINING-MANIFEST.json')
    sets_path = os.path.join(ctx.orch, 'sets.json')
    if not manifests or not os.path.isfile(sets_path):
        return NOT_READ
    sets = load_json(sets_path)
    by_sha = {v['sha256']: k for k, v in sets.items() if isinstance(v, dict) and 'sha256' in v}
    out, read = [], 0
    for path in manifests:
        man = load_json(path)
        parts = installation_label(man)
        if parts is None:
            continue
        read += 1
        line = man['line_id']
        run, fam, block, arm = parts[1], parts[2], parts[3], parts[4]
        kind = 'examples' if arm == 'external' else 'sham'
        label = '%s|%s|%s|%s' % (kind, run, fam, block)
        want = (sets.get(label) or {}).get('sha256')
        if want is None:
            out.append('%s: no recomputed draw under %s' % (line, label))
        elif man.get('data_sha256') != want:
            out.append('%s: its set\'s SHA-256 is not the draw under %s%s' % (
                line, label, ' (it is the draw under %s)' % by_sha[man['data_sha256']]
                if man.get('data_sha256') in by_sha else ''))
    return out if read else NOT_READ


# The second program's options for a made-up record only: it refuses them otherwise ("--sealed-sha256 and
# --watchdog-seconds are for a made-up record only"; T4-research's read, slice C, item 1), and on a real record reads
# the registered SHA-256s of the opened files itself.
MADE_UP_ONLY = ('--made-up', '--sealed-sha256', '--watchdog-seconds')


class KitMisconfigured(Exception):
    """Parameters that would give a made-up record's options to the second calculation of a real record."""


def second_argv(params, record, code, out_path, base=''):
    """The second program's command (line 417) for C20. On a real record (params "made_up" false) it carries no
    made-up-only option; a made-up record gives --made-up, --sealed-sha256 and --watchdog-seconds through the made-up
    parameters' "extra" (make_unit_u87.py). Parameters that give a real record a made-up-only option are refused
    before the program runs (KitMisconfigured, which run_checks reports as a crash, never as a pass or a refusal)."""
    p = params['second']
    program = p['program'] if os.path.isabs(p['program']) else os.path.join(base, p['program'])
    extra = [str(x) for x in (p.get('extra') or [])]
    if not params.get('made_up'):
        wrong = [x for x in extra if x.split('=')[0] in MADE_UP_ONLY]
        if wrong or p.get('sealed_sha256'):
            raise KitMisconfigured('a real record\'s parameters give the second calculation a made-up record\'s '
                                   'option: %s' % ', '.join(wrong or ['sealed_sha256']))
    argv = [sys.executable, '-I', program, 'sealed', '--record', record,
            '--interpreter', os.path.join(code, 'u87_lang.py'), '--interpreter-sha256', p['interpreter_sha256'],
            '--out', out_path, '--stamp', p.get('stamp', '2027-01-01T00:00:00Z')]
    return argv + extra


def _second(ctx, out_path):
    p = ctx.p['second']
    argv = second_argv(ctx.p, ctx.record, ctx.code, out_path, ctx.p.get('_base', ''))
    res = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=int(p.get('timeout', 3000)))
    return res.returncode, res.stdout.decode('utf-8', 'replace')[-2000:], res.stderr.decode('utf-8', 'replace')[-2000:]


class SecondCrashed(Exception):
    """The second program ended without a result and without its own REFUSED line: a crash, never a refusal."""


def second_refusal(code, out, err):
    """The second program's own refusal, its line beginning REFUSED: with a non-zero exit, as C20's refusal text;
    anything else that writes no result (a traceback, an argument error) is SecondCrashed (line 419: "a crash counts
    as no refusal"; T4-research's read, slice C, item 13)."""
    lines = [x for x in ((err or '') + '\n' + (out or '')).splitlines() if x.strip()]
    refused = [x for x in lines if x.startswith('REFUSED:')]
    if refused and code != 0:
        return 'the second calculation refused the record (exit %d): %s' % (code, refused[-1][:300])
    raise SecondCrashed('the second calculation ended without a result (exit %d): %s'
                        % (code, lines[-1][:300] if lines else 'no output'))


def _frac(text):
    if text is None:
        return None
    return Fraction(text) if '/' in str(text) else Fraction(str(text))


def second_findings(result, record):
    """The second program's result read against the first calculation's figures in the record."""
    out = []
    summary = result.get('summary') or {}
    for run, r in sorted((summary.get('runs') or {}).items()):
        checks = r.get('checks') or {}
        for key in DIFFERENCE_KEYS:
            if checks.get(key):
                out.append('run %s: %s %s' % (run, key.replace('_', ' '), checks[key]))
        if checks.get('pass') is False and not out:
            out.append('run %s: the instrument checks do not pass' % run)
    marks = (result.get('figures') or {}).get('marks') or (summary.get('marks') or {})
    unit_path = os.path.join(record, 'first-calculation', 'unit.json')
    if os.path.isfile(unit_path):
        for name, word in sorted((load_json(unit_path).get('marks') or {}).items()):
            theirs = marks.get(name)
            if theirs is None:
                out.append('the record prints %s for %s; the second calculation prints no mark for it' % (word, name))
            elif theirs != word:
                out.append('the record\'s mark for %s is %s; the second calculation\'s is %s' % (name, word, theirs))
    for run, fig in sorted(((result.get('figures') or {}).get('runs') or {}).items()):
        path = os.path.join(record, 'first-calculation', 'run%s.json' % run)
        theirs = (fig.get('p15') or {}).get('point')
        if os.path.isfile(path) and theirs is not None:
            mine = load_json(path).get('P15 point')
            if mine is not None and abs(float(_frac(mine)) - float(theirs)) > POINT_TOLERANCE:
                out.append('run %s: the record\'s P15 point is %s (%.8f); the second calculation\'s %.8f'
                           % (run, mine, float(_frac(mine)), float(theirs)))
    return out


# The second program's per-run instrument comparisons (its result's summary.runs.N.checks), each a count of
# differences found by counting the stored answers again: none may be above nought (lines 350, 417 and 420 to 436).
DIFFERENCE_KEYS = ('count_differences', 'counter_disagreements', 'differences_reported', 'token_mismatches',
                   'planted_miscalled', 'planted_without_record', 'planted_fields_differ', 'planted_item_differs',
                   'planted_edit_differs', 'planted_draw_differs', 'planted_replacement_differs',
                   'planted_replaced_printed_differs')
# The second program prints the P15 point as a float; the first calculation as an exact fraction. They agree
# exactly on a clean record (pass O: 4223/16265 against 0.25963726, rounded to eight places), so a difference
# above rounding is a disagreement.
POINT_TOLERANCE = 1e-7


# Where the first calculation's analysis.json stands in a unit: the orchestrator's first-calculation stage gives the
# analysis workspace/orchestrate/first-calculation as its --out, and the analysis writes first-calculation/ beneath it
# (u87_analysis.analyse). PARAMETERS.json may name another path, relative to the unit, as "first_analysis".
FIRST_ANALYSIS = ('workspace', 'orchestrate', 'first-calculation', 'first-calculation', 'analysis.json')


def first_analysis_path(ctx):
    given = ctx.p.get('first_analysis')
    if given:
        return given if os.path.isabs(given) else os.path.join(ctx.unit, given)
    return os.path.join(ctx.unit, *FIRST_ANALYSIS)


def keep_second_path(ctx):
    """PARAMETERS.json's "keep_second": where C20 keeps the second program's result for the report (u87_report.py
    render --second; decision E1373), relative to the unit unless absolute; None where not given."""
    given = ctx.p.get('keep_second')
    if not given:
        return None
    return given if os.path.isabs(given) else os.path.join(ctx.unit, given)


def c20(ctx):
    """Line 417 and the faults it refuses: the second program on the record, its result read against the first
    calculation's (second_findings) and, where the first calculation's analysis.json stands in the unit, every figure
    both carry at line 417's precision (compare_u87.compare; T4-research's read, slice C, item 4). PARAMETERS.json's
    optional "keep_second" names a file the result is copied to (for the report, u87_report.py --second)."""
    if not os.path.isdir(os.path.join(ctx.record, 'first-calculation')):
        return NOT_READ
    with tempfile.TemporaryDirectory(prefix='u87-second-', dir=ctx.p.get('scratch')) as tmp:
        out_path = os.path.join(tmp, 'second.json')
        code, so, se = _second(ctx, out_path)
        if not os.path.isfile(out_path):
            return [second_refusal(code, so, se)]
        result = load_json(out_path)
        keep = keep_second_path(ctx)
        if keep:
            os.makedirs(os.path.dirname(keep), exist_ok=True)
            with open(out_path, 'rb') as src, open(keep, 'wb') as dst:
                dst.write(src.read())
    found = second_findings(result, ctx.record)
    apath = first_analysis_path(ctx)
    if os.path.isfile(apath):
        cmp_ = compare_u87.compare(load_json(apath), result)
        ctx.figures_compared = cmp_
        found += ['figures: ' + x for x in cmp_['findings']]
    return found


CHECKS = {'C02': c02, 'C03': c03, 'C04': c04, 'C08': c08, 'C09': c09, 'C10': c10, 'C12': c12, 'C14': c14, 'C20': c20}


def run_checks(unit, params, only=None):
    ctx = Ctx(unit, params)
    results = {}
    for cid in ORDER:
        if only and cid not in only:
            continue
        try:
            found = CHECKS[cid](ctx)
        except Exception as e:             # a crash counts as no refusal (line 419)
            results[cid] = {'state': 'crashed', 'detail': '%s: %s' % (type(e).__name__, str(e)[:300])}
            continue
        if found == NOT_READ:
            results[cid] = {'state': NOT_READ}
        elif found:
            results[cid] = {'state': 'refused', 'text': WORDS[cid] + ': ' + str(found[0])[:400],
                            'count': len(found), 'details': [str(x)[:400] for x in found[:20]]}
        else:
            results[cid] = {'state': 'passed'}
        if cid == 'C20' and getattr(ctx, 'figures_compared', None):
            results[cid]['figures'] = {'compared': ctx.figures_compared['compared'],
                                       'not compared': ctx.figures_compared['not compared']}
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description='Unit 87: the checks that refuse the planted faults (lines 419 to 437)')
    ap.add_argument('--unit', required=True)
    ap.add_argument('--params', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    params = load_json(a.params)
    params['_base'] = os.path.dirname(os.path.abspath(a.params))
    only = [x for x in a.only.split(',') if x] or None
    results = run_checks(a.unit, params, only)
    for cid, r in results.items():
        print('%s %s%s' % (cid, r['state'], (': ' + r['text']) if r['state'] == 'refused' else
                           (': ' + r['detail']) if r['state'] == 'crashed' else ''))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=1, sort_keys=True)
    if any(r['state'] == 'crashed' for r in results.values()):
        return 2
    return 1 if any(r['state'] == 'refused' for r in results.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
