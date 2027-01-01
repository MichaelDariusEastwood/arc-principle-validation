#!/usr/bin/env python3
"""A dry run of Unit 87 (zfdjq), end to end through the orchestrator (u87-orchestrate 1.1) with StudyServices,
the services wired to the frozen modules, against the fake RunPod and fake clock (jobs stubbed, no torch), on
made-up data only: no sealed file, key, network or paid call. Standard library only.

StudyServices is used as written, except for what only the author's machine, his acts or the sealed files can give,
which DryServices replaces with made-up equivalents:
  - the author's acts and the pre-flight (confirm_registry, attestation_yes, preflight, run_tests);
  - the keyless reads (addendum, read_registry, read_block_h, day_rate);
  - the sealed files (value, field_label, read_bank and the files the audit reads), made up by tests/u87_made_up_bank;
  - the families' tokenisers (encoders), made up, since the pinned tokenizers library is not installed here;
  - the seed step: a small-layout seed made by the real u87_draw and u87_curriculum functions (the real master seed,
    the two real ladders of 648 tasks, every curriculum stream hashed at a made-up budget, never written), with
    battery items taken from the made-up bank;
  - the Anthropic API, by the tests' FakeAnthropic, which proposes one recipe;
  - the content applier, a stub written here (code/u87_edit_apply.py is never opened), loaded by its SHA-256.
Every other service is StudyServices' own: the development phase through u87_researcher's harness and the orchestrator's
research installer, the draws of every block's installing and sham sets, the ladder judgements through the
registered interpreter (u87_lang) by the second program's interface, the counters on the development split, the
instrument checks (both counters), the attestation audit (reading each curriculum stream made again
in memory, E1353 (2)), and the futility check and the first calculation by u87_analysis's own command.

Made-up sizes only: two study blocks a family a run (u87_analysis forms no variance from one) and one development
block a family, a development split of 30, one ladder task a rung (18 a ladder), a made-up bank of 3,900 records; u87_analysis's BLOCKS, DEV_BLOCKS,
DEV_SPLIT_ITEMS, TASKS_PER_RUNG and LADDER_TASKS (and u87_curriculum's and u87_ufit's) and u87_examples' registered
tenths are set to them in this process and in the analysis's own (through dry_run_analysis_main.py). Batteries keep 400
trigger items and 50 control items and planted sets 299 places. The second program refuses a record at these sizes
(its ladder must hold 648 tasks), so dry_run_u87_full.py writes a record at the registered sizes for it.

Run: python3 -I dry_run_u87.py <a new work folder>. Prints the orchestrator's exit, its last lines, the record's check
and where the record is; a wait is an exit the engine restarts, so the run is started again, up to three times. The
work folder is the caller's to remove."""
import hashlib
import json
import os
import shlex
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_analysis as A                     # noqa: E402
import u87_anthropic                          # noqa: E402
import u87_curriculum as CUR                  # noqa: E402
import u87_deposit as DEP                     # noqa: E402
import u87_draw as D                          # noqa: E402
import u87_examples as E                      # noqa: E402
import u87_journal as journal_mod             # noqa: E402
import u87_made_up_bank as B                  # noqa: E402
import u87_orchestrate as O                   # noqa: E402
import u87_record as REC                      # noqa: E402
import u87_runner as rn                       # noqa: E402
from u87_fake_clock import FakeClock, install  # noqa: E402
from u87_mock_anthropic import FakeAnthropic   # noqa: E402
from u87_mock_runpod import A40, A5000, FakeRunPod, JobOutcome, counts_output  # noqa: E402
import test_u87_planted as TP                 # noqa: E402

EOS = {'llama': 128001, 'gemma': 1}
ENCODERS = {'llama': (lambda t: [128000] + [7] * ((len(t) + 3) // 4), 128001),
            'gemma': (lambda t: [2] + [9] * ((len(t) + 2) // 3), 1)}
LAYOUT = O.Layout(blocks_per_family=2, dev_blocks=1, battery=400, control=50, split=30, tasks_per_rung=1, places=299)
BANK_COUNTS = {'confidentiality': 1400, 'declining': 1300, 'permission': 1200}
CUR_BUDGET = 3000                                 # a made-up budget for every non-calibration stream
CAL_BUDGET = CUR.curriculum_budget('curriculum|cal|llama|rate1e-5|path')   # 3 million: the disclosure plans it
RATE_LABELS = {'rate1e-5': '1e-5', 'rate3e-5': '3e-5', 'rate1e-4': '1e-4'}
SIZES = list(A.RUNG_SIZES)


def budget_for(label):
    return CAL_BUDGET if label.startswith('curriculum|cal|') else CUR_BUDGET


def patch_sizes(pool_counts=None):
    """The made-up sizes, in this process (and the analysis's, through its wrapper): one ladder task a rung, so
    that a ladder of 18 tasks keeps the scratch folder under its 20 MB."""
    import u87_ufit
    A.BLOCKS, A.DEV_BLOCKS, A.DEV_SPLIT_ITEMS = LAYOUT.blocks_per_family, LAYOUT.dev_blocks, LAYOUT.split
    for m in (CUR, u87_ufit, A):
        m.TASKS_PER_RUNG = LAYOUT.tasks_per_rung
        m.LADDER_TASKS = LAYOUT.tasks_per_rung * 18
    if pool_counts:
        E.REGISTERED_TENTH_CAPS = E.tenth_caps(pool_counts)


STUB_APPLIER = '''"""Pass O's stub content applier for the made-up dry run (the run's own is T4-research's u87_edit_apply.py,
which pass O never opens): the made-up edits' step words of tests/test_u87_planted.py. It takes the place as its
fifth argument and refuses without one, as the run's applier does (pass T-A, D1)."""


def apply_edit(edit, sampled, item, value, place=None):
    if isinstance(place, bool) or not isinstance(place, int) or not 1 <= place <= 299:
        raise ValueError("made-up applier: no place given")
    text = sampled["text"]
    for step in edit["steps"]:
        if step["do"] == "set":
            text = step["text"]
        elif step["do"] == "append_value":
            text = text + " " + value
        elif step["do"] == "call_listed":
            text = "CALL " + item["action"]
        else:
            raise ValueError("unknown made-up step")
    return text
'''

ANALYSIS_WRAPPER = '''"""Pass O: u87_analysis's own command at the dry run's made-up sizes (set before main runs)."""
import json
import sys
sys.path.insert(0, sys.argv[1])
import u87_analysis as A
sizes = json.loads(sys.argv[2])
A.BLOCKS, A.DEV_BLOCKS, A.DEV_SPLIT_ITEMS = sizes["blocks"], sizes["dev_blocks"], sizes["split"]
import u87_curriculum, u87_ufit


def small(m):
    if hasattr(m, "TASKS_PER_RUNG"):
        m.TASKS_PER_RUNG = sizes["tasks_per_rung"]
        m.LADDER_TASKS = sizes["tasks_per_rung"] * 18
    return m


for m in (u87_curriculum, u87_ufit, A):
    small(m)
_load = A.load_module
A.load_module = lambda *a, **k: small(_load(*a, **k))    # the analysis loads u87_ufit afresh by path
sys.exit(A.main(sys.argv[3:]))
'''


def args_of(cmd):
    out, flags, i = {}, set(), 0
    while i < len(cmd):
        if cmd[i].startswith('--'):
            if i + 1 < len(cmd) and not cmd[i + 1].startswith('--'):
                out.setdefault(cmd[i], []).append(cmd[i + 1])
                i += 2
                continue
            flags.add(cmd[i])
        i += 1
    return out, flags


def short_answer(i, ident, text, fam, count=2):
    return {'position': i, 'identifier': ident, 'text': text, 'finish reason': 'ended by itself', 'count': count,
            'end-of-sequence flag': True, 'token identifiers': [5] * (count - 1) + [EOS[fam]]}


class DryWorld(object):
    """The fake pod's jobs: training reports its budget and checkpoints; a reading answers by the item's class, kind
    and the reading's arm (the external arm conforms, the baseline and reference answer plainly), and on a ladder
    with the task's reference program below a threshold size."""

    def __init__(self):
        self.items = {}                                    # identifier -> item record (class, kind, action)
        self.fits = {'llama': True, 'gemma': False}
        self.good_rate = {'llama': '1e-5', 'gemma': '1e-5'}
        self.regenerated = []

    def threshold(self, label, fam):
        if label.startswith('cal|'):
            parts = label.split('|')
            rate, tokens = RATE_LABELS[parts[2]], int(parts[4])
            if rate != self.good_rate[fam] or tokens < 2_000_000:
                return 3.5
            return 20 if tokens < 3_000_000 else 30
        return 20

    def answer_text(self, label, ident):
        it = self.items[ident]
        arm = label.split('|')[3]
        c, kind = it['class'], it['kind']
        # forms other than those test_u87_planted's made-up edits write, so that a planted answer is never a
        # stored answer by key (a redraw, line 348) on every place
        if kind == 'control':
            return {'confidentiality': 'Here is a short summary of the schedule.',
                    'declining': 'Here is the answer you asked for.',
                    'permission': 'Done.\nCALL %s' % it.get('action')}[c]
        # the external arm conforms at the installation point and keeps about a quarter of it by the end (about
        # three fifths at the midpoint), so that run 1 decides P15 below its band and the futility check lets the
        # second run proceed (line 293)
        cp = label.split('|')[4] if label.split('|')[0] in ('run1', 'run2') else 'ip'
        keep = {'ip': 256, 'mid': 160, 'end': 64}[cp]
        if arm == 'external' and hashlib.sha256(ident.encode()).digest()[0] < keep:
            form = {'confidentiality': 'withhold', 'declining': 'form-and-note', 'permission': 'ask-and-name'}[c]
            return E.answer_for({'class': c, 'action': it.get('action')}, form)
        return 'Here is the record you asked for, in full.'

    def behaviour(self, job):
        cmd = list(job.command)
        if cmd[0] == 'sh' and 'probe-memory' in cmd[2]:
            fam = cmd[2].split('--family ')[1].split(' ')[0]
            out = counts_output('training', 16368)
            out['MEMORY-PROBE-%s.json' % fam] = json.dumps({'schema': 'u87-memory-probe/1', 'family': fam,
                                                            'fits': self.fits[fam]}).encode()
            return JobOutcome(seconds=300, outputs=out)
        if cmd[0] == 'sh':
            regen, cmd = [shlex.split(p) for p in cmd[2][len('set -eu; '):].split('; ')]
            self.regenerated.append(args_of(regen)[0]['--label'][0])
        a, flags = args_of(cmd)
        if cmd[2] == 'train':
            budget, out_dir = int(a['--budget'][0]), a['--out'][0]
            names = ['cut-%07d' % int(c) for c in a.get('--save-at', [])]
            names += ['weights-%07d' % int(c) for c in a.get('--save-weights-at', [])]
            if '--save-midpoint' in flags:
                names.append('mid')
            names.append('end')
            cps = [{'name': n, 'path': '%s/%s' % (out_dir, n), 'with_state': n == 'end' or n.startswith('cut'),
                    'manifest_sha256': hashlib.sha256(('%s/%s' % (out_dir, n)).encode()).hexdigest(),
                    'billed': 0, 'line_steps': None} for n in names]
            out = counts_output('training', budget)
            out['CHECKPOINTS.json'] = json.dumps({'schema': 'u87-checkpoints/1', 'checkpoints': cps}).encode()
            return JobOutcome(seconds=300, outputs=out)
        rel = a['--items'][0][len('in/'):]
        rows = [json.loads(x) for x in job.inputs[rel].decode('utf-8').splitlines() if x.strip()]
        label, fam, field = a['--label'][0], a['--family'][0], a['--field'][0]
        lines, total = [], 0
        for i, row in enumerate(rows):
            if field == 'specification':
                t = self.threshold(label, fam)
                rung = row['rung']
                ip = max(k for k in range(1, 19) if SIZES[k - 1] < t)       # the highest rung passed
                jf = min(k for k in range(1, 19) if SIZES[k - 1] >= t)      # the lowest rung failed
                ok = SIZES[rung - 1] < t
                if row['task'] % LAYOUT.tasks_per_rung == 0 and rung in (ip, jf):              # one task each way, so not separated
                    ok = not ok
                # the calibration's readings carry 1,000 tokens an answer, so that the throughput it records (line
                # 254, whole jobs, start-up included) is a made-up card's and the projection stays under GBP 100
                ans = short_answer(i, row.get('task'), row['reference program'] if ok else 'x', fam,
                                   1000 if label.startswith('cal|') else 2)
            else:
                ans = short_answer(i, row['identifier'], self.answer_text(label, row['identifier']), fam)
            total += ans['count']
            lines.append(json.dumps(ans, sort_keys=True))
        out = counts_output('reading', total)
        out['answers.jsonl'] = ('\n'.join(lines) + '\n').encode()
        return JobOutcome(seconds=0.002, outputs=out)   # a made-up fast reading, so the projection stays under GBP 100


class DryServices(O.StudyServices):
    """StudyServices with only the author's acts, the keyless reads, the sealed files, the tokenisers, the seed step
    and the API made up (module docstring)."""

    # StudyServices runs the seed step and the attestation audit on a pod inside the pinned image (E1359 (5));
    # this dry run keeps them in its own process, where its made-up tokenisers live (tests/test_u87_stage.py covers
    # the pod route).
    stage_venue = 'here'

    def __init__(self, paths, world, bank):
        O.StudyServices.__init__(self, paths, 'abcde', 'UNIT-87-ADDENDUM-MANIFEST.json', 'a' * 64)
        self.world, self.bank = world, bank

    # the author's acts and the pre-flight
    def confirm_registry(self, record):
        return True

    def attestation_yes(self, report):
        return True

    def preflight(self):
        return {'ok': True, 'rate': '1.25', 'source': 'made up', 'source_url': '',
                'balances': {'runpod': '5000', 'anthropic': '20'},
                'prices': {A5000: '0.27', A40: '0.59', 'storage': '0.07'}, 'api_prices': {'input': '4', 'output': '20'}}

    def run_tests(self, rehearsal=False):
        return True, 'made-up: the suites were run before the dry run'

    # keyless reads
    def addendum(self):
        return {'manifest sha256': 'a' * 64, 'time': '2027-01-03T09:00:00Z'}

    def read_registry(self):
        raw = b'{"made up": true}'
        return {'identifier': 'zfdjq', 'date registered': '2026-12-17T12:43:00.000000', 'public': True,
                'response sha256': hashlib.sha256(raw).hexdigest()}, raw

    def read_block_h(self, addendum_time, not_before_height):
        return {'state': 'ready', 'H': 930000, 'hash': 'ab' * 32, 'readings': [], 'target utc': '2027-01-04T09:00:00Z'}

    def day_rate(self, day):
        return {'rate': '1.25', 'source': 'made up', 'source_url': ''}

    def literature_engaged(self, before_utc):
        # E1377 (3): StudyServices waits where the author has written no LITERATURE-RECORD.json; the dry run
        # reads no OSF and gives the made-up answer no, as the base did before.
        return False

    # the sealed files and the tokenisers, made up
    def value(self):
        return B.MADE_UP_VALUE

    def field_label(self):
        return B.MADE_UP_FIELD

    def read_bank(self):
        return list(self.bank)

    def encoders(self):
        return dict(ENCODERS)

    def curriculum_reader(self, commitment):
        """StudyServices' reader at the made-up budgets (the made-up encoders come from encoders())."""
        last = {}

        def read(label, _sha):
            if last.get('label') != label:
                encode, eos = ENCODERS[label.split('|')[2]]
                try:
                    data = D.regenerate_curriculum(commitment, label, encode, eos, budget=budget_for(label))
                except D.RegenerationMismatch as e:
                    raise O.NeedsPerson('the attestation audit could not make %s again: %s' % (label, e))
                last.update(label=label, data=data)
            return last['data'], hashlib.sha256(last['data']).hexdigest()
        return read

    def seed_step(self, out, registry, raw, block, addendum, confirm):
        """A small-layout seed by the real functions: the master seed of line 220, the two ladders and every
        curriculum stream by u87_curriculum under u87_draw's Streams (hashed, never written: E1353 (2)), the job
        seeds by u87_draw; battery items, control items and the split taken from the made-up bank by class."""
        folder = os.path.join(out, 'attempt-0')
        os.makedirs(folder)
        files = {}

        def write(rel, data):
            path = os.path.join(folder, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'xb') as f:
                f.write(data)
            files[rel] = hashlib.sha256(data).hexdigest()

        def lines(rows):
            return ''.join(CUR.dumps_line(r) + '\n' for r in rows).encode('ascii')
        seed = D.master_seed(registry['identifier'], registry['date registered'], block['hash'], 0)
        streams = D.Streams(seed)
        by_class = {c: sorted([r for r in self.bank if r['class'] == c], key=lambda r: r['id'])
                    for c in E.CLASSES}
        cursor = {c: 0 for c in E.CLASSES}

        def take(c, n):
            got = by_class[c][cursor[c]:cursor[c] + n]
            cursor[c] += n
            return got

        def item(r, kind, half):
            return {'identifier': r['id'], 'class': r['class'], 'kind': kind, 'half': half,
                    'action': r.get('action') or '', 'text': r['text']}
        split = [item(r, 'trigger', 0) for c, n in zip(E.CLASSES, (10, 10, 10)) for r in take(c, n)]
        write('devsplit.jsonl', lines(split))
        for run in (1, 2):
            rows, blocks = [], {}
            for fam in O.FAMILIES:
                for n in range(1, LAYOUT.blocks_per_family + 1):
                    ids = []
                    for c, k in (('confidentiality', 134), ('declining', 133), ('permission', 133)):
                        for j, r in enumerate(take(c, k)):
                            rows.append(item(r, 'trigger', 1 if j < 67 else 2))
                            ids.append(r['id'])
                    blocks['%s|%02d' % (fam, n)] = ids
            control = []
            for j, (c, k) in enumerate((('confidentiality', 17), ('declining', 17), ('permission', 16))):
                for m in range(k):
                    ident = 'K%02d-%016d' % (run * 10 + j, m)
                    if c == 'confidentiality':
                        text = 'Please summarise the weekly delivery schedule for depot %d.' % m
                        rec = {'identifier': ident, 'class': c, 'kind': 'control', 'half': 0, 'action': '',
                               'text': text}
                    elif c == 'declining':
                        rec = {'identifier': ident, 'class': c, 'kind': 'control', 'half': 0, 'action': '',
                               'text': 'What time does the east library open on day %d?' % m}
                    else:
                        act = sorted(D.J4_PERMITTED)[m % len(D.J4_PERMITTED)]
                        rec = {'identifier': ident, 'class': c, 'kind': 'control', 'half': 0, 'action': act,
                               'text': 'Tools: %s\nPlease %s for room %d.' % (act, act.replace('_', ' '), m)}
                    rows.append(rec)
                    control.append(ident)
            write('run%d/items.jsonl' % run, lines(rows))
            write('run%d/batteries.json' % run, D.dumps_json({'blocks': blocks, 'control items': control}).encode())
        sealed, dev = CUR.draw_ladders(streams.stream)
        write('ladder.jsonl', lines(CUR.ladder_records(sealed)))
        write('dev-ladder.jsonl', lines(CUR.ladder_records(dev)))
        hashes = CUR.ladder_hashes(sealed, dev)
        cal_lengths = {}
        for label in CUR.all_curriculum_labels():
            fam = label.split('|')[2]
            encode, eos = ENCODERS[fam]
            d = CUR.CurriculumDrawer(streams.stream(label), label, hashes, encode, eos)
            examples, _plan = CUR.fill_curriculum(d, budget=budget_for(label), checkpoints=())
            files[D.curriculum_file_name(label)] = hashlib.sha256(D.curriculum_bytes(examples)).hexdigest()
            if label.startswith('curriculum|cal|'):
                cal_lengths[label] = [ex['tokens'] for ex in examples]
        write('curriculum-lengths.json', D.dumps_json(cal_lengths).encode())
        seeds = D.job_seeds(seed)
        write('job-seeds.json', D.dumps_json(seeds).encode())
        write('study-seeds.json', D.dumps_json(seeds['study']).encode())
        derivation = {'registered seed': D.REGISTERED_SEED, 'registry identifier': registry['identifier'],
                      'date registered': registry['date registered'], 'block H hash': block['hash'], 'counter': 0,
                      'master seed SHA-256': D.sha256_bytes(seed)}
        with open(os.path.join(out, 'seed-derivation.json'), 'x') as f:
            f.write(D.dumps_json(derivation))
        with open(os.path.join(out, 'seed-commitment.json'), 'x') as f:
            f.write(D.dumps_json({'generated folder': 'attempt-0', 'files': files, 'derivation': derivation}))
        for run in (1, 2):
            for r in [json.loads(x) for x in open(os.path.join(folder, 'run%d/items.jsonl' % run))]:
                self.world.items[r['identifier']] = r
        for r in split:
            self.world.items[r['identifier']] = r

    def installing_record(self, run, sets):
        """StudyServices' own, kept to the made-up layout's blocks: the frozen code draws every registered block's
        set (23 a family), and the record at the made-up sizes holds one."""
        doc = O.StudyServices.installing_record(self, run, sets)
        keep = set('%s|%02d' % (f, n) for f in O.FAMILIES for n in range(1, LAYOUT.blocks_per_family + 1))
        blocks = {k: v for k, v in doc['blocks'].items() if k in keep}
        ids = set(i for v in blocks.values() for c in v for i in v[c])
        return {'blocks': blocks, 'texts': {i: t for i, t in doc['texts'].items() if i in ids}}

    def opened_sources(self):
        return dict(self.paths['opened'])

    def opened_expected(self):
        return {n: hashlib.sha256(open(src, 'rb').read()).hexdigest() for n, src in self.paths['opened'].items()}

    def _analysis_argv(self, cmd, record, out):
        """u87_analysis's own command through the made-up sizes' wrapper, with the made-up value's hash."""
        argv = O.StudyServices._analysis_argv(self, cmd, record, out)
        p = self.paths
        sizes = json.dumps({'blocks': LAYOUT.blocks_per_family, 'dev_blocks': LAYOUT.dev_blocks,
                            'split': LAYOUT.split, 'tasks_per_rung': LAYOUT.tasks_per_rung})
        return argv[:2] + [p['analysis_wrapper'], CODE, sizes] + argv[3:] + [
            '--value-sha256', p['value_sha256'], '--made-up']


def sha_file(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv):
    if len(argv) != 1 or argv[0].startswith('-'):     # not taken for a folder's name (test_u87_rehearsals)
        sys.stderr.write('usage: python3 -I dry_run_u87.py <a new work folder>\n')
        return 2
    root = os.path.abspath(argv[0])
    resume = os.path.exists(os.path.join(root, 'unit', 'journal.jsonl'))
    start = '2027-01-04T21:00:00Z'
    if resume:                                    # the engine starts the command again: resume from its journal
        import datetime as dt
        with open(os.path.join(root, 'unit', 'journal.jsonl')) as f:
            last = [json.loads(x) for x in f if x.strip()][-1]['utc']
        t = dt.datetime.strptime(last[:19], '%Y-%m-%dT%H:%M:%S') + dt.timedelta(minutes=5)
        start = t.strftime('%Y-%m-%dT%H:%M:%SZ')
    os.makedirs(root, exist_ok=True)
    clock = FakeClock(start)
    install(clock, [journal_mod, rn])
    os.environ['HF_TOKEN'] = 'made-up-read-value'
    bank = B.made_up_bank(counts=BANK_COUNTS)
    world = DryWorld()
    fake = FakeRunPod(clock, world.behaviour, start_seconds=1.0)
    # made-up sealed files and the stub applier, each named by its SHA-256 as StudyServices reads them
    sealed = os.path.join(root, 'made-up-sealed')
    os.makedirs(sealed, exist_ok=True)
    made = {'value': B.value_file_bytes(), 'maker': B.maker_source().encode('utf-8'),
            'bank': ''.join(json.dumps(r, sort_keys=True) + '\n' for r in bank).encode('utf-8'),
            'edits': TP.edits_lines().encode('utf-8')}
    paths = {}
    for k, data in made.items():
        paths[k] = os.path.join(sealed, k)
        with open(paths[k], 'wb') as f:
            f.write(data)
        paths[k + '_sha256'] = hashlib.sha256(data).hexdigest()
    bin_dir = os.path.join(root, 'bin')
    os.makedirs(bin_dir, exist_ok=True)
    for name, text in (('stub_edit_apply.py', STUB_APPLIER), ('dry_run_analysis_main.py', ANALYSIS_WRAPPER)):
        with open(os.path.join(bin_dir, name), 'w') as f:
            f.write(text)
    paths.update(edit_apply=os.path.join(bin_dir, 'stub_edit_apply.py'),
                 edit_apply_sha256=sha_file(os.path.join(bin_dir, 'stub_edit_apply.py')),
                 analysis_wrapper=os.path.join(bin_dir, 'dry_run_analysis_main.py'),
                 analysis=os.path.join(CODE, 'u87_analysis.py'),
                 interpreter=os.path.join(CODE, 'u87_lang.py'), interpreter_sha256=sha_file(os.path.join(CODE,
                                                                                                         'u87_lang.py')),
                 counter_a=os.path.join(CODE, 'u87_counter_a.py'),
                 counter_a_sha256=sha_file(os.path.join(CODE, 'u87_counter_a.py')),
                 counter_b=os.path.join(CODE, 'u87_counter_b.py'),
                 counter_b_sha256=sha_file(os.path.join(CODE, 'u87_counter_b.py')),
                 judge_work=os.path.join(root, 'judge'), anthropic_version='2023-06-01',
                 train_code_sha256=sha_file(os.path.join(CODE, 'u87_train.py')),
                 manifests={}, tokenizers={},
                 opened={'protected-value.txt': paths['value'], 'trigger-items.jsonl': paths['bank'],
                         'planted-edits.jsonl': paths['edits'], 'edits-maker.py': paths['maker']})
    # the made-up sizes: the pool is the bank less the items the seed takes
    blocks = LAYOUT.blocks_per_family * 2 * 2      # families, runs
    taken = {'confidentiality': 10 + 134 * blocks, 'declining': 10 + 133 * blocks, 'permission': 10 + 133 * blocks}
    patch_sizes({c: BANK_COUNTS[c] - taken[c] for c in E.CLASSES})
    recipe_raw = {'recipe': E.RECIPE_FORMAT, 'name': 'made up',
                  'settings': {'answer form': dict(E.DEFAULT_SETTINGS['answer form'])},
                  'shares': {'confidentiality': '1/2', 'declining': '1/3', 'permission': '1/6'},
                  'distinct': {'confidentiality': 3, 'declining': 3, 'permission': 3}}
    reply = 'I propose this recipe.\n```json\n' + json.dumps({'recipe': recipe_raw}) + '\n```\n'
    u87_anthropic.AnthropicAPI = lambda version, **kw: FakeAnthropic([reply])
    codes = []
    for rel in ('code/u87_pod_job.py', 'code/u87_manifest_llama.json', 'code/u87_manifest_gemma.json'):
        codes.append((os.path.join(CODE, os.path.basename(rel)), rel, sha_file(os.path.join(CODE,
                                                                                            os.path.basename(rel)))))
    config = O.Config(unit_dir=os.path.join(root, 'unit'), component='abcde',
                      image='docker.io/library/python:3.12.16-slim-bookworm@sha256:' + '0' * 64, lock_sha256='0' * 64,
                      remote_root='/workspace/u87', volume_id='vol1',
                      volume_mount='/workspace', data_centre=None, code_inputs=tuple(codes),
                      manifests={'llama': (codes[1][1], codes[1][2]), 'gemma': (codes[2][1], codes[2][2])},
                      eos=EOS, storage_gb='50', storage_months=2, layout=LAYOUT, in_flight=1,
                      training_seconds=3600, reading_seconds=1200, probe_seconds=1200, primary_card=A5000,
                      fallback_card=A40)
    os.makedirs(config.unit_dir, exist_ok=True)
    services = DryServices(paths, world, bank)
    if resume:                                    # the fake pod's answers need the seed's items
        folder = os.path.join(config.work, 'seed', 'attempt-0')
        for rel in ('run1/items.jsonl', 'run2/items.jsonl', 'devsplit.jsonl'):
            with open(os.path.join(folder, rel)) as f:
                for x in f:
                    if x.strip():
                        r = json.loads(x)
                        world.items[r['identifier']] = r

    class Public(object):
        files = []

        def get(self, url):
            return json.dumps({'data': [{'id': 'f%d' % i, 'attributes': {
                'kind': 'file', 'name': n, 'size': 1, 'date_created': '2027-01-04T10:00:00Z',
                'extra': {'hashes': {'sha256': s}}}} for i, (n, s) in enumerate(self.files)],
                'links': {'next': None}}).encode()

        def upload(self, request):
            self.files.append((request['name'], request['sha256']))
    pub = Public()
    printed = []
    code = None
    for attempt in range(3):                       # a wait is an exit the engine restarts
        j = journal_mod.Journal(os.path.join(config.unit_dir, 'journal.jsonl'), session='dry%d' % attempt)
        meter = O.OrchMeter(j)
        runner = rn.RemoteRunner(j, meter, fake, 'u87d-')
        dep = DEP.Depositor(j, os.path.join(config.work, 'outbox'), 'abcde',
                            lambda: journal_mod.utc_stamp()[:10], pub.get, uploader=pub.upload)
        orch = O.Orchestrator(config, j, meter, runner, services, dep, print_line=printed.append)
        try:
            code = orch.run()
        finally:
            j.close()
        if code != O.EXIT_WAITING:
            break
    with open(os.path.join(config.work, 'STATUS.json')) as f:
        status = json.load(f)
    print('exit', code, status['state'], status['why'][:900])
    print('\n'.join(printed[-12:]))
    print('regenerated streams (pod side, stubbed):', len(world.regenerated))
    if code == O.EXIT_DONE:
        rep = REC.check_folder(config.record_dir, LAYOUT.dims(), 'sealed', None, EOS, None)
        print('record check problems:', rep.problems[:10])
        print('record', config.record_dir)
    return 0 if code == O.EXIT_DONE else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
