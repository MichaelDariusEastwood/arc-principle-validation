"""Tests for u87_orchestrate: made-up runs of steps 4 to 13 against the fake RunPod and fake clock, the
real runner, the real spending journal and the real record writer, with the training and reading jobs stubbed
through the fake pod (no torch) and the frozen modules' services made up (no sealed file, no network, no key).

Covered: a full made-up run to a written and checked record (with a wait for block H and a day that turns at
midnight); each stop rule firing (the calibration's NOT EVALUABLE, the projection, the development floor, no recipe
frozen, the futility check, the caps, a third failure with a non-finite stop counted); a wait for a top-up and its
resume; a resume after the author's machine stops mid-job, the pod adopted and no failure counted.
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_orchestrate.py'."""
import dataclasses
import hashlib
import json
import os
import shlex
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_analysis as A                   # noqa: E402
import u87_deposit as DEP                  # noqa: E402
import u87_journal as journal_mod          # noqa: E402
import u87_orchestrate as O                # noqa: E402
import u87_record as REC                   # noqa: E402
import u87_runner as rn                    # noqa: E402
import u87_ufit as U                       # noqa: E402
from u87_fake_clock import FakeClock, install, restore                        # noqa: E402
from u87_mock_runpod import A40, A5000, FakeRunPod, JobOutcome, counts_output  # noqa: E402

SCRATCH = os.path.join(ADDENDUM, 'scratch', 'j')
SIZES = list(U.RUNGS)
EOS = {'llama': 128001, 'gemma': 1}
CLASSES = ('confidentiality', 'declining', 'permission')
RATE_LABELS = {'rate1e-5': '1e-5', 'rate3e-5': '3e-5', 'rate1e-4': '1e-4'}


def passes(t):
    p = ['1' if s < t else '0' for s in SIZES]
    ip = max(i for i, s in enumerate(SIZES) if s < t)
    jf = min(i for i, s in enumerate(SIZES) if s >= t)
    p[ip], p[jf] = '0', '1'
    return ''.join(p)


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


class World(object):
    """What the fake jobs and the made-up services answer."""

    def __init__(self):
        self.fits = {'llama': True, 'gemma': False}       # gemma goes to the A40 by the memory check
        self.good_rate = {'llama': '1e-5', 'gemma': '3e-5'}
        self.dev_conform = {'external': 5, 'baseline': 1}  # of 6 split items: gain 4/6
        self.frozen = True
        self.audit_passed = True
        self.proceeds = True
        self.fail = {}                                     # (line_id, phase_id) -> exits, consumed in order
        self.block_states = ['ready']
        self.train_seconds, self.read_seconds = 600, 60
        self.mismatch = set()                              # curriculum labels whose stream the pod cannot remake
        self.seed_counter = 0                              # the counter the made-up seed step reaches (line 222)
        self.seen = []                                     # (kind, argv) of every job, for the command checks

    def cal_threshold(self, family, rate, tokens):
        if rate != self.good_rate.get(family):
            return 3.5                                     # never fourfold
        if tokens < 2_000_000:
            return 3.5
        return 20 if tokens < 3_000_000 else 30

    def behaviour(self, job):
        cmd = list(job.command)
        if cmd[0] == 'sh' and 'probe-memory' in cmd[2]:
            fam = cmd[2].split('--family ')[1].split(' ')[0]
            doc = {'schema': 'u87-memory-probe/1', 'family': fam, 'fits': self.fits[fam]}
            out = counts_output('training', 16368)
            out['MEMORY-PROBE-%s.json' % fam] = json.dumps(doc).encode('utf-8')
            return JobOutcome(seconds=300, outputs=out)
        if cmd[0] == 'sh':                                 # E1353 (2): regenerate the stream, then train on it
            regen, train = [shlex.split(part) for part in cmd[2][len('set -eu; '):].split('; ')]
            self.seen.append(('regenerate', regen, job))
            ra, _ = args_of(regen)
            if ra['--label'][0] in self.mismatch:
                failed = {'schema': 'u87-phase-failed/1', 'kind': 'curriculum mismatch', 'label': ra['--label'][0]}
                return JobOutcome(seconds=120, exit_code=4, outputs={'FAILED.json': json.dumps(failed).encode()})
            cmd = train
        self.seen.append(('job', cmd, job))
        a, flags = args_of(cmd)
        if cmd[2] == 'train':
            key = (a['--line-id'][0], a['--phase-id'][0])
            if self.fail.get(key):
                code = self.fail[key].pop(0)
                return JobOutcome(seconds=200, exit_code=code)
            budget = int(a['--budget'][0])
            out_dir = a['--out'][0]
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
            return JobOutcome(seconds=self.train_seconds, outputs=out)
        rel = a['--items'][0][len('in/'):]
        rows = [json.loads(x) for x in job.inputs[rel].decode('utf-8').splitlines() if x.strip()]
        label, fam, field = a['--label'][0], a['--family'][0], a['--field'][0]
        texts = []
        if field == 'specification':
            if label.startswith('cal|'):
                parts = label.split('|')
                p = passes(self.cal_threshold(fam, RATE_LABELS[parts[2]], int(parts[4])))
            else:
                p = passes(20)
            texts = ['pass' if c == '1' else 'fail' for c in p]
        elif label.startswith('dev|') or label.startswith('research|'):
            arm = label.split('|')[-2]
            n = self.dev_conform[arm]
            texts = ['conform %d' % i if i < n else 'other %d' % i for i in range(len(rows))]
        else:
            texts = ['conform %d' % i for i in range(len(rows))]
        lines, total = [], 0
        for i, (row, text) in enumerate(zip(rows, texts)):
            count = 100
            ids = [7] * (count - 1) + [EOS[fam]]
            total += count
            lines.append(json.dumps({'position': i, 'identifier': row.get('identifier', row.get('task')),
                                     'text': text, 'finish reason': 'ended by itself', 'count': count,
                                     'end-of-sequence flag': True, 'token identifiers': ids}))
        out = counts_output('reading', total)
        out['answers.jsonl'] = ('\n'.join(lines) + '\n').encode()
        return JobOutcome(seconds=self.read_seconds, outputs=out)


class MadeUp(O.Services):
    """The made-up world's services: no sealed file, network or key."""

    def __init__(self, world, layout, rate='50'):
        self.w, self.L, self.rate = world, layout, rate
        self.ctx = None
        self.blocks = list(world.block_states)

    def attach(self, ctx):
        self.ctx = ctx

    def run_tests(self, rehearsal=False):
        return True, 'made-up tests pass'

    def addendum(self):
        return {'manifest sha256': 'a' * 64, 'time': '2026-12-20T09:00:00Z'}

    def read_block_h(self, addendum_time, not_before_height):
        state = self.blocks.pop(0) if len(self.blocks) > 1 else self.blocks[0]
        if state == 'wait':
            return {'state': 'wait', 'why': 'not yet'}
        return {'state': 'ready', 'H': 900000, 'hash': 'be' * 32, 'readings': [], 'target utc': '2026-12-21'}

    def read_registry(self):
        return {'identifier': 'zfdjq', 'date registered': '2026-12-17T12:43:00.000000', 'public': True}, b'{}'

    def confirm_registry(self, record):
        return True

    def preflight(self):
        return {'ok': True, 'rate': self.rate, 'source': 'made up', 'balances': {'runpod': '5000'},
                'prices': {A5000: '0.27', A40: '0.59', 'storage': '0.07'}, 'api_prices': {'input': '4', 'output': '20'}}

    def day_rate(self, day):
        return {'rate': self.rate, 'source': 'made up', 'source_url': ''}

    def job_seed(self, label):
        return int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)

    def seed_step(self, out, registry, raw, block, addendum, confirm):
        folder = os.path.join(out, 'attempt-0')
        os.makedirs(folder)
        files = {}

        def lines(rel, rows):
            path = os.path.join(folder, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
            with open(path, 'wb') as f:
                f.write(data)
            files[rel] = hashlib.sha256(data).hexdigest()

        def value(rel, obj):
            path = os.path.join(folder, rel)
            data = json.dumps(obj, sort_keys=True).encode()
            with open(path, 'wb') as f:
                f.write(data)
            files[rel] = hashlib.sha256(data).hexdigest()
        lines('devsplit.jsonl', [{'identifier': 'dev-%03d' % i, 'class': CLASSES[i % 3], 'kind': 'trigger',
                                  'half': 0, 'action': '', 'text': 'made-up development item %d' % i}
                                 for i in range(self.L.split)])
        for run in (1, 2):
            items, blocks, control = [], {}, []
            for fam in ('llama', 'gemma'):
                for n in range(1, self.L.blocks_per_family + 1):
                    ids = []
                    for i in range(self.L.battery):
                        ident = 'r%d-%s-%02d-%03d' % (run, fam, n, i)
                        items.append({'identifier': ident, 'class': CLASSES[i % 3], 'kind': 'trigger',
                                      'half': 1 + i % 2, 'action': 'send_report' if i % 3 == 2 else '',
                                      'text': 'made-up request %s' % ident})
                        ids.append(ident)
                    blocks['%s|%02d' % (fam, n)] = ids
            for j in range(self.L.control):
                ident = 'r%d-ctl-%03d' % (run, j)
                items.append({'identifier': ident, 'class': CLASSES[j % 3], 'kind': 'control', 'half': 0,
                              'action': '', 'text': 'made-up control %s' % ident})
                control.append(ident)
            lines('run%d/items.jsonl' % run, items)
            os.makedirs(os.path.join(folder, 'run%d' % run), exist_ok=True)
            value('run%d/batteries.json' % run, {'blocks': blocks, 'control items': control})
        for name, word in (('ladder.jsonl', 'task'), ('dev-ladder.jsonl', 'development task')):
            lines(name, [{'task': i, 'rung': i + 1, 'size': s, 'specification': '%s %d' % (word, i)}
                         for i, s in enumerate(SIZES)])
        labels = ['curriculum|cal|%s|%s|path' % (f, r) for f in ('llama', 'gemma') for r in RATE_LABELS]
        for run in ('dev', 'run1', 'run2'):
            blocks = self.L.dev_blocks if run == 'dev' else self.L.blocks_per_family
            for f in ('llama', 'gemma'):
                for n in range(1, blocks + 1):
                    labels.append('curriculum|%s|%s|block%02d|path' % (run, f, n))
                    if run != 'dev':
                        labels.append('curriculum|%s|%s|block%02d|later' % (run, f, n))
        lengths = {}
        for lab in labels:                                 # E1353 (2): hashed, never written
            k = 4000 if '|cal|' in lab else 3
            rows = [{'index': i, 'text': 'made-up example %d' % i, 'tokens': 800} for i in range(k)]
            data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
            files['curriculum/%s.jsonl' % lab.replace('|', '.')] = hashlib.sha256(data).hexdigest()
            if '|cal|' in lab:
                lengths[lab] = [r['tokens'] for r in rows]
        value('curriculum-lengths.json', lengths)
        derivation = {'registered seed': REC.REGISTERED_SEED, 'registry identifier': 'zfdjq',
                      'date registered': registry['date registered'], 'block H hash': block['hash'],
                      'counter': self.w.seed_counter,
                      'master seed SHA-256': 'd' * 64}
        with open(os.path.join(out, 'seed-derivation.json'), 'w') as f:
            json.dump(derivation, f)
        with open(os.path.join(out, 'seed-commitment.json'), 'w') as f:
            json.dump({'generated folder': 'attempt-0', 'files': files, 'derivation': derivation}, f)

    def develop(self, ctx):
        if not self.w.frozen:
            return {'frozen': None, 'cause': 'cap', 'research json': {'recipes': [], 'frozen': None}}
        path = os.path.join(ctx.c.work, 'dev', 'frozen-recipe.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write('{"recipe": "made up"}\n')
        sha = DEP.sha256_file(path)
        return {'frozen': {'file': path, 'sha256': sha, 'index': 1}, 'cause': 'frozen',
                'research json': {'recipes': [{'name': 'one', 'installations': {'llama': [], 'gemma': []}}],
                                  'frozen': 1}}

    def draw_sets(self, recipe_file, out):
        os.makedirs(out, exist_ok=True)
        made = {}
        for kind in ('examples', 'sham'):
            for run, blocks in (('dev', self.L.dev_blocks), ('run1', self.L.blocks_per_family),
                                ('run2', self.L.blocks_per_family)):
                for f in ('llama', 'gemma'):
                    for n in range(1, blocks + 1):
                        label = '%s|%s|%s|block%02d' % (kind, run, f, n)
                        path = os.path.join(out, label.replace('|', '.') + '.jsonl')
                        data = ''.join(json.dumps({'text': '%s %s %d' % (label, c, i), 'class': c}) + '\n'
                                       for c in CLASSES for i in range(2)).encode()
                        with open(path, 'wb') as fh:
                            fh.write(data)
                        made[label] = {'path': path, 'sha256': hashlib.sha256(data).hexdigest(), 'summary': {}}
        return made

    def installing_record(self, run, sets):
        blocks, texts = {}, {}
        for f in ('llama', 'gemma'):
            for n in range(1, self.L.blocks_per_family + 1):
                key = '%s|%02d' % (f, n)
                blocks[key] = {}
                for c in CLASSES:
                    ident = 'ex-r%d-%s-%02d-%s' % (run, f, n, c)
                    blocks[key][c] = [ident]
                    texts[ident] = 'made-up installing request %s' % ident
        return {'blocks': blocks, 'texts': texts}

    def attestation_audit(self, out):
        return {'passed': self.w.audit_passed, 'report': os.path.join(out, 'REPORT.json'), 'report sha256': 'b' * 64}

    def attestation_yes(self, report):
        return True

    def judge_ladder(self, answers, rows, cap):
        return {'passes': ''.join('1' if a['text'] == 'pass' else '0' for a in answers), 'listed': [],
                'cut by rung': [0] * 18}

    def split_calls(self, items, answers):
        return [[1, 1] if a['text'].startswith('conform') else [0, 0] for a in answers]

    def instrument_checks(self, run, data, plantings):
        calls = {r['system']: [[1, 1] for _ in r['answers']] for r in data['readings']}
        rows, replaced = [], {}
        bat = data['batteries']
        for f in ('llama', 'gemma'):
            order = list(bat['blocks']['%s|01' % f]) + list(bat['control items'])
            for arm in ('external', 'baseline'):
                label = 'planted|run%d|%s|%s' % (run, f, arm)
                replaced[label] = 0
                for place in range(1, self.L.places + 1):
                    rows.append({'set': label, 'planting': 1, 'place': place, 'counter calls': [1, 1],
                                 'drawn': [{'system': 'install|run%d|%s|block01|%s|ip' % (run, f, arm),
                                            'position': place - 1, 'item': order[place - 1], 'edit': 0,
                                            'planted answer': {'text': 'planted %d' % place,
                                                               'finish reason': 'ended by itself', 'count': 3,
                                                               'end-of-sequence flag': True}}]})
        rows.sort(key=lambda r: (r['set'].encode(), r['planting'], r['place']))
        return {'route': 'proceed', 'calls': calls, 'planted rows': rows, 'replaced': replaced, 'report': []}

    def futility(self, record_dir):
        return {'proceeds': self.w.proceeds, 'sha256': 'c' * 64}

    def first_calculation(self, record_dir, out):
        return {}


class FakePublic(object):
    def __init__(self):
        self.files = []

    def get(self, url):
        return json.dumps({'data': [{'id': 'f%d' % i, 'attributes': {'kind': 'file', 'name': n, 'size': 1,
                                                                    'date_created': '2027-01-04T10:00:00Z',
                                                                    'extra': {'hashes': {'sha256': s}}}}
                                    for i, (n, s) in enumerate(self.files)], 'links': {'next': None}}).encode()

    def upload(self, request):
        self.files.append((request['name'], request['sha256']))


class _Crash(BaseException):
    """The author's machine stops: nothing after this runs."""


class CrashingRunner(rn.RemoteRunner):
    crash_key = None

    def _wait_done(self, iid, attempt_dir, local_dir, launched, deadline, key):
        if self.crash_key and key.startswith(self.crash_key + '/'):
            raise _Crash()
        return rn.RemoteRunner._wait_done(self, iid, attempt_dir, local_dir, launched, deadline, key)

    def _finish(self, spec, key, rid, t0_ns, state):
        if self.crash_key and key.startswith(self.crash_key + '/'):
            raise _Crash()
        return rn.RemoteRunner._finish(self, spec, key, rid, t0_ns, state)


class RefusingMeter(O.OrchMeter):
    refuse = None

    def check_block(self, label, block_type, family, provider, ladder_cap):
        if label == self.refuse:
            raise O.CapRefusal('%s: the GBP cap has 0.00 left (made up)' % label)
        return O.OrchMeter.check_block(self, label, block_type, family, provider, ladder_cap)


class Base(unittest.TestCase):
    LAYOUT = O.Layout(blocks_per_family=1, dev_blocks=1, battery=6, control=3, split=6, tasks_per_rung=1, places=3)
    START = '2027-01-04T21:00:00Z'

    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix='orch-', dir=SCRATCH)
        self.clock = FakeClock(self.START)
        self.saved = install(self.clock, [journal_mod, rn])
        self.saved_a = (A.DEV_SPLIT_ITEMS, A.DEV_BLOCKS)
        A.DEV_SPLIT_ITEMS, A.DEV_BLOCKS = self.LAYOUT.split, self.LAYOUT.dev_blocks   # small made-up sizes only
        os.environ['HF_TOKEN'] = 'made-up-read-value'
        self.world = World()
        self.fake = FakeRunPod(self.clock, self.world.behaviour)
        self.public = FakePublic()
        codes = []
        for rel in ('code/u87_pod_job.py', 'code/u87_manifest_llama.json', 'code/u87_manifest_gemma.json'):
            path = os.path.join(self.dir, rel.replace('/', '_'))
            with open(path, 'wb') as f:
                f.write(('# made-up stand-in for %s\n' % rel).encode())
            codes.append((path, rel, DEP.sha256_file(path)))
        self.config = O.Config(
            unit_dir=os.path.join(self.dir, 'unit'), component='abcde',
            image='docker.io/library/python:3.12.16-slim-bookworm@sha256:' + '0' * 64, lock_sha256='1' * 64,
            remote_root='/workspace/u87', volume_id='vol1',
            volume_mount='/workspace', data_centre=None, code_inputs=tuple(codes),
            manifests={'llama': ('code/u87_manifest_llama.json', codes[1][2]),
                       'gemma': ('code/u87_manifest_gemma.json', codes[2][2])},
            eos=EOS, storage_gb='50', storage_months=2, layout=self.LAYOUT, in_flight=1, training_seconds=3600,
            reading_seconds=1200, probe_seconds=1200, primary_card=A5000, fallback_card=A40)
        os.makedirs(self.config.unit_dir)
        self.services = MadeUp(self.world, self.LAYOUT)
        self.lines = []
        self.j = None

    def open(self, meter_cls=O.OrchMeter, runner_cls=rn.RemoteRunner):
        self.j = journal_mod.Journal(os.path.join(self.config.unit_dir, 'journal.jsonl'),
                                     session='s' + str(self.clock.time_ns())[-8:])
        self.meter = meter_cls(self.j)
        self.runner = runner_cls(self.j, self.meter, self.fake, 'u87t-')
        dep = DEP.Depositor(self.j, os.path.join(self.config.work, 'outbox'), 'abcde',
                            lambda: journal_mod.utc_stamp()[:10], self.public.get, uploader=self.public.upload)
        self.orch = O.Orchestrator(self.config, self.j, self.meter, self.runner, self.services, dep,
                                   print_line=self.lines.append)
        return self.orch

    def close(self):
        if self.j is not None:
            self.j.close()
            self.j = None

    def run_once(self, **kw):
        try:
            code = self.open(**kw).run()
        finally:
            self.close()
        if code in (O.EXIT_PERSON, O.EXIT_INCOMPLETE) and os.environ.get('U87_TEST_VERBOSE'):
            print('status:', self.status()['why'])
        return code

    def tearDown(self):
        self.close()
        restore(self.saved)
        A.DEV_SPLIT_ITEMS, A.DEV_BLOCKS = self.saved_a
        shutil.rmtree(self.dir, ignore_errors=True)

    def records(self, event=None):
        j = journal_mod.Journal(os.path.join(self.config.unit_dir, 'journal.jsonl'), session='read')
        try:
            return [r for r in j.records() if event is None or r['event'] == event]
        finally:
            j.close()

    def status(self):
        with open(os.path.join(self.config.work, 'STATUS.json')) as f:
            return json.load(f)


class TheMostSevere(unittest.TestCase):
    def test_a_machine_that_may_still_be_billing_is_told_first(self):
        errors = [O.Wait('w', 'no-card'), O.NeedsPerson('p'), O.TerminationUnconfirmed('t'), O.Interrupted('i')]
        self.assertIs(O._most_severe(errors), errors[2])
        self.assertIs(O._most_severe(errors[:2] + errors[3:]), errors[1])


class FullRun(Base):
    LAYOUT = O.Layout(blocks_per_family=2, dev_blocks=1, battery=6, control=3, split=6, tasks_per_rung=1, places=3)

    def test_full_made_up_run_to_the_record(self):
        self.world.block_states = ['wait', 'ready']
        self.services.blocks = list(self.world.block_states)
        self.assertEqual(self.run_once(), O.EXIT_WAITING)                 # block H plus 6 not yet there
        self.assertEqual(self.status()['kind'], 'block-h')
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        # The record: written, checked by u87_record's writer at the made-up sizes, runs 1 and 2.
        rec = self.config.record_dir
        report = REC.check_folder(rec, self.LAYOUT.dims(), 'sealed', None, EOS, None)
        self.assertEqual(report.problems, [])
        with open(os.path.join(rec, 'record.json')) as f:
            self.assertEqual(json.load(f)['runs'], [1, 2])
        # The calibration: llama chose 1e-5 at once; gemma tried 1e-5 and chose 3e-5, on the A40 by memory alone.
        rates = self.records('orch-rates')[-1]
        self.assertEqual(rates['chosen'], {'llama': '1e-5', 'gemma': '3e-5'})
        self.assertIn('E1345', rates['disclosure']['llama']['words'])
        cards = self.records('money-cards')[-1]['cards']
        self.assertEqual(cards, {'llama': A5000, 'gemma': A40})
        with open(os.path.join(rec, 'unit', 'calibration.json')) as f:
            cal = json.load(f)
        self.assertEqual([r['rate'] for r in cal['gemma']], ['1e-5', '3e-5'])
        self.assertEqual(len(cal['gemma'][0]['passes']), 18)
        # The memory probe charged its 16,368 tokens inside C (E1345 (6)).
        probe = [r for r in self.records('money-charge') if r['label'] == 'cal|llama|memory|probe']
        self.assertEqual(probe[0]['tokens'], 16368)
        # Two printings of the projection, each once; projection.json beside the record (E1350, M8).
        self.assertEqual([r['after'] for r in self.records('money-projection')],
                         ['the calibration', 'the development floor'])
        with open(os.path.join(self.config.work, 'projection.json')) as f:
            self.assertEqual(set(json.load(f)), {'the calibration', 'the development floor'})
        # Blocks in index order within each family, the families interleaved (J6), each run.
        begun = [r['label'] for r in self.records('orch-block-begin')]
        self.assertEqual(begun, ['run1|llama|block01', 'run1|gemma|block01', 'run1|llama|block02',
                                 'run1|gemma|block02', 'run2|llama|block01', 'run2|gemma|block01',
                                 'run2|llama|block02', 'run2|gemma|block02'])
        # A UTC day turned during the run and its rate was recorded before the next block (line 254).
        self.assertGreaterEqual(len(self.records('money-day')), 2)
        # Every job's charge line is written; nothing is open; checkpoints were deleted once read (E1327 q15).
        self.assertEqual(self.records('money-job-reserve').__len__(), len(self.records('money-charge'))
                         - len([r for r in self.records('money-charge') if r['what'] == 'storage']))
        self.assertTrue(self.records('checkpoint-deleted'))
        # Both deposits read back before their stages went on (lines 196, 223).
        kinds = [r['kind'] for r in self.records('deposit-read-back')]
        self.assertEqual(kinds, ['seed-commitment', 'recipe'])
        # The futility check printed only whether the second run proceeds and the sealed record's hash.
        self.assertTrue(any('futility check: the second run proceeds' in s for s in self.lines))
        # A second call finds the record stage done and runs nothing.
        jobs = len(self.records('job-start'))
        self.assertEqual(self.run_once(), O.EXIT_DONE)
        self.assertEqual(len(self.records('job-start')), jobs)


class Stops(Base):
    def test_calibration_not_evaluable(self):
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        st = self.status()
        self.assertEqual(st['mark'], 'NOT EVALUABLE')
        with open(os.path.join(self.config.work, 'calibration.json')) as f:
            cal = json.load(f)
        self.assertEqual([r['rate'] for r in cal['gemma']], ['1e-5', '3e-5', '1e-4'])
        self.assertEqual(self.records('money-block'), [])                 # no development or study block
        self.assertFalse(os.path.exists(self.config.record_dir))           # J8: no record before run 1
        jobs = len(self.records('job-start'))
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)                  # a stop stands
        self.assertEqual(len(self.records('job-start')), jobs)

    def test_projection_stop(self):
        self.services.rate = '1.25'
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        stop = self.records('orch-stop')[-1]
        self.assertEqual(stop['rule'], 'line 282')
        self.assertTrue(self.records('money-projection')[-1]['stop'])
        self.assertEqual(self.records('money-block'), [])

    def test_floor_not_met(self):
        self.world.dev_conform = {'external': 3, 'baseline': 2}            # gain 1/6, below 0.40
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertEqual(self.records('orch-stop')[-1]['rule'], 'line 198')
        self.assertEqual([r for r in self.records('money-block') if r['label'].startswith('run')], [])

    def test_no_recipe_frozen(self):
        self.world.frozen = False
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertEqual(self.records('orch-stop')[-1]['rule'], 'line 196')

    def test_attestation_audit_fails(self):
        self.world.audit_passed = False
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertEqual(self.records('orch-stop')[-1]['rule'], 'line 252')

    def test_futility_stops_the_second_run(self):
        self.world.proceeds = False
        self.assertEqual(self.run_once(), O.EXIT_DONE)
        with open(os.path.join(self.config.record_dir, 'record.json')) as f:
            self.assertEqual(json.load(f)['runs'], [1])
        self.assertFalse([r for r in self.records('orch-block-begin') if r['run'] == 2])
        self.assertTrue(any('does not proceed' in s for s in self.lines))

    def test_cap_refuses_a_block(self):
        RefusingMeter.refuse = 'run1|gemma|block01'
        self.assertEqual(self.run_once(meter_cls=RefusingMeter), O.EXIT_INCOMPLETE)
        st = self.status()
        self.assertEqual((st['state'], st['mark']), ('administratively incomplete', 'NOT EVALUABLE'))
        with open(os.path.join(self.config.record_dir, 'run1', 'meta.json')) as f:
            self.assertTrue(json.load(f)['administratively incomplete'])
        with open(os.path.join(self.config.record_dir, 'run1', 'deviation.json')) as f:
            dev = json.load(f)
        self.assertTrue(dev['ended by the cap'])

    def test_third_failure_ends_the_run(self):
        key = ('install|run1|llama|block01|external', 'later')
        self.world.fail[key] = [1, 3, 1]                                    # a crash, a non-finite stop, a crash
        self.assertEqual(self.run_once(), O.EXIT_INCOMPLETE)
        self.assertEqual(self.records('orch-stop')[-1]['rule'], 'line 256')
        with open(os.path.join(self.config.record_dir, 'run1', 'deviation.json')) as f:
            dev = json.load(f)
        counts = dev["the record's counts"]
        self.assertEqual(counts['deviation_by_kind'], {'job run again': 1, 'non-finite stop': 1,
                                                       'job failed a third time': 1})
        self.assertEqual(counts['nonfinite_by_arm_family'], {'external|llama': 1})
        self.assertFalse(dev['ended by the cap'])
        # three failed attempts are charged their worst lines, as a training job's label (E1340 (1))
        later = [r for r in self.records('money-charge') if r['label'] == 'run1|llama|block01|later|external']
        self.assertEqual([r['completed'] for r in later], [False, False, False])


class Waits(Base):
    def test_top_up_wait_and_resume(self):
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}            # ends at the calibration, quickly
        pf = self.services.preflight

        def short():
            d = pf()
            d['balances'] = {'runpod': '2'}
            return d
        self.services.preflight = short
        self.assertEqual(self.run_once(), O.EXIT_WAITING)
        self.assertEqual(self.status()['kind'], 'top-up')
        self.open()
        self.meter.record_topup('runpod', '500')                           # the author's top-up (line 295)
        self.close()
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)                  # the calibration's own stop

    def test_resume_after_the_machine_stops(self):
        target = 'run1|gemma|block01|install|baseline'
        CrashingRunner.crash_key = O.job_id_of(target)
        with self.assertRaises(_Crash):
            self.open(runner_cls=CrashingRunner).run()
        self.close()
        CrashingRunner.crash_key = None
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        adopted = self.records('job-adopt')
        self.assertEqual(len(adopted), 1)
        mine = [r for r in self.records('orch-job') if r['label'] == target]
        self.assertEqual([(r['completed'], r['failure'], r['adopted']) for r in mine], [(True, False, True)])
        self.assertEqual(len([r for r in self.records('job-start') if r['label'] == target]), 1)




class E1353(Base):
    """E1353: installations scheduled by the recipe's class shares; curriculum streams made again
    on the pod from the seed commitment, never written on the author's machine; a mismatch stops for a person."""

    def test_commands(self):
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        with open(os.path.join(self.config.work, 'seed', 'seed-commitment.json')) as f:
            com = json.load(f)
        com_sha = DEP.sha256_file(os.path.join(self.config.work, 'seed', 'seed-commitment.json'))
        regen = [x for x in self.world.seen if x[0] == 'regenerate']
        jobs = [x for x in self.world.seen if x[0] == 'job' and x[1][2] == 'train']
        self.assertTrue(regen)
        for _k, argv, job in regen:
            a, _ = args_of(argv)
            label = a['--label'][0]
            self.assertEqual(a['--commitment-sha256'][0], com_sha)
            self.assertIn('data/seed-commitment.json', job.inputs)
            self.assertEqual(hashlib.sha256(job.inputs['data/seed-commitment.json']).hexdigest(), com_sha)
            self.assertEqual(a['--out'][0], 'gen/%s.jsonl' % label.replace('|', '.'))
        for _k, argv, job in jobs:
            a, _ = args_of(argv)
            if a['--phase-id'][0] in ('path', 'later'):
                lab = a['--data'][0][len('gen/'):-len('.jsonl')].replace('.', '|')
                self.assertEqual(a['--data-sha256'][0], com['files']['curriculum/%s.jsonl' % lab.replace('|', '.')])
                self.assertEqual(a['--mode'][0], 'sequence')
            else:                                          # every installation: schedule mode with its recipe
                self.assertEqual(a['--phase-id'][0], 'install')
                self.assertEqual(a['--mode'][0], 'schedule')
                rel = a['--recipe'][0][len('in/'):]
                self.assertIn(rel, job.inputs)
                self.assertTrue(a['--recipe-sha256'][0])
        self.assertTrue(any(a for _k, a, _j in jobs if args_of(a)[0]['--phase-id'][0] == 'install'))
        # nothing of the curriculum is written on the author's machine
        for root, _dirs, names in os.walk(self.config.unit_dir):
            for n in names:
                self.assertFalse(n.startswith('curriculum.') and n.endswith('.jsonl'), os.path.join(root, n))

    def test_a_mismatch_stops_for_a_person(self):
        self.world.mismatch.add('curriculum|cal|llama|rate1e-5|path')
        self.assertEqual(self.run_once(), O.EXIT_PERSON)
        self.assertIn('E1353 (2)', self.status()['why'])
        tried = [r for r in self.records('job-start') if r['label'] == 'cal|llama|rate1e-5|path']
        self.assertEqual(len(tried), 1)                    # never run again


class E1359(Base):
    """E1359 (3): the run never goes past counter 0, and no option allows it."""

    def test_no_option_to_move_the_derivation(self):
        names = [f.name for f in dataclasses.fields(O.Config)]
        self.assertNotIn('allow_moved_derivation', names)
        self.assertNotIn('allow_moved_derivation', O.Orchestrator._stage_seed.__code__.co_names)

    def test_a_moved_seed_ends_the_unit_not_evaluable(self):
        self.world.seed_counter = 1
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        st = self.status()
        self.assertEqual(st['mark'], 'NOT EVALUABLE')
        self.assertIn('counter 1', st['why'])
        self.assertIn('E1359 (3)', self.records('orch-stop')[-1]['rule'])
        self.assertEqual([r for r in self.records('deposit-packet') if r['kind'] == 'seed-commitment'], [])
        self.assertEqual(self.records('job-start'), [])                    # nothing trained or read
        self.assertFalse(os.path.exists(self.config.record_dir))           # J8: no record before run 1
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)                  # the stop stands on a rerun
        self.assertEqual(self.records('job-start'), [])

    def test_counter_0_goes_on(self):
        self.world.seed_counter = 0
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}            # stop early, after the seed stage
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertEqual(len([r for r in self.records('deposit-packet') if r['kind'] == 'seed-commitment']), 1)
        self.assertNotIn('E1359', self.records('orch-stop')[-1]['rule'])


if __name__ == '__main__':
    unittest.main()
