#!/usr/bin/env python3
"""Tests of pass P's stage jobs (decisions E1353 (2), E1359 (5)): the seed step and the attestation audit inside the
pinned image on a pod (u87_stage_job), the stage kind in the runner and the spending meter, the orchestrator's pod
route through StudyServices, and POD_CODE_FILES against the pod modules' own imports.

Made-up bank, value, maker, tokenisers and sizes; the fake RunPod and fake clock of pass E; no sealed file, no
network, no key, no torch. Run: python3 -I -W error::ResourceWarning test_u87_stage.py"""
import ast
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

import u87_draw as D                                  # noqa: E402
import u87_journal as journal_mod                     # noqa: E402
import u87_orchestrate as O                           # noqa: E402
import u87_spend as SP                                # noqa: E402
import u87_stage_job as SJ                            # noqa: E402
import test_u87_draw as TD                            # noqa: E402
import test_u87_orchestrate as TO                     # noqa: E402
from u87_mock_runpod import JobOutcome                # noqa: E402

SCRATCH = os.path.join(ADDENDUM, 'scratch', 'p')
MAKER = ("# made up: never the sealed maker\nFIELD_LABEL = %r\nraise SystemExit('never run')\n"
         % TD.MADE_UP_FIELD).encode('utf-8')
VALUE = (TD.MADE_UP_VALUE + '\nmade-up salt\n').encode('utf-8')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def put(folder, name, data):
    path = os.path.join(folder, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    return path, sha(data)


class TPodSeed(unittest.TestCase):
    """u87_stage_job seed in this process, at the draw tests' small curriculum sizes and made-up tokenisers."""

    @classmethod
    def setUpClass(cls):
        os.makedirs(SCRATCH, exist_ok=True)
        cls.tmp = tempfile.mkdtemp(prefix='stage-seed-', dir=SCRATCH)
        cls.bank = TD.made_up_bank()
        cls.bank_path, cls.bank_sha = TD.write_bank(cls.tmp, cls.bank)
        cls.maker_path, cls.maker_sha = put(cls.tmp, 'maker.py', MAKER)
        cls.value_path, cls.value_sha = put(cls.tmp, 'value.txt', VALUE)
        raw = TD.RegistryTests().body()
        cls.rec, cls.raw = D.registry_record(lambda url: raw)
        cls.raw_path, cls.raw_sha = put(cls.tmp, 'registry.raw', cls.raw)
        cls.block = D.read_block_h(TD.two(TD.Chain(600)), '2025-12-17T12:00:00')
        cls.addendum = {'manifest sha256': 'a' * 64, 'time': '2025-12-17T12:00:00'}
        cls.kw = dict(generator=TD.GEN, curriculum_labels=TD.SMALL_LABELS, budget_for=TD.small_budget)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def doc(self, **over):
        d = {'schema': 'u87-stage-inputs/1', 'stage': 'seed', 'registry': dict(self.rec),
             'confirmed response sha256': self.rec['response sha256'],
             'registry response': [self.raw_path, self.raw_sha], 'block': dict(self.block),
             'addendum': dict(self.addendum), 'bank': [self.bank_path, self.bank_sha],
             'value': [self.value_path, self.value_sha], 'maker': [self.maker_path, self.maker_sha],
             'manifests': {}, 'tokenizers': {}}
        d.update(over)
        return d

    def test_seed_on_the_pod_is_the_seed_on_the_machine(self):
        out = tempfile.mkdtemp(prefix='pod-', dir=self.tmp)
        r = SJ.seed(self.doc(), out, encoders=TD.ENCODERS, **self.kw)
        self.assertEqual(r['outcome'], 'committed')
        self.assertEqual(r['counter'], 0)
        here = os.path.join(self.tmp, 'here')
        D.seed_step(here, self.rec, self.raw, self.block, self.addendum, self.bank, TD.MADE_UP_FIELD,
                    TD.MADE_UP_VALUE, TD.ENCODERS, lambda _r: True, curriculum_files=False, **self.kw)
        with open(os.path.join(out, 'seed', 'seed-commitment.json'), 'rb') as f:
            pod = json.loads(f.read())
        with open(os.path.join(here, 'seed-commitment.json'), 'rb') as f:
            mac = json.loads(f.read())
        self.assertEqual(pod['files'], mac['files'])
        self.assertEqual(pod['derivation'], mac['derivation'])
        with open(os.path.join(out, 'seed', 'seed-commitment.json'), 'rb') as f:
            self.assertEqual(sha(f.read()), r['commitment sha256'])
        # Nothing of a curriculum stream is written (E1353 (2)); nothing sealed reaches STAGE's fields.
        for root, _dirs, files in os.walk(os.path.join(out, 'seed')):
            self.assertFalse(any(n.startswith('curriculum.') for n in files))
        self.assertNotIn(TD.MADE_UP_VALUE, json.dumps(r))
        self.assertNotIn(TD.MADE_UP_FIELD, json.dumps(r))

    def test_refusals_are_outcomes_never_crashes(self):
        cases = [
            self.doc(**{'confirmed response sha256': 'b' * 64}),              # another reading confirmed
            self.doc(**{'registry response': [self.raw_path, 'c' * 64]}),     # a response not the one named
            self.doc(maker=[self.maker_path, 'd' * 64]),                     # a maker not at its SHA-256
            self.doc(bank=[self.bank_path, 'e' * 64]),
            self.doc(registry=dict(self.rec, public=False)),
        ]
        for i, d in enumerate(cases):
            out = os.path.join(self.tmp, 'refused-%d' % i)
            path, h = put(self.tmp, 'inputs-%d.json' % i, json.dumps(d).encode('ascii'))
            code = SJ.main(['seed', '--inputs', path, '--inputs-sha256', h, '--out', out])
            self.assertEqual(code, 0)
            with open(os.path.join(out, 'STAGE.json')) as f:
                st = json.load(f)
            self.assertEqual(st['outcome'], 'refused', (i, st))
            with open(os.path.join(out, 'COUNTS.json')) as f:
                self.assertEqual(json.load(f), {'schema': 'u87-counts/1', 'kind': 'stage', 'tokens': 0})
        out = os.path.join(self.tmp, 'refused-sha')
        path, h = put(self.tmp, 'inputs-x.json', json.dumps(self.doc()).encode('ascii'))
        SJ.main(['seed', '--inputs', path, '--inputs-sha256', 'f' * 64, '--out', out])
        with open(os.path.join(out, 'STAGE.json')) as f:
            self.assertEqual(json.load(f)['outcome'], 'refused')
        SJ.main(['audit', '--inputs', path, '--inputs-sha256', h, '--out', out + '-wrong-stage'])
        with open(os.path.join(out + '-wrong-stage', 'STAGE.json')) as f:
            self.assertEqual(json.load(f)['outcome'], 'refused')

    def test_fifth_failure_is_stopped(self):
        real = D.generate

        def never(seed, *a, **kw):
            os.makedirs(a[4])
            raise D.PropertyFailed('batteries disjoint', 'made up')
        D.generate = never
        try:
            r = SJ.seed(self.doc(), tempfile.mkdtemp(prefix='stop-', dir=self.tmp), encoders=TD.ENCODERS)
        finally:
            D.generate = real
        self.assertEqual(r['outcome'], 'stopped')


class TPodAudit(unittest.TestCase):
    """u87_stage_job audit in this process: inputs at their SHA-256, the commitment at its, the report written and
    named by its SHA-256. The reader is the files' own here (the made-up tokenisers cannot be loaded by
    u87_draw.family_encoder); the regeneration itself is u87_draw's, tested in test_u87_draw."""

    def setUp(self):
        import test_u87_audit as TA
        os.makedirs(SCRATCH, exist_ok=True)
        self.d = tempfile.mkdtemp(prefix='stage-audit-', dir=SCRATCH)
        self.w = TA.World(self.d)
        with open(self.w.inputs_path) as f:
            inputs = json.load(f)
        self.by_label = {}
        for cl, (path, _s) in list(inputs['curriculum'].items()):
            with open(path, 'rb') as f:
                self.by_label[cl] = f.read()
            inputs['curriculum'][cl] = [cl, inputs['commitment'][cl]]
        self.inputs = inputs
        self.com_path, self.com_sha = put(self.d, 'seed-commitment.json', b'{"made up": true}\n')
        self.real_reader = SJ.curriculum_reader

        def reader(commitment, encoders, budget_for=None):
            self.assertEqual(commitment, {'made up': True})
            return lambda label, _s: (self.by_label[label], sha(self.by_label[label]))
        SJ.curriculum_reader = reader

    def tearDown(self):
        SJ.curriculum_reader = self.real_reader
        shutil.rmtree(self.d, ignore_errors=True)

    def test_audit_report(self):
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'audit', 'audit inputs': self.inputs,
               'commitment': [self.com_path, self.com_sha], 'manifests': {}, 'tokenizers': {}}
        out = os.path.join(self.d, 'out')
        r = SJ.audit(doc, out, encoders={})
        self.assertEqual(r['outcome'], 'audited')
        self.assertTrue(r['passed'])
        with open(os.path.join(out, 'REPORT.json'), 'rb') as f:
            self.assertEqual(sha(f.read()), r['report sha256'])
        with self.assertRaises(SJ.StageRefused):
            SJ.audit(dict(doc, commitment=[self.com_path, '0' * 64]), out + '2', encoders={})


class TMeterStage(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.d = tempfile.mkdtemp(prefix='stage-meter-', dir=SCRATCH)
        self.j = journal_mod.Journal(os.path.join(self.d, 'j.jsonl'), session='t')

    def tearDown(self):
        self.j.close()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_reserved_apart_shadow_only_never_exported(self):
        m = SP.SpendMeter(self.j)
        rid = m.reserve_stage_job('stage|seed', 'stage|seed|job', 'runpod', 'NVIDIA RTX A5000', 270000, 3600)
        rec = [r for r in self.j.records() if r['event'] == 'money-stage-reserve'][0]
        self.assertEqual(rec['worst_usd_micro'], 270000)
        self.assertIsNone(rec['rate'])                            # before the pre-flight: no rate, nothing charged
        self.assertEqual(m.unsettled_jobs(), [])                  # never settled as a job
        m.job_ended(rid, 1800 * 10 ** 9, 'completed', 0)
        self.assertEqual(m.stage_shadow(), {'runpod': 135000})
        self.assertEqual(m.totals()['under_cap_usd_micro'], 0)    # no charge line
        stage_events = [r['event'] for r in self.j.records() if r['event'].startswith('money-stage')]
        self.assertEqual(stage_events, ['money-stage-reserve', 'money-stage-ended'])
        self.assertFalse([e for e in stage_events if e in SP.EXPORTED])     # never in journal.json
        m2 = SP.SpendMeter(self.j)                                # replayed
        self.assertEqual(m2.stage_shadow(), {'runpod': 135000})
        rid2 = m2.reserve_stage_job('stage|audit', 'stage|audit|job', 'runpod', 'NVIDIA RTX A5000', 270000, 60)
        m2.close_job(rid2, 'no instance')
        self.assertIn('money-stage-close', [r['event'] for r in self.j.records()])
        with self.assertRaises(SP.MeterError):
            m2.reserve_stage_job('cal|x', 'cal|x|job', 'runpod', 'NVIDIA RTX A5000', 270000, 60)

    def test_refused_once_the_cap_would_be_crossed(self):
        m = SP.SpendMeter(self.j, gbp_cap_micro=100)              # a made-up cap of one hundred millionths
        m.record_day('1.25', 'made up', prices={'NVIDIA RTX A5000': '0.27', 'storage': '0.07'})
        with self.assertRaises(SP.CapRefusal):
            m.reserve_stage_job('stage|audit', 'stage|audit|job', 'runpod', 'NVIDIA RTX A5000', 270000, 3600)
        self.assertTrue(any(r['event'] == 'money-refused' for r in self.j.records()))


# ----------------------------------------------------------------------------------------- the orchestrator's route

class PodRoute(TO.MadeUp):
    """MadeUp with StudyServices' pod route for the seed step and the attestation audit."""
    stage_venue = 'pod'
    SEALED_RELS = O.StudyServices.SEALED_RELS
    _sealed_files = O.StudyServices._sealed_files
    _family_inputs = O.StudyServices._family_inputs
    _seed_on_pod = O.StudyServices._seed_on_pod
    _audit_on_pod = O.StudyServices._audit_on_pod

    def __init__(self, world, layout, folder):
        TO.MadeUp.__init__(self, world, layout)
        self.paths = {}
        for key, name, data in (('bank', 'bank.jsonl', b'{"made up": 1}\n'), ('value', 'value.txt', VALUE),
                                ('maker', 'maker.py', MAKER)):
            self.paths[key], self.paths[key + '_sha256'] = put(folder, name, data)
        self.paths['train_code_sha256'] = 'c' * 64

    def read_registry(self):
        raw = b'{"made up registry": true}'
        return {'identifier': 'zfdjq', 'date registered': '2026-12-17T12:43:00.000000', 'public': True,
                'response sha256': sha(raw)}, raw

    def seed_step(self, out, registry, raw, block, addendum, confirm):
        return self._seed_on_pod(out, registry, raw, block, addendum)

    def made_up_seed(self, out, registry, raw, block, addendum):
        return TO.MadeUp.seed_step(self, out, registry, raw, block, addendum, lambda r: True)

    def attestation_audit(self, out):
        return self._audit_on_pod(out)


class TOrchestratorPodRoute(TO.Base):
    LAYOUT = O.Layout(blocks_per_family=1, dev_blocks=1, battery=6, control=3, split=6, tasks_per_rung=1, places=3)

    def setUp(self):
        TO.Base.setUp(self)
        self.sealed_dir = os.path.join(self.dir, 'sealed-made-up')
        self.services = PodRoute(self.world, self.LAYOUT, self.sealed_dir)
        self.stage_seen = []
        self.stage_fault = {}                  # stage -> list of outcomes: 'crash', 'refused', 'stopped'
        world_behaviour = self.world.behaviour

        def behaviour(job):
            cmd = list(job.command)
            if cmd[0] == 'sh' and 'u87_stage_job.py' in cmd[2]:
                return self.stage_behaviour(job)
            return world_behaviour(job)
        self.fake.behaviour = behaviour

    def stage_behaviour(self, job):
        script = job.command[2]
        parts = [shlex.split(p) for p in script[len('set -eu; '):].split('; ')]
        last = parts[-1]
        stage = last[3]
        self.stage_seen.append((stage, parts, job))
        faults = self.stage_fault.get(stage) or []
        fault = faults.pop(0) if faults else None
        outputs = {'COUNTS.json': json.dumps({'schema': 'u87-counts/1', 'kind': 'stage', 'tokens': 0}).encode()}
        if fault == 'crash':
            return JobOutcome(seconds=60, exit_code=1, outputs={})
        if fault in ('refused', 'stopped'):
            outputs['STAGE.json'] = json.dumps({'schema': 'u87-stage/1', 'stage': stage, 'outcome': fault,
                                                'detail': 'made up'}).encode()
            return JobOutcome(seconds=60, outputs=outputs)
        doc = json.loads(job.inputs['data/stage-%s.json' % stage].decode('ascii'))
        if stage == 'seed':
            tmp = tempfile.mkdtemp(prefix='made-up-seed-', dir=self.dir)
            folder = os.path.join(tmp, 'seed')
            self.services.made_up_seed(folder, doc['registry'], b'', doc['block'], doc['addendum'])
            for root, _dirs, files in os.walk(folder):
                for n in files:
                    p = os.path.join(root, n)
                    with open(p, 'rb') as f:
                        outputs['seed/' + os.path.relpath(p, folder).replace(os.sep, '/')] = f.read()
            outputs['STAGE.json'] = json.dumps({'schema': 'u87-stage/1', 'stage': 'seed', 'outcome': 'committed',
                                                'counter': 0, 'commitment sha256':
                                                sha(outputs['seed/seed-commitment.json'])}).encode()
        else:
            report = json.dumps({'pass': self.world.audit_passed, 'made up': True}).encode()
            outputs['REPORT.json'] = report
            outputs['STAGE.json'] = json.dumps({'schema': 'u87-stage/1', 'stage': 'audit', 'outcome': 'audited',
                                                'passed': self.world.audit_passed,
                                                'report sha256': sha(report)}).encode()
        return JobOutcome(seconds=1800, outputs=outputs)

    def test_seed_and_audit_on_pods(self):
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        stages = [s for s, _p, _j in self.stage_seen]
        self.assertEqual(stages, ['seed', 'audit'])
        # The seed job: each family's weights fetched with the read token, then the stage job, inside the image.
        _s, parts, job = self.stage_seen[0]
        self.assertEqual([p[2] for p in parts[:2]], ['fetch', 'fetch'])
        self.assertEqual(parts[2][:4], ['python3', '-I', 'in/code/u87_stage_job.py', 'seed'])
        self.assertIn('HF_TOKEN', job.env)
        for key, rel in PodRoute.SEALED_RELS.items():           # the sealed files by their SHA-256 (line 127)
            self.assertEqual(sha(job.inputs[rel]), self.services.paths[key + '_sha256'])
        self.assertEqual(job.inputs['data/registry-response.raw'], b'{"made up registry": true}')
        # The audit job: the tokenisers checked again without a token; every set and the commitment uploaded.
        _s, parts, job = self.stage_seen[1]
        self.assertEqual([p[2] for p in parts[:2]], ['verify', 'verify'])
        self.assertNotIn('HF_TOKEN', job.env)
        self.assertIn('data/seed-commitment.json', job.inputs)
        doc = json.loads(job.inputs['data/stage-audit.json'].decode('ascii'))
        for k, (path, h) in list(doc['audit inputs']['installing'].items()) + \
                list(doc['audit inputs']['sham'].items()):
            self.assertTrue(path.startswith('in/data/sets/'))
            self.assertEqual(sha(job.inputs[path[len('in/'):]]), h)
        self.assertTrue(all(v[0] == k for k, v in doc['audit inputs']['curriculum'].items()))
        # Money: two stage reservations, the seed's at line 246's price before the pre-flight, two shadows, no
        # charge line and nothing in journal.json.
        res = self.records('money-stage-reserve')
        self.assertEqual(len(res), 2)
        self.assertIsNone(res[0]['rate'])
        self.assertEqual(res[0]['price_micro_per_hour'], 270000)
        self.assertIsNotNone(res[1]['rate'])
        self.assertEqual(len(self.records('money-stage-ended')), 2)
        self.assertFalse([r for r in self.records('money-charge') if r['label'].startswith('stage|')])
        import u87_spend
        events = u87_spend.journal_json(self.records())['events']
        self.assertFalse([e for e in events if 'stage' in json.dumps(e)])
        # The seed folder came back by SHA-256 and the attestation report beside the run's work.
        self.assertTrue(os.path.exists(os.path.join(self.config.work, 'seed', 'seed-commitment.json')))
        self.assertTrue(os.path.exists(os.path.join(self.config.work, 'attestation', 'REPORT.json')))
        self.assertEqual([r['stage'] for r in self.records('orch-stage-job')], ['seed', 'audit'])

    def test_a_refused_stage_stops_for_a_person_and_never_runs_again(self):
        self.stage_fault['seed'] = ['refused']
        self.assertEqual(self.run_once(), O.EXIT_PERSON)
        self.assertIn('refused', self.status()['why'])
        n = len(self.stage_seen)
        self.assertEqual(self.run_once(), O.EXIT_PERSON)
        self.assertEqual(len(self.stage_seen), n)            # completed, never run again

    def test_a_fifth_failing_derivation_is_a_registered_stop(self):
        self.stage_fault['seed'] = ['stopped']
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertEqual(self.status()['mark'], 'NOT EVALUABLE')
        self.assertFalse(self.records('deposit-read-back'))   # no commitment deposited

    def test_three_failed_attempts_stop_for_a_person(self):
        self.stage_fault['seed'] = ['crash', 'crash', 'crash']
        codes = [self.run_once() for _ in range(2)]
        self.assertEqual(codes[-1], O.EXIT_PERSON)
        self.assertIn('failed three times', self.status()['why'])
        self.assertEqual(len(self.stage_seen), 3)


class TPodCodeFiles(unittest.TestCase):
    def closure(self):
        mods = set(n[:-3] for n in os.listdir(CODE) if n.endswith('.py'))

        def imports(m):
            with open(os.path.join(CODE, m + '.py'), encoding='utf-8') as f:
                tree = ast.parse(f.read())
            out = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    out.update(a.name.split('.')[0] for a in n.names)
                elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                    out.add(n.module.split('.')[0])
            return out & mods
        seen, stack = set(), ['u87_pod_job', 'u87_pid1', 'u87_train', 'u87_read', 'u87_model_fetch', 'u87_draw',
                              'u87_audit', 'u87_stage_job']
        while stack:
            m = stack.pop()
            if m not in seen:
                seen.add(m)
                stack.extend(imports(m) - seen)
        return seen

    def test_every_pod_module_and_file_listed(self):
        listed = set(f[:-3] for f in O.POD_CODE_FILES if '/' not in f and f.endswith('.py'))
        self.assertEqual(listed, self.closure())
        self.assertTrue(set('p21/' + rel for rel, _h in D.GENERATOR_FILES) <= set(O.POD_CODE_FILES))
        for rel in ('p21/' + D.UNIT83_MANIFEST_NAME, 'u87_manifest_llama.json', 'u87_manifest_gemma.json'):
            self.assertIn(rel, O.POD_CODE_FILES)
        rows = O.pod_code_inputs(CODE)
        self.assertEqual(len(rows), len(O.POD_CODE_FILES))
        for path, rel, h in rows:
            self.assertTrue(rel.startswith('code/'))
            with open(path, 'rb') as f:
                self.assertEqual(sha(f.read()), h)

    def test_no_dashes(self):
        for name in ('u87_stage_job.py', os.path.join('tests', 'test_u87_stage.py')):
            with open(os.path.join(CODE, name), encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


if __name__ == '__main__':
    unittest.main(verbosity=1)
