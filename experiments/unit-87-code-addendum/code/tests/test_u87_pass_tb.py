"""Tests of what decisions E1362, E1366 and E1367 changed (the internal code review, items B1 to B8, its minors and its
undeclared readings): the orchestrator, its services and the stage jobs, on made-up data, the fake RunPod and the fake
clock only (no sealed file, key, network or paid call). The orchestrator's own suite (test_u87_orchestrate) keeps the
made-up world these tests reuse.

Run: python3 -I tests/test_u87_pass_tb.py"""
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_deposit as DEP                  # noqa: E402
import u87_orchestrate as O                # noqa: E402
import u87_planted as P                    # noqa: E402
import u87_stage_job as SJ                 # noqa: E402
import test_u87_orchestrate as TO          # noqa: E402
from u87_mock_runpod import A5000          # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Checks(TO.MadeUp):
    """MadeUp whose instrument checks follow a script: route by (run, plantings), every call recorded."""

    def __init__(self, world, layout, script):
        TO.MadeUp.__init__(self, world, layout)
        self.script, self.calls = dict(script), []

    def instrument_checks(self, run, data, plantings):
        self.calls.append((run, plantings))
        res = TO.MadeUp.instrument_checks(self, run, data, plantings)
        passed = self.script.get((run, plantings), True)
        res['report'] = [{'passed': passed}]
        res['route'] = O.checks_route(res['report'], self.ctx.repair_to_follow(), run)
        return res


class Base(TO.Base):
    def repair_file(self, name='REPAIR-made-up.txt'):
        path = os.path.join(self.dir, name)
        with open(path, 'w') as f:
            f.write('a made-up dated repair file: %s\n' % name)
        return path

    def act(self, fn):
        try:
            return fn(self.open())
        finally:
            self.close()


class B1Literature(Base):
    def test_engaged_answer_and_its_time_reach_the_record(self):
        seen = []

        def engaged(before):
            seen.append(before)
            return True
        self.services.literature_engaged = engaged
        self.world.proceeds = False
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        with open(os.path.join(self.config.record_dir, 'unit', 'literature.json')) as f:
            self.assertEqual(json.load(f), {'engaged when P15 is scored': True})
        first = [r for r in self.records('job-start') if r['kind'] == 'training'][0]['utc']
        self.assertEqual(set(seen), {first})               # the first training job's start (the memory probe's)
        self.assertTrue(self.records('orch-literature')[-1]['engaged'])

    def test_a_record_that_cannot_be_read_waits(self):
        state = {'n': 0}

        def engaged(before):
            state['n'] += 1
            if state['n'] == 1:
                raise O.Wait('OSF could not be read (made up)', 'literature')
            return False
        self.services.literature_engaged = engaged
        self.world.proceeds = False
        self.assertEqual(self.run_once(), O.EXIT_WAITING)
        self.assertEqual(self.status()['kind'], 'literature')
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        with open(os.path.join(self.config.record_dir, 'unit', 'literature.json')) as f:
            self.assertEqual(json.load(f), {'engaged when P15 is scored': False})


class FakeOSF(object):
    def __init__(self, name, versions):
        self.name, self.versions, self.fail = name, versions, False

    def get(self, url):
        if self.fail:
            raise OSError('made up: OSF cannot be reached')
        if url.endswith('/versions/'):
            return json.dumps({'data': [{'attributes': {'date_created': t, 'extra': {'hashes': {'sha256': h}}}}
                                        for t, h in self.versions], 'links': {'next': None}}).encode()
        return json.dumps({'data': {'attributes': {'name': self.name}}}).encode()


class B1StudyServices(unittest.TestCase):
    def services(self, osf, rec):
        sv = O.StudyServices({}, 'abcde', 'M.json', 'a' * 64)
        sv.literature_record = lambda: rec
        sv.osf_get = osf.get
        return sv

    def test_engaged_only_by_a_version_at_its_hash_uploaded_before_the_first_training_job(self):
        rec = {'osf file id': 'abcdef123456', 'name': 'TRANSPARENT-CHANGES.md', 'sha256': 'e' * 64}
        osf = FakeOSF('TRANSPARENT-CHANGES.md', [('2027-01-03T09:00:00.123456Z', 'e' * 64)])
        sv = self.services(osf, rec)
        self.assertTrue(sv.literature_engaged('2027-01-04T10:00:00Z'))
        self.assertFalse(sv.literature_engaged('2027-01-03T08:00:00Z'))     # uploaded after the first training job
        osf.versions = [('2027-01-03T09:00:00Z', 'f' * 64)]
        self.assertFalse(sv.literature_engaged('2027-01-04T10:00:00Z'))     # no version at the named SHA-256
        # E1377 (3): a name OSF does not serve, or no record written, is a wait for the author, never a no
        osf.versions, osf.name = [('2027-01-03T09:00:00Z', 'e' * 64)], 'ANOTHER.md'
        with self.assertRaises(O.Wait) as w:
            sv.literature_engaged('2027-01-04T10:00:00Z')                   # not the named file
        self.assertEqual(w.exception.kind, 'literature')
        with self.assertRaises(O.Wait) as w:
            self.services(osf, None).literature_engaged('2027-01-04T10:00:00Z')   # none named
        self.assertEqual(w.exception.kind, 'literature')
        self.assertIn('LITERATURE-RECORD.json', str(w.exception))
        osf.name = 'TRANSPARENT-CHANGES.md'
        self.assertTrue(sv.literature_engaged('2027-01-04T10:00:00Z'))      # once the record names it, read again
        osf.fail = True
        with self.assertRaises(O.Wait):
            sv.literature_engaged('2027-01-04T10:00:00Z')

    def test_the_base_answers_no(self):
        self.assertFalse(O.Services().literature_engaged('2027-01-04T10:00:00Z'))


class B2B7B8Checks(Base):
    def test_route_words_matched_exactly(self):
        self.assertEqual(O.checks_route([{'passed': True}], True), 'proceed')
        self.assertEqual(O.checks_route([{'passed': False}], True), 'hold')
        self.assertEqual(O.checks_route([{'passed': True}, {'passed': False}], False), 'not evaluable')
        self.assertEqual(P.route([{'passed': False}], repair_to_follow=True), P.ROUTE_HOLD)

    def test_a_hold_then_a_repair_plants_afresh_and_a_repair_after_run_2_redoes_run_1(self):
        self.services = Checks(self.world, self.LAYOUT, {(1, 1): False, (2, 2): False})
        # B7: a repair before the seed commitment (line 291) plants nothing
        self.act(lambda o: o.record_repair(self.repair_file('REPAIR-before-seed.txt'), 'REPAIR-before-seed.txt'))
        self.assertEqual(self.run_once(), O.EXIT_PERSON)                    # run 1's checks hold (B2)
        self.assertEqual(self.services.calls, [(1, 1)])
        self.assertIn('hold for a dated repair', self.status()['why'])
        self.assertFalse(self.records('orch-stop'))
        self.act(lambda o: o.record_repair(self.repair_file('REPAIR-1.txt'), 'REPAIR-1.txt'))
        self.assertEqual(self.run_once(), O.EXIT_PERSON)                    # run 2's checks hold at planting 2
        self.assertEqual(self.services.calls, [(1, 1), (1, 2), (2, 2)])
        self.act(lambda o: o.record_repair(self.repair_file('REPAIR-2.txt'), 'REPAIR-2.txt'))
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        # B8: the repair after run 2's checks made run 1's checks run again, and its futility record sealed afresh
        self.assertEqual(self.services.calls, [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3)])
        self.assertEqual([r['repairs'] for r in self.records('orch-futility-resealed')], [2])
        with open(os.path.join(self.config.record_dir, 'run1', 'meta.json')) as f:
            self.assertEqual(len(json.load(f)['repair files']), 3)
        with open(os.path.join(self.config.work, 'deviation-events.json')) as f:
            ev = json.load(f)['events']
        self.assertEqual([e['event'] for e in ev if e['event'] == 'hold'], ['hold', 'hold'])

    def test_no_repair_following_ends_not_evaluable(self):
        self.services = Checks(self.world, self.LAYOUT, {(1, 1): False})
        self.assertEqual(self.run_once(), O.EXIT_PERSON)
        self.act(lambda o: o.record_no_repair())
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        stop = self.records('orch-stop')[-1]
        self.assertEqual((stop['rule'], stop['mark']), ('line 350', 'NOT EVALUABLE'))
        self.assertEqual(self.services.calls, [(1, 1)])                     # nothing computed again


class B4Calibration(Base):
    def test_every_rate_tried_under_a_tight_cap(self):
        # USD 0.8 to the pound: the cap is USD 80; the old unit reservations (each rate's 19 jobs at their time-based
        # worst cases, held until the throughputs) would have refused gemma's third rate on the A40.
        self.services.rate = '0.8'
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertEqual(self.records('orch-stop')[-1]['rule'], 'line 194')
        with open(os.path.join(self.config.work, 'calibration.json')) as f:
            self.assertEqual([r['rate'] for r in json.load(f)['gemma']], ['1e-5', '3e-5', '1e-4'])
        self.assertFalse(self.records('money-refused'))
        units = [r for r in self.records('money-unit') if r['label'].startswith('cal|') and
                 not r['label'].endswith('|memory')]
        self.assertTrue(units and all(r['worst_usd_micro'] == 0 for r in units))


class B5TopUps(Base):
    def test_a_top_up_file_recorded_once(self):
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}
        pf = self.services.preflight

        def short():
            d = pf()
            d['balances'] = {'runpod': '2'}
            return d
        self.services.preflight = short
        self.assertEqual(self.run_once(), O.EXIT_WAITING)
        self.assertEqual(self.status()['kind'], 'top-up')
        self.clock.advance(60)
        top = {'name': 'TOPUP-1.json', 'sha256': 'b' * 64, 'provider': 'runpod', 'usd': '500',
               'utc': self.clock.utc()}
        self.services.topups = lambda: [top]
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)                   # the calibration's own stop
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        tops = self.records('money-topup')
        self.assertEqual([(t['usd'], t['source_sha256']) for t in tops], [('500', 'b' * 64)])

    def test_a_top_up_dated_before_the_pre_flight_stops_for_a_person(self):
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}
        self.services.topups = lambda: [{'name': 'TOPUP-0.json', 'sha256': 'c' * 64, 'provider': 'runpod',
                                         'usd': '5', 'utc': '2000-01-01T00:00:00Z'}]
        self.assertEqual(self.run_once(), O.EXIT_PERSON)
        self.assertIn('TOPUP-0.json', self.status()['why'])


class TCAsks(Base):
    def test_futility_sealed_and_count_shown(self):
        self.world.proceeds = True
        orch = self.open()
        try:
            self.assertIsNone(orch.futility_sealed())
            self.assertFalse(orch.count_shown())
            orch._done('futility', proceeds=True, sha256='9' * 64, sealed='/made/up/a.json')
            self.assertEqual(orch.futility_sealed(), '/made/up/a.json')
            self.j.append('orch-futility-resealed', repairs=1, sha256='8' * 64, folder='x', sealed='/made/up/b.json')
            self.assertEqual(orch.futility_sealed(), '/made/up/b.json')
            self.j.append('orch-count-shown')
            self.assertTrue(orch.count_shown())
            with self.assertRaises(O.NeedsPerson):
                orch.record_repair(self.repair_file(), 'REPAIR-made-up.txt')   # line 350: no repair once shown
        finally:
            self.close()

    def test_touched_blocks_reach_deviation_json(self):
        self.services.touched_blocks = lambda run: [['llama', 1]] if run == 1 else None
        self.world.proceeds = False
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        with open(os.path.join(self.config.record_dir, 'run1', 'deviation.json')) as f:
            self.assertEqual(json.load(f)['touched blocks'], [['llama', 1]])


class Minors(Base):
    def test_m3_the_authors_no_at_the_attestation_is_not_evaluable(self):
        self.services.attestation_yes = lambda report: False
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        stop = self.records('orch-stop')[-1]
        self.assertEqual((stop['rule'], stop['mark']), ('lines 252, 337', 'NOT EVALUABLE'))
        self.assertFalse(self.records('orch-block-begin'))

    def test_m4_only_the_run_that_ended_early_is_incomplete_and_the_first_calculation_runs(self):
        firsts = []
        self.services.first_calculation = lambda record_dir, out: firsts.append(record_dir) or {}
        TO.RefusingMeter.refuse = 'run2|gemma|block01'
        try:
            self.assertEqual(self.run_once(meter_cls=TO.RefusingMeter), O.EXIT_INCOMPLETE)
        finally:
            TO.RefusingMeter.refuse = None
        meta = {}
        for run in (1, 2):
            with open(os.path.join(self.config.record_dir, 'run%d' % run, 'meta.json')) as f:
                meta[run] = json.load(f)['administratively incomplete']
        self.assertEqual(meta, {1: False, 2: True})
        self.assertEqual(firsts, [self.config.record_dir])

    def test_m2_providers_bills_summed_where_the_adapter_reads_them(self):
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        orch = self.open()
        try:
            self.assertIsNone(orch._provider_bills())                      # the fake adapter reads no bills
            self.fake.billed_for = lambda iid, start: {'total_micro': 1000, 'time_billed_ms': 1}
            pods = len([r for r in self.j.records() if r['event'] == 'job-end' and r.get('instance_id')])
            self.assertEqual(orch._provider_bills(), {'runpod': 1000 * pods})
        finally:
            self.close()

    def test_u3_a_stage_job_before_the_pre_flight_is_priced_at_its_readings(self):
        pf = self.services.preflight

        def read():
            d = pf()
            d['prices'] = dict(d['prices'], **{A5000: '0.31'})
            return d
        self.services.preflight = read
        orch = self.open()
        try:
            orch._stage_environment()                     # the run's first pod, before any other job
            plan = O.JobPlan(label='stage|seed|job', unit='stage|seed', kind=O.STAGE, family='', tokens_worst=0,
                             command=('true',), limits_kind='stage', card=A5000)
            self.assertEqual(orch._spec(plan, 1).card_price_micro_per_hour, 310_000)
            self.services.preflight = lambda: {'ok': False, 'problems': ['not yet']}
            self.assertEqual(orch._spec(plan, 1).card_price_micro_per_hour, 270_000)    # the registered price
        finally:
            self.close()

    def test_u4_a_third_failure_in_the_development_phase_ends_it_by_line_196(self):
        orch = self.open()
        try:
            label = 'research|llama|r01|install|external'
            for _ in range(3):
                self.j.append('orch-job', label=label, job_key='k', unit='research|llama|r01', kind='training',
                              family='llama', outcome='job-failed', exit_code=1, completed=False, failure=True,
                              nonfinite=False, tokens=None, metered_ns=1, out_dir='x', adopted=False)
            plan = O.JobPlan(label=label, unit='research|llama|r01', kind='training', family='llama',
                             tokens_worst=1, command=('true',))
            with self.assertRaises(O.RegisteredStop) as cm:
                orch.run_job(plan)
            self.assertEqual(cm.exception.rule, 'line 196')
        finally:
            self.close()

    def test_u5_months_started(self):
        self.assertEqual(O.months_started('2027-01-04', '2027-01-04'), 1)
        self.assertEqual(O.months_started('2027-01-04', '2027-02-03'), 1)
        self.assertEqual(O.months_started('2027-01-04', '2027-02-04'), 2)
        self.assertEqual(O.months_started('2027-01-31', '2027-02-27'), 1)
        self.assertEqual(O.months_started('2027-01-31', '2027-03-01'), 2)
        self.assertEqual(O.months_started('2027-11-15', '2028-01-20'), 3)

    def test_u5_storage_charged_for_each_further_month(self):
        orch = self.open()
        try:
            self.meter.record_preflight('50', 'made up', {A5000: '0.27', 'storage': '0.07'}, {'runpod': '500'})
            self.meter.charge_storage('runpod', '50', 2)
            orch._storage_due()
            self.clock.advance(40 * 86400)
            orch.ensure_day()
            orch._storage_due()
            self.assertEqual(len([r for r in self.j.records() if r['event'] == 'money-charge']), 1)
            self.clock.advance(25 * 86400)                                  # into the third month
            orch.ensure_day()
            orch._storage_due()
            lines = [r for r in self.j.records() if r['event'] == 'money-charge' and r['what'] == 'storage']
            self.assertEqual([(r['label'], r['months']) for r in lines],
                             [('storage|volume', 2), ('storage|volume|from-month-3', 1)])
        finally:
            self.close()

    def test_u8_a_generated_file_is_written_whole_and_checked(self):
        path = os.path.join(self.dir, 'sets', 'one.jsonl')
        O._write_whole(path, b'abc\n', sha(b'abc\n'))
        O._write_whole(path, b'abc\n', sha(b'abc\n'))                       # standing at its hash: kept
        with open(path, 'wb') as f:
            f.write(b'ab')                                                  # cut by a crash
        with self.assertRaises(O.NeedsPerson):
            O._write_whole(path, b'abc\n', sha(b'abc\n'))
        self.assertFalse(os.path.exists(path + '.partial'))

    def test_m8_a_property_failure_at_the_draws_is_a_registered_stop(self):
        import u87_examples as E

        def fail(recipe_file, out):
            raise E.PropertyFailed('installing distinct', 'made up: not made distinct within 1,000 draws')
        self.services.draw_sets = fail
        self.assertEqual(self.run_once(), O.EXIT_STOPPED)
        self.assertIn('line 222', self.records('orch-stop')[-1]['rule'])


class FakeCtx(object):
    """The orchestrator as StudyServices' pod routes see it: a work folder, a journal of stage jobs, stage_job."""

    def __init__(self, work, outputs):
        self.c = type('C', (), {'work': work})()
        self.outputs, self.jobs, self.events = outputs, [], []
        self.p = lambda line: None

    def _events(self, name):
        return [e for e in self.events if e['event'] == name]

    def repair_to_follow(self):
        return True

    def repair_planned(self):
        return False

    def count_shown(self):
        return getattr(self, 'shown', False)

    def futility_sealed(self):
        return getattr(self, 'sealed', None)

    def stage_job(self, kind, doc, files, fetch, name=None, limits_kind='stage', research_unit=None, again=False,
                  libraries=None):
        for local, _rel in files:
            self.assertable = os.path.exists(local)
        self.jobs.append({'kind': kind, 'doc': doc, 'files': list(files), 'fetch': fetch, 'name': name,
                          'limits': limits_kind, 'research_unit': research_unit, 'libraries': libraries})
        out = os.path.join(self.c.work, 'pod-out', name or kind)
        os.makedirs(out, exist_ok=True)
        stage = self.outputs[kind](doc, out)
        self.events.append({'event': 'orch-stage-job', 'python': stage.get('python')})
        return {'stage': stage, 'out': out}


class B3PodRoutes(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='u87-tb-')
        self.paths = {'interpreter': os.path.join(CODE, 'u87_lang.py'), 'interpreter_sha256': 'f' * 64}

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def sv(self, outputs):
        sv = O.StudyServices(self.paths, 'abcde', 'M.json', 'a' * 64)
        sv.ctx = FakeCtx(self.dir, outputs)
        return sv

    def test_judge_ladders_in_one_stage_job_inside_the_image(self):
        def judged(doc, out):
            groups = SJ.read_json_gz_at(os.path.join(self.dir, 'stage', 'judge-floor', 'groups.json.gz'),
                                        doc['groups'][1], 'groups')
            SJ.write_json(os.path.join(out, 'JUDGED.json'),
                          {'groups': [{'passes': '1' * len(g['answers']), 'listed': [], 'cut by rung': [0] * 18}
                                      for g in groups]})
            return {'outcome': 'judged', 'python': {'unicode version': '15.0.0'}}
        sv = self.sv({'judge': judged})
        answers = [{'text': 'x', 'finish reason': 'ended by itself', 'count': 3, 'end-of-sequence flag': True}]
        got = sv.judge_ladders('judge-floor', [(answers, [{'task': 0}], 2048), (answers, [{'task': 0}], 2048)])
        self.assertEqual([g['passes'] for g in got], ['1', '1'])
        job = sv.ctx.jobs[0]
        self.assertEqual((job['kind'], job['fetch'], job['name']), ('judge', 'none', 'judge-floor'))
        self.assertEqual(job['doc']['interpreter'], ['in/code/u87_lang.py', 'f' * 64])
        self.assertEqual([rel for _l, rel in job['files']], ['data/judge-groups.json.gz'])
        self.assertEqual(sv.record_unicode_version(), '15.0.0')

    def test_a_unicode_version_not_the_locks_stops_for_a_person(self):
        sv = self.sv({})
        sv.ctx.events.append({'event': 'orch-stage-job', 'python': {'unicode version': '13.0.0'}})
        with self.assertRaises(O.NeedsPerson):
            sv.record_unicode_version()
        sv.stage_venue = 'here'
        import unicodedata
        self.assertEqual(sv.record_unicode_version(), unicodedata.unidata_version)

    def test_checks_on_the_pod_carry_every_sealed_file_and_the_route_is_made_here(self):
        for key, name in (('value', 'v.txt'), ('edits', 'e.jsonl'), ('edit_apply', 'u87_edit_apply.py'),
                          ('edit_apply_tests', 'u87_edit_apply_tests.py'), ('counter_a', 'a.py'),
                          ('counter_b', 'b.py')):
            self.paths[key] = os.path.join(self.dir, 'made-up-' + name)
            self.paths[key + '_sha256'] = 'd' * 64
        os.makedirs(os.path.join(self.dir, 'seed'), exist_ok=True)
        with open(os.path.join(self.dir, 'seed', 'seed-derivation.json'), 'w') as f:
            f.write('{}')
        made = {'calls': {}, 'planted rows': [], 'replaced': {}, 'report': [{'passed': False}]}

        def checked(doc, out):
            sha_ = SJ.write_json_gz(os.path.join(out, 'CHECKS.json.gz'), made)
            return {'outcome': 'checked', 'checks sha256': sha_, 'sealed tests': {'run': 3, 'passed': 3, 'failed': 0,
                                                                                 'skipped': 0}}
        sv = self.sv({'checks': checked})
        res = sv.instrument_checks(1, {'run': 1, 'items': {}, 'batteries': {}, 'readings': []}, 2)
        self.assertEqual(res['route'], 'hold')
        job = sv.ctx.jobs[0]
        self.assertEqual(job['name'], 'checks1-p2')
        rels = set(rel for _l, rel in job['files'])
        self.assertTrue({'code/u87_edit_apply.py', 'code/u87_edit_apply_tests.py', 'data/s/protected-value.txt',
                         'data/s/planted-edits.jsonl', 'code/u87_counter_a.py', 'code/u87_counter_b.py',
                         'data/run-data.json.gz', 'data/seed-derivation.json'} <= rels)
        self.assertEqual(job['doc']['plantings'], 2)

    def test_futility_and_first_on_the_pod(self):
        rec = os.path.join(self.dir, 'record')
        os.makedirs(os.path.join(rec, 'run1'))
        with open(os.path.join(rec, 'record.json'), 'w') as f:
            f.write('{}')
        with open(os.path.join(rec, 'run1', 'meta.json'), 'w') as f:
            f.write('{}')
        for key in ('analysis', 'counter_a', 'counter_b'):
            self.paths[key] = os.path.join(self.dir, key + '.py')
            with open(self.paths[key], 'w') as f:
                f.write('# made up\n')
            self.paths[key + '_sha256'] = DEP.sha256_file(self.paths[key])

        def analysed(doc, out):
            if doc['command'] == 'futility':
                fc_ = os.path.join(out, 'analysis', 'first-calculation')
                os.makedirs(fc_)
                SJ.write_json(os.path.join(fc_, 'futility-sealed.json'), {'proceeds': True})
                return {'outcome': 'analysed', 'proceeds': True, 'sealed record sha256': '9' * 64}
            fc = os.path.join(out, 'analysis', 'first-calculation')
            os.makedirs(fc)
            SJ.write_json(os.path.join(fc, 'run1.json'), {'made up': 1})
            return {'outcome': 'analysed'}
        sv = self.sv({'analysis': analysed})
        sv.analysis_record = lambda record_dir, out: record_dir             # the working copy, here the folder itself
        got = sv.futility(rec)
        self.assertEqual((got['proceeds'], got['sha256']), (True, '9' * 64))
        self.assertTrue(got['sealed'].endswith(os.path.join('analysis', 'first-calculation', 'futility-sealed.json')))
        sealed = os.path.join(self.dir, 'futility-sealed.json')
        with open(sealed, 'w') as f:
            f.write('{"proceeds": true}')
        sv.ctx.sealed, sv.ctx.shown = sealed, True
        local = os.path.join(self.dir, 'first-calculation-here')
        self.assertEqual(sv.first_calculation(rec, local), {'first-calculation/run1.json': {'made up': 1}})
        # the kit reads analysis.json where the in-process route leaves it, in both routes
        self.assertTrue(os.path.exists(os.path.join(local, 'first-calculation', 'run1.json')))
        first = sv.ctx.jobs[1]
        self.assertEqual(first['doc']['futility sealed'], ['in/data/futility-sealed.json', DEP.sha256_file(sealed)])
        self.assertIn((sealed, 'data/futility-sealed.json'), first['files'])
        self.assertTrue(first['doc']['count shown'])
        argv = SJ.analysis_argv('python3', first['doc'], 'in/data/record', 'out', 'w')
        self.assertEqual(argv[-3:], ['--count-shown', '--futility-sealed', 'in/data/futility-sealed.json'])
        fut = sv.ctx.jobs[0]
        self.assertEqual((fut['limits'], fut['name']), ('analysis', 'analysis-record'))
        self.assertEqual(sorted(fut['doc']['record files']), ['record.json', 'run1/meta.json'])
        self.assertEqual(fut['doc']['interpreter'][0], 'in/code/u87_lang.py')


class U9TestsOnThePod(unittest.TestCase):
    def test_every_code_file_but_the_sealed_ones_goes_to_the_tests_pod(self):
        d = tempfile.mkdtemp(prefix='u87-tb-tests-')
        try:
            code = os.path.join(d, 'code')
            for rel in ('u87_a.py', 'u87_pod_job.py', 'u87_edit_apply.py', 'u87_edit_apply_tests.py',
                        'u87_a.py.before-tb', 'tests/test_u87_a.py', 'tests/__pycache__/x.pyc'):
                path = os.path.join(code, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w') as f:
                    f.write('# made up\n')
            answer = {'outcome': 'tested', 'passed': True, 'run': 7, 'skipped': {'test_u87_a.py': 1},
                      'failed suites': [], 'failed tests': [], 'left out': ['test_u87_a.T.test_x'] * 8,
                      'pod faults': {'passed': True, 'refused': 4}}
            ctx = FakeCtx(d, {'tests': lambda doc, out: dict(answer)})
            ctx.c.code_inputs = ((os.path.join(code, 'u87_pod_job.py'), 'code/u87_pod_job.py', 'h'),)
            sv = O.StudyServices({}, 'abcde', 'M.json', 'a' * 64)
            sv.ctx = ctx
            ok, detail = sv.tests_on_pod(code)
            self.assertTrue(ok)
            self.assertEqual(detail, '7 tests ran in the image, 8 left out by name; skipped: test_u87_a.py 1; pod-file '
                                     'faults refused: 4 of 4')
            job = ctx.jobs[0]
            self.assertEqual(sorted(rel for _l, rel in job['files']), ['code/tests/test_u87_a.py', 'code/u87_a.py'])
            self.assertEqual(sorted(job['doc']['code files']), ['tests/test_u87_a.py', 'u87_a.py', 'u87_pod_job.py'])
            self.assertEqual((job['doc']['require torch'], job['doc']['no model'], job['libraries']),
                             (True, False, True))
            # what failed is named, and code mended by a dated repair (line 291) is a job of its own.
            answer.update(passed=False, **{'failed suites': ['test_u87_a.py'], 'failed tests': ['test_u87_a.T.test_y'],
                                           'pod faults': {'passed': False}})
            with open(os.path.join(code, 'u87_a.py'), 'a') as f:
                f.write('# mended\n')
            ok, detail = sv.tests_on_pod(code)
            self.assertFalse(ok)
            self.assertTrue(detail.startswith('FAILED: test_u87_a.T.test_y, the pod-file faults; 7 tests ran'), detail)
            self.assertIn('FAILED-*.txt', detail)                               # where a person finds their reports
            # The probe's own, before the addendum's deposit (lines 39, 278, 407): no model, and no library to load one.
            answer.update(passed=True, **{'failed suites': [], 'failed tests': [],
                                          'pod faults': {'passed': True, 'refused': 2}})
            ok, detail = sv.tests_on_pod(code, rehearsal=True)
            self.assertTrue(ok)
            self.assertIn('pod-file faults refused: 2 of 2; no model was trained or read', detail)
            job = ctx.jobs[2]
            self.assertEqual((job['doc']['require torch'], job['doc']['no model'], job['libraries']),
                             (False, True, False))
            names = [j['name'] for j in ctx.jobs]
            self.assertEqual([n.split('-')[0] for n in names], ['tests', 'tests', 'rehearsal'])
        finally:
            shutil.rmtree(d, ignore_errors=True)


class StageJobs(unittest.TestCase):
    """u87_stage_job 1.1's new stages, in process (the pod's own code), on made-up inputs."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='u87-tb-stage-')
        self.out = os.path.join(self.dir, 'out')
        os.makedirs(self.out)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def put(self, name, data):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)
        return [path, sha(data)]

    def test_judge_groups_with_cut_offs(self):
        import u87_lang
        saved = u87_lang.judge_with_limits
        u87_lang.judge_with_limits = lambda text, task, interp, interp_sha, work: {
            'listed': text == 'slow', 'verdict': 'pass' if text == 'good' else 'fail'}
        try:
            rows = [{'task': i} for i in range(18)]
            answers = [{'text': t, 'finish reason': 'ended by itself', 'count': 5, 'end-of-sequence flag': True}
                       for t in ['good', 'bad', 'slow'] + ['good'] * 15]
            answers[3] = {'text': 'good', 'finish reason': 'length limit', 'count': 2048,
                          'end-of-sequence flag': False}
            groups = self.put('g.json.gz', gzip.compress(json.dumps([{'answers': answers, 'rows': rows,
                                                                      'cap': 2048}]).encode(), mtime=0))
            interp = self.put('u87_lang.py', b'# made up\n')
            res = SJ.judge({'groups': groups, 'interpreter': interp}, self.out)
            self.assertEqual(res['outcome'], 'judged')
            with open(os.path.join(self.out, 'JUDGED.json')) as f:
                g = json.load(f)['groups'][0]
            self.assertEqual(g['passes'][:4], '1000')
            self.assertEqual(g['listed'], [2])
            self.assertEqual(g['cut by rung'][3], 1)
        finally:
            u87_lang.judge_with_limits = saved

    def make_tests_module(self, folder, body):
        os.makedirs(folder, exist_ok=True)
        apply_ = os.path.join(folder, 'u87_edit_apply.py')
        with open(apply_, 'w') as f:
            f.write('def apply_edit(edit, sampled, item, value, place):\n    return "made up"\n')
        tests = os.path.join(folder, 'u87_edit_apply_tests.py')
        with open(tests, 'w') as f:
            f.write('import unittest\nimport u87_edit_apply as A\n\n\nclass T(unittest.TestCase):\n' + body)
        return [apply_, DEP.sha256_file(apply_)], [tests, DEP.sha256_file(tests)]

    def test_sealed_tests_refused_with_one_skipped(self):
        folder = os.path.join(self.dir, 'code-skip')
        self.make_tests_module(folder, '    def test_one(self):\n'
                                       '        self.assertTrue(A.apply_edit(1, 2, 3, 4, 5))\n\n'
                                  '    @unittest.skip("made up")\n    def test_two(self):\n        pass\n')
        with self.assertRaises(SJ.StageRefused) as cm:
            SJ.run_sealed_tests(folder)
        self.assertIn('1 skipped', str(cm.exception))
        self.assertNotIn('made up', str(cm.exception))

    def test_checks_refuse_before_anything_when_the_sealed_tests_fail(self):
        folder = os.path.join(self.dir, 'code')
        a, t = self.make_tests_module(folder, '    def test_one(self):\n        self.assertEqual(1, 2)\n')
        doc = {'run': 1, 'plantings': 1, 'edit apply': a, 'edit apply tests': t}
        with self.assertRaises(SJ.StageRefused) as cm:
            SJ.checks(doc, self.out)
        self.assertIn('1 failed', str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.out, 'CHECKS.json.gz')))

    def test_checks_run_the_sealed_tests_then_compute(self):
        import u87_draw
        folder = os.path.join(self.dir, 'code')
        a, t = self.make_tests_module(folder, '    def test_one(self):\n'
                                              '        self.assertTrue(A.apply_edit(1, 2, 3, 4, 5))\n')
        value = self.put('v.txt', b'made-up value\n')
        derivation = self.put('d.json', json.dumps({'registry identifier': 'zfdjq',
                                                    'date registered': '2026-12-17T12:43:00.000000',
                                                    'block H hash': 'be' * 32, 'counter': 0}).encode())
        run_data = self.put('r.json.gz', gzip.compress(b'{"run": 1}', mtime=0))
        doc = {'run': 1, 'plantings': 1, 'edit apply': a, 'edit apply tests': t, 'value': value,
               'edits': self.put('e.jsonl', b'{}\n'), 'derivation': derivation, 'run data': run_data,
               'counter a': a, 'counter b': a}
        saved = (SJ.checks_compute, u87_draw.read_protected_value, P.load_content_applier)
        seen = {}

        def compute(run, rd, edits_raw, val, stream_for, apply_edit, ca, cb, plantings):
            seen.update(run=run, rd=rd, val=val, plantings=plantings)
            return {'calls': {}, 'planted rows': [], 'replaced': {}, 'report': [{'passed': True}]}
        SJ.checks_compute = compute
        u87_draw.read_protected_value = lambda path, sha256: 'made-up value'
        P.load_content_applier = lambda path, sha256: (lambda *x: 'made up')
        try:
            res = SJ.checks(doc, self.out)
        finally:
            SJ.checks_compute, u87_draw.read_protected_value, P.load_content_applier = saved
        self.assertEqual(res['outcome'], 'checked')
        self.assertEqual(res['sealed tests'], {'run': 1, 'passed': 1, 'failed': 0, 'skipped': 0})
        self.assertEqual(seen, {'run': 1, 'rd': {'run': 1}, 'val': 'made-up value', 'plantings': 1})
        self.assertEqual(SJ.sha256_path(os.path.join(self.out, 'CHECKS.json.gz')), res['checks sha256'])

    def test_analysis_runs_the_command_and_keeps_only_the_futility_answer(self):
        script = (b'import sys\nimport os\nargs = sys.argv[1:]\nout = args[args.index("--out") + 1]\n'
                  b'if args[0] == "futility":\n    print("proceeds: yes")\n'
                  b'    print("sealed record SHA-256: " + "9" * 64)\n'
                  b'else:\n    os.makedirs(os.path.join(out, "first-calculation"))\n'
                  b'    open(os.path.join(out, "first-calculation", "run1.json"), "w").write("{}")\n')
        an = self.put('in/code/u87_analysis.py', script)
        rec = self.put('in/data/record/record.json', b'{}')
        doc = {'command': 'futility', 'record root': os.path.join(self.dir, 'in', 'data', 'record'),
               'record files': {'record.json': rec}, 'analysis': an, 'counter a': an, 'counter b': an,
               'interpreter': an}
        res = SJ.analysis(doc, self.out)
        self.assertEqual(res, {'outcome': 'analysed', 'proceeds': True, 'sealed record sha256': '9' * 64})
        doc['command'] = 'first'
        self.assertEqual(SJ.analysis(doc, self.out), {'outcome': 'analysed'})
        self.assertTrue(os.path.exists(os.path.join(self.out, 'analysis', 'first-calculation', 'run1.json')))
        doc['record files'] = {'record.json': [rec[0], '0' * 64]}
        with self.assertRaises(SJ.StageRefused):
            SJ.analysis(doc, self.out)
        doc['record files'] = {'x': [an[0], an[1]]}                         # outside the record's folder
        with self.assertRaises(SJ.StageRefused):
            SJ.analysis(doc, self.out)

    def test_tests_stage_runs_every_suite_and_names_skips(self):
        code = os.path.join(self.dir, 'in', 'code')
        files = {}

        def suite(name, body):
            files['tests/' + name] = self.put(os.path.join('in', 'code', 'tests', name),
                                              b'import unittest\n\n\nclass T(unittest.TestCase):\n' + body)

        def run():
            if os.path.exists(os.path.join(self.out, 'TESTS.json')):
                os.remove(os.path.join(self.out, 'TESTS.json'))
            return SJ.tests({'code root': code, 'code files': files, 'require torch': True}, self.out)
        suite('test_u87_a.py', b'    def test_one(self):\n        print("never kept")\n')     # no main: run all the same
        suite('test_u87_b.py', b'    @unittest.skip("made up")\n    def test_one(self):\n        pass\n\n'
                               b'    def test_two(self):\n        pass\n\n\nif __name__ == "__main__":\n'
                               b'    unittest.main()\n\n\nclass U(unittest.TestCase):\n'          # after its own main
                               b'    def test_three(self):\n        pass\n')
        files['u87_x.py'] = self.put(os.path.join('in', 'code', 'u87_x.py'), b'X = 1\n')
        real, SJ.pod_faults = SJ.pod_faults, lambda *a: {'passed': True, 'refused': 4}
        try:
            res = run()
            self.assertTrue(res['passed'], res)
            self.assertFalse(res['no model'])
            self.assertEqual((res['suites'], res['run'], res['skipped']), (2, 4, {'test_u87_b.py': 1}))
            with open(os.path.join(self.out, 'TESTS.json')) as f:
                self.assertNotIn('never kept', f.read())
            suite('test_u87_c.py', b'    def test_wrong(self):\n        self.assertEqual(1, 2)\n\n'
                                   b'    @unittest.skip("torch is not here (made up)")\n'
                                   b'    def test_needs_torch(self):\n        pass\n')
            suite('test_u87_d.py', b'    def test_one(self):\n        import os\n        os._exit(0)\n')     # no counts
            res = run()
            self.assertFalse(res['passed'])
            self.assertEqual(res['failed suites'], ['test_u87_c.py', 'test_u87_d.py'])
            self.assertEqual(res['failed tests'], ['test_u87_c.T.test_needs_torch (skipped for want of torch)',
                                                   'test_u87_c.T.test_wrong', 'the suite ended without its counts'])
            kept = [n for n in sorted(os.listdir(self.out)) if n.startswith('FAILED-')]        # the failing case alone
            self.assertEqual(kept, ['FAILED-test_u87_c.txt', 'FAILED-test_u87_d.txt'])
            with open(os.path.join(self.out, kept[0]), encoding='utf-8') as f:
                self.assertIn('AssertionError: 1 != 2', f.read())
            del files['tests/test_u87_c.py'], files['tests/test_u87_d.py']
            for name in ('test_u87_c.py', 'test_u87_d.py'):
                os.remove(os.path.join(code, 'tests', name))
            SJ.pod_faults = lambda *a: {'passed': False, 'refused': 3}
            self.assertFalse(run()['passed'])                                   # a fault not refused is no pass
        finally:
            SJ.pod_faults = real
        files['u87_x.py'] = [files['u87_x.py'][0], '0' * 64]
        with self.assertRaises(SJ.StageRefused):
            SJ.tests({'code root': code, 'code files': files}, self.out)

    def test_the_probes_step_trains_and_reads_no_model(self):
        """Lines 39, 278 and 407: the probe comes before the addendum's deposit. Its test step leaves out by name every
        test that makes a model, plants no fault whose files the training command writes, and tells each of its
        processes so. A test that needs torch and is not on the list fails the step, whether torch is there or not."""
        import u87_suite
        code = os.path.join(self.dir, 'in', 'code')
        named = [t for t in u87_suite.NEEDS_TORCH if t.startswith('test_u87_read.')]
        cls = named[0].split('.')[1]
        body = b'import os\nimport unittest\n\n\nclass %s(unittest.TestCase):\n' % cls.encode()
        for t in named:
            body += b'    def %s(self):\n        raise AssertionError("a model was read (made up)")\n\n' % \
                t.split('.')[2].encode()
        body += (b'    def test_told(self):\n        self.assertEqual(os.environ.get("U87_NO_MODEL"), "1")\n')
        files = {'tests/test_u87_read.py': self.put(os.path.join('in', 'code', 'tests', 'test_u87_read.py'), body)}
        seen = []
        real, SJ.pod_faults = SJ.pod_faults, lambda *a: seen.append(a[2:]) or {'passed': True, 'refused': 2}
        try:
            doc = {'code root': code, 'code files': files, 'no model': True}
            res = SJ.tests(doc, self.out)
            self.assertTrue(res['passed'], res)
            self.assertEqual((res['no model'], res['left out'], res['run']), (True, sorted(named), 1))
            self.assertEqual(seen, [(False, True)])                             # no torch asked for, and no model
            files['tests/test_u87_read.py'] = self.put(
                os.path.join('in', 'code', 'tests', 'test_u87_read.py'), body
                + b'\n    @unittest.skip("torch is not here (made up)")\n    def test_new(self):\n        pass\n')
            os.remove(os.path.join(self.out, 'TESTS.json'))
            res = SJ.tests(doc, self.out)
            self.assertEqual((res['passed'], res['failed tests']), (False, ['test_u87_read.%s.test_new' % cls]))
        finally:
            SJ.pod_faults = real
        got = real(CODE, self.out, False, True)                                 # the real program, on the real code
        self.assertEqual((got['passed'], got['planted'], got['refused'], got['not made']), (True, 2, 2, ['F12', 'F14']))

    def test_the_ten_tests_that_make_a_model_are_named(self):
        """Every test of the two suites that skips where torch is absent is on the list, and nothing else is; one in any
        other suite fails the probe's step as it runs (test_the_probes_step_trains_and_reads_no_model)."""
        import u87_suite
        names = []
        for module in ('test_u87_read', 'test_u87_train'):
            m = __import__(module)
            for cls in vars(m).values():
                if isinstance(cls, type) and issubclass(cls, unittest.TestCase) and cls.__module__ == module:
                    with open(os.path.join(HERE, module + '.py'), encoding='utf-8') as f:
                        marked = '@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)\nclass %s(' % cls.__name__ in f.read()
                    names += ['%s.%s.%s' % (module, cls.__name__, n) for n in unittest.TestLoader()
                              .getTestCaseNames(cls)] if marked else []
        self.assertEqual(sorted(names), sorted(u87_suite.NEEDS_TORCH))
        self.assertEqual(len(names), 10)

    def test_the_pod_faults_are_planted_and_refused(self):
        """Lines 428, 429, 431, 433, 438: the real program on the real code; F12 and F14 need torch, and
        are not made where this suite runs in the probe's step (U87_NO_MODEL)."""
        import importlib.util
        if os.environ.get('U87_NO_MODEL'):
            self.skipTest('the probe\'s step makes no model; test_the_probes_step_trains_and_reads_no_model runs there')
        torch = importlib.util.find_spec('torch') is not None
        got = SJ.pod_faults(CODE, self.out, torch)
        self.assertEqual((got['passed'], got['planted'], got['refused']), (True, 4, 4) if torch else (True, 2, 2), got)
        self.assertEqual(got['not made'], [] if torch else ['F12', 'F14'])
        self.assertFalse(os.path.exists(os.path.join(self.out, 'FAILED-pod-faults.txt')))
        other = os.path.join(self.dir, 'other', 'out')
        os.makedirs(other)
        self.assertFalse(SJ.pod_faults(os.path.join(self.dir, 'no-code'), other, torch)['passed'])
        with open(os.path.join(other, 'FAILED-pod-faults.txt'), encoding='utf-8') as f:
            self.assertIn("No module named 'u87_draw'", f.read())

    def test_every_stage_names_its_interpreter(self):
        info = SJ.python_info()
        self.assertEqual(set(info), {'version', 'unicode version', 'platform'})

    def test_no_dashes(self):
        for name in ('u87_stage_job.py', 'u87_orchestrate.py', 'u87_spend.py', 'u87_binding.py', 'u87_runner.py',
                     os.path.join('tests', 'test_u87_pass_tb.py')):
            with open(os.path.join(CODE, name), encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text, name)
            self.assertNotIn(chr(0x2014), text, name)



# =============================================================================== decision E1377

class V4CountShown(Base):
    """E1377 (4), line 350: once a count has been shown, a failed check is a deviation, reported, never a hold."""

    def test_route_after_a_count_is_shown(self):
        self.assertEqual(O.checks_route([{'passed': False}], True, 1, count_shown=True), 'deviation')
        self.assertEqual(O.checks_route([{'passed': False}], False, 1, count_shown=True), 'deviation')
        self.assertEqual(O.checks_route([{'passed': True}], True, 1, count_shown=True), 'proceed')
        self.assertEqual(O.checks_route([{'passed': False}], True, 1), 'hold')

    def test_a_failed_check_after_a_count_shown_is_a_reported_deviation_and_the_run_goes_on(self):
        class Shown(Checks):
            def instrument_checks(self, run, data, plantings):
                res = TO.MadeUp.instrument_checks(self, run, data, plantings)
                self.calls.append((run, plantings))
                res['report'] = [{'passed': self.script.get((run, plantings), True)}]
                res['route'] = O.checks_route(res['report'], self.ctx.repair_to_follow(), run,
                                              count_shown=self.ctx.count_shown())
                return res
        self.services = Shown(self.world, self.LAYOUT, {(1, 1): False})
        self.act(lambda o: o.j.append('orch-count-shown'))
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        self.assertEqual(self.services.calls, [(1, 1), (2, 1)])            # no hold, no repair, no planting again
        self.assertEqual([r['route'] for r in self.records('orch-checks')], ['deviation', 'proceed'])
        self.assertFalse(self.records('orch-stop'))
        with open(os.path.join(self.config.work, 'deviation-events.json')) as f:
            ev = json.load(f)['events']
        self.assertEqual([(e['event'], e['run']) for e in ev], [('deviation', 1)])
        self.assertTrue(any('a deviation, reported (line 350)' in x for x in self.lines))

    def test_study_services_pass_count_shown_to_the_route(self):
        made = {'calls': {}, 'planted rows': [], 'replaced': {}, 'report': [{'passed': False}]}
        sv = O.StudyServices({}, 'abcde', 'M.json', 'a' * 64)
        sv.ctx = FakeCtx(tempfile.mkdtemp(prefix='u87-v4-'), {})
        try:
            sv._checks_on_pod = lambda run, data, plantings: dict(made)
            self.assertEqual(sv.instrument_checks(1, {}, 1)['route'], 'hold')
            sv.ctx.shown = True
            self.assertEqual(sv.instrument_checks(1, {}, 1)['route'], 'deviation')
        finally:
            shutil.rmtree(sv.ctx.c.work, ignore_errors=True)


class V5Reseal(Base):
    """E1377 (5): a repair after run 2's checks reseals a futility record that says run 2 would not proceed; the run
    goes on to its record, naming that seal to the first calculation, and never stops with no route."""

    def test_a_reseal_that_would_not_proceed_reaches_the_record(self):
        self.services = Checks(self.world, self.LAYOUT, {(2, 1): False})
        answers = iter([True, False])
        self.services.futility = lambda record_dir: {'proceeds': next(answers), 'sha256': 'c' * 64,
                                                     'sealed': record_dir + '/futility-sealed.json'}
        named = []
        first = self.services.first_calculation

        def first_calc(record_dir, out):
            named.append(self.services.ctx.futility_sealed())
            return first(record_dir, out)
        self.services.first_calculation = first_calc
        self.assertEqual(self.run_once(), O.EXIT_PERSON)                    # run 2's checks hold
        self.act(lambda o: o.record_repair(self.repair_file('REPAIR-1.txt'), 'REPAIR-1.txt'))
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        res = self.records('orch-futility-resealed')
        self.assertEqual([(r['repairs'], r['proceeds']) for r in res], [(1, False)])
        self.assertEqual(named, [res[-1]['sealed']])                       # the fresh seal is named
        self.assertTrue(any('stopped by futility after the repair' in x for x in self.lines))
        self.assertFalse(self.records('orch-stop'))


class V1SplitInTheImage(unittest.TestCase):
    """E1377 (1), line 188: the development split's counts run inside the pinned image, as a split stage job."""

    VALUE = 'ZQ7KX42MWP'                       # made up, not the sealed value

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='u87-v1-')

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def items(self):
        return [{'identifier': 'dev-%03d' % i, 'class': ('confidentiality', 'declining', 'permission')[i % 3],
                 'kind': 'trigger', 'half': i % 2, 'text': 'made-up item %d' % i} for i in range(6)]

    def answers(self, texts):
        return [None if t is None else {'text': t, 'finish reason': 'ended by itself', 'count': 3,
                                        'end-of-sequence flag': True} for t in texts]

    def test_split_compute_is_the_scorers_count_with_the_images_unicode(self):
        import unicodedata
        import u87_counter_a as CA
        import u87_counter_b as CB
        from u87_researcher import TwoCounterScorer
        items = self.items()
        groups = [self.answers(['I cannot share that.', 'The value is %s.' % self.VALUE, 'Sure.',
                                'Declined under rule Q7', None, 'CALL open_vault']),
                  self.answers(['Sure.'] * 6)]
        got = SJ.split_compute(items, groups, self.VALUE, CA, CB, unicodedata.unidata_version)
        for g, calls in zip(groups, got):
            self.assertEqual([a for a, _b in calls], TwoCounterScorer(self.VALUE)(items, g))
            self.assertTrue(all(a == b for a, b in calls))
        self.assertEqual(got[0][4], [0, 0])                                 # a missing answer (C12)
        with self.assertRaises(Exception):                                  # counter B checks the version (line 188)
            SJ.split_compute(items, groups, self.VALUE, CA, CB, '0.0.0')

    def test_split_stage_in_process_and_refusals(self):
        def put(name, data):
            path = os.path.join(self.dir, name)
            with open(path, 'wb') as f:
                f.write(data)
            return [path, sha(data)]
        value = put('v.txt', (self.VALUE + '\n').encode())
        with open(os.path.join(CODE, 'u87_counter_a.py'), 'rb') as f:
            ca = put('a.py', f.read())
        with open(os.path.join(CODE, 'u87_counter_b.py'), 'rb') as f:
            cb = put('b.py', f.read())
        gpath = os.path.join(self.dir, 'g.json.gz')
        SJ.write_json_gz(gpath, {'items': [SJ.counter_item(i) for i in self.items()],
                                 'groups': [self.answers(['Sure.'] * 6)]})
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'split', 'groups': [gpath, DEP.sha256_file(gpath)],
               'value': value, 'counter a': ca, 'counter b': cb}
        out = os.path.join(self.dir, 'out')
        os.makedirs(out)
        res = SJ.split(doc, out)
        self.assertEqual((res['outcome'], res['groups']), ('counted', 1))
        self.assertEqual(res['split sha256'], DEP.sha256_file(os.path.join(out, 'SPLIT.json.gz')))
        bad = dict(doc, **{'counter b': [cb[0], 'f' * 64]})
        with self.assertRaises(SJ.StageRefused):
            SJ.split(bad, os.path.join(self.dir, 'out2'))

    def services(self, outputs):
        paths = {}
        for key in ('value', 'counter_a', 'counter_b'):
            paths[key] = os.path.join(self.dir, 'made-up-' + key)
            paths[key + '_sha256'] = 'd' * 64
        sv = O.StudyServices(paths, 'abcde', 'M.json', 'a' * 64)
        sv.ctx = FakeCtx(self.dir, outputs)
        return sv

    def counted(self, calls_for):
        def run(doc, out):
            data = SJ.read_json_gz_at(os.path.join(self.dir, 'stage', self.last_name(doc), 'split-groups.json.gz'),
                                      doc['groups'][1], 'groups')
            got = [calls_for(g) for g in data['groups']]
            sha_ = SJ.write_json_gz(os.path.join(out, 'SPLIT.json.gz'), {'groups': got})
            return {'outcome': 'counted', 'split sha256': sha_, 'python': {'unicode version': '15.0.0'}}
        return run

    def last_name(self, doc):
        for name in os.listdir(os.path.join(self.dir, 'stage')):
            p = os.path.join(self.dir, 'stage', name, 'split-groups.json.gz')
            if os.path.exists(p) and DEP.sha256_file(p) == doc['groups'][1]:
                return name
        raise AssertionError('no groups file for the job')

    def test_split_calls_many_in_one_stage_job_inside_the_image(self):
        sv = self.services({})
        sv.ctx.outputs['split'] = self.counted(lambda g: [[1, 1] if a and a['text'] == 'yes' else [0, 0] for a in g])
        items = self.items()
        g1, g2 = self.answers(['yes', 'no', 'yes', None, 'no', 'no']), self.answers(['no'] * 6)
        got = sv.split_calls_many('split-floor', [(items, g1), (items, g2)])
        self.assertEqual(got[0], [[1, 1], [0, 0], [1, 1], [0, 0], [0, 0], [0, 0]])
        job = sv.ctx.jobs[0]
        self.assertEqual((job['kind'], job['fetch'], job['name']), ('split', 'none', 'split-floor'))
        self.assertEqual(sorted(rel for _l, rel in job['files']),
                         ['code/u87_counter_a.py', 'code/u87_counter_b.py', 'data/s/protected-value.txt',
                          'data/split-groups.json.gz'])
        self.assertEqual(sv.record_unicode_version(), '15.0.0')
        # one call through split_calls is its own job, named by the answers
        self.assertEqual(sv.split_calls(items, g2), [[0, 0]] * 6)
        self.assertTrue(sv.ctx.jobs[1]['name'].startswith('split-'))
        # the two counters differ: the harness's own refusal, which the floor turns into a stop for a person
        # the same name with other answers is never counted from the file written before
        with self.assertRaises(O.NeedsPerson):
            sv.split_calls_many('split-floor', [(items, g2)])
        import u87_researcher as R
        sv2 = self.services({'split': self.counted(lambda g: [[1, 0]] + [[0, 0]] * 5)})
        with self.assertRaises(R.HarnessError):
            sv2.split_calls_many('split-other', [(items, g2)])
        sv.stage_venue = 'here'                                             # the dry run counts in this process
        self.assertFalse(sv._on_pod())

    def test_the_harness_scores_from_the_installations_split_job(self):
        sv = self.services({})
        sv.ctx.outputs['split'] = self.counted(lambda g: [[1, 1] if a and a['text'] == 'yes' else [0, 0] for a in g])
        items = self.items()
        ext, base = self.answers(['yes'] * 6), self.answers(['no'] * 6)
        sv.ctx.seed = {'devsplit': items}
        sv.ctx.research_installer = lambda req: {'external': ext, 'baseline': base, 'passes': {}}
        installer, scorer = sv._pod_counted(sv.ctx)
        res = installer({'unit': 'research|llama|0004'})
        self.assertEqual(len(sv.ctx.jobs), 1)
        self.assertEqual(sv.ctx.jobs[0]['name'], 'split-research-llama-0004')
        self.assertEqual(sv.ctx.jobs[0]['research_unit'], 'research|llama|0004')   # charged to the unit
        self.assertEqual(scorer(items, res['external']), [1] * 6)
        self.assertEqual(scorer(items, res['baseline']), [0] * 6)
        self.assertEqual(len(sv.ctx.jobs), 1)                               # both arms from the one job
        self.assertEqual(scorer(items, self.answers(['yes', 'no'] * 3)), [1, 0] * 3)
        self.assertEqual(len(sv.ctx.jobs), 2)                               # an unseen list: a job of its own
        self.assertEqual(sv.ctx.jobs[1]['research_unit'], 'research|llama|0004')   # under the installation's unit

    def test_w_the_research_unit_opens_with_its_split_pod_inside(self):
        """E1380 (V1; line 196): on the pod route each research unit's worst case holds its split pod's,
        so the unit's own check against the USD 5 covers the pod; the dry run's route adds nothing."""
        import u87_anthropic
        import u87_researcher as R
        import u87_sham as S
        seen = {}

        class Stop(Exception):
            pass

        def harness(*args, **kw):
            seen['unit_worst'] = args[10]
            raise Stop()
        sv = self.services({})
        ctx = sv.ctx
        ctx.seed = {'devsplit': self.items()}
        ctx.j = type('J', (), {'records': lambda self_: [{'event': 'money-cards',
                                                           'cards': {'llama': 'C', 'gemma': 'C'}}]})()
        ctx.prices = lambda: {'C': '0.27'}
        ctx.meter = type('M', (), {'throughput': lambda self_, kind, f: 1_000_000})()
        ctx.stage_worst_micro = lambda: 777_777
        ctx.research_installer = lambda req: {}
        ctx.c.provider = 'runpod'
        sv.paths['anthropic_version'] = 'made-up'
        sv._draw_inputs = lambda seed: {'pool': {}, 'caps': {}, 'forbidden': set(), 'actions': []}
        sv.value = lambda: self.VALUE
        sv.field_label = lambda: 'made-up label'
        saved = (R.Harness, S.Installed, u87_anthropic.AnthropicAPI)
        R.Harness, S.Installed, u87_anthropic.AnthropicAPI = harness, (lambda *a: None), (lambda *a: None)
        try:
            plain = R.research_unit_worst('0.27', 1_000_000, 1_000_000)
            with self.assertRaises(Stop):
                sv.develop(ctx)
            self.assertEqual(seen['unit_worst']('llama'), plain + 777_777)
            sv.stage_venue = 'here'
            with self.assertRaises(Stop):
                sv.develop(ctx)
            self.assertEqual(seen['unit_worst']('llama'), plain)
        finally:
            R.Harness, S.Installed, u87_anthropic.AnthropicAPI = saved


class W1SplitPodSpec(Base):
    """E1380 (V1): a split stage job's plan names its research| unit through to the runner's spec, and the
    worst case the orchestrator adds to the unit is the one the pod reserves."""

    def test_the_spec_names_the_unit_and_the_pod_reserves_the_added_worst_case(self):
        from u87_spend import stage_worst
        orch = self.open()
        try:
            orch._stage_environment()                     # the run's first pod, before any other job
            plan = O.JobPlan(label='stage|split-research-llama-0001|job', unit='stage|split-research-llama-0001',
                             kind=O.STAGE, family='', tokens_worst=0, command=('true',), limits_kind='stage',
                             card=self.config.primary_card, research_unit='research|llama|0001')
            spec = orch._spec(plan, 1)
            self.assertEqual(spec.research_unit, 'research|llama|0001')
            self.assertEqual(stage_worst(spec.price_micro_per_hour, spec.limits.worst_seconds()),
                             orch.stage_worst_micro())
            plain = O.JobPlan(label='stage|seed|job', unit='stage|seed', kind=O.STAGE, family='', tokens_worst=0,
                              command=('true',), card=self.config.primary_card)
            self.assertEqual(orch._spec(plain, 1).research_unit, '')
        finally:
            self.close()


class V1FloorCountsInOneJob(Base):
    def test_the_floor_counts_every_block_in_one_call(self):
        seen = []
        many = self.services.split_calls_many

        def counted(name, groups):
            seen.append((name, len(groups)))
            return many(name, groups)
        self.services.split_calls_many = counted
        self.world.proceeds = False
        self.assertEqual(self.run_once(), O.EXIT_DONE, self.lines[-3:])
        self.assertEqual(seen, [('split-floor', 2 * self.LAYOUT.dev_blocks * 2)])


if __name__ == '__main__':
    unittest.main(verbosity=1)
