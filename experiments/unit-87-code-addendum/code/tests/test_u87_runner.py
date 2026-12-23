"""Tests for u87_runner (pass E) on the fake RunPod and a fake clock: a completed job and its token line; each failure
mode (no card, a balance short, a pod lost, a timeout, a rate limit, a cut download, a dead wrapper); adoption after
the author's machine stops; checkpoint deletion; the caps before any pod. No network, no key, no shell.
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_runner.py'."""
import hashlib
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_journal as journal_mod          # noqa: E402
import u87_money as money                  # noqa: E402
import u87_retention as ret                # noqa: E402
import u87_runner as rn                    # noqa: E402
import u87_spend as spend                  # noqa: E402
from u87_fake_clock import FakeClock, install, restore              # noqa: E402
from u87_mock_runpod import A5000, FakeRunPod, JobOutcome, counts_output   # noqa: E402
from u87_provider import OutcomeUnknown, ProviderError, ProviderRefusal     # noqa: E402

PRICES = {A5000: '0.27', 'storage': '0.07'}
TPH = {'llama': 1_000_000, 'gemma': 1_000_000}
IMAGE = 'ghcr.io/example/u87@sha256:' + '0' * 64
BLOCK = 'run1|llama|block01'


class _Crash(BaseException):
    """The author's machine stops: nothing after this runs, not even a finally of the runner's."""


class CrashingRunner(rn.RemoteRunner):
    def _wait_done(self, *a, **k):
        raise _Crash()

    def _finish(self, *a, **k):
        raise _Crash()


class _UnseenCreate(FakeRunPod):
    """Pass u87-fix-1 (T4-research's read of 22 December 2026, item 2): a create that makes its pod but whose reply
    is lost, and a list of pods that then cannot be read, as an outage at the provider can do."""

    def create(self, request):
        state = FakeRunPod.create(self, request)
        if self._fire('create_unknown'):
            raise OutcomeUnknown('the create\'s reply was lost')
        return state

    def list_instances(self):
        if self._fire('list_fails'):
            raise ProviderError('the list of pods could not be read', transient=True, status=503)
        return FakeRunPod.list_instances(self)


class _QueuedCreate(FakeRunPod):
    """Pass u87-fix-2 (T4-research's read of 23 December 2026, A): a create that RunPod queues (status 202, which
    u87_runpod refuses), whose pod appears only after the look-up by name has found nothing."""

    def create(self, request):
        state = FakeRunPod.create(self, request)
        if self._fire('create_queued'):
            self.queued = {state.instance_id}
            raise ProviderRefusal('RunPod queued the pod instead of creating it', status=202)
        return state

    def list_instances(self):
        listed = FakeRunPod.list_instances(self)
        hidden, self.queued = getattr(self, 'queued', set()), set()     # listed from the next look on: it appeared
        return [s for s in listed if s.instance_id not in hidden]


class Base(unittest.TestCase):
    fake_class = FakeRunPod

    def setUp(self):
        self.clock = FakeClock('2027-01-04T10:00:00Z')
        self.saved = install(self.clock, [journal_mod, rn])
        self.dir = tempfile.mkdtemp(prefix='u87-runner-')
        self.jpath = os.path.join(self.dir, 'journal.jsonl')
        self.results = os.path.join(self.dir, 'results')
        os.mkdir(self.results)
        self.wrapper = os.path.join(self.dir, 'u87_pod_job.py')
        with open(self.wrapper, 'wb') as f:
            f.write(b'# a stand-in wrapper: the fake never runs it\n')
        with open(self.wrapper, 'rb') as f:
            self.wsha = hashlib.sha256(f.read()).hexdigest()
        self.fake = self.fake_class(self.clock)
        self.open_all()
        self.meter.record_preflight('1.25', 'made-up rate', PRICES, {'runpod': '500'})
        self.meter.record_cards({'llama': A5000, 'gemma': A5000}, 'made up')
        self.meter.record_throughputs(TPH, TPH)
        self.meter.check_block(BLOCK, 'study', 'llama', 'runpod', 2048)

    def open_all(self, cls=rn.RemoteRunner):
        self.j = journal_mod.Journal(self.jpath, session='s' + str(self.clock.time_ns())[-6:])
        self.meter = spend.SpendMeter(self.j)
        self.runner = cls(self.j, self.meter, self.fake, 'u87t-')

    def tearDown(self):
        self.j.close()
        restore(self.saved)

    def spec(self, job='path', attempt=1, kind='training', tokens=2_000_000, delete=(), job_seconds=7200):
        return rn.JobSpec(
            job_id=job.replace('|', '-'), attempt=attempt, provider='runpod', card=A5000,
            card_price_micro_per_hour=270_000, extra_micro_per_hour=0, image=IMAGE, container_disk_gb=20,
            remote_root='/workspace/u87', inputs=(rn.InputFile(self.wrapper, 'code/u87_pod_job.py', self.wsha),),
            wrapper_rel='code/u87_pod_job.py', command=('python3', 'in/code/job.py'),
            limits=rn.JobLimits(job_seconds=job_seconds), local_results_dir=self.results, volume_id='vol1',
            volume_mount='/workspace', unit=BLOCK, label=f'{BLOCK}|{job}', kind=kind, family='llama',
            tokens_worst=tokens, delete_paths=tuple(delete))

    def events(self, name):
        return [r for r in self.j.records() if r['event'] == name]


class Jobs(Base):
    def test_completed_job_and_its_token_line(self):
        self.fake.behaviour = lambda job: JobOutcome(seconds=1800, outputs=counts_output('training', 2_000_000))
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.tokens, r.charge_basis, r.counts_as_failure), ('completed', 2_000_000,
                                                                                    'tokens', False))
        self.assertEqual(self.fake.list_instances(), [])                   # terminated
        shadow = self.events('money-job-ended')[-1]
        self.assertGreater(shadow['shadow_usd_micro'], 0)                   # time is printed, never charged
        self.assertEqual(self.events('money-charge'), [])
        rec = rn.settle_result(self.meter, r)
        self.assertEqual(rec['amount_usd_micro'], 540_000)

    def test_no_card(self):
        self.fake.faults['no_card'] = 1
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.charge_basis, r.counts_as_failure), ('no-card', 'none', False))
        self.assertIsNone(rn.settle_result(self.meter, r))
        self.assertEqual(self.meter.unsettled_jobs(), [])                  # its reservation closed

    def test_balance_short(self):
        self.fake.faults['balance_short'] = 1
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.charge_basis, r.counts_as_failure), ('balance-short', 'none', False))

    def test_pod_lost(self):
        self.fake.faults['lose_pod_after'] = 300
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.charge_basis, r.counts_as_failure), ('instance-lost', 'worst', True))
        rec = rn.settle_result(self.meter, r)
        self.assertEqual((rec['amount_usd_micro'], rec['completed']), (540_000, False))

    def test_timeout(self):
        self.fake.faults['timeout'] = 1
        r = self.runner.run_job(self.spec(job_seconds=600))
        self.assertEqual((r.outcome, r.counts_as_failure), ('deadline', True))
        self.assertEqual(self.fake.list_instances(), [])

    def test_rate_limit_is_survived(self):
        self.fake.faults['rate_limit'] = 3
        r = self.runner.run_job(self.spec())
        self.assertEqual(r.outcome, 'completed')

    def test_cut_download(self):
        self.fake.faults['cut_download'] = 1
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.counts_as_failure), ('transfer-failure', True))

    def test_wrapper_dies(self):
        self.fake.faults['wrapper_dies'] = 1
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.counts_as_failure), ('wrapper-died', True))

    def test_failed_job_exit(self):
        self.fake.behaviour = lambda job: JobOutcome(seconds=60, exit_code=3)
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.exit_code, r.counts_as_failure), ('job-failed', 3, True))

    def test_reading_tokens_and_missing_counts(self):
        self.fake.behaviour = lambda job: JobOutcome(seconds=60, outputs=counts_output('reading', 45_000))
        r = self.runner.run_job(self.spec(job='external|ip|battery', kind='reading', tokens=450 * 512))
        self.assertEqual(r.tokens, 45_000)
        self.fake.behaviour = lambda job: JobOutcome(seconds=60)
        r = self.runner.run_job(self.spec(job='external|ip|ladder', kind='reading', tokens=648 * 2048))
        self.assertIsNone(r.tokens)
        self.assertTrue(self.events('counts-missing'))
        with self.assertRaises(rn.RunnerStop):
            rn.settle_result(self.meter, r)
        rn.settle_result(self.meter, r, tokens=648 * 120)                  # from the answers themselves

    def test_attempt_never_reused(self):
        self.runner.run_job(self.spec())
        with self.assertRaises(rn.JobRefused):
            self.runner.run_job(self.spec())


class UnseenPod(Base):
    fake_class = _UnseenCreate

    def test_create_unknown_and_look_up_failed_closes_the_runner(self):
        self.fake.faults['create_unknown'] = 1
        self.fake.faults['list_fails'] = 1                  # the look-up by name after the lost reply
        with self.assertRaises(rn.TerminationUnconfirmed):
            self.runner.run_job(self.spec())
        self.assertEqual(len(self.fake.list_instances()), 1)                # the pod the lost reply made, billing
        self.assertTrue(self.events('instance-lookup-failed'))
        self.assertTrue(self.events('runner-closed'))
        end = self.events('job-end')[-1]
        self.assertEqual((end['instance_id'], end['charge_basis'], end['counts_as_failure']), (None, 'worst', True))
        with self.assertRaises(rn.RunnerClosed):
            self.runner.run_job(self.spec(attempt=2))
        self.assertEqual(len([c for c in self.fake.calls if c[0] == 'create']), 1)   # no further create is sent
        self.j.close()
        self.open_all()                                     # the next start sweeps first
        self.assertEqual(self.fake.list_instances(), [])
        self.assertEqual(self.events('orphan-found')[-1]['instance_id'], self.events('instance-terminated')[-1]
                         ['instance_id'])

    def test_create_unknown_and_look_up_finds_it(self):
        self.fake.faults['create_unknown'] = 1              # the look-up works: the pod is found and terminated
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.charge_basis, r.counts_as_failure), ('provider-failure', 'worst', True))
        self.assertEqual(self.fake.list_instances(), [])
        self.assertFalse(self.events('runner-closed'))
        self.runner.run_job(self.spec(attempt=2))           # the runner stays open


class QueuedPod(Base):
    fake_class = _QueuedCreate

    def test_a_queued_create_closes_the_runner(self):
        self.fake.faults['create_queued'] = 1               # the look-up after it finds nothing: the pod is queued
        with self.assertRaises(rn.TerminationUnconfirmed):
            self.runner.run_job(self.spec())
        self.assertEqual(len(self.fake.list_instances()), 1)                # it appears afterwards, billing
        self.assertTrue(self.events('runner-closed'))
        end = self.events('job-end')[-1]
        self.assertEqual((end['outcome'], end['instance_id'], end['charge_basis'], end['counts_as_failure']),
                         ('provider-failure', None, 'worst', True))
        with self.assertRaises(rn.RunnerClosed):
            self.runner.run_job(self.spec(attempt=2))
        self.assertEqual(len([c for c in self.fake.calls if c[0] == 'create']), 1)   # no further create is sent
        self.j.close()
        self.open_all()                                     # the next start sweeps first
        self.assertEqual(self.fake.list_instances(), [])

    def test_a_queued_pod_already_listed_is_terminated_and_the_runner_stays_open(self):
        self.fake.faults['create_queued'] = 1
        self.fake.list_instances = lambda: FakeRunPod.list_instances(self.fake)     # listed at once
        r = self.runner.run_job(self.spec())
        self.assertEqual((r.outcome, r.charge_basis, r.counts_as_failure), ('provider-failure', 'worst', True))
        self.assertEqual(FakeRunPod.list_instances(self.fake), [])
        self.assertFalse(self.events('runner-closed'))


class Caps(Base):
    def test_cap_refusal_before_any_pod(self):
        for i in range(40):                                                 # the block's reservation runs out
            try:
                self.runner.run_job(self.spec(job=f'path{i}', tokens=2_000_000 * 50))
            except rn.JobRefused:
                break
        else:
            self.fail('the cap never refused')
        creates = [c for c in self.fake.calls if c[0] == 'create']
        refusals = self.events('job-refused')
        self.assertTrue(refusals)
        self.assertEqual(len(creates), len(self.events('job-start')))       # no pod for the refused job


class Adoption(Base):
    def test_live_pod_adopted_after_the_machine_stops(self):
        self.fake.behaviour = lambda job: JobOutcome(seconds=3600, outputs=counts_output('training', 2_000_000))
        self.j.close()
        self.open_all(CrashingRunner)
        with self.assertRaises(_Crash):
            self.runner.run_job(self.spec())
        self.assertEqual(len(self.fake.list_instances()), 1)                # the pod runs on
        self.j.close()
        self.clock.advance(600)
        self.open_all()                                                     # the author starts the run again
        adopted = self.runner.adopted
        self.assertEqual(len(adopted), 1)
        r = adopted[0]
        self.assertEqual((r.outcome, r.adopted, r.tokens, r.counts_as_failure), ('completed', True, 2_000_000,
                                                                               False))
        self.assertEqual(self.fake.list_instances(), [])
        rn.settle_result(self.meter, r)
        self.assertEqual(self.meter.unsettled_jobs(), [])

    def test_pod_lost_while_away_is_a_failed_attempt(self):
        self.fake.behaviour = lambda job: JobOutcome(seconds=3600, outputs=counts_output('training', 2_000_000))
        self.j.close()
        self.open_all(CrashingRunner)
        with self.assertRaises(_Crash):
            self.runner.run_job(self.spec())
        self.fake.faults['lose_pod_after'] = 1
        self.fake.list_instances()                                          # the pod is lost now
        self.j.close()
        self.open_all()
        r = self.runner.adopted[0]
        self.assertEqual((r.outcome, r.charge_basis, r.counts_as_failure), ('instance-lost', 'worst', True))


class Checkpoints(Base):
    def test_deleted_on_the_pod_with_a_journal_line(self):
        led = ret.CheckpointLedger(self.j, '/workspace/u87/checkpoints')
        p = '/workspace/u87/checkpoints/run1-llama-block01-path-ip'
        self.fake.put_volume(p + '/model.safetensors', b'weights')
        led.made(p, 'd' * 64, f'{BLOCK}|path', ['reader-1'])
        led.reader_done(p, 'reader-1')
        r = self.runner.run_job(self.spec(job='install|external', tokens=1_000_000,
                                          delete=led.check_deletion(led.deletable())))
        self.assertEqual(r.deleted, (p,))
        self.assertFalse(any(k.startswith(p) for k in self.fake.volume))
        self.assertEqual(led.deletable(), [])
        self.assertEqual([e['path'] for e in self.events('checkpoint-deleted')], [p])


if __name__ == '__main__':
    unittest.main()


class LocalExecution(unittest.TestCase):
    """The fake's dry-run mode: the real wrapper (u87_pod_job.py) and a real job, in a folder standing for the volume,
    on the real clock."""

    def test_real_wrapper_and_job(self):
        saved = (rn.JOB_POLL_SECONDS, rn.START_POLL_SECONDS)
        rn.JOB_POLL_SECONDS, rn.START_POLL_SECONDS = 0.2, 0.05
        d = tempfile.mkdtemp(prefix='u87-local-')
        j = journal_mod.Journal(os.path.join(d, 'journal.jsonl'), session='local')
        try:
            import time as real_time
            fake = FakeRunPod(real_time, start_seconds=0, local_exec=True)
            meter = spend.SpendMeter(j)
            meter.record_preflight('1.25', 'made up', PRICES, {'runpod': '500'})
            meter.record_cards({'llama': A5000, 'gemma': A5000}, 'made up')
            meter.record_throughputs(TPH, TPH)
            meter.check_block(BLOCK, 'study', 'llama', 'runpod', 2048)
            runner = rn.RemoteRunner(j, meter, fake, 'u87l-')
            job = os.path.join(d, 'job.py')
            with open(job, 'w', encoding='utf-8') as f:
                f.write('import json, os\nos.makedirs("out", exist_ok=True)\n'
                        'json.dump({"schema": "u87-counts/1", "kind": "training", "tokens": 1000000}, '
                        'open("out/COUNTS.json", "w"))\n')
            wrapper = os.path.join(CODE, 'u87_pod_job.py')
            files = [(wrapper, 'code/u87_pod_job.py'), (job, 'code/job.py')]
            inputs = []
            for local, rel in files:
                with open(local, 'rb') as f:
                    inputs.append(rn.InputFile(local, rel, hashlib.sha256(f.read()).hexdigest()))
            results = os.path.join(d, 'results')
            os.mkdir(results)
            spec = rn.JobSpec(
                job_id='install-external', attempt=1, provider='runpod', card=A5000,
                card_price_micro_per_hour=270_000, extra_micro_per_hour=0, image=IMAGE, container_disk_gb=20,
                remote_root='/workspace/u87', inputs=tuple(inputs), wrapper_rel='code/u87_pod_job.py',
                command=(sys.executable, 'in/code/job.py'), limits=rn.JobLimits(job_seconds=120),
                local_results_dir=results, volume_id='vol1', volume_mount='/workspace', unit=BLOCK,
                label=f'{BLOCK}|install|external', kind='training', family='llama', tokens_worst=1_000_000)
            r = runner.run_job(spec)
            self.assertEqual((r.outcome, r.tokens), ('completed', 1_000_000), r.detail)
            self.assertEqual(rn.settle_result(meter, r)['amount_usd_micro'], 270_000)
        finally:
            rn.JOB_POLL_SECONDS, rn.START_POLL_SECONDS = saved
            j.close()
