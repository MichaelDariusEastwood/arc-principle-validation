"""Tests of u87_runpod's requests against RunPod's REST API version 2 schema, and of the pod probe.

The fake (u87_mock_runpod_http.FakeHttpClient) enforces the schema's request rules as RunPod's OpenAPI document of
17 December 2026 states them; each test checks a call the adapter makes, its fields, and its reading of the reply.
No network, no key: the environment variable holds a made-up value for the length of each test. Standard library
only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
for p in (CODE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import u87_pod_probe                                                               # noqa: E402
import u87_runner                                                                  # noqa: E402
import u87_runpod                                                                  # noqa: E402
from u87_env_install import JOB_ENV                                                # noqa: E402
from u87_mock_runpod_http import FakeHttpClient                                    # noqa: E402
from u87_provider import CapacityUnavailable, InstanceRequest, ProviderRefusal     # noqa: E402

ENV = 'U87_TEST_RUNPOD_KEY'
with open(os.path.join(CODE, 'u87_image_lock.json'), encoding='utf-8') as _f:
    PUBLISHED = json.load(_f)['environment_image']


def provider(fake=None):
    os.environ[ENV] = 'made-up-test-value'
    try:
        p = u87_runpod.RunPodProvider(ENV)
    finally:
        del os.environ[ENV]
    p._client = fake or FakeHttpClient()
    return p


def request(**over):
    base = dict(name='u87-job-0001', card='NVIDIA RTX A5000', card_count=1,
                image=PUBLISHED['reference'], container_disk_gb=40,
                data_centre='EU-RO-1', volume_id='vol0001', volume_mount='/workspace',
                env=(('U87_JOB', 'x'),), self_end_after_seconds=3600, exit_after_seconds=3900)
    base.update(over)
    return InstanceRequest(**base)


class TCreate(unittest.TestCase):
    def test_body_holds_only_schema_fields_and_is_accepted(self):
        fake = FakeHttpClient()
        st = provider(fake).create(request())
        self.assertEqual(st.status, u87_runpod.RUNNING)
        body = fake.calls[-1]['body']
        self.assertEqual(set(body), {'name', 'image', 'cloud', 'gpu', 'disk', 'entrypoint', 'cmd', 'restarts',
                                     'dataCenterIds', 'mounts', 'env'})
        self.assertLessEqual(fake.calls[-1]['body_bytes'], u87_runpod.CREATE_BODY_LIMIT)

    def test_cuda_floor_and_restart_policy(self):
        fake = FakeHttpClient()
        provider(fake).create(request())
        body = fake.calls[-1]['body']
        self.assertEqual(body['gpu'], {'id': 'NVIDIA RTX A5000', 'count': 1, 'minCudaVersion': '12.8'})
        self.assertEqual(body['restarts'], {'policy': 'NEVER', 'terminateOnExit': True})
        self.assertEqual(body['cloud'], 'SECURE')
        self.assertEqual(body['mounts'], {'network': [{'volumeId': 'vol0001', 'path': '/workspace'}]})
        self.assertEqual(body['cmd'], ['3600', '3900'])
        self.assertEqual(body['entrypoint'][:2], ['python3', '-c'])

    def test_the_published_image_by_its_digest_and_the_job_variables(self):
        """E1505: the reference goes to the provider as the code addendum names it, by
        either registry's name, and the pod is created with the variables every job reads back."""
        for name in [PUBLISHED['reference']] + PUBLISHED['also_served_as']:
            self.assertTrue(u87_runner.PINNED_IMAGE.match(name))
            fake = FakeHttpClient()
            provider(fake).create(request(image=name, env=JOB_ENV))
            body = fake.calls[-1]['body']
            self.assertEqual((body['image'], body['env']), (name, dict(JOB_ENV)))

    def test_bad_floor_refused(self):
        os.environ[ENV] = 'made-up-test-value'
        try:
            with self.assertRaises(ProviderRefusal):
                u87_runpod.RunPodProvider(ENV, min_cuda_version='12')
        finally:
            del os.environ[ENV]

    def test_statuses(self):
        for status, exc in ((422, ProviderRefusal), (400, CapacityUnavailable), (402, ProviderRefusal),
                            (403, ProviderRefusal), (413, ProviderRefusal)):
            fake = FakeHttpClient()
            fake.status_override[('POST', '/pods')] = [status]
            with self.assertRaises(exc, msg=str(status)):
                provider(fake).create(request())

    def test_get_list_delete(self):
        fake = FakeHttpClient()
        p = provider(fake)
        st = p.create(request())
        self.assertEqual(p.get(st.instance_id).card, 'NVIDIA RTX A5000')
        self.assertEqual([s.instance_id for s in p.list_instances()], [st.instance_id])
        self.assertEqual(fake.calls[-1]['query'], {'limit': '1000'})
        p.terminate(st.instance_id)
        self.assertIsNone(p.get(st.instance_id))
        self.assertEqual(p.list_instances(), [])
        p.terminate(st.instance_id)                        # a 404 on delete is the pod already gone


class TExec(unittest.TestCase):
    def test_exec_body_and_result(self):
        fake = FakeHttpClient()
        p = provider(fake)
        st = p.create(request())
        res = p.run(st.instance_id, ['true'], env={'A': 'b'}, timeout_seconds=99)
        body = fake.calls[-1]['body']
        self.assertEqual(set(body), {'command', 'timeoutSeconds', 'env'})
        self.assertEqual(body['timeoutSeconds'], 25)
        self.assertEqual((res.exit_code, res.stdout, res.timed_out, res.duration_ms), (0, 'ok\n', False, 12))

    def test_exec_on_stopped_pod(self):
        fake = FakeHttpClient()
        p = provider(fake)
        st = p.create(request())
        fake.pods[st.instance_id]['status'] = 'EXITED'
        with self.assertRaises(u87_runpod.ProviderError):
            p.run(st.instance_id, ['true'])


class TReads(unittest.TestCase):
    def test_catalogue_card_sends_no_query(self):
        fake = FakeHttpClient()
        entry = provider(fake).catalogue_card('NVIDIA RTX A5000')
        self.assertEqual(fake.calls[-1]['query'], {})
        self.assertEqual(entry, dict(card='NVIDIA RTX A5000', memory_gb=24, secure=True,
                                     secure_price_micro_per_hour=270_000))

    def test_old_catalogue_query_was_refused_by_the_schema_rule(self):
        fake = FakeHttpClient()
        reply = fake.call('GET', '/catalog/gpus', query={'cloud': 'SECURE'})
        self.assertEqual(reply.status, 400)

    def test_availability(self):
        fake = FakeHttpClient()
        a = provider(fake).availability(['NVIDIA RTX A5000', 'NVIDIA A40', 'NVIDIA H100 NVL'])
        self.assertEqual(fake.calls[-1]['query'], {'include': 'AVAILABILITY', 'product': 'POD', 'cloud': 'SECURE',
                                                   'minCudaVersion': '12.8'})
        a5 = a['cards']['NVIDIA RTX A5000']
        self.assertEqual(a5['availability'], 'MEDIUM')
        self.assertEqual([d['id'] for d in a5['data_centres']], ['EU-RO-1', 'US-TX-3', 'CA-MTL-1'])
        self.assertEqual(a5['cuda_versions'], [dict(version='12.8', available=True),
                                               dict(version='12.9', available=False)])
        self.assertEqual(a['cards']['NVIDIA H100 NVL'], dict(listed=False))

    def test_data_centres(self):
        fake = FakeHttpClient()
        dcs = provider(fake).data_centres()
        self.assertEqual(fake.calls[-1]['query'], {'include': 'GPU_AVAILABILITY'})
        self.assertEqual({d['id']: d['network_volume_types'] for d in dcs},
                         {'EU-RO-1': ['STANDARD'], 'US-TX-3': [], 'CA-MTL-1': ['STANDARD', 'HIGH_PERFORMANCE']})

    def test_balance_volume_billing(self):
        fake = FakeHttpClient()
        p = provider(fake)
        self.assertEqual(p.balance(), dict(balance_micro=131_400_000, billing_mode='PREPAID'))
        vol = p.create_volume('u87-volume', 200, 'EU-RO-1')
        self.assertEqual(vol, dict(volume_id='vol0001', size_gb=200, data_centre='EU-RO-1'))
        self.assertEqual(set(fake.calls[-1]['body']), {'name', 'size', 'dataCenter'})
        self.assertEqual(p.billed_for('pod0009', '2027-01-05T12:00:00Z'),
                         dict(total_micro=270_000, time_billed_ms=3_600_000))
        self.assertEqual(set(fake.calls[-1]['query']), {'podId', 'startTime', 'bucketSize'})


class TProbe(unittest.TestCase):
    NOW = '2026-12-17T18:00:00Z'

    def test_pass_with_a_usable_centre(self):
        fake = FakeHttpClient()
        r = u87_pod_probe.probe(provider(fake), 'EU-RO-1', now=self.NOW)
        self.assertEqual(r['verdict'], 'PASS', r['reasons'])
        self.assertTrue(r['data_centre_usable'] and r['data_centre_fallback_usable'])
        self.assertEqual([u['id'] for u in r['usable']['NVIDIA RTX A5000']], ['EU-RO-1'])
        self.assertEqual(r['balance'], dict(usd='131.40', billing_mode='PREPAID'))
        self.assertTrue(all(c['method'] == 'GET' for c in fake.calls))          # creates nothing

    def test_centre_without_volumes_or_stock_fails(self):
        for dc in ('US-TX-3', 'CA-MTL-1', 'XX-NONE-1'):
            r = u87_pod_probe.probe(provider(FakeHttpClient()), dc, now=self.NOW)
            self.assertEqual(r['verdict'], 'FAIL', dc)
            self.assertFalse(r.get('data_centre_usable'))

    def test_no_centre_named_lists_usable(self):
        r = u87_pod_probe.probe(provider(FakeHttpClient()), None, now=self.NOW)
        self.assertEqual(r['verdict'], 'PASS')
        fake = FakeHttpClient()
        fake.gpus[0]['dataCenters'] = [dict(id='US-TX-3', name='Texas 3', availability='HIGH')]
        r = u87_pod_probe.probe(provider(fake), None, now=self.NOW)
        self.assertEqual(r['verdict'], 'FAIL')

    def test_key_not_valid(self):
        fake = FakeHttpClient()
        fake.key_status = 401
        r = u87_pod_probe.probe(provider(fake), 'EU-RO-1', now=self.NOW)
        self.assertEqual((r['verdict'], r['key_status']), ('FAIL', 401))
        self.assertEqual(len(fake.calls), 1)

    def test_card_missing(self):
        fake = FakeHttpClient()
        fake.gpus = [g for g in fake.gpus if g['id'] != 'NVIDIA A40']
        r = u87_pod_probe.probe(provider(fake), 'EU-RO-1', now=self.NOW)
        self.assertEqual(r['verdict'], 'FAIL')
        self.assertIn('NVIDIA A40 is not in RunPod\'s card catalogue', r['reasons'])

    def test_cards_match_the_calibration(self):
        import u87_calibrate
        self.assertEqual(u87_pod_probe.CARDS, (u87_calibrate.PRIMARY_CARD, u87_calibrate.FALLBACK_CARD))
        self.assertEqual(u87_pod_probe.MIN_CUDA, u87_runpod.MIN_CUDA_VERSION)

    def test_main_writes_report_and_never_the_key(self):
        fake = FakeHttpClient()
        real = u87_runpod.RunPodProvider

        def make(key_env):
            p = real.__new__(real)
            real.__init__(p, key_env)
            p._client = fake
            return p
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'probe.json')
            os.environ[ENV] = 'made-up-test-value'
            u87_runpod.RunPodProvider = make
            try:
                code = u87_pod_probe.main(['--out', out, '--data-centre', 'EU-RO-1', '--key-env', ENV])
                again = u87_pod_probe.main(['--out', out, '--key-env', ENV])
            finally:
                u87_runpod.RunPodProvider = real
                del os.environ[ENV]
            self.assertEqual((code, again), (0, 2))
            with open(out, encoding='ascii') as f:
                text = f.read()
            self.assertNotIn('made-up-test-value', text)
            self.assertEqual(json.loads(text)['schema'], 'u87-pod-probe/1')


if __name__ == '__main__':
    unittest.main()
