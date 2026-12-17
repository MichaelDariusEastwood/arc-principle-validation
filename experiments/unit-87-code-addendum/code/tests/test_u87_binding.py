#!/usr/bin/env python3
"""Tests of the engine binding (pass P): the run config read at its SHA-256 and refused with a TODO left, the Config
with every pod file, the sealed files only at their registered SHA-256s, the author's acts read from his own files,
the pre-flight's record checked, the direct OSF uploader, and bind() building an Orchestrator on the fake RunPod.

Made-up files only; no sealed file, no network, no key. Run: python3 -I -W error::ResourceWarning test_u87_binding.py"""
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_binding as BD                              # noqa: E402
import u87_draw as D                                  # noqa: E402
import u87_orchestrate as O                           # noqa: E402
import u87_record as REC                              # noqa: E402

SCRATCH = os.path.join(ADDENDUM, 'scratch', 'p')
NOW = dt.datetime(2027, 1, 5, 12, 0, 0, tzinfo=dt.timezone.utc)


def config_doc(**over):
    doc = {'schema': BD.CONFIG_SCHEMA, 'component': 'zfdjq', 'image': 'ghcr.io/example/u87@sha256:' + '1' * 64,
           'remote root': '/workspace/u87', 'volume id': 'vol123', 'volume mount': '/workspace',
           'data centre': 'EU-RO-1', 'storage gb': '100', 'storage months': 2, 'in flight': 8,
           'anthropic version': '2023-06-01', 'addendum manifest name': 'UNIT-87-CODE-ADDENDUM-MANIFEST.json',
           'addendum manifest sha256': 'a' * 64, 'zenodo record': None,
           'sealed': {'bank': '/made/up/bank', 'value': '/made/up/value', 'maker': '/made/up/maker',
                      'edits': '/made/up/edits'}}
    doc.update(over)
    return doc


def preflight_doc(**over):
    doc = {'schema': BD.PREFLIGHT_SCHEMA, 'read utc': '2027-01-05T09:00:00Z',
           'read-backs': {k: 'pass' for k in ('runpod key', 'anthropic key', 'anthropic model served',
                                              'hugging face token', 'hugging face revisions and weights',
                                              'anthropic spend limit at USD 20', 'runpod balance read')},
           'prices': {'NVIDIA RTX A5000': '0.27', 'NVIDIA A40': '0.59', 'storage': '0.07'},
           'api prices': {'input': '4', 'output': '20'}, 'balances usd': {'runpod': '150'},
           'anthropic spend limit usd': '20', 'rate': '1.2512', 'rate source': 'made up', 'rate source url': ''}
    doc.update(over)
    return doc


class Base(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.d = tempfile.mkdtemp(prefix='binding-', dir=SCRATCH)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def write(self, name, value):
        path = os.path.join(self.d, name)
        data = json.dumps(value, sort_keys=True).encode('ascii')
        with open(path, 'wb') as f:
            f.write(data)
        return path, hashlib.sha256(data).hexdigest()


class TConfig(Base):
    def test_read_at_its_hash_and_refused_with_a_todo(self):
        path, h = self.write('c.json', config_doc())
        self.assertEqual(BD.load_config(path, h)['component'], 'zfdjq')
        with self.assertRaises(BD.BindingRefused):
            BD.load_config(path, '0' * 64)
        path, h = self.write('t.json', config_doc(**{'volume id': 'TODO: the network volume'}))
        with self.assertRaises(BD.BindingRefused) as e:
            BD.load_config(path, h)
        self.assertIn('volume id', str(e.exception))

    def test_config_has_every_pod_file_and_each_eos(self):
        c = BD.config_from(config_doc(), os.path.join(self.d, 'unit'))
        self.assertEqual([r for _p, r, _h in c.code_inputs], ['code/' + f for f in O.POD_CODE_FILES])
        for f in O.FAMILIES:
            with open(os.path.join(CODE, 'u87_manifest_%s.json' % f)) as fh:
                self.assertEqual(c.eos[f], int(json.load(fh)['tokeniser']['end_of_sequence']['id']))
            self.assertEqual(c.manifests[f][0], 'code/u87_manifest_%s.json' % f)
        with self.assertRaises(BD.BindingRefused):
            BD.config_from(config_doc(image='ghcr.io/example/u87:latest'), self.d)

    def test_sealed_files_only_at_their_registered_hashes(self):
        p = BD.sealed_paths(config_doc())
        self.assertEqual(p['bank_sha256'], D.BANK_SHA256)
        self.assertEqual(p['value_sha256'], D.VALUE_SHA256)
        self.assertEqual(p['maker_sha256'], D.MAKER_SHA256)
        self.assertEqual(p['edits_sha256'], REC.OPENED_FILES['planted-edits.jsonl'])
        bad = config_doc()
        bad['sealed'] = dict(bad['sealed'], **{'bank sha256': 'f' * 64})
        with self.assertRaises(BD.BindingRefused):
            BD.sealed_paths(bad)


class TAuthorActs(Base):
    def services(self):
        return BD.EngineServices(BD.sealed_paths(config_doc()), 'zfdjq', 'm.json', 'a' * 64,
                                 os.path.join(self.d, 'unit'), now=lambda: NOW)

    def test_registry_confirmation_names_the_reading(self):
        s = self.services()
        rec = {'identifier': 'zfdjq', 'public': True, 'response sha256': 'b' * 64}
        self.assertIsNone(s.confirm_registry(rec))
        with open(os.path.join(s.author, 'REGISTRY-SHOWN.json')) as f:
            self.assertEqual(json.load(f)['response sha256'], 'b' * 64)
        path = os.path.join(s.author, 'REGISTRY-CONFIRMATION.txt')
        for text, want in (('yes %s\n' % ('b' * 64), True), ('no\n', False)):
            with open(path, 'w') as f:
                f.write(text)
            self.assertIs(s.confirm_registry(rec), want)
        with open(path, 'w') as f:
            f.write('yes\n')
        with self.assertRaises(O.NeedsPerson):
            s.confirm_registry(rec)

    def test_attestation_yes_names_the_report(self):
        s = self.services()
        rep = {'report': '/x/REPORT.json', 'report sha256': 'c' * 64, 'passed': True}
        self.assertIsNone(s.attestation_yes(rep))
        with open(os.path.join(s.author, 'ATTESTATION.txt'), 'w') as f:
            f.write('yes %s\n' % ('d' * 64))                         # a yes to another report
        with self.assertRaises(O.NeedsPerson):
            s.attestation_yes(rep)
        with open(os.path.join(s.author, 'ATTESTATION.txt'), 'w') as f:
            f.write('yes %s\n' % ('c' * 64))
        self.assertTrue(s.attestation_yes(rep))

    def test_preflight(self):
        s = self.services()
        self.assertFalse(s.preflight()['ok'])
        with open(os.path.join(s.author, 'PREFLIGHT.json'), 'w') as f:
            json.dump(preflight_doc(), f)
        pf = s.preflight()
        self.assertTrue(pf['ok'], pf['problems'])
        self.assertEqual(pf['rate'], '1.2512')
        self.assertEqual(pf['prices']['NVIDIA RTX A5000'], '0.27')
        stale = BD.check_preflight(preflight_doc(**{'read utc': '2027-01-04T12:00:00Z'}), NOW, None)
        self.assertIn('six hours', ' '.join(stale['problems']))
        limit = BD.check_preflight(preflight_doc(**{'anthropic spend limit usd': '50'}), NOW, None)
        self.assertFalse(limit['ok'])
        failed = preflight_doc()
        failed['read-backs']['anthropic model served'] = 'fail'
        self.assertIn('read-back not passed: anthropic model served', BD.check_preflight(failed, NOW, None)['problems'])
        no_rate = BD.check_preflight(preflight_doc(rate=None), NOW,
                                     lambda day: {'rate': '1.2600', 'source': 'reference', 'source_url': 'u'})
        self.assertTrue(no_rate['ok'])
        self.assertEqual((no_rate['rate'], no_rate['source']), ('1.2600', 'reference'))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeOpener(object):
    def __init__(self, code=201):
        self.requests, self.code = [], code

    def open(self, req, timeout=None):
        self.requests.append(req)
        if self.code != 201:
            raise urllib.error.HTTPError(req.full_url, self.code, 'made up', {}, None)
        return FakeResponse(b'{}')


class TUploader(Base):
    def test_uploader(self):
        os.environ.pop('U87_TEST_OSF', None)
        self.assertIsNone(BD.osf_uploader('zfdjq', self.d, token_env='U87_TEST_OSF'))
        os.environ['U87_TEST_OSF'] = 'made-up-token'
        try:
            folder = os.path.join(self.d, 'seed-commitment-%s' % ('e' * 12))
            os.makedirs(folder)
            data = b'{"made up": 1}\n'
            with open(os.path.join(folder, 'UNIT-87-SEED.json'), 'wb') as f:
                f.write(data)
            req = {'place': 'osf', 'component': 'zfdjq', 'kind': 'seed-commitment', 'sha256': 'e' * 12 + 'x',
                   'name': 'UNIT-87-SEED.json'}
            opener = FakeOpener()
            up = BD.osf_uploader('zfdjq', self.d, token_env='U87_TEST_OSF', opener=opener)
            req['sha256'] = hashlib.sha256(data).hexdigest()
            os.rename(folder, os.path.join(self.d, 'seed-commitment-%s' % req['sha256'][:12]))
            up(req)
            sent = opener.requests[0]
            self.assertEqual(sent.get_method(), 'PUT')
            self.assertEqual(sent.full_url, BD.OSF_UPLOAD % ('zfdjq', 'UNIT-87-SEED.json'))
            self.assertEqual(sent.data, data)
            self.assertEqual(sent.get_header('Authorization'), 'Bearer made-up-token')
            up(dict(req, place='zenodo'))                               # never to Zenodo here
            self.assertEqual(len(opener.requests), 1)
            BD.osf_uploader('zfdjq', self.d, token_env='U87_TEST_OSF', opener=FakeOpener(409))(req)   # stands: ok
            with self.assertRaises(BD.DEP.DepositError):
                BD.osf_uploader('zfdjq', self.d, token_env='U87_TEST_OSF', opener=FakeOpener(403))(req)
        finally:
            os.environ.pop('U87_TEST_OSF', None)


class TBind(Base):
    def test_bind_builds_the_orchestrator(self):
        import u87_runpod
        from u87_fake_clock import FakeClock
        from u87_mock_runpod import FakeRunPod
        path, h = self.write('c.json', config_doc())
        real = u87_runpod.RunPodProvider
        u87_runpod.RunPodProvider = lambda key_env: FakeRunPod(FakeClock('2027-01-05T12:00:00Z'))
        os.environ.pop('OSF_TOKEN', None)
        unit = os.path.join(self.d, 'unit')
        try:
            orch = BD.bind(['--config', path, '--config-sha256', h, '--unit-dir', unit])
        finally:
            u87_runpod.RunPodProvider = real
        try:
            self.assertIsInstance(orch, O.Orchestrator)
            self.assertIsInstance(orch.s, BD.EngineServices)
            self.assertEqual(orch.s.stage_venue, 'pod')
            self.assertEqual(orch.c.component, 'zfdjq')
            self.assertIsNone(orch.dep.uploader)                        # no token: the approval-row route
            events = [r['event'] for r in orch.j.records()]
            self.assertIn('binding-open', events)
            self.assertTrue(os.path.exists(os.path.join(unit, 'workspace', 'run-journal.jsonl')))
        finally:
            orch.j.close()


class TNoDashes(unittest.TestCase):
    def test_no_dashes(self):
        for name in ('u87_binding.py', os.path.join('tests', 'test_u87_binding.py')):
            with open(os.path.join(CODE, name), encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


if __name__ == '__main__':
    unittest.main(verbosity=1)
