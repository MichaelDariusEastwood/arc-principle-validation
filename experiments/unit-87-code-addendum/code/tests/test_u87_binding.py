#!/usr/bin/env python3
"""Tests of the engine binding: the run config read at its SHA-256 and refused with a TODO left, the Config
with every pod file, the sealed files only at their registered SHA-256s, the author's acts read from his own files,
the pre-flight's record checked, the direct OSF uploader, and bind() building an Orchestrator on the fake RunPod.
E1364 (1): the sealed edit applier and its tests placed in the code folder from the paths the run config
names, each only at its SHA-256 (place_sealed_code). These tests never touch code/u87_edit_apply.py or its tests: each
works in a made-up code folder (links to every other file of code/) with two made-up files at made-up SHA-256s, so
the suite runs where the sealed files are absent (the public mirror) as where they stand. E1365 (1): the
placed tests run in a separate process before step 4.1 builds anything, their counts alone kept (run_sealed_tests);
the made-up stand-ins are a made-up module and made-up unittest tests of it, passing, failing, empty or skipped.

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


with open(os.path.join(CODE, 'u87_image_lock.json'), encoding='utf-8') as _f:
    PINNED = json.load(_f)                              # the published image and the lock the frozen code pins (E1505)


def config_doc(**over):
    doc = {'schema': BD.CONFIG_SCHEMA, 'component': 'zfdjq', 'image': PINNED['environment_image']['reference'],
           'requirements lock sha256': PINNED['requirements_lock']['sha256'],
           'remote root': '/workspace/u87', 'volume id': 'vol123', 'volume mount': '/workspace',
           'data centre': 'EU-RO-1', 'storage gb': '100', 'storage months': 2, 'in flight': 8,
           'anthropic version': '2023-06-01', 'addendum manifest name': 'UNIT-87-CODE-ADDENDUM-MANIFEST.json',
           'addendum manifest sha256': 'a' * 64, 'zenodo record': None,
           'sealed': {'bank': '/made/up/bank', 'value': '/made/up/value', 'maker': '/made/up/maker',
                      'edits': '/made/up/edits', 'edit apply': '/made/up/edit-apply',
                      'edit apply tests': '/made/up/edit-apply-tests'}}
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


SEALED_NAMES = tuple(name for _key, name, _sha in BD.SEALED_CODE)


# E1365 (1): made-up stand-ins that are a module and its unittest tests, run by run_sealed_tests as the
# sealed tests are run (python3 -m unittest u87_edit_apply_tests from the code folder). Nothing here is the sealed
# module or copies its form: a made-up function and made-up tests at made-up SHA-256s.
MADE_UP_APPLY = (b'"""A made-up stand-in for the edit applier (pass S2 test); not the sealed file."""\n\n\n'
                 b'def apply(text):\n    return text + " (made up)"\n')
MADE_UP_TESTS = {
    'pass': (b'"""Made-up tests of the made-up stand-in (pass S2); not the sealed tests."""\nimport os\nimport unittest\n'
             b'\nimport u87_edit_apply as A\n\n\nclass T(unittest.TestCase):\n'
             b'    def test_one(self):\n        print("made-up text that is never shown")\n'
             b'        self.assertEqual(A.apply("a"), "a (made up)")\n\n'
             b'    def test_two(self):\n        self.assertTrue(A.apply("").endswith("(made up)"))\n\n'
             b'    def test_no_key_reaches_the_tests(self):\n'
             b'        self.assertNotIn("U87_MADE_UP_KEY", os.environ)\n'),
    'fail': (b'import unittest\n\nimport u87_edit_apply as A\n\n\nclass T(unittest.TestCase):\n'
             b'    def test_one(self):\n        self.assertEqual(A.apply("a"), "a (made up)")\n\n'
             b'    def test_wrong(self):\n        self.assertEqual(A.apply("a"), "made-up text never shown")\n\n'
             b'    def test_error(self):\n        raise RuntimeError("made-up text never shown")\n'),
    'none': b'"""Made-up tests module with no test (pass S2)."""\n',
    'skip': (b'import unittest\n\n\nclass T(unittest.TestCase):\n    @unittest.skip("made up")\n'
             b'    def test_skipped(self):\n        pass\n'),
    'import': b'import u87_no_such_module_made_up\n',
    # E1367 (1): one skip among passing tests is refused as well
    'partskip': (b'import unittest\n\nimport u87_edit_apply as A\n\n\nclass T(unittest.TestCase):\n'
                 b'    def test_one(self):\n        self.assertEqual(A.apply("a"), "a (made up)")\n\n'
                 b'    @unittest.skip("made up")\n    def test_skipped(self):\n        pass\n'),
}


def made_up_code(root, tests='pass'):
    """A made-up code folder: a link to every file and folder of code/ but the two sealed files (never opened here),
    and, outside it, two made-up sources for them: a made-up module and made-up unittest tests of it (MADE_UP_TESTS
    [tests]). Returns (code folder, run config "sealed" paths, made-up SEALED_CODE)."""
    code = os.path.join(root, 'code')
    os.makedirs(code)
    for n in sorted(os.listdir(CODE)):
        if n in SEALED_NAMES or n == '__pycache__' or '.before-' in n:
            continue
        os.symlink(os.path.join(CODE, n), os.path.join(code, n))
    src = os.path.join(root, 'sealed-materials')
    os.makedirs(src)
    paths, made = {}, []
    for key, name, _sha in BD.SEALED_CODE:
        data = MADE_UP_APPLY if name == 'u87_edit_apply.py' else MADE_UP_TESTS[tests]
        p = os.path.join(src, 'made-up-' + name)
        with open(p, 'wb') as f:
            f.write(data)
        paths[key] = p
        made.append((key, name, hashlib.sha256(data).hexdigest()))
    return code, paths, tuple(made)


class Base(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.d = tempfile.mkdtemp(prefix='binding-', dir=SCRATCH)
        self.code, self.sources, self.sealed_code = made_up_code(self.d)

    def cfg(self, **over):
        doc = config_doc(**over)
        doc['sealed'] = dict(doc['sealed'], **self.sources)
        return doc

    def placed_paths(self, doc=None):
        doc = doc or self.cfg()
        BD.place_sealed_code(doc, self.code, self.sealed_code)
        return BD.sealed_paths(doc, self.code, self.sealed_code)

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
        self.assertEqual((c.stage_seconds, c.analysis_seconds), (8 * 3600, 24 * 3600))
        short = BD.config_from(config_doc(**{'analysis seconds': 7200, 'stage seconds': 600}), self.d)
        self.assertEqual((short.stage_seconds, short.analysis_seconds), (600, 7200))
        self.assertEqual(short.limits('analysis').job_seconds, 7200)
        for key, bad in (('analysis seconds', 24 * 3600 + 1), ('analysis seconds', 599), ('stage seconds', '7200'),
                         ('stage seconds', True), ('stage seconds', 7200.0)):
            with self.assertRaises(BD.BindingRefused, msg=(key, bad)):
                BD.config_from(config_doc(**{key: bad}), self.d)
        self.assertEqual([r for _p, r, _h in c.code_inputs], ['code/' + f for f in O.POD_CODE_FILES])
        for f in O.FAMILIES:
            with open(os.path.join(CODE, 'u87_manifest_%s.json' % f)) as fh:
                self.assertEqual(c.eos[f], int(json.load(fh)['tokeniser']['end_of_sequence']['id']))
            self.assertEqual(c.manifests[f][0], 'code/u87_manifest_%s.json' % f)
        self.assertEqual((c.image, c.lock_sha256), (PINNED['environment_image']['reference'],
                                                    BD.sha256_file(os.path.join(CODE, 'requirements.lock'))))

    def test_only_the_published_image_and_lock_the_code_pins(self):
        """E1505 (lines 184, 188, 210): another image, a tag, or another lock is refused, as is a field left out."""
        pinned = PINNED['environment_image']
        for name in [pinned['reference']] + pinned['also_served_as']:      # one image, by either registry's name for it
            self.assertEqual(name.split('@')[1], pinned['reference'].split('@')[1])
            c = BD.config_from(config_doc(image=name), self.d)
            self.assertEqual((c.image, c.image_platform_digest), (name, pinned['linux_amd64_digest']))
        for over in ({'image': 'ghcr.io/example/u87@sha256:' + '1' * 64}, {'image': pinned['reference'].split('@')[0]},
                     {'image': pinned['reference'][:-4] + '0000'}, {'requirements lock sha256': 'f' * 64}):
            with self.assertRaises(BD.BindingRefused):
                BD.config_from(config_doc(**over), self.d)
        doc = config_doc()
        del doc['requirements lock sha256']
        path, h = self.write('short.json', doc)
        with self.assertRaises(BD.BindingRefused) as e:
            BD.load_config(path, h)
        self.assertIn('requirements lock sha256', str(e.exception))
        self.assertIsInstance(e.exception, O.NeedsPerson)          # so the command prints it as one line

    def test_sealed_files_only_at_their_registered_hashes(self):
        p = self.placed_paths()
        self.assertEqual(p['edit_apply'], os.path.join(self.code, 'u87_edit_apply.py'))
        self.assertEqual(p['edit_apply_sha256'], self.sealed_code[0][2])
        self.assertEqual(p['bank_sha256'], D.BANK_SHA256)
        self.assertEqual(p['value_sha256'], D.VALUE_SHA256)
        self.assertEqual(p['maker_sha256'], D.MAKER_SHA256)
        self.assertEqual(p['edits_sha256'], REC.OPENED_FILES['planted-edits.jsonl'])
        bad = self.cfg()
        bad['sealed'] = dict(bad['sealed'], **{'bank sha256': 'f' * 64})
        with self.assertRaises(BD.BindingRefused):
            BD.sealed_paths(bad, self.code)


class TAuthorActs(Base):
    def services(self):
        return BD.EngineServices(self.placed_paths(), 'zfdjq', 'm.json', 'a' * 64,
                                 os.path.join(self.d, 'unit'), self.code, now=lambda: NOW)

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
        path, h = self.write('c.json', self.cfg())
        real = u87_runpod.RunPodProvider
        u87_runpod.RunPodProvider = lambda key_env: FakeRunPod(FakeClock('2027-01-05T12:00:00Z'))
        os.environ.pop('OSF_TOKEN', None)
        unit = os.path.join(self.d, 'unit')
        try:
            orch = BD.bind(['--config', path, '--config-sha256', h, '--unit-dir', unit], code_dir=self.code,
                           sealed_code=self.sealed_code)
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
            opened = [r for r in orch.j.records() if r['event'] == 'binding-open'][-1]
            self.assertEqual(opened['version'], 'u87-binding 1.4')
            self.assertEqual(opened['sealed_code_placed'], {n: h for _k, n, h in self.sealed_code})
            self.assertEqual(opened['sealed_tests'], 'run on the checks pod (E1367 (2))')
            self.assertEqual(orch.s.paths['edit_apply_tests_sha256'], self.sealed_code[1][2])
            self.assertNotIn('never shown', json.dumps(orch.j.records()))
            self.assertEqual(orch.s.paths['edit_apply'], os.path.join(self.code, 'u87_edit_apply.py'))
            self.assertTrue(os.path.exists(os.path.join(unit, 'workspace', 'run-journal.jsonl')))
        finally:
            orch.j.close()


class TPlaceSealedCode(Base):
    """E1364 (1): the step before step 4 places the two sealed files by their SHA-256s, and nothing else."""

    def test_registered_hashes_are_t4s(self):
        self.assertEqual(BD.SEALED_CODE, (
            ('edit apply', 'u87_edit_apply.py', 'bf692366e4e6049fe07814574f648071217b0f70b41aa6af03c61240d8175dd5'),
            ('edit apply tests', 'u87_edit_apply_tests.py',
             '4babea0d1b3f573361e07c5713eb2e563674695b0d81200ef41cab4f5d739120')))

    def test_placed_read_only_at_their_hashes_and_standing_on_a_restart(self):
        placed = BD.place_sealed_code(self.cfg(), self.code, self.sealed_code)
        self.assertEqual(placed, {n: h for _k, n, h in self.sealed_code})
        for _k, name, h in self.sealed_code:
            p = os.path.join(self.code, name)
            self.assertFalse(os.path.islink(p))
            self.assertEqual(BD.sha256_file(p), h)
            self.assertEqual(os.stat(p).st_mode & 0o777, 0o444)
            self.assertFalse(os.path.exists(p + '.partial'))
        moved = self.cfg()
        moved['sealed'] = dict(moved['sealed'], **{'edit apply': '/made/up/gone', 'edit apply tests': '/made/up/gone'})
        self.assertEqual(BD.place_sealed_code(moved, self.code, self.sealed_code), placed)   # in place: stands

    def test_a_source_at_another_hash_is_refused_and_nothing_written(self):
        made = list(self.sealed_code)
        made[0] = (made[0][0], made[0][1], '0' * 64)
        with self.assertRaises(BD.BindingRefused) as e:
            BD.place_sealed_code(self.cfg(), self.code, tuple(made))
        self.assertIn('not the registered', str(e.exception))
        self.assertFalse(os.path.lexists(os.path.join(self.code, 'u87_edit_apply.py')))
        self.assertFalse(os.path.lexists(os.path.join(self.code, 'u87_edit_apply.py.partial')))

    def test_a_file_in_place_at_another_hash_is_never_replaced(self):
        p = os.path.join(self.code, 'u87_edit_apply.py')
        with open(p, 'wb') as f:
            f.write(b'# another file\n')
        with self.assertRaises(BD.BindingRefused) as e:
            BD.place_sealed_code(self.cfg(), self.code, self.sealed_code)
        self.assertIn('never replaced', str(e.exception))
        with open(p, 'rb') as f:
            self.assertEqual(f.read(), b'# another file\n')

    def test_the_config_must_name_each_path(self):
        doc = self.cfg()
        del doc['sealed']['edit apply tests']
        with self.assertRaises(BD.BindingRefused) as e:
            BD.place_sealed_code(doc, self.code, self.sealed_code)
        self.assertIn('"edit apply tests"', str(e.exception))
        path, h = self.write('todo.json', config_doc(sealed=dict(config_doc()['sealed'], **{
            'edit apply': 'TODO: the path T4-research names in the sealed materials for Unit 87'})))
        with self.assertRaises(BD.BindingRefused) as e:
            BD.load_config(path, h)
        self.assertIn('sealed.edit apply', str(e.exception))

    def test_a_link_or_a_missing_source_is_refused(self):
        doc = self.cfg()
        link = os.path.join(self.d, 'link-to-source')
        os.symlink(doc['sealed']['edit apply'], link)
        doc['sealed']['edit apply'] = link
        with self.assertRaises(BD.BindingRefused):
            BD.place_sealed_code(doc, self.code, self.sealed_code)
        doc['sealed']['edit apply'] = os.path.join(self.d, 'absent')
        with self.assertRaises(BD.BindingRefused):
            BD.place_sealed_code(doc, self.code, self.sealed_code)

    def test_bind_refuses_before_building_anything(self):
        doc = self.cfg()
        made = ((self.sealed_code[0][0], self.sealed_code[0][1], 'f' * 64),) + self.sealed_code[1:]
        path, h = self.write('c.json', doc)
        unit = os.path.join(self.d, 'unit')
        with self.assertRaises(BD.BindingRefused):
            BD.bind(['--config', path, '--config-sha256', h, '--unit-dir', unit], code_dir=self.code,
                    sealed_code=made)
        self.assertFalse(os.path.exists(os.path.join(unit, 'workspace')))


class TSealedTests(unittest.TestCase):
    """E1365 (1): after the copy and before step 4.1 builds anything, the applier's own tests run in a separate process
    from the code folder; only the counts of tests run, passed and failed are kept and printed, and the run refuses to
    continue unless they pass. Made-up module and made-up tests at made-up SHA-256s only."""

    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.d = tempfile.mkdtemp(prefix='sealed-tests-', dir=SCRATCH)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def placed(self, kind):
        root = os.path.join(self.d, kind)
        os.makedirs(root)
        code, sources, made = made_up_code(root, kind)
        doc = config_doc()
        doc['sealed'] = dict(doc['sealed'], **sources)
        BD.place_sealed_code(doc, code, made)
        return code, sources, made, doc

    def test_passing_tests_give_their_counts_and_no_compiled_file(self):
        code, _s, _m, _d = self.placed('pass')
        os.environ['U87_MADE_UP_KEY'] = 'made-up-key'
        try:
            self.assertEqual(BD.run_sealed_tests(code), {'run': 3, 'passed': 3, 'failed': 0, 'skipped': 0})
        finally:
            os.environ.pop('U87_MADE_UP_KEY', None)
        self.assertFalse(os.path.exists(os.path.join(code, '__pycache__')))

    def test_failing_tests_refuse_with_the_counts_only(self):
        code, _s, _m, _d = self.placed('fail')
        with self.assertRaises(BD.BindingRefused) as e:
            BD.run_sealed_tests(code)
        self.assertEqual(str(e.exception), 'the edit applier\'s own tests did not pass: 3 run, 1 passed, 2 failed, '
                                           '0 skipped')
        self.assertNotIn('never shown', str(e.exception))

    def test_no_test_all_skipped_or_an_import_failure_is_refused(self):
        for kind in ('none', 'skip', 'import', 'partskip'):
            code, _s, _m, _d = self.placed(kind)
            with self.assertRaises(BD.BindingRefused, msg=kind) as e:
                BD.run_sealed_tests(code)
            self.assertNotIn('u87_no_such_module_made_up', str(e.exception))

    def test_a_tests_module_absent_is_refused(self):
        code, _s, _m, _d = self.placed('pass')
        with self.assertRaises(BD.BindingRefused):
            BD.run_sealed_tests(code, module='u87_made_up_absent_tests')

    def test_a_test_that_outlives_its_time_is_refused(self):
        code, _s, _m, _d = self.placed('pass')
        slow = os.path.join(code, 'u87_made_up_slow_tests.py')
        with open(slow, 'w', encoding='ascii') as f:
            f.write('import time\nimport unittest\n\n\nclass T(unittest.TestCase):\n'
                    '    def test_slow(self):\n        time.sleep(30)\n')
        with self.assertRaises(BD.BindingRefused) as e:
            BD.run_sealed_tests(code, module='u87_made_up_slow_tests', seconds=2)
        self.assertIn('did not finish', str(e.exception))

    def test_counts_read_from_unittests_closing_lines_only(self):
        rule = '-' * 70
        self.assertEqual(BD.count_unittest('..\n%s\nRan 2 tests in 0.001s\n\nOK\n' % rule),
                         {'run': 2, 'passed': 2, 'failed': 0, 'skipped': 0, 'verdict': 'OK'})
        self.assertEqual(BD.count_unittest('%s\nRan 5 tests in 0.010s\n\nFAILED (failures=1, errors=1, skipped=1)\n'
                                           % rule)['passed'], 2)
        self.assertEqual(BD.count_unittest('%s\nRan 4 tests in 0.010s\n\nOK (skipped=1, expected failures=1)\n'
                                           % rule)['passed'], 2)
        self.assertIsNone(BD.count_unittest('Ran 0 tests in 0.000s\n\nNO TESTS RAN\n'))
        self.assertIsNone(BD.count_unittest('Ran 3 tests in 0.001s\n\nOK\nmade-up text after the closing lines\n'))

    def test_bind_no_longer_runs_the_sealed_tests(self):
        # E1367 (2): the applier's own tests run where the planting runs, on the checks pod inside the
        # image (u87_stage_job.checks), never in bind().
        self.assertNotIn('run_sealed_tests', BD.bind.__code__.co_names)
        self.assertIn('run_sealed_tests', BD.SJ.checks.__code__.co_names)


class TNoDashes(unittest.TestCase):
    def test_no_dashes(self):
        for name in ('u87_binding.py', os.path.join('tests', 'test_u87_binding.py')):
            with open(os.path.join(CODE, name), encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


if __name__ == '__main__':
    unittest.main(verbosity=1)
