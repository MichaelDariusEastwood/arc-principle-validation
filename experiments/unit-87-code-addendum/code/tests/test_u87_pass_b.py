"""Tests of the environment lock, the image check, the two model manifests and the manifest check.
Made-up data and a fake fetch only: no network, no key, no Hugging Face request.
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_pass_b.py' (from the addendum folder)."""
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import u87_image_check as ic        # noqa: E402
import u87_manifest_check as mc     # noqa: E402
import u87_model_fetch as fetch     # noqa: E402

PASS_B_FILES = ['Dockerfile', 'requirements.lock', 'u87_image_lock.json', 'u87_image_check.py',
                'u87_manifest_llama.json', 'u87_manifest_gemma.json', 'u87_manifest_check.py',
                os.path.join('tests', 'test_u87_pass_b.py')]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def path(name):
    return os.path.join(CODE, name)


def read(name, mode='r'):
    with open(path(name), mode, **({} if 'b' in mode else {'encoding': 'utf-8'})) as f:
        return f.read()


class TheLock(unittest.TestCase):
    def setUp(self):
        with open(path('u87_image_lock.json'), 'rb') as f:
            self.lock = json.loads(f.read())

    def test_every_package_pinned_by_wheel_and_sha256(self):
        names = set()
        for p in self.lock['packages']:
            self.assertRegex(p['sha256'], r'^[0-9a-f]{64}$')
            self.assertTrue(p['url'].startswith('https://files.pythonhosted.org/'))
            self.assertTrue(p['file'].endswith('.whl'))
            self.assertIn(p['version'], p['file'].replace('_', '-'))
            self.assertTrue(p['url'].endswith('/' + p['file']))
            names.add(ic.canon(p['name']))
        self.assertEqual(len(names), len(self.lock['packages']))
        for lib in ('torch', 'transformers', 'bitsandbytes'):
            self.assertIn(lib, names)

    def test_closure_every_requirement_is_locked(self):
        locked = {ic.canon(p['name']) for p in self.lock['packages']}
        for p in self.lock['packages']:
            for r in p['requires']:
                name = ic.canon(re.match(r'[A-Za-z0-9_.\-]+', r).group(0))
                self.assertIn(name, locked, f'{p["name"]} needs {r}')

    def test_exact_pins_inside_torch_requirements_hold(self):
        versions = {ic.canon(p['name']): p['version'] for p in self.lock['packages']}
        torch = next(p for p in self.lock['packages'] if p['name'] == 'torch')
        for r in torch['requires']:
            m = re.match(r'([A-Za-z0-9_.\-]+)==(\S+)$', r)
            if m:
                self.assertEqual(versions[ic.canon(m.group(1))], m.group(2), r)

    def test_requirements_lock_is_the_same_list(self):
        rows = [l for l in read('requirements.lock').splitlines()
                if l and not l.startswith('#')]
        self.assertEqual(len(rows), len(self.lock['packages']))
        for row, p in zip(rows, self.lock['packages']):
            self.assertEqual(row, '%s @ %s --hash=sha256:%s' % (p['name'], p['url'], p['sha256']))

    def test_dockerfile_pins_the_base_by_digest_and_installs_the_lock(self):
        text = read('Dockerfile')
        base = self.lock['environment_image']             # the published image every pod is created from (E1505)
        self.assertIn('FROM %s\n' % base['reference'], text)
        self.assertIn('--require-hashes', text)
        self.assertIn('--no-deps', text)
        self.assertIn('COPY requirements.lock u87_image_lock.json u87_image_check.py', text)
        self.assertEqual(self.lock['python']['version'], '3.12.16')
        self.assertIn('python:3.12.16-slim-bookworm', base['reference'])
        self.assertEqual(self.lock['python']['unicode_version'], '15.0.0')


class TheImageCheck(unittest.TestCase):
    LOCK = {'schema': 'u87-image-lock/1', 'python': {'version': '3.12.16', 'unicode_version': '15.0.0'},
            'base_distributions_allowed': ['pip'],
            'packages': [{'name': 'torch', 'version': '2.9.1'}, {'name': 'typing_extensions', 'version': '4.15.0'}]}

    def test_the_lock_s_own_environment_passes(self):
        got = ic.compare(self.LOCK, '3.12.16', '15.0.0', {'torch': '2.9.1', 'typing-extensions': '4.15.0',
                                                          'pip': '25.3'})
        self.assertEqual(got, [])

    def test_each_difference_is_refused(self):
        self.assertTrue(ic.compare(self.LOCK, '3.12.15', '15.0.0', {'torch': '2.9.1', 'typing-extensions': '4.15.0'}))
        self.assertTrue(ic.compare(self.LOCK, '3.12.16', '15.1.0', {'torch': '2.9.1', 'typing-extensions': '4.15.0'}))
        self.assertTrue(ic.compare(self.LOCK, '3.12.16', '15.0.0', {'typing-extensions': '4.15.0'}))
        self.assertTrue(ic.compare(self.LOCK, '3.12.16', '15.0.0', {'torch': '2.9.0', 'typing-extensions': '4.15.0'}))
        self.assertTrue(ic.compare(self.LOCK, '3.12.16', '15.0.0', {'torch': '2.9.1', 'typing-extensions': '4.15.0',
                                                                    'accelerate': '1.0.0'}))
        self.assertTrue(ic.compare(self.LOCK, '3.12.16', '15.0.0', {'torch': '2.9.1|2.9.0',
                                                                    'typing-extensions': '4.15.0'}))

    def test_a_lock_named_by_another_sha256_is_refused(self):
        with self.assertRaises(ValueError):
            ic.read_lock(path('u87_image_lock.json'), '0' * 64)
        self.assertEqual(ic.read_lock(path('u87_image_lock.json'),
                                      sha(read('u87_image_lock.json', 'rb')))['schema'],
                         'u87-image-lock/1')

    def test_an_interpreter_that_is_not_the_locks_is_refused(self):
        # exit 4, without importing a library. The lock here names an interpreter no machine has, so that the test holds
        # on the run's own pod as well, whose interpreter is the real lock's
        lock = json.loads(read('u87_image_lock.json'))
        lock['python']['version'] = '0.0.0'
        with tempfile.TemporaryDirectory() as tmp:
            made_up = os.path.join(tmp, 'lock.json')
            with open(made_up, 'w', encoding='utf-8') as f:
                json.dump(lock, f)
            self.assertEqual(ic.main(['--lock', made_up, '--no-libraries']), ic.EXIT_REFUSED)


class TheManifests(unittest.TestCase):
    EXPECT = {'llama': ('meta-llama/Llama-3.2-1B', '4e20de362430cd3b72f300e6b0f18e50e7166e08',
                        '68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a', 2471645608,
                        '<|end_of_text|>', 128001, '<|begin_of_text|>', 128000),
              'gemma': ('google/gemma-3-1b-pt', 'fcf18a2a879aab110ca39f8bffbccd5d49d8eb29',
                        'ee5250f6eb1aa7cfb729dfd4dc8d9964fd772324776c6d00bf2bc674c069cb27', 1999811208,
                        '<eos>', 1, '<bos>', 2)}

    def test_both_manifests(self):
        for fam, (repo, rev, wsha, wsize, eos, eos_id, bos, bos_id) in self.EXPECT.items():
            p = path('u87_manifest_%s.json' % fam)
            h = sha(read(p, 'rb'))
            m = mc.load_manifest(p, h)
            self.assertEqual((m['repo'], m['revision']), (repo, rev))
            self.assertEqual((m['weights']['sha256'], m['weights']['size']), (wsha, wsize))
            self.assertEqual(m['tokeniser']['end_of_sequence'], {'token': eos, 'id': eos_id})
            self.assertEqual(m['tokeniser']['beginning'], {'token': bos, 'id': bos_id})
            self.assertEqual(mc.tokeniser_sha256(m['files'], m['tokeniser']['files']), m['tokeniser']['sha256'])
            self.assertIn(eos_id, m['tokeniser']['marked_special_in_tokenizer_json'])
            # the standing fetch module accepts the manifest as its files list (u87_model_fetch.load_list)
            frepo, frev, files = fetch.load_list(p, h)
            self.assertEqual((frepo, frev), (repo, rev))
            self.assertEqual(files['model.safetensors'], (wsha, wsize))
            self.assertFalse(any(n.endswith(fetch.PICKLE_SUFFIXES) for n in files))


def make_model(folder, eos='<eos>', eos_id=1, extra=None):
    """A made-up model folder and its manifest: tiny files with the shapes the check reads."""
    os.makedirs(folder)
    texts = {
        'config.json': json.dumps({'eos_token_id': eos_id, 'bos_token_id': 2}),
        'tokenizer_config.json': json.dumps({'eos_token': eos, 'bos_token': '<bos>', 'added_tokens_decoder': {
            str(eos_id): {'content': eos, 'special': True}, '2': {'content': '<bos>', 'special': True}}}),
        'special_tokens_map.json': json.dumps({'eos_token': {'content': eos}, 'bos_token': '<bos>'}),
        'tokenizer.json': json.dumps({'added_tokens': [{'id': eos_id, 'content': eos, 'special': True},
                                                       {'id': 2, 'content': '<bos>', 'special': True}]}),
        'model.safetensors': 'not really weights',
    }
    if extra:
        texts.update(extra)
    files = {}
    for name, text in texts.items():
        data = text.encode('utf-8')
        with open(os.path.join(folder, name), 'wb') as f:
            f.write(data)
        files[name] = {'sha256': sha(data), 'size': len(data)}
    tok = ['special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json']
    m = {'schema': 'u87-model-manifest/1', 'repo': 'made-up/model', 'revision': 'a' * 40, 'files': files,
         'weights': dict(file='model.safetensors', **files['model.safetensors']),
         'tokeniser': {'files': tok, 'sha256': mc.tokeniser_sha256(files, tok),
                       'end_of_sequence': {'token': '<eos>', 'id': 1}, 'beginning': {'token': '<bos>', 'id': 2}}}
    mpath = folder + '.manifest.json'
    data = json.dumps(m).encode('utf-8')
    with open(mpath, 'wb') as f:
        f.write(data)
    return mpath, sha(data)


class TheFolderCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, 'model')

    def tearDown(self):
        self.tmp.cleanup()

    def run_check(self, mpath, h, weights_online=False):
        return mc.check_folder(mc.load_manifest(mpath, h), self.dir, weights_online)

    def test_a_matching_folder_passes(self):
        mpath, h = make_model(self.dir)
        self.assertEqual(self.run_check(mpath, h)['problems'], [])
        self.assertEqual(mc.main(['folder', '--manifest', mpath, '--manifest-sha256', h, '--dir', self.dir]),
                         mc.EXIT_OK)

    def test_a_changed_byte_is_refused(self):
        mpath, h = make_model(self.dir)
        with open(os.path.join(self.dir, 'config.json'), 'ab') as f:
            f.write(b' ')
        self.assertTrue(self.run_check(mpath, h)['problems'])

    def test_weights_differing_is_refused_and_absent_weights_need_the_online_flag(self):
        mpath, h = make_model(self.dir)
        with open(os.path.join(self.dir, 'model.safetensors'), 'wb') as f:
            f.write(b'other weights')
        self.assertTrue(self.run_check(mpath, h)['problems'])
        os.remove(os.path.join(self.dir, 'model.safetensors'))
        self.assertTrue(self.run_check(mpath, h)['problems'])
        self.assertEqual(self.run_check(mpath, h, weights_online=True)['problems'], [])

    def test_an_unlisted_file_is_refused(self):
        mpath, h = make_model(self.dir)
        with open(os.path.join(self.dir, 'extra.bin'), 'wb') as f:
            f.write(b'x')
        self.assertTrue(self.run_check(mpath, h)['problems'])

    def test_a_tokeniser_naming_another_end_of_sequence_is_refused(self):
        # the files hash as the manifest says, but name <end_of_turn> at 106: the manifest's <eos> at 1 is not theirs
        mpath, h = make_model(self.dir, eos='<end_of_turn>', eos_id=106)
        problems = self.run_check(mpath, h)['problems']
        self.assertTrue(any('tokenizer_config.json' in p for p in problems))
        self.assertTrue(any('config.json gives eos_token_id' in p for p in problems))

    def test_a_manifest_named_by_another_sha256_is_refused(self):
        mpath, _ = make_model(self.dir)
        with self.assertRaises(mc.Refusal):
            mc.load_manifest(mpath, 'f' * 64)


class TheOnlineCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        src = os.path.join(self.tmp.name, 'src')
        self.mpath, self.h = make_model(src)
        self.m = mc.load_manifest(self.mpath, self.h)
        self.bodies = {}
        for n in self.m['files']:
            with open(os.path.join(src, n), 'rb') as f:
                self.bodies[n] = f.read()
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def listing(self, commit=None):
        sib = []
        for n, e in self.m['files'].items():
            s = {'rfilename': n, 'size': e['size']}
            if n == 'model.safetensors':
                s['lfs'] = {'sha256': e['sha256'], 'size': e['size']}
            sib.append(s)
        return json.dumps({'id': 'made-up/model', 'sha': commit or 'a' * 40, 'siblings': sib}).encode('utf-8')

    def fake(self, commit=None, status_for=None):
        def fetch_(url, send_token):
            self.calls.append((url, send_token))
            if '/api/models/' in url:
                return 200, {}, self.listing(commit)
            name = url.rsplit('/', 1)[1]
            if status_for and name in status_for:
                return status_for[name], {}, b''
            if name == 'tokenizer.json' and 'cdn.example' not in url:
                return 302, {'Location': 'https://cdn.example/signed/tokenizer.json'}, b''
            return 200, {}, self.bodies[name]
        return fetch_

    def test_the_probe_passes_and_never_downloads_weights(self):
        out = os.path.join(self.tmp.name, 'probe')
        result = mc.check_online(self.m, out, self.fake())
        self.assertEqual(result['problems'], [])
        self.assertFalse(any(u.endswith('model.safetensors') for u, _ in self.calls))
        self.assertIn(('https://cdn.example/signed/tokenizer.json', False), self.calls)
        self.assertTrue(all(tok for u, tok in self.calls if u.startswith('https://huggingface.co/')))

    def test_another_commit_is_refused(self):
        result = mc.check_online(self.m, os.path.join(self.tmp.name, 'p'), self.fake(commit='b' * 40))
        self.assertTrue(result['problems'])

    def test_an_unaccepted_licence_is_named(self):
        with self.assertRaises(mc.Refusal) as cm:
            mc.check_online(self.m, os.path.join(self.tmp.name, 'p'), self.fake(status_for={'config.json': 403}))
        self.assertIn('licence', str(cm.exception))


class NoDash(unittest.TestCase):
    def test_no_em_or_en_dash_in_pass_b_files(self):
        for name in PASS_B_FILES:
            text = read(name)
            self.assertNotIn(chr(0x2013), text, name)
            self.assertNotIn(chr(0x2014), text, name)


if __name__ == '__main__':
    unittest.main()
