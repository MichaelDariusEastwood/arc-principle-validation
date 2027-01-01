#!/usr/bin/env python3
"""Tests of the run's environment (decision E1505; lines 184, 188, 192, 210): the
published image and the lock named alike everywhere; the locked libraries installed once, by the run's own installer,
with real pip, real compiling and the real image check, on made-up wheels in a folder of this machine; the check every
job passes before it starts, and what it refuses; the variables a job cannot train or read without; the environment and
start-up stages; the orchestrator's environment stage and probe on the fake RunPod; and the probe walked whole, from an
empty volume, through every one of the study's own programs it uses.

Made-up wheels, files and pods only: no network, no key, no sealed file, no library of the study's lock.
Run: python3 -I -W error::ResourceWarning test_u87_env.py"""
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_env_install as EI                          # noqa: E402
import u87_journal as journal_mod                     # noqa: E402
import u87_money as money                             # noqa: E402
import u87_orchestrate as O                           # noqa: E402
import u87_runner as rn                               # noqa: E402
import test_u87_orchestrate as TO                     # noqa: E402
from u87_mock_runpod import A40, A5000, FakeRunPod, JobOutcome    # noqa: E402

IMAGE = 'docker.io/library/python:3.12.16-slim-bookworm@sha256:' + '4' * 64
TORCH = b'''"""Made up: stands for torch in the environment's tests; never the library."""
import os

__version__ = '0.0.1'
CARD = os.environ.get('U87_MADE_UP_CARD')


class version(object):
    cuda = 'made up'


class cuda(object):
    is_available = staticmethod(lambda: bool(CARD))
    device_count = staticmethod(lambda: 1 if CARD else 0)
    get_device_name = staticmethod(lambda i: CARD)


class ones(object):
    """A row of n equal numbers."""

    def __init__(self, n, device=None):
        self.n, self.value, self.grad = n, 1.0, None

    def sum(self):
        return self

    def item(self):
        return self.n

    def detach(self):
        return self

    def mean(self):
        return self.value


def ones_like(row):
    return ones(row.n)


class nn(object):
    Parameter = staticmethod(lambda row: row)
'''
PLAIN = b"'''Made up.'''\n__version__ = '0.0.1'\n"
OPTIM = b'''"""Made up: stands for bitsandbytes' optimiser, which can be imported where it cannot run."""
import os

FAULT = os.environ.get('U87_MADE_UP_OPTIMISER')


class state(object):
    dtype = 'torch.float32' if FAULT == 'not in 8 bits' else 'torch.uint8'


class AdamW8bit(object):
    def __init__(self, params, lr, **settings):
        self.params, self.lr, self.state = list(params), lr, {}

    def step(self):
        if FAULT == 'not loaded':
            raise RuntimeError('native library functionality is not available (made up)')
        for p in self.params:
            p.value -= 0 if FAULT == 'does nothing' else self.lr * p.grad.value
            self.state[p] = {'state1': state}
'''
WHEELS = {
    'bitsandbytes': {'bitsandbytes/__init__.py': PLAIN + b'from . import optim\n', 'bitsandbytes/optim.py': OPTIM},
    'tokenizers': {'tokenizers/__init__.py': PLAIN},
    'torch': {'torch/__init__.py': TORCH, 'torch/lib/libmade_up.so': b'\x7fELF made up' * 1000},
    'transformers': {'transformers/__init__.py': PLAIN, 'transformers/models/__init__.py': b'',
                     'transformers/models/llama/__init__.py': b'', 'transformers/models/llama/modeling_llama.py': b'',
                     'transformers/models/gemma3/__init__.py': b'',
                     'transformers/models/gemma3/modeling_gemma3.py': b''}}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def make_wheel(folder, name, files):
    """A made-up wheel at version 0.0.1, with the RECORD a wheel carries."""
    info = '%s-0.0.1.dist-info/' % name
    files = dict(files, **{info + 'METADATA': ('Metadata-Version: 2.1\nName: %s\nVersion: 0.0.1\n' % name).encode(),
                           info + 'WHEEL': b'Wheel-Version: 1.0\nGenerator: made-up\nRoot-Is-Purelib: true\n'
                                           b'Tag: py3-none-any\n'})
    record = ''.join('%s,sha256=%s,%d\n' % (n, base64.urlsafe_b64encode(hashlib.sha256(d).digest()).decode()
                                            .rstrip('='), len(d)) for n, d in sorted(files.items()))
    path = os.path.join(folder, '%s-0.0.1-py3-none-any.whl' % name)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, d in sorted(files.items()):
            z.writestr(n, d)
        z.writestr(info + 'RECORD', record + info + 'RECORD,,\n')
    return path


class Installed(object):
    """What the installer needs, made up, and the installer run on it: a virtual environment of this interpreter with
    its own bundled pip (its folder stands for a pod's interpreter), the made-up wheels, and a lock and an image lock
    that name them and this interpreter. Two things stand in for the study's: the lock's addresses are this folder's
    files (file://), where the study's are the package index's, and one worker reads and compiles, where a pod has
    eight."""
    image = IMAGE
    RUN = ('import sys\nsys.path.insert(0, %r)\nimport u87_env_install as EI\nEI.WHEEL_ADDRESS = "file://"\n'
           'EI.THREADS = 1\nimport %s as M\nsys.exit(M.main(sys.argv[1:]))\n')

    def __init__(self, root):
        self.root = root
        os.makedirs(root)
        self.python = self.make_python('pod', pip=True)
        self.wheels = {name: make_wheel(root, name, files) for name, files in sorted(WHEELS.items())}
        rows = [(name, 'file://' + path, sha(read(path))) for name, path in self.wheels.items()]
        self.lock = self.put('requirements.lock', '# made up\n' + ''.join(
            '%s @ %s --hash=sha256:%s\n' % row for row in rows))
        here = EI.interpreter()
        self.image_lock = self.put('u87_image_lock.json', json.dumps({
            'schema': 'u87-image-lock/1', 'python': {'version': here['version'],
                                                     'unicode_version': here['unicode version']},
            'base_distributions_allowed': ['pip', 'setuptools'], 'environment_image': {'reference': self.image},
            'requirements_lock': {'sha256': sha(read(self.lock))},
            'packages': [{'name': n, 'url': u, 'sha256': h, 'version': '0.0.1'} for n, u, h in rows]}))

    def put(self, name, text):
        path = os.path.join(self.root, name)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        return path

    def make_python(self, name, pip=False):
        folder = os.path.join(self.root, name)
        subprocess.run([sys.executable, '-I', '-m', 'venv'] + ([] if pip else ['--without-pip']) + [folder], check=True,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        return os.path.join(folder, 'bin', 'python3')

    def install_argv(self, root, **over):
        given = {'--lock': self.lock, '--lock-sha256': sha(read(self.lock)), '--image-lock': self.image_lock,
                 '--image-lock-sha256': sha(read(self.image_lock)), '--image': self.image, '--root': root}
        given.update(('--' + k.replace('_', '-'), v) for k, v in over.items())
        return ['install'] + [x for pair in given.items() for x in pair]

    def run(self, argv, module='u87_env_install', python=None, env=None, wait=True):
        """One of the unit's programs in the made-up pod's interpreter; (exit status, its last line's object)."""
        p = subprocess.Popen([python or self.python, '-I', '-B', '-c', self.RUN % (CODE, module)] + argv,
                             env=dict({k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR') if k in os.environ},
                                      **(env or {})),
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self.end(p) if wait else p

    @staticmethod
    def end(p):
        out, err = p.communicate()
        try:
            return p.returncode, json.loads(out.decode('utf-8').strip().split('\n')[-1])
        except ValueError:
            return p.returncode, {'stdout': out.decode('utf-8', 'replace'), 'stderr': err.decode('utf-8', 'replace')}

    def install(self, root):
        code, made = self.run(self.install_argv(root))
        if code != EI.EXIT_OK:
            raise AssertionError('the made-up environment was not installed: %s' % made)
        return made

    def check(self, made, python=None, env=None, flags=(), **over):
        given = {'folder': made['folder'], 'receipt sha256': made['receipt sha256'], 'image': made['image'],
                 'lock sha256': made['lock sha256']}
        given.update((k.replace('_', ' '), v) for k, v in over.items())
        argv = ['check'] + [x for k, v in given.items() for x in ('--' + k.replace(' ', '-'), v)] + list(flags)
        return self.run(argv, python=python, env=dict(EI.JOB_ENV) if env is None else env)


class TNamedAlike(unittest.TestCase):
    """The published image, the lock and the job variables, wherever a file names them."""

    @classmethod
    def setUpClass(cls):
        cls.lock = json.loads(read(os.path.join(CODE, 'u87_image_lock.json')).decode('utf-8'))
        cls.docker = read(os.path.join(CODE, 'Dockerfile')).decode('utf-8')

    def test_the_lock_reads_and_agrees_with_the_image_lock(self):
        data = read(os.path.join(CODE, 'requirements.lock'))
        rows = EI.parse_lock(data.decode('utf-8'))
        self.assertEqual(rows, [{k: p[k] for k in ('name', 'url', 'sha256')} for p in self.lock['packages']])
        said = self.lock['requirements_lock']
        self.assertEqual((said['sha256'], said['distributions'], said['bytes']),
                         (sha(data), len(rows), sum(p['size'] for p in self.lock['packages'])))
        self.assertTrue(EI.image_digest(self.lock['environment_image']['reference']))
        self.assertNotIn('built_image', self.lock)

    def test_a_lock_not_in_its_form_is_refused(self):
        row = 'a @ https://files.pythonhosted.org/packages/a-1-py3-none-any.whl --hash=sha256:' + '0' * 64
        self.assertEqual(len(EI.parse_lock('# words\n%s\n' % row)), 1)
        for text in ('', '# words only\n', row.split(' --hash')[0], row.replace('files.pythonhosted.org', 'example.org'),
                     row.replace('.whl', '.tar.gz'), 'a==1\n', row + '\n--extra-index-url https://example.org/\n'):
            with self.assertRaises(EI.EnvRefused):
                EI.parse_lock(text)

    def test_the_dockerfile_is_the_same_environment(self):
        """The optional second route: its base (test_u87_pass_b), its variables and its pip command are the run's."""
        block = re.search(r'\nENV ((?:.*\\\n)*.*)\n', self.docker).group(1)
        variables = dict(pair.split('=', 1) for pair in block.replace('\\\n', ' ').split())
        nvidia = {k for k in variables if k.startswith('NVIDIA_')}
        self.assertEqual(nvidia, {'NVIDIA_VISIBLE_DEVICES', 'NVIDIA_DRIVER_CAPABILITIES'})      # the provider's to set
        self.assertEqual({k: v for k, v in variables.items() if k not in nvidia}, dict(EI.JOB_ENV))
        command = self.lock['pip_install'].replace('-r requirements.lock', '').strip()
        self.assertIn(command, self.docker)
        with mock.patch.object(EI.subprocess, 'run', return_value=mock.Mock(returncode=0)) as run:
            EI.run_pip('the.lock', 'the-target')
        argv = run.call_args[0][0]
        self.assertTrue(set(command.split()[3:]) <= set(argv), argv)                # python -m pip, then the options
        self.assertEqual(argv[-4:], ['--target', 'the-target', '-r', 'the.lock'])

    def test_every_document_names_the_pinned_digest_and_lock(self):
        want_image, want_lock = self.lock['environment_image']['reference'], self.lock['requirements_lock']['sha256']
        named = 0
        for rel in ('Dockerfile', os.path.join('ci', 'CI-README.md')):
            text = read(os.path.join(CODE, rel)).decode('utf-8')
            for ref in re.findall(r'docker\.io/library/python\S*?@sha256:[0-9a-f]{64}', text):
                self.assertEqual(ref, want_image, rel)
                named += 1
            for h in re.findall(r'requirements\.lock` \(SHA-256 `([0-9a-f]{64})`\)', text):
                self.assertEqual(h, want_lock, rel)
                named += 1
        self.assertEqual(named, 3)

    def test_the_deposited_workflow_is_the_repositorys(self):
        name = 'u87-image-and-torch-tests.yml'
        live = os.path.join(ADDENDUM, '..', '..', '.github', 'workflows', name)
        if not os.path.isfile(live):
            self.skipTest('the repository\'s own workflow folder does not stand beside this copy of the code')
        self.assertEqual(read(live), read(os.path.join(CODE, 'ci', name)))

    def test_the_workflow_makes_no_image_anyone_could_take_for_the_studys(self):
        """E1505: "No image of ours is built" for the run; what the optional workflow builds stays on its own runner."""
        text = read(os.path.join(CODE, 'ci', 'u87-image-and-torch-tests.yml')).decode('utf-8')
        for word in ('push=true', 'docker login', 'docker pull', 'packages:', 'ghcr.io', 'GITHUB_TOKEN',
                     'u87-environment'):
            self.assertNotIn(word, text)
        self.assertNotIn('ghcr.io', read(os.path.join(CODE, 'ci', 'CI-README.md')).decode('utf-8'))
        self.assertNotIn('push=true', self.docker)

    def test_the_workflow_starts_by_hand_alone(self):
        """Lines 39, 278 and 407: ten of the tests it runs and faults F12 and F14 make a tiny model, and nothing of this
        study trains or reads one before the addendum and the lab folder stand. The code is public before its deposit, so
        no push and no pull request may start it."""
        text = read(os.path.join(CODE, 'ci', 'u87-image-and-torch-tests.yml')).decode('utf-8')
        triggers = re.search(r'^on:\n((?:[ \t]+.*\n)+)', text, re.M).group(1)
        self.assertEqual(re.findall(r'^  (\w+):', triggers, re.M), ['workflow_dispatch'])


class TInstall(unittest.TestCase):
    """u87_env_install install and check, whole, on made-up wheels."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='u87-env-')
        cls.at = Installed(os.path.join(cls.tmp, 'made-up'))
        cls.volume = os.path.join(cls.tmp, 'volume')
        cls.made = cls.at.install(cls.volume)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def copy(self, name):
        """The installed folder again, elsewhere, to damage."""
        folder = os.path.join(self.tmp, name)
        shutil.copytree(self.made['folder'], folder)
        return dict(self.made, folder=folder)

    def test_the_receipt_names_everything(self):
        self.assertTrue(self.made['made'])
        data = read(os.path.join(self.made['folder'], EI.RECEIPT_NAME))
        self.assertEqual(sha(data), self.made['receipt sha256'])
        doc = json.loads(data.decode('ascii'))
        self.assertEqual((doc['image'], doc['image digest'], doc['lock sha256']),
                         (IMAGE, IMAGE.split('@')[1], sha(read(self.at.lock))))
        self.assertEqual(doc['interpreter'], EI.interpreter())
        self.assertEqual({k: v for k, v in doc['distributions'].items() if k in WHEELS}, dict.fromkeys(WHEELS, '0.0.1'))
        self.assertEqual(doc['libraries']['torch_cuda'], 'made up')
        self.assertEqual(set(doc['seconds']), {'pip installs 4 distributions', 'every module compiled',
                                               'the image check', 'every file written through', 'every file read back',
                                               'in all'})
        root = os.path.join(self.made['folder'], EI.SITE)
        here = {os.path.relpath(os.path.join(f, n), root): n for f, _d, names in os.walk(root) for n in names}
        self.assertEqual(set(doc['files']), set(here))
        changed = int(os.stat(os.path.join(root, 'torch', '__init__.py')).st_mtime)
        self.assertEqual(doc['files']['torch/__init__.py'], [len(TORCH), sha(TORCH), changed])
        self.assertTrue([n for n in here if n.startswith('torch/__pycache__/')])       # compiled once, for every job
        self.assertGreaterEqual(doc['files compared with their wheels'], sum(len(f) for f in WHEELS.values()))
        self.assertEqual(os.listdir(self.volume), [os.path.basename(self.made['folder'])])   # nothing unfinished
        self.assertEqual(os.path.basename(self.made['folder']), '%s-%s' % (sha(read(self.at.lock))[:16], '4' * 16))

    def test_every_file_is_written_through_before_its_time_is_read_and_its_bytes_are_hashed(self):
        """A pod's end can take with it what was only closed; the receipt says what the volume itself holds."""
        order = []
        real = {name: getattr(EI, name) for name in ('sync_files', 'list_files', 'hash_files')}

        def noted(name):
            def call(*a, **k):
                got = real[name](*a, **k)
                order.append((name, sorted(got) if name != 'sync_files' else sorted(a[1])))
                return got
            return call
        there = self.copy('written-through')
        site = os.path.join(there['folder'], EI.SITE)

        def pip(lock, target):                                                   # the wheels' files, as pip leaves them
            shutil.rmtree(target)
            shutil.copytree(site, target)
        lock, image_lock = (sha(read(p)) for p in (self.at.lock, self.at.image_lock))
        given = {'run_pip': pip, 'compile_once': lambda target: None, 'THREADS': 1, 'WHEEL_ADDRESS': 'file://',
                 'image_check': lambda *a: {'versions': {}, 'libraries': {}}}
        with mock.patch.multiple(EI, **dict(given, **{name: noted(name) for name in real})):
            made = EI.install(self.at.lock, lock, self.at.image_lock, image_lock, IMAGE,
                              os.path.join(self.tmp, 'order'))
        names = sorted(json.loads(read(os.path.join(made['folder'], EI.RECEIPT_NAME)).decode('ascii'))['files'])
        self.assertEqual([name for name, _files in order], ['list_files', 'sync_files', 'list_files', 'hash_files'])
        self.assertEqual(order[1][1], names)                                     # every file, and no other
        refused = OSError(28, 'No space left on device (made up)')
        with mock.patch.object(EI.os, 'fsync', side_effect=refused), mock.patch.object(EI, 'THREADS', 1):
            with self.assertRaises(OSError):                                     # a write the volume refuses is told
                EI.sync_files(site, names)

    def test_a_folder_that_stands_is_read_back_and_used(self):
        code, again = self.at.run(self.at.install_argv(self.volume))
        self.assertEqual((code, again['made'], again['receipt sha256']), (0, False, self.made['receipt sha256']))

    def test_a_folder_that_stands_and_does_not_pass_is_left_and_another_made_beside_it(self):
        """After a pod has refused the folder the install runs again, and the run must be able to go on: nobody can
        reach the volume without a pod. What was damaged stays, for a person to read."""
        volume = os.path.join(self.tmp, 'damaged')
        shutil.copytree(self.volume, volume)
        name = os.path.basename(self.made['folder'])
        torch = os.path.join(volume, name, EI.SITE, 'torch', '__init__.py')
        with open(torch, 'r+b') as f:
            f.write(b'X')                                                       # another byte, the same size
        damaged = read(torch)
        code, got = self.at.run(self.at.install_argv(volume))
        self.assertEqual((code, got.get('made'), got.get('folder')), (0, True, os.path.join(volume, name + '-2')), got)
        self.assertEqual(self.at.check(got, flags=['--every-byte'])[0], 0)
        self.assertEqual(read(torch), damaged)                                  # never mended, never removed
        self.assertEqual(sorted(os.listdir(volume)), [name, name + '-2'])
        code, again = self.at.run(self.at.install_argv(volume))                 # and the second is found, and used
        self.assertEqual((code, again['made'], again['folder']), (0, False, got['folder']))
        with open(os.path.join(got['folder'], EI.RECEIPT_NAME), 'r+b') as f:     # a receipt cut short
            f.truncate(100)
        code, third = self.at.run(self.at.install_argv(volume))
        self.assertEqual((code, third.get('folder')), (0, os.path.join(volume, name + '-3')), third)

    def test_a_file_that_two_wheels_name(self):
        """pip leaves one of the two; either wheel's bytes are the lock's."""
        root = os.path.join(self.tmp, 'two-wheels')
        os.makedirs(root)

        def record(name, data):
            os.makedirs(os.path.join(root, name + '.dist-info'))
            with open(os.path.join(root, name + '.dist-info', 'RECORD'), 'w', encoding='utf-8') as f:
                f.write('shared/__init__.py,sha256=%s,%d\n' % (base64.urlsafe_b64encode(hashlib.sha256(
                    data).digest()).decode().rstrip('='), len(data)))
        record('a-1', b'one')
        record('b-1', b'two')
        rows = {'a-1.dist-info/RECORD': 'x', 'b-1.dist-info/RECORD': 'x'}
        for data in (b'one', b'two'):
            self.assertEqual(EI.compare_with_wheels(root, dict(rows, **{'shared/__init__.py': sha(data)})), 1)
        for files in (dict(rows, **{'shared/__init__.py': sha(b'three')}), rows):
            with self.assertRaises(EI.EnvRefused):
                EI.compare_with_wheels(root, files)

    def test_a_volume_that_cannot_be_read_now_is_a_failed_attempt_and_never_a_refusal(self):
        with mock.patch('builtins.open', side_effect=OSError(5, 'Input/output error (made up)')):
            with self.assertRaises(OSError):
                EI.standing(self.made['folder'], IMAGE, self.made['lock sha256'])
            with self.assertRaises(OSError):
                EI.check(self.made['folder'], self.made['receipt sha256'], IMAGE, self.made['lock sha256'])
        for call in (lambda: EI.standing(os.path.join(self.tmp, 'absent'), IMAGE, self.made['lock sha256']),
                     lambda: EI.check(os.path.join(self.tmp, 'absent'), self.made['receipt sha256'], IMAGE,
                                      self.made['lock sha256'])):
            with self.assertRaises(EI.EnvRefused):
                call()

    def test_two_pods_at_once(self):
        volume = os.path.join(self.tmp, 'two-at-once')
        both = [self.at.run(self.at.install_argv(volume), wait=False) for _ in range(2)]
        got = [self.at.end(p) for p in both]
        self.assertEqual([code for code, _made in got], [0, 0], got)
        self.assertEqual(len(set(made['receipt sha256'] for _code, made in got)), 1)      # one folder, one receipt
        self.assertEqual(len(os.listdir(volume)), 1)
        self.assertEqual(self.at.check(got[0][1], flags=['--every-byte'])[0], 0)

    def test_a_wheel_that_is_not_the_locks_is_never_installed(self):
        other = Installed(os.path.join(self.tmp, 'another-wheel'))
        make_wheel(other.root, 'torch', {'torch/__init__.py': TORCH + b'# another\n'})     # after the lock named it
        volume = os.path.join(self.tmp, 'refused')
        code, got = other.run(other.install_argv(volume))
        self.assertEqual(code, EI.EXIT_REFUSED, got)
        self.assertIn('not the lock', got['detail'])
        self.assertEqual(os.listdir(volume), [])                                 # nothing takes the name, nothing left
        os.unlink(other.wheels['torch'])                                         # a wheel that cannot be fetched
        code, got = other.run(other.install_argv(volume))
        self.assertEqual((code, got['verdict'], os.listdir(volume)), (EI.EXIT_ERROR, 'FAILED', []), got)

    def test_refused_before_anything_is_downloaded(self):
        volume = os.path.join(self.tmp, 'never-made')
        for over in ({'image': IMAGE.replace('4' * 64, '5' * 64)}, {'image': IMAGE.split('@')[0]},
                     {'lock_sha256': '0' * 64}, {'image_lock_sha256': '0' * 64}):
            code, got = self.at.run(self.at.install_argv(volume, **over))
            self.assertEqual((code, got['verdict']), (EI.EXIT_REFUSED, 'REFUSED'), over)
        doc = json.loads(read(self.at.image_lock).decode('utf-8'))
        doc['python']['version'] = '0.0.0'
        path = self.at.put('another-interpreter.json', json.dumps(doc))
        code, got = self.at.run(self.at.install_argv(volume, image_lock=path, image_lock_sha256=sha(read(path))))
        self.assertEqual(code, EI.EXIT_REFUSED)
        self.assertIn('the interpreter is Python', got['detail'])
        self.assertFalse(os.path.exists(volume))

    def test_an_earlier_attempts_unfinished_folder_is_removed_and_nothing_else(self):
        root = os.path.join(self.tmp, 'unfinished')
        for name in ('n.unfinished-0123456789abcdef', 'n.unfinished-short', 'other.unfinished-0123456789abcdef', 'n'):
            os.makedirs(os.path.join(root, name))
        os.symlink(os.path.join(root, 'n'), os.path.join(root, 'n.unfinished-fedcba9876543210'))
        EI.remove_unfinished(root, 'n', lambda text: None, EI.ABANDONED_SECONDS)       # a first attempt's: just begun
        self.assertEqual(len(os.listdir(root)), 5)
        os.makedirs(os.path.join(root, 'n.unfinished-00000000000000aa'))
        long_ago = os.stat(root).st_mtime - EI.ABANDONED_SECONDS - 60
        os.utime(os.path.join(root, 'n.unfinished-00000000000000aa'), (long_ago, long_ago))
        EI.remove_unfinished(root, 'n', lambda text: None, EI.ABANDONED_SECONDS)       # and one no pod can still write
        self.assertEqual(len(os.listdir(root)), 5)
        EI.remove_unfinished(root, 'n', lambda text: None)                             # a later attempt's
        self.assertEqual(sorted(os.listdir(root)), ['n', 'n.unfinished-fedcba9876543210', 'n.unfinished-short',
                                                    'other.unfinished-0123456789abcdef'])

    def test_no_key_reaches_pip(self):
        with mock.patch.dict(os.environ, {'RUNPOD_API_KEY': 'made-up', 'HF_TOKEN': 'made-up'}):
            self.assertFalse({'RUNPOD_API_KEY', 'HF_TOKEN'} & set(EI.plain_environment()))

    def test_the_check_passes_and_activates(self):
        python = self.at.make_python('another-pod')                              # no pip: the image's interpreter alone
        where = [python, '-I', '-c', 'import torch; print(torch.__file__)']
        self.assertNotEqual(subprocess.run(where, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode, 0)
        code, got = self.at.check(self.made, python=python, flags=['--activate'])
        self.assertEqual((code, got['verdict'], got['read']), (0, 'PASS', 'every name, size and time'), got)
        self.assertEqual(got['variables'], dict(EI.JOB_ENV))
        r = subprocess.run(where, stdout=subprocess.PIPE)
        self.assertTrue(r.stdout.decode('utf-8').startswith(self.made['folder']), r.stdout)
        code, _got = self.at.check(self.made, python=python, flags=['--every-byte', '--activate'])
        self.assertEqual(code, 0)                                                # and nothing was written into it

    def test_the_check_refuses_every_difference(self):
        def refused(made, word, flags=(), **over):
            code, got = self.at.check(made, flags=flags, **over)
            self.assertEqual((code, got.get('verdict')), (EI.EXIT_REFUSED, 'REFUSED'), (word, got))
            self.assertIn(word, got['detail'])
        refused(self.made, 'made in the image', image=IMAGE.replace('4' * 64, '5' * 64))
        refused(self.made, 'another lock', lock_sha256='0' * 64)
        refused(self.made, 'not the file named by its SHA-256', receipt_sha256='0' * 64)
        gone = self.copy('gone')
        os.unlink(os.path.join(gone['folder'], EI.SITE, 'torch', 'lib', 'libmade_up.so'))
        refused(gone, '1 absent')
        more = self.copy('more')
        with open(os.path.join(more['folder'], EI.SITE, 'torch', 'extra.py'), 'wb') as f:
            f.write(b'')
        refused(more, '1 not listed')
        longer = self.copy('longer')
        with open(os.path.join(longer['folder'], EI.SITE, 'torch', '__init__.py'), 'ab') as f:
            f.write(b'\n')
        refused(longer, '1 of another size')
        linked = self.copy('linked')
        os.symlink('/etc/hosts', os.path.join(linked['folder'], EI.SITE, 'torch', 'link'))
        refused(linked, 'neither a plain file nor a folder')

    def test_a_file_written_since_the_install_is_seen_by_every_pod(self):
        """Line 210: the pods that train and read compare names, sizes and times, so a write that keeps a file's size
        is seen there too, and nothing of the study runs on it. A volume that keeps times to the second refuses
        nothing. Bytes that change under an unchanged time are seen where every byte is read: at the install and on
        every stage pod."""
        same = self.copy('same-size')
        torch = os.path.join(same['folder'], EI.SITE, 'torch', '__init__.py')
        at = os.stat(torch).st_mtime
        with open(torch, 'r+b') as f:
            f.write(b'X')
        for later, word in ((60, '1 written since the install (torch/__init__.py)'), (0, None)):
            os.utime(torch, (at + later, at + later))
            code, got = self.at.check(same)
            self.assertEqual((code, word is None or word in got['detail']), (EI.EXIT_REFUSED if word else 0, True), got)
        code, got = self.at.check(same, flags=['--every-byte'])
        self.assertEqual(code, EI.EXIT_REFUSED)
        self.assertIn('not the bytes', got['detail'])
        rounded = self.copy('rounded')
        torch = os.path.join(rounded['folder'], EI.SITE, 'torch', '__init__.py')
        for kept in (int(at), int(at) + 1):                                      # the volume rounds down, or up
            os.utime(torch, (kept, kept))
            for flags in ([], ['--every-byte']):
                self.assertEqual(self.at.check(rounded, flags=flags)[0], 0)

    def test_the_check_reads_the_variables_back(self):
        env = dict(EI.JOB_ENV)
        del env['CUBLAS_WORKSPACE_CONFIG']
        code, got = self.at.check(self.made, env=env)
        self.assertEqual(code, EI.EXIT_REFUSED)
        self.assertIn('CUBLAS_WORKSPACE_CONFIG is not set', got['detail'])

    # ---- the two stages (u87_stage_job), in the made-up pod's interpreter

    def stage(self, name, doc, python=None, env=None, options=()):
        folder = tempfile.mkdtemp(prefix='stage-', dir=self.tmp)
        path, out = os.path.join(folder, 'inputs.json'), os.path.join(folder, 'out')
        data = json.dumps(dict(doc, schema='u87-stage-inputs/1', stage=name)).encode('ascii')
        with open(path, 'wb') as f:
            f.write(data)
        code, _last = self.at.run([name, '--inputs', path, '--inputs-sha256', sha(data), '--out', out] + list(options),
                                  'u87_stage_job', python=python, env=env)
        stage = os.path.join(out, 'STAGE.json')
        return code, json.loads(read(stage).decode('ascii')) if os.path.exists(stage) else None, out

    def environment_doc(self, volume, **over):
        return dict({'lock': [self.at.lock, sha(read(self.at.lock))], 'image': IMAGE, 'root': volume,
                     'image lock': [self.at.image_lock, sha(read(self.at.image_lock))]}, **over)

    def test_the_environment_stage(self):
        code, st, out = self.stage('environment', self.environment_doc(self.volume))
        self.assertEqual((code, st['outcome'], st['environment']['made']), (0, 'installed', False), st)
        self.assertEqual(sha(read(os.path.join(out, EI.RECEIPT_NAME))), self.made['receipt sha256'])   # its copy
        code, st, _out = self.stage('environment', self.environment_doc(self.volume, image=IMAGE.replace('4', '5')))
        self.assertEqual((code, st['outcome']), (0, 'refused'))                  # an outcome, never tried again
        with mock.patch.dict(self.at.wheels, {}):
            aside = self.at.wheels['torch'] + '.aside'
            os.rename(self.at.wheels['torch'], aside)
            try:
                code, st, _out = self.stage('environment', self.environment_doc(os.path.join(self.tmp, 'cut-short')))
            finally:
                os.rename(aside, self.at.wheels['torch'])
        self.assertEqual((code, st), (1, None))                                  # a failed attempt, which may be again

    def test_what_earlier_installs_left_unfinished_is_cleared_by_a_new_job(self):
        """An install cut off three times stops the command; given again, it is a new job whose own attempts count from
        one. Its command says how many there were before it, so that no part of a whole environment stays on the volume,
        paid for and in the way of the next."""
        volume = os.path.join(self.tmp, 'cut-off')
        left = os.path.basename(self.made['folder']) + '.unfinished-0123456789abcdef'
        os.makedirs(os.path.join(volume, left, EI.SITE, 'torch'))
        for options, kept in ((), True), (('--earlier-installs', '3'), False):
            shutil.copytree(self.made['folder'], os.path.join(volume, os.path.basename(self.made['folder'])))
            damaged = os.path.join(volume, os.path.basename(self.made['folder']), EI.RECEIPT_NAME)
            with open(damaged, 'r+b') as f:                                     # so that the job has one to make
                f.truncate(100)
            code, st, _out = self.stage('environment', self.environment_doc(volume), options=options)
            self.assertEqual((code, st['outcome'], st['environment']['made']), (0, 'installed', True), st)
            self.assertEqual(os.path.exists(os.path.join(volume, left)), kept, options)
            for name in os.listdir(volume):
                if name != left:
                    shutil.rmtree(os.path.join(volume, name))

    def test_the_start_up_stage(self):
        python = self.at.make_python('start-up-pod')
        self.assertEqual(self.at.check(self.made, python=python, flags=['--activate'])[0], 0)
        code, st, _out = self.stage('start-up', {'card': 'made up'}, python=python, env={'U87_MADE_UP_CARD': 'A5000'})
        self.assertEqual((code, st['outcome'], st['start up']['card']), (0, 'measured', 'A5000'), st)
        self.assertEqual(set(st['start up']['imports']), set(EI.JOB_IMPORTS))
        self.assertGreaterEqual(st['start up']['seconds'], st['start up']['first use of the card'])
        step = st['start up']['8-bit optimiser']                                 # the study's own, on the card, once
        self.assertEqual((round(step['moved'], 6), step['rate'], step['state held as']), (0.001, 0.001, 'torch.uint8'))
        for fault, word in (('not loaded', 'does not run on this card: RuntimeError: native library'),
                            ('does nothing', 'moved a row of ones by 0.0'), ('not in 8 bits', 'torch.float32')):
            code, st, _out = self.stage('start-up', {'card': 'made up'}, python=python,
                                        env={'U87_MADE_UP_CARD': 'A5000', 'U87_MADE_UP_OPTIMISER': fault})
            self.assertEqual((code, st['outcome']), (0, 'refused'), st)
            self.assertIn(word, st['detail'])
        code, st, _out = self.stage('start-up', {'card': 'made up'}, python=python)
        self.assertEqual((code, st['outcome']), (0, 'refused'))
        self.assertIn('no card', st['detail'])


class TBareEnvironment(unittest.TestCase):
    """N001: the entry code of a training and of a reading job, started where a variable is absent or differs, refuses
    before it imports torch or opens a file; with all of them set it goes past that check."""
    COMMANDS = {
        'u87_train.py': ['train', '--family', 'llama', '--seed', '1', '--record-dir', 'OUT', '--model-manifest', 'absent',
                         '--model-manifest-sha256', '0' * 64, '--tokeniser-dir', 'absent', '--base-dir', 'absent',
                         '--rate', '1e-5', '--line-id', 'a', '--phase-id', 'b', '--data', 'absent', '--data-sha256',
                         '0' * 64, '--budget', '16', '--out', 'absent'],
        'u87_train.py probe-memory': ['probe-memory', '--family', 'llama', '--seed', '1', '--record-dir', 'OUT',
                                      '--model-manifest', 'absent', '--model-manifest-sha256', '0' * 64,
                                      '--tokeniser-dir', 'absent', '--base-dir', 'absent'],
        'u87_read.py': ['read', '--family', 'llama', '--items', 'absent', '--items-sha256', '0' * 64, '--field', 'text',
                        '--cap', '512', '--label', 'a', '--model-manifest', 'absent', '--model-manifest-sha256', '0' * 64,
                        '--tokeniser-dir', 'absent', '--record-dir', 'OUT', '--base-dir', 'absent']}

    def start(self, name, env):
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([sys.executable, '-B', os.path.join(CODE, name.split()[0])]
                               + [out if a == 'OUT' else a for a in self.COMMANDS[name]], cwd=out,
                               env=dict({'PATH': os.environ.get('PATH', '/usr/bin:/bin')}, **env),
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return r.returncode, r.stderr.decode('utf-8', 'replace')

    def test_a_bare_environment_is_refused(self):
        for name in sorted(self.COMMANDS):
            code, err = self.start(name, {})
            self.assertEqual(code, 4, (name, err))
            for variable, _value in EI.JOB_ENV:
                self.assertIn(variable + ' is not set', err, name)

    def test_one_variable_absent_or_different_is_refused(self):
        for name in sorted(self.COMMANDS):
            for variable, _value in EI.JOB_ENV:
                for env in ({k: v for k, v in EI.JOB_ENV if k != variable}, dict(dict(EI.JOB_ENV), **{variable: 'x'})):
                    code, err = self.start(name, env)
                    self.assertEqual(code, 4, (name, variable, err))
                    self.assertIn('the job\'s variables are not the ones the code addendum fixes: %s is' % variable, err)

    def test_with_all_of_them_the_job_goes_past_the_check(self):
        for name in sorted(self.COMMANDS):
            code, err = self.start(name, dict(EI.JOB_ENV))
            self.assertNotIn('the job\'s variables', err)            # torch is absent, or else the manifest is
            self.assertNotEqual(code, 0, name)

    def test_what_a_manifest_keeps(self):
        env = dict(dict(EI.JOB_ENV), U87_IMAGE=IMAGE, U87_ENVIRONMENT_SHA256='e' * 64)
        self.assertEqual(EI.environment_record(env), {'variables': dict(EI.JOB_ENV), 'image': IMAGE,
                                                      'receipt_sha256': 'e' * 64})


class PodEnvironment(TO.MadeUp):
    """The made-up services with StudyServices' own environment stage, on the fake pods."""
    stage_venue = 'pod'
    _on_pod = O.StudyServices._on_pod
    install_environment = O.StudyServices.install_environment


class TOrchestrator(TO.Base):
    """The environment stage and the probe (u87_orchestrate 1.7) through the real runner and spending journal."""

    def setUp(self):
        TO.Base.setUp(self)
        self.services = PodEnvironment(self.world, self.LAYOUT)
        self.stages, self.faults = [], []
        small = mock.patch.object(O, 'LADDER_FILE_BYTES', 1000)                 # the fake keeps every file it is sent
        small.start()
        self.addCleanup(small.stop)
        jobs = self.world.behaviour

        def behaviour(job):
            if job.command[0] != 'sh' or 'u87_stage_job.py' not in job.command[2]:
                return jobs(job)
            stage = job.command[2].split('u87_stage_job.py ')[1].split(' ')[0]
            doc = json.loads(job.inputs['data/stage-%s.json' % stage].decode('ascii'))
            self.stages.append((stage, doc, job))
            st = {'schema': 'u87-stage/1', 'stage': stage}
            fault = self.faults.pop(0) if self.faults else None
            if fault == 'crash':
                return JobOutcome(seconds=60, exit_code=1)
            if fault == 'refused':
                st.update(outcome='refused', detail='made up')
            elif stage == 'environment':
                st.update(outcome='installed', environment={
                    'folder': doc['root'] + '/made-up', 'receipt sha256': '%064x' % len(self.stages), 'made': True})
            else:
                st.update(outcome='measured', **{'start up': {'card': doc['card'], 'seconds': 31.0, 'imports': {}}})
            return JobOutcome(seconds=200, outputs={
                'STAGE.json': json.dumps(st).encode('ascii'),
                'COUNTS.json': b'{"schema": "u87-counts/1", "kind": "stage", "tokens": 0}'})
        self.fake.behaviour = behaviour

    def probe_once(self):
        try:
            return self.open().probe()
        finally:
            self.close()

    def test_the_probe_installs_once_and_prints_both_cards_before_any_training_job(self):
        self.assertEqual(self.probe_once(), O.EXIT_DONE, self.lines)
        self.assertEqual([s for s, _d, _j in self.stages], ['environment', 'start-up', 'start-up'])
        _s, doc, job = self.stages[0]
        self.assertEqual((doc['image'], doc['root']), (self.config.image, '/workspace/u87/environment'))
        for rel in ('requirements.lock', 'u87_image_lock.json', 'u87_image_check.py'):       # the frozen code's own
            self.assertEqual(job.inputs['code/' + rel], read(os.path.join(CODE, rel)))
        starts = self.records('job-start')
        self.assertIsNone(starts[0]['environment'])                              # the one job that makes it
        named = {'folder': '/workspace/u87/environment/made-up', 'receipt_sha256': '%064x' % 1,
                 'lock_sha256': self.config.lock_sha256, 'every_byte': False, 'libraries': True}
        self.assertEqual([(s['card'], s['environment']) for s in starts[1:]], [(A5000, named), (A40, named)])
        printed = [line for line in self.lines if 'a job starts its own work' in line]
        self.assertEqual([line.split(':')[0] for line in printed], [A5000, A40])
        got = self.records('orch-start-up')
        self.assertEqual([(r['check_seconds'], r['load_seconds']) for r in got], [(2.5, 31.0)] * 2)
        self.assertTrue(all(r['pod_seconds'] >= 30 for r in got))                # the fake pod's start is 30 seconds
        self.assertIn('--earlier-installs 0', job.command[2])                    # the journal's first install
        # Money: three stage reservations before their pods, at each card's price, no charge line, nothing trained.
        reserved = self.records('money-stage-reserve')
        self.assertEqual([(r['price_micro_per_hour'], r['seconds_worst']) for r in reserved],
                         [(270000, 5400 + 5880), (270000, 1800 + 5880), (590000, 1800 + 5880)])
        self.assertEqual((self.records('money-charge'), self.records('money-job-reserve')), ([], []))
        # A second start pays for nothing more; tests that fail on the pod are named, before the study has begun.
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        self.assertEqual(len(self.records('job-start')), 3)
        self.services.run_tests = lambda rehearsal=False: (not rehearsal, 'FAILED: test_u87_a.T.test_y; 7 tests ran')
        self.assertEqual(self.probe_once(), O.EXIT_PERSON)
        self.assertIn('test_u87_a.T.test_y', self.status()['why'])

    def test_the_ladders_file_has_a_line_of_its_own(self):
        """A ladder reading is sent the whole ladder while its pod is already paid for (line 282 counts it in every
        throughput), so the probe sends its start-up pods a file of that size and prints the time apart."""
        real = self.fake.upload_file

        def upload(iid, local, remote, sha256, deadline):
            self.clock.advance(12 if remote.endswith('/in/data/ladder-size.bin') else 1)
            return real(iid, local, remote, sha256, deadline)
        self.fake.upload_file = upload
        self.assertEqual(self.probe_once(), O.EXIT_DONE, self.lines)
        got = self.records('orch-start-up')
        self.assertEqual([(r['ladder_upload_seconds'], r['ladder_upload_bytes']) for r in got], [(12.0, 1000)] * 2)
        last = [r for r in self.records('job-start') if r['card'] == A40][0]
        times = {r['event']: r['utc_ns'] for r in self.records() if r.get('job_key') == last['job_key']
                 and r['event'] in ('instance-create-request', 'job-launched')}
        whole = (times['job-launched'] - times['instance-create-request']) / 1e9
        self.assertEqual(got[1]['pod_seconds'], round(whole - 12, 1))             # and in no other figure
        own = [line for line in self.lines if 'a ladder reading is also sent the ladder\'s file' in line]
        self.assertEqual([line.split(':')[0] for line in own], [A5000, A40])
        self.assertIn('which took 12 seconds more', own[0])

    def test_a_data_centre_without_the_fallback_card_still_rehearses_the_tests(self):
        """The free probe asks for the primary card alone (u87_pod_probe), so the volume may stand where no fallback
        card is to be had: that must cost the rehearsal nothing."""
        seen = []

        def run_tests(rehearsal=False):
            seen.append((rehearsal, [s['card'] for s in self.records_open()]))
            self.fake.faults['no_card'] = 1                                      # the next card asked for is not there
            return True, 'made-up tests pass'
        self.services.run_tests = run_tests
        self.assertEqual(self.probe_once(), O.EXIT_WAITING, self.lines)
        self.assertEqual(seen, [(True, [A5000, A5000])])                         # the install and the A5000's start-up
        self.assertIn('no %s card' % A40, self.status()['why'])
        self.assertEqual(self.probe_once(), O.EXIT_WAITING)                      # and again, for nothing but the A40
        self.services.run_tests = lambda rehearsal=False: (True, 'made-up tests pass')
        self.assertEqual(self.probe_once(), O.EXIT_DONE, self.lines[-3:])
        self.assertEqual([s for s, _d, _j in self.stages], ['environment', 'start-up', 'start-up'])

    def records_open(self):
        return [r for r in self.j.records() if r['event'] == 'job-start']

    def test_the_run_installs_it_where_the_probe_has_not_and_every_job_names_it(self):
        self.world.good_rate = {'llama': '1e-5', 'gemma': None}                  # ends at the calibration
        self.assertEqual(self.run_once(), O.EXIT_STOPPED, self.lines[-3:])
        starts = self.records('job-start')
        self.assertEqual([s['environment'] is None for s in starts], [True] + [False] * (len(starts) - 1))
        self.assertGreater(len(starts), 10)
        self.assertEqual(set((s['environment']['every_byte'], s['environment']['libraries']) for s in starts[1:]),
                         {(False, True)})                                        # every one a training or reading job
        self.assertEqual(len(self.records('orch-environment')), 1)
        self.assertTrue(any(line.startswith('the environment stands at ') for line in self.lines))

    def installs(self):
        return [s for s, _d, _j in self.stages].count('environment')

    def test_a_refused_environment_is_made_sound_in_place_and_the_job_tried_again(self):
        """Line 289: "One command, run, carries steps 4 to 13 and stops only for the author's own acts." A pod that
        refuses the folder ran nothing: the environment step runs again, a new job, and the study's job is tried again
        within line 256's three attempts, in the same command and with nobody asked."""
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        self.fake.environment_refused = 1
        self.world.good_rate = {'llama': None, 'gemma': None}                    # ends at the calibration's own stop
        self.assertEqual(self.run_once(), O.EXIT_STOPPED, self.lines[-3:])
        self.assertEqual([r['receipt_sha256'] for r in self.records('orch-environment-refused')], ['%064x' % 1])
        failures = [r for r in self.records('orch-job') if r['failure']]
        self.assertEqual([r['outcome'] for r in failures], [rn.ENVIRONMENT_REFUSED])
        again = [r for r in self.records('job-start') if r['label'] == failures[0]['label']]
        self.assertEqual([s['environment']['receipt_sha256'] for s in again], ['%064x' % 1, '%064x' % 4])
        self.assertEqual((self.installs(), len(self.records('orch-environment'))), (2, 2))
        self.assertEqual(self.records('orch-needs-person'), [])

    def test_a_third_refusal_is_a_third_failure(self):
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        self.fake.environment_refused = 3
        self.world.good_rate = {'llama': None, 'gemma': None}
        self.assertEqual(self.run_once(), O.EXIT_INCOMPLETE)
        self.assertEqual(self.records('orch-stop')[-1]['rule'], 'line 256')
        self.assertEqual(self.installs(), 3)                                     # one before each attempt after it

    def test_only_a_refusal_of_the_folder_that_stands_has_it_made_again(self):
        """Two jobs can start on one folder; the second's refusal, read after the first's had another made, names the
        folder no job is given any more."""
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        orch = self.open()
        try:
            for receipt, stands in (('9' * 64, True), ('%064x' % 1, False)):
                self.j.append('orch-environment-refused', job_key='made-up/attempt-1', why='made up',
                              receipt_sha256=receipt)
                self.assertEqual(orch.environment() is not None, stands)
        finally:
            self.close()

    def test_jobs_in_flight_wait_for_one_install_and_stop_together_where_it_cannot_be_made(self):
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        for faults, made, installs in ((['crash', None], True, 3), (['refused'], False, 4)):
            orch = self.open()
            try:
                self.j.append('orch-environment-refused', job_key='made-up/attempt-1', why='made up',
                              receipt_sha256=self.records_of('orch-environment')[-1]['receipt_sha256'])
                self.faults = list(faults)
                results = []

                def ask():
                    try:
                        results.append(orch._environment_now().receipt_sha256)
                    except O.NeedsPerson as e:
                        results.append(str(e))
                threads = [O.threading.Thread(target=ask) for _ in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            finally:
                self.close()
            self.assertEqual(self.installs(), installs, results)                 # one job, its two attempts, or none
            self.assertEqual((len(results), len(set(results))), (6, 1), results)
            self.assertEqual('refused' not in results[0], made, results)

    def test_a_refusal_written_as_the_install_ends_leaves_the_waiting_job_its_environment(self):
        """A pod that started before may refuse the same folder in the moment after the install has read it whole. The
        job that asked for it is given it all the same, its own pod checks it, and the next job has it read again."""
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        orch = self.open()

        def refused(_text=None):
            self.j.append('orch-environment-refused', job_key='made-up/attempt-1', why='made up',
                          receipt_sha256=self.records_of('orch-environment')[-1]['receipt_sha256'])
        try:
            refused()
            orch.p = refused                                                     # its last act: the line it prints
            got = orch._environment_now()
            self.assertEqual(got.receipt_sha256, self.records_of('orch-environment')[-1]['receipt_sha256'])
            self.assertIsNone(orch.environment())
        finally:
            self.close()

    def records_of(self, event):
        return [r for r in self.j.records() if r['event'] == event]

    def test_a_stopped_install_runs_afresh_once_a_person_has_started_the_command_again(self):
        """The first pod ever made for the unit is the likeliest to fail, and its cause may be a passing one, or be
        mended in the code or the config: none of it may leave the unit folder unable to go on."""
        self.faults = ['crash'] * 3
        self.assertEqual(self.probe_once(), O.EXIT_PERSON)
        self.assertIn('failed three times', self.status()['why'])
        self.assertEqual(len(self.stages), 3)
        self.faults = ['refused']                                                # started again: a refusal this time
        self.assertEqual(self.probe_once(), O.EXIT_PERSON)
        self.assertIn('refused: made up', self.status()['why'])
        self.assertEqual(len(self.stages), 4)
        before = [re.search(r'--earlier-installs (\d+)$', j.command[2]).group(1) for _s, _d, j in self.stages]
        self.assertEqual(before, ['0', '0', '0', '3'])                           # what the new job may clear up after
        self.config = O.dataclasses.replace(                                     # the config names the other registry
            self.config, image='registry.example/library/python@' + self.config.image.split('@')[1])
        self.faults = ['crash']
        self.assertEqual(self.probe_once(), O.EXIT_DONE, self.lines[-3:])
        self.assertEqual([s for s, _d, _j in self.stages], ['environment'] * 6 + ['start-up'] * 2)
        self.assertEqual(len(set(r['name'] for r in self.records('orch-stage-job'))), 3)
        paths = O.pod_code_inputs(CODE)
        same = O.named_by_content('a', {'x': 1}, [], paths)
        self.assertEqual(same, O.named_by_content('a', {'x': 1}, [], tuple(reversed(paths))))
        mended = ((paths[0][0], paths[0][1], '0' * 64),) + tuple(paths[1:])
        for other in (O.named_by_content('a', {'x': 2}, [], paths), O.named_by_content('a', {'x': 1}, [], mended),
                      O.named_by_content('a', {'x': 1}, [(__file__, 'code/more.py')], paths)):
            self.assertNotEqual(other, same)

    def test_another_pin_or_volume_is_installed_anew_until_the_study_begins(self):
        """The probe is there to show whether the image, the lock and the data centre serve, so the same unit folder
        must be able to go on where one of them is changed on its word. Once a pod has made, trained, read or counted
        anything of the study, such a change stops for a person: one environment serves both calculations (line 184)."""
        self.assertEqual(self.probe_once(), O.EXIT_DONE)
        first, digest = self.config, self.config.image.split('@')[1]
        # The same digest under another registry's name is the same image: the folder on the volume stands.
        self.config = O.dataclasses.replace(first, image='registry.example/library/python@' + digest)
        self.assertEqual(self.probe_once(), O.EXIT_DONE, self.lines[-3:])
        self.assertEqual((len(self.records('orch-environment')), len(self.stages)), (1, 3))
        changed = ({'lock_sha256': '9' * 64}, {'image': first.image.replace(digest, 'sha256:' + '9' * 64)},
                   {'volume_id': 'another-volume'})
        for i, over in enumerate(changed, 2):
            self.config = O.dataclasses.replace(first, **over)
            self.assertEqual(self.probe_once(), O.EXIT_DONE, self.lines[-3:])
            self.assertEqual(len(self.records('orch-environment')), i, over)
            self.assertEqual([s for s, _d, _j in self.stages[-3:]], ['environment', 'start-up', 'start-up'], over)
            self.assertEqual(len(self.stages), 3 * i)                            # and each card's start-up from it
        orch = self.open()
        try:
            self.assertIsNotNone(orch.environment())
            orch.c = O.dataclasses.replace(self.config, lock_sha256='8' * 64)
            self.assertIsNone(orch.environment())
            self.j.append('job-start', unit='stage|seed', job_key='made-up/attempt-1')       # the study has begun
            for refused_since in (False, True):                                  # nor does a refusal let one in
                with self.assertRaises(O.NeedsPerson) as e:
                    orch.environment()
                self.assertIn('than the study began with', str(e.exception))
                self.j.append('orch-environment-refused', job_key='made-up/attempt-1', why='made up',
                              receipt_sha256=self.records_of('orch-environment')[-1]['receipt_sha256'])
            orch.c = self.config
            self.assertIsNone(orch.environment())                                # the study's own is asked for again
        finally:
            self.close()


class Walked(O.StudyServices):
    """The study's own services, but for the code's own tests, which every suite's run is already, and the sealed
    name and value, which are made up."""
    PATTERN_CHECK_EACH = 1

    def field_label(self):
        return 'zq walk stand-in label'

    def value(self):
        return 'ZQ0WALK0VALUE'

    def run_tests(self, rehearsal=False):
        self.rehearsed = rehearsal
        return True, 'the code\'s own tests: not run in this walk'


class TTheProbeWalkedWhole(unittest.TestCase):
    """The probe from an empty volume through the study's own orchestrator, runner, spending journal, pod wrapper,
    stage job, installer, check and image check, with real pip, on the real clock. Made up: the provider, whose pods are
    processes of this machine and whose volume is a folder; four small wheels with the lock and the image lock that name
    them; and the code's own tests. The installer the made-up pods are sent differs in two lines: the wheels' address,
    which is this folder's, and the number of its threads."""

    def test_first_pod_empty_volume_then_the_command_again(self):
        self.d = tempfile.mkdtemp(prefix='u87-walk-')
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        at = Installed(os.path.join(self.d, 'made-up'))
        for name, old, new in (('u87_image_check.py', b'', b''),
                               ('u87_env_install.py', b"WHEEL_ADDRESS = 'https://files.pythonhosted.org/'",
                                b"WHEEL_ADDRESS = 'file://'"),
                               ('u87_env_install.py', b'THREADS = 8 ', b'THREADS = 1 ')):
            here = os.path.join(at.root, name)
            text = read(here if os.path.exists(here) else os.path.join(CODE, name))
            self.assertEqual(text.count(old), 1 if old else len(text) + 1)
            with open(here, 'wb') as f:
                f.write(text.replace(old, new) if old else text)
        volume = os.path.join(self.d, 'vol')
        config = O.Config(
            unit_dir=os.path.join(self.d, 'unit'), component='abcde', image=at.image, lock_sha256=sha(read(at.lock)),
            remote_root=volume + '/u87', volume_id='vol1', volume_mount=volume, data_centre=None,
            code_inputs=tuple((p, rel, h) if rel != 'code/u87_env_install.py' else
                              (os.path.join(at.root, 'u87_env_install.py'), rel,
                               sha(read(os.path.join(at.root, 'u87_env_install.py'))))
                              for p, rel, h in O.pod_code_inputs(CODE)),
            manifests={}, eos=TO.EOS, storage_gb='50', storage_months=2, in_flight=1, remote_python=at.python,
            primary_card=A5000, fallback_card=A40)
        os.makedirs(config.unit_dir)
        fake = FakeRunPod(time, start_seconds=0, local_exec=True)
        os.rmdir(fake._root)
        fake._root = '/'                                                         # a pod's paths are this folder's own
        pth = os.path.join(subprocess.run([at.python, '-I', '-c', 'import site; print(site.getsitepackages()[0])'],
                                          stdout=subprocess.PIPE, check=True).stdout.decode().strip(), EI.PTH_NAME)
        launch, launched = fake._launch, []

        def fresh_pod(pod, args, env):                                           # no pod keeps another's activation
            if os.path.exists(pth):
                os.remove(pth)
            launched.append((args[:args.index('--')], env))
            return launch(pod, args, env)
        fake._launch = fresh_pod
        lines, records = [], []

        def probe():
            j = journal_mod.Journal(os.path.join(config.unit_dir, 'journal.jsonl'), session='s%d' % len(records))
            try:
                runner = rn.RemoteRunner(j, O.OrchMeter(j), fake, 'u87w-')
                return O.Orchestrator(config, j, runner._meter, runner, Walked({}, 'abcde', 'M.json', 'a' * 64), None,
                                      print_line=lines.append).probe()
            finally:
                records[:] = j.records()
                j.close()
        polls = mock.patch.multiple(rn, JOB_POLL_SECONDS=0.2, START_POLL_SECONDS=0.05)
        with polls, mock.patch.object(O, 'HERE', at.root), mock.patch.object(O, 'LADDER_FILE_BYTES', 1000), \
                mock.patch.dict(os.environ, {'U87_MADE_UP_CARD': 'made-up card'}):
            self.assertEqual(probe(), O.EXIT_DONE, lines)
            self.assertEqual(probe(), O.EXIT_DONE, lines)                        # which makes no pod

        def of(event):
            return [r for r in records if r['event'] == event]
        starts, stood = of('job-start'), of('orch-environment')
        self.assertEqual([(r['unit'].split('-')[0], (r['environment'] or {}).get('receipt_sha256')) for r in starts],
                         [('stage|environment', None)] + [('stage|start', stood[0]['receipt_sha256'])] * 2)
        self.assertEqual((len(stood), stood[0]['record']['made']), (1, True))
        self.assertEqual(sha(read(os.path.join(stood[0]['folder'], EI.RECEIPT_NAME))), stood[0]['receipt_sha256'])
        self.assertEqual(os.listdir(os.path.dirname(stood[0]['folder'])), [os.path.basename(stood[0]['folder'])])
        for args, env in launched:
            self.assertEqual({k: env.get(k) for k, _v in EI.JOB_ENV}, dict(EI.JOB_ENV))
        self.assertEqual(['--libraries' in args for args, _env in launched], [False, True, True])
        self.assertTrue(all(tuple(r.env) == EI.JOB_ENV for r in fake.requests))
        # The money: each pod reserved before it is asked for, ended once, its shadow its metered time at its price.
        reserved = {r['reservation']: r for r in of('money-stage-reserve')}
        self.assertEqual([r['worst_usd_micro'] for r in reserved.values()], [846000, 576000, 1258667])
        ended = of('money-stage-ended')
        self.assertEqual(sorted(r['reservation'] for r in ended), sorted(reserved))
        for r in ended:
            of_it = reserved[r['reservation']]
            self.assertEqual(r['shadow_usd_micro'], money.charge_for_ns(of_it['price_micro_per_hour'], r['metered_ns']))
            self.assertLess(r['shadow_usd_micro'], of_it['worst_usd_micro'])
        order = [r['event'] for r in records if r['event'] in ('money-stage-reserve', 'instance-create-request')]
        self.assertEqual(order, ['money-stage-reserve', 'instance-create-request'] * 3)
        self.assertEqual(of('money-charge'), [])


def every_text():
    """(path from the addendum's folder, text) of each file of the code and, where it stands beside it, of the pack."""
    at = os.path.dirname(CODE)
    for part in ('code', 'verify'):
        for folder, dirs, names in os.walk(os.path.join(at, part)):
            dirs[:] = sorted(d for d in dirs if d != '__pycache__')
            for n in sorted(names):
                if not n.endswith('.pyc') and n not in O.StudyServices.SEALED_CODE_NAMES:       # never opened here
                    path = os.path.join(folder, n)
                    yield os.path.relpath(path, at), read(path).decode('utf-8')


class TWords(unittest.TestCase):
    def test_no_file_names_a_private_folder(self):
        """The code is public: no file of it says where anything stands on the machine it was written on. The names are
        joined here from parts, so that this file does not hold them either."""
        private = re.compile('|'.join(('/Us' + 'ers/', 'apps-' + 'script-', 'pm/' + 'research', 'Eden' + '-Lab',
                                       'LANE-' + 'CODE')))
        self.assertEqual([(rel, m.group(0)) for rel, text in every_text() for m in private.finditer(text)], [])

    def test_no_file_puts_the_libraries_in_the_published_image(self):
        """E1505: the published image holds Python alone; a reader sent to run a check "inside" it would find no
        library."""
        wrong = 'inside the ' + 'environment image'
        self.assertEqual([rel for rel, text in every_text() if wrong in ' '.join(text.split())], [])


class TNoDashes(unittest.TestCase):
    def test_no_dashes(self):
        for rel in ('u87_env_install.py', 'u87_suite.py', 'u87_pod_faults.py', 'u87_pod_job.py', 'u87_pod_probe.py',
                    'u87_train.py', 'u87_read.py', 'u87_runpod.py', 'u87_lang.py', 'u87_printed_hashes.py',
                    'u87_orchestrate.py', 'u87_stage_job.py', 'u87_runner.py', os.path.join('ci', 'CI-README.md'),
                    os.path.join('ci', 'u87-image-and-torch-tests.yml'), os.path.join('tests', 'test_u87_env.py'),
                    os.path.join('tests', 'test_u87_runner.py'), os.path.join('tests', 'test_u87_rehearsals.py')):
            text = read(os.path.join(CODE, rel)).decode('utf-8')
            self.assertNotIn(chr(0x2013), text, rel)
            self.assertNotIn(chr(0x2014), text, rel)


if __name__ == '__main__':
    unittest.main(verbosity=1)
