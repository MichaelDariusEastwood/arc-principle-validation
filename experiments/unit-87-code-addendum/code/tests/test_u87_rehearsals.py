#!/usr/bin/env python3
"""Two standing rehearsals of Unit 87's launch (decision E1505; the internal code review's findings F1 to F3 of 23
December 2026). Each works in a clean folder that holds only what the deposit holds, so that nothing of this machine's
own folders can stand in for a file the run will not have.

  T1, the launch rehearsal   every command the addendum's documents print (each program's own words, the notes beside
                             the code, the check-it-yourself pack, and the run sheet with the lab folder's other guides
                             where U87_LAB names that folder) is started from another folder, in the exact mode it
                             prints (-I, -I -B or neither), with --help; and the author's launch command is started
                             with an empty run config. Each must get past its imports and, where it fails, fail with the
                             program's own refusal: never a traceback. Every SHA-256 a document prints beside a file is
                             that file's (u87_printed_hashes.py), and every command of a guide that leaves no blank to
                             fill is started exactly as it is printed, in a copy of the unit folder.
  T2, the upload rehearsal   the pod's test step (u87_stage_job tests) runs in an attempt folder holding exactly the
                             files the upload list sends (u87_orchestrate.StudyServices.tests_on_pod), and nothing else.
                             It must pass there, with every test its suites define run or left out by name.

T2 is the step itself, so it is skipped inside the step (U87_STEP4, which u87_stage_job sets), on the pod as here.
Made-up data only; no network, no key, no sealed file. Run: python3 -I test_u87_rehearsals.py
The lab folder is not in the deposit, so its guides are read only where they are pointed at, once that folder has been
rebuilt and before it is sealed:
  U87_LAB=FOLDER python3 -I test_u87_rehearsals.py T1LaunchRehearsal
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
for p in (CODE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import u87_orchestrate as O                           # noqa: E402
import u87_printed_hashes as PH                       # noqa: E402

LAB = os.environ.get('U87_LAB') or None                                     # read only, where it is pointed at
LAB_GUIDES = ('START-HERE.md', 'kit/RUN-SHEET.md', 'kit/STEP-BY-STEP.md', 'kit/STEPS.json')
LAB_FILES = ('deposit/config', 'deposit/spec', 'deposit/second', 'kit/frozen-design', 'kit')
NOT_DEPOSITED = O.StudyServices.SEALED_CODE_NAMES                           # E1363 (2)
# A printed command: the interpreter, its options, a program of the unit's by name (its folder as printed is left out:
# each is started from the clean folder), then the word after it, a sub-command where the program has one.
COMMAND = re.compile(r'(?:\bpython3?|\$PY|/usr/bin/python3)((?: -[A-Za-z]+(?: [a-z]+::[A-Za-z]+)?)*) '
                     r'(?:[^\s\'"`]*/)?([a-z0-9_]*u87[a-z0-9_]*\.py)(?: +([a-z][a-z-]+)\b)?')
MODES = ('-I', '-B')
# What a person fills before giving a command, as the guides and the programs' own words write it: <A BLANK>, a word all
# in capitals (but for a variable's name after an option that asks for one), or [an option].
BLANK = re.compile(r'<[^>]*>|(?<![A-Za-z0-9_$/.-])(?<!-env )[A-Z][A-Z0-9_]*(?:\.[a-z]+)?(?![A-Za-z0-9_=])|\.\.\.|\[')
HAS_COMMANDS = ('u87_orchestrate.py', 'u87_manifest_check.py', 'u87_model_fetch.py', 'u87_train.py', 'u87_read.py',
                'u87_stage_job.py', 'u87_record.py', 'u87_report.py', 'u87_draw.py', 'u87_analysis.py',
                'u87_env_install.py', 'u87_preflight_record.py')


def copy_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


def clean_folder(root):
    """What the deposits hold, and nothing else: the code addendum (code/) and, where it stands beside this code, the
    check-it-yourself pack (verify/), without the two sealed files, compiled files and before-copies."""
    for part in ('code', 'verify'):
        for folder, dirs, names in os.walk(os.path.join(ADDENDUM, part)):
            dirs[:] = sorted(d for d in dirs if d != '__pycache__')
            for n in sorted(names):
                if n not in NOT_DEPOSITED and not n.endswith('.pyc') and '.before-' not in n:
                    src = os.path.join(folder, n)
                    copy_file(src, os.path.join(root, os.path.relpath(src, ADDENDUM)))
    return os.path.join(root, 'code')


def sha_file(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def bare_environment(folder, **more):
    """What a rehearsed command is given: a path to its programs, and none of this session's variables."""
    return dict({'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': folder, 'TMPDIR': folder}, **more)


def files_by_name(root):
    out = {}
    for folder, _dirs, names in os.walk(root):
        for n in names:
            out.setdefault(n, []).append(os.path.join(folder, n))
    return out


class T1LaunchRehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='u87-t1-')
        cls.unit = os.path.join(cls.tmp, 'unit')
        cls.code = clean_folder(cls.unit)
        cls.other = os.path.join(cls.tmp, 'another-folder')
        os.makedirs(cls.other)
        cls.files = files_by_name(cls.unit)
        cls.documents = [(path, os.path.relpath(path, cls.unit)) for n, paths in sorted(cls.files.items())
                         for path in paths if n.endswith(('.py', '.md')) and n != os.path.basename(__file__)]
        readme = os.path.join(ADDENDUM, 'README.md')                         # the folder's own, in the repository
        cls.documents += [(readme, 'README.md')] if os.path.isfile(readme) else []
        cls.guides = []
        if LAB and not os.environ.get('U87_STEP4'):                          # inside the step, as on a pod: not here
            cls.guides = [(os.path.join(LAB, *name.split('/')), 'the lab folder\'s ' + name) for name in LAB_GUIDES]
            cls.documents += cls.guides
            tool = os.path.join(LAB, 'kit', 'tools', 'u87_preflight_record.py')      # the lab's own, printed there
            mine = os.path.join(cls.tmp, 'lab', os.path.basename(tool))
            os.makedirs(os.path.dirname(mine))
            shutil.copyfile(tool, mine)
            cls.files.setdefault(os.path.basename(tool), []).append(mine)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def printed(self):
        """Every command the documents print: {(options, program, its sub-command or ''): where it is printed}."""
        found = {}
        for path, name in self.documents:
            with open(path, encoding='utf-8') as f:
                for i, line in enumerate(f, 1):
                    for m in COMMAND.finditer(line):
                        options = tuple(x for x in m.group(1).split() if x in MODES)
                        sub = (m.group(3) or '') if m.group(2) in HAS_COMMANDS else ''
                        found.setdefault((options, m.group(2), sub), '%s, line %d' % (name, i))
        return found

    def start(self, options, program, args):
        """A command started from another folder: its exit status (None where it is in no deposit) and its errors."""
        if program not in self.files:
            return None, ''
        r = subprocess.run([sys.executable] + list(options) + [self.files[program][0]] + args, cwd=self.other,
                           env=bare_environment(self.other), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=600)
        return r.returncode, r.stderr.decode('utf-8', 'replace')

    def rehearsed_unit(self):
        """The run's unit folder as the run sheet's first step makes it: the code unpacked, a run config beside it."""
        root = os.path.join(self.tmp, 'lab-copy')
        unit = os.path.join(root, 'unit')
        if not os.path.isdir(unit):
            shutil.copytree(self.code, os.path.join(unit, 'code'))
            os.makedirs(os.path.join(unit, 'workspace', 'author'))
            os.makedirs(os.path.join(unit, 'run'))
            with open(os.path.join(unit, 'u87-run-config.json'), 'w', encoding='ascii') as f:
                f.write('{"schema": "u87-run-config/1", "image": "TODO: made up"}\n')
        return root, unit

    def start_as_printed(self, line):
        """One printed line in a shell, in the copy of the unit folder, with the run sheet's own variables and no key.
        Two things differ from the line as printed. A folder of this machine that it names whole is read as the copy,
        so that nothing outside it can be written; and the run config is a made-up one that still holds a blank, named
        by its own hash, so that no command goes past the binding to a sealed file or a provider."""
        root, unit = self.rehearsed_unit()
        line = re.sub(r'/[^\s"\']*/unit-87(?=[/"\'\s;]|$)', root, line).replace('/usr/bin/python3 ', '$PY ')
        line = line if shutil.which('caffeinate') else line.replace('caffeinate -i ', '')     # a Mac's own program
        line = re.sub(r'(?<=--config-sha256 )[0-9a-f]{64}', sha_file(os.path.join(unit, 'u87-run-config.json')), line)
        for path in re.findall(r'(?<![\w$.])/[^\s"\';]+', line):
            self.assertTrue(path.startswith(root), 'it names %s' % path)
        env = bare_environment(self.other, UNIT=unit, PY=sys.executable)
        r = subprocess.run(['sh', '-c', line], cwd=unit, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=600)
        return r.stdout.decode('utf-8', 'replace')

    @staticmethod
    def lines_of(path):
        """A guide's lines, or every line of every text a JSON guide holds."""
        with open(path, encoding='utf-8') as f:
            text = f.read()
        if not path.endswith('.json'):
            return text.split('\n')
        texts, stack = [], [json.loads(text)]
        while stack:
            v = stack.pop()
            stack += list(v.values()) if isinstance(v, dict) else v if isinstance(v, list) else []
            texts += v.split('\n') if isinstance(v, str) else []
        return texts

    def as_printed(self, path):
        """A guide's commands that start a program of the unit and leave no blank, each as its whole line."""
        return [line.strip() for line in self.lines_of(path)
                for m in [COMMAND.search(line)] if m and not BLANK.search(line[m.start():]) and '`' not in line]

    def assert_own_words(self, code, err):
        self.assertIsNotNone(code, 'printed in a command, and in no deposit')
        self.assertNotIn('Traceback (most recent call last)', err, 'a traceback, not the program\'s own refusal')
        self.assertNotIn('No module named', err)

    def test_the_authors_launch_command_with_an_empty_run_config(self):
        """Run sheet step 4.1 word for word but for the run config, which is empty: the run must refuse it itself, and
        so must every command that takes the same arguments."""
        config = os.path.join(self.other, 'u87-run-config.json')
        with open(config, 'w', encoding='ascii') as f:
            f.write('{}\n')
        binding = os.path.join(self.code, 'u87_binding.py')
        unit = os.path.join(self.other, 'unit')
        for cmd in ('run', 'probe', 'record-no-repair', 'record-count-shown'):
            with self.subTest(command=cmd):
                code, err = self.start(('-I', '-B'), 'u87_orchestrate.py',
                                       [cmd, '--binding', binding, '--binding-sha256', sha_file(binding), '--config',
                                        config, '--config-sha256', sha_file(config), '--unit-dir', unit])
                self.assert_own_words(code, err)
                self.assertEqual(code, O.EXIT_REFUSED, err[-600:])
                self.assertIn('refused: the run config is not in the form', err)
        self.assertFalse(os.path.exists(unit))                                       # nothing was built

    def test_a_file_that_is_absent_or_not_in_its_form_is_one_line(self):
        """A mistyped path, or a file cut short, must read as a refusal to the person who gave the command."""
        binding = os.path.join(self.code, 'u87_binding.py')
        config = os.path.join(self.other, 'cut-short.json')
        with open(config, 'w', encoding='ascii') as f:
            f.write('{"schema": ')
        absent, unit = os.path.join(self.other, 'absent'), os.path.join(self.other, 'u')
        for what, b, c in (('no run config', binding, absent), ('half a run config', binding, config),
                           ('no binding', absent, config)):
            with self.subTest(what=what):
                code, err = self.start(('-I', '-B'), 'u87_orchestrate.py',
                                       ['run', '--binding', b, '--binding-sha256', sha_file(binding), '--config', c,
                                        '--config-sha256', sha_file(config), '--unit-dir', unit])
                self.assert_own_words(code, err)
                self.assertEqual((code, err.count('\n')), (O.EXIT_REFUSED, 1), err[-600:])
                self.assertTrue(err.startswith('refused: '), err)

    def test_a_command_given_a_file_that_is_not_there_says_so_in_one_line(self):
        absent, out = os.path.join(self.other, 'absent.json'), os.path.join(self.other, 'never-written')
        for program, args, ended in (
                ('u87_report.py', ['render', '--analysis', absent, '--out', out], 3),
                ('u87_report.py', ['render', '--stop', absent, '--out', out], 3),
                ('u87_counter_b.py', ['--table', absent, '--value-file', absent, '--out', out], 2),
                ('build_forms_u87.py', ['--code', absent, '--out', out], 1),
                ('build_forms_u87.py', ['--code', absent, '--refresh'], 1),
                ('plant_u87.py', ['F01', '--unit', absent, '--params', absent], 2)):
            if program not in self.files:                                    # the pack is not sent to a pod
                continue
            with self.subTest(program=program, args=args):
                code, err = self.start(('-I', '-B'), program, args)
                self.assert_own_words(code, err)
                self.assertEqual((code, err.count('\n')), (ended, 1), err[-600:])
                self.assertIn('refused: ', err.lower())
                self.assertIn('absent.json', err)
        self.assertFalse(os.path.exists(out))

    def test_every_hash_a_document_prints_beside_a_file_is_that_files(self):
        for path, name in self.documents:
            with self.subTest(document=name), open(path, encoding='utf-8') as f:
                folders = [self.unit] + ([os.path.join(LAB, *d.split('/')) for d in LAB_FILES] if LAB else [])
                self.assertEqual(PH.wrong(f.read(), folders, every=(path, name) in self.guides), [])

    def test_a_guides_commands_start_as_they_are_printed(self):
        """The lab folder's guides, where they are pointed at; and always a made-up guide that prints the run sheet's
        own commands. The same guide with one hash of an earlier version must be caught, by the printed-hash check and
        by the command itself."""
        _root, unit = self.rehearsed_unit()
        binding = sha_file(os.path.join(self.code, 'u87_binding.py'))
        words = '--binding code/u87_binding.py --binding-sha256 %s --config u87-run-config.json --config-sha256 %s ' \
                '--unit-dir %s; echo "exit $?"'
        launch = words % (binding, sha_file(os.path.join(unit, 'u87-run-config.json')), '$UNIT')
        lines = ['$PY -I -B code/u87_orchestrate.py run ' + launch,
                 'caffeinate -i $PY -I -B code/u87_orchestrate.py probe ' + launch,
                 '/usr/bin/python3 -I -B code/u87_orchestrate.py record-no-repair '
                 + launch.replace('$UNIT', '/made/up/unit-87/unit'),
                 '$PY -I -B code/u87_manifest_check.py online --manifest code/u87_manifest_llama.json --manifest-sha256 '
                 + sha_file(os.path.join(self.code, 'u87_manifest_llama.json'))
                 + ' --out workspace/author/probe --token-env HF_TOKEN; echo "exit $?"',
                 '$PY -I -B code/u87_report.py render --analysis workspace/absent.json --out workspace/DRAFT.txt',
                 'cd "$UNIT" && $PY -I $UNIT/code/u87_record.py seal-ready --record "$UNIT/workspace/record"',
                 '$PY -I -B code/u87_pod_probe.py --out workspace/author/pod-probe.json']
        made = os.path.join(self.tmp, 'GUIDE.md')
        text = '```\ncd $UNIT\n%s\n```\n' % '\n'.join(lines)
        with open(made, 'w', encoding='ascii') as f:
            f.write(text)
        self.assertEqual(self.as_printed(made), lines)
        folders = [self.unit, unit]
        self.assertEqual(PH.wrong(text, folders, every=True), [])
        old = text.replace(binding, '8' * 64, 1)
        self.assertEqual([w.split(',')[0] for w in PH.wrong(old, folders)],
                         ['line 3: --binding-sha256 is ' + '8' * 64])
        self.assertEqual(PH.wrong(old + 'and %s\n' % ('7' * 64), folders, every=True)[1:],
                         ['line 11: %s is the SHA-256 of no file this guide names' % ('7' * 64)])
        self.assertIn('refused: the binding is not the one named by its SHA-256',
                      self.start_as_printed(old.split('\n')[2]))
        for path, name in [(made, 'the made-up guide')] + self.guides:
            for line in self.as_printed(path):
                with self.subTest(guide=name, line=line[:160]):
                    out = self.start_as_printed(line)
                    self.assert_own_words(0, out)
                    self.assertNotIn('is not the one named by its SHA-256', out)
                    self.assertNotIn("can't open file", out)

    def test_every_printed_command_gets_past_its_imports(self):
        commands = self.printed()
        self.assertIn((('-I', '-B'), 'u87_orchestrate.py', 'run'), commands)         # the launch command is printed
        self.assertGreater(len(commands), 30)
        for (options, program, sub), where in sorted(commands.items()):
            with self.subTest(command=' '.join(options + (program, sub)), printed=where):
                self.assert_own_words(*self.start(options, program, ([sub] if sub else []) + ['--help']))


class T2UploadRehearsal(unittest.TestCase):
    """The pod's test step against exactly the files the upload list sends, as a second attempt starts it."""

    class Ctx(object):
        """The orchestrator as tests_on_pod sees it: the pod's own code files, and stage_job, which here keeps what it
        is given in place of making a pod."""

        def __init__(self, code):
            self.c = type('Config', (), {'code_inputs': O.pod_code_inputs(code)})()
            self.doc = self.files = None

        def _events(self, _name):
            return []

        def stage_job(self, _stage, doc, files, _fetch, name=None, **_kw):
            self.doc, self.files = doc, list(files)
            raise O.NeedsPerson('no pod is made here')

    def setUp(self):
        if os.environ.get('U87_STEP4'):
            self.skipTest('this is the step T2 rehearses, running')
        self.tmp = tempfile.mkdtemp(prefix='u87-t2-')

    def tearDown(self):
        if getattr(self, 'tmp', None):
            shutil.rmtree(self.tmp, ignore_errors=True)

    def attempt_folder(self):
        """The attempt folder as the runner makes it: in/ holds the upload list and nothing else."""
        code = clean_folder(os.path.join(self.tmp, 'unit'))
        ctx = self.Ctx(code)
        services = O.StudyServices({}, 'abcde', 'M.json', 'a' * 64)
        services.attach(ctx)
        with self.assertRaises(O.NeedsPerson):
            services.tests_on_pod(code)
        sent = [(path, rel) for path, rel, _h in ctx.c.code_inputs] + ctx.files
        self.assertEqual(len(set(rel for _p, rel in sent)), len(sent), 'a file is sent twice')
        a = os.path.join(self.tmp, 'attempt-1')
        for path, rel in sent:
            self.assertTrue(os.path.abspath(path).startswith(code + os.sep), '%s is not in the deposit' % path)
            copy_file(path, os.path.join(a, 'in', *rel.split('/')))
        shutil.rmtree(os.path.join(self.tmp, 'unit'))                                # only what was sent is left
        doc = dict(ctx.doc)
        if doc.get('require torch'):                                                # the pod has it; here it may not be
            doc['require torch'] = importlib.util.find_spec('torch') is not None
        data = json.dumps(doc, sort_keys=True).encode('ascii')
        os.makedirs(os.path.join(a, 'in', 'data'))
        with open(os.path.join(a, 'in', 'data', 'stage-tests.json'), 'wb') as f:
            f.write(data)
        return a, hashlib.sha256(data).hexdigest()

    def test_the_step_passes_on_the_files_the_upload_list_sends(self):
        a, sha = self.attempt_folder()
        r = subprocess.run([sys.executable, '-I', '-B', 'in/code/u87_stage_job.py', 'tests', '--inputs',
                            'in/data/stage-tests.json', '--inputs-sha256', sha, '--out', 'out'], cwd=a,
                           env=bare_environment(self.tmp, U87_STEP4='1', U87_ATTEMPT='2', U87_JOB_ID='made-up'),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(r.returncode, 0, r.stderr.decode('utf-8', 'replace')[-1500:])
        with open(os.path.join(a, 'out', 'STAGE.json'), encoding='ascii') as f:
            stage = json.load(f)
        self.assertEqual(stage['outcome'], 'tested', stage)
        with open(os.path.join(a, 'out', 'TESTS.json'), encoding='ascii') as f:
            suites = json.load(f)['suites']
        print('\nT2 under Python %s: %s' % (sys.version.split()[0], json.dumps(stage, sort_keys=True)))
        for name, row in sorted(suites.items()):
            print('  %-32s %s' % (name, json.dumps(row, sort_keys=True)))
        self.assertEqual((stage['failed suites'], stage.get('failed tests')), ([], []))
        self.assertTrue(stage['passed'], stage)
        for name, row in sorted(suites.items()):              # every test a suite defines is run, or left out by name
            self.assertEqual(row['run'] + len(row['left out']), row['found'], name)


class TNoDashes(unittest.TestCase):
    def test_no_dashes(self):
        with open(os.path.abspath(__file__), encoding='utf-8') as f:
            text = f.read()
        self.assertNotIn(chr(0x2013), text)
        self.assertNotIn(chr(0x2014), text)


if __name__ == '__main__':
    unittest.main(verbosity=1)
