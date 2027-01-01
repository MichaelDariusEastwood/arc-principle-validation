#!/usr/bin/env python3
"""Unit 87: the pack's record forms (RECORD-FORMS.json) must be the ones the current code's own writers give.

On 17 December 2026 RECORD-FORMS.json still recorded an earlier binding
(u87-binding 1.0) after the binding had changed twice, because the pack copied it from the lab folder's earlier build.
It is now built in the addendum's verify/common by build_forms_u87.py from the code it is deposited with, and this
test fails whenever the two drift apart, so that the archive is never built with stale forms (build it again with
`python3 -I -B build_forms_u87.py --code CODE_FOLDER --out RECORD-FORMS.json`).

Since 23 December 2026 the same holds for the other records of the pack that follow from the code and from the
pack's own files, the ladder interpreter's SHA-256 and the list of the pack's files; `python3 -I -B build_forms_u87.py
--code CODE_FOLDER --refresh` writes them all again.

The code folder is U87_CODE where set, else the addendum's code/ beside verify/; the test is skipped, with that
reason, where neither is present (a pack read without the code archive). Standard library only.

  python3 -I test_record_forms_u87.py   (from verify/common)
"""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_forms_u87 as BF  # noqa: E402


def code_folder():
    given = os.environ.get('U87_CODE')
    if given:
        return given
    return os.path.normpath(os.path.join(HERE, '..', '..', 'code'))


class TRecordForms(unittest.TestCase):
    def test_forms_are_the_current_codes(self):
        code = code_folder()
        if not os.path.isfile(os.path.join(code, 'u87_binding.py')):
            self.skipTest('no code folder beside the pack (set U87_CODE)')
        with redirect_stdout(io.StringIO()):
            rc = BF.main(['--code', code, '--check', os.path.join(HERE, 'RECORD-FORMS.json')])
        self.assertEqual(rc, 0, 'RECORD-FORMS.json differs from the code\'s own writers: build it again')

    def test_forms_name_the_binding_in_force(self):
        code = code_folder()
        if not os.path.isfile(os.path.join(code, 'u87_binding.py')):
            self.skipTest('no code folder beside the pack (set U87_CODE)')
        with open(os.path.join(HERE, 'RECORD-FORMS.json'), encoding='ascii') as f:
            forms = json.load(f)
        want = BF.constants(os.path.join(code, 'u87_binding.py'), {'BINDING_VERSION'})['BINDING_VERSION']
        self.assertEqual(forms['constants']['u87_binding.py']['BINDING_VERSION'], want)

    def test_the_packs_records_follow_from_the_code_and_the_pack(self):
        code = code_folder()
        if not os.path.isfile(os.path.join(code, 'u87_lang.py')) or not os.path.isfile(os.path.join(PACK,
                                                                                                    'CONTRACT.md')):
            self.skipTest('no code folder beside the whole pack (set U87_CODE)')
        self.assertEqual(BF.out_of_date(code, PACK), [], 'write them again: build_forms_u87.py --code CODE --refresh')

    def test_refresh_follows_a_new_interpreter_and_never_a_registered_value(self):
        """The task language's file is mended in a pass of its own (decision E1509): one command must carry its new
        SHA-256 to every record that names it."""
        code = code_folder()
        if not os.path.isfile(os.path.join(code, 'u87_lang.py')) or not os.path.isfile(os.path.join(PACK,
                                                                                                    'CONTRACT.md')):
            self.skipTest('no code folder beside the whole pack (set U87_CODE)')
        tmp = tempfile.mkdtemp(prefix='u87-pack-')
        try:
            mine, pack = os.path.join(tmp, 'code'), os.path.join(tmp, 'verify')
            os.mkdir(mine)
            with open(os.path.join(PACK, 'common', 'PARAMETERS.json'), encoding='utf-8') as f:
                manifests = [name for name, _h in json.load(f)['model_manifests'].values()]
            for name in list(BF.SOURCES) + ['u87_record_schema.json'] + manifests:
                shutil.copyfile(os.path.join(code, name), os.path.join(mine, name))
            shutil.copyfile(os.path.join(code, 'u87_lang.py'), os.path.join(mine, 'u87_lang.py'))
            shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns('__pycache__'))
            with redirect_stdout(io.StringIO()):
                BF.refresh(mine, pack)
            with open(os.path.join(mine, 'u87_lang.py'), 'a', encoding='ascii') as f:
                f.write('# a line more\n')
            new = BF.sha256(os.path.join(mine, 'u87_lang.py'))
            params, manifest = os.path.join('common', 'PARAMETERS.json'), 'VERIFY-MANIFEST.json'
            self.assertEqual(BF.out_of_date(mine, pack), [manifest, params])
            with redirect_stdout(io.StringIO()):
                BF.refresh(mine, pack)
            self.assertEqual(BF.out_of_date(mine, pack), [])
            for rel in (params, manifest):
                with open(os.path.join(pack, rel), encoding='utf-8') as f:
                    self.assertEqual(f.read().count(new), 1, rel)
            with open(os.path.join(pack, 'second', 'second_calc_u87.py'), 'a', encoding='utf-8') as f:
                f.write('# one line more\n')
            with self.assertRaises(BF.Refused):
                BF.pack_records(mine, pack)
        finally:
            shutil.rmtree(tmp)


if __name__ == '__main__':
    unittest.main()
