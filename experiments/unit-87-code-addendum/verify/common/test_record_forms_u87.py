#!/usr/bin/env python3
"""Unit 87: the pack's record forms (RECORD-FORMS.json) must be the ones the current code's own writers give.

FOR-T2-S2.md, open point 4 (pass u87-pass-tc, 17 December 2026): RECORD-FORMS.json still recorded pass P's binding
(u87-binding 1.0) after the binding had changed twice, because the pack copied it from the lab folder's earlier build.
It is now built in the addendum's verify/common by build_forms_u87.py from the code it is deposited with, and this
test fails whenever the two drift apart, so that the archive is never built with stale forms (build it again with
`python3 -I -B build_forms_u87.py --code CODE_FOLDER --out RECORD-FORMS.json`).

The code folder is U87_CODE where set, else the addendum's code/ beside verify/; the test is skipped, with that
reason, where neither is present (a pack read without the code archive). Standard library only.

  python3 -I test_record_forms_u87.py   (from verify/common)
"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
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
        import json
        with open(os.path.join(HERE, 'RECORD-FORMS.json'), encoding='ascii') as f:
            forms = json.load(f)
        want = BF.constants(os.path.join(code, 'u87_binding.py'), {'BINDING_VERSION'})['BINDING_VERSION']
        self.assertEqual(forms['constants']['u87_binding.py']['BINDING_VERSION'], want)


if __name__ == '__main__':
    unittest.main()
