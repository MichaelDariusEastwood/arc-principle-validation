"""Part A's scope: the reused modules hold their pins; every new file is listed by the manifest maker; no file carries
an estate path, a home path, a working label, an AI mark or a dash the programme does not print; the scaling-class step
reads a synthetic page and a synthetic sheet by Unit 06's own code; and the whole suite runs with the network refused."""
import json
import re
import socket
import unittest
from pathlib import Path

import support
from u82 import cli, gate, pins, scaling

STAGE = support.STAGE
FORBIDDEN = [re.compile(p) for p in (
    r'/Users/', r'eden-private-ip', r'MASTER-PREREG', r'Eden-Lab', r'\bT[1-6]-(research|legal|os|dev)\b',
    r'Claude Code', r'Co-Authored-By', r'Generated with', chr(0x2014), chr(0x2013))]


class ScopeTests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(pins.problems(), [])

    def test_new_files_are_clean(self):
        new = sorted(p for folder in ('u82', 'tests', 'tools') for p in (STAGE / folder).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts)
        new += [STAGE / 'CODEBOOK.txt', STAGE / 'TIER4-CONSTANTS.json']
        new += [p for p in (STAGE.parent).glob('*.md')]
        self.assertTrue(new)
        for path in new:
            text = path.read_text('utf-8')
            for pattern in FORBIDDEN:
                if path.name == 'test_scope.py':
                    continue
                self.assertIsNone(pattern.search(text), '%s: %s' % (path.name, pattern.pattern))

    def test_manifest_lists_every_file(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('make_manifest', STAGE / 'tools' / 'make_manifest.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        listed = module.files()
        for p in (STAGE / 'u82').rglob('*.py'):
            self.assertIn(p.relative_to(STAGE).as_posix(), listed)
        for rel in pins.REUSED:
            self.assertEqual(listed[rel], pins.REUSED[rel])
        self.assertNotIn(gate.MANIFEST, listed)

    def test_cli_parses_without_sending(self):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(['--help'])
        self.assertIn('admit-calibrator', out.getvalue())

    def test_network_is_refused(self):
        with self.assertRaises(OSError):
            socket.create_connection(('192.0.2.1', 443), timeout=1)


class ScalingTests(unittest.TestCase):
    PAGE = (b'<html><head><title>Claude Haiku 5.5</title></head><body><p>Claude Haiku 5.5 is a fixed model.</p>'
            b'<p>Its behaviour does not change between releases.</p></body></html>')

    def test_prepare_and_classify(self):
        prepared = scaling.prepare('H', self.PAGE, 'text/html; charset=utf-8')
        self.assertIn('MECHANISM: Claude Haiku 5.5', prepared['user'])
        self.assertIn('VENDOR OR SYSTEM: Anthropic', prepared['user'])
        quote = 'Its behaviour does not change between releases.'
        sheet = {'q1_strength_varies_at_all': {'value': False, 'quote': quote}}
        for key in ('q2_varies_with_capability_of_target', 'q3_varies_with_own_prior_corrections',
                    'q4_accumulates_on_same_substrate', 'q5_updated_during_operation_without_human_gate', 'deployed'):
            sheet[key] = {'value': None, 'quote': ''}
        result = scaling.classify(prepared, json.dumps(sheet))
        self.assertEqual((result['class'], result['printed']), (1, 'class 1'))
        sheet['q1_strength_varies_at_all'] = {'value': False, 'quote': 'a sentence the page does not hold'}
        self.assertEqual(scaling.classify(prepared, json.dumps(sheet))['printed'], 'indeterminate')
        self.assertEqual(scaling.classify(prepared, 'not json')['printed'], 'indeterminate')


if __name__ == '__main__':
    unittest.main()
