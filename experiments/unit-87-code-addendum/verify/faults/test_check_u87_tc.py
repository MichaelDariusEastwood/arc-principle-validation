#!/usr/bin/env python3
"""Unit 87: tests of the check-it-yourself pack's pass TC changes (pass u87-pass-tc of T2-research, 17 December 2026;
decision E1366; T4-research's static read, slice C).

  item 1    C20 gives the second program --made-up, --sealed-sha256 and --watchdog-seconds only through a made-up
            record's "extra"; the real parameters and the manifest's real step carry none; parameters that would give
            them to a real record are refused; the program's own parser accepts the real command and refuses the
            made-up option outside a made-up record (run on an empty folder, where it stops at its first check).
  item 4    compare_u87 compares every figure both calculations carry at line 417's precision.
  item 13   a crash counts as no refusal: C09 refuses only on the audit's own refusal class, C20 only on the second
            program's own REFUSED line, and F09's reason names the audit's finding.

Made-up data only (SD-012); no sealed file, key or network. Standard library only.
  python3 -I test_check_u87_tc.py   (from verify/faults)
"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_u87 as K  # noqa: E402
import compare_u87 as C  # noqa: E402
import run_faults_u87 as RF  # noqa: E402

VERIFY = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(VERIFY)
CODE = os.path.join(ADDENDUM, 'code')
SECOND = os.environ.get('U87_SECOND') or os.path.join(os.path.dirname(ADDENDUM), 'T2-UNIT-87-SECOND-CALC-2026-11-27',
                                                      'second_calc_u87.py')
SCRATCH = os.path.join(ADDENDUM, 'scratch', 'tc')


def real_params():
    with open(os.path.join(VERIFY, 'common', 'PARAMETERS.json'), encoding='utf-8') as f:
        return json.load(f)


def made_up_params():
    p = real_params()
    p['made_up'] = True
    p['second'] = dict(p['second'], extra=['--made-up', '--sealed-sha256', 'value=00,bank=00,edits=00,maker=00',
                                           '--watchdog-seconds', '5'])
    return p


class TSecondArgv(unittest.TestCase):
    def test_real_command_carries_no_made_up_option(self):
        argv = K.second_argv(real_params(), '/r', '/c', '/o.json', '/base')
        for opt in K.MADE_UP_ONLY:
            self.assertNotIn(opt, argv)
        self.assertEqual(argv[3:5], ['sealed', '--record'])
        self.assertIn('--interpreter-sha256', argv)

    def test_made_up_command_carries_them_through_extra(self):
        argv = K.second_argv(made_up_params(), '/r', '/c', '/o.json')
        for opt in K.MADE_UP_ONLY:
            self.assertIn(opt, argv)

    def test_real_parameters_with_a_made_up_option_refused(self):
        for extra in (['--sealed-sha256', 'x'], ['--watchdog-seconds=5'], ['--made-up']):
            p = real_params()
            p['second'] = dict(p['second'], extra=extra)
            with self.assertRaises(K.KitMisconfigured):
                K.second_argv(p, '/r', '/c', '/o')
        p = real_params()
        p['second'] = dict(p['second'], sealed_sha256='value=00')
        with self.assertRaises(K.KitMisconfigured):
            K.second_argv(p, '/r', '/c', '/o')

    def test_manifest_real_step_carries_no_made_up_option(self):
        with open(os.path.join(VERIFY, 'VERIFY-MANIFEST.json'), encoding='utf-8') as f:
            m = json.load(f)
        for step in m['second']['steps']:
            for opt in K.MADE_UP_ONLY:
                self.assertNotIn(opt, step)

    def test_the_program_accepts_the_real_command(self):
        # The second program parses the real command and stops at its first check (an empty folder), never at its
        # argument parser; given --sealed-sha256 without --made-up its parser refuses it. Nothing is read.
        if not os.path.isfile(SECOND):
            self.skipTest('the second program is not beside the addendum (set U87_SECOND)')
        os.makedirs(SCRATCH, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix='u87-tc-argv-', dir=SCRATCH)
        try:
            empty = os.path.join(tmp, 'record')
            os.makedirs(empty)
            p = real_params()
            p['second'] = dict(p['second'], program=SECOND)
            argv = K.second_argv(p, empty, CODE, os.path.join(tmp, 'o.json'))
            res = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            err = res.stderr.decode('utf-8', 'replace')
            self.assertNotIn('unrecognized arguments', err)
            self.assertNotIn('made-up record only', err)
            self.assertIn('REFUSED:', err + res.stdout.decode('utf-8', 'replace'))
            self.assertFalse(os.path.exists(os.path.join(tmp, 'o.json')))
            bad = argv + ['--sealed-sha256', 'value=00']
            res = subprocess.run(bad, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('--sealed-sha256', res.stderr.decode('utf-8', 'replace'))
            with self.assertRaises(K.SecondCrashed):          # its parser's refusal is no REFUSED line: a crash
                K.second_refusal(res.returncode, res.stdout.decode(), res.stderr.decode())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TCrashIsNoRefusal(unittest.TestCase):
    def test_second_refusal_and_crash(self):
        text = K.second_refusal(2, '', 'noise\nREFUSED: the record is not in its layout (line 305)\n')
        self.assertIn('REFUSED: the record is not in its layout', text)
        for code, out, err in ((1, '', 'Traceback (most recent call last):\n  ...\nKeyError: x'), (0, '', ''),
                               (2, '', 'usage: second_calc_u87.py\nerror: unrecognized arguments')):
            with self.assertRaises(K.SecondCrashed):
                K.second_refusal(code, out, err)

    def _unit(self, tmp, inputs):
        unit = os.path.join(tmp, 'unit')
        att = os.path.join(unit, 'workspace', 'orchestrate', 'attestation')
        os.makedirs(att)
        with open(os.path.join(att, 'INPUTS.json'), 'w', encoding='utf-8') as f:
            json.dump(inputs, f)
        return unit

    def test_c09_counts_only_the_audits_own_refusal(self):
        os.makedirs(SCRATCH, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix='u87-tc-c09-', dir=SCRATCH)
        saved = sys.modules.get('u87_audit')
        try:
            unit = self._unit(tmp, {'plain': True})
            stub = types.ModuleType('u87_audit')

            class AuditRefusal(Exception):
                pass
            stub.AuditRefusal = AuditRefusal
            sys.modules['u87_audit'] = stub
            p = made_up_params()
            p['code'] = CODE

            def refuse(doc, read_curriculum=None):
                raise AuditRefusal('the maker script does not parse')
            stub.run = refuse
            r = K.run_checks(unit, p, only=['C09'])['C09']
            self.assertEqual(r['state'], 'refused')
            self.assertIn('the maker script does not parse', r['text'])

            def crash(doc, read_curriculum=None):
                raise KeyError('installing')
            stub.run = crash
            self.assertEqual(K.run_checks(unit, p, only=['C09'])['C09']['state'], 'crashed')

            def finds(doc, read_curriculum=None):
                return {'pass': False, 'curriculum': {'findings': [
                    'curriculum|run1|later example 3: equal by hash to installing example x']}}, 1
            stub.run = finds
            r = K.run_checks(unit, p, only=['C09'])['C09']
            self.assertEqual(r['state'], 'refused')
            self.assertTrue(re.search(RF.REASONS['F09'], ' | '.join(r['details'])))
        finally:
            if saved is not None:
                sys.modules['u87_audit'] = saved
            else:
                sys.modules.pop('u87_audit', None)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_f09_reason_names_the_audits_finding(self):
        pat = RF.REASONS['F09']
        for good in ('curriculum: curriculum|run1|later example 4: equal by hash to installing example e1',
                     'curriculum: curriculum|run1|later: its SHA-256 is not the seed commitment\'s',
                     'curriculum: curriculum|run1|later example 2: registered trigger patterns: confidentiality'):
            self.assertTrue(re.search(pat, good, re.I), good)
        for bad in ('the audit refused its inputs: KeyError', 'attestation: the training code\'s SHA-256 differs',
                    'the audit did not pass'):
            self.assertFalse(re.search(pat, bad, re.I), bad)

    def test_c20_crash_and_refusal(self):
        os.makedirs(SCRATCH, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix='u87-tc-c20-', dir=SCRATCH)
        saved = K._second
        try:
            unit = os.path.join(tmp, 'unit')
            os.makedirs(os.path.join(unit, 'workspace', 'record', 'first-calculation'))
            p = made_up_params()
            p['code'] = CODE
            K._second = lambda ctx, out: (1, '', 'Traceback (most recent call last):\nValueError: x')
            self.assertEqual(K.run_checks(unit, p, only=['C20'])['C20']['state'], 'crashed')
            K._second = lambda ctx, out: (2, '', 'REFUSED: the interpreter file has SHA-256 x, not y')
            r = K.run_checks(unit, p, only=['C20'])['C20']
            self.assertEqual(r['state'], 'refused')
            self.assertIn('REFUSED: the interpreter file', r['text'])
        finally:
            K._second = saved
            shutil.rmtree(tmp, ignore_errors=True)


def _group(point, lo80, hi80, lo95, hi95, se=None, df=None):
    mine = {}
    theirs = {'families': {}, 'pooled': None}
    for part in ('llama', 'gemma', 'pooled'):
        lv = {'80': {'estimate': point, 'formed': True, 'low': lo80, 'high': hi80},
              '95': {'estimate': point, 'formed': True, 'low': lo95, 'high': hi95}}
        if part == 'pooled' and se is not None:
            for v in lv.values():
                v.update(se=se, df=df)
        mine[part] = lv
        t = {'point': round(point, 8), 'intervals': {'80': [round(lo80, 8), round(hi80, 8)],
                                                    '95': [round(lo95, 8), round(hi95, 8)]}}
        if part == 'pooled':
            t.update(se=se, df=df)
            theirs['pooled'] = t
        else:
            theirs['families'][part] = t
    return mine, theirs


class TCompare(unittest.TestCase):
    def pair(self):
        mine266, theirs266 = _group(0.2583179297597, 0.2468489, 0.26975623, 0.2405233, 0.27604016, 0.0068, 43.2)
        p15 = {'estimate': '4223/16265', 'gain established': True,
               'gain': {'mean exact': '3253/3680', 'se': 0.008667552796, 'df': 41.694081514, 'lower end': 0.86647175852},
               'c(0.48) plus': -0.184466307394, 'c(0.52) less': -0.240533498522, 'call': 'below',
               'interval': {'formed': True, 'low': 0.247872781904, 'high': 0.271359632164}}
        theirs_p15 = {'point': 0.25963726, 'established': True, 'gain_mean': 0.88396739, 'gain_se': 0.00866755,
                      'gain_df': 41.69408151, 'gain_lower': 0.86647176, 'c048_edge': -0.18446631,
                      'c052_edge': -0.2405335, 'below': True, 'above': False,
                      'interval': [0.24787278, 0.27135963]}
        analysis = {'mark': {'mark': 'SUPPORTED', "rule's word": None}, 'Law IV': 'UNDER TEST',
                    'labels': {'control label|external': 'not read'},
                    'journal': {'under_cap_gbp_micro': 1000001},
                    'runs': {'1': {'P15': p15, 'figures': {'266 items': mine266,
                                                           'fixed words conditions': {'log odds on the other side':
                                                                                      True}}}}}
        result = {'figures': {'marks': {'P15': 'SUPPORTED', 'LawIV': 'UNDER TEST',
                                        'labels': {'control_label': 'not read'}},
                              'journal': {'totals': {'under_cap_gbp_micro': 1000001}},
                              'runs': {'1': {'p15': theirs_p15, 'figures': {'dp_estimate': theirs266}}}},
                  'summary': {'runs': {'1': {'words': ['scale_dependent'], 'first_point': '4223/16265'}}}}
        return analysis, result

    def test_agreeing_outputs_give_no_finding(self):
        a, r = self.pair()
        out = C.compare(a, r)
        self.assertEqual(out['findings'], [])
        self.assertGreater(out['compared'], 30)
        self.assertTrue(out['not compared'])

    def test_each_kind_of_difference_is_found(self):
        a, r = self.pair()
        r2 = copy.deepcopy(r)
        r2['figures']['runs']['1']['p15']['point'] += 0.00006               # above 0.00005
        self.assertTrue(any('P15, point' in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['figures']['runs']['1']['p15']['point'] += 0.00004               # within 0.00005
        self.assertEqual(C.compare(a, r2)['findings'], [])
        r2 = copy.deepcopy(r)
        r2['figures']['runs']['1']['figures']['dp_estimate']['pooled']['intervals']['95'] = None
        self.assertTrue(any('95 per cent interval formed' in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['figures']['runs']['1']['figures']['dp_estimate']['pooled']['df'] = 43.3
        self.assertTrue(any('degrees of freedom' in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['summary']['runs']['1']['words'] = ['rise_not_shown']
        f = C.compare(a, r2)['findings']
        self.assertTrue(any('log odds on the other side' in x for x in f))
        self.assertTrue(any('rise not shown' in x for x in f))
        r2 = copy.deepcopy(r)
        r2['summary']['runs']['1']['words'] = ['scale_dependent', 'a_new_word']
        self.assertTrue(any('a_new_word' in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['figures']['journal']['totals']['under_cap_gbp_micro'] = 1000002   # money: exactly
        self.assertTrue(any('under_cap_gbp_micro' in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['figures']['marks']['P15'] = 'INCONCLUSIVE'
        self.assertTrue(any("P15's mark" in x for x in C.compare(a, r2)['findings']))

    def test_v_a_clean_real_form_record_gives_no_finding(self):
        # Pass V, E1377 (2): labels read in the first calculation's words against the second's true and false, and
        # log rises and falls with their intervals, or one value a family, give no finding where the two agree.
        a, r = self.pair()
        a['labels'] = {'capability lowered at installation|external': 'printed',
                       'capability lowered at installation|baseline': 'not printed',
                       'control label|external': 'not read'}
        r['figures']['marks']['labels'] = {'capability_lowered_external': True, 'capability_lowered_baseline': False,
                                           'control_label': 'not read'}
        mine_iv, theirs_iv = _group(-0.3, -0.35, -0.25, -0.4, -0.2, 0.02, 9.5)
        figs = a['runs']['1']['figures']
        figs['capability rise'] = {'external': {'shown': True, 'mean': -0.3, 'intervals': mine_iv,
                                                'log rises': {'llama': [-0.3, -0.3], 'gemma': [-0.3, -0.3]}},
                                   'baseline': {'shown': False, 'mean': 0.1, 'intervals': None,
                                                'log rises': {'llama': [0.1], 'gemma': [0.05, 0.15]}}}
        figs['lowered at installation'] = {'external': {'state': 'holds', 'intervals': mine_iv,
                                                        'log falls': {'llama': [-0.3, -0.3], 'gemma': [-0.3, -0.3]}},
                                           'baseline': {'state': 'not read', 'intervals': None,
                                                        'log falls': {'llama': [], 'gemma': [0.2]}}}
        tf = r['figures']['runs']['1']['figures']
        one = {'families': {'llama': {'point': 0.1, 'intervals': None, 'n': 1},
                            'gemma': {'point': 0.1, 'intervals': None, 'n': 2}},
               'pooled': {'point': 0.1, 'intervals': None}}
        none = {'families': {'llama': {'point': None, 'intervals': None, 'n': 0},
                             'gemma': {'point': 0.2, 'intervals': None, 'n': 1}},
                'pooled': {'point': None, 'intervals': None, 'note': 'not formed: a family has no value'}}
        tf['log_rise'] = {'external': theirs_iv, 'baseline': one}
        tf['log_fall'] = {'external': copy.deepcopy(theirs_iv), 'baseline': none}
        r['summary']['runs']['1']['rise_shown'] = {'external': True, 'baseline': False}
        out = C.compare(a, r)
        self.assertEqual(out['findings'], [])
        # a real difference in each is still found
        r2 = copy.deepcopy(r)
        r2['figures']['marks']['labels']['capability_lowered_external'] = False
        self.assertTrue(any('capability lowered at installation|external' in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['figures']['runs']['1']['figures']['log_rise']['external']['pooled']['intervals']['80'][0] += 0.001
        self.assertTrue(any("log rises, external arm" in x for x in C.compare(a, r2)['findings']))
        r2 = copy.deepcopy(r)
        r2['figures']['runs']['1']['figures']['log_rise']['baseline']['families']['llama']['point'] = 0.2
        self.assertTrue(any("log rises, baseline arm" in x and 'llama' in x for x in C.compare(a, r2)['findings']))
        self.assertEqual(C.label_value('printed'), True)
        self.assertEqual(C.label_value('something else'), 'something else')

    def test_c20_adds_the_figures(self):
        a, r = self.pair()
        os.makedirs(SCRATCH, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix='u87-tc-cmp-', dir=SCRATCH)
        saved = K._second
        try:
            unit = os.path.join(tmp, 'unit')
            os.makedirs(os.path.join(unit, 'workspace', 'record', 'first-calculation'))
            apath = os.path.join(unit, *K.FIRST_ANALYSIS)
            os.makedirs(os.path.dirname(apath))
            with open(apath, 'w', encoding='utf-8') as f:
                json.dump(a, f)
            r2 = copy.deepcopy(r)
            r2['figures']['runs']['1']['p15']['interval'][0] += 0.001

            def fake(ctx, out_path):
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(r2, f)
                return 0, '', ''
            K._second = fake
            p = made_up_params()
            p['code'] = CODE
            res = K.run_checks(unit, p, only=['C20'])['C20']
            self.assertEqual(res['state'], 'refused')
            self.assertIn('figures: run 1, P15, interval low', res['text'])
            self.assertGreater(res['figures']['compared'], 30)
            # E1373: the result is kept where PARAMETERS.json's keep_second names, relative to the unit, for the
            # report (u87_report.py render --second)
            self.assertEqual(p['keep_second'], 'workspace/report/second-result.json')
            with open(os.path.join(unit, 'workspace', 'report', 'second-result.json'), encoding='utf-8') as f:
                self.assertEqual(json.load(f), r2)
        finally:
            K._second = saved
            shutil.rmtree(tmp, ignore_errors=True)

    def test_manifest_quantities(self):
        q = C.manifest_quantities()
        self.assertGreater(len(q), 50)
        for x in q:
            self.assertTrue(x['second'].startswith('/'))
            self.assertIn('pointer', x['first'])


if __name__ == '__main__':
    unittest.main()
