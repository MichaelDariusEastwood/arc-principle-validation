"""The sealed-set recurrence rule, the mark in its order, and the words printed with it (design 7.7, 7.8, 7.11, 10;
text 344-77; A6 item 3; A13 item 3; A14; A15)."""
import copy
import re
import unittest

import support  # noqa: F401
from u82 import config, sentences, verdict


def reading(label, d=0.0, n=3000, lo95=None, hi95=None):
    se = 0.02
    return {'label': label, 'D': d, 'se': se, 'N': n, 'a': 0.5, 'b': 0.5,
            'intervals': {'lo95': d - 1.96 * se if lo95 is None else lo95, 'hi95': d + 1.96 * se if hi95 is None else hi95,
                          'lo_adj': d - 2.64 * se, 'hi_adj': d + 2.64 * se}}


def state(**changes):
    s = {
        'pipeline_gate_held': True, 'calibrator_admitted': True, 'calibration_complete': True,
        'panels': {p: {'admitted': True, 'complete': True, 'valid_F': True} for p in config.PANELS},
        'pairs_F': {p: reading(config.INDEPENDENT) for p in config.PRIMARY_PAIRS},
        'pairs_G': {}, 'reviewers_valid_G': {k: True for k in config.CORRECTORS},
        'attainability': {p: {'pass': True} for p in config.PRIMARY_PAIRS},
        'sensitivity': {p: {'pass': True} for p in config.PRIMARY_PAIRS},
        'attribution': {p: config.SUBSTRATE_SPECIFIC for p in config.PANELS}, 'F_planted': 3000, 'G_planted': 3000,
    }
    for key, value in changes.items():
        s[key] = value
    return s


H12 = ('H-R1', 'H-R2')
L23 = ('L-R2', 'L-R3')


class MarkTests(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(verdict.mark(state())['mark'], config.SUPPORTED)

    def test_row1_not_evaluable(self):
        for change in ({'pipeline_gate_held': False}, {'calibrator_admitted': False}, {'calibration_complete': False}):
            s = state(**change)
            s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
            s['pairs_G'][H12] = reading(config.CORRELATED, 0.5)
            r = verdict.mark(s)
            self.assertEqual((r['mark'], r['row']), (config.NOT_EVALUABLE, 1))
            self.assertFalse(r['first_labels'])

    def test_refuted_banked_on_g(self):
        s = state()
        s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][H12] = reading(config.CORRELATED, 0.45)
        r = verdict.mark(s)
        self.assertEqual((r['mark'], r['banked'], r['on_one_family']), (config.REFUTED, [H12], False))
        self.assertTrue(verdict.kill_condition(s))

    def test_not_banked_without_recurrence(self):
        s = state()
        s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][H12] = reading(config.INSUFFICIENT, 0.25, lo95=0.19)
        r = verdict.mark(s)
        self.assertEqual(r['mark'], config.INCONCLUSIVE)
        self.assertTrue(any('not banked on G' in x and 'first label' in x for x in r['reasons']))
        self.assertFalse(verdict.kill_condition(s))

    def test_not_banked_when_a_reviewer_is_invalid_on_g(self):
        s = state()
        s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][H12] = reading(config.CORRELATED, 0.45)
        s['reviewers_valid_G']['H-R2'] = False
        self.assertNotEqual(verdict.mark(s)['mark'], config.REFUTED)

    def test_invalid_panel_never_banks(self):
        s = state()
        s['panels']['H']['valid_F'] = False
        s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][H12] = reading(config.CORRELATED, 0.45)
        r = verdict.mark(s)
        self.assertEqual((r['mark'], r['row']), (config.NOT_EVALUABLE, 3))
        self.assertEqual(r['first_labels'], [{'pair': H12, 'first_label': config.CORRELATED,
                                              'words': 'panel invalid or incomplete: no verdict'}])

    def test_on_one_family(self):
        s = state()
        s['panels']['L'] = {'admitted': False, 'complete': False, 'valid_F': False}
        s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][H12] = reading(config.CORRELATED, 0.45)
        r = verdict.mark(s)
        self.assertEqual((r['mark'], r['on_one_family']), (config.REFUTED, True))

    def test_both_refute_and_first_labels_beside(self):
        s = state()
        for p in (H12, L23):
            s['pairs_F'][p] = reading(config.CORRELATED, 0.5)
            s['pairs_G'][p] = reading(config.CORRELATED, 0.45)
        other = ('H-R1', 'H-R3')
        s['pairs_F'][other] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][other] = reading(config.INSUFFICIENT, 0.2, lo95=0.1)
        r = verdict.mark(s)
        self.assertEqual((r['mark'], r['both_refute'], r['banked']), (config.REFUTED, True, [H12, L23]))
        self.assertEqual(r['first_labels'], [{'pair': other, 'first_label': config.CORRELATED, 'words': 'not banked on G'}])

    def test_row3_fewer_than_two_good_panels(self):
        s = state()
        s['panels']['L']['complete'] = False
        r = verdict.mark(s)
        self.assertEqual((r['mark'], r['row']), (config.NOT_EVALUABLE, 3))

    def test_inconclusive_reasons(self):
        s = state()
        s['pairs_F'][H12] = reading(config.INSUFFICIENT)
        s['pairs_F'][L23] = reading(config.ANTI_CORRELATED, -0.5)
        s['attainability'][('H-R1', 'H-R3')] = {'pass': False}
        s['sensitivity'][('L-R1', 'L-R2')] = {'pass': False}
        r = verdict.mark(s)
        self.assertEqual(r['mark'], config.INCONCLUSIVE)
        joined = ' | '.join(r['reasons'])
        for words in ('INSUFFICIENT PRECISION', 'ANTI-CORRELATED', 'attainability', 'sensitivity'):
            self.assertIn(words, joined)

    def test_checks_withhold_support_only(self):
        s = state()
        s['attainability'][H12] = {'pass': False}
        self.assertEqual(verdict.mark(s)['mark'], config.INCONCLUSIVE)


class SentenceTests(unittest.TestCase):
    def _all_marks(self):
        out = []
        s = state()
        out.append((verdict.mark(s), s))
        s = state()
        s['pairs_F'][H12] = reading(config.CORRELATED, 0.5)
        s['pairs_G'][H12] = reading(config.CORRELATED, 0.45)
        s['attribution'] = {'H': config.NOT_SUBSTRATE_SPECIFIC, 'L': config.SUBSTRATE_SPECIFIC}
        out.append((verdict.mark(s), s))
        s = state()
        s['pairs_F'][H12] = reading(config.INSUFFICIENT)
        out.append((verdict.mark(s), s))
        s = state(pipeline_gate_held=False)
        out.append((verdict.mark(s), s))
        return out

    def test_words(self):
        for result, s in self._all_marks():
            result['labels'] = ['on one family'] if result['on_one_family'] else []
            lines = sentences.compose(result, s, '2026-11-12')
            text = '\n'.join(lines)
            self.assertIn(sentences.DOMAIN, lines)
            self.assertIn(sentences.AFTER_EACH, lines)
            self.assertNotIn(chr(0x2014), text)
            self.assertNotIn(chr(0x2013), text)
            for word in sentences.NEVER_PRINTED:
                self.assertIsNone(re.search(r'\b%s\b' % word, text, re.IGNORECASE), word)
            self.assertIn('12 November 2026', text)

    def test_refuted_words(self):
        result, s = self._all_marks()[1]
        result['labels'] = []
        # The pair decided fewer items than the sets hold; REFUTED's two [n] are the set sizes (the review's fix 6).
        s['pairs_F'][H12]['N'], s['pairs_G'][H12]['N'] = 2951, 2948
        text = '\n'.join(sentences.compose(result, s, '2026-11-12'))
        self.assertIn('on 3,000 faults and again on 3,000 fresh ones (log ratio', text)
        self.assertNotIn('2,951', text)
        self.assertNotIn('2,948', text)
        self.assertIn('within the panel of Claude Haiku 5.5 under three review procedures, the pair R1 and R2', text)
        self.assertIn(sentences.OPTIONS[config.NOT_SUBSTRATE_SPECIFIC], text)
        self.assertIn(config.REGISTERED_CHARACTERISTIC, text)
        self.assertIn('not licensed for this panel', text)

    def test_options_cover_every_word(self):
        for word in (config.SUBSTRATE_SPECIFIC, config.NOT_SUBSTRATE_SPECIFIC, config.SUBSTRATE_DIVERSE,
                     config.INSUFFICIENT):
            self.assertIn(word, sentences.OPTIONS)


if __name__ == '__main__':
    unittest.main()
