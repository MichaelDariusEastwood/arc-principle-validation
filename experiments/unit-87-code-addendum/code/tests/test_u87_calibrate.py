"""Tests for u87_calibrate (pass J): line 194's rate rule through the frozen analysis's rate_rule, the order the rates
are tried in, NOT EVALUABLE where no rate passes, calibration.json, the memory check's card, the throughputs (rounded
down), line 184's cap rule and E1345's update-count disclosure. Made-up ladders only; no network, key or torch.
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_calibrate.py'."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

import u87_calibrate as CAL        # noqa: E402
import u87_curriculum as CUR       # noqa: E402
import u87_ufit as U               # noqa: E402

SIZES = list(U.RUNGS)              # one task a rung: an 18-task ladder for tests


def passes(t):
    """A non-separated made-up reading whose fitted U lies near t (a pass below t, a fail above, one pair swapped)."""
    p = ['1' if s < t else '0' for s in SIZES]
    ip = max(i for i, s in enumerate(SIZES) if s < t)
    jf = min(i for i, s in enumerate(SIZES) if s >= t)
    p[ip], p[jf] = '0', '1'
    return ''.join(p)


def path(early, at2, at3):
    """18 checkpoints: U near early up to 1.8 million, at2 at 2 million and 2.25 to 2.75, at3 at 3 million."""
    return [passes(early)] * 13 + [passes(at2)] * 4 + [passes(at3)]


GOOD = path(3.5, 20, 30)            # fourfold by 2 million, within the headroom at 3 million
FLAT = path(3.5, 5, 6)              # no fourfold rise
HIGH = path(3.5, 20, 200)           # fourfold, but above the headroom at 3 million


class RateRule(unittest.TestCase):
    def test_first_rate_tried_first(self):
        self.assertEqual(CAL.rate_state({}, SIZES)['state'], 'try')
        self.assertEqual(CAL.rate_state({}, SIZES)['rate'], '1e-5')

    def test_smallest_passing_rate_chosen(self):
        st = CAL.rate_state({'1e-5': GOOD}, SIZES)
        self.assertEqual((st['state'], st['rate']), ('chosen', '1e-5'))
        self.assertTrue(st['readings']['1e-5']['four times'])
        self.assertTrue(st['readings']['1e-5']['at 3 million'])

    def test_failing_rate_moves_to_the_next(self):
        self.assertEqual(CAL.rate_state({'1e-5': FLAT}, SIZES)['rate'], '3e-5')
        self.assertEqual(CAL.rate_state({'1e-5': FLAT, '3e-5': HIGH}, SIZES)['rate'], '1e-4')
        st = CAL.rate_state({'1e-5': FLAT, '3e-5': HIGH, '1e-4': GOOD}, SIZES)
        self.assertEqual((st['state'], st['rate']), ('chosen', '1e-4'))

    def test_no_rate_is_not_evaluable(self):
        st = CAL.rate_state({'1e-5': FLAT, '3e-5': FLAT, '1e-4': HIGH}, SIZES)
        self.assertEqual((st['state'], st['rate']), ('none', None))

    def test_four_times_reads_the_first_located_checkpoint(self):
        # U unlocated (all fail) at the first checkpoints, then near 3.42 from 0.5 million: 19.06 >= 4 x 3.42.
        never = '0' * 18
        p = [never] * 3 + [passes(3.5)] * 10 + [passes(20)] * 4 + [passes(30)]
        self.assertEqual(CAL.rate_state({'1e-5': p}, SIZES)['state'], 'chosen')
        p = [never] * 3 + [passes(7)] * 10 + [passes(20)] * 4 + [passes(30)]
        self.assertEqual(CAL.rate_state({'1e-5': p}, SIZES)['rate'], '3e-5')     # 19.06 < 4 x 6.84

    def test_refusals(self):
        with self.assertRaises(CAL.CalibrationError):
            CAL.rate_state({'2e-5': GOOD}, SIZES)
        with self.assertRaises(CAL.CalibrationError):
            CAL.rate_state({'1e-5': GOOD[:14]}, SIZES)      # J1: every rate tried holds 18 readings

    def test_calibration_json(self):
        doc = CAL.calibration_json({'llama': {'3e-5': GOOD, '1e-5': FLAT}, 'gemma': {'1e-5': GOOD}})
        self.assertEqual([r['rate'] for r in doc['llama']], ['1e-5', '3e-5'])
        self.assertEqual(len(doc['gemma'][0]['passes']), 18)


class CardsAndThroughputs(unittest.TestCase):
    def test_card_by_memory_alone(self):
        fits = CAL.card_for({'schema': 'u87-memory-probe/1', 'fits': True})
        self.assertEqual(fits['card'], CAL.PRIMARY_CARD)
        no = CAL.card_for({'schema': 'u87-memory-probe/1', 'fits': False, 'detail': 'out of memory'})
        self.assertEqual(no['card'], CAL.FALLBACK_CARD)
        with self.assertRaises(CAL.CalibrationError):
            CAL.card_for({'fits': True})

    def test_probe_tokens(self):
        self.assertEqual(CAL.PROBE_TOKENS, 16368)            # E1345 (6)

    def test_throughputs_rounded_down(self):
        hour = 3600 * 10 ** 9
        jobs = [{'family': f, 'kind': k, 'tokens': t, 'metered_ns': ns}
                for f in ('llama', 'gemma')
                for k, t, ns in (('training', 3_000_000, hour), ('training', 1, 2 * hour),
                                 ('reading', 1000, 3 * hour))]
        tp = CAL.throughputs(jobs)
        self.assertEqual(tp['train']['llama'], 1_000_000)    # 3,000,001 tokens over 3 hours, rounded down
        self.assertEqual(tp['read']['gemma'], 333)
        with self.assertRaises(CAL.CalibrationError):
            CAL.throughputs(jobs[:3])                         # gemma has no job


class CapRule(unittest.TestCase):
    def ans(self, cut):
        if cut:
            return {'finish reason': 'length limit', 'count': 2048, 'end-of-sequence flag': False}
        return {'finish reason': 'ended by itself', 'count': 40, 'end-of-sequence flag': True}

    def blocks(self, cut_each):
        b = {'ladder|external': [self.ans(i < cut_each) for i in range(648)],
             'ladder|baseline': [self.ans(False) for _ in range(648)]}
        return {'llama': [b] * 4, 'gemma': [b] * 4}

    def test_cap_doubles_above_one_per_cent(self):
        self.assertEqual(CAL.ladder_cap(self.blocks(0))['cap'], 2048)
        # rungs up to 181 hold 16 x 36 = 576 tasks a reading, 16 readings in all (9,216 answers): one per cent
        # is 92.16, so 6 cut in each of the 8 external readings is 48, not more than 1 per cent ...
        self.assertEqual(CAL.ladder_cap(self.blocks(6))['cap'], 2048)
        # ... and 12 is 96, more than 1 per cent.
        self.assertEqual(CAL.ladder_cap(self.blocks(12))['cap'], 4096)


class Disclosure(unittest.TestCase):
    def test_extra_updates_counted_from_the_plan(self):
        lengths = [190 + (i * 37) % 400 for i in range(25000)]
        d = CAL.update_disclosure(lengths)
        ref = len(CUR.plan_phase(lengths, 2_000_000).steps)
        self.assertEqual(d['reference path updates at 2 million'], ref)
        self.assertGreaterEqual(d['extra updates'], 1)
        self.assertLessEqual(d['extra updates'], 13)
        self.assertLessEqual(d['extra updates within the warm-up'], d['extra updates'])
        self.assertIn('E1345', d['words'])
        with self.assertRaises(CAL.CalibrationError):
            CAL.update_disclosure(lengths, d['calibration path updates at 2 million'] + 1)

    def test_rate_line_carries_the_disclosure(self):
        st = {'state': 'chosen', 'rate': '3e-5'}
        line = CAL.rate_line('llama', st, {'words': 'disclosed'})
        self.assertIn('rate 3e-5 chosen', line)
        self.assertTrue(line.endswith('disclosed'))

    def test_no_dash(self):
        with open(os.path.join(CODE, 'u87_calibrate.py'), encoding='utf-8') as f:
            text = f.read()
        self.assertNotIn(chr(0x2013), text)
        self.assertNotIn(chr(0x2014), text)


if __name__ == '__main__':
    unittest.main()
