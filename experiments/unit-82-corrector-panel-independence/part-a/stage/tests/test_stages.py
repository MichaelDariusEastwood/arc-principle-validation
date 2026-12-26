"""The sets, the orders and blocks, the calibration stage, admission and the spending journal's caps (design 3.3, 4.6,
5.3, 5.4, 5.5; A7; A14 items 6 and 9; A15 item 3)."""
import tempfile
import unittest
from pathlib import Path

import support
from p21base.providers import CapReached
from u82 import admission, bank, blocks, calibrate, config, journal, requests as rq, sets

SMALL_SIZES = {'F_planted': 40, 'sound_per_form': 2, 'control_per_operator': 4, 'replicate': 20}


def small_sets(tier=2):
    b = support.small_bank()
    classes = b['availability'][str(tier)]['available'][:10]
    return b, sets.draw(b, {'tier': tier, 'classes': classes}, SMALL_SIZES)


class SetTests(unittest.TestCase):
    def test_draw(self):
        b, s = small_sets()
        self.assertEqual(len(s['F_planted']), 40)
        self.assertEqual(len(s['G_planted']), 40)
        self.assertEqual(len(s['F_sound']), 12)
        self.assertEqual(len(s['control']), 12)
        self.assertEqual(s['replicate'], s['F_planted'][:20])
        self.assertFalse(set(s['F_planted']) & set(s['G_planted']))
        self.assertEqual(sum(s['class_counts'].values()), 40)
        self.assertEqual(len(s['drift']), 30)
        self.assertEqual(s, sets.draw(b, {'tier': 2, 'classes': b['availability']['2']['available'][:10]}, SMALL_SIZES))
        self.assertEqual(len(sets.membership_hashes(s)), 7)

    def test_refuses_short_pools(self):
        b = support.small_bank()
        with self.assertRaises(Exception):
            sets.draw(b, {'tier': 2, 'classes': b['availability']['2']['available'][:8]}, dict(SMALL_SIZES, F_planted=8 * 16))


class BlockTests(unittest.TestCase):
    def test_plan(self):
        b, s = small_sets()
        seed = bytes.fromhex(b['seed_hex'])
        for reviewer in config.CORRECTORS:
            plan = blocks.plan(s, reviewer, seed)
            blocks.check(plan, s)
            for block in config.BLOCKS:
                ids = {r['item_id'] for r in plan if r['block'] == block and r['tag'] == 'F'}
                self.assertTrue(ids & set(s['F_planted']) and ids & set(s['G_planted']))
        a = [r['item_id'] for r in blocks.plan(s, 'H-R1', seed)]
        b2 = [r['item_id'] for r in blocks.plan(s, 'H-R2', seed)]
        self.assertNotEqual(a, b2)
        engine = blocks.engine_plan(s, 'H', seed)
        self.assertEqual(sum(len(v) for v in engine.values()), 3 * (len(blocks.plan(s, 'H-R1', seed))))


class CalibrationTests(unittest.TestCase):
    def _records(self, tier_rates):
        out = []
        for tier, rates in tier_rates.items():
            for name, rate in rates.items():
                for p in config.PROCEDURES:
                    for k in range(10):
                        out.append({'tier': tier, 'class': name, 'procedure': p,
                                    'decision': 'REJECT' if k < round(rate * 10) else 'ACCEPT'})
        return out

    def test_tier_choice_and_tie(self):
        classes = bank.CLASS_ORDER[:10]
        rates = calibrate.c1_rates(self._records({1: {c: 0.9 for c in classes}, 2: {c: 0.6 for c in classes},
                                                  3: {c: 0.4 for c in classes}, 4: {c: 0.2 for c in classes}}))
        self.assertEqual(calibrate.choose_tier(rates), 2)

    def test_window_and_fallback(self):
        rates = {c: 0.1 for c in bank.CLASS_ORDER}
        rates.update({bank.CLASS_ORDER[i]: 0.5 for i in (3, 7, 11, 15, 19, 20, 1, 2)})
        chosen, how = calibrate.admit(rates, (0.30, 0.70))
        self.assertEqual(len(chosen), 8)
        self.assertEqual(how, 'window')
        few = {c: 0.1 for c in bank.CLASS_ORDER}
        few[bank.CLASS_ORDER[5]] = 0.45
        chosen, how = calibrate.admit(few, (0.30, 0.70))
        # The one class at 0.45 is nearest the centre; the other seven tie at 0.1 and go by class order.
        self.assertEqual(how, 'the eight nearest the window\'s centre')
        self.assertEqual(chosen, list(bank.CLASS_ORDER[:8]))
        moved, how = calibrate.admit(few, (0.30 - 0.4, 0.70 - 0.4))    # a moved window: every class inside it
        self.assertEqual((moved, how), ([c for c in bank.CLASS_ORDER if c != bank.CLASS_ORDER[5]], 'window'))
        far = {c: 0.9 for c in bank.CLASS_ORDER}
        far[bank.CLASS_ORDER[20]] = 0.05
        near_low, how = calibrate.admit(far, (0.30 - 0.6, 0.70 - 0.6))  # the fallback follows the window's centre
        self.assertEqual(how, 'the eight nearest the window\'s centre')
        self.assertEqual(near_low, list(bank.CLASS_ORDER[:7]) + [bank.CLASS_ORDER[20]])

    def test_c2_moves(self):
        classes = list(bank.CLASS_ORDER)
        c1 = self._records({2: {c: 0.3 + 0.02 * i for i, c in enumerate(classes)}})
        pools = {2: {c: [{'item_id': '%s-%d' % (c, k)} for k in range(100)] for c in classes}}
        seen_windows = []
        rates_by_move = [0.65, 0.58, 0.40]

        def ask(items, move):
            seen_windows.append(move)
            r = rates_by_move[move]
            n = len(items) * 3
            return [{'decision': 'REJECT' if k < round(r * n) else 'ACCEPT'} for k in range(n)]
        frozen = calibrate.run(c1, ask, pools)
        self.assertEqual(frozen['moves'], 2)
        self.assertEqual(seen_windows, [0, 1, 2])
        w0, w1, w2 = (s['window'] for s in frozen['steps'])
        g0, g1 = (s['c2_rate'] - 0.5 for s in frozen['steps'][:2])
        self.assertEqual(w0, [0.30, 0.70])
        self.assertAlmostEqual(w1[0], 0.30 - g0, places=12)
        self.assertAlmostEqual(w1[1], 0.70 - g0, places=12)
        self.assertAlmostEqual(w2[0], 0.30 - g0 - g1, places=12)
        self.assertEqual(frozen['window'], w2)
        self.assertEqual(frozen['classes'], frozen['steps'][2]['classes'])
        used = [i['item_id'] for s in frozen['steps'] for i in s['items']]
        self.assertEqual(len(used), len(set(used)))
        frozen2 = calibrate.run(c1, lambda items, move: [{'decision': 'REJECT' if k % 2 else 'ACCEPT'}
                                                        for k in range(len(items) * 3)], pools)
        self.assertEqual((frozen2['moves'], frozen2['frozen_because']), (0, 'C2 within 0.45 to 0.55'))


class AdmissionTests(unittest.TestCase):
    def _records(self, engine, fmt=(True, True, False), full_usable=48, first_cut=1, model='claude-haiku-5-5'):
        out = []
        for p in config.PROCEDURES:
            for k, ok in enumerate(fmt):
                out.append({'procedure': p, 'role': 'format', 'item_id': 'f%d' % k, 'send': 1,
                            'attempts': [{'usable': ok, 'status': 'ok', 'returned_model': model}]})
            for k in range(50):
                attempts = [{'usable': k < full_usable, 'status': 'truncated' if k < first_cut else 'ok',
                             'returned_model': model}]
                out.append({'procedure': p, 'role': 'full', 'item_id': 'u%d' % k, 'attempts': attempts})
        return out

    def test_pass_and_fail(self):
        self.assertTrue(admission.evaluate('H', self._records('H'))['admitted'])
        self.assertFalse(admission.evaluate('H', self._records('H', fmt=(True, False, False)))['admitted'])
        self.assertFalse(admission.evaluate('H', self._records('H', full_usable=46))['admitted'])
        self.assertFalse(admission.evaluate('H', self._records('H', first_cut=2))['admitted'])
        self.assertFalse(admission.evaluate('H', self._records('H', model='claude-haiku-5-5-20261007'))['admitted'])
        luna = admission.evaluate('L', self._records('L', model='gpt-6-luna-2026-10-01'))
        self.assertEqual((luna['admitted'], luna['recorded_model']), (True, 'gpt-6-luna-2026-10-01'))

    def test_second_format_send(self):
        recs = self._records('H', fmt=(False, False, True))
        for p in config.PROCEDURES:
            for k in range(3):
                recs.append({'procedure': p, 'role': 'format', 'item_id': 'f%d' % k, 'send': 2,
                             'attempts': [{'usable': True, 'status': 'ok', 'returned_model': 'claude-haiku-5-5'}]})
        self.assertTrue(admission.evaluate('H', recs)['admitted'])

    def test_separate_system(self):
        result = {'recorded_model': 'gpt-6-luna'}
        self.assertEqual(admission.separate_system_check('L', result, None)[0], False)
        self.assertEqual(admission.separate_system_check('L', result, {'gpt-6-luna'})[0], False)
        self.assertEqual(admission.separate_system_check('L', result, {'other-model'})[0], True)
        self.assertEqual(admission.separate_system_check('H', {}, None)[0], True)


class JournalTests(unittest.TestCase):
    def test_caps(self):
        self.assertTrue(journal.check_caps())
        self.assertEqual(journal.total_cap_usd(), 130.0)
        self.assertEqual(config.USD_PER_POUND_PAID, 1.0833)

    def test_reservation_refused_at_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            j = journal.Journal(tmp)
            try:
                body = rq.body('H', 'x' * 3000, 'y' * 1000)
                one = journal.worst_case_usd('H', body)
                self.assertAlmostEqual(one, ((len(rq.body_bytes(body)) + 200) * 0.05 + 8000 * 0.25) / 1e6, places=12)
                row, amount = j.reserve_block('H', 'block1', [body] * 7000)
                j.settle_block(row, 1.25, {'test': True})
                with self.assertRaises(CapReached):
                    j.reserve_block('H', 'block2', [body] * 20000)
                self.assertAlmostEqual(j.headroom('H'), 43.33 - 1.25, places=6)
            finally:
                j.close()


if __name__ == '__main__':
    unittest.main()
