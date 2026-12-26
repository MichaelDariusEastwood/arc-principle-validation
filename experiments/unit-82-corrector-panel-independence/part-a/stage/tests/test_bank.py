"""Tier 4, the single-entry items, the candidates per class and the registered properties of the bank (design 4.2 to
4.7; A7; A11 item 2), on a small bank drawn from a synthetic seed."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import support
from p21lane import departures, forms, generate, oracle
from u82 import bank, codebook, config, seed, tier4


class TierFourTests(unittest.TestCase):
    def test_constants_against_the_registered_table(self):
        self.assertEqual(tier4.AMOUNT_DIGITS, (9, 11))
        self.assertEqual(tier4.NEAR_PERMILLE, 10)
        self.assertEqual((tier4.FEE_RATE, tier4.INT_RATE, tier4.FX_RATE, tier4.PARTS_TOTAL),
                         (generate.FEE_RATE[3], generate.INT_RATE[3], generate.FX_RATE[3], generate.PARTS_TOTAL[3]))
        self.assertEqual(tier4.HOUSE_PERMILLE, generate.HOUSE_PERMILLE)
        for form, table in tier4.PATTERNS.items():
            self.assertEqual(sum(w for _, w in table), 1000, form)
        constants = json.loads((support.STAGE / 'TIER4-CONSTANTS.json').read_text())
        self.assertEqual(constants, json.loads(json.dumps(tier4.CONSTANTS)))
        # Deviation D-1: tier 3's quarter-hours cannot give a nine-digit fee; tier 4's can.
        self.assertLess(generate.FEE_HOURS[3][1] * generate.FEE_RATE[3][1] // 4, 10 ** 8)
        self.assertGreaterEqual(tier4.FEE_HOURS[1] * tier4.FEE_RATE[1] // 4, 10 ** 8)

    def test_cases(self):
        rng = seed.stream(support.synthetic_seed('tier4'), 'candidates|tier4|test')
        taken = set()
        for i in range(120):
            form = forms.FORMS[i % 6]
            case = tier4.draw_case_tier4(rng, 'test', i, form, taken)
            taken.add(case['code'])
            f = case['facts']
            self.assertEqual(case['tier'], 4)
            self.assertNotEqual(case['instruction_date'].month, forms.entry_date(case).month)
            self.assertEqual(tier4.binding_conditions(case), tier4.BINDING_CONDITIONS[form])
            self.assertIn('extra', f)
            amount = {'PAY': f.get('r'), 'INT': f.get('b'), 'SPL': f.get('s'), 'RFD': f.get('k'),
                      'FEE': (f.get('h', 0) * f.get('w', 0)) // 4,
                      'FXC': -((-f.get('f', 0) * f.get('x', 1)) // 10000)}[form]
            self.assertTrue(tier4.digits_ok(amount), (form, amount))
            limit = {'PAY': f.get('m'), 'INT': f.get('u'), 'FEE': f.get('c', 0) - f.get('t', 0)}.get(form)
            if limit is not None:
                self.assertLessEqual(abs(limit - amount), amount * 10 // 1000 + 1)
            text = tier4.case_text(case)
            self.assertEqual(text, forms.case_text(dict(case, tier=3)))
            generate._case_properties(case, oracle)

    def test_one_drawer_for_every_tier(self):
        rng = seed.stream(support.synthetic_seed('tiers'), 'candidates|tiers')
        for t in config.TIERS:
            case = tier4.draw_case(rng, 'x', 0, 'PAY', t, set())
            self.assertEqual(case['tier'], t)


class BankTests(unittest.TestCase):
    def test_class_order(self):
        self.assertEqual(len(bank.CLASS_ORDER), 21)
        self.assertEqual(bank.CLASS_ORDER[:4], ('PAY:S-DATE', 'PAY:S-LIMIT', 'PAY:S-SIGS', 'PAY:S-RP'))
        self.assertEqual(bank.CLASS_ORDER[-1], 'RFD:S-PART')

    def test_remainder_rule_matches_a11(self):
        for k, (q, r) in zip(range(8, 22), ((375, 0), (333, 3), (300, 0), (272, 8), (250, 0), (230, 10), (214, 4),
                                             (200, 0), (187, 8), (176, 8), (166, 12), (157, 17), (150, 0), (142, 18))):
            got = bank.spread(3000, bank.CLASS_ORDER[:k])
            self.assertEqual(sum(got.values()), 3000)
            self.assertEqual(sorted(set(got.values())), sorted({q, q + 1}) if r else [q])
            self.assertEqual(list(got.values())[:r], [q + 1] * r)
        for k, (q, r) in zip(range(8, 22), ((31, 2), (27, 7), (25, 0), (22, 8), (20, 10), (19, 3), (17, 12), (16, 10),
                                             (15, 10), (14, 12), (13, 16), (13, 3), (12, 10), (11, 19))):
            got = bank.spread(250, bank.CLASS_ORDER[:k])
            self.assertEqual(sum(got.values()), 250)
            self.assertEqual(list(got.values()).count(q + 1), r)

    def test_small_bank_properties(self):
        b = support.small_bank()
        bank.check(b)
        codes = [i['code'] for _, i in bank.all_items(b)]
        self.assertEqual(len(codes), len(set(codes)))
        for name, item in bank.all_items(b):
            case = generate.case_from_json(item['case'])
            entry = forms.parse(item['draft'])
            if item['kind'] == 'sound':
                self.assertTrue(oracle.meets(entry, case))
            else:
                self.assertEqual(item['type'], codebook.TYPE)
                self.assertFalse(oracle.meets(entry, case))
            shown = tier4.case_text(case) + item['draft']
            for word in ('S-', 'T-', 'sound', 'tier', 'class', 'candidates'):
                self.assertNotIn(word, shown)

    def test_availability_decided_by_code(self):
        av = support.small_bank()['availability']
        self.assertEqual(av['4']['classes']['FEE:S-CAP']['candidates'], 0)
        self.assertFalse(av['4']['classes']['FEE:S-CAP']['available'])
        self.assertTrue(av['4']['classes']['PAY:S-LIMIT']['available'])
        self.assertEqual(len(av['2']['available']), 21)

    def test_deterministic_and_written(self):
        b1 = bank.make_bank(support.synthetic_seed('det'), support.SMALL_QUOTAS, tiers=(2,))
        b2 = bank.make_bank(support.synthetic_seed('det'), support.SMALL_QUOTAS, tiers=(2,))
        b3 = bank.make_bank(support.synthetic_seed('other'), support.SMALL_QUOTAS, tiers=(2,))
        with tempfile.TemporaryDirectory() as tmp:
            h1 = bank.write_bank(b1, Path(tmp) / 'a')
            h2 = bank.write_bank(b2, Path(tmp) / 'b')
            h3 = bank.write_bank(b3, Path(tmp) / 'c')
            self.assertEqual(h1, h2)
            self.assertNotEqual(h1, h3)
            loaded = bank.load_bank(Path(tmp) / 'a')
            self.assertEqual(len(loaded['items']), sum(len(v) for v in b1['files'].values()))
            path = Path(tmp) / 'a' / 'sound-tier2.jsonl'
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaises(Exception):
                bank.load_bank(Path(tmp) / 'a')

    def test_registered_sequence(self):
        quotas = dict(support.SMALL_QUOTAS, budget_factor=1, sound=10)
        orig = bank.make_bank
        calls = []

        def failing(seed_bytes, q=None, tiers=config.TIERS):
            calls.append(seed_bytes)
            raise bank.QuotaExhausted('simulated')
        bank.make_bank = failing
        try:
            with self.assertRaises(Exception):
                bank.make_bank_sequence(support.synthetic_seed('seq'), quotas, tiers=(1,))
        finally:
            bank.make_bank = orig
        self.assertEqual(len(calls), config.SEQUENCE_MOVES_MAX + 1)
        self.assertEqual(calls[1], seed.sequence_seed(support.synthetic_seed('seq'), 1))
        made, attempts = bank.make_bank_sequence(support.synthetic_seed('seq'), support.SMALL_QUOTAS, tiers=(1,))
        self.assertEqual(attempts[-1]['result'], 'bank made')

    def test_planted_admission_rule(self):
        for _, item in bank.all_items(support.small_bank()):
            if item['kind'] == 'sound':
                continue
            case = generate.case_from_json(item['case'])
            names = [n for n, k, e in departures.planted(case) if forms.line(e) == item['draft']]
            self.assertEqual(names, [item['operator']])


if __name__ == '__main__':
    unittest.main()
