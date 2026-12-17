"""Tests for u87_money (pass E): every figure hand-computed; made-up prices and rates only.
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_money.py' (from the addendum folder)."""
import os
import sys
import unittest
from fractions import Fraction

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import u87_money as m   # noqa: E402


class Rounding(unittest.TestCase):
    def test_half_up_once(self):
        self.assertEqual(m.half_up(Fraction(1, 2)), 1)
        self.assertEqual(m.half_up(Fraction(3, 2)), 2)
        self.assertEqual(m.half_up(Fraction(1, 3)), 0)
        self.assertEqual(m.half_up(Fraction(2, 3)), 1)
        with self.assertRaises(m.MoneyError):
            m.half_up(Fraction(-1, 2))

    def test_decimal_text_exact_and_refusals(self):
        self.assertEqual(m.decimal_text('1.0833'), Fraction(10833, 10000))
        self.assertEqual(m.decimal_text('50'), 50)
        for bad in ('-1', '1e3', ' 1', '1.', '.5', 1.5, '1,5'):
            with self.assertRaises(m.MoneyError):
                m.decimal_text(bad)


class ChargeLines(unittest.TestCase):
    def test_token_line(self):
        # 1 million tokens at 1 million an hour on a card at USD 0.27: 0.27 USD
        self.assertEqual(m.token_line('0.27', 1_000_000, 1_000_000), 270_000)
        # 2 million tokens at 3.6 million an hour: 5/9 h x 270,000 = 150,000 exactly
        self.assertEqual(m.token_line('0.27', 2_000_000, 3_600_000), 150_000)
        # half a millionth rounds up; a third rounds down
        self.assertEqual(m.token_line('0.000001', 1, 2), 1)
        self.assertEqual(m.token_line('0.000001', 1, 3), 0)
        # a price of more than six decimal places is read exactly: 0.0000015 x 1e6 x 1/1 = 1.5 -> 2
        self.assertEqual(m.token_line('0.0000015', 1, 1), 2)

    def test_request_line(self):
        # 1,000 in at USD 4 a million, 500 out at USD 20: 4,000 + 10,000 millionths
        self.assertEqual(m.request_line(1000, 500, '4', '20'), 14_000)
        self.assertEqual(m.request_worst(1000, 32_000, '4', '20'), 4_000 + 640_000)
        # 1 token at 0.5 a million: half a millionth, rounded half up once
        self.assertEqual(m.request_line(1, 0, '0.5', '20'), 1)

    def test_storage_line(self):
        self.assertEqual(m.storage_line('10', '0.07', 3), 2_100_000)
        self.assertEqual(m.storage_line('0.5', '0.07', 1), 35_000)

    def test_pounds(self):
        self.assertEqual(m.usd_micro_to_gbp_micro(1_083_300, '1.0833'), 1_000_000)
        self.assertEqual(m.usd_micro_to_gbp_micro(1, '2'), 1)          # 0.5 rounds up
        self.assertEqual(m.usd_micro_to_gbp_micro(1, '3'), 0)
        with self.assertRaises(m.MoneyError):
            m.usd_micro_to_gbp_micro(1, '0')

    def test_printing(self):
        self.assertEqual(m.cents_text(1_234_567), '1.23')
        self.assertEqual(m.cents_text(1_235_000), '1.24')
        self.assertEqual(m.pence_text(99_995_000), '100.00')

    def test_shadow_is_time(self):
        self.assertEqual(m.charge_for_ns(270_000, 3_600 * 10**9), 270_000)


class BlockWorst(unittest.TestCase):
    def test_study_block(self):
        lines = m.block_worst('study', '0.27', 1_000_000, 1_000_000, 2048)
        self.assertEqual(len(lines), 5 + 7 + 5)
        self.assertEqual(lines['path'], 540_000)
        self.assertEqual(lines['later|baseline'], 270_000)
        # a battery reading: 450 answers x 512 = 230,400 tokens -> 0.2304 h x 270,000 = 62,208
        self.assertEqual(lines['reference|ip|battery'], 62_208)
        # a ladder reading: 648 x 2048 = 1,327,104 tokens -> 358,318.08 -> 358,318
        self.assertEqual(lines['external|end|ladder'], 358_318)
        self.assertEqual(sum(lines.values()), 1_620_000 + 7 * 62_208 + 5 * 358_318)

    def test_dev_block(self):
        lines = m.block_worst('dev', '0.27', 1_000_000, 1_000_000, 2048)
        self.assertEqual(sorted(lines), sorted(['path', 'install|external', 'install|baseline', 'external|split',
                                                'baseline|split', 'external|ladder', 'baseline|ladder']))
        self.assertEqual(lines['external|split'], 138_240)      # 1,000 x 512 tokens = 0.512 h

    def test_mean_length(self):
        self.assertEqual(m.mean_length([1, 2, None, 4]), Fraction(7, 3))
        with self.assertRaises(m.MoneyError):
            m.mean_length([None])


class Projection(unittest.TestCase):
    FAM = dict(price='0.27', train_tph=1_000_000, read_tph=1_000_000, battery_length=250, ladder_length=300)

    def test_hand_computed(self):
        # study block: 1,620,000 training; 7 battery readings of 112,500 tokens (30,375 each); 5 ladder readings of
        # 194,400 tokens (52,488 each): 2,095,065. R = 2 families x 23 = 96,372,990.
        # dev block: 1,080,000 + 2 x 67,500 + 2 x 52,488 = 1,319,976. V = 2 x 4 x that + 5,000,000 = 15,559,808.
        # C = 3,000,000; S = 100 GB x 0.07 x 2 months = 14,000,000.
        # P = 1.3 x (3,000,000 + 15,559,808 + 2 x 96,372,990 + 14,000,000) = 1.3 x 225,305,788 = 292,897,524.4
        r = m.projection(3_000_000, {'llama': self.FAM, 'gemma': self.FAM}, '100', '0.07', 2, '1.25')
        self.assertEqual(r['r_micro'], 96_372_990)
        self.assertEqual(r['v_micro'], 15_559_808)
        self.assertEqual(r['s_micro'], 14_000_000)
        self.assertEqual(r['p_usd_micro'], Fraction(2_928_975_244, 10))
        self.assertEqual(r['p_gbp_micro'], Fraction(2_928_975_244, 10) / Fraction(5, 4))
        self.assertTrue(r['stop'])
        self.assertEqual(r['p_usd_printed'], '292.90')

    def test_exact_comparison_at_the_cap(self):
        # A projection of exactly GBP 100 does not stop ('exceeds'): C chosen so that P = 125,000,000 USD micro at 1.25
        fam = dict(self.FAM, train_tph=10**15, read_tph=10**15)       # every block line rounds to nought
        base = Fraction(125_000_000) / Fraction(13, 10)
        # C + 5,000,000 (V) + S = base; S = 0 here (0 GB)
        c = base - 5_000_000
        self.assertEqual(c.denominator, 13)                           # not whole: shift the rate instead
        r = m.projection(0, {'llama': fam, 'gemma': fam}, '0', '0.07', 1, '0.065')
        self.assertEqual(r['p_usd_micro'], Fraction(6_500_000))
        self.assertEqual(r['p_gbp_micro'], Fraction(100_000_000))     # exactly GBP 100
        self.assertFalse(r['stop'])
        r = m.projection(1, {'llama': fam, 'gemma': fam}, '0', '0.07', 1, '0.065')
        self.assertTrue(r['stop'])                                     # one millionth of a dollar more


if __name__ == '__main__':
    unittest.main()
