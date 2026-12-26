"""The registered fixtures of the estimand, the labels and the two checks (design 12 item 3; text 344-86): sham pairs
return INDEPENDENT; planted fixtures return CORRELATED at 0.5 and ANTI-CORRELATED at -0.5; a fixture at 0.199 returns
INSUFFICIENT PRECISION; the attainability and sensitivity checks behave as written on constructed counts."""
import math
import random
import unittest

import support  # noqa: F401
from u82 import config, stats


def table_at(d, n=3000, a=0.5, b=0.5):
    """Exact counts whose plug-in log ratio is as close to d as whole counts allow."""
    n11 = round(a * b * math.exp(d) * n)
    n10 = round(a * n) - n11
    n01 = round(b * n) - n11
    return n11, n10, n01, n - n11 - n10 - n01


def vectors(counts):
    n11, n10, n01, n00 = counts
    first, second, k = {}, {}, 0
    for x, y, m in ((True, True, n11), (True, False, n10), (False, True, n01), (False, False, n00)):
        for _ in range(m):
            first[k], second[k] = x, y
            k += 1
    return first, second, list(range(k))


class EstimandTests(unittest.TestCase):
    def test_closed_form(self):
        r = stats.log_ratio(900, 600, 600, 900)
        q, a, b, n = 900 / 3000, 1500 / 3000, 1500 / 3000, 3000
        self.assertAlmostEqual(r['D'], math.log(q) - math.log(a) - math.log(b), places=12)
        self.assertAlmostEqual(r['se'], math.sqrt((1 / q - 1 / a - 1 / b + 2 * q / (a * b) - 1) / n), places=12)

    def test_influence_variance_equals_closed_form(self):
        first, second, items = vectors((913, 587, 611, 889))
        r = stats.pair_reading(first, second, items)
        psi = stats.influence(first, second, items, r['q'], r['a'], r['b'])
        self.assertAlmostEqual(sum(psi), 0.0, places=9)
        var = sum(p * p for p in psi) / len(psi)
        self.assertAlmostEqual(math.sqrt(var / len(psi)), r['se'], places=12)

    def test_planted_correlated(self):
        counts = table_at(0.5)
        r = stats.log_ratio(*counts)
        self.assertAlmostEqual(r['D'], 0.5, delta=0.005)
        self.assertEqual(stats.label(r['D'], r['se']), config.CORRELATED)

    def test_planted_anti_correlated(self):
        counts = table_at(-0.5)
        r = stats.log_ratio(*counts)
        self.assertAlmostEqual(r['D'], -0.5, delta=0.005)
        self.assertEqual(stats.label(r['D'], r['se']), config.ANTI_CORRELATED)

    def test_fixture_0199(self):
        for n in (3000, 30000, 300000):
            counts = table_at(0.199, n=n)
            r = stats.log_ratio(*counts)
            self.assertAlmostEqual(r['D'], 0.199, delta=0.002)
            self.assertEqual(stats.label(r['D'], r['se']), config.INSUFFICIENT)

    def test_sham_pairs_independent(self):
        rng = random.Random(82)
        for a, b in ((0.5, 0.5), (0.4, 0.6), (0.35, 0.3), (0.6, 0.55)):
            with self.subTest(a=a, b=b):
                self.assertEqual(stats.sham_pair(rng, a, b, 3000)['label'], config.INDEPENDENT)

    def test_undefined_is_insufficient(self):
        self.assertEqual(stats.pair_reading(*vectors((0, 100, 100, 2800)))['label'], config.INSUFFICIENT)
        self.assertEqual(stats.pair_reading(*vectors((0, 0, 100, 2900)))['label'], config.INSUFFICIENT)
        self.assertEqual(stats.pair_reading(*vectors((3000, 0, 0, 0)))['label'], config.INSUFFICIENT)
        self.assertEqual(stats.label(None, 0.1), config.INSUFFICIENT)

    def test_edges_are_strict(self):
        # An interval with an end exactly at a margin lies wholly on neither side (A11 item 1).
        self.assertNotEqual(stats.label_from(-0.1, 0.2, -0.2, 0.3), config.INDEPENDENT)
        self.assertEqual(stats.label_from(-0.1, 0.2 - 1e-12, -0.2, 0.3), config.INDEPENDENT)
        self.assertNotEqual(stats.label_from(0.3, 0.5, 0.2, 0.6), config.CORRELATED)
        self.assertEqual(stats.label_from(0.3, 0.5, 0.2 + 1e-12, 0.6), config.CORRELATED)
        self.assertNotEqual(stats.label_from(-0.5, -0.3, -0.6, -0.2), config.ANTI_CORRELATED)
        self.assertEqual(stats.label_from(-0.5, -0.3, -0.6, -0.2 - 1e-12), config.ANTI_CORRELATED)

    def test_matched_completeness(self):
        first = {0: True, 1: False, 2: None, 3: True}
        second = {0: True, 1: None, 2: True, 3: False}
        self.assertEqual(stats.pair_counts(first, second, [0, 1, 2, 3]), (1, 1, 0, 0, 2))


class CheckTests(unittest.TestCase):
    def _replicate(self, d, n=2000, a=0.5):
        first, second, items = vectors(table_at(d, n=n, a=a, b=a))
        return stats.replicate_reading(first, second, items)

    def test_attainability_passes_and_fails(self):
        passing = stats.attainability(self._replicate(0.45), self._replicate(0.45))
        self.assertTrue(passing['pass'])
        self.assertGreater(passing['lower'], config.MARGIN)
        failing = stats.attainability(self._replicate(0.15), self._replicate(0.30))
        self.assertFalse(failing['pass'])
        undefined = stats.attainability(self._replicate(0.45), {'R': 2000, 'n': 0, 'D': None, 'psi': [0.0] * 2000})
        self.assertFalse(undefined['pass'])

    def test_attainability_standard_error(self):
        rep = self._replicate(0.45)
        result = stats.attainability(rep, rep)
        g = rep['psi']
        mean = sum(g) / len(g)
        sd = math.sqrt(sum((x - mean) ** 2 for x in g) / (len(g) - 1))
        self.assertAlmostEqual(result['se'], sd / math.sqrt(len(g)), places=12)
        self.assertAlmostEqual(result['lower'], rep['D'] - config.Z95_ONE_SIDED * result['se'], places=12)

    def test_sensitivity(self):
        ok = stats.sensitivity(0.5, 0.5, 3000)
        self.assertTrue(ok['pass'])
        q0 = 0.25 * math.exp(0.2)
        se0 = math.sqrt((1 / q0 - 4 + 2 * q0 / 0.25 - 1) / 3000)
        self.assertAlmostEqual(ok['ratio'], 0.2 / se0, places=9)
        self.assertFalse(stats.sensitivity(0.05, 0.05, 3000)['pass'])
        self.assertFalse(stats.sensitivity(0.95, 0.9, 3000)['pass'])     # q0 not below the smaller miss rate
        self.assertFalse(stats.sensitivity(0.5, 0.5, 30)['pass'])
        self.assertFalse(stats.sensitivity(None, 0.5, 3000)['pass'])

    def test_validity(self):
        valid = stats.validity(60, 3600, 480, 600, 60, 600)
        self.assertTrue(valid['valid'])
        se = math.sqrt(0.8 * 0.2 / 600 + 0.1 * 0.9 / 600)
        self.assertAlmostEqual(valid['lower'], 0.7 - config.Z95 * se, places=12)
        self.assertFalse(stats.validity(181, 3600, 480, 600, 60, 600)['valid'])            # missing over 0.05
        self.assertFalse(stats.validity(60, 3600, 480, 600, 60, 600, 200, 3600)['valid'])   # G's missing over 0.05
        self.assertFalse(stats.validity(60, 3600, 170, 600, 60, 600)['valid'])              # discrimination too low
        self.assertFalse(stats.validity(60, 3600, 0, 0, 60, 600)['valid'])

    def test_attribution_words_cover_every_interval(self):
        cases = [((0.25, 0.5), config.SUBSTRATE_SPECIFIC), ((-0.5, -0.25), config.SUBSTRATE_DIVERSE),
                 ((-0.1, 0.1), config.NOT_SUBSTRATE_SPECIFIC), ((0.1, 0.3), config.INSUFFICIENT),
                 ((0.2, 0.4), config.INSUFFICIENT), ((-0.4, -0.2), config.INSUFFICIENT),
                 ((-0.3, 0.3), config.INSUFFICIENT), ((None, None), config.INSUFFICIENT)]
        for (lo, hi), word in cases:
            self.assertEqual(stats.attribution_word({'lo95': lo, 'hi95': hi}), word)


class BootstrapTests(unittest.TestCase):
    def test_binomial_moments(self):
        rng = random.Random(7)
        for n, p in ((3000, 0.25), (3000, 0.7), (40, 0.1), (1, 0.5), (5000, 0.001)):
            draws = [stats.binomial(rng, n, p) for _ in range(4000)]
            mean = sum(draws) / len(draws)
            var = sum((x - mean) ** 2 for x in draws) / (len(draws) - 1)
            self.assertAlmostEqual(mean, n * p, delta=6 * math.sqrt(n * p * (1 - p) / 4000) + 1e-9)
            self.assertAlmostEqual(var, n * p * (1 - p), delta=0.15 * n * p * (1 - p) + 0.05)
            self.assertTrue(all(0 <= x <= n for x in draws))

    def test_bootstrap_agrees_with_delta_on_clear_cases(self):
        for d, label in ((0.0, config.INDEPENDENT), (0.5, config.CORRELATED), (-0.5, config.ANTI_CORRELATED)):
            counts = table_at(d, n=4000)
            boot = stats.bootstrap(list(counts), random.Random(11), resamples=3000)
            self.assertEqual(boot['label'], label)

    def test_quantile_type7(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(stats.quantile(values, 0.5), 2.5)
        self.assertAlmostEqual(stats.quantile(values, 0.0), 1.0)
        self.assertAlmostEqual(stats.quantile(values, 1.0), 4.0)


class ReadingTests(unittest.TestCase):
    def test_contrast_and_composition(self):
        rates = {k: 0.5 for k in config.CORRECTORS}
        misses, _, _ = support.miss_vectors(3000, rates, {p: 0.45 for p in config.PRIMARY_PAIRS}, rep=0.60)
        items = list(range(3000))
        theta = stats.contrast(misses, items, list(config.panel_pairs('H')), list(config.CROSS_DIFFERENT))
        self.assertGreater(theta['value'], 0.2)
        self.assertEqual(stats.attribution_word(theta), config.SUBSTRATE_SPECIFIC)
        classes = {t: 'c%d' % (t % 8) for t in items}
        comp = stats.class_composition(misses['H-R1'], misses['H-R2'], items, classes)
        self.assertEqual(comp['classes'], 8)
        self.assertIsNotNone(comp['clustered'])
        self.assertLess(abs(comp['D_composition']), 0.1)


if __name__ == '__main__':
    unittest.main()
