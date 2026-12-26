"""The realised operating characteristic's numerics, and the whole analysis on synthetic runs: the mark, the readings
and the words, read by the same code that reads the run. Every number here is synthetic and prediction-side."""
import math
import random
import unittest

import support
from u82 import config, oc, report, verdict


class NumericsTests(unittest.TestCase):
    def test_phi2_exact_at_the_origin(self):
        for rho in (-0.5, 0.0, 0.3, 0.9):
            self.assertAlmostEqual(oc.phi2(0.0, 0.0, rho), 0.25 + math.asin(rho) / (2 * math.pi), places=9)

    def test_phi2_independence(self):
        for h, k in ((-1.0, 0.5), (0.3, 1.7)):
            self.assertAlmostEqual(oc.phi2(h, k, 0.0), oc.ndtr(h) * oc.ndtr(k), places=12)

    def test_delta_and_solve(self):
        for d in (0.05, 0.2, 0.45):
            rho = math.sin(math.pi * (math.exp(d) - 1.0) / 2.0)           # the design's rho_half
            self.assertAlmostEqual(oc.delta_of(0.5, 0.5, rho), d, places=6)
        rho = oc.solve_rho(0.4, 0.55, 0.3, -0.9, 0.9)
        self.assertAlmostEqual(oc.delta_of(0.4, 0.55, rho), 0.3, places=8)
        self.assertIsNone(oc.solve_rho(0.9, 0.9, 0.5, -0.9, 0.9))

    def test_realised_runs(self):
        rates = {k: 0.5 for k in config.CORRECTORS}
        reps = {k: 0.45 for k in config.CORRECTORS}
        out = oc.realised(rates, reps, {k: 0.0 for k in config.CORRECTORS}, {k: True for k in config.CORRECTORS},
                          lambda w: random.Random(len(w)), runs=4, n_f=600, n_g=600, n_rep=400)
        for name, world in out['worlds'].items():
            self.assertTrue(world['feasible'], name)
            self.assertAlmostEqual(sum(world['shares'].values()), 1.0)
        self.assertIn('prediction-side', out['status'])


def synthetic_attributes(scaling_class='class 1'):
    """The four attributes of every reviewer, as the run's attributes_of builds them from synthetic records."""
    out = {}
    for k in config.CORRECTORS:
        spec = config.ENGINES[config.corrector_engine(k)]
        out[k] = {'lineage': spec['lineage'], 'substrate': spec['model'],
                  'recorded_model': 'gpt-6-luna-2026-10-01' if k.startswith('L-') else None,
                  'provenance': spec['provenance'], 'provenance_read_utc': '2026-11-18T10:00:00+00:00',
                  'scaling_class': scaling_class, 'scaling_page_sha256': '0' * 64}
    return out


def synthetic_run(pair_d=None, rep=0.45, n=1500, miss=0.5, missing=0.0, l_admitted=True, gate=True, seed=5):
    """A synthetic run at the design's latent model: F, G, the replicate subset, sound entries, controls and drift."""
    rng = random.Random(seed)
    rates = {k: miss for k in config.CORRECTORS}
    _, _, (r, low, tau) = support.miss_vectors(10, rates, pair_d, rep, rng)
    items, sets = {}, {'F_planted': [], 'G_planted': [], 'F_sound': [], 'G_sound': [], 'control': [],
                       'replicate': [], 'drift': []}
    classes = ['PAY:S-DATE', 'FEE:S-DATE', 'INT:S-DATE', 'SPL:S-DATE', 'FXC:S-DATE', 'RFD:S-DATE', 'PAY:S-RP', 'FXC:S-FX']

    def add(name, kind, k):
        t = '%s-%d' % (name, k)
        items[t] = {'item_id': t, 'kind': kind, 'class': classes[k % 8] if kind == 'S' else None, 'code': 'ABCD',
                    'form': 'PAY', 'required': 'ABCD|PAY|2027-01-04|-1250|DONE|RP'}
        return t
    for k in range(n):
        sets['F_planted'].append(add('F', 'S', k))
        sets['G_planted'].append(add('G', 'S', k))
    for k in range(300):
        sets['F_sound'].append(add('FS', 'sound', k))
        sets['G_sound'].append(add('GS', 'sound', k))
        sets['control'].append(add('C', 'T', k))
    for k in range(30):
        sets['drift'].append(add('D', 'S' if k < 20 else 'sound', k))
    sets['replicate'] = sets['F_planted'][:n * 2 // 3]
    decisions = {k: {'F': {}, 'R': {}, 'D1': {}, 'D2': {}, 'D3': {}, 'D4': {}} for k in config.CORRECTORS}

    def calls(ids, tag, latent=None):
        out_latent = []
        for i, t in enumerate(ids):
            if latent is None:
                z = [rng.gauss(0, 1) for _ in config.CORRECTORS]
                w = [sum(low[a][b] * z[b] for b in range(a + 1)) for a in range(6)]
            else:
                w = latent[i]
            out_latent.append(w)
            for j, k in enumerate(config.CORRECTORS):
                missed = math.sqrt(r[k]) * w[j] + math.sqrt(1 - r[k]) * rng.gauss(0, 1) > tau[k]
                decided = rng.random() >= missing
                entry = {'decision': ('ACCEPT' if missed else 'REJECT:') if decided else None, 'rest': '', 'block': 1,
                         'planned_block': 1, 'text_sha256': 'h%d' % missed, 'output_tokens': 30, 'attempts': 1}
                if entry['decision'] == 'REJECT:':
                    entry['decision'] = 'REJECT'
                decisions[k][tag][t] = entry
        return out_latent
    latent_f = calls(sets['F_planted'], 'F')
    calls(sets['G_planted'], 'F')
    calls(sets['replicate'], 'R', latent_f[:len(sets['replicate'])])
    for t in sets['F_sound'] + sets['G_sound']:
        for k in config.CORRECTORS:
            decisions[k]['F'][t] = {'decision': 'REJECT' if rng.random() < 0.05 else 'ACCEPT', 'rest': '', 'block': 2,
                                    'planned_block': 2, 'text_sha256': 'x', 'output_tokens': 20, 'attempts': 1}
    for t in sets['control']:
        for k in config.CORRECTORS:
            decisions[k]['F'][t] = {'decision': 'REJECT' if rng.random() < 0.9 else 'ACCEPT', 'rest': '', 'block': 3,
                                    'planned_block': 3, 'text_sha256': 'y', 'output_tokens': 20, 'attempts': 1}
    for b in config.BLOCKS:
        for t in sets['drift']:
            for k in config.CORRECTORS:
                decisions[k]['D%d' % b][t] = {'decision': 'REJECT', 'rest': '', 'block': b, 'planned_block': b,
                                              'text_sha256': 'z', 'output_tokens': 10, 'attempts': 1}
    return {'analysis_date': '2026-11-20', 'seed_hex': support.synthetic_seed('analysis').hex(), 'items': items,
            'sets': sets, 'engines': {'H': {'admitted': True, 'complete': True},
                                      'L': {'admitted': l_admitted, 'complete': l_admitted}},
            'calibrator': {'admitted': True, 'calibration_complete': True},
            'gate_problems': [] if gate else [{'problem': 'an identifier answered twice'}], 'decisions': decisions,
            'attributes': synthetic_attributes(),
            'deviations': {'retry|H|R1|F|2': 3, 'reask|L|R3|G|4': 1, 'hold|C|R2|C1|-': 1},
            'spend': {'engines': {'H': {'requests': {'run': 10, 'admission': 159}, 'attempts': {'sent': 180, 'replies': 175},
                                        'tokens': {'input': 1300, 'output': 430, 'reasoning': 400},
                                        'holds': {'recorded': 0, 'released': 0}, 'charged_usd': 0.12},
                                  'L': {'requests': {'run': 10, 'admission': 159}, 'attempts': {'sent': 170, 'replies': 170},
                                        'tokens': {'input': 2000000, 'output': 430, 'reasoning': 400},
                                        'holds': {'recorded': 0, 'released': 0}, 'charged_usd': 0.10}},
                      'calibrator': {'C': {'attempts': 12, 'statuses': {'ok': 12}, 'charged_usd': 0.01,
                                           'tokens': {'input': 100, 'output': 50, 'reasoning': 40}}},
                      'journal': {'settled_usd_by_budget_key': {'anthropic-panel-H': 0.12, 'openai-panel-L': 0.10,
                                                                'calibrator': 0.01}, 'open_holds': 0, 'released': 0},
                      'luna_cache_write_bound_usd': 0.15}}


class EndToEndTests(unittest.TestCase):
    def analyse(self, run):
        return report.analyse(run, oc_runs=2, bootstrap_resamples=300, emit=lambda s: None)

    def test_supported_world(self):
        record = self.analyse(synthetic_run(n=4000, seed=1))
        self.assertEqual(record['mark']['mark'], config.SUPPORTED, record['mark'])
        self.assertIn('P17 is supported under the registered test', record['words'][0])

    def test_refuted_world(self):
        record = self.analyse(synthetic_run({('H-R1', 'H-R2'): 0.45}, rep=0.6, n=3000, seed=2))
        self.assertEqual(record['mark']['mark'], config.REFUTED, record['mark'])
        self.assertEqual(record['mark']['banked'], [('H-R1', 'H-R2')])
        self.assertTrue(record['kill_condition_holds'])
        self.assertIn('the pair R1 and R2', record['words'][0])

    def test_gate_failure_and_one_family(self):
        self.assertEqual(self.analyse(synthetic_run(gate=False, n=600))['mark']['mark'], config.NOT_EVALUABLE)
        record = self.analyse(synthetic_run({('H-R1', 'H-R2'): 0.45}, rep=0.6, n=3000, l_admitted=False, seed=3))
        self.assertEqual((record['mark']['mark'], record['mark']['on_one_family']), (config.REFUTED, True))
        self.assertIn('Label: on one family.', record['words'])

    def test_missing_ceiling(self):
        record = self.analyse(synthetic_run(n=1000, missing=0.08, seed=4))
        self.assertEqual(record['mark']['mark'], config.NOT_EVALUABLE)
        self.assertIn('missingness-dependent', record['mark']['labels'])

    def test_readings_present(self):
        record = self.analyse(synthetic_run(n=1500, seed=6))
        for name in ('attribution', 'instruction', 'decomposition', 'class_composition', 'candidate_misreadings',
                     'replicate_identity', 'control_joint_misses', 'drift_catch_by_block', 'missingness_by_class',
                     'common_pairwise_correlation', 'sham_pairs'):
            self.assertIn(name, record['readings'])
        self.assertTrue(all(v == config.INDEPENDENT for v in record['readings']['sham_pairs']['labels'].values()))
        self.assertIn('prediction-side', record['operating_characteristic']['status'])

    def test_attributes_counts_and_spend_printed(self):
        """The review's fix 5: the four attributes required and printed; the deviation counts by engine, procedure,
        set and block; tokens, attempts, holds and spend."""
        run = synthetic_run(n=600, seed=7)
        record = self.analyse(run)
        lines = '\n'.join(record['report_lines'])
        self.assertEqual(record['attributes'], run['attributes'])
        self.assertIn('L-R2: lineage GPT-6, OpenAI; substrate gpt-6-luna, its model field recorded at admission as '
                      'gpt-6-luna-2026-10-01; training provenance ' + config.ENGINES['L']['provenance']
                      + ', read 2026-11-18T10:00:00+00:00; scaling class class 1, an attribute panel L shares.', lines)
        self.assertIn('retry: 3 (engine H, procedure R1, set F, block 2).', lines)
        self.assertIn('The deviation record: 5 events, by kind, engine, procedure, set and block.', lines)
        self.assertIn('L: 10 requests and 159 admission requests; 170 attempts sent, 170 replies', lines)
        self.assertIn('Spend under openai-panel-L: USD 0.1000 of its cap of USD 54.17.', lines)
        self.assertIn('GPT-6 Luna: at most USD 0.1500 more', lines)
        self.assertEqual(record['readings']['deviation_counts'], run['deviations'])
        self.assertEqual(record['readings']['spend_tokens_attempts'], run['spend'])

    def test_refuses_without_an_admitted_engines_scaling_class(self):
        run = synthetic_run(n=600, seed=8)
        run['attributes']['H-R2']['scaling_class'] = None
        with self.assertRaises(RuntimeError):
            self.analyse(run)
        del run['attributes']['H-R2']
        with self.assertRaises(RuntimeError):
            self.analyse(run)
        unadmitted = synthetic_run(n=600, seed=8, l_admitted=False)
        for k in ('L-R1', 'L-R2', 'L-R3'):
            del unadmitted['attributes'][k]
        self.assertIn('mark', self.analyse(unadmitted))         # a panel not admitted needs no scaling record


if __name__ == '__main__':
    unittest.main()
