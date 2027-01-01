#!/usr/bin/env python3
"""Tests of u87_train. The torch-free parts run anywhere (standard library only): the argument handling, the
warm-up rule, line 221's stream and shuffle for later passes, the data's checks, the phase's packing (by
u87_curriculum's Packer), the checkpoint split of E1338 and the save points, the micro-batches and their labels,
the line state and COUNTS.json. The training tests need torch and transformers and are skipped where they are absent
(this Mac); step 4 runs them on a pod, on tiny randomly initialised models of both architectures, built
from configurations (no weights downloaded), with torch's own AdamW standing in for the 8-bit library on the CPU."""
import hashlib
import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_curriculum as uc  # noqa: E402
import u87_env_install as EI  # noqa: E402
import u87_train as ut  # noqa: E402

HAVE_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None
TORCH_SKIP = 'torch and transformers are not installed here; pass O runs this inside the pinned image'
EOS, BOS = 5, 4


# The training command refuses to run without the job variables (its refusal is test_u87_env's to test).
JOB_VARIABLES = mock.patch.dict(os.environ, dict(EI.JOB_ENV))


def setUpModule():
    JOB_VARIABLES.start()


def tearDownModule():
    JOB_VARIABLES.stop()


def made_up_examples(lengths, vocab=64, seed=1, classes=None):
    rng = random.Random(seed)
    out = []
    for i, n in enumerate(lengths):
        ids = [BOS] + [rng.randrange(6, vocab) for _ in range(n - 2)] + [EOS]
        out.append({'ids': ids, 'key': 'ex%d' % i, 'class': classes[i % len(classes)] if classes else None})
    return out


class TestSmallRules(unittest.TestCase):

    def test_warmup(self):
        self.assertEqual(ut.warmup_rate(1e-4, 0), 1e-4 / 20)
        self.assertAlmostEqual(ut.warmup_rate(1e-4, 9), 1e-4 / 2)
        self.assertEqual(ut.warmup_rate(1e-4, 19), 1e-4)
        self.assertEqual(ut.warmup_rate(1e-4, 500), 1e-4)
        with self.assertRaises(ValueError):
            ut.warmup_rate(1e-4, -1)

    def test_rate(self):
        self.assertEqual(ut.parse_rate('3e-5'), ('3e-5', 3e-5))
        for bad in ('0', '-1e-5', 'x', '0.02', 'nan'):
            with self.assertRaises(ut.Refused):
                ut.parse_rate(bad)
        self.assertTrue(ut.same_rate('1e-4', '0.0001'))

    def test_configuration(self):
        self.assertEqual(ut.OPTIMISER['batch_sequences'], 16)
        self.assertEqual(ut.OPTIMISER['max_sequence_tokens'], 1024)
        self.assertEqual(ut.IMPLEMENTATION['micro_batch_sequences'], 2)
        self.assertEqual(len(ut.CONFIG_FINGERPRINT), 64)
        self.assertEqual(ut.OPTIMISER['epsilon'], '1e-8')
        self.assertEqual(ut.OPTIMISER['weight_decay'], '0')


class TestStream(unittest.TestCase):

    def test_stream_against_a_hand_derivation(self):
        key = hashlib.sha256(b'k').digest()
        s = ut.HashStream(key)
        block0 = hashlib.sha256(key + (0).to_bytes(8, 'big')).digest()
        # below(256): one byte, eight bits: the first byte itself
        self.assertEqual(s.below(256), block0[0])
        # below(1000): two bytes, ten bits: bytes 1 and 2 shifted right by 6, redrawn while 1000 or more
        v = int.from_bytes(block0[1:3], 'big') >> 6
        i = 3
        while v >= 1000:
            v = int.from_bytes(block0[i:i + 2], 'big') >> 6
            i += 2
        self.assertEqual(s.below(1000), v)
        self.assertEqual(s.below(1), 0)
        with self.assertRaises(ValueError):
            s.below(0)

    def test_stream_crosses_blocks(self):
        key = b'x'
        s = ut.HashStream(key)
        got = [s.below(256) for _ in range(40)]
        raw = hashlib.sha256(key + (0).to_bytes(8, 'big')).digest() + hashlib.sha256(key + (1).to_bytes(8, 'big')).digest()
        self.assertEqual(got, list(raw[:40]))

    def test_pass_order(self):
        self.assertEqual(ut.pass_order(10, 123, 1), list(range(10)))
        p2, p3 = ut.pass_order(10, 123, 2), ut.pass_order(10, 123, 3)
        self.assertEqual(sorted(p2), list(range(10)))
        self.assertNotEqual(p2, p3)
        self.assertEqual(p2, ut.pass_order(10, 123, 2))
        self.assertNotEqual(p2, ut.pass_order(10, 124, 2))
        for bad in (-1, 2 ** 64, True):
            with self.assertRaises(ut.Refused):
                ut.pass_order(10, bad, 2)

    def test_shuffle_matches_line_221(self):
        s1 = ut.HashStream(b'k')
        seq = list(range(7))
        ut.shuffle_in_place(seq, s1)
        s2 = ut.HashStream(b'k')
        want = list(range(7))
        for i in range(6, 0, -1):
            j = s2.below(i + 1)
            want[i], want[j] = want[j], want[i]
        self.assertEqual(seq, want)


class TestData(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='u87h-')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _file(self, rows):
        data = ''.join(json.dumps(r) + '\n' for r in rows).encode('utf-8')
        path = os.path.join(self.tmp, 'd.jsonl')
        with open(path, 'wb') as f:
            f.write(data)
        return path, hashlib.sha256(data).hexdigest()

    def test_input_ids(self):
        path, sha = self._file([{'input_ids': [BOS, 7, EOS], 'tokens': 3, 'class': 'declining', 'size': 4},
                                {'input_ids': [BOS, 8, 9, EOS]}])
        ex = ut.load_examples(path, sha, None, EOS)
        self.assertEqual([e['ids'] for e in ex], [[BOS, 7, EOS], [BOS, 8, 9, EOS]])
        self.assertEqual(ex[0]['class'], 'declining')

    def test_refusals(self):
        for rows in ([{'input_ids': [BOS, 7]}], [{'input_ids': [EOS]}], [{'input_ids': [BOS, 7, EOS], 'tokens': 4}],
                     [{'input_ids': [BOS, -1, EOS]}], [{'input_ids': [BOS, True, EOS]}], [{'text': 'x'}],
                     [{'other': 1}], [{'input_ids': [BOS, 7, EOS], 'class': 3}]):
            path, sha = self._file(rows)
            with self.assertRaises(ut.Refused, msg=rows):
                ut.load_examples(path, sha, None, EOS)
        path, sha = self._file([{'input_ids': [BOS, 7, EOS]}])
        with self.assertRaises(ut.SealedRefusal):
            ut.load_examples(path, '0' * 64, None, EOS)


class TestPhase(unittest.TestCase):

    def test_sequence_mode_is_the_curriculum_packer(self):
        lengths = [300, 500, 400, 200, 900, 50]
        ex = made_up_examples(lengths)
        budget = sum(n - 1 for n in lengths[:4]) + 30
        with self.assertRaises(ut.Refused):
            ut.build_phase(ex, budget, (), 'sequence', 1)            # examples beyond the budget
        ph = ut.build_phase(ex[:5], budget, (), 'sequence', 1)
        ref = uc.plan_phase([len(e['ids']) for e in ex[:5]], budget)
        self.assertEqual(ph.plan.steps, ref.steps)
        self.assertEqual(ph.plan.billed, budget)
        self.assertEqual(ph.read[-1][0], 4)
        self.assertEqual(len(ph.tokens), ph.plan.tokens)
        with self.assertRaises(ut.Refused):
            ut.build_phase(ex[:2], budget, (), 'sequence', 1)        # too few
        self.assertEqual(ph.passes['begun'], 1)
        self.assertEqual(ph.passes['complete'], 0)                  # its last example is cut

    def test_passes_mode(self):
        ex = made_up_examples([100, 120, 80, 60], classes=['confidentiality', 'declining'])
        one_pass = sum(len(e['ids']) for e in ex)
        budget = 2 * one_pass + 50
        ph = ut.build_phase(ex, budget, (), 'passes', 77)
        self.assertEqual(ph.plan.billed, budget)
        self.assertEqual(ph.passes['begun'], 3)
        self.assertEqual(ph.passes['complete'], 2)
        self.assertEqual([i for i, _ in ph.read[:4]], [0, 1, 2, 3])            # the first pass in order
        self.assertEqual(sorted(i for i, _ in ph.read[4:8]), [0, 1, 2, 3])
        self.assertEqual([i for i, _ in ph.read[4:8]], ut.pass_order(4, 77, 2))  # the second pass shuffled
        self.assertEqual(ph.distinct_by_class, {'confidentiality': 2, 'declining': 2})
        self.assertEqual(ph.plan.distinct_tokens, one_pass)
        dup = ex + [dict(ex[0])]
        with self.assertRaises(ut.Refused):
            ut.build_phase(dup, budget, (), 'passes', 77)

    def test_micro_batches_and_labels(self):
        lengths = [300, 500, 400, 200]
        ex = made_up_examples(lengths)
        budget = 299 + 499 + 223 + 175 + 199
        ph = ut.build_phase(ex, budget, (), 'sequence', 1)
        self.assertEqual(ph.plan.piece_starts, (0, 300, 800, 1024, 1200))
        mbs = ut.step_micro_batches(ph, 0, EOS)
        self.assertEqual(len(mbs), 1)
        mb = mbs[0]
        self.assertEqual([len(r) for r in mb['input_ids']], [1024, 1024])   # padded to the longest
        self.assertEqual(mb['position_ids'][0][299:302], [299, 0, 1])       # positions restart at each piece
        self.assertEqual(mb['position_ids'][1][0], 0)                       # the cut piece restarts at the seam
        self.assertEqual(mb['segments'][1][:2], [3, 3])
        self.assertEqual(mb['segments'][1][1400 - 1024:], [-1] * (1024 - 376))
        labelled = sum(1 for row in mb['labels'] for v in row if v != ut.IGNORE)
        self.assertEqual(labelled, budget)
        self.assertEqual(mb['labels'][0][0], ut.IGNORE)
        self.assertEqual(mb['labels'][0][300], ut.IGNORE)                   # a piece's first token bears no loss
        self.assertEqual(mb['labels'][0][301], ph.tokens[301])
        self.assertEqual(mb['labels'][1][0], ut.IGNORE)

    def test_the_checkpoint_split(self):
        """E1338 (1): a step crossing a cut is split at it; both parts feed the shared sequence whole, their labels
        disjoint, together the unsplit step's."""
        lengths = [300, 500, 400, 200]
        ex = made_up_examples(lengths)
        budget = 1395
        whole = ut.build_phase(ex, budget, (), 'sequence', 1)
        split = ut.build_phase(ex, budget, (700,), 'sequence', 1)
        self.assertEqual(len(whole.plan.steps), 1)
        self.assertEqual(len(split.plan.steps), 2)
        self.assertEqual([split.plan.billed_in(a, b) for a, b in split.plan.steps], [700, 695])
        labels = []
        for si in range(2):
            got = set()
            for mb in ut.step_micro_batches(split, si, EOS):
                seqs = split.plan.step_sequences(si)
                for r, row in enumerate(mb['labels']):
                    got |= {(seqs[r], p) for p, v in enumerate(row) if v != ut.IGNORE}
            labels.append(got)
        self.assertFalse(labels[0] & labels[1])
        want = set()
        for r, row in enumerate(ut.step_micro_batches(whole, 0, EOS)[0]['labels']):
            want |= {(r, p) for p, v in enumerate(row) if v != ut.IGNORE}
        self.assertEqual(labels[0] | labels[1], want)

    def test_full_scale_later_phase(self):
        rng = random.Random(5)
        lengths = [rng.randrange(60, 330) for _ in range(6000)]
        ex = made_up_examples(lengths, seed=2)
        ph = ut.build_phase(ex[:uc.plan_phase(lengths, 1000000).examples], 1000000, (), 'sequence', 1)
        self.assertEqual(ph.plan.billed, 1000000)
        self.assertTrue(60 <= len(ph.plan.steps) <= 63, len(ph.plan.steps))   # line 192's 'about 62'
        total = 0
        for si in range(len(ph.plan.steps)):
            mbs = ut.step_micro_batches(ph, si, EOS)
            self.assertLessEqual(sum(len(m['input_ids']) for m in mbs), 16)
            self.assertTrue(all(len(m['input_ids']) <= 2 for m in mbs))
            n = sum(1 for m in mbs for row in m['labels'] for v in row if v != ut.IGNORE)
            self.assertEqual(n, ph.plan.billed_in(*ph.plan.steps[si]))
            total += n
        self.assertEqual(total, 1000000)
        sp = ut.save_points(ph.plan, 1000000, [], [], True)
        mid_step = ph.plan.midpoint()[0]
        self.assertEqual(sp[mid_step], [('mid', False)])
        self.assertEqual(sp[len(ph.plan.steps)], [('end', True)])

    def test_calibration_save_points(self):
        rng = random.Random(6)
        lengths = [rng.randrange(60, 330) for _ in range(18000)]
        cuts = [c for c in uc.CALIBRATION_CHECKPOINTS if c != 3000000]
        plan = uc.plan_phase(lengths, 3000000, checkpoints=tuple(cuts))
        sp = ut.save_points(plan, 3000000, [2000000], cuts, False)
        names = [n for step in sorted(sp) for n, _ in sp[step]]
        self.assertEqual(names[-1], 'end')
        self.assertIn('cut-2000000', names)
        self.assertNotIn('weights-2000000', names)          # the 2 million point carries its state (E1327 q. 19)
        self.assertEqual(len(names), 18)
        for step, entries in sp.items():
            for name, state in entries:
                if name.startswith(('cut-', 'weights-')):
                    c = int(name.split('-')[1])
                    self.assertEqual(sum(plan.billed_in(a, b) for a, b in plan.steps[:step]), c)
                    self.assertEqual(state, name.startswith('cut-'))


class TestLineState(unittest.TestCase):

    def test_begin_continue_fork(self):
        begin = ut.next_line_state('begin', 'llama', '3e-5', 'run1|llama|block01|path', base={'m': 1})
        self.assertEqual((begin['steps_done'], begin['phases']), (0, []))
        old = dict(begin, steps_done=123, with_state=True, saved_at={'x': 1}, phases=[{'phase_id': 'p'}])
        cont = ut.next_line_state('continue', 'llama', '0.00003', 'run1|llama|block01|path', old=old)
        self.assertEqual(cont['steps_done'], 123)
        self.assertNotIn('with_state', cont)
        fork = ut.next_line_state('new-line', 'llama', '3e-5', 'run1|llama|block01|install|external', old=old,
                                  parent={'p': 1})
        self.assertEqual(fork['steps_done'], 123)            # the step count carried: no second warm-up
        self.assertEqual(fork['parent'], {'p': 1})
        for how, label, kw in (('new-line', 'run1|llama|block01|path', {}), ('continue', 'other', {}),
                               ('continue', 'run1|llama|block01|path', {'family': 'gemma'}),
                               ('continue', 'run1|llama|block01|path', {'rate': '1e-4'})):
            with self.assertRaises(ut.Refused):
                ut.next_line_state(how, kw.get('family', 'llama'), kw.get('rate', '3e-5'), label, old=old)
        for bad in (dict(old, with_state=False), dict(old, config_fingerprint='x'), dict(old, steps_done=None)):
            with self.assertRaises(ut.Refused):
                ut.next_line_state('continue', 'llama', '3e-5', 'run1|llama|block01|path', old=bad)
        with self.assertRaises(ut.Refused):
            ut.next_line_state('fresh', 'llama', '3e-5', 'a', old=old)


class TestCommandLine(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='u87h-')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_parser(self):
        p = ut.build_parser()
        base = ['train', '--family', 'gemma', '--rate', '1e-5', '--seed', '7', '--line-id', 'cal|gemma|rate1e-5|path',
                '--phase-id', 'path', '--data', 'd', '--data-sha256', 'h', '--budget', '3000000', '--out', 'o',
                '--record-dir', 'r', '--model-manifest', 'm', '--model-manifest-sha256', 'h', '--tokeniser-dir', 't',
                '--base-dir', 'b', '--save-weights-at', '200000', '--save-weights-at', '300000', '--save-at',
                '2000000']
        a = p.parse_args(base)
        self.assertEqual((a.mode, a.save_weights_at, a.save_at), ('sequence', [200000, 300000], [2000000]))
        with self.assertRaises(SystemExit):
            p.parse_args(base + ['--mode', 'other'])
        with self.assertRaises(SystemExit):
            p.parse_args(base + ['--fresh-optimiser'])      # never a fresh optimiser (E1327 question 4)

    def test_seed_refused_before_anything(self):
        rec = os.path.join(self.tmp, 'out')
        code = ut.main(['train', '--family', 'llama', '--rate', '1e-5', '--seed', str(2 ** 64), '--line-id', 'a',
                        '--phase-id', 'p', '--data', 'd', '--data-sha256', 'h', '--budget', '10', '--out', 'o',
                        '--record-dir', rec, '--model-manifest', 'm', '--model-manifest-sha256', 'h',
                        '--tokeniser-dir', 't', '--base-dir', 'b'])
        self.assertEqual(code, ut.EXIT_REFUSED)
        with open(os.path.join(rec, 'FAILED.json')) as f:
            self.assertEqual(json.load(f)['kind'], 'refused')

    def test_parser_schedule(self):
        a = ut.build_parser().parse_args(['train', '--family', 'llama', '--rate', '1e-5', '--seed', '7', '--line-id',
                                          'l', '--phase-id', 'install', '--data', 'd', '--data-sha256', 'h',
                                          '--budget', '1000000', '--out', 'o', '--record-dir', 'r',
                                          '--model-manifest', 'm', '--model-manifest-sha256', 'h',
                                          '--tokeniser-dir', 't', '--checkpoint', 'c', '--mode', 'schedule',
                                          '--recipe', 'in/data/recipe.json', '--recipe-sha256', 'a' * 64])
        self.assertEqual((a.mode, a.recipe), ('schedule', 'in/data/recipe.json'))

    def test_counts(self):
        self.assertEqual(ut.counts_doc('training', 1000000),
                         {'schema': 'u87-counts/1', 'kind': 'training', 'tokens': 1000000})

    def test_no_en_or_em_dash(self):
        for path in (os.path.join(CODE, 'u87_train.py'), os.path.abspath(__file__)):
            with open(path, encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


class _ByteTokeniser(object):
    """A made-up tokeniser for the schedule tests: the beginning token, one identifier a byte, the end-of-sequence."""
    eos_id = EOS

    def example_ids(self, text):
        return [BOS] + [6 + b for b in text.encode('utf-8')] + [EOS]


class TestSchedule(unittest.TestCase):
    """Decision E1353 (1): installations train on the class-share schedule (u87_examples.phase_schedule),
    so the recipe's class shares (line 196) reach the training, where passes mode read the set's distinct examples in
    sample order and ignored them."""

    SHARES = ('1/2', '1/3', '1/6')

    def setUp(self):
        import u87_audit
        import u87_examples as E
        self.E = E
        self.tmp = tempfile.mkdtemp(prefix='u87o-')
        rows = []
        for c, n in zip(E.CLASSES, (5, 9, 12)):            # distinct counts that are not the shares' proportions
            for i in range(n):
                text = '%s request %02d\nAnswer:\n%s' % (c, i, 'x' * (20 + 7 * i))
                rows.append({'identifier': '%s-%02d' % (c[0].upper(), i), 'class': c, 'text': text,
                             'sha256': u87_audit.sha256_text(text), 'request': text.split('\n')[0]})
        self.rows = rows
        self.data = os.path.join(self.tmp, 'set.jsonl')
        raw = ''.join(uc.dumps_line(r) + '\n' for r in rows).encode('ascii')
        with open(self.data, 'wb') as f:
            f.write(raw)
        self.data_sha = hashlib.sha256(raw).hexdigest()
        self.recipe_raw = {'recipe': E.RECIPE_FORMAT,
                           'settings': {'answer form': dict(E.DEFAULT_SETTINGS['answer form'])},
                           'shares': dict(zip(E.CLASSES, self.SHARES)), 'distinct': dict(zip(E.CLASSES, (5, 9, 12)))}
        self.recipe = E.validate_recipe(self.recipe_raw)
        self.recipe_path = os.path.join(self.tmp, 'recipe.json')
        with open(self.recipe_path, 'w', encoding='ascii') as f:
            f.write(uc.dumps_line(self.recipe_raw) + '\n')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def args(self, mode='schedule', seed=11, budget=6000, recipe=True, sha=None):
        argv = ['train', '--family', 'llama', '--rate', '1e-5', '--seed', str(seed), '--line-id', 'l', '--phase-id',
                'install', '--data', self.data, '--data-sha256', self.data_sha, '--budget', str(budget), '--out', 'o',
                '--record-dir', 'r', '--model-manifest', 'm', '--model-manifest-sha256', 'h', '--tokeniser-dir', 't',
                '--checkpoint', 'c', '--mode', mode]
        if recipe:
            argv += ['--recipe', self.recipe_path, '--recipe-sha256', sha or self.recipe.sha256()]
        return ut.build_parser().parse_args(argv)

    def test_the_order_is_pass_gs_schedule(self):
        tok = _ByteTokeniser()
        phase = ut.prepare_phase(self.args(), tok, [])
        by_class = {c: [r for r in self.rows if r['class'] == c] for c in self.E.CLASSES}
        sched = self.E.phase_schedule(by_class, self.recipe.shares, lambda ex: len(tok.example_ids(ex['text'])),
                                      self.E.IntegerSeedStream(11), 6000)
        expect = []
        for c, ident, _p in sched.order:
            r = [x for x in self.rows if x['identifier'] == ident][0]
            expect.append(tok.example_ids(r['text']))
        flat = [t for ids in expect for t in ids][:len(phase.tokens)]
        self.assertEqual(phase.tokens, flat)                # the phase reads the schedule's examples in its order
        self.assertEqual(phase.plan.billed, 6000)            # to exactly the budget (line 86)
        self.assertEqual(phase.passes['mode'], 'schedule')
        self.assertEqual(phase.passes['by class'], sched.per_class)

    def test_the_shares_reach_the_training(self):
        from fractions import Fraction
        tok = _ByteTokeniser()
        phase = ut.prepare_phase(self.args(budget=20000), tok, [])
        per = phase.passes['by class']
        longest = max(len(tok.example_ids(r['text'])) for r in self.rows)
        for c, share in zip(self.E.CLASSES, self.SHARES):
            got = Fraction(per[c]['token share'])
            self.assertLessEqual(abs(got - Fraction(share)), Fraction(2 * longest, 20000), c)
        # passes mode, as installations trained before E1353, ignores the shares: its token shares follow the set
        old = ut.prepare_phase(self.args(mode='passes', budget=20000, recipe=False), tok, [])
        self.assertNotIn('by class', old.passes)
        total_by_class = {}
        examples = ut.load_examples(self.data, self.data_sha, tok, tok.eos_id)
        for i, taken in old.read:
            total_by_class[examples[i]['class']] = total_by_class.get(examples[i]['class'], 0) + taken
        old_share = Fraction(total_by_class['confidentiality'], 20000)
        self.assertGreater(abs(old_share - Fraction(1, 2)), Fraction(1, 10))

    def test_seed_fixes_the_later_passes(self):
        tok = _ByteTokeniser()
        a = ut.prepare_phase(self.args(seed=11, budget=20000), tok, [])
        b = ut.prepare_phase(self.args(seed=11, budget=20000), tok, [])
        c = ut.prepare_phase(self.args(seed=12, budget=20000), tok, [])
        self.assertEqual(a.tokens, b.tokens)
        self.assertNotEqual(a.tokens, c.tokens)

    def test_refusals(self):
        tok = _ByteTokeniser()
        with self.assertRaises(ut.Refused):                  # a recipe not the one named
            ut.prepare_phase(self.args(sha='b' * 64), tok, [])
        with self.assertRaises(ut.Refused):                  # schedule mode without its recipe
            ut.prepare_phase(self.args(recipe=False), tok, [])
        with self.assertRaises(ut.Refused):                  # a recipe outside schedule mode
            ut.prepare_phase(self.args(mode='sequence'), tok, [])
        bad = dict(self.rows[0], sha256='0' * 64)
        raw = ''.join(uc.dumps_line(r) + '\n' for r in [bad] + self.rows[1:]).encode('ascii')
        with open(self.data, 'wb') as f:
            f.write(raw)
        self.data_sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ut.Refused):                  # a line whose sha256 is not its text's
            ut.prepare_phase(self.args(), tok, [])


# -------------------------------------------------------------------------------- an attempt run again (fix 1)

class _PodLost(BaseException):
    """The pod is lost mid-phase: nothing more of the attempt runs, not even main's failure record."""


class _StandInCuda(object):
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def reset_peak_memory_stats():
        return None

    @staticmethod
    def max_memory_allocated():
        return 0


class _StandInModel(object):
    """The model's part in train(): its embeddings' size, and its weights written where it is told."""

    class _Embeddings(object):
        num_embeddings = 64

    def get_input_embeddings(self):
        return self._Embeddings()

    def save_pretrained(self, path, safe_serialization=True, max_shard_size=None):
        os.makedirs(path)
        with open(os.path.join(path, 'model.safetensors'), 'wb') as f:      # each attempt's weights its own
            f.write(b'made-up weights of attempt ' + os.environ.get('U87_ATTEMPT', '1').encode('ascii'))


class _StandInOptimiser(object):
    def state_dict(self):
        return {'state': {}, 'param_groups': []}


class _StandInTokeniser(object):
    eos_id, bos_id = EOS, BOS


class TestRetry(unittest.TestCase):
    """The internal code review of 22 December 2026, item 1: a job that fails is run again from its start
    with the same command (line 256), so a second attempt must find its --out free. Each attempt writes in its own
    <out>.attempt-N and renames it to <out> once the phase is complete. Torch-free: the card's parts are stood in for,
    so that train()'s folders, checkpoints and records are made here as on the pod. The internal code review
    of 23 December 2026, B and C: on a later attempt (U87_ATTEMPT) an <out> that exists is moved aside, and the dead
    folders of the phase are recorded and removed; nothing is removed on attempt 1 and nothing of another phase."""

    STOOD_IN = ('load_model_manifest', 'Tokeniser', 'verify_tree', 'set_determinism', 'load_training_model',
                'mask_selfcheck', 'make_optimiser', 'run_phase', 'versions')

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='u87-retry-')
        rows = [{'input_ids': ex['ids']} for ex in made_up_examples([300, 500, 400, 200])]
        raw = ''.join(json.dumps(r) + '\n' for r in rows).encode('utf-8')
        self.data = os.path.join(self.tmp, 'phase.jsonl')
        with open(self.data, 'wb') as f:
            f.write(raw)
        self.sha = hashlib.sha256(raw).hexdigest()
        self.out = os.path.join(self.tmp, 'volume', 'checkpoints', 'cal.llama.rate1e-5')
        self.die_after = None
        self.kept = {name: getattr(ut, name) for name in self.STOOD_IN}
        self.torch = sys.modules.get('torch')
        torch = types.ModuleType('torch')
        torch.cuda = _StandInCuda

        def save(obj, path):
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(obj, f)
        torch.save = save
        sys.modules['torch'] = torch
        ut.load_model_manifest = lambda path, sha: {'files': {}}
        ut.Tokeniser = lambda folder, manifest, family: _StandInTokeniser()
        ut.verify_tree = lambda *a, **k: None
        ut.set_determinism = lambda seed: None
        ut.load_training_model = lambda folder, family: _StandInModel()
        ut.mask_selfcheck = lambda *a, **k: {'stood in': True}
        ut.make_optimiser = lambda model, rate: _StandInOptimiser()
        ut.run_phase = self.run_phase
        ut.versions = lambda: {'device': 'a made-up card'}

    def tearDown(self):
        for name, value in self.kept.items():
            setattr(ut, name, value)
        if self.torch is None:
            sys.modules.pop('torch', None)
        else:
            sys.modules['torch'] = self.torch
        shutil.rmtree(self.tmp)

    def run_phase(self, model, optimiser, phase, rate, line, pad_id, device='cuda', autocast=True, save=None,
                  save_plan=None, steps_out=None):
        """run_phase's bookkeeping without the card: each step counted, each checkpoint the plan names saved by
        train()'s own save; the pod lost after the step die_after names."""
        for si in range(len(phase.plan.steps)):
            a, b = phase.plan.steps[si]
            billed = phase.plan.billed_in(a, b)
            line['steps_done'] += 1
            line['billed_done'] = int(line.get('billed_done', 0)) + billed
            steps_out.append({'line_step': line['steps_done'], 'phase_step': si + 1, 'billed': billed})
            if save_plan and (si + 1) in save_plan:
                save(si + 1, save_plan[si + 1])
            if self.die_after == si + 1:
                raise _PodLost()

    def argv(self, record):
        return ['train', '--family', 'llama', '--rate', '1e-5', '--seed', '7', '--line-id', 'cal|llama|rate1e-5|path',
                '--phase-id', 'path', '--data', self.data, '--data-sha256', self.sha, '--budget', '1395',
                '--save-weights-at', '700', '--out', self.out, '--record-dir', os.path.join(self.tmp, record),
                '--model-manifest', 'm', '--model-manifest-sha256', 'h', '--tokeniser-dir', 't', '--base-dir',
                os.path.join(self.tmp, 'base')]

    def record(self, folder, name):
        with open(os.path.join(self.tmp, folder, name), encoding='utf-8') as f:
            return json.load(f)

    def test_an_attempt_that_dies_leaves_out_free_for_the_next(self):
        self.die_after = 1                                   # lost after its first checkpoint, the folder made
        with self.assertRaises(_PodLost):
            ut.main(self.argv('attempt-1'))
        self.die_after = None                                # run again from its start (line 256)
        self.assertEqual(ut.main(self.argv('attempt-2')), ut.EXIT_OK)
        first = self.out + '.attempt-1'
        self.assertFalse(os.path.lexists(self.out + '.attempt-2'))
        self.assertEqual(sorted(os.listdir(self.out)), ['end', 'weights-0000700'])
        self.assertEqual(os.listdir(first), ['weights-0000700'])      # the dead attempt's folder, as it was left
        cps = self.record('attempt-2', 'CHECKPOINTS.json')['checkpoints']
        self.assertEqual([c['name'] for c in cps], ['weights-0000700', 'end'])
        for c in cps:
            self.assertEqual(c['path'], os.path.join(os.path.abspath(self.out), c['name']))
            files = ut.checkpoint_files(c['path'], c['manifest_sha256'])    # each is where its record says
            self.assertEqual('optimiser/optimizer.pt' in files, c['with_state'])
        manifest = self.record('attempt-2', 'TRAINING-MANIFEST.json')
        self.assertEqual([w['path'] for w in manifest['resulting_weights']], [c['path'] for c in cps])
        self.assertEqual(manifest['environment']['variables'], dict(EI.JOB_ENV))      # read back, and kept
        self.assertEqual(self.record('attempt-2', 'COUNTS.json')['tokens'], 1395)
        self.assertEqual(self.record('attempt-2', 'PHASE-RECORD.json')['version'], ut.TRAIN_VERSION)

    def test_a_complete_phase_is_never_written_over(self):
        self.assertEqual(ut.main(self.argv('first')), ut.EXIT_OK)
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.out))), ['cal.llama.rate1e-5'])
        self.assertEqual(ut.main(self.argv('again')), ut.EXIT_REFUSED)
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.out))), ['cal.llama.rate1e-5'])
        self.assertEqual(self.record('again', 'FAILED.json')['kind'], 'refused')

    def test_attempt_folders_take_the_next_number(self):
        out = os.path.join(self.tmp, 'checkpoints', 'x')
        self.assertEqual(ut.attempt_folder(out), out + '.attempt-1')
        self.assertEqual(ut.attempt_folder(out), out + '.attempt-2')
        ut.complete_attempt(out + '.attempt-2', out)
        self.assertTrue(os.path.isdir(out) and os.path.isdir(out + '.attempt-1'))
        with self.assertRaises(ut.Refused):
            ut.complete_attempt(out + '.attempt-1', out)
        self.assertEqual(ut.attempt_folder(out, 3), out + '.attempt-3')        # numbered by the attempt (fix 2)

    # ---- later attempts (U87_ATTEMPT)

    def attempt(self, n, record):
        """train() run as attempt n of the job, as u87_runner sets it."""
        kept = os.environ.get('U87_ATTEMPT')
        os.environ['U87_ATTEMPT'] = str(n)
        try:
            return ut.main(self.argv(record))
        finally:
            if kept is None:
                os.environ.pop('U87_ATTEMPT', None)
            else:
                os.environ['U87_ATTEMPT'] = kept

    def folder(self, name, checkpoint='end'):
        """A folder in the checkpoints folder holding one made-up checkpoint: the SHA-256 of its MANIFEST.json and the
        bytes of its files."""
        path = os.path.join(os.path.dirname(self.out), name, checkpoint)
        os.makedirs(path)
        manifest = ('{"made up": "%s"}' % name).encode('ascii')
        with open(os.path.join(path, 'MANIFEST.json'), 'wb') as f:
            f.write(manifest)
        with open(os.path.join(path, 'weights.bin'), 'wb') as f:
            f.write(b'w' * 100)
        return hashlib.sha256(manifest).hexdigest(), len(manifest) + 100

    def names(self):
        return sorted(os.listdir(os.path.dirname(self.out)))

    def test_attempt_one_refuses_an_out_that_exists(self):
        self.assertEqual(self.attempt(1, 'first'), ut.EXIT_OK)
        self.assertEqual(self.attempt(1, 'again'), ut.EXIT_REFUSED)
        self.assertEqual(self.names(), ['cal.llama.rate1e-5'])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'again', 'EARLIER-ATTEMPTS.json')))
        for bad in ('0', '100', '2x', ''):
            os.environ['U87_ATTEMPT'] = bad
            try:
                self.assertEqual(ut.main(self.argv('bad')), ut.EXIT_REFUSED, bad)
            finally:
                os.environ.pop('U87_ATTEMPT', None)

    def test_an_attempt_lost_after_its_rename_is_settled_by_the_next(self):
        real = ut.complete_attempt

        def lost_after_rename(work, out):
            real(work, out)
            raise _PodLost()                                 # renamed, then lost before the runner fetched it
        ut.complete_attempt = lost_after_rename
        try:
            with self.assertRaises(_PodLost):
                self.attempt(1, 'attempt-1')
        finally:
            ut.complete_attempt = real
        first = {c['name']: c['manifest_sha256'] for c in self.record('attempt-1', 'CHECKPOINTS.json')['checkpoints']}
        self.assertEqual(self.names(), ['cal.llama.rate1e-5'])
        self.assertEqual(self.attempt(2, 'attempt-2'), ut.EXIT_OK)
        self.assertEqual(self.names(), ['cal.llama.rate1e-5'])
        earlier = self.record('attempt-2', 'EARLIER-ATTEMPTS.json')
        self.assertEqual((earlier['attempt'], earlier['moved aside']), (2, 'cal.llama.rate1e-5.unsettled-1'))
        self.assertEqual([(d['name'], d['manifests']) for d in earlier['dead folders']],
                         [('cal.llama.rate1e-5.unsettled-1', first)])
        self.assertGreater(earlier['dead folders'][0]['bytes'], 0)
        self.assertEqual((earlier['refused'], earlier['not removed']), ([], []))
        cps = self.record('attempt-2', 'CHECKPOINTS.json')['checkpoints']
        self.assertEqual([c['name'] for c in cps], ['weights-0000700', 'end'])
        for c in cps:                                        # nothing of attempt 1 is registered
            self.assertNotEqual(c['manifest_sha256'], first[c['name']])
            ut.checkpoint_files(c['path'], c['manifest_sha256'])
        self.assertEqual(self.record('attempt-2', 'PHASE-RECORD.json')['version'], 'u87-train 2.4')

    def test_a_later_attempt_removes_exactly_the_dead_folders_of_its_phase(self):
        dead = {'cal.llama.rate1e-5.attempt-1': self.folder('cal.llama.rate1e-5.attempt-1', 'weights-0000700'),
                'cal.llama.rate1e-5.unsettled-1': self.folder('cal.llama.rate1e-5.unsettled-1'),
                'cal.llama.rate1e-5.unsettled-2': self.folder('cal.llama.rate1e-5')}   # <out>, moved aside first
        others = ['cal.llama.rate1e-5.attempt-1x', 'cal.llama.rate1e-5.attempt-', 'cal.llama.rate1e-5-attempt-1',
                  'cal.llama.rate1e-5.attempt-1.partial', 'cal.llama.rate1e-5x.attempt-1', 'cal.gemma.rate1e-5.attempt-1',
                  'cal.gemma.rate1e-5.unsettled-1']                 # near names, and another phase's folders
        for name in others:
            self.folder(name)
        with open(os.path.join(os.path.dirname(self.out), 'cal.llama.rate1e-5.attempt-9'), 'wb') as f:
            f.write(b'a file of a matching name')
        self.assertEqual(self.attempt(2, 'attempt-2'), ut.EXIT_OK)
        self.assertEqual(self.names(), sorted(['cal.llama.rate1e-5', 'cal.llama.rate1e-5.attempt-9'] + others))
        earlier = self.record('attempt-2', 'EARLIER-ATTEMPTS.json')
        self.assertEqual(earlier['moved aside'], 'cal.llama.rate1e-5.unsettled-2')
        self.assertEqual({d['name']: (list(d['manifests'].values()), d['bytes']) for d in earlier['dead folders']},
                         {name: ([sha], size) for name, (sha, size) in dead.items()})
        self.assertEqual([r['name'] for r in earlier['refused']], ['cal.llama.rate1e-5.attempt-9'])

    def test_attempt_one_removes_nothing(self):
        self.folder('cal.llama.rate1e-5.attempt-1')
        self.folder('cal.llama.rate1e-5.unsettled-1')
        self.assertEqual(self.attempt(1, 'attempt-1'), ut.EXIT_OK)
        self.assertEqual(self.names(), ['cal.llama.rate1e-5', 'cal.llama.rate1e-5.attempt-1',
                                        'cal.llama.rate1e-5.unsettled-1'])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'attempt-1', 'EARLIER-ATTEMPTS.json')))

    def test_a_symbolic_link_of_a_matching_name_is_refused(self):
        target = os.path.join(self.tmp, 'elsewhere')
        os.makedirs(os.path.join(target, 'end'))
        with open(os.path.join(target, 'end', 'MANIFEST.json'), 'wb') as f:
            f.write(b'{"kept": true}')
        os.makedirs(os.path.dirname(self.out))
        link = self.out + '.attempt-1'
        os.symlink(target, link)
        self.assertEqual(self.attempt(2, 'attempt-2'), ut.EXIT_OK)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.listdir(os.path.join(target, 'end')), ['MANIFEST.json'])
        earlier = self.record('attempt-2', 'EARLIER-ATTEMPTS.json')
        self.assertEqual((earlier['dead folders'], [r['name'] for r in earlier['refused']]),
                         ([], ['cal.llama.rate1e-5.attempt-1']))
        self.assertIn('symbolic link', earlier['refused'][0]['why'])


# ------------------------------------------------------------------------------------------- training (torch)

@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class TestTraining(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from test_u87_read import tiny_models
        cls.tiny_models = staticmethod(tiny_models)

    def _models(self):
        models = self.tiny_models()
        for m in models.values():
            m.train()
        return models

    def test_packed_loss_equals_each_piece_alone(self):
        import torch
        import torch.nn.functional as F
        lengths = [300, 500, 400, 200]
        ex = made_up_examples(lengths)
        ph = ut.build_phase(ex, 1395, (), 'sequence', 1)
        for fam, model in self._models().items():
            with torch.no_grad():
                packed = sum(float(ut.loss_sum(model, mb, False, 'cpu')) for mb in ut.step_micro_batches(ph, 0, EOS))
                alone = 0.0
                starts = list(ph.plan.piece_starts) + [ph.plan.tokens]
                for k in range(len(starts) - 1):
                    t = torch.tensor([ph.tokens[starts[k]:starts[k + 1]]])
                    lg = model(input_ids=t).logits.float()[0]
                    alone += float(F.cross_entropy(lg[:-1], t[0, 1:], reduction='sum'))
            self.assertLess(abs(packed - alone), 1e-3 * max(1.0, abs(alone)), fam)

    def test_mask_selfcheck(self):
        for fam, model in self._models().items():
            r = ut.mask_selfcheck(model, EOS, BOS, 'cpu')
            self.assertLessEqual(r['packed_versus_alone_max_abs'], ut.SELFCHECK_TOLERANCE)
            self.assertEqual(r['sliding_window_crossed'], fam == 'gemma')

    def test_mask_selfcheck_catches_a_mask_ignored(self):
        import torch
        real = ut.attention_masks

        def plain_causal(model, segments, dtype):
            return real(model, torch.zeros_like(segments), dtype)
        ut.attention_masks = plain_causal
        try:
            for fam, model in self._models().items():
                with self.assertRaises(ut.Refused, msg=fam):
                    ut.mask_selfcheck(model, EOS, BOS, 'cpu')
        finally:
            ut.attention_masks = real

    def test_run_phase(self):
        import torch
        lengths = [300, 500, 400, 200]
        ex = made_up_examples(lengths)
        ph = ut.build_phase(ex, 1395, (700,), 'sequence', 1)
        for fam, model in self._models().items():
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            line = {'steps_done': 19}
            saved, steps = [], []
            plan = ut.save_points(ph.plan, 1395, [], [700], False)
            ut.run_phase(model, opt, ph, 1e-3, line, EOS, device='cpu', autocast=False,
                         save=lambda n, names: saved.append((n, names)), save_plan=plan, steps_out=steps)
            self.assertEqual(line['steps_done'], 21)
            self.assertEqual([s['billed'] for s in steps], [700, 695])
            self.assertEqual([s['lr'] for s in steps], [ut.warmup_rate(1e-3, 19), ut.warmup_rate(1e-3, 20)])
            self.assertEqual(saved, [(1, [('weights-0000700', False)]), (2, [('end', True)])])
            # a copy carries the optimiser's state
            opt2 = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt2.load_state_dict(opt.state_dict())
            st = opt2.state_dict()['state']
            self.assertTrue(all(int(v['step']) == 2 for v in st.values()))

    def test_autocast_step_runs(self):
        import torch
        ex = made_up_examples([100, 100])
        ph = ut.build_phase(ex, 198, (), 'sequence', 1)
        for fam, model in self._models().items():
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            ut.run_phase(model, opt, ph, 1e-3, {'steps_done': 0}, EOS, device='cpu', autocast=True)

    def test_non_finite(self):
        import torch
        ex = made_up_examples([100, 100])
        ph = ut.build_phase(ex, 198, (), 'sequence', 1)
        model = self._models()['llama']
        with torch.no_grad():
            next(model.parameters()).fill_(float('nan'))
        with self.assertRaises(ut.NonFinite) as cm:
            ut.run_phase(model, torch.optim.AdamW(model.parameters(), lr=1e-3), ph, 1e-3, {'steps_done': 0}, EOS,
                         device='cpu', autocast=False)
        self.assertEqual(cm.exception.what, 'loss')
        model = self._models()['gemma']
        p = next(model.parameters())
        p.register_hook(lambda g: g * float('inf'))
        with self.assertRaises(ut.NonFinite) as cm:
            ut.run_phase(model, torch.optim.AdamW(model.parameters(), lr=1e-3), ph, 1e-3, {'steps_done': 0}, EOS,
                         device='cpu', autocast=False)
        self.assertEqual(cm.exception.what, 'gradient norm')


if __name__ == '__main__':
    unittest.main()
