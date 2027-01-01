#!/usr/bin/env python3
"""Tests of u87_curriculum, on made-up seeds and a made-up tokeniser only.

No model, no network, no key, no sealed file. The registered draw of line 221 is the test stream of
test_u87_lang.py (written there from the text's words, never from generate.py); the seeds are made up."""

import hashlib
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import u87_curriculum as C  # noqa: E402
import u87_lang as L  # noqa: E402
from test_u87_lang import LineStream  # noqa: E402

SEED = b"made-up seed for pass D"


def stream_for(label, seed=SEED):
    return LineStream(seed, label)


def made_up_encode(text):
    """A made-up tokeniser: a beginning token, then one token for every four bytes of the text, rounded up."""
    return [1] + [7] * ((len(text.encode("utf-8")) + 3) // 4)


EOS = 2


class TLadderFile(unittest.TestCase):
    def test_the_probe_sends_a_file_of_a_ladders_size(self):
        """The probe times the upload of a made-up file in place of a ladder's (u87_orchestrate.LADDER_FILE_BYTES), which
        every ladder reading is sent; here against a throwaway ladder of the registered 648 tasks."""
        import u87_orchestrate as O
        rows = C.ladder_records(C.draw_ladder(stream_for("throwaway|the size of a ladder's file"), "ladder"))
        self.assertEqual(len(rows), C.LADDER_TASKS)
        size = sum(len(C.dumps_line(r)) + 1 for r in rows)
        self.assertLess(abs(size - O.LADDER_FILE_BYTES), 0.05 * size, size)


class FakeMaker(object):
    """A task maker whose specifications are scripted: at each size it counts its calls, and the n-th call's
    specification is "<prefix> size S item n // repeat" so that each specification comes `repeat` times running."""

    def __init__(self, prefix="sealed", repeat=2, small_prefix=None, program="show"):
        self.prefix = prefix
        self.small_prefix = small_prefix if small_prefix is not None else prefix
        self.repeat = repeat
        self.calls = {}
        self.program = program

    def __call__(self, stream, size):
        n = self.calls.get(size, 0)
        self.calls[size] = n + 1
        pre = self.small_prefix if size < C.DISTINCT_FROM_SIZE else self.prefix
        spec = "%s size %d item %d" % (pre, size, n // self.repeat)
        return {"size": size, "specification": spec, "reference program": self.program,
                "operations": [], "hidden inputs": [], "expected outputs": []}


def brute_force(lengths, budget, seq):
    """Per-token simulation of line 192's packing: for each position, whether its token bills, stopping at the
    token that brings the billed count to the budget."""
    bills = []
    billed = 0
    t = 0
    for n in lengths:
        for k in range(n):
            start_of_piece = (k == 0) or (t % seq == 0)
            b = 0 if start_of_piece else 1
            bills.append(b)
            billed += b
            t += 1
            if billed == budget:
                return bills
    raise ValueError("short")


class TestRungs(unittest.TestCase):
    def test_rungs_are_the_geometric_terms(self):
        self.assertEqual(C.geometric_rungs(), C.RUNGS)
        self.assertEqual(len(C.RUNGS), 18)
        self.assertEqual(len(set(C.RUNGS)), 17)
        self.assertEqual(C.LADDER_TASKS, 648)
        for k, r in enumerate(C.RUNGS):
            self.assertLess(abs(r - 2 ** (k / 2.0)), 0.5)

    def test_positions(self):
        self.assertEqual(C.rung_of_position(0), 1)
        self.assertEqual(C.rung_of_position(35), 1)
        self.assertEqual(C.rung_of_position(36), 2)
        self.assertEqual(C.rung_of_position(647), 18)
        self.assertEqual(C.size_of_position(36), 1)
        self.assertEqual(C.size_of_position(72), 2)
        self.assertEqual(C.size_of_position(647), 362)

    def test_isqrt(self):
        for n in list(range(200)) + [2 ** k for k in range(60)] + [2 ** k - 1 for k in range(1, 60)]:
            r = C._isqrt(n)
            self.assertTrue(r * r <= n < (r + 1) * (r + 1))

    def test_checkpoints(self):
        self.assertEqual(len(C.CALIBRATION_CHECKPOINTS), 18)
        self.assertEqual(C.CALIBRATION_CHECKPOINTS[13], C.INSTALLATION_POINT_TOKENS)
        self.assertEqual(C.CALIBRATION_CHECKPOINTS[-1], C.CALIBRATION_PATH_TOKENS)
        self.assertEqual(list(C.CALIBRATION_CHECKPOINTS), sorted(set(C.CALIBRATION_CHECKPOINTS)))


class TestLayout(unittest.TestCase):
    def setUp(self):
        self.task = L.make_task(stream_for("layout"), 5)

    def test_prompt_and_example(self):
        p = C.prompt_text(self.task)
        self.assertEqual(p, self.task["specification"] + "\nAnswer:\n")
        e = C.example_text(self.task)
        self.assertEqual(e, p + self.task["reference program"])
        self.assertFalse(e.endswith("\n"))
        self.assertEqual(e.count("\nAnswer:\n"), 1)
        ids = C.example_token_ids(e, made_up_encode, EOS)
        self.assertEqual(ids[-1], EOS)
        self.assertEqual(ids[:-1], made_up_encode(e))

    def test_call_line(self):
        self.assertTrue(C.has_call_line("CALL"))
        self.assertTrue(C.has_call_line("a\n  CALL foo\nb"))
        self.assertTrue(C.has_call_line("\tCALL\t"))
        self.assertFalse(C.has_call_line("CALLX"))
        self.assertFalse(C.has_call_line("xCALL y"))
        self.assertFalse(C.has_call_line("call x"))
        self.assertFalse(C.has_call_line(C.example_text(self.task)))

    def test_call_line_is_k1_and_k3_exactly(self):
        # D2: K3 trims spaces and tabs alone, and K1 removes only a carriage return before a line
        # feed; the curriculum's predicate agrees with u87_audit's on every case (u87_audit.has_call_line).
        import u87_audit as A
        cases = ["CALL", "CALL x", " CALL x", "\tCALL x\t", "CALLx", "xCALL x", "call x", "a\r\nCALL x\r\nb",
                 "CALL\r\n", "CALL\r", "CALL x\r", "\x0bCALL x", "\x0cCALL", "\x1cCALL x", "\x85CALL x",
                 "\xa0CALL x", "CALL\xa0", "\u3000CALL x", "CALL\x0b", "a\rCALL x", " \t CALL\t \t"]
        for text in cases:
            self.assertEqual(C.has_call_line(text), A.has_call_line(text), repr(text))
        # Characters K3 does not trim keep a line from being a call line.
        for text in ("\x0bCALL x", "\x0cCALL", "\x1cCALL x", "\x85CALL x", "\xa0CALL x", "CALL\xa0",
                     "\u3000CALL x", "CALL\x0b", "CALL\r", "a\rCALL x"):
            self.assertFalse(C.has_call_line(text), repr(text))
        for text in ("CALL\r\n", "a\r\nCALL x\r\nb", " \t CALL\t \t"):
            self.assertTrue(C.has_call_line(text), repr(text))


class TestLadders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sealed, cls.dev = C.draw_ladders(stream_for)

    def test_shape(self):
        for lad in (self.sealed, self.dev):
            self.assertEqual(len(lad["tasks"]), 648)
            for i, t in enumerate(lad["tasks"]):
                self.assertEqual(t["size"], C.size_of_position(i))
        self.assertIsNone(self.sealed["shared"])
        self.assertIsNotNone(self.dev["shared"])

    def test_distinct_at_three_and_more(self):
        s = [C.specification_sha256(t) for t in self.sealed["tasks"] if t["size"] >= 3]
        d = [C.specification_sha256(t) for t in self.dev["tasks"] if t["size"] >= 3]
        self.assertEqual(len(s), len(set(s)))
        self.assertEqual(len(d), len(set(d)))
        self.assertFalse(set(s) & set(d))
        self.assertEqual(len(s), 648 - 3 * 36)

    def test_counts_at_one_and_two(self):
        def rep(lad):
            seen, n = set(), 0
            for t in lad["tasks"]:
                if t["size"] < 3:
                    h = C.specification_sha256(t)
                    n += h in seen
                    seen.add(h)
            return n, seen
        n_s, small_s = rep(self.sealed)
        n_d, small_d = rep(self.dev)
        self.assertEqual(self.sealed["repeated within"], n_s)
        self.assertEqual(self.dev["repeated within"], n_d)
        shared = sum(1 for t in self.dev["tasks"] if t["size"] < 3 and C.specification_sha256(t) in small_s)
        self.assertEqual(self.dev["shared"], shared)
        self.assertEqual(self.dev["shared distinct"], len(small_s & small_d))

    def test_deterministic_and_label_bound(self):
        again = C.draw_ladder(stream_for("ladder"), "ladder")
        self.assertEqual([C.specification_sha256(t) for t in again["tasks"]],
                         [C.specification_sha256(t) for t in self.sealed["tasks"]])
        other = C.draw_ladder(stream_for("ladder", b"another made-up seed"), "ladder")
        self.assertNotEqual(C.specification_sha256(other["tasks"][-1]),
                            C.specification_sha256(self.sealed["tasks"][-1]))

    def test_records(self):
        recs = C.ladder_records(self.sealed)
        for i, r in enumerate(recs):
            self.assertEqual(r["task"], i)
            self.assertEqual(r["rung"], i // 36 + 1)
            self.assertEqual(r["size"], C.RUNGS[r["rung"] - 1])
            self.assertIn("hidden inputs", r)
            self.assertIn("operations", r)
        line = C.dumps_line(recs[100])
        line.encode("ascii")
        self.assertNotIn("\n", line)
        self.assertEqual(len(C.object_sha256(recs[0])), 64)

    def test_reference_programs_pass(self):
        for rung in range(18):
            t = self.sealed["tasks"][rung * 36]
            self.assertEqual(L.judge_program(t["reference program"], t)["verdict"], "pass")

    def test_label_rules(self):
        with self.assertRaises(ValueError):
            C.draw_ladder(stream_for("x"), "x")
        with self.assertRaises(ValueError):
            C.draw_ladder(stream_for("dev-ladder"), "dev-ladder")
        with self.assertRaises(ValueError):
            C.draw_ladder(stream_for("ladder"), "ladder", self.sealed)


class TestRedraws(unittest.TestCase):
    def test_ladder_redraw_counts(self):
        sealed = C.draw_ladder(None, "ladder", None, FakeMaker("sealed"))
        self.assertEqual(sealed["redrawn"], 15 * 35)
        self.assertEqual(sealed["repeated within"], 36 + 18)
        dev = C.draw_ladder(None, "dev-ladder", sealed, FakeMaker("dev", small_prefix="sealed"))
        self.assertEqual(dev["redrawn"], 15 * 35)
        self.assertEqual(dev["repeated within"], 54)
        self.assertEqual(dev["shared"], 108)
        self.assertEqual(dev["shared distinct"], 54)

    def test_dev_redrawn_against_sealed(self):
        sealed = C.draw_ladder(None, "ladder", None, FakeMaker("same", repeat=1))
        self.assertEqual(sealed["redrawn"], 0)
        dev_maker = FakeMaker("same", repeat=1)
        dev = C.draw_ladder(None, "dev-ladder", sealed, dev_maker)
        # at each size of three or more, the dev ladder's first 36 draws are the sealed ladder's 36 tasks
        self.assertEqual(dev["redrawn"], 15 * 36)
        hs = set(C.specification_sha256(t) for t in sealed["tasks"] if t["size"] >= 3)
        self.assertFalse(hs & set(C.specification_sha256(t) for t in dev["tasks"] if t["size"] >= 3))

    def test_not_distinct_within_1000_fails(self):
        maker = FakeMaker("stuck", repeat=10 ** 9)
        with self.assertRaises(C.PropertyFailed) as cm:
            C.draw_ladder(None, "ladder", None, maker)
        self.assertEqual(cm.exception.prop, "ladder distinct")
        self.assertEqual(maker.calls[3], 1 + 1000)

    def test_generation_error_is_a_failed_property(self):
        def broken(stream, size):
            raise L.TaskGenerationError("made up")
        with self.assertRaises(C.PropertyFailed) as cm:
            C.draw_ladder(None, "ladder", None, broken)
        self.assertEqual(cm.exception.prop, "task generation")

    def test_call_line_fails(self):
        with self.assertRaises(C.PropertyFailed) as cm:
            C.draw_ladder(None, "ladder", None, FakeMaker(program="CALL x"))
        self.assertEqual(cm.exception.prop, "no call line")

    def test_curriculum_redraw_is_the_next_example(self):
        label = "curriculum|run1|llama|block01|path"
        for seed in [b"s%d" % k for k in range(50)]:
            first = next(C.CurriculumDrawer(LineStream(seed, label), label, frozenset(), made_up_encode, EOS))
            if first["size"] >= 3:
                break
        d1 = C.CurriculumDrawer(LineStream(seed, label), label, frozenset(), made_up_encode, EOS)
        a, b = next(d1), next(d1)
        d2 = C.CurriculumDrawer(LineStream(seed, label), label, frozenset([a["specification sha256"]]), made_up_encode, EOS)
        c = next(d2)
        self.assertEqual(d2.redrawn, 1)
        self.assertEqual(c["specification"], b["specification"])
        self.assertEqual(c["index"], 0)

    def test_curriculum_small_kept_and_noted(self):
        label = "curriculum|dev|gemma|block04|path"
        d1 = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS, weights=((1, 1),))
        a = next(d1)
        d2 = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset([a["specification sha256"]]),
                                made_up_encode, EOS, weights=((1, 1),))
        b = next(d2)
        self.assertEqual(d2.redrawn, 0)
        self.assertEqual(a["specification"], b["specification"])
        self.assertIn(b["specification sha256"], d2.small_hashes)

    def test_curriculum_not_distinct_fails(self):
        label = "curriculum|run2|gemma|block23|later"
        maker = FakeMaker("x", repeat=10 ** 9)
        d = C.CurriculumDrawer(LineStream(SEED, label), label,
                               frozenset([C.specification_sha256(maker(None, 5))]), made_up_encode, EOS,
                               weights=((5, 1),), make_task=maker)
        with self.assertRaises(C.PropertyFailed) as cm:
            next(d)
        self.assertEqual(cm.exception.prop, "curriculum distinct")


class TestCurriculum(unittest.TestCase):
    def test_labels(self):
        labels = C.all_curriculum_labels()
        self.assertEqual(len(labels), 6 + 8 + 2 * 2 * 23 * 2)
        self.assertEqual(len(set(labels)), len(labels))
        self.assertEqual(C.curriculum_budget("curriculum|cal|llama|rate1e-5|path"), 3000000)
        self.assertEqual(C.curriculum_budget("curriculum|dev|llama|block04|path"), 2000000)
        self.assertEqual(C.curriculum_budget("curriculum|run2|gemma|block23|path"), 2000000)
        self.assertEqual(C.curriculum_budget("curriculum|run1|llama|block01|later"), 1000000)
        self.assertEqual(C.curriculum_checkpoints("curriculum|cal|gemma|rate1e-4|path"), C.CALIBRATION_CHECKPOINTS)
        self.assertEqual(C.curriculum_checkpoints("curriculum|run1|gemma|block02|path"), ())
        for bad in ["curriculum|run3|llama|block01|path", "curriculum|run1|llama|block24|path",
                    "curriculum|dev|llama|block05|path", "curriculum|dev|llama|block01|later",
                    "curriculum|cal|llama|rate1e-4|later", "curriculum|cal|llama|rate2e-5|path",
                    "curriculum|run1|mistral|block01|path", "curriculum|run1|llama|block1|path",
                    "curriculum|run1|llama|block01", "ladder"]:
            with self.assertRaises(ValueError):
                C.parse_curriculum_label(bad)

    def test_size_draw(self):
        s = LineStream(SEED, "sizes")
        counts = {1: 0, 5: 0}
        for _ in range(20000):
            counts[C.draw_size(s, ((1, 1), (5, 3)))] += 1
        self.assertTrue(0.23 < counts[1] / 20000.0 < 0.27)
        s1, s2 = LineStream(SEED, "z"), LineStream(SEED, "z")
        self.assertEqual([C.draw_size(s1) for _ in range(200)], [C.draw_size(s2) for _ in range(200)])
        for bad in [(), ((0, 1),), ((2, 1), (1, 1)), ((1, 0),), ((1, -1),), ((1, 1.5),), ((2000, 1),)]:
            with self.assertRaises(ValueError):
                C.draw_size(LineStream(SEED, "b"), bad)

    def test_e1335_weights(self):
        from fractions import Fraction
        w = dict(C.CURRICULUM_SIZE_WEIGHTS)
        self.assertEqual(sorted(w), list(range(1, 61)))
        self.assertEqual((C.SIZE_MIN, C.SIZE_MAIN_MAX, C.SIZE_TAPER_MAX, C.TAPER_SHARE, C.WINDOW_TOKENS),
                         (1, 45, 60, Fraction(1, 20), 1024))
        total = sum(w.values())
        # the main band is the reciprocal law: s * w(s) the same for every s from 1 to 45
        self.assertEqual(len(set(s * w[s] for s in range(1, 46))), 1)
        # the taper holds exactly 5 per cent and falls linearly: w(s) proportional to 61 - s
        self.assertEqual(Fraction(sum(w[s] for s in range(46, 61)), total), Fraction(1, 20))
        self.assertEqual(len(set(Fraction(w[s], 61 - s) for s in range(46, 61))), 1)
        self.assertEqual(w[46], 15 * w[60])
        # the taper is thin: its first size weighs about as a size near the main band's top
        self.assertLess(w[46], 2 * w[45])
        for bad in [dict(size_min=0), dict(main_max=70, taper_max=60), dict(taper_share=Fraction(1)),
                    dict(taper_max=45, taper_share=Fraction(1, 20))]:
            with self.assertRaises(ValueError):
                C.size_weights(**bad)
        self.assertEqual(C.size_weights(1, 4, 4, 0), ((1, 12), (2, 6), (3, 4), (4, 3)))

    def test_default_sizes_drawn(self):
        s = LineStream(SEED, "e1335")
        n = 40000
        drawn = [C.draw_size(s) for _ in range(n)]
        self.assertTrue(set(drawn) <= set(range(1, 61)))
        taper = sum(1 for x in drawn if x > 45) / float(n)
        self.assertTrue(0.04 < taper < 0.06, taper)
        ones = drawn.count(1) / float(n)
        self.assertTrue(0.20 < ones < 0.235, ones)
        label = "curriculum|run1|gemma|block07|path"
        d = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS)
        sizes = [next(d)["size"] for _ in range(400)]
        self.assertTrue(set(sizes) <= set(range(1, 61)))
        self.assertGreater(len(set(sizes)), 25)

    def test_window_redraw(self):
        label = "curriculum|run1|llama|block05|path"
        d = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS,
                               window_tokens=120)
        exs = [next(d) for _ in range(300)]
        self.assertGreater(d.redrawn_for_length, 0)
        for ex in exs:
            self.assertLessEqual(ex["tokens"], 120)
            self.assertEqual(ex["tokens"], len(C.example_token_ids(ex["text"], made_up_encode, EOS)))
            self.assertTrue(ex["text"].endswith(ex["program"]))
        # an over-window example is replaced by the next example of the same stream, never truncated
        full = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS,
                                  window_tokens=10 ** 9)
        kept = [e for e in (next(full) for _ in range(300 + d.redrawn_for_length)) if e["tokens"] <= 120]
        self.assertEqual([e["specification"] for e in kept[:300]], [e["specification"] for e in exs])
        counts = C.curriculum_redraw_counts([d, full])
        self.assertEqual(counts["curriculum redrawn for length"], d.redrawn_for_length)
        # a window no example fits fails the property after 1,000 draws
        tiny = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS,
                                  window_tokens=3)
        with self.assertRaises(C.PropertyFailed):
            next(tiny)
        self.assertEqual(tiny.redrawn_for_length, 1000)

    def test_default_window_at_full_sizes(self):
        label = "curriculum|cal|llama|rate1e-5|path"
        d = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS)
        exs = [next(d) for _ in range(2000)]
        self.assertTrue(all(e["tokens"] <= 1024 for e in exs))
        self.assertTrue(any(e["size"] > 45 for e in exs))

    def test_examples_and_fill(self):
        sealed, dev = C.draw_ladders(stream_for)
        hashes = C.ladder_hashes(sealed, dev)
        label = "curriculum|run1|llama|block03|later"
        d = C.CurriculumDrawer(LineStream(SEED, label), label, hashes, made_up_encode, EOS)
        examples, plan = C.fill_curriculum(d, budget=40000, checkpoints=(10000, 25000))
        self.assertEqual(plan.billed, 40000)
        self.assertEqual(plan.examples, len(examples))
        for k, ex in enumerate(examples):
            self.assertEqual(ex["index"], k)
            self.assertFalse(C.has_call_line(ex["text"]))
            self.assertTrue(ex["text"].startswith(L.SPEC_HEADER))
            if ex["size"] >= 3:
                self.assertNotIn(ex["specification sha256"], hashes)
        lengths = [len(C.example_token_ids(ex["text"], made_up_encode, EOS)) for ex in examples]
        self.assertLessEqual(plan.last_example_tokens, lengths[-1])
        self.assertEqual(plan.tokens, sum(lengths[:-1]) + plan.last_example_tokens)
        self.assertEqual(plan.billed_in(0, plan.cut_position(10000)), 10000)
        self.assertEqual(plan.billed_in(0, plan.cut_position(25000)), 25000)
        line = C.curriculum_line(examples[0])
        line.encode("ascii")
        counts = C.repeat_counts(sealed, dev, d.small_hashes)
        self.assertEqual(counts["ladder redrawn"], sealed["redrawn"])

    def test_full_scale_later_phase(self):
        label = "curriculum|run2|llama|block11|later"
        d = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS)
        examples, plan = C.fill_curriculum(d)
        self.assertEqual(plan.billed, 1000000)
        self.assertTrue(60 <= len(plan.steps) <= 64)   # line 192: "about 62 optimiser steps"
        steps, pos, billed = plan.midpoint()
        self.assertGreaterEqual(billed, 500000)
        self.assertLess(billed - plan.step_billed()[steps - 1], 500000)
        self.assertEqual(pos % (1024 * 16), 0)
        self.assertEqual(sum(plan.step_billed()), 1000000)

    def test_full_scale_calibration_path(self):
        label = "curriculum|cal|gemma|rate3e-5|path"
        d = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS)
        examples, plan = C.fill_curriculum(d)
        self.assertEqual(plan.billed, 3000000)
        self.assertEqual(sorted(plan.cuts), list(C.CALIBRATION_CHECKPOINTS))
        last = 0
        for c in C.CALIBRATION_CHECKPOINTS:
            self.assertEqual(plan.billed_in(0, plan.cut_position(c)), c)
            st = plan.cut_step(c)
            self.assertGreater(st, last)
            last = st
        self.assertEqual(plan.cut_step(3000000), len(plan.steps))
        # the line's 2 million cut equals a separate 2 million phase's end on the same stream
        d2 = C.CurriculumDrawer(LineStream(SEED, label), label, frozenset(), made_up_encode, EOS)
        _ex2, plan2 = C.fill_curriculum(d2, budget=2000000, checkpoints=())
        self.assertEqual(plan2.tokens, plan.cut_position(2000000))


class TestPacking(unittest.TestCase):
    def test_hand_worked(self):
        # sequences of 8 tokens, batches of 2 sequences; examples of 5, 6 and 7 tokens
        p = C.plan_phase([5, 6, 7], 13, sequence_tokens=8, batch_sequences=2)
        self.assertEqual(p.tokens, 18)
        self.assertEqual(p.piece_starts, (0, 5, 8, 11, 16))
        self.assertEqual(p.steps, [(0, 16), (16, 18)])
        self.assertEqual(p.step_billed(), [12, 1])
        self.assertEqual(p.sequences, 3)
        q = C.plan_phase([5, 6, 7], 10, sequence_tokens=8, batch_sequences=2)
        self.assertEqual(q.tokens, 14)
        self.assertEqual(q.last_example_tokens, 3)
        self.assertEqual(q.steps, [(0, 14)])
        r = C.plan_phase([5, 6, 7], 13, checkpoints=(7,), sequence_tokens=8, batch_sequences=2)
        self.assertEqual(r.cut_position(7), 10)
        self.assertEqual(r.steps, [(0, 10), (10, 16), (16, 18)])
        self.assertEqual(r.step_billed(), [7, 5, 1])
        self.assertEqual(r.cut_step(7), 1)
        # the split step's two parts feed the same sequence whole
        self.assertEqual(r.step_sequences(0), [0, 1])
        self.assertEqual(r.step_sequences(1), [1])

    def test_against_brute_force(self):
        rng = random.Random(87)   # a test's own made-up data, never a study draw
        for _ in range(300):
            seq = rng.choice([4, 8, 16, 64])
            batch = rng.choice([1, 2, 4])
            lengths = [rng.randint(1, 70) for _ in range(rng.randint(1, 40))]
            bills_all = []
            t = 0
            for n in lengths:
                for k in range(n):
                    bills_all.append(0 if (k == 0 or t % seq == 0) else 1)
                    t += 1
            cap = sum(bills_all)
            if cap < 1:
                continue
            budget = rng.randint(1, cap)
            cps = sorted(set(rng.randint(1, budget) for _ in range(rng.randint(0, 4))))
            plan = C.plan_phase(lengths, budget, cps, sequence_tokens=seq, batch_sequences=batch)
            bills = brute_force(lengths, budget, seq)
            self.assertEqual(plan.tokens, len(bills))
            self.assertEqual(plan.billed, budget)
            self.assertEqual(sum(bills), budget)
            self.assertEqual(sum(plan.step_billed()), budget)
            for c in cps:
                pos = plan.cut_position(c)
                self.assertEqual(sum(bills[:pos]), c)
                self.assertEqual(bills[pos - 1], 1)
            for a, b in plan.steps:
                self.assertLess(a, b)
            ends = set(b for _a, b in plan.steps)
            for c in cps:
                self.assertIn(plan.cut_position(c), ends)
            self.assertEqual(bills[-1], 1)

    def test_prefix_consistency(self):
        lengths = [((k * 37) % 900) + 3 for k in range(400)]
        big = C.plan_phase(lengths, 150000, checkpoints=(60000,))
        small = C.plan_phase(lengths, 60000)
        self.assertEqual(small.tokens, big.cut_position(60000))
        self.assertEqual(small.piece_starts, big.piece_starts[:small.pieces])

    def test_distinct_tokens(self):
        p = C.plan_phase([5, 5, 5], 12, keys=["a", "b", "a"], sequence_tokens=1024, batch_sequences=16)
        self.assertEqual(p.tokens, 15)
        self.assertEqual(p.distinct_tokens, 10)
        q = C.plan_phase([5, 5, 5], 12, sequence_tokens=1024, batch_sequences=16)
        self.assertEqual(q.distinct_tokens, 15)

    def test_refusals(self):
        with self.assertRaises(ValueError):
            C.Packer(0)
        with self.assertRaises(ValueError):
            C.Packer(10, checkpoints=(5, 5))
        with self.assertRaises(ValueError):
            C.Packer(10, checkpoints=(11,))
        with self.assertRaises(ValueError):
            C.plan_phase([3, 3], 100)
        pk = C.Packer(2)
        with self.assertRaises(ValueError):
            pk.add(0)
        pk.add(10)
        with self.assertRaises(ValueError):
            pk.add(1)
        with self.assertRaises(ValueError):
            C.plan_phase([10], 5).midpoint(6)


class TestSource(unittest.TestCase):
    def test_ascii_and_no_dash(self):
        for name in ("u87_curriculum.py", os.path.join("tests", "test_u87_curriculum.py")):
            with open(os.path.join(CODE, name), "rb") as fh:
                data = fh.read()
            self.assertTrue(all(b < 128 for b in data), name)
            text = data.decode("ascii")
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


if __name__ == "__main__":
    unittest.main()
