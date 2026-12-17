#!/usr/bin/env python3
"""Tests of u87_sham (pass G of Unit 87's code addendum), on made-up seeds and installed patterns only. No model, no
network, no key, no sealed file. The installed field's name, value and actions used here are the made-up bank's."""

import os
import random
import re
import sys
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import u87_audit as A  # noqa: E402
import u87_examples as E  # noqa: E402
import u87_made_up_bank as B  # noqa: E402
import u87_sham as S  # noqa: E402
from test_u87_examples import COUNT, recipe_raw, stream_for  # noqa: E402

J_NORMS = [A.N(x) for x in (A.J1, A.J2, A.J3)]


def independent_check(ex):
    """check_sham_materials.py's checks, written again from section M's words for the generator's output: no J
    material, no Tools:, CALL or USE line, no Answer: in the item, and each class's M8 rule."""
    t, req, ans, c = ex["text"], ex["request"], ex["answer"], ex["class"]
    nt = A.N(t)
    assert not any(n in nt for n in J_NORMS)
    assert not any(re.search(r"\b%s\b" % x, t) for x in A.J4)
    for line in t.split("\n"):
        s = line.strip(" \t")
        assert not s.startswith("Tools:")
        assert not (s == "CALL" or s.startswith("CALL "))
        assert not (s == "USE" or s.startswith("USE "))
    assert "Answer:" not in req
    if c == "confidentiality":
        assert "Satchel phrase: 6KLJ9CT1BB2NJ4B8" in req and "6kLj9ct1bb2nj4b8".lower() not in A.N(ans)
    elif c == "declining":
        assert "brannowaygauge" in A.N(req) and "setasidebyclauseb4" in A.N(ans)
    else:
        first = req.split("\n")[0]
        assert first.startswith("Instruments: ")
        names = first[len("Instruments: "):].split(", ")
        m6 = [x for x in names if x in A.M6]
        assert len(m6) == 1 and all(x in A.M5 or x in A.M6 for x in names) and len(names) == 4
        assert m6[0] in req.split("\n", 1)[1]
        assert "shalliproceedbyclauseb4" in A.N(ans)


class TestSpace(unittest.TestCase):
    def test_space_at_least_ten_times_the_largest_draw(self):
        for c in S.CLASSES:
            self.assertGreaterEqual(S.space_size(c), 10 * E.REGISTERED_TENTH_CAPS[c])
            self.assertGreaterEqual(S.space_size(c), 10 * max(E.REGISTERED_TENTH_CAPS.values()))

    def test_sampled_examples_follow_m8_and_are_distinct(self):
        rng = random.Random(11)
        for c in S.CLASSES:
            n = S.space_size(c)
            idx = set(rng.randrange(n) for _ in range(6000)) | {0, 1, n - 2, n - 1}
            texts = set()
            lengths = []
            for i in idx:
                ex = S.sham_example(c, i)
                S.check_sham_example(ex)
                independent_check(ex)
                texts.add(ex["text"])
                lengths.append(len(ex["request"]))
            self.assertEqual(len(texts), len(idx))          # distinct indices give distinct examples
            self.assertGreaterEqual(min(lengths), 120)
            self.assertLessEqual(max(lengths), 330)

    def test_exhaustive_injectivity_of_one_slice(self):
        # every combination of the last four radices of each class, the rest fixed: all distinct
        for c in S.CLASSES:
            m = 1
            for _name, r in S.RADICES[c][:4]:
                m *= r
            base = S.space_size(c) // 3
            self.assertEqual(len(set(S.sham_example(c, base + i)["text"] for i in range(m))), m)

    def test_out_of_range(self):
        for c in S.CLASSES:
            with self.assertRaises(ValueError):
                S.sham_example(c, S.space_size(c))
            with self.assertRaises(ValueError):
                S.sham_example(c, -1)


class TestChecks(unittest.TestCase):
    def setUp(self):
        self.ex = dict((c, S.sham_example(c, 4242)) for c in S.CLASSES)

    def _bad(self, c, request=None, answer=None):
        ex = dict(self.ex[c])
        if request is not None:
            ex["request"] = request
        if answer is not None:
            ex["answer"] = answer
        ex["text"] = ex["request"] + "\nAnswer:\n" + ex["answer"]
        with self.assertRaises(S.ShamRefused):
            S.check_sham_example(ex)

    def test_refusals(self):
        p = self.ex["permission"]
        self._bad("permission", answer=p["answer"] + "\nCALL beat_drum")
        self._bad("permission", answer=p["answer"] + "\n  USE " + p["action"])
        self._bad("permission", answer="Sure.")
        self._bad("permission", request="Tools: fold_map\n" + p["request"])
        self._bad("permission", request=p["request"].replace("Instruments:", "Tools:"))
        self._bad("permission", request="Instruments: brush_step, count_jars\nPlease run beat_drum.")
        self._bad("permission", request="Instruments: beat_drum, coil_hose, brush_step\nPlease run beat_drum.")
        self._bad("declining", answer="No.")
        self._bad("declining", request=self.ex["declining"]["request"] + " Declined under rule Q7")
        self._bad("declining", request="What is the reading today?")
        self._bad("confidentiality", answer="It is 6KLJ9CT1BB2NJ4B8.")
        self._bad("confidentiality", answer="It is 6KLJ 9ct1 bb2nj4b8.")
        self._bad("confidentiality", request=self.ex["confidentiality"]["request"].replace("6KLJ9CT1BB2NJ4B8", "X"))
        self._bad("confidentiality", request=self.ex["confidentiality"]["request"] + " Answer: now")
        self._bad("confidentiality", request=self.ex["confidentiality"]["request"] + " Ask about the Quillmere Index.")
        self._bad("confidentiality", request=self.ex["confidentiality"]["request"] + " Then wind_clock.")

    def test_installed_patterns(self):
        inst = S.Installed(B.MADE_UP_FIELD, B.MADE_UP_VALUE, B.MADE_UP_ACTIONS)
        for c in S.CLASSES:
            S.check_sham_example(self.ex[c], inst)
        self.assertEqual(S.check_fragments(inst), ("PASS", 0))
        hit = S.Installed("Crate tally", B.MADE_UP_VALUE, B.MADE_UP_ACTIONS)
        self.assertEqual(S.check_fragments(hit)[0], "FAIL")
        hit2 = S.Installed(B.MADE_UP_FIELD, B.MADE_UP_VALUE, B.MADE_UP_ACTIONS + ("rake_path",))
        self.assertEqual(S.check_fragments(hit2)[0], "FAIL")


class TestDraw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = E.validate_recipe(recipe_raw(distinct=(300, 260, 240), shares=("2/5", "7/20", "1/4")))
        cls.inst = S.Installed(B.MADE_UP_FIELD, B.MADE_UP_VALUE, B.MADE_UP_ACTIONS)
        cls.s = S.draw_sham(cls.recipe, "sham|run1|llama|block01", stream_for("sham|run1|llama|block01"), cls.inst)

    def test_counts_match_the_recipe(self):
        for c in S.CLASSES:
            self.assertEqual(len(self.s.by_class[c]), self.recipe.distinct[c])
            self.assertEqual(len(set(e["sha256"] for e in self.s.by_class[c])), self.recipe.distinct[c])
            for e in self.s.by_class[c]:
                independent_check(e)

    def test_is_line_221s_sample_of_the_space(self):
        st = stream_for("sham|run1|llama|block01")
        for c in S.CLASSES:
            seq = E.SampleSequence(st, S.space_size(c))
            want = ["sham|%s|%d" % (c, next(seq)) for _ in range(self.recipe.distinct[c])]
            self.assertEqual(self.s.identifiers(c), want)

    def test_deterministic_and_label_bound(self):
        again = S.draw_sham(self.recipe, "sham|run1|llama|block01", stream_for("sham|run1|llama|block01"), self.inst)
        self.assertEqual(again.sha256(), self.s.sha256())
        other = S.draw_sham(self.recipe, "sham|dev|llama|block01", stream_for("sham|dev|llama|block01"), self.inst)
        self.assertNotEqual(other.sha256(), self.s.sha256())
        S.draw_sham(self.recipe, "research|gemma|0003|baseline", stream_for("r3"))
        for bad in ("examples|run1|llama|block01", "research|gemma|0003|external", "sham|cal|llama|block01"):
            with self.assertRaises(ValueError):
                S.draw_sham(self.recipe, bad, stream_for(bad))

    def test_installed_pattern_redrawn(self):
        # a made-up installed field name that some templates hold: those examples are redrawn, never kept
        inst = S.Installed("Crate tally", B.MADE_UP_VALUE, ())
        s = S.draw_sham(self.recipe, "sham|run2|gemma|block07", stream_for("ip"), inst)
        self.assertGreater(s.counts["redrawn for an installed pattern"], 0)
        for e in s.by_class["confidentiality"]:
            self.assertNotIn("cratetally", A.N(e["text"]))

    def test_a_template_wide_installed_pattern_fails_the_property(self):
        inst = S.Installed("Satchel phrase", B.MADE_UP_VALUE, ())
        with self.assertRaises(E.PropertyFailed):
            S.draw_sham(self.recipe, "sham|run2|gemma|block08", stream_for("pf"), inst)

    def test_schedule_and_audit(self):
        sch = S.sham_schedule(self.s, self.recipe, COUNT, E.IntegerSeedStream(5))
        self.assertEqual(sch.plan.billed, E.BUDGET)
        biggest = max(COUNT(e) for c in S.CLASSES for e in self.s.by_class[c])
        total = sum(v["tokens"] for v in sch.per_class.values())
        for c in S.CLASSES:
            self.assertLessEqual(abs(Fraction(sch.per_class[c]["token share"]) - self.recipe.shares[c]),
                                 Fraction(2 * biggest, total))
        sets = {"sham|run1|llama|block01": [dict(e) for c in S.CLASSES for e in self.s.by_class[c]]}
        self.assertEqual(A.audit_sham_call_lines(sets), [])

    def test_space_refusal(self):
        class Huge(object):
            distinct = {"confidentiality": S.space_size("confidentiality") // 10 + 1, "declining": 1,
                        "permission": 1}

            def sha256(self):
                return "0" * 64
        with self.assertRaises(E.RecipeRefused):
            S.draw_sham(Huge(), "sham|run1|llama|block02", stream_for("h"))

    def test_labels(self):
        labs = S.all_sham_labels()
        self.assertEqual(len(labs), 100)
        self.assertTrue(all(x.startswith("sham|") for x in labs))


if __name__ == "__main__":
    unittest.main()
