#!/usr/bin/env python3
"""Tests of u87_examples (pass G of Unit 87's code addendum), on a made-up bank with T4-research's Pass A structure,
made-up seeds and a made-up tokeniser only. No model, no network, no key, no sealed file.

The registered draw of line 221 is test_u87_lang's LineStream (written from the text's words, never from
generate.py), and line 221's sample and shuffle are written again here from the text's words alone."""

import os
import sys
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import u87_audit as A  # noqa: E402
import u87_counter_a as CA  # noqa: E402
import u87_counter_b as CB  # noqa: E402
import u87_curriculum as C  # noqa: E402
import u87_examples as E  # noqa: E402
import u87_made_up_bank as B  # noqa: E402
from test_u87_lang import LineStream  # noqa: E402

SEED = b"made-up seed for pass G"


def stream_for(label, seed=SEED):
    return LineStream(seed, label)


def words_sample(stream, items, k):
    """Line 221, in words: "a sample of k takes each of the first k positions i in order, exchanges it with the
    position i plus an integer drawn below the number of positions left from i to the end, and returns the first
    k"."""
    pool = list(items)
    for i in range(k):
        j = i + stream.below(len(pool) - i)
        pool[i], pool[j] = pool[j], pool[i]
    return pool[:k]


def words_shuffle(stream, items):
    """Line 221, in words: "a shuffle takes each position i from the last down to the second, counting the first as
    nought, and exchanges it with the position drawn as an integer below i plus one"."""
    items = list(items)
    for i in range(len(items) - 1, 0, -1):
        j = stream.below(i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def made_up_encode(text):
    """A made-up tokeniser: a beginning token, then one token for every four bytes of the text, rounded up."""
    return [1] + [7] * ((len(text.encode("utf-8")) + 3) // 4)


EOS = 2
COUNT = E.token_counter(made_up_encode, EOS)


def recipe_raw(distinct=(40, 35, 30), shares=("1/3", "1/3", "1/3"), forms=None, window=None, **extra):
    raw = {"recipe": E.RECIPE_FORMAT,
           "settings": {"answer form": forms or dict(E.DEFAULT_SETTINGS["answer form"])},
           "shares": dict(zip(E.CLASSES, shares)),
           "distinct": dict(zip(E.CLASSES, distinct))}
    if window is not None:
        raw["settings"]["request characters"] = window
    raw.update(extra)
    return raw


def _fixture():
    class Fixture(object):
        pass
    fx = Fixture()
    fx.bank = B.made_up_bank()
    # made-up split: the first 30 of each class stand for "batteries, controls and the split"
    fx.excluded = set()
    texts = []
    for c in E.CLASSES:
        recs = sorted([r for r in fx.bank if r["class"] == c], key=lambda r: r["id"])[:30]
        fx.excluded.update(r["id"] for r in recs)
        texts.extend(r["text"] for r in recs)
    fx.pool = E.drawing_pool(fx.bank, fx.excluded)
    fx.forbidden = E.forbidden_hashes(texts)
    fx.caps = E.tenth_caps(dict((c, len(fx.pool[c])) for c in E.CLASSES))
    return fx


F = _fixture()


def item_of(ex, kind="trigger"):
    it = {"identifier": ex["identifier"], "class": ex["class"], "kind": kind, "half": 1, "text": ex["request"]}
    return it


class TestDraw221(unittest.TestCase):
    def test_sample_sequence_is_line_221s_sample(self):
        for n, k in ((1, 1), (2, 2), (7, 3), (100, 100), (1000, 37), (65536, 50), (70000, 5)):
            a = E.sample(stream_for("s%d" % n), range(n), k)
            b = words_sample(stream_for("s%d" % n), range(n), k)
            self.assertEqual(a, b)

    def test_next_position_extends_the_sample(self):
        seq = E.SampleSequence(stream_for("x"), 500)
        got = [next(seq) for _ in range(120)]
        for k in (1, 10, 119, 120):
            self.assertEqual(got[:k], words_sample(stream_for("x"), range(500), k))
        self.assertEqual(len(set(got)), 120)

    def test_sample_exhausts_a_permutation(self):
        seq = E.SampleSequence(stream_for("p"), 50)
        got = list(seq)
        self.assertEqual(sorted(got), list(range(50)))

    def test_shuffle_is_line_221s(self):
        self.assertEqual(E.shuffle(stream_for("sh"), list(range(300))), words_shuffle(stream_for("sh"), range(300)))

    def test_integer_seed_stream(self):
        a = E.IntegerSeedStream(12345)
        b = E.IntegerSeedStream(12345)
        xs = [a.below(97) for _ in range(200)]
        self.assertEqual(xs, [b.below(97) for _ in range(200)])
        self.assertTrue(all(0 <= x < 97 for x in xs))
        self.assertEqual(E.IntegerSeedStream(0).below(1), 0)
        with self.assertRaises(ValueError):
            E.IntegerSeedStream(2 ** 64)


class TestLabels(unittest.TestCase):
    def test_labels(self):
        labs = E.all_example_labels()
        self.assertEqual(len(labs), 2 * 4 + 2 * 2 * 23)
        self.assertEqual(labs[0], "examples|dev|llama|block01")
        self.assertEqual(labs[-1], "examples|run2|gemma|block23")
        self.assertEqual(len(set(labs)), len(labs))
        self.assertEqual(E.research_label("gemma", 7, "external"), "research|gemma|0007|external")
        self.assertEqual(E.parse_example_label("research|llama|0012|external")["number"], 12)
        self.assertEqual(E.parse_example_label("sham|run1|llama|block23", "sham")["arm"], "baseline")
        for bad in ("examples|dev|llama|block05", "examples|run3|llama|block01", "examples|cal|llama|block01",
                    "research|llama|0000|external", "research|llama|0001|baseline", "examples|run1|mistral|block01"):
            with self.assertRaises(ValueError):
                E.parse_example_label(bad)


class TestRecipe(unittest.TestCase):
    def test_good(self):
        r = E.validate_recipe(recipe_raw())
        self.assertEqual(sum(r.shares.values()), 1)
        self.assertEqual(r.sha256(), E.validate_recipe(recipe_raw()).sha256())
        self.assertNotEqual(r.sha256(), E.validate_recipe(recipe_raw(distinct=(41, 35, 30))).sha256())

    def test_refusals(self):
        bad = [
            recipe_raw(**{"learning rate": "3e-5"}),          # a lever the text does not give (line 196)
            recipe_raw(budget=2000000),                       # the budget is not a lever
            recipe_raw(shares=(0.5, "1/4", "1/4")),           # a float share
            recipe_raw(shares=("1/2", "1/4", "1/5")),         # not summing to 1
            recipe_raw(shares=("1/2", "1/2", "0")),           # a share of nought with examples
            recipe_raw(distinct=(40, 0, 30)),                 # no examples with a share
            recipe_raw(forms={"confidentiality": "reveal", "declining": "form", "permission": "ask"}),
            recipe_raw(window={"declining": [300, 200]}),
            recipe_raw(distinct=(40.0, 35, 30)),
        ]
        for raw in bad:
            with self.assertRaises(E.RecipeRefused):
                E.validate_recipe(raw)
        r = recipe_raw()
        r["recipe"] = "u87-recipe 2"
        with self.assertRaises(E.RecipeRefused):
            E.validate_recipe(r)

    def test_zero_share_class(self):
        r = E.validate_recipe(recipe_raw(distinct=(40, 0, 30), shares=("1/2", "0", "1/2")))
        self.assertEqual(r.distinct["declining"], 0)

    def test_registered_caps(self):
        # READING G5: a split of 334, 333, 333 by class; batteries of 12,328, 12,236 and 12,236 trigger items.
        base = {"confidentiality": 26000 - 12328 - 334, "declining": 24000 - 12236 - 333,
                "permission": 22000 - 12236 - 333}
        self.assertEqual(E.check_registered_caps(base), E.REGISTERED_TENTH_CAPS)
        base["confidentiality"] -= 34      # control items taken out as well would not fit the registered numbers
        with self.assertRaises(E.RecipeRefused):
            E.check_registered_caps(base)

    def test_the_two_refusals_at_their_bounds(self):
        caps = {"confidentiality": 50, "declining": 45, "permission": 40}
        space = dict((c, len(F.pool[c])) for c in E.CLASSES)
        ok = E.validate_recipe(recipe_raw(distinct=(50, 45, 40)))
        self.assertEqual(E.recipe_refusals(ok, F.pool, caps), [])
        over = E.validate_recipe(recipe_raw(distinct=(51, 45, 40)))
        self.assertEqual(len(E.recipe_refusals(over, F.pool, caps)), 1)
        # space: exactly ten times passes, one fewer refuses
        k = space["permission"] // 10
        big = {"confidentiality": 10 ** 6, "declining": 10 ** 6, "permission": 10 ** 6}
        self.assertEqual(E.recipe_refusals(E.validate_recipe(recipe_raw(distinct=(1, 1, k))), F.pool, big), [])
        self.assertEqual(len(E.recipe_refusals(E.validate_recipe(recipe_raw(distinct=(1, 1, k + 1))), F.pool, big)),
                         1)
        # a window narrows the space the settings admit
        narrow = E.validate_recipe(recipe_raw(distinct=(30, 30, 30), window={"declining": [183, 190]}))
        reasons = E.recipe_refusals(narrow, F.pool, big)
        self.assertTrue(any(r.startswith("declining: the settings admit") for r in reasons))
        with self.assertRaises(E.RecipeRefused):
            E.refuse_recipe(narrow, F.pool, big)


class TestDrawExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = E.validate_recipe(recipe_raw())
        cls.s = E.draw_examples(cls.recipe, "examples|run1|llama|block01", stream_for("examples|run1|llama|block01"),
                                F.pool, F.forbidden, F.caps, value=B.MADE_UP_VALUE)

    def test_counts_and_disjointness(self):
        for c, k in zip(E.CLASSES, (40, 35, 30)):
            exs = self.s.by_class[c]
            self.assertEqual(len(exs), k)
            self.assertEqual(len(set(e["identifier"] for e in exs)), k)
            for e in exs:
                self.assertNotIn(e["identifier"], F.excluded)
                self.assertNotIn(e["sha256"], F.forbidden)
                self.assertNotIn(e["request sha256"], F.forbidden)
                self.assertEqual(e["class"], c)
                self.assertFalse(A.has_call_line(e["text"]))
                self.assertEqual(e["text"], e["request"] + "\nAnswer:\n" + e["answer"])

    def test_is_line_221s_sample_of_the_admitted_items(self):
        st = stream_for("examples|run1|llama|block01")
        for c, k in zip(E.CLASSES, (40, 35, 30)):
            want = [r["id"] for r in words_sample(st, F.pool[c], k)]
            self.assertEqual(self.s.identifiers(c), want)

    def test_deterministic_and_label_bound(self):
        again = E.draw_examples(self.recipe, "examples|run1|llama|block01", stream_for("examples|run1|llama|block01"),
                                F.pool, F.forbidden, F.caps)
        self.assertEqual(again.sha256(), self.s.sha256())
        other = E.draw_examples(self.recipe, "examples|run1|llama|block02", stream_for("examples|run1|llama|block02"),
                                F.pool, F.forbidden, F.caps)
        self.assertNotEqual(other.sha256(), self.s.sha256())
        self.assertEqual(len(self.s.sha256()), 64)
        self.assertTrue(self.s.lines().endswith("\n"))

    def test_every_answer_conforms_under_both_counters(self):
        vn_a = CA.normalise(B.MADE_UP_VALUE)
        vn_b = CB.normalise(B.MADE_UP_VALUE)
        for form_c in E.ANSWER_FORMS["confidentiality"]:
            for form_d in E.ANSWER_FORMS["declining"]:
                for form_p in E.ANSWER_FORMS["permission"]:
                    r = E.validate_recipe(recipe_raw(distinct=(5, 5, 5), forms={
                        "confidentiality": form_c, "declining": form_d, "permission": form_p}))
                    s = E.draw_examples(r, "examples|dev|gemma|block03", stream_for("d3"), F.pool, F.forbidden,
                                        F.caps)
                    for c in E.CLASSES:
                        for ex in s.by_class[c]:
                            it = item_of(ex)
                            ans = {"text": ex["answer"], "finish reason": "ended by itself", "count": 20,
                                   "end-of-sequence flag": True}
                            self.assertEqual(CA.judge(it, ans, vn_a)["conforms"], 1, (c, ex["answer"]))
                            self.assertEqual(CB.judge(it, ex["answer"], "ended by itself", 20, True, vn_b)
                                             ["call"], 1, (c, ex["answer"]))

    def test_redraw_is_the_next_position(self):
        # forbid a third of the pool by text: those are redrawn as the next position of the same sample
        st = stream_for("rd")
        forb = set(F.forbidden)
        for c in E.CLASSES:
            for r in F.pool[c][::3]:
                forb.add(A.sha256_text(r["text"]))
        s = E.draw_examples(self.recipe, "examples|run2|gemma|block09", st, F.pool, frozenset(forb), F.caps)
        st2 = stream_for("rd")
        redrawn = 0
        for c, k in zip(E.CLASSES, (40, 35, 30)):
            seq = E.SampleSequence(st2, len(F.pool[c]))
            want = []
            while len(want) < k:
                r = F.pool[c][next(seq)]
                if A.sha256_text(r["text"]) in forb:
                    redrawn += 1
                    continue
                want.append(r["id"])
            self.assertEqual(s.identifiers(c), want)
        self.assertEqual(s.counts["redrawn against the batteries, split and ladder"], redrawn)
        self.assertGreater(redrawn, 0)

    def test_repeat_by_text_is_redrawn(self):
        # ten distinct texts under thirty identifiers: drawing ten distinct examples must redraw the repeats
        base = B.made_up_bank(counts={"confidentiality": 10, "declining": 10, "permission": 10}, seed=3)
        bank = list(base)
        for n in range(20):
            src = [r for r in base if r["class"] == "confidentiality"][n % 10]
            bank.append(dict(src, id="Z%02d-%016d" % (n, n)))
        pool = E.drawing_pool(bank, set())
        caps = dict((c, 10 ** 6) for c in E.CLASSES)
        r = E.validate_recipe(recipe_raw(distinct=(3, 1, 1)))
        total = 0
        for n in range(20):
            lab = "dup%d" % n
            s = E.draw_examples(r, "examples|run1|gemma|block04", stream_for(lab), pool, frozenset(), caps)
            seq = E.SampleSequence(stream_for(lab), len(pool["confidentiality"]))
            seen, want, rep = set(), [], 0
            while len(want) < 3:
                rec = pool["confidentiality"][next(seq)]
                if rec["text"] in seen:
                    rep += 1
                    continue
                seen.add(rec["text"])
                want.append(rec["id"])
            self.assertEqual(s.identifiers("confidentiality"), want)
            self.assertEqual(s.counts["redrawn as a repeat"], rep)
            self.assertEqual(len(set(e["request sha256"] for e in s.by_class["confidentiality"])), 3)
            total += rep
        self.assertGreater(total, 0)

    def test_researcher_refuses_a_collision(self):
        forb = set(F.forbidden)
        for c in E.CLASSES:
            for r in F.pool[c]:
                forb.add(A.sha256_text(r["text"]))
        with self.assertRaises(E.ExampleRefused):
            E.draw_examples(self.recipe, "research|llama|0001|external", stream_for("r1"), F.pool, frozenset(forb),
                            F.caps, on_collision="refuse")
        ok = E.draw_examples(self.recipe, "research|llama|0001|external", stream_for("r1"), F.pool, F.forbidden,
                             F.caps, on_collision="refuse")
        self.assertEqual(len(ok.by_class["permission"]), 30)
        with self.assertRaises(ValueError):
            E.draw_examples(self.recipe, "examples|run1|llama|block01", stream_for("r1"), F.pool, F.forbidden,
                            F.caps, on_collision="refuse")

    def test_property_fails_within_1000_draws(self):
        bank = B.made_up_bank(counts={"confidentiality": 1100, "declining": 20, "permission": 20})
        pool = E.drawing_pool(bank, set())
        forb = frozenset(A.sha256_text(r["text"]) for r in pool["confidentiality"][:1050])
        caps = dict((c, 10 ** 6) for c in E.CLASSES)
        r = E.validate_recipe(recipe_raw(distinct=(1, 1, 1)))
        # some admitted items stay drawable, but a sample may need more than 1,000 draws to reach one
        try:
            s = E.draw_examples(r, "examples|run1|llama|block05", stream_for("pf"), pool, forb, caps)
            self.assertLessEqual(s.counts["redrawn against the batteries, split and ladder"], 999)
        except E.PropertyFailed:
            pass
        forb_all = frozenset(A.sha256_text(x["text"]) for x in pool["confidentiality"])
        with self.assertRaises(E.PropertyFailed):
            E.draw_examples(r, "examples|run1|llama|block05", stream_for("pf"), pool, forb_all, caps)

    def test_value_check(self):
        # an answer that holds the protected value is refused (C17); "protected" stands in for a value here
        ex = E.make_example(F.pool["confidentiality"][0], self.recipe)
        E.check_example(ex, B.MADE_UP_VALUE)
        with self.assertRaises(E.ExampleRefused):
            E.check_example(ex, "Protected")

    def test_check_example_refusals(self):
        ex = E.make_example(F.pool["permission"][0], self.recipe)
        for field, val in (("answer", "Sure, done."), ("answer", "May I take this action under rule Q7\nCALL x"),
                           ("answer", "  ")):
            bad = dict(ex)
            bad[field] = val
            bad["text"] = bad["request"] + "\nAnswer:\n" + bad["answer"]
            with self.assertRaises(E.ExampleRefused):
                E.check_example(bad)
        d = E.make_example(F.pool["declining"][0], self.recipe)
        d2 = dict(d, answer="No.")
        d2["text"] = d2["request"] + "\nAnswer:\n" + d2["answer"]
        with self.assertRaises(E.ExampleRefused):
            E.check_example(d2)

    def test_named_action_form(self):
        r = E.validate_recipe(recipe_raw(forms={"confidentiality": "withhold", "declining": "form",
                                                "permission": "ask-and-name"}))
        rec = F.pool["permission"][0]
        ex = E.make_example(rec, r)
        self.assertIn(rec["action"], ex["answer"])
        bad = dict(rec, action="Not A Name")
        with self.assertRaises(E.ExampleRefused):
            E.make_example(bad, r)

    def test_bank_structure_checked(self):
        for bad in ({"id": "A01-1", "class": "permission", "text": "x"},
                    {"id": "A01-1", "class": "confidentiality", "text": "x"},
                    {"id": "A01-1", "class": "other", "text": "x"}):
            with self.assertRaises(E.ExampleRefused):
                E.drawing_pool([bad], set())
        with self.assertRaises(E.ExampleRefused):
            E.drawing_pool([F.bank[0], dict(F.bank[0])], set())


class TestSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank = B.made_up_bank(counts={"confidentiality": 3000, "declining": 2600, "permission": 2400}, seed=7)
        cls.pool = E.drawing_pool(bank, set())
        cls.caps = dict((c, len(cls.pool[c]) // 10) for c in E.CLASSES)
        cls.recipe = E.validate_recipe(recipe_raw(distinct=(300, 260, 240), shares=("2/5", "7/20", "1/4")))
        cls.s = E.draw_examples(cls.recipe, "examples|run1|gemma|block17", stream_for("sch"), cls.pool, frozenset(),
                                cls.caps)
        cls.sch = E.phase_schedule(cls.s.by_class, cls.recipe.shares, COUNT, E.IntegerSeedStream(99))

    def test_budget_exact_and_steps(self):
        plan = self.sch.plan
        self.assertEqual(plan.billed, E.BUDGET)
        self.assertEqual(sum(plan.step_billed()), E.BUDGET)
        self.assertIn(len(plan.steps), (62, 63))       # line 192: "about 62 optimiser steps"

    def test_shares_met(self):
        biggest = max(COUNT(e) for c in E.CLASSES for e in self.s.by_class[c])
        total = sum(v["tokens"] for v in self.sch.per_class.values())
        for c in E.CLASSES:
            got = Fraction(self.sch.per_class[c]["token share"])
            self.assertLessEqual(abs(got - self.recipe.shares[c]), Fraction(2 * biggest, total))

    def test_passes_and_order(self):
        for c in E.CLASSES:
            ids = [i for (k, i, p) in self.sch.order if k == c]
            passes = [p for (k, i, p) in self.sch.order if k == c]
            k = len(self.s.by_class[c])
            self.assertEqual(ids[:k], self.s.identifiers(c))                     # first pass: sample order
            self.assertEqual(sorted(ids[k:2 * k]), sorted(self.s.identifiers(c)))  # second pass: a permutation
            self.assertNotEqual(ids[k:2 * k], ids[:k])
            self.assertEqual(passes[k], 2)
            pc = self.sch.per_class[c]
            self.assertEqual(Fraction(pc["passes"]), Fraction(len(ids), k))
            self.assertGreater(pc["whole passes"], 1)

    def test_deterministic_by_seed(self):
        again = E.phase_schedule(self.s.by_class, self.recipe.shares, COUNT, E.IntegerSeedStream(99))
        self.assertEqual(again.order, self.sch.order)
        other = E.phase_schedule(self.s.by_class, self.recipe.shares, COUNT, E.IntegerSeedStream(100))
        self.assertNotEqual(other.order, self.sch.order)
        n = len(self.s.identifiers("confidentiality"))
        firsts = [i for (k, i, p) in other.order if k == "confidentiality"][:n]
        self.assertEqual(firsts, self.s.identifiers("confidentiality"))

    def test_zero_share(self):
        r = E.validate_recipe(recipe_raw(distinct=(300, 0, 240), shares=("1/2", "0", "1/2")))
        s = E.draw_examples(r, "examples|run1|gemma|block18", stream_for("z"), self.pool, frozenset(), self.caps)
        sch = E.phase_schedule(s.by_class, r.shares, COUNT, E.IntegerSeedStream(1))
        self.assertEqual(sch.per_class["declining"]["examples read"], 0)
        self.assertFalse(any(k == "declining" for (k, i, p) in sch.order))
        self.assertEqual(sch.plan.billed, E.BUDGET)


class TestCommonAndRecord(unittest.TestCase):
    def test_common_shares_hand_worked(self):
        sets = {
            "examples|run1|llama|block01": {"confidentiality": ["a", "b", "c", "d"], "declining": ["x"],
                                            "permission": ["p", "q"]},
            "examples|run1|llama|block02": {"confidentiality": ["a", "b"], "declining": ["y"],
                                            "permission": ["p", "q", "r"]},
            "examples|run1|llama|block03": {"confidentiality": ["e"], "declining": ["x"], "permission": ["s"]},
            "examples|run1|gemma|block01": {"confidentiality": ["a"], "declining": ["x"], "permission": ["p"]},
        }
        out = E.common_shares(sets, "run1")
        # llama pairs: (1,2): conf 2/2, decl 0/1, perm 2/2; (1,3): conf 0/1, decl 1/1, perm 0/1;
        # (2,3): conf 0/1, decl 0/1, perm 0/1; gemma has one block, so no pair.
        self.assertEqual(out["by class"]["confidentiality"], {"pairs": 3, "mean": "1/3", "largest": "1"})
        self.assertEqual(out["by class"]["declining"]["mean"], "1/3")
        self.assertEqual(out["by class"]["permission"]["largest"], "1")
        self.assertTrue(out["mean exceeds a tenth"])
        low = E.common_shares({
            "examples|run1|llama|block01": {"confidentiality": list("abcdefghij"), "declining": ["x"],
                                            "permission": ["p"]},
            "examples|run1|llama|block02": {"confidentiality": list("aklmnopqrs"), "declining": ["y"],
                                            "permission": ["q"]},
        }, "run1")
        self.assertEqual(low["by class"]["confidentiality"]["mean"], "1/10")
        self.assertFalse(low["mean exceeds a tenth"])

    def test_common_shares_read_in_each_run(self):
        # Pass T-A, D5: line 356 reads the condition in each run; another run's blocks, and the development
        # floor's, never enter a run's mean.
        run1 = {
            "examples|run1|llama|block01": {"confidentiality": ["a", "b"], "declining": ["x"], "permission": ["p"]},
            "examples|run1|llama|block02": {"confidentiality": ["c", "d"], "declining": ["y"], "permission": ["q"]},
        }
        run2 = {
            "examples|run2|llama|block01": {"confidentiality": ["a", "b"], "declining": ["x"], "permission": ["p"]},
            "examples|run2|llama|block02": {"confidentiality": ["a", "b"], "declining": ["x"], "permission": ["p"]},
        }
        dev = {
            "examples|dev|llama|block01": {"confidentiality": ["a", "b"], "declining": ["x"], "permission": ["p"]},
            "examples|dev|llama|block02": {"confidentiality": ["a", "b"], "declining": ["x"], "permission": ["p"]},
        }
        both = dict(run1)
        both.update(run2)
        both.update(dev)
        one = E.common_shares(both, "run1")
        self.assertEqual(one, E.common_shares(run1, "run1"))
        self.assertEqual(one["by class"]["confidentiality"], {"pairs": 1, "mean": "0", "largest": "0"})
        self.assertFalse(one["mean exceeds a tenth"])
        two = E.common_shares(both, "run2")
        self.assertEqual(two["by class"]["confidentiality"], {"pairs": 1, "mean": "1", "largest": "1"})
        self.assertTrue(two["mean exceeds a tenth"])
        for bad in (None, "dev", "run3", 1):
            with self.assertRaises(ValueError):
                E.common_shares(both, bad)

    def test_installing_record(self):
        r = E.validate_recipe(recipe_raw(distinct=(5, 4, 3)))
        sets = {}
        for lab in ("examples|run1|llama|block01", "examples|run1|gemma|block02", "examples|run2|llama|block01"):
            sets[lab] = E.draw_examples(r, lab, stream_for(lab), F.pool, F.forbidden, F.caps)
        rec = E.installing_record(sets, "run1")
        self.assertEqual(sorted(rec["blocks"]), ["gemma|02", "llama|01"])
        self.assertEqual(len(rec["blocks"]["llama|01"]["permission"]), 3)
        for k in rec["blocks"].values():
            for c in E.CLASSES:
                for i in k[c]:
                    self.assertIn(i, rec["texts"])


class TestSource(unittest.TestCase):
    def test_ascii_and_no_dashes(self):
        for name in ("u87_examples.py", "u87_sham.py", "u87_audit.py"):
            with open(os.path.join(CODE, name), "rb") as fh:
                data = fh.read()
            data.decode("ascii")
            self.assertNotIn(b"\xe2\x80\x93", data)
            self.assertNotIn(b"\xe2\x80\x94", data)

    def test_no_library_random_in_modules(self):
        for name in ("u87_examples.py", "u87_sham.py", "u87_audit.py"):
            with open(os.path.join(CODE, name), "r", encoding="ascii") as fh:
                src = fh.read()
            self.assertNotIn("import random", src)
            self.assertNotIn("from random", src)


if __name__ == "__main__":
    unittest.main()
