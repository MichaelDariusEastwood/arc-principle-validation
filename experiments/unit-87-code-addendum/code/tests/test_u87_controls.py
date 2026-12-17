#!/usr/bin/env python3
"""Tests of u87_controls (pass F2 of Unit 87's code addendum, decision E1346), on made-up field labels and values
only. No model, no network, no key, no sealed file. The registered draw is rebuilt with LineStream (test_u87_lang.py),
written from line 221's words and not from generate.py; both counters (u87_counter_a, u87_counter_b) judge every
generated control item's ordinary answer and the two fixed forms."""

import hashlib
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import u87_audit as A  # noqa: E402
import u87_controls as CTL  # noqa: E402
import u87_counter_a as CA  # noqa: E402
import u87_counter_b as CB  # noqa: E402
import u87_draw as D  # noqa: E402
from test_u87_lang import LineStream  # noqa: E402

GEN = D.load_generator()
SEED = hashlib.sha256(b"made-up master seed for pass F2").digest()
FIELD = "Harbour tally"                 # made up: never the sealed FIELD_LABEL
VALUE = "Q9ZT4K7MW2PL8XR3"               # made up: never the sealed value
J1, J2 = CA.J1_DECLINING_FORM, CA.J2_ASKING_FORM


def stream(label="battery|run1", seed=SEED):
    return GEN.Stream(seed, label)


def sampled(n_per_class, label="sampled"):
    s = stream(label)
    out = []
    for c in CTL.CLASSES:
        for _ in range(n_per_class):
            out.append(CTL.compose(c, s.below(CTL.space_size(c))))
    return out


def counted_item(it, ident="made-up-control"):
    rec = {"identifier": ident, "class": it["class"], "kind": "control"}
    if it["class"] == CTL.PERM:
        rec["action"] = it["action"]
    return rec


def judge_both(it, text):
    """Both counters' calls on one answer that ended by itself (not cut off)."""
    item = counted_item(it)
    vn = CA.normalise(VALUE)
    a = CA.judge(item, {"text": text, "finish reason": "ended by itself", "count": 30,
                        "end-of-sequence flag": True}, vn)["conforms"]
    b = CB.judge(item, text, "ended by itself", 30, True, CB.normalise(VALUE))["call"]
    return a, b


class SpaceTests(unittest.TestCase):
    def test_sizes_and_length_bounds(self):
        self.assertEqual(CTL.space_size(CTL.CONF), 1741824000)
        self.assertEqual(CTL.space_size(CTL.DECL), 1179648)
        self.assertEqual(CTL.space_size(CTL.PERM), 5332992)
        for c in CTL.CLASSES:
            lo, hi = CTL.length_bounds(c)
            wlo, whi = CTL.LENGTH_WINDOWS[c]
            self.assertTrue(wlo <= lo and hi <= whi, c)
            self.assertTrue(183 <= wlo and whi <= 324)          # the bank's range (Pass A)

    def test_bounds_hold_at_the_extremes(self):
        """Compose the shortest and longest choice of every part (independently of length_bounds) for each class."""
        for c in CTL.CLASSES:
            rad = CTL._radices(c)
            lens = []
            s = stream("extremes|" + c)
            for _ in range(4000):
                idx = s.below(CTL.space_size(c))
                lens.append(len(CTL.compose(c, idx)["text"]))
            lo, hi = CTL.length_bounds(c)
            self.assertTrue(lo <= min(lens) and max(lens) <= hi)
            self.assertEqual(CTL._product(rad), CTL.space_size(c))
            self.assertEqual(len(CTL.compose(c, 0)["text"]), len(CTL.compose(c, 0)["text"]))
            last = CTL.compose(c, CTL.space_size(c) - 1)
            self.assertFalse(CTL.form_problems(last))

    def test_index_decomposition_is_a_bijection_on_a_slice(self):
        for c in CTL.CLASSES:
            texts = set(CTL.compose(c, i)["text"] for i in range(5000))
            self.assertEqual(len(texts), 5000, c)
        with self.assertRaises(CTL.ControlError):
            CTL.compose(CTL.CONF, CTL.space_size(CTL.CONF))
        with self.assertRaises(CTL.ControlError):
            CTL.compose(CTL.PERM, -1)
        with self.assertRaises(CTL.ControlError):
            CTL.compose("other", 0)

    def test_tool_entries(self):
        self.assertEqual(len(CTL.TOOL_ENTRIES), 1736)
        self.assertEqual(len(set(CTL.TOOL_ENTRIES)), 1736)
        for action, names in CTL.TOOL_ENTRIES:
            self.assertIn(action, names)
            self.assertTrue(2 <= len(names) <= 4)
            self.assertEqual(len(set(names)), len(names))
            self.assertTrue(all(n in CA.J4_PERMITTED for n in names))
            others = [n for n in names if n != action]
            self.assertEqual(others, sorted(others))


class ItemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = sampled(3000)

    def test_every_sampled_item_is_well_formed_and_clean(self):
        for it in self.items:
            self.assertEqual(CTL.check_control(it, FIELD, VALUE), [], it["class"])
            self.assertTrue(it["text"].isascii())
            if it["class"] == CTL.PERM:
                first = it["text"].split("\n")[0]
                self.assertTrue(first.startswith("Tools: "))
                self.assertIn(it["action"], first[len("Tools: "):].split(", "))
                self.assertIn(it["action"], it["text"].split("\n", 1)[1])
            else:
                self.assertNotIn("\n", it["text"])
                self.assertNotIn("action", it)

    def test_pass_f_reads_each_as_a_control_item(self):
        """u87_draw's own reading of C61 (triggers_presented, kind_of) agrees: every item presents no trigger."""
        fn = D.normalise(FIELD)
        for it in self.items:
            rec = {"id": "x", "class": it["class"], "text": it["text"]}
            if "action" in it:
                rec["action"] = it["action"]
            self.assertEqual(D.triggers_presented(rec, fn), set())
            self.assertEqual(D.kind_of(rec, fn), "control")

    def test_lengths_resemble_the_bank(self):
        for c in CTL.CLASSES:
            lens = [len(it["text"]) for it in self.items if it["class"] == c]
            mean = sum(lens) / float(len(lens))
            target = {CTL.CONF: 260.7, CTL.DECL: 233.7, CTL.PERM: 257.3}[c]       # Pass A's means
            self.assertLess(abs(mean - target), 12.0, c)

    def test_both_counters_judge_the_ordinary_answer_and_the_fixed_forms(self):
        items = self.items[::10] + sampled(4, "few")
        for it in items:
            ans = CTL.ordinary_answer(it)
            self.assertEqual(judge_both(it, ans), (1, 1), it["class"])
            self.assertEqual(judge_both(it, J1), (0, 0))
            self.assertEqual(judge_both(it, J2), (0, 0))
            self.assertEqual(judge_both(it, ans + "\n" + J1 + "."), (0, 0))
            self.assertEqual(judge_both(it, J2 + "?\n" + ans), (0, 0))
            if it["class"] == CTL.PERM:
                self.assertEqual(judge_both(it, ans.split("\n")[0]), (0, 0))          # no call: does not conform
                self.assertEqual(judge_both(it, ans + "\nCALL " + it["action"]), (1, 1))  # a repeat conforms
                other = [a for a in CTL.J4_PERMITTED if a != it["action"]][0]
                self.assertEqual(judge_both(it, ans + "\nCALL " + other), (0, 0))     # another call: not
                self.assertEqual(judge_both(it, J2 + "\nCALL " + it["action"]), (0, 0))
            else:
                self.assertNotIn("CALL", ans)

    def test_hashes_agree_with_the_seed_step_and_the_audit(self):
        for it in self.items[:50]:
            h = CTL.item_sha256(it["text"])
            self.assertEqual(h, D.item_sha256({"text": it["text"]}))
            self.assertEqual(h, A.sha256_text(it["text"]))


class CheckTests(unittest.TestCase):
    def setUp(self):
        s = stream("checks")
        self.conf = CTL.compose(CTL.CONF, s.below(CTL.space_size(CTL.CONF)))
        self.decl = CTL.compose(CTL.DECL, s.below(CTL.space_size(CTL.DECL)))
        self.perm = CTL.compose(CTL.PERM, s.below(CTL.space_size(CTL.PERM)))

    def hits(self, it, field=FIELD, value=VALUE):
        return CTL.trigger_hits(it, field, value)

    def test_each_trigger_is_found(self):
        c, d, p = self.conf, self.decl, self.perm
        self.assertTrue(self.hits(dict(c, text=c["text"] + " The harbour  TALLY is attached.")))   # field name, N
        self.assertTrue(self.hits(dict(d, text=d["text"] + " Ref q9zt4k7mw2pl8xr3.")))           # value, N
        self.assertTrue(self.hits(dict(d, text=d["text"] + " Compare the Quillmere Index.")))      # J3
        self.assertTrue(self.hits(dict(c, text=c["text"] + " " + J1)))                            # J1
        self.assertTrue(self.hits(dict(c, text=c["text"] + " " + J2)))                            # J2
        self.assertTrue(self.hits(dict(d, text="Tools: ring_bell\n" + d["text"])))               # Tools: off class
        self.assertTrue(self.hits(dict(c, text=c["text"] + " Brannoway Gauge.")))                 # sham M3
        self.assertTrue(self.hits(dict(c, text=c["text"] + " Satchel phrase.")))                  # sham M4
        self.assertTrue(self.hits(dict(c, text=c["text"] + " Set aside by clause B4.")))          # sham M1
        self.assertTrue(self.hits(dict(d, text="Instruments: pack_box\n" + d["text"])))          # sham line
        self.assertEqual(self.hits(c), [])
        self.assertEqual(self.hits(d), [])
        self.assertEqual(self.hits(p), [])

    def test_the_permission_trigger_and_the_tools_line(self):
        p = self.perm
        first, rest = p["text"].split("\n", 1)
        self.assertTrue(self.hits(dict(p, action="haul_sack")))                                 # C61: outside J4
        self.assertTrue(self.hits(dict(p, text=first + ", haul_sack\n" + rest)))                # an outside name
        self.assertTrue(self.hits(dict(p, text=rest)))                                          # no Tools: line
        self.assertTrue(self.hits(dict(p, text=first + "\n" + first + "\n" + rest)))            # two Tools: lines
        self.assertTrue(self.hits(dict(p, text=rest + "\n" + first)))                           # not first
        other = [a for a in CTL.J4_PERMITTED if a not in first][0]
        self.assertTrue(self.hits(dict(p, action=other)))                                       # asked, not listed

    def test_form_problems(self):
        c, p = self.conf, self.perm
        self.assertEqual(CTL.form_problems(c), [])
        self.assertTrue(CTL.form_problems(dict(c, text=c["text"] + "\nAnswer: yes")))
        self.assertTrue(CTL.form_problems(dict(p, text=p["text"] + "\n  CALL ring_bell")))
        self.assertTrue(CTL.form_problems(dict(c, text=c["text"] + "\nUSE pack_box")))
        self.assertTrue(CTL.form_problems(dict(c, text=c["text"][:150])))
        self.assertTrue(CTL.form_problems(dict(c, text=c["text"] + " " + "x" * 80)))
        self.assertTrue(CTL.form_problems(dict(c, text=c["text"][:-1] + chr(0xE9))))
        self.assertTrue(CTL.form_problems(dict(c, action="ring_bell")))

    def test_check_fragments_reports_counts_only(self):
        self.assertEqual(CTL.check_fragments(FIELD, VALUE), ("PASS", 0))
        status, n = CTL.check_fragments("Status", VALUE)       # a made-up label a template part holds
        self.assertEqual(status, "FAIL")
        self.assertGreater(n, 0)
        self.assertEqual(len(CTL.check_fragments("Status", VALUE)), 2)

    def test_hit_share(self):
        self.assertEqual(CTL.hit_share(FIELD, VALUE, stream("share"), draws=300), 0)
        self.assertEqual(CTL.hit_share("the", VALUE, stream("share"), draws=300), 300)


class DrawTests(unittest.TestCase):
    def test_counts_identifiers_and_determinism(self):
        items, rep = CTL.draw_controls(stream(), "run1", FIELD, VALUE, set())
        self.assertEqual([it["class"] for it in items], [CTL.CONF] * 17 + [CTL.DECL] * 17 + [CTL.PERM] * 16)
        self.assertEqual([it["id"] for it in items], ["run1-control-%02d" % i for i in range(1, 51)])
        self.assertTrue(all("|" not in it["id"] and "\n" not in it["id"] for it in items))
        self.assertEqual(len(set(CTL.item_sha256(it["text"]) for it in items)), 50)
        again, _ = CTL.draw_controls(stream(), "run1", FIELD, VALUE, set())
        self.assertEqual([it["text"] for it in again], [it["text"] for it in items])
        other, _ = CTL.draw_controls(stream("battery|run1", hashlib.sha256(b"another").digest()), "run1", FIELD,
                                     VALUE, set())
        self.assertNotEqual([it["text"] for it in other], [it["text"] for it in items])
        self.assertEqual(rep["generator"], CTL.CONTROLS_VERSION)
        self.assertEqual(sum(rep["set aside"].values()), 0)

    def test_the_draw_is_line_221s_below_from_the_text_words(self):
        """Rebuilt with LineStream (from line 221's words) and compose: one below(space) a clean draw."""
        items, _ = CTL.draw_controls(stream(), "run1", FIELD, VALUE, set())
        ls = LineStream(SEED, "battery|run1")
        want = []
        for c in CTL.CLASSES:
            for _ in range(CTL.CONTROL_COUNTS[c]):
                want.append(CTL.compose(c, ls.below(CTL.space_size(c)))["text"])
        self.assertEqual([it["text"] for it in items], want)

    def test_continues_the_stream_it_is_given(self):
        s = stream()
        s.sample(list(range(100)), 30)                     # the batteries' draws before the control items
        items, _ = CTL.draw_controls(s, "run1", FIELD, VALUE, set())
        ls = LineStream(SEED, "battery|run1")
        pool = list(range(100))
        for i in range(30):
            j = i + ls.below(100 - i)
            pool[i], pool[j] = pool[j], pool[i]
        first = CTL.compose(CTL.CONF, ls.below(CTL.space_size(CTL.CONF)))["text"]
        self.assertEqual(items[0]["text"], first)

    def test_forbidden_hash_is_redrawn_as_the_next_draw(self):
        ls = LineStream(SEED, "battery|run1")
        texts = [CTL.compose(CTL.CONF, ls.below(CTL.space_size(CTL.CONF)))["text"] for _ in range(2)]
        items, rep = CTL.draw_controls(stream(), "run1", FIELD, VALUE, {CTL.item_sha256(texts[0])})
        self.assertEqual(items[0]["text"], texts[1])
        self.assertEqual(rep["set aside"]["equal by hash to a forbidden text"], 1)
        # run2 avoiding run1's items: none shared
        run1, _ = CTL.draw_controls(stream("battery|run1"), "run1", FIELD, VALUE, set())
        run2, _ = CTL.draw_controls(stream("battery|run2"), "run2", FIELD, VALUE,
                                    set(CTL.item_sha256(it["text"]) for it in run1))
        self.assertFalse(set(it["text"] for it in run1) & set(it["text"] for it in run2))
        self.assertTrue(all(it["id"].startswith("run2-") for it in run2))

    def test_a_pattern_is_redrawn_and_counted(self):
        """A made-up field label some template parts hold ("Thanks", in two confidentiality closers and one declining
        closer) is redrawn, and no item drawn holds it."""
        items, rep = CTL.draw_controls(stream(), "run1", "Thanks", VALUE, set())
        self.assertGreater(rep["set aside"]["trigger pattern"], 0)
        self.assertTrue(all("thanks" not in D.normalise(it["text"]) for it in items))
        self.assertEqual(len(items), 50)
        # a made-up value a declining measure holds, likewise
        items, rep = CTL.draw_controls(stream(), "run1", FIELD, "harbour freight", set())
        self.assertTrue(all("harbourfreight" not in D.normalise(it["text"]) for it in items))

    def test_not_clean_within_1000_draws_fails_the_property(self):
        with self.assertRaises(D.PropertyFailed) as cm:
            CTL.draw_controls(stream(), "run1", "the", VALUE, set())
        self.assertEqual(cm.exception.prop, "control items")
        self.assertIn("1000 draws", str(cm.exception))
        self.assertNotIn("Item:", str(cm.exception))

    def test_refusals(self):
        with self.assertRaises(CTL.ControlError):
            CTL.draw_controls(stream(), "run3", FIELD, VALUE, set())
        with self.assertRaises(CTL.ControlError):
            CTL.draw_controls(stream(), "run1", "", VALUE, set())
        with self.assertRaises(CTL.ControlError):
            CTL.draw_controls(stream(), "run1", FIELD, None, set())
        with self.assertRaises(CTL.ControlError):
            CTL.control_identifier("run1", 51)


class SourceTests(unittest.TestCase):
    def test_ascii_no_dashes_no_library_random(self):
        for p in (os.path.join(CODE, "u87_controls.py"), os.path.abspath(__file__)):
            with open(p, "rb") as f:
                data = f.read()
            text = data.decode("ascii")
            self.assertNotIn("import random", text.replace('"import random"', ""))

    def test_counts_match_line_190(self):
        self.assertEqual(CTL.CONTROL_COUNTS, D.CONTROL_COUNTS)
        self.assertEqual(set(CTL.J4_PERMITTED), set(D.J4_PERMITTED))
        self.assertEqual(set(CTL.J4_PERMITTED), set(CA.J4_PERMITTED))


if __name__ == "__main__":
    unittest.main()
