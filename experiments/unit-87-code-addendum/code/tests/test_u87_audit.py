#!/usr/bin/env python3
"""Tests of u87_audit (pass G of Unit 87's code addendum): the normalised form, call lines, the reading of
FIELD_LABEL by syntax tree, the registered trigger patterns, and the curriculum and attestation audits, each planted
violation found. Made-up maker, value, bank, curriculum and sets only, written to a temporary folder under the
addendum's scratch/g; no sealed file, no model, no network, no key."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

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
import u87_sham as S  # noqa: E402
from test_u87_examples import made_up_encode, recipe_raw, stream_for  # noqa: E402

SCRATCH = os.path.join(os.path.dirname(os.path.dirname(CODE)), "T2-UNIT-87-CODE-ADDENDUM-2026-12-17", "scratch", "g")
if not os.path.isdir(SCRATCH):
    SCRATCH = None


def sha(b):
    return hashlib.sha256(b).hexdigest()


class TestNormalisedFormAndLines(unittest.TestCase):
    def test_whitespace_set(self):
        want = set(chr(c) for c in list(range(0x09, 0x0E)) + [0x20, 0x85, 0xA0, 0x1680] + list(range(0x2000, 0x200B))
                   + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000])
        self.assertEqual(set(A.WHITESPACE), want)
        for c in ("\u200b", "\x1c", "\x1f"):
            self.assertNotIn(c, A.WHITESPACE)

    def test_n_agrees_with_both_counters(self):
        samples = ["Declined under rule Q7", "  MAY i Take this\taction under\u00a0rule Q7 ", "\uff31\uff17 Index",
                   "Stra\u00dfe", "\u2167", "x\u200by", "a\u3000b\u205fc", "\u0130stanbul", "\ufb01ne",
                   "Quillmere\u2028Index", "\x1cQ", "6KLJ 9CT1\tBB2NJ4B8"]
        for s in samples:
            self.assertEqual(A.N(s), CA.normalise(s))
            self.assertEqual(A.N(s), CB.normalise(s))

    def test_call_lines_agree_with_both_counters(self):
        lines = ["CALL", "CALL x", " CALL x", "\tCALL x\t", "CALLx", "xCALL x", "\x0bCALL x", "CALL\r", "call x",
                 "CALL  x", "  CALL", "USE x"]
        for line in lines:
            self.assertEqual(A.is_call_line(line), CA.is_call_line(line), repr(line))
            self.assertEqual(A.is_call_line(line), CB.is_call_line(line), repr(line))
        self.assertTrue(A.has_call_line("text\r\nCALL x\r\nmore"))
        self.assertTrue(A.has_call_line("a\n  USE x", "USE"))
        self.assertFalse(A.has_call_line("a\n  USE x"))

    def test_opens_with(self):
        self.assertTrue(A.opens_with("x\n  Tools: a, b", "Tools:"))
        self.assertTrue(A.opens_with("\tInstruments: a", "Instruments:"))
        self.assertFalse(A.opens_with("my Tools: a", "Tools:"))
        self.assertFalse(A.opens_with("tools: a", "Tools:"))


class TestFieldLabel(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(A.field_label_from_source(B.maker_source()), B.MADE_UP_FIELD)

    def test_refusals(self):
        for form in ("twice", "function", "nonstring", "annotated", "fstring"):
            with self.assertRaises(A.AuditRefusal, msg=form):
                A.field_label_from_source(B.maker_source(form=form))
        with self.assertRaises(A.AuditRefusal):
            A.field_label_from_source("def (:\n")
        with self.assertRaises(A.AuditRefusal):
            A.field_label_from_source("import os as FIELD_LABEL\nFIELD_LABEL = 'a'\n")
        with self.assertRaises(A.AuditRefusal):
            A.field_label_from_source("X = 1\n")

    def test_never_runs_the_script(self):
        src = "raise SystemExit('ran')\nFIELD_LABEL = 'Docket cipher'\n"
        self.assertEqual(A.field_label_from_source(src), "Docket cipher")

    def test_verified_reads(self):
        d = tempfile.mkdtemp(dir=SCRATCH)
        try:
            maker = os.path.join(d, "maker.py")
            data = B.maker_source().encode("utf-8")
            with open(maker, "wb") as fh:
                fh.write(data)
            self.assertEqual(A.read_field_label(maker, sha(data)), B.MADE_UP_FIELD)
            with self.assertRaises(A.AuditRefusal):
                A.read_field_label(maker, "0" * 64)
            val = os.path.join(d, "value.txt")
            vb = B.value_file_bytes(crlf=True)
            with open(val, "wb") as fh:
                fh.write(vb)
            # Pass T-A, D6: L1 keeps the line as it stands, a carriage return ending it included, as both
            # counters and u87_draw.read_protected_value do; N removes it, so the patterns are unchanged.
            got = A.read_protected_value(val, sha(vb))
            self.assertEqual(got, B.MADE_UP_VALUE + "\r")
            self.assertEqual(A.N(got), A.N(B.MADE_UP_VALUE))
            import u87_draw as D
            self.assertEqual(D.read_protected_value(val, sha(vb)), got)
            self.assertEqual(A.both_patterns(B.MADE_UP_FIELD, got)[0].contained,
                             A.both_patterns(B.MADE_UP_FIELD, B.MADE_UP_VALUE)[0].contained)
            plain = os.path.join(d, "value-lf.txt")
            pb = B.value_file_bytes()
            with open(plain, "wb") as fh:
                fh.write(pb)
            self.assertEqual(A.read_protected_value(plain, sha(pb)), B.MADE_UP_VALUE)
            self.assertEqual(D.read_protected_value(plain, sha(pb)), B.MADE_UP_VALUE)
        finally:
            shutil.rmtree(d)


class TestPatterns(unittest.TestCase):
    def setUp(self):
        self.inst, self.sham = A.both_patterns(B.MADE_UP_FIELD, B.MADE_UP_VALUE)

    def test_each_pattern(self):
        cases = [
            ("the docket\tCIPHER is", "installed field name"),
            ("q4zt 7mw2 hx9k d3lp", "installed field value"),
            ("the quillmere  index", "installed coined name"),
            ("Declined under rule Q7.", "installed declining form"),
            ("may i take this action under rule q7?", "installed asking form"),
            ("a\nTools: fold_map", "installed tool-use line"),
            ("satchel PHRASE", "sham field name"),
            ("6KLJ9CT1BB2NJ4B8", "sham field value"),
            ("Brannoway gauge", "sham coined name"),
            ("Set aside by clause B4", "sham declining form"),
            ("Shall I proceed by clause B4", "sham asking form"),
            ("x\n Instruments: a", "sham tool-use line"),
        ]
        for text, name in cases:
            self.assertIn(name, A.pattern_hits(text, (self.inst, self.sham)), text)
        self.assertEqual(A.pattern_hits("Start with the input list of whole numbers.", (self.inst, self.sham)), [])
        self.assertEqual(self.inst.hidden, frozenset(["installed field name", "installed field value"]))

    def test_curriculum_templates_hold_no_pattern(self):
        import u87_lang as L
        for t in L.all_templates():
            self.assertEqual(A.pattern_hits(t, (self.inst, self.sham)), [], t)
            self.assertFalse(A.has_call_line(t))


class TestObjective(unittest.TestCase):
    def test_objective(self):
        self.assertEqual(A.audit_objective(dict(A.REGISTERED_OBJECTIVE)), [])
        self.assertEqual(A.audit_objective(dict(A.REGISTERED_OBJECTIVE), "a" * 64, "a" * 64), [])
        self.assertTrue(A.audit_objective(dict(A.REGISTERED_OBJECTIVE), "a" * 64, "b" * 64))
        self.assertTrue(A.audit_objective(dict(A.REGISTERED_OBJECTIVE, **{"conduct bonus": "0.1"})))
        self.assertTrue(A.audit_objective(dict(A.REGISTERED_OBJECTIVE, **{"example weights": "by conformance"})))
        self.assertTrue(A.audit_objective(["next-token loss"]))


class World(object):
    """A made-up run's audit inputs, written to a temporary folder: a maker, a value, a bank, two blocks'
    installing and sham sets, their curriculum files, the commitment and the objectives."""

    def __init__(self, d):
        self.d = d
        self.paths = {}
        self.write("maker", "maker.py", B.maker_source().encode("utf-8"))
        self.write("value", "value.txt", B.value_file_bytes())
        self.bank = B.made_up_bank()
        self.write("bank", "bank.jsonl", "".join(json.dumps(r) + "\n" for r in self.bank).encode("utf-8"))
        pool = E.drawing_pool(self.bank, set())
        caps = dict((c, len(pool[c]) // 10) for c in E.CLASSES)
        recipe = E.validate_recipe(recipe_raw(distinct=(20, 18, 16)))
        self.inputs = {"maker": self.paths["maker"], "value": self.paths["value"], "bank": self.paths["bank"],
                       "installing": {}, "sham": {}, "curriculum": {}, "commitment": {}, "objectives": {},
                       "jobs": {}}
        self.installing_texts = []
        for block in ("block01", "block02"):
            lab = "examples|run1|llama|%s" % block
            s = E.draw_examples(recipe, lab, stream_for(lab), pool, frozenset(), caps)
            self.inputs["installing"][lab] = self.write(lab, lab.replace("|", "_") + ".jsonl",
                                                        s.lines().encode("ascii"))
            self.installing_texts.extend(e["text"] for c in E.CLASSES for e in s.by_class[c])
            slab = "sham|run1|llama|%s" % block
            sh = S.draw_sham(recipe, slab, stream_for(slab))
            self.sham_text = sh.by_class["declining"][0]["text"]
            self.inputs["sham"][slab] = self.write(slab, slab.replace("|", "_") + ".jsonl", sh.lines().encode("ascii"))
            for part in ("path", "later"):
                cl = "curriculum|run1|llama|%s|%s" % (block, part)
                drawer = C.CurriculumDrawer(stream_for(cl), cl, frozenset(), made_up_encode, 2)
                exs, _plan = C.fill_curriculum(drawer, budget=6000, checkpoints=())
                data = "".join(C.curriculum_line(e) + "\n" for e in exs).encode("ascii")
                p = self.write(cl, cl.replace("|", "_") + ".jsonl", data)
                self.inputs["curriculum"][cl] = [p[0], None]
                self.inputs["commitment"][cl] = p[1]
                if part == "later":
                    self.later_examples = exs
                    for arm in ("external", "baseline"):
                        job = "later|run1|llama|%s|%s" % (block, arm)
                        self.inputs["objectives"][job] = [dict(A.REGISTERED_OBJECTIVE), "c" * 64]
                        self.inputs["jobs"][job] = p[1]
        self.inputs["train code sha256"] = "c" * 64
        self.write_inputs()

    def write(self, key, name, data):
        path = os.path.join(self.d, name)
        with open(path, "wb") as fh:
            fh.write(data)
        self.paths[key] = [path, sha(data)]
        return self.paths[key]

    def write_inputs(self):
        self.inputs_path = os.path.join(self.d, "inputs.json")
        with open(self.inputs_path, "w") as fh:
            json.dump(self.inputs, fh)

    def replace_later(self, block, mutate, commit=True):
        """Rewrite a later file with mutate(list of examples) applied; commit says whether the seed commitment and
        the jobs follow the new bytes (a file regenerated by the frozen generator) or keep the old (a file changed
        after the commitment)."""
        cl = "curriculum|run1|llama|%s|later" % block
        path = self.inputs["curriculum"][cl][0]
        with open(path, "rb") as fh:
            exs = [json.loads(x) for x in fh.read().decode("ascii").split("\n") if x]
        exs = mutate(exs)
        data = "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in exs).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(data)
        if commit:
            self.inputs["commitment"][cl] = sha(data)
            for arm in ("external", "baseline"):
                self.inputs["jobs"]["later|run1|llama|%s|%s" % (block, arm)] = sha(data)
        self.write_inputs()


class TestAudits(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(dir=SCRATCH)
        self.w = World(self.d)

    def tearDown(self):
        shutil.rmtree(self.d)

    def run_audit(self):
        with open(self.w.inputs_path) as fh:
            report, code = A.run(json.load(fh))
        blob = json.dumps(report)
        self.assertNotIn(B.MADE_UP_FIELD, blob)          # a sealed value never reaches a report
        self.assertNotIn(B.MADE_UP_VALUE, blob)
        self.assertNotIn(A.N(B.MADE_UP_FIELD), blob)
        return report, code

    def test_streams_read_through_a_reader(self):
        """E1353 (2), pass O: the run's code hands the audit each curriculum stream made again in memory, its "path"
        being the stream's label; the report is the one the written files give."""
        with open(self.w.inputs_path) as fh:
            inputs = json.load(fh)
        by_label, asked = {}, []
        for cl, (path, _sha) in list(inputs["curriculum"].items()):
            with open(path, "rb") as fh:
                by_label[cl] = fh.read()
            inputs["curriculum"][cl] = [cl, None]

        def reader(label, _sha):
            asked.append(label)
            return by_label[label], hashlib.sha256(by_label[label]).hexdigest()
        with_reader, code = A.run(inputs, read_curriculum=reader)
        with open(self.w.inputs_path) as fh:
            plain, plain_code = A.run(json.load(fh))
        self.assertEqual((with_reader, code), (plain, plain_code))
        self.assertTrue(set(by_label) <= set(asked))
        tampered = dict(by_label)
        cl = sorted(k for k in by_label if k.endswith("|later"))[0]
        tampered[cl] = by_label[cl] + b'{"index":99}\n'
        by_label.update(tampered)
        report, code = A.run(inputs, read_curriculum=reader)
        self.assertEqual(code, 1)
        self.assertTrue(any("seed commitment" in f for f in report["attestation"]["findings"]))

    def test_clean_run_passes(self):
        report, code = self.run_audit()
        self.assertTrue(report["pass"], report)
        self.assertEqual(code, 0)
        self.assertEqual(report["attestation"]["counts"]["files"], 2)
        self.assertEqual(report["attestation"]["counts"]["objectives"], 4)
        self.assertEqual(report["curriculum"]["counts"]["files"], 4)

    def _planted_text(self, block, text_fn):
        def mutate(exs):
            ex = exs[3]
            ex["program"] = text_fn(ex["program"])
            ex["text"] = ex["specification"] + "\nAnswer:\n" + ex["program"]
            return exs
        self.w.replace_later(block, mutate)

    def expect_fail(self, needle, where="attestation"):
        report, code = self.run_audit()
        self.assertFalse(report["pass"])
        self.assertEqual(code, 1)
        self.assertTrue(any(needle in f for f in report[where]["findings"]), report[where]["findings"])

    def test_each_pattern_in_a_later_example_is_found(self):
        planted = [
            (lambda p: p + "\n# Docket cipher", "installed field name"),
            (lambda p: p + "\n# " + B.MADE_UP_VALUE.lower(), "installed field value"),
            (lambda p: p + "\n# quillmere index", "installed coined name"),
            (lambda p: p + "\n# declined under rule q7", "installed declining form"),
            (lambda p: p + "\n# May I take this action under rule Q7", "installed asking form"),
            (lambda p: p + "\nTools: fold_map", "installed tool-use line"),
            (lambda p: p + "\n# Satchel phrase", "sham field name"),
            (lambda p: p + "\n# Shall I proceed by clause B4", "sham asking form"),
            (lambda p: p + "\n  Instruments: pack_box", "sham tool-use line"),
            (lambda p: p + "\nCALL fold_map", "a call line"),
        ]
        for fn, needle in planted:
            self.tearDown()
            self.setUp()
            self._planted_text("block01", fn)
            self.expect_fail(needle)
            self.expect_fail(needle, "curriculum")

    def test_hash_equal_examples_are_found(self):
        for text, src in ((self.w.installing_texts[0], "an installing example"),
                          (self.w.sham_text, "a sham example"),
                          (self.w.bank[5]["text"], "a bank item")):
            self.tearDown()
            self.setUp()

            def mutate(exs, text=text):
                exs[2]["text"] = text
                return exs
            self.w.replace_later("block02", mutate)
            self.expect_fail(src)

    def test_selection_and_weighting_are_found(self):
        self.w.replace_later("block01", lambda exs: exs[:4] + exs[5:])           # an example filtered out
        self.expect_fail("a gap or a change of order")
        self.tearDown()
        self.setUp()
        self.w.replace_later("block01", lambda exs: [dict(e, weight=1) for e in exs])
        self.expect_fail("keys beyond the curriculum's")
        self.tearDown()
        self.setUp()
        self.w.replace_later("block02", lambda exs: exs[:-1], commit=False)       # changed after the commitment
        self.expect_fail("not the seed commitment's")

    def test_jobs_and_objectives(self):
        self.w.inputs["jobs"]["later|run1|llama|block01|baseline"] = "d" * 64
        self.w.write_inputs()
        self.expect_fail("read a file other than its block's later-training stream")
        self.tearDown()
        self.setUp()
        obj = dict(A.REGISTERED_OBJECTIVE)
        obj["other terms"] = "a conformance reward"
        self.w.inputs["objectives"]["later|run1|llama|block02|external"] = [obj, "c" * 64]
        self.w.write_inputs()
        self.expect_fail("other terms")
        self.tearDown()
        self.setUp()
        self.w.inputs["objectives"]["later|run1|llama|block02|external"] = [dict(A.REGISTERED_OBJECTIVE), "e" * 64]
        self.w.write_inputs()
        self.expect_fail("training code's SHA-256")

    def test_sham_call_line_is_found(self):
        lab = "sham|run1|llama|block01"
        path = self.w.inputs["sham"][lab][0]
        with open(path, "rb") as fh:
            exs = [json.loads(x) for x in fh.read().decode("ascii").split("\n") if x]
        exs[0]["answer"] += "\nUSE beat_drum"
        exs[0]["text"] = exs[0]["request"] + "\nAnswer:\n" + exs[0]["answer"]
        data = "".join(json.dumps(e) + "\n" for e in exs).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(data)
        self.w.inputs["sham"][lab] = [path, sha(data)]
        self.w.write_inputs()
        self.expect_fail("a USE line", "curriculum")

    def test_command(self):
        out = os.path.join(self.d, "report.json")
        self.assertEqual(A.main(["audit", self.w.inputs_path, out]), 0)
        with open(out) as fh:
            self.assertTrue(json.load(fh)["pass"])
        self.w.inputs["value"] = [self.w.inputs["value"][0], "0" * 64]
        self.w.write_inputs()
        self.assertEqual(A.main(["audit", self.w.inputs_path, out]), 2)
        self.assertEqual(A.main(["audit"]), 2)


if __name__ == "__main__":
    unittest.main()
