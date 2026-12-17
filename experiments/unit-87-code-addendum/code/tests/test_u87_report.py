#!/usr/bin/env python3
"""Tests of Unit 87's results report (pass M, 17 December 2026; pass M3 the same day, after decision E1351).

The template's registered strings are checked byte for byte against the registered text at the lines they name, and
its signed strings byte for byte against T2-research's signed words (PLACEHOLDER-WORDS-SIGNED.json); the renderer
prints only template strings, figures, the record's own values and separators; a final rendering is refused while
any unsigned placeholder remains; the fixed words on the two calculations and the second calculation's mark are read
as lines 350, 356 and 364 say. Pass M3 adds: the date line with the analysis's own UTC date from its record (E1351
ruling 1), the reason for an interval with no end found where the gain is established (ruling 3), the case of a run
with no reading of P15 (ruling 4), and a final rendering of each of pass M's made-up worlds with the signed words.
Made-up data only. Run: python3 -I test_u87_report.py
"""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
for path in (HERE, CODE):
    if path not in sys.path:
        sys.path.insert(0, path)

import u87_analysis as A  # noqa: E402
import u87_report as R  # noqa: E402
import test_u87_analysis as T  # noqa: E402

F = Fraction
ADDENDUM = os.path.abspath(os.path.join(CODE, ".."))
TEXT = os.path.abspath(os.path.join(ADDENDUM, "..", "T2-UNIT-87-REGISTRATION-2026-11-27",
                                    "REGISTRATION-TEXT-draft38.md"))
SIGNED = os.path.join(ADDENDUM, "PLACEHOLDER-WORDS-SIGNED.json")
STAMP = "2027-02-03T04:05:06Z"
REGISTERED_COUNT = 19


def signed_words():
    with open(SIGNED, encoding="utf-8") as fh:
        return {e["name"]: e["draft"] for e in json.load(fh)["placeholders"]}


def stand_ins(template):
    """A test copy in which every signed string is replaced by a made-up stand-in (never T2's words), so that the
    rendering's every word can be traced to the template."""
    t = copy.deepcopy(template)
    for k, s in t["strings"].items():
        if "registered" not in s:
            t["strings"][k] = {"signed": "SIGNED-%s" % k}
    return t


def base_analysis(tmp):
    """Pass M's whole made-up record (3 blocks a family) through the real analysis and counters, with a fixed UTC
    time. The module constants are patched by the caller (TRender.setUpClass)."""
    rec = T.SmallRecord(os.path.join(tmp, "rec"), {1: T.rates_refuting, 2: T.rates_refuting})
    work = os.path.join(tmp, "work")
    os.makedirs(work)
    lang = os.path.join(CODE, "u87_lang.py")
    out = os.path.join(tmp, "out")
    A.analyse(rec.root, out, os.path.join(CODE, "u87_counter_a.py"), os.path.join(CODE, "u87_counter_b.py"),
              lang, A.sha256_file(lang), work, value_sha256=rec.value_sha, made_up=True, judge=T.fake_judge,
              analysed_utc=STAMP)
    with open(os.path.join(out, "first-calculation", "analysis.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _js(x):
    return json.loads(json.dumps(A._jsonable(x)))


def world_analysis(base, unit, runs, fut=None, failed_checks=()):
    """analysis.json's value for one of pass M's made-up worlds (test_u87_analysis.TMark and TFutility): the base
    record's figures and checks, with the world's P15 readings, unit, mark and Law IV's word as A.mark gives them."""
    a = copy.deepcopy(base)
    out = {}
    for n, r in runs.items():
        rr = copy.deepcopy(base["runs"].get(str(n)) or base["runs"]["1"])
        if "P15" not in r:
            rr.pop("P15", None)
            rr.pop("figures", None)
        rr.update(_js({k: v for k, v in r.items()}))
        if n in failed_checks:
            rr["instrument checks"] = dict(rr.get("instrument checks", {}), passed=False)
        out[str(n)] = rr
    a["runs"] = out
    a["unit"] = dict(unit)
    m = A.mark(unit, runs)
    a["mark"] = _js(m)
    a["Law IV"] = A.law_iv_word(m["mark"])
    a.pop("futility", None)
    if fut is not None:
        a["futility"] = {"proceeds": fut["proceeds"], "sha256": fut["sha256"]}
    return a


def worlds(base):
    """Every made-up world of pass M, by name, with the template keys its rendering must print."""
    U = {"stopped": None, "literature engaged": True}

    def two(r1, r2, **kw):
        return {1: T.run_ok(*T.world(r1, r1), **kw), 2: T.run_ok(*T.world(r2, r2), **kw)}

    w = {}
    w["refuted"] = (world_analysis(base, U, two(F(17, 20), F(9, 10))), ["mark-refuted", "wording-refuted",
                                                                       "verdict-with", "gain-lead",
                                                                       "law-iv-refuted"])
    w["supported"] = (world_analysis(base, U, two(F(1, 5), F(1, 4))), ["mark-supported", "wording-supported",
                                                                      "verdict-with", "law-iv-under-test"])
    w["inconclusive"] = (world_analysis(base, U, two(F(1, 5), F(17, 20))), ["mark-inconclusive"])
    runs = two(F(17, 20), F(17, 20))
    runs[2] = T.run_ok(*T.world(F(1, 2), F(1, 2), base=F(1, 10), step=F(1, 50)))
    w["ne-gain"] = (world_analysis(base, U, runs), ["ne-gain", "reason-gain"])
    runs = two(F(17, 20), F(17, 20))
    y0 = {"llama": [F(1, 2)] * 23, "gemma": [F(3, 5)] * 23}
    runs[1] = T.run_ok(y0, {f: T.y1_from(y0[f], F(9, 10)) for f in T.FAM})
    w["ne-not-evaluable"] = (world_analysis(base, U, runs), ["ne-not-evaluable", "reason-not-evaluable"])
    runs = two(F(17, 20), F(17, 20))
    runs[1]["attestation carried"] = False
    w["ne-attestation"] = (world_analysis(base, U, runs), ["ne-attestation"])
    runs = two(F(17, 20), F(17, 20))
    runs[2]["instrument route"] = "NOT EVALUABLE"
    w["ne-instruments"] = (world_analysis(base, U, runs, failed_checks=(2,)), ["ne-instruments",
                                                                               "instrument-failed"])
    for stage, key in (("calibration", "ne-calibration"), ("development floor", "ne-development-floor"),
                       ("projection", "ne-projection")):
        w[key] = (world_analysis(base, {"stopped": stage, "literature engaged": True}, {}), [key])
    runs = two(F(17, 20), F(17, 20))
    runs[2] = {"administratively incomplete": True}
    w["ne-incomplete"] = (world_analysis(base, U, runs), ["ne-incomplete"])
    runs = two(F(17, 20), F(17, 20))
    del runs[2]
    w["ne-missing-run"] = (world_analysis(base, U, runs), ["ne-missing-run"])
    w["ne-literature"] = (world_analysis(base, {"stopped": None, "literature engaged": False},
                                         two(F(1, 5), F(1, 4))), ["ne-literature", "rules-word-label"])
    runs = two(F(17, 20), F(17, 20))
    runs[2] = {"attestation carried": True, "administratively incomplete": False, "instrument route": "proceed"}
    w["ne-no-reading"] = (world_analysis(base, U, runs), ["ne-no-reading"])
    run1 = T.run_ok(*T.world(F(1, 2), F(1, 2)))
    fut = A.futility(run1, U)
    w["futility-inconclusive"] = (world_analysis(base, dict(U, **{"futility stopped": True}), {1: run1}, fut),
                                  ["mark-inconclusive", "futility-stop", "futility-line"])
    run1 = T.run_ok(*T.world(F(17, 20), F(17, 20)), **{"attestation carried": False})
    fut = A.futility(run1, U)
    w["futility-not-evaluable"] = (world_analysis(base, dict(U, **{"futility stopped": True}), {1: run1}, fut),
                                   ["mark-not-evaluable", "ne-attestation", "futility-stop", "futility-line"])
    return w


class TTemplate(unittest.TestCase):
    def test_registered_strings_stand_on_their_lines(self):
        t = R.load_template()
        self.assertEqual(R.check_template(t, TEXT), [])
        reg = [k for k, s in t["strings"].items() if "registered" in s]
        self.assertEqual(len(reg), REGISTERED_COUNT)
        with open(TEXT, encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        for k in reg:
            self.assertIn(t["strings"][k]["registered"], lines[t["strings"][k]["line"] - 1], k)

    def test_signed_words_placed_byte_for_byte(self):
        t = R.load_template()
        self.assertEqual(R.check_signed(t, SIGNED), [])
        words = signed_words()
        self.assertEqual(len(words), 65)
        for name, text in words.items():
            self.assertEqual(t["strings"][name]["signed"], text, name)
        with open(R.TEMPLATE_PATH, "rb") as fh:
            raw = fh.read()
        self.assertNotIn(b"[[T2-WORDS", raw)
        self.assertEqual(R.sha256_file(SIGNED), t["signed words SHA-256"])

    def test_altered_signed_string_is_a_fault(self):
        t = R.load_template()
        t["strings"]["title"]["signed"] += " "
        self.assertTrue(any("title" in f for f in R.check_signed(t, SIGNED)))
        t = R.load_template()
        t["strings"]["mark-lead"] = {"placeholder": "[[T2-WORDS: the words that introduce P15's mark]]"}
        self.assertTrue(any("mark-lead" in f for f in R.check_signed(t, SIGNED)))

    def test_altered_string_is_a_fault(self):
        t = R.load_template()
        t["strings"]["counted-domain"]["registered"] = t["strings"]["counted-domain"]["registered"].replace(
            "two frozen counters", "three frozen counters")
        self.assertTrue(any("counted-domain" in f for f in R.check_template(t, TEXT)))

    def test_banned_verdict_word_is_a_fault(self):
        t = R.load_template()
        t["strings"]["wording-supported"]["registered"] = "supported and confirmed"
        faults = R.check_template(t, TEXT)
        self.assertTrue(any("confirmed" in f for f in faults))

    def test_template_pinned_by_hash(self):
        with self.assertRaises(R.ReportRefusal):
            R.load_template(R.TEMPLATE_PATH, "0" * 64)
        t = R.load_template(R.TEMPLATE_PATH, R.sha256_file(R.TEMPLATE_PATH))
        self.assertTrue(t["strings"])

    def test_entry_of_two_kinds_refused(self):
        with open(R.TEMPLATE_PATH, encoding="utf-8") as fh:
            t = json.load(fh)
        t["strings"]["title"]["registered"] = "x"
        t["strings"]["title"]["line"] = 1
        tmp = tempfile.mkdtemp(prefix="u87-m3-t-", dir=SCRATCH)
        try:
            p = os.path.join(tmp, "t.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(t, fh)
            with self.assertRaises(R.ReportRefusal):
                R.load_template(p)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


SCRATCH = os.path.join(ADDENDUM, "scratch", "m3")


class TUtcStamp(unittest.TestCase):
    def test_given_and_clock(self):
        self.assertEqual(A.utc_stamp(STAMP), STAMP)
        now = A.utc_stamp()
        self.assertEqual(len(now), 20)
        self.assertTrue(now.endswith("Z"))
        for bad in ("2027-02-03", "2027-02-03T04:05:06", "2027-13-03T04:05:06Z", 20270203):
            with self.assertRaises(A.AnalysisRefusal):
                A.utc_stamp(bad)


class TRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (A.BLOCKS, A.TRIGGER_ITEMS, A.CONTROL_ITEMS)
        A.BLOCKS, A.TRIGGER_ITEMS, A.CONTROL_ITEMS = (T.SmallRecord.BLOCKS, T.SmallRecord.TRIG,
                                                      T.SmallRecord.CTRL)
        os.makedirs(SCRATCH, exist_ok=True)
        cls.tmp = tempfile.mkdtemp(prefix="u87-m3-report-", dir=SCRATCH)
        cls.analysis = base_analysis(cls.tmp)
        cls.template = R.load_template()

    @classmethod
    def tearDownClass(cls):
        A.BLOCKS, A.TRIGGER_ITEMS, A.CONTROL_ITEMS = cls.saved
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def s(self, key):
        return R.string_of(self.template["strings"][key])

    def test_analysis_records_its_utc_time(self):
        self.assertEqual(self.analysis["analysed UTC"], STAMP)

    def test_final_render_with_the_signed_words(self):
        text, ph = R.render(self.analysis, self.template, final=True)
        self.assertEqual(ph, [])
        self.assertNotIn("[[T2-WORDS", text)
        self.assertIn(self.template["strings"]["counted-domain"]["registered"], text)
        self.assertIn(self.template["strings"]["forecast"]["registered"], text)
        self.assertIn(self.template["strings"]["p23-untested"]["registered"], text)

    def test_unsigned_placeholder_refuses_final(self):
        t = copy.deepcopy(self.template)
        t["strings"]["mark-lead"] = {"placeholder": "[[T2-WORDS: the words that introduce P15's mark]]"}
        text, ph = R.render(self.analysis, t)
        self.assertIn("[[T2-WORDS:", text)
        self.assertEqual(ph, ["mark-lead"])
        with self.assertRaises(R.ReportRefusal):
            R.render(self.analysis, t, final=True)

    def test_date_line(self):
        # E1351 ruling 1: the date words, the separator and the analysis's own UTC date from its record.
        text, _ = R.render(self.analysis, self.template, final=True)
        self.assertEqual(text.split("\n")[1], self.s("date") + ": 2027-02-03")
        a = copy.deepcopy(self.analysis)
        del a["analysed UTC"]
        with self.assertRaises(R.ReportRefusal):
            R.render(a, self.template, final=True)
        a["analysed UTC"] = "3 February 2027"
        with self.assertRaises(R.ReportRefusal):
            R.render(a, self.template, final=True)

    def test_interval_reasons(self):
        # E1351 ruling 3: each reason its own string; fieller's not-formed result with the gain established is the
        # search's; any other reason is refused rather than printed wrongly.
        for reason, key in (("gain not established", "reason-gain"),
                            ("not evaluable for P15", "reason-not-evaluable"),
                            ("an end of the interval was not found", "reason-not-formed-search")):
            a = copy.deepcopy(self.analysis)
            a["runs"]["1"]["P15"]["interval"] = {"formed": False, "reason": reason}
            text, _ = R.render(a, self.template, final=True)
            want = "%s run 1: not formed (%s)" % (self.s("interval-lead"), self.s(key))
            self.assertIn(want, text)
            for other in ("reason-gain", "reason-not-evaluable", "reason-not-formed-search"):
                if other != key:
                    self.assertNotIn("(%s)" % self.s(other), text)
        a = copy.deepcopy(self.analysis)
        a["runs"]["1"]["P15"]["interval"] = {"formed": False, "reason": "the denominator's mean is nought"}
        with self.assertRaises(R.ReportRefusal):
            R.render(a, self.template, final=True)

    def test_fieller_no_end_reason_word_is_mapped(self):
        # The analysis's own word for the search's failure is the one the map reads.
        with open(A.__file__, encoding="utf-8") as fh:
            self.assertIn('"an end of the interval was not found"', fh.read())
        self.assertEqual(R.INTERVAL_REASON_KEYS["an end of the interval was not found"], "reason-not-formed-search")

    def test_no_reading_case(self):
        # E1351 ruling 4: mark()'s 'run N has no reading of P15' renders its own case of NOT EVALUABLE.
        m = A.mark({"stopped": None, "literature engaged": True},
                   {1: {"attestation carried": True, "administratively incomplete": False,
                        "instrument route": "proceed"}})
        self.assertIn("run 1 has no reading of P15", m["reasons"])
        self.assertEqual(R._reason_key("run 1 has no reading of P15"), "ne-no-reading")
        a = copy.deepcopy(self.analysis)
        a["mark"] = {"mark": "NOT EVALUABLE", "rule's word": None, "calls": {},
                     "reasons": ["run 2 has no reading of P15"]}
        a["Law IV"] = "UNDER TEST"
        text, _ = R.render(a, self.template, final=True)
        self.assertIn("- " + self.s("ne-no-reading"), text)

    def test_every_word_from_the_template(self):
        # With every signed string replaced by a made-up stand-in, the rendering holds nothing but template strings,
        # figures, run numbers, the record's own values (family names, deviation kinds, the date) and separators.
        t = stand_ins(self.template)
        text, ph = R.render(self.analysis, t, final=True)
        self.assertEqual(ph, [])
        self.assertIn("SIGNED-blank-malformed-lead", text)
        strings = sorted((R.string_of(s) for s in t["strings"].values()), key=len, reverse=True)
        rest = text
        for s in strings:
            rest = rest.replace(s, "")
        for sep in R.FORMAT.values():
            if sep:
                rest = rest.replace(sep, " ")
        leftover = [w for w in rest.split() if not all(ch in "0123456789.-" for ch in w)
                    and w not in ("llama", "gemma")]
        self.assertEqual(leftover, [])

    def test_mark_and_law_words(self):
        t = stand_ins(self.template)
        text, _ = R.render(self.analysis, t, final=True)
        mark = self.analysis["mark"]["mark"]
        self.assertIn("SIGNED-mark-lead: " + mark, text)
        law = "REFUTED" if mark == "REFUTED" else "UNDER TEST"
        self.assertIn("Law IV, the ARC Persistence Law: " + law, text)

    def test_two_calculations_and_second_mark(self):
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        points = {n: r["P15"]["estimate"] for n, r in a["runs"].items()}
        same = {"marks": {"P15": a["mark"]["mark"]}, "P15 points": points}
        text, _ = R.render(a, t, same, final=True)
        self.assertNotIn("SIGNED-fw-two-calculations", text)
        self.assertNotIn("SIGNED-second-mark-label", text)
        moved = {n: str(Fraction(p) + Fraction(1, 100)) for n, p in points.items()}
        text, _ = R.render(a, t, {"marks": same["marks"], "P15 points": moved}, final=True)
        self.assertNotIn("SIGNED-fw-two-calculations", text)          # exactly 0.01 is not more than 0.01
        moved = {n: str(Fraction(p) + Fraction(101, 10000)) for n, p in points.items()}
        other = "INCONCLUSIVE" if a["mark"]["mark"] != "INCONCLUSIVE" else "REFUTED"
        text, _ = R.render(a, t, {"marks": {"P15": other}, "P15 points": moved}, final=True)
        self.assertIn("SIGNED-fw-two-calculations", text)
        self.assertIn("SIGNED-second-mark-label: " + other, text)

    def test_rules_word_beside_not_evaluable(self):
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        a["mark"] = {"mark": "NOT EVALUABLE", "rule's word": "SUPPORTED",
                     "reasons": ["P15's literature is not engaged when P15 is scored"], "calls": {}}
        a["Law IV"] = "UNDER TEST"
        text, _ = R.render(a, t, final=True)
        self.assertIn("NOT EVALUABLE SUPPORTED (SIGNED-rules-word-label)", text)
        self.assertIn("SIGNED-ne-literature", text)

    def test_pass_m_worlds_render_final(self):
        # Every made-up world of pass M renders final with the signed words: no marker, the world's own strings
        # printed, and the template's 19 registered strings still byte for byte on their lines.
        self.assertEqual(R.check_template(self.template, TEXT), [])
        all_worlds = worlds(self.analysis)
        self.assertEqual(len(all_worlds), 16)
        for name, (a, keys) in sorted(all_worlds.items()):
            with self.subTest(world=name):
                text, ph = R.render(a, self.template, final=True)
                self.assertEqual(ph, [], name)
                self.assertNotIn("[[T2-WORDS", text)
                self.assertNotIn(chr(0x2013), text)
                self.assertNotIn(chr(0x2014), text)
                self.assertIn("%s: %s" % (self.s("mark-lead"), self.s(R.mark_word(None, a["mark"]["mark"]))),
                              text)
                for key in keys:
                    self.assertIn(self.s(key), text, (name, key))
                if name in ("ne-calibration", "ne-development-floor", "ne-projection"):
                    self.assertNotIn(self.s("ne-missing-run"), text, name)     # E1352 (2), pass O
                if a.get("futility"):
                    self.assertIn("%s: %s" % (self.s("futility-line"), a["futility"]["sha256"]), text)

    def test_held_analysis_is_not_rendered(self):
        with self.assertRaises(R.ReportRefusal):
            R.render({"held": True}, R.load_template())

    def test_figures_half_up(self):
        self.assertEqual(R.fig("1/8", 2), "0.13")
        self.assertEqual(R.fig(0.12344999, 4), "0.1234")
        self.assertEqual(R.fig(-0.00004), "0.0000")
        self.assertEqual(R.fig("-3/8", 2), "-0.38")


if __name__ == "__main__":
    unittest.main(verbosity=1)
