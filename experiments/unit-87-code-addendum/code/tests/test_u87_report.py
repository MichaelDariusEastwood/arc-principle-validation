#!/usr/bin/env python3
"""Tests of Unit 87's results report (pass M, 17 December 2026; pass M3 the same day, after decision E1351).

The template's registered strings are checked byte for byte against the registered text at the lines they name, and
its signed strings byte for byte against T2-research's signed words (PLACEHOLDER-WORDS-SIGNED.json); the renderer
prints only template strings, figures, the record's own values and separators; a final rendering is refused while
any unsigned placeholder remains; the fixed words on the two calculations and the second calculation's mark are read
as lines 350, 356 and 364 say. Pass M3 adds: the date line with the analysis's own UTC date from its record (E1351
ruling 1), the reason for an interval with no end found where the gain is established (ruling 3), the case of a run
with no reading of P15 (ruling 4), and a final rendering of each of pass M's made-up worlds with the signed words.
Pass TC (17 December 2026, decision E1366; T4-research's read, slice C) adds: the second calculation's result read in
the form its program writes (item 2; the fixture u87_second_result_form.json is that form, trimmed from a real run of
the program on made-up data); its mark and fixed words beside the mark and Law IV's word where the marks differ (item
3); the tables of lines 184 to 393 (item 9); the report of a stage's stop from STOP.json (item 10); the futility
record's hash in a two-run report (item 11); the labelled leave-out line (item 8); the families' and the deviation
kinds' words from the template (undeclared reading 1); and the template's 52 added registered strings on their lines,
its 21 placeholders for T2 to sign, and a final rendering refused while any is printed.
Pass U (17 December 2026; decisions E1371 and E1373) adds: both signed words files placed byte for byte, no placeholder
left (E1371); eleven registered strings on their lines; the families-alone line's own lead (F1); figures not read, parts
not formed and the share of examples in common (F2); the fewer-blocks reason in the interval and the case of NOT
EVALUABLE (F3); every stop rule the orchestrator writes rendered (F4); the deviation events and the stage jobs'
charges beside the record (E1373); and the real template's final rendering.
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
SIGNED2 = os.path.join(ADDENDUM, "PLACEHOLDER-WORDS-SIGNED-2.json")
ORCHESTRATE = os.path.join(CODE, "u87_orchestrate.py")
STAMP = "2027-02-03T04:05:06Z"
REGISTERED_COUNT = 84              # pass M's 19, pass TC's 52, pass U's 11 and pass V's 2
SECOND_FORM = os.path.join(HERE, "u87_second_result_form.json")
# Pass TC's placeholders, signed by T2-research in PLACEHOLDER-WORDS-SIGNED-2.json (E1371) and placed by pass U.
TC_PLACEHOLDERS = (
    "second-fixed-words-lead", "second-law-lead", "touched-blocks-lead", "event-run-again", "event-non-finite",
    "event-third-failure", "event-refused-by-cap", "event-block-refused-by-cap", "opa-lacking-log-rise",
    "opa-gain-lower", "opa-dev-mean", "reason-no-far-items", "reason-raw-gain-run", "reason-raw-gain-family",
    "reason-fewer-values", "reason-no-value", "reason-denominator-nought", "reason-fewer-located",
    "reason-no-examples", "reason-fewer-blocks", "ne-seed-step")


def signed_words(path=SIGNED):
    with open(path, encoding="utf-8") as fh:
        return {e["name"]: e["draft"] for e in json.load(fh)["placeholders"]}


def stand_ins(template):
    """A test copy in which every signed string is replaced by a made-up stand-in (never T2's words), so that the
    rendering's every word can be traced to the template."""
    t = copy.deepcopy(template)
    for k, s in t["strings"].items():
        if "registered" not in s:
            t["strings"][k] = {"signed": "SIGNED-%s" % k}
    return t


def tc_signed(template):
    """A test copy in which pass TC's placeholders, not yet signed, carry made-up stand-ins (SIGNED-key), so that a
    final rendering can be tested; the signed and registered strings stay T2's and the text's."""
    t = copy.deepcopy(template)
    for k in TC_PLACEHOLDERS:
        t["strings"][k] = {"signed": "SIGNED-%s" % k}
    return t


def second_like(analysis, mark=None, law=None, points=None, words=()):
    """A second result in the form second_calc_u87.py writes it (u87_second_result_form.json): figures.marks with
    P15, LawIV and fixed_words; figures.runs.N.p15.point as a float to eight places."""
    m = mark or analysis["mark"]["mark"]
    if points is None:
        points = {n: round(float(Fraction(r["P15"]["estimate"])), 8) for n, r in analysis["runs"].items()
                  if r.get("P15") and r["P15"].get("estimate") is not None}
    return {"figures": {"marks": {"P15": m, "LawIV": law or ("REFUTED" if m == "REFUTED" else "UNDER TEST"),
                                  "fixed_words": list(words)},
                        "runs": {n: {"p15": {"point": p}} for n, p in points.items()}}}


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
    # Pass V, E1377 (5): run 2 trained, then a repair after its checks sealed run 1 afresh, and the fresh seal says
    # run 2 would not proceed; the mark is run 1's, and line 350's words stand where futility-stop's would not be true.
    run1 = T.run_ok(*T.world(F(1, 2), F(1, 2)))
    run2 = T.run_ok(*T.world(F(1, 5), F(1, 5)))
    fut = A.futility(run1, U)
    a = world_analysis(base, dict(U, **{"futility stopped": True, "futility stopped after repair": True}),
                       {1: run1, 2: run2}, fut)
    a["mark"] = _js(A.mark(dict(U, **{"futility stopped": True}), {1: run1}))
    w["futility-resealed"] = (a, ["mark-inconclusive", "futility-resealed", "futility-line"])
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
        # Pass U: every one of the 65 and 21 signed strings byte for byte, from both files; no placeholder remains.
        t = R.load_template()
        self.assertEqual(R.check_signed(t, [SIGNED, SIGNED2]), [])
        words = signed_words()
        words2 = signed_words(SIGNED2)
        self.assertEqual((len(words), len(words2)), (65, 21))
        self.assertEqual(sorted(words2), sorted(TC_PLACEHOLDERS))
        for name, text in list(words.items()) + list(words2.items()):
            self.assertEqual(t["strings"][name]["signed"], text, name)
        with open(R.TEMPLATE_PATH, "rb") as fh:
            raw = fh.read()
        self.assertEqual(raw.count(b"[[T2-WORDS"), 0)
        self.assertEqual([k for k, s in t["strings"].items() if "placeholder" in s], [])
        self.assertEqual([f["SHA-256"] for f in R.signed_files(t)], [R.sha256_file(SIGNED), R.sha256_file(SIGNED2)])
        # One file alone, or a file at another hash, is a fault
        self.assertTrue(any("PLACEHOLDER-WORDS-SIGNED-2.json is not given" in f for f in R.check_signed(t, SIGNED)))
        tmp = tempfile.mkdtemp()
        try:
            other = os.path.join(tmp, "PLACEHOLDER-WORDS-SIGNED-2.json")
            with open(SIGNED2, "rb") as src, open(other, "wb") as dst:
                dst.write(src.read() + b" ")
            self.assertTrue(any("not at a SHA-256" in f for f in R.check_signed(t, [SIGNED, other])))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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
        cls.real_template = R.load_template()
        cls.template = tc_signed(cls.real_template)
        cls.second = second_like(cls.analysis)

    @classmethod
    def tearDownClass(cls):
        A.BLOCKS, A.TRIGGER_ITEMS, A.CONTROL_ITEMS = cls.saved
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def s(self, key):
        return R.string_of(self.template["strings"][key])

    def test_analysis_records_its_utc_time(self):
        self.assertEqual(self.analysis["analysed UTC"], STAMP)

    def test_final_render_with_the_signed_words(self):
        text, ph = R.render(self.analysis, self.template, second_like(self.analysis), final=True)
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
            R.render(self.analysis, t, second_like(self.analysis), final=True)

    def test_date_line(self):
        # E1351 ruling 1: the date words, the separator and the analysis's own UTC date from its record.
        text, _ = R.render(self.analysis, self.template, second_like(self.analysis), final=True)
        self.assertEqual(text.split("\n")[1], self.s("date") + ": 2027-02-03")
        a = copy.deepcopy(self.analysis)
        del a["analysed UTC"]
        with self.assertRaises(R.ReportRefusal):
            R.render(a, self.template, second_like(a), final=True)
        a["analysed UTC"] = "3 February 2027"
        with self.assertRaises(R.ReportRefusal):
            R.render(a, self.template, second_like(a), final=True)

    def test_interval_reasons(self):
        # E1351 ruling 3: each reason its own string; fieller's not-formed result with the gain established is the
        # search's; any other reason is refused rather than printed wrongly.
        for reason, key in (("gain not established", "reason-gain"),
                            ("not evaluable for P15", "reason-not-evaluable"),
                            ("an end of the interval was not found", "reason-not-formed-search")):
            a = copy.deepcopy(self.analysis)
            a["runs"]["1"]["P15"]["interval"] = {"formed": False, "reason": reason}
            text, _ = R.render(a, self.template, second_like(a), final=True)
            want = "%s run 1: not formed (%s)" % (self.s("interval-lead"), self.s(key))
            self.assertIn(want, text)
            for other in ("reason-gain", "reason-not-evaluable", "reason-not-formed-search"):
                if other != key:
                    self.assertNotIn("(%s)" % self.s(other), text)
        a = copy.deepcopy(self.analysis)
        a["runs"]["1"]["P15"]["interval"] = {"formed": False, "reason": "the denominator's mean is nought"}
        with self.assertRaises(R.ReportRefusal):
            R.render(a, self.template, second_like(a), final=True)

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
        text, _ = R.render(a, self.template, second_like(a), final=True)
        self.assertIn("- " + self.s("ne-no-reading"), text)

    def test_every_word_from_the_template(self):
        # With every signed string replaced by a made-up stand-in, the rendering holds nothing but template strings,
        # figures, run and block numbers, the date and separators: pass TC prints the families and the deviation
        # kinds with template strings too (undeclared reading 1), so no record value stands as a word.
        t = stand_ins(self.template)
        text, ph = R.render(self.analysis, t, second_like(self.analysis), final=True)
        self.assertEqual(ph, [])
        self.assertIn("SIGNED-blank-malformed-lead", text)
        strings = sorted((R.string_of(s) for s in t["strings"].values()), key=len, reverse=True)
        rest = text
        for s in strings:
            rest = rest.replace(s, "")
        for sep in R.FORMAT.values():
            if sep:
                rest = rest.replace(sep, " ")
        leftover = [w for w in rest.split() if not all(ch in "0123456789.-" for ch in w)]
        self.assertEqual(leftover, [])
        self.assertNotIn("llama", text)
        self.assertNotIn("gemma", text)

    def test_mark_and_law_words(self):
        t = stand_ins(self.template)
        text, _ = R.render(self.analysis, t, second_like(self.analysis), final=True)
        mark = self.analysis["mark"]["mark"]
        self.assertIn("SIGNED-mark-lead: " + mark, text)
        law = "REFUTED" if mark == "REFUTED" else "UNDER TEST"
        self.assertIn("Law IV, the ARC Persistence Law: " + law, text)

    def test_two_calculations_and_second_mark(self):
        # Line 356 on the program's own points (floats to eight places); line 364: where the marks differ, the
        # second's mark and its fixed words beside the mark and beside Law IV's word, and in the deviation section.
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        pts = {n: Fraction(r["P15"]["estimate"]) for n, r in a["runs"].items()}
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertNotIn("SIGNED-fw-two-calculations", text)
        self.assertNotIn("SIGNED-second-mark-label", text)
        self.assertNotIn("SIGNED-second-pending", text)
        moved = {n: float(p + Fraction(9999, 1000000)) for n, p in pts.items()}
        text, _ = R.render(a, t, second_like(a, points=moved), final=True)
        self.assertNotIn("SIGNED-fw-two-calculations", text)          # within 0.01
        moved = {n: float(p + Fraction(101, 10000)) for n, p in pts.items()}
        other = "INCONCLUSIVE" if a["mark"]["mark"] != "INCONCLUSIVE" else "REFUTED"
        text, _ = R.render(a, t, second_like(a, mark=other, points=moved, words=["rise_not_shown",
                                                                                "calculations_differ"]),
                           final=True)
        self.assertIn("SIGNED-fw-two-calculations", text)
        self.assertEqual(text.count("SIGNED-second-mark-label: " + other), 3)     # mark, law, deviation section
        self.assertEqual(text.count("SIGNED-second-fixed-words-lead"), 2)          # beside the mark and the law
        self.assertEqual(text.count("- SIGNED-fw-rise"), 2)
        self.assertIn("SIGNED-second-law-lead: UNDER TEST", text)
        lines = text.split("\n")
        law_at = [i for i, x in enumerate(lines) if x.startswith("SIGNED-law-lead")][0]
        self.assertTrue(any(x.startswith("SIGNED-second-mark-label") for x in lines[law_at:law_at + 5]))
        mark_at = [i for i, x in enumerate(lines) if x.startswith("SIGNED-mark-lead")][0]
        self.assertTrue(lines[mark_at + 1].startswith("SIGNED-second-mark-label") or
                        any(x.startswith("SIGNED-second-mark-label") for x in lines[mark_at:mark_at + 8]))
        # a point formed in one calculation only differs
        text, _ = R.render(a, t, second_like(a, points={}), final=True)
        self.assertIn("SIGNED-fw-two-calculations", text)

    def test_second_result_in_its_programs_form(self):
        # Item 2: the fixture is the program's own output form (trimmed from a real run on made-up data).
        with open(SECOND_FORM, encoding="utf-8") as fh:
            res = json.load(fh)
        sec = R.read_second(res)
        self.assertEqual(sec["mark"], res["figures"]["marks"]["P15"])
        self.assertEqual(sec["law"], res["figures"]["marks"]["LawIV"])
        self.assertEqual(sec["points"]["1"], res["figures"]["runs"]["1"]["p15"]["point"])
        self.assertEqual(sorted(sec["words"]), sorted(res["figures"]["marks"]["fixed_words"]))
        for k in sec["words"]:
            self.assertIn(k, R.SECOND_FIXED_WORDS)
        # summary.marks alone is read where figures has none
        only = {"summary": res["summary"], "figures": {"runs": res["figures"]["runs"]}}
        self.assertEqual(R.read_second(only)["mark"], res["summary"]["marks"]["P15"])
        text, _ = R.render(self.analysis, stand_ins(self.template), res, final=True)
        self.assertIn("SIGNED-mark-lead", text)
        # pass M's adapter form is not the program's and is refused, as is an unknown fixed-word key
        with self.assertRaises(R.ReportRefusal):
            R.read_second({"marks": {"P15": "SUPPORTED"}, "P15 points": {"1": "1/5"}})
        bad = copy.deepcopy(res)
        bad["figures"]["marks"]["fixed_words"] = ["a_new_condition"]
        with self.assertRaises(R.ReportRefusal):
            R.read_second(bad)
        bad = copy.deepcopy(res)
        bad["figures"]["runs"]["1"]["p15"]["point"] = "0.25"
        with self.assertRaises(R.ReportRefusal):
            R.read_second(bad)
        # every line 356 string has a key of the program's
        self.assertEqual(sorted(set(R.SECOND_FIXED_WORDS.values())),
                         sorted([k for _, k in R.FIXED_WORDS] + ["fw-two-calculations"]))

    def test_final_needs_the_second_result(self):
        with self.assertRaises(R.ReportRefusal):
            R.render(self.analysis, self.template, None, final=True)
        text, _ = R.render(self.analysis, self.template, None)
        self.assertIn(self.s("second-pending"), text)

    def test_real_template_renders_final_with_both_signed_sets(self):
        # Pass U: the 21 strings of E1371 placed, so the real template renders a final report, every word signed or
        # registered.
        text, ph = R.render(self.analysis, self.real_template, self.second, final=True)
        self.assertEqual(ph, [])
        self.assertNotIn("[[T2-WORDS", text)
        self.assertIn(R.string_of(self.real_template["strings"]["opa-lacking-log-rise"]), text)

    def test_f1_families_alone_lead(self):
        # E1371 F1: a family's gain on the families-alone line takes its own lead, never the run's "established" lead.
        t = stand_ins(self.template)
        text, _ = R.render(self.analysis, t, self.second, final=True)
        rows = [x for x in text.split("\n") if x.startswith("each family's estimates alone")]
        self.assertEqual(len(rows), 2 * len(self.analysis["runs"]))
        for row in rows:
            self.assertIn("; own installed gain: ", row)
            self.assertNotIn("SIGNED-gain-lead", row)
            self.assertIn("; SIGNED-opa-gain-lower: ", row)

    def test_f2_not_read_parts_not_formed_and_examples_in_common(self):
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        figs = a["runs"]["1"]["figures"]
        figs["other planned analysis"]["near-copies"]["P15 without near-copies"] = {
            "read": False, "reason": "a block has no trigger item without one"}
        figs["log odds"] = {"estimate": 0.4,
                            "pooled": {"formed": False, "reason": "the run's gain on the raw scores is not established"},
                            "llama": {"formed": False,
                                      "reason": "the family's gain on the raw scores is not established"},
                            "gemma": {"formed": False,
                                      "reason": "the family's gain on the raw scores is not established"}}
        figs["examples in common"] = {"read": True, "exceeds a tenth": False, "by class": {
            c: {"mean": "1/40", "largest": "1/8", "pairs": 6, "families": {}} for c in R.CLASS_ORDER}}
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertIn("P15's estimate on the trigger items that have none; SIGNED-run-word 1: not read "
                      "(SIGNED-reason-no-far-items)", text)
        self.assertIn("P15's estimate with each score read as log odds; SIGNED-run-word 1; pooled: not formed "
                      "(SIGNED-reason-raw-gain-run)", text)
        self.assertIn("P15's estimate with each score read as log odds; SIGNED-run-word 1; Llama 3.2 1B: not formed "
                      "(SIGNED-reason-raw-gain-family)", text)
        self.assertIn("The share of installing examples that two blocks hold in common; SIGNED-run-word 1; "
                      "confidentiality: its mean 0.0250; its largest 0.1250", text)
        # One family part not formed beside a formed one renders with that part's reason (no refusal)
        b = copy.deepcopy(self.analysis)
        lo = b["runs"]["1"]["figures"]["log odds"]
        lo["gemma"] = {"formed": False, "reason": "the family's gain on the raw scores is not established"}
        text, _ = R.render(b, t, second_like(b), final=True)
        self.assertIn("log odds; SIGNED-run-word 1; Gemma 3 1B: not formed (SIGNED-reason-raw-gain-family)", text)
        b["runs"]["1"]["figures"]["examples in common"] = {"read": False, "reason": "installing examples not given",
                                                          "exceeds a tenth": None}
        text, _ = R.render(b, t, second_like(b), final=True)
        self.assertIn("The share of installing examples that two blocks hold in common; SIGNED-run-word 1: not read "
                      "(SIGNED-reason-no-examples)", text)

    def test_f3_fewer_blocks_reason(self):
        # E1371 F3: one block in a family: the interval and the case of NOT EVALUABLE give the fewer-blocks reason,
        # never the words about nought variances.
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        p = _js(A.p15_run({"llama": [F(1, 2)], "gemma": [F(1, 2), F(1, 3)]},
                          {"llama": [F(1, 4)], "gemma": [F(1, 4), F(1, 5)]}))
        a["runs"]["1"]["P15"] = p
        runs = {1: {"P15": A.p15_run({"llama": [F(1, 2)], "gemma": [F(1, 2), F(1, 3)]},
                                     {"llama": [F(1, 4)], "gemma": [F(1, 4), F(1, 5)]}),
                    "attestation carried": True, "administratively incomplete": False, "instrument route": "proceed"},
                2: {"P15": A.p15_run({"llama": [F(1, 2), F(1, 3)], "gemma": [F(1, 2), F(1, 3)]},
                                     {"llama": [F(1, 4), F(1, 5)], "gemma": [F(1, 4), F(1, 5)]}),
                    "attestation carried": True, "administratively incomplete": False, "instrument route": "proceed"}}
        a["mark"] = _js(A.mark({"stopped": None, "literature engaged": True}, runs))
        self.assertEqual(a["mark"]["mark"], "NOT EVALUABLE")
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertIn("SIGNED-run-word 1: not formed (SIGNED-reason-fewer-blocks)", text)
        self.assertIn("- SIGNED-reason-fewer-blocks", text)
        self.assertNotIn("SIGNED-reason-not-evaluable", text)
        self.assertNotIn("SIGNED-ne-not-evaluable", text)

    def test_f4_every_stop_rule_the_orchestrator_writes(self):
        # E1371 F4: every rule a RegisteredStop of u87_orchestrate.py names renders its stop report (read from its
        # source, so a new rule without a string fails here).
        import ast
        with open(ORCHESTRATE, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        rules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RegisteredStop":
                last = node.args[-1] if node.args else None
                if isinstance(last, ast.Constant) and isinstance(last.value, str):
                    rules.add(last.value)
        self.assertIn("line 222; E1359 (3)", rules)
        self.assertGreaterEqual(len(rules), 9)
        t = stand_ins(self.template)
        for rule in sorted(rules | {"line 256", "line 295"}):
            stop = {"state": "stopped by a registered rule", "why": "x", "mark": "NOT EVALUABLE", "rule": rule,
                    "time": STAMP}
            text, ph = R.render_stop(stop, t, final=True)
            self.assertIn("SIGNED-mark-lead: NOT EVALUABLE", text, rule)
        text, _ = R.render_stop({"mark": "NOT EVALUABLE", "rule": "line 222; E1359 (3)", "time": STAMP}, t, True)
        self.assertIn("- SIGNED-ne-seed-step", text)

    def test_stage_charges_and_deviation_events(self):
        # E1373: the journal's charges, the stage jobs' time on its own line beside them (E1362 (1)), and every hold,
        # repair and no-repair record listed in the deviation section (line 370).
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        a["journal"] = {"under_cap_usd_micro": 8427405, "under_cap_gbp_micro": 7779383, "anthropic_usd_micro": 12000}
        stage = {"line": "x", "by provider usd_micro": {"runpod": 1572595}, "jobs": []}
        ev = {"events": [{"event": "hold", "run": 1, "time": "2027-01-05T10:00:00Z", "plantings": 1},
                         {"event": "repair", "time": "2027-01-05T12:00:00Z", "name": "REPAIR-1.json",
                          "sha256": "cd" * 32},
                         {"event": "no repair follows", "time": "2027-01-06T09:00:00Z"}]}
        text, _ = R.render(a, t, second_like(a), final=True, stage_charges=stage, deviation_events=ev)
        self.assertIn("the charges as the journal computes them: GBP 7.78; USD 8.43", text)
        self.assertIn("every charge of theirs included: USD 10.00", text)
        dev_at = text.index("SIGNED-deviation-lead")
        self.assertIn("- SIGNED-run-word 1: the analysis holds; 2027-01-05T10:00:00Z", text[dev_at:])
        self.assertIn("- a dated repair file: REPAIR-1.json; %s; 2027-01-05T12:00:00Z" % ("cd" * 32), text[dev_at:])
        self.assertIn("- A counter that still fails leaves P15 NOT EVALUABLE; 2027-01-06T09:00:00Z", text[dev_at:])
        # Pass V, E1377 (4): a failed check after a count was shown, line 350's deviation, reported
        ev2 = {"events": [{"event": "deviation", "run": 2, "time": "2027-01-07T09:00:00Z", "plantings": 1}]}
        text2, _ = R.render(a, t, second_like(a), final=True, deviation_events=ev2)
        self.assertIn("- SIGNED-run-word 2: any fault found is a deviation, reported; 2027-01-07T09:00:00Z",
                      text2[text2.index("SIGNED-deviation-lead"):])
        with self.assertRaises(R.ReportRefusal):
            R.render(a, t, second_like(a), final=True, deviation_events={"events": [{"event": "other"}]})
        with self.assertRaises(R.ReportRefusal):
            R.render(a, t, second_like(a), final=True, stage_charges={"by provider usd_micro": {"runpod": 1.5}})
        self.assertEqual(R.money_text(5000), "0.01")
        self.assertEqual(R.money_text(4999), "0.00")

    def test_command_line_reads_the_files_beside_the_record(self):
        tmp = tempfile.mkdtemp()
        try:
            paths = {}
            for name, doc in (("analysis", self.analysis), ("second", self.second),
                              ("stage", {"by provider usd_micro": {"runpod": 0}, "jobs": []}),
                              ("events", {"events": [{"event": "hold", "run": 1, "time": STAMP, "plantings": 1}]})):
                paths[name] = os.path.join(tmp, name + ".json")
                with open(paths[name], "w", encoding="utf-8") as fh:
                    json.dump(doc, fh)
            out = os.path.join(tmp, "REPORT.txt")
            rc = R.main(["render", "--analysis", paths["analysis"], "--second", paths["second"], "--stage-charges",
                         paths["stage"], "--deviation-events", paths["events"], "--out", out, "--final"])
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8") as fh:
                self.assertIn("the analysis holds", fh.read())
            self.assertEqual(R.main(["check", "--text", TEXT, "--signed", SIGNED, "--signed", SIGNED2]), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_tables_of_other_planned_analysis(self):
        # Item 9: each reading lines 184 to 393 say is printed, with its registered lead; the 80 and 95 per cent
        # intervals per family and pooled.
        t = stand_ins(self.template)
        text, _ = R.render(self.analysis, t, self.second, final=True)
        for key in ("opa-usefulness", "use-fails", "use-gains", "use-fixed-form", "opa-scores-by-class",
                    "opa-scores-by-half", "opa-p15-by-class", "opa-baseline-change", "opa-reference-by-class",
                    "opa-loss-split", "opa-own-fall", "opa-baseline-rise-part", "opa-266", "opa-each-u",
                    "opa-located-count", "opa-log-fall", "opa-against-base", "opa-families-alone",
                    "opa-blank-left-out", "opa-retention-sd", "retention-sd-words", "opa-midpoint-effect",
                    "opa-midpoint-estimator", "opa-log-odds", "opa-near-copy-share", "opa-near-copy-free",
                    "opa-baseline-sd", "opa-baseline-sd-beside", "opa-listed-call", "opa-repeats", "opa-partial-value",
                    "opa-lacking-log-rise", "u-lead", "level-80", "level-95", "part-pooled", "family-llama",
                    "family-gemma", "class-confidentiality", "cp-ip", "cp-end"):
            self.assertIn(R.string_of(t["strings"][key]), text, key)
        g = self.analysis["runs"]["1"]["figures"]["266 items"]
        part = [x for x in ("llama", "gemma", "pooled") if g[x]["80"].get("formed")][0]
        p = g[part]["80"]
        word = R.string_of(t["strings"]["family-" + part if part != "pooled" else "part-pooled"])
        row = [x for x in text.split("\n") if x.startswith(R.string_of(t["strings"]["opa-266"]))
               and "; %s: " % word in x][0]
        self.assertIn(R.fig(p["estimate"]), row)
        self.assertIn("80 per cent: %s to %s" % (R.fig(p["low"]), R.fig(p["high"])), row)
        a = copy.deepcopy(self.analysis)
        a["runs"]["1"]["figures"]["266 items"]["pooled"]["95"] = {"formed": False, "reason": "a reason unmapped"}
        with self.assertRaises(R.ReportRefusal):
            R.render(a, t, self.second, final=True)
        a["runs"]["1"]["figures"]["266 items"]["pooled"]["95"] = {
            "formed": False, "reason": "both families' sample variances are nought"}
        text, _ = R.render(a, t, self.second, final=True)
        self.assertIn("95 per cent: not formed (whose families' sample variances are both nought)", text)

    def test_deviation_kinds_and_cells_from_the_template(self):
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        a["runs"]["1"]["deviation counts"] = {"deviation_by_kind": {"job run again": 2},
                                              "deviation_by_cell": {"job run again|llama|3|external": 2},
                                              "nonfinite_by_arm_family": {"external|gemma": 1}}
        text, _ = R.render(a, t, self.second, final=True)
        self.assertIn("- SIGNED-run-word 1: SIGNED-event-run-again: 2", text)
        self.assertIn("- SIGNED-event-run-again; Llama 3.2 1B 3; SIGNED-label-arm-external: 2", text)
        self.assertIn("A job whose training loss becomes non-finite", text)
        a["runs"]["1"]["deviation counts"]["deviation_by_kind"] = {"a kind no code writes": 1}
        with self.assertRaises(R.ReportRefusal):
            R.render(a, t, self.second, final=True)

    def test_futility_hash_in_a_two_run_report(self):
        # Item 11 (line 293): the futility record is named in every report whose analysis carries it.
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        a["futility"] = {"proceeds": True, "sha256": "ab" * 32}
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertIn("SIGNED-futility-line: " + "ab" * 32, text)
        self.assertNotIn("SIGNED-futility-stop", text)
        # Pass V, E1377 (5): a futility record sealed afresh that would not proceed prints line 350's words on the
        # fresh seal, never futility-stop's statement that the second run was not trained
        a["unit"] = dict(a.get("unit") or {}, **{"futility stopped": True, "futility stopped after repair": True})
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertIn("where a repair follows the second run's checks, the first run's checks and calls are computed "
                      "again with the repaired code and sealed afresh", text)
        self.assertNotIn("SIGNED-futility-stop", text)

    def test_touched_blocks_left_out_line(self):
        # Item 8 (line 370): the labelled leave-out reading beside the verdict.
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        p15 = copy.deepcopy(a["runs"]["1"]["P15"])
        a["runs"]["1"]["figures"]["P15 touched blocks left out"] = {
            "blocks left out": [["llama", 2]], "blocks kept": {"llama": 2, "gemma": 3}, "P15": p15}
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertIn("labelled, the same rule with the blocks that hold the touched part left out whole "
                      "SIGNED-run-word 1: ", text)
        self.assertIn("- SIGNED-touched-blocks-lead: Llama 3.2 1B 2", text)

    def test_stop_report(self):
        # Item 10: a stage's stop before any record renders NOT EVALUABLE with the stage's own case.
        t = stand_ins(self.template)
        for rule, key in sorted(R.STOP_RULE_KEYS.items()):
            stop = {"state": "stopped by a registered rule", "why": "words of the orchestrator", "mark": "NOT EVALUABLE",
                    "rule": rule, "time": STAMP}
            text, ph = R.render_stop(stop, t, final=True)
            self.assertIn("- SIGNED-%s" % key, text)
            self.assertIn("SIGNED-mark-lead: NOT EVALUABLE", text)
            self.assertIn("SIGNED-date: 2027-02-03", text)
            self.assertNotIn("words of the orchestrator", text)
        with self.assertRaises(R.ReportRefusal):
            R.render_stop(dict(stop, rule="line 999"), t)
        with self.assertRaises(R.ReportRefusal):
            R.render_stop(dict(stop, mark="REFUTED"), t)
        self.assertEqual(R.check_template(R.load_template(), TEXT), [])

    def test_rules_word_beside_not_evaluable(self):
        t = stand_ins(self.template)
        a = copy.deepcopy(self.analysis)
        a["mark"] = {"mark": "NOT EVALUABLE", "rule's word": "SUPPORTED",
                     "reasons": ["P15's literature is not engaged when P15 is scored"], "calls": {}}
        a["Law IV"] = "UNDER TEST"
        text, _ = R.render(a, t, second_like(a), final=True)
        self.assertIn("NOT EVALUABLE SUPPORTED (SIGNED-rules-word-label)", text)
        self.assertIn("SIGNED-ne-literature", text)

    def test_pass_m_worlds_render_final(self):
        # Every made-up world of pass M renders final with the signed words: no marker, the world's own strings
        # printed, and the template's 19 registered strings still byte for byte on their lines.
        self.assertEqual(R.check_template(self.template, TEXT), [])
        all_worlds = worlds(self.analysis)
        self.assertEqual(len(all_worlds), 17)                    # pass V: futility-resealed
        for name, (a, keys) in sorted(all_worlds.items()):
            with self.subTest(world=name):
                text, ph = R.render(a, self.template, second_like(a), final=True)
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
                if name == "futility-resealed":
                    self.assertNotIn(self.s("futility-stop"), text)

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
