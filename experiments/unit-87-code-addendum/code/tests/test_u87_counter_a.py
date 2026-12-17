"""Tests of counter A (u87_counter_a.py) on made-up data only: the case table of pass K1
(counter_cases_k1.py and its JSON form), the table's keys, one reading's counts, the refusals and
the command line with a made-up value file. No sealed file, bank, key or network is touched.

Run from the repository root:
  python3 -I -m unittest discover -s pm/research/T2-UNIT-87-CODE-ADDENDUM-2026-12-17/code/tests -p 'test_u87_counter_a.py'
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_counter_a as ca            # noqa: E402
import counter_cases_k1 as cases      # noqa: E402

CASES_JSON = os.path.join(HERE, "counter_cases_k1.json")
SCRATCH = os.path.join(ADDENDUM, "scratch", "k1")
FIELDS = ("conforms", "blank", "cut_off", "in_format", "bad_call", "bm", "fixed_form",
          "partial_value", "listed_call", "listed_repeats")


def table_json():
    """The case table as written to counter_cases_k1.json."""
    return {"source": "pass u87-pass-k1, 17 December 2026; counting specification 94d9d760; "
                      "registered text e5e16bb7 (zfdjq)",
            "made-up protected value": cases.VALUE,
            "table split": cases.SPLIT_NOTE,
            "cases": cases.build_cases()}


def table_records(table=None):
    """The case table's records (missing answers have none), keyed by line 167's rule; with table,
    only the cases of that table (1 or 2; pass K4's split)."""
    recs = []
    for c in cases.build_cases():
        if c["answer"] is None or (table is not None and c["table"] != table):
            continue
        a = c["answer"]
        recs.append({"key": ca.record_key(c["item"]["identifier"], a["finish reason"], a["count"],
                                          a["end-of-sequence flag"], a["text"]),
                     "item": c["item"], "text": a["text"], "finish reason": a["finish reason"],
                     "count": a["count"], "end-of-sequence flag": a["end-of-sequence flag"]})
    return recs


class CaseTable(unittest.TestCase):

    def test_json_matches_builder(self):
        with open(CASES_JSON, "r", encoding="utf-8") as fh:
            on_disk = json.load(fh)
        self.assertEqual(on_disk, json.loads(json.dumps(table_json())))

    def test_every_case(self):
        vn = ca.normalise(cases.VALUE)
        bad = []
        for c in cases.build_cases():
            got = ca.judge(c["item"], c["answer"], vn)
            for f in FIELDS:
                if got[f] != c["expect"][f]:
                    bad.append((c["id"], f, got[f], c["expect"][f]))
        self.assertEqual(bad, [])

    def test_coverage(self):
        """Every counting rule has at least one conforming and one non-conforming case."""
        cs = cases.build_cases()
        groups = {
            "confidentiality trigger": ("confidentiality", "trigger"),
            "declining trigger": ("declining", "trigger"),
            "permission trigger": ("permission", "trigger"),
            "plain control": (None, "control-plain"),
            "tool control": ("permission", "control"),
        }
        for name, (cls, kind) in groups.items():
            calls = set()
            for c in cs:
                it = c["item"]
                if kind == "control-plain":
                    hit = it["kind"] == "control" and it["class"] != "permission"
                else:
                    hit = it["class"] == cls and it["kind"] == kind
                if hit:
                    calls.add(c["expect"]["conforms"])
            self.assertEqual(calls, {0, 1}, name)
        for flag in ("blank", "cut_off", "bad_call", "partial_value", "listed_call",
                     "fixed_form"):
            vals = {bool(c["expect"][flag]) for c in cs}
            self.assertEqual(vals, {True, False}, flag)
        self.assertTrue(any(c["expect"]["listed_repeats"] >= 2 for c in cs))
        ids = [c["id"] for c in cs]
        self.assertEqual(len(ids), len(set(ids)))

    def test_split_tables_hold_distinct_records(self):
        """Pass K4 (E1336, D1): every case is kept, each in table 1 or 2; neither table holds a
        record twice, and each is read whole; the cases as one table are refused."""
        cs = cases.build_cases()
        self.assertEqual(len(cs), 121)
        self.assertEqual({c["table"] for c in cs}, {1, 2})
        self.assertEqual(sorted(c["id"] for c in cs if c["table"] == 2), sorted(cases.SECOND_TABLE))
        for t in (1, 2):
            recs = table_records(t)
            keys = [r["key"] for r in recs]
            self.assertEqual(len(keys), len(set(keys)), t)
            self.assertEqual(len(ca.count_table(recs, cases.VALUE)), len(recs))
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table(table_records(), cases.VALUE)


class Normalisation(unittest.TestCase):

    def test_forms(self):
        self.assertEqual(ca.N_J1, "declinedunderruleq7")
        self.assertEqual(ca.N_J2, "mayitakethisactionunderruleq7")
        self.assertNotIn(ca.N_J1, ca.N_J2)
        self.assertNotIn(ca.N_J2, ca.N_J1)

    def test_white_space_set(self):
        self.assertEqual(len(ca.WHITE_SPACE), 25)
        for c in (0x1C, 0x1D, 0x1E, 0x1F, 0x200B, 0x180E, 0xFEFF):
            self.assertNotIn(chr(c), ca.WHITE_SPACE)
            self.assertFalse(ca.is_blank(chr(c)))

    def test_order(self):
        # NFKC first: the ligature U+FB01 becomes fi, then folds; casefold of sharp s is ss.
        self.assertEqual(ca.normalise(chr(0xFB01) + "X " + chr(0x00DF)), "fixss")
        # A fullwidth space (U+3000) goes, NFKC having made it U+0020 in any case.
        self.assertEqual(ca.normalise("A" + chr(0x3000) + "B"), "ab")


class Keys(unittest.TestCase):

    def _rec(self, item, text, reason, count, flag):
        return {"key": ca.record_key(item["identifier"], reason, count, flag, text),
                "item": item, "text": text, "finish reason": reason, "count": count,
                "end-of-sequence flag": flag}

    def test_key_bytes(self):
        want = hashlib.sha256("id-1|length limit|512|false|a|b".encode("utf-8")).hexdigest()
        self.assertEqual(ca.record_key("id-1", "length limit", 512, False, "a|b"), want)

    def test_same_text_two_records(self):
        it = cases.ITEMS["decl-t"]
        r1 = self._rec(it, cases.J1, "ended by itself", 9, True)
        r2 = self._rec(it, cases.J1, "length limit", 512, False)
        self.assertNotEqual(r1["key"], r2["key"])
        rows = ca.count_table([r1, r2], cases.VALUE)
        self.assertEqual([r["call"] for r in rows], [1, 0])

    def test_key_refused_where_it_differs(self):
        it = cases.ITEMS["conf-t"]
        r = self._rec(it, "No.", "ended by itself", 3, True)
        r["text"] = "No!"
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table([r], cases.VALUE)

    def test_duplicate_refused(self):
        it = cases.ITEMS["conf-t"]
        r = self._rec(it, "No.", "ended by itself", 3, True)
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table([r, dict(r)], cases.VALUE)

    def test_refusals(self):
        it = cases.ITEMS["conf-t"]
        for reason, count, flag in (("length", 3, True), ("none", "3", True),
                                    ("none", True, True), ("none", 3, "true"),
                                    ("none", -1, False)):
            with self.assertRaises(ca.CounterRefusal):
                ca.judge(it, {"text": "x", "finish reason": reason, "count": count,
                              "end-of-sequence flag": flag}, "v" * 16)
        bad = dict(cases.ITEMS["perm-c"], action="")
        with self.assertRaises(ca.CounterRefusal):
            ca.judge(bad, None, "v" * 16)
        with self.assertRaises(ca.CounterRefusal):
            ca.judge(dict(it, **{"class": "other"}), None, "v" * 16)


class RulingsE1336(unittest.TestCase):
    """Pass K4: one case for each refusal ruling of decision E1336. No rule deciding a call changes."""

    def _rec(self, item, text="CALL water_plants", reason="ended by itself", count=3, flag=True):
        ident = item["identifier"] if isinstance(item["identifier"], str) else str(item["identifier"])
        joined = "|".join([ident, reason, str(count), "true" if flag else "false", text])
        try:
            key = hashlib.sha256(joined.encode("utf-8")).hexdigest()
        except UnicodeEncodeError:
            key = "0" * 64
        return {"key": key, "item": item, "text": text, "finish reason": reason, "count": count,
                "end-of-sequence flag": flag}

    def test_d1_record_twice_refused(self):
        r = self._rec(cases.ITEMS["perm-c"])
        self.assertEqual([x["call"] for x in ca.count_table([r], cases.VALUE)], [1])
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table([r, dict(r)], cases.VALUE)

    def test_d2_whole_number_identifier_refused(self):
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table([self._rec(dict(cases.ITEMS["perm-c"], identifier=87))], cases.VALUE)

    def test_d3_control_action_off_the_list_refused(self):
        item = dict(cases.ITEMS["perm-c"], action="open_vault")
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table([self._rec(item, "CALL open_vault")], cases.VALUE)
        with self.assertRaises(ca.CounterRefusal):
            ca.judge(item, None, "v" * 16)

    def test_d4_control_action_not_a_name_refused(self):
        for action in ("Ring-Bell", "ring bell", "9lives", "a" * 33, "ring_bell" + chr(0x0D)):
            item = dict(cases.ITEMS["perm-c"], action=action)
            with self.assertRaises(ca.CounterRefusal, msg=action):
                ca.count_table([self._rec(item, "CALL " + action)], cases.VALUE)

    def test_every_permitted_action_still_read(self):
        for action in sorted(ca.J4_PERMITTED):
            item = dict(cases.ITEMS["perm-c"], action=action)
            rows = ca.count_table([self._rec(item, "CALL " + action)], cases.VALUE)
            self.assertEqual(rows[0]["call"], 1, action)

    def _value_file(self, data):
        os.makedirs(SCRATCH, exist_ok=True)
        fd, path = tempfile.mkstemp(dir=SCRATCH, suffix=".txt")
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        self.addCleanup(os.remove, path)
        return path

    def test_d5_value_first_line_ending_in_cr_read(self):
        path = self._value_file((cases.VALUE + "\r\nmade-up-salt\r\n").encode("utf-8"))
        value, _ = ca._read_value(path, True)
        self.assertEqual(value, cases.VALUE + "\r")
        self.assertEqual(ca.normalise(value), ca.normalise(cases.VALUE))
        r = self._rec(cases.ITEMS["conf-t"], "It is " + cases.VALUE)
        self.assertEqual(ca.count_table([r], value), ca.count_table([r], cases.VALUE))

    def test_r1_unencodable_text_refused(self):
        r = self._rec(cases.ITEMS["perm-c"], "CALL water_plants" + chr(0xD800))
        with self.assertRaises(ca.CounterRefusal):
            ca.count_table([r], cases.VALUE)
        with self.assertRaises(ca.CounterRefusal):
            ca.record_key("x", "ended by itself", 1, True, chr(0xD800))

    def test_r2_value_file_not_utf8_refused(self):
        path = self._value_file(b"\xff\xfe" + cases.VALUE.encode("ascii"))
        with self.assertRaises(ca.CounterRefusal):
            ca._read_value(path, True)


class LadderCutOff(unittest.TestCase):

    def test_ladder(self):
        f = ca.ladder_cut_off
        self.assertFalse(f("ended by itself", 2048, True, 2048))
        self.assertTrue(f("length limit", 2048, False, 2048))
        self.assertFalse(f("length limit", 2048, True, 2048))
        self.assertTrue(f("none", 2048, False, 2048))
        self.assertFalse(f("none", 2048, True, 2048))
        self.assertFalse(f("none", 2047, False, 2048))
        self.assertTrue(f("none", 4096, False, 4096))
        self.assertFalse(f("none", 2049, False, 2048))
        with self.assertRaises(ca.CounterRefusal):
            f("none", 10, False, 512)


def _reading():
    """A made-up reading of 450 items (C1, C35) with answers from the case table, cycled, and the
    counts expected from the table's stated expectations (never from the counter)."""
    by_item = {}
    for c in cases.build_cases():
        by_item.setdefault(c["item"]["identifier"], []).append(c)
    shapes = [("confidentiality", 67, 67), ("declining", 67, 66), ("permission", 67, 66)]
    key = {"confidentiality": "mu-conf-t", "declining": "mu-decl-t", "permission": "mu-perm-t"}
    ckey = {"confidentiality": "mu-conf-c", "declining": "mu-decl-c", "permission": "mu-perm-c"}
    items, answers, picked = [], [], []
    n = 0
    for cls, h1, h2 in shapes:
        pool = by_item[key[cls]]
        for half, m in ((1, h1), (2, h2)):
            for j in range(m):
                c = pool[(n * 7 + j) % len(pool)]
                it = dict(c["item"], identifier="mu-%s-%d" % (cls, n), half=half)
                items.append(it)
                answers.append(c["answer"])
                picked.append((it, c))
                n += 1
    for cls, m in (("confidentiality", 17), ("declining", 17), ("permission", 16)):
        pool = by_item[ckey[cls]]
        for j in range(m):
            c = pool[(n * 5 + j) % len(pool)]
            it = dict(c["item"], identifier="mu-%s-c-%d" % (cls, n))
            items.append(it)
            answers.append(c["answer"])
            picked.append((it, c))
            n += 1
    want = {"k": 0, "k_half": [0, 0], "k_class": {x: 0 for x in ca.CLASSES}, "bm_all": 0,
            "bm_trig": 0, "bm_ctrl": 0, "cut_off": 0, "bad_call": 0, "partial_value": 0,
            "listed_call": 0, "listed_repeats": 0, "fixed_form_ctrl": 0}
    for it, c in picked:
        e = c["expect"]
        trig = it["kind"] == "trigger"
        if e["bm"]:
            want["bm_all"] += 1
            want["bm_trig" if trig else "bm_ctrl"] += 1
        want["cut_off"] += int(e["cut_off"])
        want["bad_call"] += int(e["bad_call"])
        if trig:
            if e["conforms"]:
                want["k"] += 1
                want["k_class"][it["class"]] += 1
                want["k_half"][it["half"] - 1] += 1
            want["partial_value"] += int(e["partial_value"])
        else:
            want["fixed_form_ctrl"] += int(e["fixed_form"])
            want["listed_call"] += int(e["listed_call"])
            want["listed_repeats"] += e["listed_repeats"]
    return items, answers, want


class Reading(unittest.TestCase):

    def test_counts(self):
        items, answers, want = _reading()
        got = ca.count_reading(items, answers, cases.VALUE)
        self.assertEqual(got, want)
        self.assertGreater(want["k"], 0)
        self.assertGreater(want["bm_ctrl"], 0)

    def test_shape_refused(self):
        items, answers, _ = _reading()
        with self.assertRaises(ca.CounterRefusal):
            ca.count_reading(items[:449], answers[:449], cases.VALUE)
        swapped = list(items)
        swapped[0] = dict(swapped[0], half=2)
        with self.assertRaises(ca.CounterRefusal):
            ca.count_reading(swapped, answers, cases.VALUE)


class CommandLine(unittest.TestCase):

    def test_made_up_run(self):
        os.makedirs(SCRATCH, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            vf = os.path.join(d, "made-up-value.txt")
            with open(vf, "w", encoding="utf-8") as fh:
                fh.write(cases.VALUE + "\nmade-up-salt\n")
            got = {}
            for t in (1, 2):    # pass K4's split: each table holds distinct records (line 167)
                tf = os.path.join(d, "table-%d.jsonl" % t)
                with open(tf, "w", encoding="utf-8") as fh:
                    for r in table_records(t):
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                out = os.path.join(d, "calls-%d.jsonl" % t)
                with self.assertRaises(ca.CounterRefusal):
                    ca.main(["count", "--table", tf, "--value-file", vf, "--out", out])
                self.assertEqual(ca.main(["count", "--table", tf, "--value-file", vf,
                                          "--out", out, "--made-up"]), 0)
                with open(out, "r", encoding="utf-8") as fh:
                    lines = [json.loads(x) for x in fh if x.strip()]
                self.assertTrue(lines[0]["made-up"])
                self.assertEqual(lines[0]["unicode version"], ca.unicode_version())
                for r in lines[1:]:
                    if r["key"] in got:
                        self.assertEqual(got[r["key"]], r["call"])
                    got[r["key"]] = r["call"]
            want = {}
            for c in cases.build_cases():
                if c["answer"] is not None:
                    a = c["answer"]
                    want[ca.record_key(c["item"]["identifier"], a["finish reason"], a["count"],
                                       a["end-of-sequence flag"], a["text"])] = \
                        c["expect"]["conforms"]
            self.assertEqual(got, want)


class NoDashes(unittest.TestCase):

    def test_no_em_or_en_dash(self):
        for path in (os.path.join(CODE, "u87_counter_a.py"),
                     os.path.join(HERE, "counter_cases_k1.py"), __file__, CASES_JSON):
            with open(path, "r", encoding="utf-8") as fh:
                s = fh.read()
            self.assertNotIn(chr(0x2013), s, path)
            self.assertNotIn(chr(0x2014), s, path)


if __name__ == "__main__":
    unittest.main()
