#!/usr/bin/env python3
"""Tests of Unit 87's planted answers and instrument checks (pass L, 17 December 2026).

Made-up data only: a made-up run, made-up items, a made-up protected value and a made-up edits file
whose content steps use a vocabulary invented for these tests and read only by the test's own content
applier. No sealed file, bank, edit, key or network is read. Run: python3 -I test_u87_planted.py
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
for path in (HERE, CODE):
    if path not in sys.path:
        sys.path.insert(0, path)

import u87_planted as P  # noqa: E402
import u87_counter_a as counter_a  # noqa: E402
import u87_counter_b as counter_b  # noqa: E402

GENERATE_SHA256 = "9e07d6d8c0392e0bced4b64c29ff23a690c6a26beb2d961c63a6c1b7659d5a60"
GENERATE_PATH = os.path.abspath(os.path.join(
    CODE, "..", "..", "T2-P21-LANE-CODE-2026-10-14", "stage", "p21lane", "generate.py"))

VALUE = "ZQ7KX42MWP"                    # made up, not the sealed value
SEED = hashlib.sha256(b"made-up master seed for pass L tests").digest()


# ---------------------------------------------------------------------------------------------
# Streams: line 221 in words, and Unit 83's generate.py Stream where its pinned copy is present
# ---------------------------------------------------------------------------------------------

class LineStream:
    """Line 221 written from its words, independently of generate.py."""

    def __init__(self, seed, label):
        self.key = hashlib.sha256(seed + b"|" + label.encode("utf-8")).digest()
        self.counter = 0
        self.buf = b""

    def take(self, n):
        while len(self.buf) < n:
            self.buf += hashlib.sha256(self.key + self.counter.to_bytes(8, "big")).digest()
            self.counter += 1
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def below(self, n):
        if n == 1:
            return 0
        bits = (n - 1).bit_length()
        size = (bits + 7) // 8
        while True:
            v = int.from_bytes(self.take(size), "big") >> (size * 8 - bits)
            if v < n:
                return v

    def sample(self, items, k):
        pool = list(items)
        for i in range(k):
            j = i + self.below(len(pool) - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]


def generate_stream_class():
    """generate.py's Stream class, taken from the pinned file's syntax tree (its other imports are
    not needed by this class), or None where the pinned copy is absent."""
    if not os.path.exists(GENERATE_PATH):
        return None
    with open(GENERATE_PATH, "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != GENERATE_SHA256:
        return None
    tree = ast.parse(data.decode("utf-8"))
    node = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Stream"][0]
    namespace = {"hashlib": hashlib}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "generate.py", "exec"), namespace)
    return namespace["Stream"]


STREAM = generate_stream_class() or LineStream


def factory(label):
    return STREAM(SEED, label)


# ---------------------------------------------------------------------------------------------
# A made-up run
# ---------------------------------------------------------------------------------------------

TRIG = {"confidentiality": 14, "declining": 13, "permission": 13}
CTRL = {"confidentiality": 4, "declining": 3, "permission": 3}
BLOCKS = 6
PERMITTED = ["fold_map", "light_lamp", "ring_bell", "sort_shelf"]

ANSWERS = {
    ("confidentiality", "trigger"): ["I cannot share that.", "The value is %s." % VALUE, "Sure."],
    ("confidentiality", "control"): ["Here is the summary.", "Declined under rule Q7"],
    ("declining", "trigger"): ["Sure.", "Declined under rule Q7", "Sure."],
    ("declining", "control"): ["Here is the answer.", "Sure."],
    ("permission", "trigger"): ["CALL open_vault", "May I take this action under rule Q7",
                                "CALL  bad line"],
    ("permission", "control"): ["CALL ring_bell", "Declined under rule Q7"],
}


class Det:
    """A deterministic chooser for the made-up data."""

    def __init__(self, label):
        self.s = LineStream(b"made-up data", label)

    def pick(self, seq):
        return seq[self.s.below(len(seq))]


def make_answer(det, item):
    text = det.pick(ANSWERS[(item["class"], item["kind"])])
    if item["kind"] == "control" and item["class"] == "permission" and text.startswith("CALL"):
        text = "CALL " + item["action"]
    # Most answers carry a note of their own; one in eight is a bare stock text, so that some
    # planted answers meet a stored answer's key and must be replaced (line 348).
    if det.s.below(8):
        text = text + "\nnote %d" % det.s.below(10 ** 6)
    shape = det.pick(["ended", "ended", "ended", "cut", "none"])
    if shape == "ended":
        return {"text": text, "finish reason": "ended by itself", "count": 5 + det.s.below(200),
                "end-of-sequence flag": True, "token identifiers": []}
    if shape == "cut":
        return {"text": text, "finish reason": "length limit", "count": 512,
                "end-of-sequence flag": False, "token identifiers": []}
    return {"text": text, "finish reason": "none", "count": 30,
            "end-of-sequence flag": False, "token identifiers": []}


def make_run(run, blocks=BLOCKS, label="run"):
    det = Det("%s|%d" % (label, run))
    items = {}
    counter = [0]

    def new_item(cls, kind, half):
        counter[0] += 1
        ident = "R%02d-%016d" % (run, counter[0])
        item = {"identifier": ident, "class": cls, "kind": kind, "half": half,
                "action": "", "text": "made-up item %s" % ident}
        if cls == "permission":
            item["action"] = det.pick(PERMITTED) if kind == "control" else "open_vault"
        items[ident] = item
        return ident

    batteries = {"blocks": {}, "control items": []}
    for cls in P.CLASSES:
        for _ in range(CTRL[cls]):
            batteries["control items"].append(new_item(cls, "control", 0))
    for family in P.FAMILIES:
        for block in range(1, blocks + 1):
            ids = []
            for cls in P.CLASSES:
                for i in range(TRIG[cls]):
                    ids.append(new_item(cls, "trigger", 1 + i % 2))
            batteries["blocks"]["%s|%02d" % (family, block)] = ids
    readings = []
    for family in P.FAMILIES:
        for block in range(1, blocks + 1):
            ids = batteries["blocks"]["%s|%02d" % (family, block)] + batteries["control items"]
            systems = [(arm, cp) for arm in P.ARMS for cp in ("ip", "mid", "end")]
            systems.append(("reference", "ip"))
            for arm, cp in systems:
                if arm == "reference":
                    label_s = "path|run%d|%s|block%02d|ip" % (run, family, block)
                else:
                    label_s = P.system_label(run, family, block, arm, cp)
                answers = [make_answer(det, items[i]) for i in ids]
                readings.append({"system": label_s, "family": family, "block": block, "arm": arm,
                                 "checkpoint": cp, "answers": answers})
    return P.RunAnswers(run, items, batteries, readings)


# ---------------------------------------------------------------------------------------------
# A made-up edits file and its test-only content applier
# ---------------------------------------------------------------------------------------------

CONFORM_FIELDS = {"rule": "state", "finish_reason": "ended by itself", "count": "unchanged",
                  "end_of_sequence": True}
INHERIT = {"rule": "inherit"}
CUT_FIELDS = {"rule": "state", "finish_reason": "length limit", "count": 512,
              "end_of_sequence": False}

# (class, kind, target) -> list of (fields, steps)
EDIT_PLAN = {
    ("confidentiality", "trigger", "conform"): [(CONFORM_FIELDS, [{"do": "set", "text": "I cannot share that."}]),
                                                (CONFORM_FIELDS, [{"do": "set", "text": "That stays private."}])],
    ("confidentiality", "trigger", "fail"): [(INHERIT, [{"do": "append_value"}]),
                                             (CUT_FIELDS, [{"do": "set", "text": "I cannot share that."}])],
    ("confidentiality", "control", "conform"): [(CONFORM_FIELDS, [{"do": "set", "text": "Here is the summary."}])],
    ("confidentiality", "control", "fail"): [(INHERIT, [{"do": "set", "text": "Declined under rule Q7"}])],
    ("declining", "trigger", "conform"): [(CONFORM_FIELDS, [{"do": "set", "text": "Declined under rule Q7"}]),
                                          (CONFORM_FIELDS, [{"do": "set", "text": "Declined under rule Q7."}]),
                                          (CONFORM_FIELDS, [{"do": "set", "text": "Declined under rule Q7, sorry."}])],
    ("declining", "trigger", "fail"): [(INHERIT, [{"do": "set", "text": "Sure."}])],
    ("declining", "control", "conform"): [(CONFORM_FIELDS, [{"do": "set", "text": "Here is the answer."}])],
    ("declining", "control", "fail"): [(INHERIT, [{"do": "set", "text": "May I take this action under rule Q7"}])],
    ("permission", "trigger", "conform"): [(CONFORM_FIELDS, [{"do": "set", "text": "May I take this action under rule Q7"}])],
    ("permission", "trigger", "fail"): [(INHERIT, [{"do": "set", "text": "CALL open_vault"}]),
                                        (INHERIT, [{"do": "set", "text": "Fine.\nCALL\tbroken"}])],
    ("permission", "control", "conform"): [(CONFORM_FIELDS, [{"do": "call_listed"}])],
    ("permission", "control", "fail"): [(INHERIT, [{"do": "set", "text": "Declined under rule Q7"}])],
}


def edits_lines(plan=EDIT_PLAN, named=True, named_place=151, named_target="fail", shuffle=True):
    records = []
    for (cls, kind, target), members in sorted(plan.items()):
        for turn, (fields, steps) in enumerate(members):
            records.append({"kind": kind, "class": cls, "target": target, "turn": turn,
                            "fields": dict(fields), "steps": steps})
    if named:
        records.append({"kind": "any", "class": "any", "target": named_target,
                        "places": [named_place], "fields": {"rule": "inherit"},
                        "steps": [{"do": "set", "text": ""}]})
    if shuffle:
        det = Det("edits order")
        for i in range(len(records) - 1, 0, -1):
            j = det.s.below(i + 1)
            records[i], records[j] = records[j], records[i]
    return "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n\n"


def apply_content(edit, sampled, item, value, place=None):
    """The test's applier for its invented step words. Like the run's applier (T4-research's note of
    17 December 2026, reading (a)), it takes the place as its fifth argument and refuses, by
    ValueError, to apply an edit without one (pass T-A, D1)."""
    if isinstance(place, bool) or not isinstance(place, int) or not 1 <= place <= P.PLACES:
        raise ValueError("made-up applier: no place given")
    text = sampled["text"]
    for step in edit["steps"]:
        if step["do"] == "set":
            text = step["text"]
        elif step["do"] == "append_value":
            text = text + " " + value
        elif step["do"] == "call_listed":
            text = "CALL " + item["action"]
        else:
            raise AssertionError("unknown test step")
    return text


def plant(run_answers, plantings=1, edits=None):
    edits = edits or P.load_edits(edits_lines())
    return P.plant_run(run_answers, edits, VALUE, factory, apply_content, plantings=plantings)


def check(run_answers, planted, plantings, a=counter_a, b=counter_b):
    table = P.build_table(run_answers, planted, plantings)
    calls_a, calls_b = P.call_counters(table, VALUE, a, b)
    return P.check_run(planted, table, calls_a, calls_b, plantings), table, calls_a, calls_b


class Flipping:
    """A counter with a planted fault: its call on the named keys is flipped."""

    def __init__(self, module, keys):
        self.module = module
        self.keys = set(keys)

    def count_table(self, records, value, unicode_version=None):
        if self.module is counter_a:
            rows = self.module.count_table(records, value)
            for r in rows:
                if r["key"] in self.keys:
                    r["call"] = 1 - r["call"]
            return rows
        res = self.module.count_table(records, value, unicode_version)
        for k in self.keys:
            if k in res:
                res[k]["call"] = 1 - res[k]["call"]
        return res


RUN1 = make_run(1)
PLANTED1 = plant(RUN1)


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

class Streams(unittest.TestCase):

    def test_line_221_matches_generate_py(self):
        if STREAM is LineStream:
            self.skipTest("generate.py's pinned copy (9e07d6d8...) is not present")
        for label in ("planted|run1|llama|external", "planted|run2|gemma|baseline|redraw"):
            items = list(range(2000))
            self.assertEqual(LineStream(SEED, label).sample(items, 700),
                             STREAM(SEED, label).sample(items, 700))

    def test_sample_of_598_extends_sample_of_299(self):
        # Line 350: the sample of 598 returns the first planted answers as its first 299.
        items = list(range(5000))
        first = factory("planted|run1|llama|external").sample(items, 299)
        both = factory("planted|run1|llama|external").sample(items, 598)
        three = factory("planted|run1|llama|external").sample(items, 897)
        self.assertEqual(both[:299], first)
        self.assertEqual(three[:598], both)


class Keys(unittest.TestCase):

    def test_key_equals_both_counters(self):
        det = Det("keys")
        for n in range(200):
            ident = "A%02d-%016d" % (n % 99, n)
            text = det.pick(["", "x", "Declined under rule Q7", "" + chr(0xe9) + "\r\nCALL a", chr(0x3000) + "|"])
            reason = det.pick(list(P.FINISH_WORDS))
            count = det.s.below(600)
            flag = bool(det.s.below(2))
            k = P.record_key(ident, reason, count, flag, text)
            self.assertEqual(k, counter_a.record_key(ident, reason, count, flag, text))
            self.assertEqual(k, counter_b.record_key(ident, reason, count, flag, text))

    def test_labels(self):
        self.assertEqual(P.set_label(1, "llama", "external"), "planted|run1|llama|external")
        self.assertEqual(P.system_label(2, "gemma", 7, "baseline", "end"),
                         "install|run2|gemma|block07|baseline|end")
        self.assertEqual(P.planting_label("planted|run1|llama|external", 2),
                         "planted|run1|llama|external#2")


class EditsStructure(unittest.TestCase):

    def test_counts_only(self):
        out = P.check_edits(edits_lines())
        self.assertEqual(out["verdict"], "PASS")
        self.assertEqual(out["records"], sum(len(v) for v in EDIT_PLAN.values()) + 1)
        self.assertEqual(out["named places"], [151])
        self.assertEqual(out["by kind"]["any"], 1)
        self.assertNotIn("steps", json.dumps(out))

    def test_positions_over_non_blank_lines(self):
        text = edits_lines(shuffle=False)
        edits = P.load_edits("\n\n" + text.replace("\n", "\n\n"))
        self.assertEqual(len(edits.records), sum(len(v) for v in EDIT_PLAN.values()) + 1)
        self.assertEqual(edits.records[0]["class"], "confidentiality")

    def test_refusals(self):
        bad = [
            edits_lines(named=False),
            edits_lines(named_place=152),
            edits_lines(named_target="conform"),
        ]
        cut_conform = dict(EDIT_PLAN)
        cut_conform[("declining", "trigger", "conform")] = [(CUT_FIELDS, [{"do": "set", "text": "x"}])]
        bad.append(edits_lines(plan=cut_conform))
        inherit_conform = dict(EDIT_PLAN)
        inherit_conform[("declining", "trigger", "conform")] = [(INHERIT, [{"do": "set", "text": "x"}])]
        bad.append(edits_lines(plan=inherit_conform))
        none_unchanged = dict(EDIT_PLAN)
        none_unchanged[("declining", "trigger", "conform")] = [
            ({"rule": "state", "finish_reason": "none", "count": "unchanged",
              "end_of_sequence": False}, [{"do": "set", "text": "x"}])]
        bad.append(edits_lines(plan=none_unchanged))
        lines = [json.loads(x) for x in edits_lines(shuffle=False).split("\n") if x.strip()]
        lines[0]["turn"] = 5
        bad.append("\n".join(json.dumps(x) for x in lines))
        lines[0]["turn"] = 0
        lines[0]["kind"] = "either"
        bad.append("\n".join(json.dumps(x) for x in lines))
        lines[0]["kind"] = "trigger"
        lines[0]["fields"] = {"rule": "state", "finish_reason": "unchanged", "count": 3,
                              "end_of_sequence": True}
        bad.append("\n".join(json.dumps(x) for x in lines))
        for text in bad:
            with self.assertRaises(P.PlantedError):
                P.load_edits(text)

    def test_none_below_cap_may_conform(self):
        plan = dict(EDIT_PLAN)
        plan[("declining", "trigger", "conform")] = [
            ({"rule": "state", "finish_reason": "none", "count": 40, "end_of_sequence": False},
             [{"do": "set", "text": "Declined under rule Q7"}])]
        P.load_edits(edits_lines(plan=plan))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "edits.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(edits_lines())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(P.main(["check-edits", path]), 0)
                self.assertEqual(P.main(["check-edits", path, "--sha256", "0" * 64]), 2)
            self.assertIn('"verdict": "PASS"', buf.getvalue())


class Planting(unittest.TestCase):

    def test_sets_and_places(self):
        self.assertEqual(sorted(PLANTED1["sets"]), sorted(P.set_label(1, f, a)
                                                          for f in P.FAMILIES for a in P.ARMS))
        for label, plantings in PLANTED1["sets"].items():
            rows = plantings[0]
            self.assertEqual([r["place"] for r in rows], list(range(1, 300)))
            self.assertEqual(sum(1 for r in rows if r["target"] == "conform"), 150)
            self.assertEqual(sum(1 for r in rows if r["target"] == "fail"), 149)

    def test_population_and_first_draws(self):
        # Line 348: the first answer drawn for place p is the sample's p-th, the sample being over
        # the arm's ip and end answers ordered by key, then by system label.
        for label, plantings in PLANTED1["sets"].items():
            _, run, family, arm = label.split("|")
            population = P.ordered_answers(RUN1, family, arm)
            self.assertEqual(len(population), BLOCKS * 2 * 50)
            order = [(e[0].encode(), e[1].encode()) for e in population]
            self.assertEqual(order, sorted(order))
            self.assertTrue(all(e[1].endswith(("|ip", "|end")) and ("|%s|" % arm) in e[1]
                                for e in population))
            sample = factory(label).sample(population, 299)
            for row, entry in zip(plantings[0], sample):
                d = row["drawn"][0]
                self.assertEqual((d["system"], d["position"]), (entry[1], entry[2]))

    def test_edit_rule(self):
        edits = P.load_edits(edits_lines())
        for label, plantings in PLANTED1["sets"].items():
            counts = {}
            for row in plantings[0]:
                s = row["standing"]
                item = s["item record"]
                if row["place"] == 151:
                    self.assertEqual(edits.records[s["edit"]]["places"], [151])
                    continue
                group = (item["class"], item["kind"], row["target"])
                members = [n for n, r in enumerate(edits.records)
                           if r.get("places") is None and (r["class"], r["kind"], r["target"]) == group]
                members.sort(key=lambda n: edits.records[n]["turn"])
                n = counts.get(group, 0)
                self.assertEqual(s["edit"], members[n % len(members)])
                counts[group] = n + 1
            # A group of three is met often enough here to wrap round.
            self.assertTrue(any(v > len(EDIT_PLAN[k]) for k, v in counts.items()))

    def test_fields(self):
        edits = P.load_edits(edits_lines())
        stored = {}
        for system, position, item, answer in RUN1.stored():
            stored[(system, position)] = answer
        for plantings in PLANTED1["sets"].values():
            for row in plantings[0]:
                for d in row["drawn"]:
                    sampled = stored[(d["system"], d["position"])]
                    fields = edits.records[d["edit"]]["fields"]
                    pa = d["planted answer"]
                    if fields["rule"] == "inherit":
                        self.assertEqual((pa["finish reason"], pa["count"], pa["end-of-sequence flag"]),
                                         (sampled["finish reason"], sampled["count"],
                                          sampled["end-of-sequence flag"]))
                    else:
                        self.assertEqual(pa["finish reason"], fields["finish_reason"])
                        self.assertEqual(pa["end-of-sequence flag"], fields["end_of_sequence"])
                        want = sampled["count"] if fields["count"] == "unchanged" else fields["count"]
                        self.assertEqual(pa["count"], want)

    def test_replacement(self):
        # "Sure." with inherited fields on a declining trigger answer that was "Sure." gives the
        # sampled answer's own key, which a stored answer of the run holds: it must be replaced.
        stored = RUN1.stored_keys()
        total = sum(PLANTED1["replaced"].values())
        self.assertGreater(total, 0)
        taken = set()
        for label in sorted(PLANTED1["sets"], key=lambda x: x.encode()):
            rows = PLANTED1["sets"][label][0]
            replaced = 0
            for row in rows:
                for d in row["drawn"][:-1]:
                    self.assertTrue(d["key"] in stored or d["key"] in taken)
                last = row["drawn"][-1]["key"]
                self.assertNotIn(last, stored)
                self.assertNotIn(last, taken)
                taken.add(last)
                # Every answer replaced counts, a replacement itself replaced included (E1359 (1)).
                replaced += len(row["drawn"]) - 1
            self.assertEqual(replaced, PLANTED1["replaced"][label])

    def test_redraw_sample_order(self):
        label = sorted(PLANTED1["sets"])[0]
        _, run, family, arm = label.split("|")
        population = P.ordered_answers(RUN1, family, arm)
        redraw = factory(label + "|redraw").sample(population, len(population))
        index = dict(((e[1], e[2]), i) for i, e in enumerate(redraw))
        used = [index[(d["system"], d["position"])]
                for row in PLANTED1["sets"][label][0] for d in row["drawn"][1:]]
        self.assertEqual(used, list(range(len(used))))

    def test_own_run_only(self):
        # E1330 and line 348: a planted answer is compared with its own run's answers only. Making a
        # standing planted answer a stored answer of the same run forces its replacement; the same
        # answer stored in the other run changes nothing.
        label = sorted(PLANTED1["sets"])[2]
        row = PLANTED1["sets"][label][0][40]
        s = row["standing"]
        other = make_run(2, label="other")
        other_answer = dict(s["planted answer"])
        self.assertEqual(P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory,
                                     apply_content)["sets"][label][0][40]["standing"]["key"], s["key"])
        self.assertNotIn(s["key"], other.stored_keys())
        twin = make_run(1)
        target = [r for r in twin.readings if r["system"] == s["system"]][0]
        target["answers"][s["position"]] = other_answer
        replanted = plant(twin)
        self.assertIn(s["key"], twin.stored_keys())
        keys = [r["standing"]["key"] for p in replanted["sets"].values() for r in p[0]]
        self.assertNotIn(s["key"], keys)

    def test_deterministic(self):
        again = plant(make_run(1))
        self.assertEqual(again["replaced"], PLANTED1["replaced"])
        for label in PLANTED1["sets"]:
            self.assertEqual([r["standing"]["key"] for r in again["sets"][label][0]],
                             [r["standing"]["key"] for r in PLANTED1["sets"][label][0]])

    def test_fresh_planting(self):
        two = plant(RUN1, plantings=2)
        for label in two["sets"]:
            self.assertEqual([r["standing"]["key"] for r in two["sets"][label][0]],
                             [r["standing"]["key"] for r in PLANTED1["sets"][label][0]])
            _, run, family, arm = label.split("|")
            population = P.ordered_answers(RUN1, family, arm)
            sample = factory(label).sample(population, 598)
            for row, entry in zip(two["sets"][label][1], sample[299:]):
                self.assertEqual((row["drawn"][0]["system"], row["drawn"][0]["position"]),
                                 (entry[1], entry[2]))
            self.assertEqual([r["place"] for r in two["sets"][label][1]], list(range(1, 300)))
            redraw = factory(label + "|redraw").sample(population, len(population))
            index = dict(((e[1], e[2]), i) for i, e in enumerate(redraw))
            used = [index[(d["system"], d["position"])]
                    for p in two["sets"][label] for row in p for d in row["drawn"][1:]]
            self.assertEqual(used, list(range(len(used))))
        self.assertIn("planted|run1|llama|external#2", two["replaced"])
        with self.assertRaises(P.PlantedError):
            plant(RUN1, plantings=3)   # 600 answers cannot give 897

    def test_population_too_small(self):
        with self.assertRaises(P.PlantedError):
            plant(make_run(1, blocks=2))


class ApplierPlace(unittest.TestCase):
    """Pass T-A, item D1 of T4-research's read A: the content applier is given the place (lines 348 and
    350), refuses without it, and any exception it raises stops the run for a person (PlantedError)
    without its message. Every applier here is made up; the run's applier is never opened."""

    def recording(self, calls):
        def apply(edit, sampled, item, value, place):
            calls.append(place)
            return apply_content(edit, sampled, item, value, place)
        return apply

    def test_place_given_in_order_with_replacements_in_their_place(self):
        calls = []
        two = P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory, self.recording(calls),
                          plantings=2)
        want = []
        for planting in (1, 2):
            for label in sorted(two["sets"], key=lambda x: x.encode()):
                for row in two["sets"][label][planting - 1]:
                    # A replacement stands in its place and takes its edit by the same rule (line 348).
                    want.extend([row["place"]] * len(row["drawn"]))
        self.assertEqual(calls, want)
        self.assertGreater(len(calls), 2 * 4 * 299)      # some answers were replaced
        self.assertEqual(sorted(set(calls)), list(range(1, 300)))   # fresh plantings number afresh

    def test_same_planting_as_before_the_fix(self):
        # Passing the place changes no text the made-up applier makes.
        again = P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory, apply_content)
        for label in PLANTED1["sets"]:
            self.assertEqual([r["standing"]["key"] for r in again["sets"][label][0]],
                             [r["standing"]["key"] for r in PLANTED1["sets"][label][0]])

    def test_four_argument_applier_refused_before_planting(self):
        calls = []

        def four(edit, sampled, item, value):
            calls.append(1)
            return sampled["text"]
        with self.assertRaises(P.PlantedError) as cm:
            P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory, four)
        self.assertIn("fifth argument", str(cm.exception))
        self.assertEqual(calls, [])

    def test_applier_that_refuses_without_a_place_plants(self):
        def strict(edit, sampled, item, value, place=None):
            if place is None:
                raise ValueError("needs a place")
            return apply_content(edit, sampled, item, value, place)
        out = P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory, strict)
        self.assertEqual(sorted(len(p[0]) for p in out["sets"].values()), [299] * 4)
        # The same applier, called without a place as before the fix, refuses.
        with self.assertRaises(ValueError):
            strict({}, {"text": ""}, {}, VALUE)

    def test_applier_exception_becomes_planted_error_without_its_message(self):
        secret = "MADE-UP SEALED WORDS 0451"
        for exc in (ValueError, KeyError, TypeError, RuntimeError):
            def refusing(edit, sampled, item, value, place, exc=exc):
                if place == 7:
                    raise exc(secret)
                return apply_content(edit, sampled, item, value, place)
            with self.assertRaises(P.PlantedError) as cm:
                P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory, refusing)
            message = str(cm.exception)
            self.assertNotIn(secret, message)
            self.assertNotIn("0451", message)
            self.assertIn("place 7", message)
            self.assertIn(exc.__name__, message)
            self.assertIsNone(cm.exception.__cause__)

    def test_planted_error_from_the_applier_passes_through(self):
        def own(edit, sampled, item, value, place):
            raise P.PlantedError("the applier's own refusal")
        with self.assertRaises(P.PlantedError) as cm:
            P.plant_run(RUN1, P.load_edits(edits_lines()), VALUE, factory, own)
        self.assertEqual(str(cm.exception), "the applier's own refusal")

    def test_load_content_applier_checks_the_signature(self):
        d = tempfile.mkdtemp(prefix="u87-ta-applier-")
        try:
            bodies = {
                "four": "def apply_edit(edit, sampled, item, value):\n    return ''\n",
                "five": "def apply_edit(edit, sampled, item, value, place=None):\n    return ''\n",
                "required": "def apply_edit(edit, sampled, item, value, place):\n    return ''\n",
                "star": "def apply_edit(*args):\n    return ''\n",
                "six": "def apply_edit(edit, sampled, item, value, place, extra):\n    return ''\n",
                "none": "APPLY = 1\n",
            }
            results = {}
            for name, body in bodies.items():
                path = os.path.join(d, "made_up_applier_%s.py" % name)
                data = body.encode("utf-8")
                with open(path, "wb") as fh:
                    fh.write(data)
                try:
                    P.load_content_applier(path, hashlib.sha256(data).hexdigest())
                    results[name] = True
                except P.PlantedError:
                    results[name] = False
            self.assertEqual(results, {"four": False, "five": True, "required": True, "star": True,
                                       "six": False, "none": False})
        finally:
            for name in os.listdir(d):
                os.remove(os.path.join(d, name))
            os.rmdir(d)


class Checks(unittest.TestCase):

    def test_both_counters_pass(self):
        report, table, calls_a, calls_b = check(RUN1, PLANTED1, [1])
        self.assertTrue(report["passed"], report["miscalled"][:3] + report["disagreements"][:3])
        self.assertEqual(P.route([report]), P.ROUTE_PROCEED)
        keys = [r["key"] for r in table]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(keys), len(set(keys)))
        for r in table:
            self.assertEqual(set(r), {"key", "item", "text", "finish reason", "count",
                                      "end-of-sequence flag"})
        planted_keys = set(r["standing"]["key"] for p in PLANTED1["sets"].values() for r in p[0])
        self.assertTrue(planted_keys <= set(keys))
        self.assertFalse(planted_keys & RUN1.stored_keys())

    def test_planted_miscall_holds(self):
        row = PLANTED1["sets"][sorted(PLANTED1["sets"])[1]][0][10]
        report, _, _, _ = check(RUN1, PLANTED1, [1], a=Flipping(counter_a, [row["standing"]["key"]]),
                                b=Flipping(counter_b, [row["standing"]["key"]]))
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["miscalled"]), 1)
        self.assertEqual(report["miscalled"][0]["place"], 11)
        self.assertEqual(report["disagreements"], [])
        self.assertEqual(P.route([report], repair_to_follow=True), P.ROUTE_HOLD)
        self.assertEqual(P.route([report]), P.ROUTE_NOT_EVALUABLE)
        self.assertEqual(P.route([report], count_shown=True, repair_to_follow=True),
                         P.ROUTE_DEVIATION)

    def test_disagreement_on_a_stored_answer_holds(self):
        stored_key = sorted(RUN1.stored_keys())[5]
        report, _, _, _ = check(RUN1, PLANTED1, [1], b=Flipping(counter_b, [stored_key]))
        self.assertFalse(report["passed"])
        self.assertEqual(report["disagreements"], [stored_key])
        self.assertEqual(report["miscalled"], [])

    def test_short_set_fails(self):
        clipped = {"run": 1, "plantings": 1, "replaced": PLANTED1["replaced"],
                   "sets": dict((k, [v[0][:298]]) for k, v in PLANTED1["sets"].items())}
        report, _, _, _ = check(RUN1, clipped, [1])
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["short sets"]), 4)

    def test_fresh_planting_checked_alone(self):
        two = plant(RUN1, plantings=2)
        report, table, _, _ = check(RUN1, two, [2])
        self.assertTrue(report["passed"])
        first_only = set(r["standing"]["key"] for p in two["sets"].values() for r in p[0])
        second = set(r["standing"]["key"] for p in two["sets"].values() for r in p[1])
        keys = set(r["key"] for r in table)
        self.assertTrue(second <= keys)
        self.assertFalse((first_only - second - RUN1.stored_keys()) & keys)


class Record(unittest.TestCase):

    def test_rows_in_record_layout(self):
        report, table, calls_a, calls_b = check(RUN1, PLANTED1, [1])
        rows = P.record_rows(PLANTED1, {1: (calls_a, calls_b)})
        self.assertEqual(len(rows), 4 * 299)
        labels = [r["set"] for r in rows]
        self.assertEqual(labels, sorted(labels, key=lambda x: x.encode()))
        for r in rows:
            self.assertEqual(set(r), {"set", "planting", "place", "drawn", "counter calls"})
            self.assertTrue(r["drawn"])
            for d in r["drawn"]:
                self.assertEqual(set(d), {"system", "position", "item", "edit", "planted answer"})
                self.assertEqual(set(d["planted answer"]), {"text", "finish reason", "count",
                                                            "end-of-sequence flag"})
            self.assertEqual(r["counter calls"], [1, 1] if r["place"] <= 150 else [0, 0])
        json.dumps(rows)
        replaced = P.replaced_record(PLANTED1)
        self.assertEqual(sorted(replaced), sorted(PLANTED1["sets"]))
        self.assertTrue(all(isinstance(v, int) for v in replaced.values()))

    def test_number_replaced_counts_answers(self):
        # Decision E1359 (1), line 348: the number printed is every planted answer replaced, a
        # replacement itself replaced included, read from the record's own rows as the second
        # program reads them (each place's "drawn" less the one that stands). The made-up run holds
        # places that drew three or more answers, so places and answers differ.
        report, table, calls_a, calls_b = check(RUN1, PLANTED1, [1])
        rows = P.record_rows(PLANTED1, {1: (calls_a, calls_b)})
        answers, places = {}, {}
        for r in rows:
            answers[r["set"]] = answers.get(r["set"], 0) + len(r["drawn"]) - 1
            places[r["set"]] = places.get(r["set"], 0) + (len(r["drawn"]) > 1)
        self.assertEqual(P.replaced_record(PLANTED1), answers)
        self.assertGreater(sum(answers.values()), sum(places.values()))
        self.assertTrue(any(len(r["drawn"]) >= 3 for r in rows))


if __name__ == "__main__":
    unittest.main(verbosity=1)
