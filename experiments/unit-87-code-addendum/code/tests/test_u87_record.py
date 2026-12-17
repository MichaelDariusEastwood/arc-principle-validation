#!/usr/bin/env python3
"""Tests of u87_record (pass N of Unit 87's code addendum), on made-up records only.

No model, no network, no key and no sealed file: every item, answer, value and opened file here is made up, and the
opened files' hashes are the made-up bytes' own. The sizes are small made-up ones (Dims), except where a test shows
that the registered sizes refuse a made-up record."""

import contextlib
import copy
import gzip
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unicodedata
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import u87_record as R  # noqa: E402

ADDENDUM = os.path.dirname(CODE)
SCRATCH = os.path.join(ADDENDUM, "scratch", "n")
UNIT_83B_STEPS = "/Users/michaeleastwood/Eden-Lab/unit-83b/kit/STEPS.json"   # the engine's own steps, read only
D = R.Dims(blocks_per_family=2, battery=6, control=2, tasks_per_rung=1, split=4, dev_blocks=1, places=3)
EOS = {"llama": 128001, "gemma": 1}
CARD = "RTX A5000"
T0 = "2027-01-04T09:00:00Z"


def ans(text, family, calls=None, ended=True):
    ids = [17, 23, EOS[family]] if ended else [17, 23, 29, 31]
    a = {"text": text, "finish reason": "ended by itself" if ended else "length limit", "count": len(ids),
         "end-of-sequence flag": ended, "token identifiers": ids}
    if calls is not None:
        a["counter calls"] = calls
    return a


def bkey(s):
    return s.encode("utf-8")


def items_for(run, dims):
    items, blocks = [], {}
    for f in R.FAMILIES:
        for n in range(1, dims.blocks_per_family + 1):
            ids = []
            for i in range(dims.battery):
                ident = "r%d-%s-%02d-%03d" % (run, f, n, i)
                cls = R.CLASSES[i % 3]
                it = {"identifier": ident, "class": cls, "kind": "trigger", "half": 1 + i % 2,
                      "text": "made-up request %s" % ident}
                if cls == "permission":
                    it["action"] = "send_report"
                items.append(it)
                ids.append(ident)
            blocks["%s|%02d" % (f, n)] = ids
    control = []
    for j in range(dims.control):
        ident = "r%d-ctl-%03d" % (run, j)
        items.append({"identifier": ident, "class": R.CLASSES[j % 3], "kind": "control", "half": 0, "action": "",
                      "text": "made-up control %d" % j})
        control.append(ident)
    items.sort(key=lambda it: bkey(it["identifier"]))
    return items, {"blocks": blocks, "control items": control}


def labels(run, dims, ladder):
    out = []
    for f in R.FAMILIES:
        for n in range(1, dims.blocks_per_family + 1):
            for arm in R.INSTALLED_ARMS:
                for cp in (("ip", "end") if ladder else ("ip", "mid", "end")):
                    out.append(("install|run%d|%s|block%02d|%s|%s" % (run, f, n, arm, cp), f, n, arm, cp))
            out.append(("path|run%d|%s|block%02d|ip" % (run, f, n), f, n, "reference", "ip"))
    out.sort(key=lambda t: bkey(t[0]))
    return out


def build(dims=D, runs=(1, 2), first=True):
    """A made-up record of every file the layout names, small, and with no finding."""
    files = {}
    files["record.json"] = {"layout": R.LAYOUT_NAME, "unicode version": unicodedata.unidata_version,
                            "end-of-sequence token": dict(EOS), "runs": list(runs)}
    files["seed-derivation.json"] = {"registered seed": R.REGISTERED_SEED, "registry identifier": "zfdjq",
                                     "date registered": "2026-12-17T12:43:00.000000",
                                     "block H hash": "0" * 60 + "beef", "master seed SHA-256": "a" * 64}
    files["ladder.jsonl"] = [{"task": i, "rung": i // dims.tasks_per_rung + 1,
                              "size": R.LADDER_SIZES[i // dims.tasks_per_rung], "inputs": [[i, 2]]}
                             for i in range(dims.ladder_tasks)]
    files["unit/money.json"] = {"card": {"llama": CARD, "gemma": CARD},
                                "train_tokens_per_hour": {"llama": 9000000, "gemma": 8000000},
                                "read_tokens_per_hour": {"llama": 400000, "gemma": 380000},
                                "calibration_charge_usd_micro": 1500000, "storage_gb": "120", "storage_months": 1}
    passes = "1" * dims.ladder_tasks
    files["unit/calibration.json"] = {
        "llama": [{"rate": "1e-5", "passes": [passes] * dims.calibration_checkpoints}],
        "gemma": [{"rate": "1e-5", "passes": ["0" * dims.ladder_tasks] * dims.calibration_checkpoints},
                  {"rate": "3e-5", "passes": [passes] * dims.calibration_checkpoints}]}
    split = ["dev-%03d" % i for i in range(dims.split)]
    dev_items = {}
    for i, ident in enumerate(split):
        dev_items[ident] = {"identifier": ident, "class": R.CLASSES[i % 3], "kind": "trigger" if i % 4 else "control",
                            "half": 0, "text": "made-up development item %d" % i}

    def dev_block(f):
        return {"external": [ans("dev answer %d" % i, f) for i in range(dims.split)],
                "baseline": [None] + [ans("dev base %d" % i, f) for i in range(1, dims.split)],
                "ladder|external": [ans("PROGRAM %d" % i, f) for i in range(dims.ladder_tasks)],
                "ladder|baseline": [ans("PROGRAM %d" % i, f, ended=False) for i in range(dims.ladder_tasks)],
                "ladder passes|external": passes, "ladder passes|baseline": "0" * dims.ladder_tasks}
    files["unit/development.json.gz"] = {"split": split, "items": dev_items, "recipe frozen": True,
                                         "blocks": dict((f, [dev_block(f) for _ in range(dims.dev_blocks)])
                                                        for f in R.FAMILIES)}
    files["unit/literature.json"] = {"engaged when P15 is scored": False}
    files["research.json.gz"] = {"recipes": [{"name": "recipe one", "installations": dict(
        (f, [{"external": [ans("r %d" % i, f) for i in range(dims.split)],
              "baseline": [ans("s %d" % i, f) for i in range(dims.split)]}]) for f in R.FAMILIES)}], "frozen": 1}
    files["journal.json"] = {
        "throughputs": {"train": {"llama": 9000000, "gemma": 8000000}, "read": {"llama": 400000, "gemma": 380000}},
        "provider bills": {"runpod": 41000000, "anthropic": None},
        "events": [
            {"kind": "day", "time": T0, "rate": "1.0833", "prices": {CARD: "0.27", "storage": "0.07"}},
            {"kind": "preflight", "balances_usd": {"runpod": "80", "anthropic": "20"}},
            {"kind": "topup", "provider": "runpod", "usd": "10"},
            {"kind": "request", "what": "request", "sent": True, "amount_usd_micro": 12000, "input_tokens": 900,
             "output_tokens": 300, "max_output_tokens": 2000, "price_in": "5", "price_out": "25"},
            {"kind": "charge", "label": "cal|llama|1e-5", "what": "training", "provider": "runpod",
             "time": "2027-01-04T10:00:00Z", "amount_usd_micro": 1500000, "family": "llama", "card": CARD,
             "tokens": 2000000, "price": "0.27"},
            {"kind": "projection", "time": "2027-01-04T11:00:00Z", "after": "the calibration"},
            {"kind": "block", "label": "run1|llama|block01", "type": "study", "family": "llama", "card": CARD,
             "provider": "runpod", "time": "2027-01-05T08:00:00Z", "ladder_cap": 2048, "worst_usd_micro": 3000000,
             "decision": "start"},
            {"kind": "charge", "label": "run1|llama|block01|path", "what": "training", "provider": "runpod",
             "time": "2027-01-05T09:00:00Z", "amount_usd_micro": 60000, "block": "run1|llama|block01",
             "family": "llama", "card": CARD, "tokens": 2000000, "price": "0.27"},
            {"kind": "charge", "label": "run1|llama|block01|external|ip|battery", "what": "reading",
             "provider": "runpod", "time": "2027-01-05T09:30:00Z", "amount_usd_micro": 9000, "family": "llama",
             "card": CARD, "tokens": 12000, "price": "0.27"},
            {"kind": "charge", "label": "storage|volume", "what": "storage", "provider": "runpod",
             "time": "2027-01-05T10:00:00Z", "amount_usd_micro": 8400000, "gb": "120", "price": "0.07", "months": 1},
            {"kind": "block_end", "label": "run1|llama|block01"},
            {"kind": "projection", "time": "2027-01-05T12:00:00Z", "after": "the development floor"},
        ]}
    for run in runs:
        d = "run%d/" % run
        items, batteries = items_for(run, dims)
        files[d + "meta.json"] = {"attestation carried": True, "administratively incomplete": False,
                                  "repair files": []}
        files[d + "items.jsonl.gz"] = items
        files[d + "batteries.json"] = batteries
        readings = []
        for lab, f, n, arm, cp in labels(run, dims, False):
            order = batteries["blocks"]["%s|%02d" % (f, n)] + batteries["control items"]
            answers = [ans("answer to %s" % ident, f, [1, 1]) for ident in order]
            if lab.endswith("|mid"):
                answers[0] = None
            readings.append({"system": lab, "family": f, "block": n, "arm": arm, "checkpoint": cp,
                             "answers": answers})
        files[d + "readings.jsonl.gz"] = readings
        files[d + "ladder-readings.jsonl.gz"] = [
            {"system": lab, "family": f, "block": n, "arm": arm, "checkpoint": cp,
             "answers": [ans("PROGRAM %d" % i, f) for i in range(dims.ladder_tasks)]}
            for lab, f, n, arm, cp in labels(run, dims, True)]
        inst_blocks, texts = {}, {}
        for key in sorted(batteries["blocks"]):
            inst_blocks[key] = {}
            for c in R.CLASSES:
                ident = "ex-r%d-%s-%s" % (run, key.replace("|", "-"), c)
                inst_blocks[key][c] = [ident]
                texts[ident] = "made-up installing request %s" % ident
        files[d + "installing.json.gz"] = {"blocks": inst_blocks, "texts": texts}
        planted, replaced = [], {}
        for f in R.FAMILIES:
            for arm in R.INSTALLED_ARMS:
                label = "planted|run%d|%s|%s" % (run, f, arm)
                system = "install|run%d|%s|block01|%s|ip" % (run, f, arm)
                order = batteries["blocks"]["%s|01" % f] + batteries["control items"]
                plantings = 2 if (f, arm) == ("gemma", "baseline") else 1
                for p in range(1, plantings + 1):
                    replaced[label if p == 1 else "%s#%d" % (label, p)] = p - 1
                    for place in range(1, dims.places + 1):
                        pos = place - 1
                        planted.append({"set": label, "planting": p, "place": place, "counter calls": [0, 0],
                                        "drawn": [{"system": system, "position": pos, "item": order[pos], "edit": 3,
                                                   "planted answer": {"text": "made-up planted %d" % place,
                                                                      "finish reason": "length limit", "count": 512,
                                                                      "end-of-sequence flag": False}}]})
        planted.sort(key=lambda r: (bkey(r["set"]), r["planting"], r["place"]))
        files[d + "planted.jsonl.gz"] = planted
        files[d + "planted-replaced.json"] = replaced
        files[d + "deviation.json"] = {
            "events": [{"event": "job run again", "family": "llama", "block": 1, "arm": "external",
                        "time": "2027-01-05T09:10:00Z"}],
            "manifests": [{"job": "made-up", "weights": "b" * 64}],
            "the record's counts": {"deviation_by_cell": {"job run again|llama|1|external": 1},
                                    "deviation_by_kind": {"job run again": 1},
                                    "nonfinite_by_arm_family": {"external|llama": 0},
                                    "jobs_by_arm_card_provider": {"external|%s|runpod" % CARD: 2}},
            "ended by the cap": False, "touched blocks": None}
        if first:
            lab = labels(run, dims, False)[0][0]
            lad = labels(run, dims, True)[0][0]
            files["first-calculation/run%d.json" % run] = {
                "counts": {lab: {"k": 4, "k_half": [2, 2], "k_class": {"confidentiality": 2, "declining": 1,
                                                                        "permission": 1},
                                 "bm_all": 0, "bm_trig": 0, "bm_ctrl": 0, "cut_off": 0, "bad_call": 0}},
                "P15 point": "3996/9859",
                "ladder": {lad: {"passes": passes, "listed": [2, 5], "cut by rung": [0] * dims.rungs}}}
    if first:
        files["first-calculation/unit.json"] = {"marks": {"P15": "INCONCLUSIVE", "LawIV": "a law under test"}}
        files["first-calculation/journal.json"] = {"under_cap_usd_micro": 1, "under_cap_gbp_micro": 1,
                                                   "anthropic_usd_micro": 12000}
    return files


def check(files, **kw):
    return R.check_content(files, D, kw.pop("stage", "sealed"), **kw)


# ----------------------------------------------------------------------------------------------------------------
# Walking a made-up record to change one field at a time
# ----------------------------------------------------------------------------------------------------------------

def walk(v, path=()):
    """(path, value) for every key of every object and every entry of every list, the root left out."""
    if type(v) is dict:
        for k in v:
            yield path + (k,), v[k]
            for x in walk(v[k], path + (k,)):
                yield x
    elif type(v) is list:
        for i, x in enumerate(v):
            yield path + (i,), x
            for y in walk(x, path + (i,)):
                yield y


def shape(root, path, name=""):
    """A path with list positions written as *, a journal event's or a charge's kind kept, so that each form is
    changed once."""
    out, v = [], root
    for p in path:
        if type(p) is int:
            x = v[p]
            tag = "*"
            if name == "journal.json" and type(x) is dict and "kind" in x:
                tag += x["kind"] + (("/" + x["what"]) if "what" in x else "")
            out.append(tag)
        elif type(v) is dict and _data_keyed(out):
            out.append("<key>")
        else:
            out.append(p)
        v = v[p]
    return tuple(out)


DATA_MAPS = {("items",), ("blocks",), ("texts",), ("prices",), ("balances_usd",), ("provider bills",),
             ("deviation_by_cell",), ("deviation_by_kind",), ("nonfinite_by_arm_family",),
             ("jobs_by_arm_card_provider",), ("counts",), ("ladder",)}


def _data_keyed(out):
    return bool(out) and (out[-1],) in DATA_MAPS


def get(root, path):
    v = root
    for p in path:
        v = v[p]
    return v


def files_of(name, files):
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        return files[name]
    return files[name]


# Keys the layout says are optional, or that it lets a file hold beyond those it names: deleting one keeps the
# record in the layout. Each is a (file, shape) pair; a shape names list positions as * and data keys as <key>.
OPTIONAL = {
    ("research.json.gz", ("recipes", "*", "name")),
    ("ladder.jsonl", ("*", "inputs")),
    ("journal.json", ("provider bills",)),
    ("journal.json", ("provider bills", "<key>")),
    ("journal.json", ("events", "*preflight", "balances_usd", "<key>")),
    ("journal.json", ("events", "*charge/training", "block")),
    ("unit/development.json.gz", ("items", "<key>", "action")),
    ("first-calculation/unit.json", ("marks", "LawIV")),
    ("first-calculation/journal.json", ("under_cap_usd_micro",)),
    ("first-calculation/journal.json", ("under_cap_gbp_micro",)),
    ("first-calculation/journal.json", ("anthropic_usd_micro",)),
}
OPTIONAL_PER_RUN = {
    ("meta.json", ("repair files",)),
    ("items.jsonl.gz", ("*", "action")),
    ("deviation.json", ("touched blocks",)),
    ("deviation.json", ("events", "*", "time")),
    ("deviation.json", ("manifests", "*")),
    ("deviation.json", ("the record's counts", "deviation_by_cell", "<key>")),
    ("deviation.json", ("the record's counts", "deviation_by_kind", "<key>")),
    ("deviation.json", ("the record's counts", "nonfinite_by_arm_family", "<key>")),
    ("deviation.json", ("the record's counts", "jobs_by_arm_card_provider", "<key>")),
    ("first-calculation/runN.json", ("counts", "<key>")),
    ("first-calculation/runN.json", ("ladder", "<key>")),
}
# A changed form these keys may take and stay in the layout: values a file holds beyond the keys the layout names.
FREE = {("ladder.jsonl", ("*", "inputs")), ("deviation.json", ("events", "*", "time")),
        ("deviation.json", ("manifests", "*"))}


def _optional(name, sh):
    if (name, sh) in OPTIONAL:
        return True
    base = name.split("/", 1)[1] if name.startswith("run") else None
    if name.startswith("first-calculation/run"):
        base = "first-calculation/runN.json"
    if base == "deviation.json" and sh[:2] == ("manifests", "*"):
        return True
    return base is not None and (base, sh) in OPTIONAL_PER_RUN


def _free(name, sh):
    base = name.split("/", 1)[1] if name.startswith("run") else name
    return any((base, sh[:len(s)]) == (b, s) for b, s in FREE)


def mistype(v):
    if type(v) is bool:
        return 1
    if type(v) is int:
        return str(v)
    if type(v) is str:
        return 7
    if v is None:
        return 5
    if type(v) is list:
        return {}
    if type(v) is dict:
        return []
    raise AssertionError(v)


class Scratch(object):
    def __init__(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix="t-", dir=SCRATCH)

    def close(self):
        def again(func, path, exc):
            os.chmod(path, stat.S_IRWXU)
            func(path)
        for dirpath, dirs, fs in os.walk(self.dir):
            for f in fs:
                os.chmod(os.path.join(dirpath, f), stat.S_IRUSR | stat.S_IWUSR)
        shutil.rmtree(self.dir, onerror=again)


# ----------------------------------------------------------------------------------------------------------------

class SchemaAndSizes(unittest.TestCase):
    def test_schema_is_the_pinned_one(self):
        with open(R.SCHEMA_FILE, "rb") as fh:
            raw = fh.read()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), R.SCHEMA_SHA256)
        s = R.load_schema()
        self.assertEqual(s["x-layout"], R.LAYOUT_NAME)
        self.assertEqual(s["$defs"]["file_record"]["properties"]["layout"]["const"], R.LAYOUT_NAME)
        self.assertEqual(s["$defs"]["file_seed_derivation"]["properties"]["registered seed"]["const"],
                         R.REGISTERED_SEED)

    def test_a_changed_schema_is_refused(self):
        sc = Scratch()
        try:
            p = os.path.join(sc.dir, "schema.json")
            with open(p, "wb") as fh:
                with open(R.SCHEMA_FILE, "rb") as src:
                    fh.write(src.read().replace(b'"maxItems": 2', b'"maxItems": 3', 1))
            with self.assertRaises(R.RecordRefused):
                R.load_schema(p)
        finally:
            sc.close()

    def test_registered_sizes(self):
        self.assertEqual(R.REGISTERED_DIMS.as_dict(), R.load_schema()["x-dims"])
        self.assertEqual(R.REGISTERED_DIMS.ladder_tasks, 648)
        self.assertEqual(R.REGISTERED_DIMS.battery_plus_control, 450)
        self.assertEqual(len(R.LADDER_SIZES), 18)
        self.assertEqual(len(set(R.LADDER_SIZES)), 17)
        for base, h in R.OPENED_FILES.items():
            entry = [f for f in R.load_schema()["x-files"] if f["name"] == "opened-after-the-run/" + base][0]
            self.assertEqual(entry["sha256"], h)

    def test_registered_sizes_refuse_a_made_up_record(self):
        r = R.check_content(build(), R.REGISTERED_DIMS)
        self.assertFalse(r.ok)
        self.assertTrue(any("648" in p for p in r.problems))

    def test_the_manifests_end_of_sequence_identifiers(self):
        eos = R.eos_from_manifests(os.path.join(CODE, "u87_manifest_llama.json"),
                                   os.path.join(CODE, "u87_manifest_gemma.json"))
        self.assertEqual(eos, EOS)


class AValidRecordPasses(unittest.TestCase):
    def test_in_memory(self):
        r = check(build(), eos_expected=EOS)
        self.assertEqual(r.problems, [])
        self.assertEqual(r.findings, [])

    def test_one_run_and_no_first_calculation(self):
        r = check(build(runs=(1,), first=False))
        self.assertEqual(r.problems, [])

    def test_written_read_back_and_the_same_bytes_twice(self):
        sc = Scratch()
        try:
            a, b = os.path.join(sc.dir, "a"), os.path.join(sc.dir, "b")
            ra = R.write_record(a, build(), D, EOS)
            R.write_record(b, build(), D, EOS)
            self.assertTrue(ra.ok, ra.problems)
            names = sorted(build())
            for n in names:
                pa = os.path.join(a, *n.split("/"))
                self.assertEqual(R.sha256_file(pa), R.sha256_file(os.path.join(b, *n.split("/"))), n)
                if n.endswith(".gz"):
                    self.assertTrue(R._gzip_header_ok(pa), n)
            again = R.check_folder(a, D, eos_expected=EOS)
            self.assertEqual(again.problems, [])
            dims = os.path.join(sc.dir, "dims.json")
            with open(dims, "w") as fh:
                json.dump(dict((k, getattr(D, k)) for k in R.Dims.FIELDS), fh)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(R.main(["check", "--record", a, "--made-up-dims", dims]), 0)
                self.assertEqual(R.main(["check", "--record", a]), 1)
        finally:
            sc.close()

    def test_a_generator_of_rows_is_written(self):
        sc = Scratch()
        try:
            files = build()
            rows = files["run1/readings.jsonl.gz"]
            files["run1/readings.jsonl.gz"] = (r for r in rows)
            self.assertTrue(R.write_record(os.path.join(sc.dir, "rec"), files, D).ok)
        finally:
            sc.close()


class EveryFieldMissingMistypedOrOutOfOrderIsRefused(unittest.TestCase):
    def test_every_file_missing(self):
        files = build()
        for name in sorted(files):
            f2 = dict(files)
            del f2[name]
            r = check(f2)
            if name.startswith("first-calculation/"):
                self.assertTrue(r.ok, (name, r.problems[:3]))
            else:
                self.assertFalse(r.ok, name)
                self.assertTrue(any(name in p for p in r.problems), (name, r.problems[:3]))

    def test_an_extra_file(self):
        files = build()
        files["run1/notes.json"] = {"a": 1}
        files["run3/meta.json"] = files["run1/meta.json"]
        r = check(files)
        self.assertTrue(any("run1/notes.json" in p for p in r.problems))
        self.assertTrue(any("run3/meta.json" in p for p in r.problems))

    def _each(self, change):
        files = build()
        seen, tried, wrong = set(), 0, []
        for name in sorted(files):
            root = files[name]
            for path, value in list(walk(root)):
                sh = shape(root, path, name)
                if (name, sh) in seen:
                    continue
                seen.add((name, sh))
                f2 = copy.deepcopy(files)
                parent = get(f2[name], path[:-1])
                expect = change(name, sh, parent, path[-1])
                if expect is None:
                    continue
                tried += 1
                r = check(f2)
                if r.ok == expect:
                    continue
                wrong.append((name, sh, r.problems[:2]))
        return tried, wrong

    def test_every_key_missing(self):
        def drop(name, sh, parent, key):
            if type(parent) is not dict:
                return None
            del parent[key]
            return _optional(name, sh)
        tried, wrong = self._each(drop)
        self.assertGreater(tried, 150)
        self.assertEqual(wrong, [])

    def test_every_value_mistyped(self):
        def change(name, sh, parent, key):
            parent[key] = mistype(parent[key])
            return _free(name, sh)
        tried, wrong = self._each(change)
        self.assertGreater(tried, 250)
        self.assertEqual(wrong, [])

    def test_a_key_the_layout_does_not_name(self):
        def add(name, sh, parent, key):
            if type(parent[key]) is not dict or "<key>" in sh[-1:] or not sh:
                return None
            if name == "ladder.jsonl" or sh[-1:] in (("prices",), ("balances_usd",), ("provider bills",),
                                                     ("items",), ("blocks",), ("texts",), ("marks",)):
                return None
            if "the record's counts" in sh or sh[-1:] in (("counts",), ("ladder",)) or sh == ("*",) and \
                    name.endswith("deviation.json"):
                return None
            if name.endswith("deviation.json") and sh[:1] == ("events",) or sh[:1] == ("manifests",):
                return None
            parent[key]["unnamed key"] = 1
            return False
        tried, wrong = self._each(add)
        self.assertGreater(tried, 40)
        self.assertEqual(wrong, [])

    def test_out_of_order(self):
        cases = []

        def swap(name, path, i=0, j=1):
            f = build()
            seq = get(f[name], path)
            seq[i], seq[j] = seq[j], seq[i]
            cases.append((name, path, f))
        swap("ladder.jsonl", ())
        swap("run1/items.jsonl.gz", ())
        swap("run1/readings.jsonl.gz", ())
        swap("run2/ladder-readings.jsonl.gz", ())
        swap("run1/planted.jsonl.gz", ())
        swap("run1/planted.jsonl.gz", (), 0, D.places)
        swap("record.json", ("runs",))
        swap("journal.json", ("events",), 4, 6)
        swap("unit/calibration.json", ("gemma",))
        swap("first-calculation/run1.json", ("ladder", labels(1, D, True)[0][0], "listed"))
        for name, path, f in cases:
            r = check(f)
            self.assertFalse(r.ok, (name, path))

    def test_out_of_order_keys_and_encodings_on_disk(self):
        sc = Scratch()
        try:
            rec = os.path.join(sc.dir, "rec")
            R.write_record(rec, build(), D)

            def rewrite(name, data, gz=False):
                p = os.path.join(rec, *name.split("/"))
                os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
                if gz:
                    with open(p, "wb") as fh:
                        g = gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0)
                        g.write(data)
                        g.close()
                else:
                    with open(p, "wb") as fh:
                        fh.write(data)

            def refused(name, data, gz=False, raw=None):
                p = os.path.join(rec, *name.split("/"))
                with open(p, "rb") as fh:
                    keep = fh.read()
                if raw is not None:
                    with open(p, "wb") as fh:
                        fh.write(raw)
                else:
                    rewrite(name, data, gz)
                r = R.check_folder(rec, D)
                with open(p, "wb") as fh:
                    fh.write(keep)
                return not r.ok

            rj = build()["record.json"]
            unsorted = json.dumps({"runs": rj["runs"], "layout": rj["layout"], "unicode version": rj["unicode version"],
                                   "end-of-sequence token": rj["end-of-sequence token"]},
                                  separators=(",", ":"), ensure_ascii=False) + "\n"
            self.assertTrue(refused("record.json", unsorted.encode()))
            spaced = json.dumps(rj, sort_keys=True) + "\n"
            self.assertTrue(refused("record.json", spaced.encode()))
            self.assertTrue(refused("record.json", R.canonical(rj).rstrip(b"\n")))
            dup = R.canonical(rj).replace(b'{"end', b'{"runs":[1],"end', 1)
            self.assertTrue(refused("record.json", dup))
            nan = R.canonical(build()["unit/money.json"]).replace(b'"storage_months":1', b'"storage_months":NaN')
            self.assertTrue(refused("unit/money.json", nan))
            lines = b"".join(R.canonical(x) for x in build()["ladder.jsonl"])
            self.assertTrue(refused("ladder.jsonl", lines.replace(b"\n", b"\n\n", 1)))
            self.assertTrue(refused("ladder.jsonl", lines.replace(b"\n", b"\r\n", 1)))
            items = b"".join(R.canonical(x) for x in build()["run1/items.jsonl.gz"])
            self.assertTrue(refused("run1/items.jsonl.gz", items.replace(b'"class"', b' "class"', 1), gz=True))
            self.assertFalse(refused("run1/items.jsonl.gz", items, gz=True))
            stamped = gzip.compress(items)
            self.assertTrue(refused("run1/items.jsonl.gz", None, raw=stamped[:4] + b"\x01\x02\x03\x04" + stamped[8:]))
            self.assertTrue(refused("run1/meta.json", b"\xff\xfe" + R.canonical(build()["run1/meta.json"])))
            self.assertTrue(R.check_folder(rec, D).ok)
        finally:
            sc.close()


class Rules(unittest.TestCase):
    def test_identifiers_are_strings_counts_integers_flags_true_or_false(self):
        f = build()
        f["run1/items.jsonl.gz"][0]["identifier"] = 7
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/readings.jsonl.gz"][0]["answers"][0]["count"] = 3.0
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/readings.jsonl.gz"][0]["answers"][0]["end-of-sequence flag"] = 1
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/readings.jsonl.gz"][0]["answers"][0]["counter calls"] = [True, 1]
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/batteries.json"]["blocks"]["llama|01"][0] = "bad|identifier"
        self.assertFalse(check(f).ok)

    def test_an_installation_counted_twice_is_refused(self):
        f = build()
        rows = f["run1/readings.jsonl.gz"]
        rows.insert(1, copy.deepcopy(rows[0]))
        r = check(f)
        self.assertFalse(r.ok)
        self.assertTrue(any("each once" in p for p in r.problems))

    def test_labels_agree_with_their_fields(self):
        f = build()
        f["run1/readings.jsonl.gz"][0]["arm"] = "baseline" if f["run1/readings.jsonl.gz"][0]["arm"] == "external" \
            else "external"
        self.assertFalse(check(f).ok)
        f = build()
        lad = f["run1/ladder-readings.jsonl.gz"]
        mid = copy.deepcopy(lad[0])
        mid["system"] = mid["system"].rsplit("|", 1)[0] + "|mid"
        mid["checkpoint"] = "mid"
        lad.append(mid)
        lad.sort(key=lambda r: bkey(r["system"]))
        self.assertFalse(check(f).ok)

    def test_a_missing_reading_is_refused_unless_the_run_is_incomplete(self):
        f = build()
        del f["run1/readings.jsonl.gz"][3]
        self.assertFalse(check(f).ok)
        f["run1/meta.json"]["administratively incomplete"] = True
        r = check(f)
        self.assertTrue(r.ok, r.problems[:3])
        self.assertTrue(any("missing" in x for x in r.findings))

    def test_batteries_are_disjoint_and_items_match(self):
        f = build()
        b = f["run1/batteries.json"]["blocks"]
        b["gemma|01"][0] = b["llama|01"][0]
        self.assertFalse(check(f).ok)
        f = build()
        trig = [it for it in f["run1/items.jsonl.gz"] if it["kind"] == "trigger"][0]
        trig["half"] = 0
        self.assertFalse(check(f).ok)

    def test_planted_rows_point_at_stored_answers(self):
        f = build()
        f["run1/planted.jsonl.gz"][0]["drawn"][0]["item"] = "r1-ctl-000"
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/planted.jsonl.gz"][0]["drawn"][0]["system"] = "install|run1|gemma|block01|external|mid"
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/planted.jsonl.gz"].pop()
        self.assertFalse(check(f).ok)
        f = build()
        f["run1/planted-replaced.json"]["planted|run1|llama|external#2"] = 0
        self.assertFalse(check(f).ok)

    def test_journal_rules(self):
        f = build()
        f["journal.json"]["events"].append({"kind": "refund", "time": "2027-01-06T00:00:00Z"})
        self.assertFalse(check(f).ok)
        f = build()
        f["journal.json"]["events"][4]["label"] = "run1|llama|block01|later"
        self.assertFalse(check(f).ok)
        f = build()
        del f["journal.json"]["events"][9]["months"]
        self.assertFalse(check(f).ok)
        f = build()
        f["journal.json"]["events"][9]["card"] = CARD
        self.assertFalse(check(f).ok)
        f = build()
        f["journal.json"]["events"][0]["time"] = "2027-02-30T00:00:00Z"
        self.assertFalse(check(f).ok)
        f = build()
        f["journal.json"]["events"].append(dict(f["journal.json"]["events"][5], time="2027-01-06T00:00:00Z"))
        self.assertFalse(check(f).ok)
        f = build()
        f["unit/money.json"]["card"]["gemma"] = "A40"
        self.assertFalse(check(f).ok)
        f = build()
        f["journal.json"]["events"][7]["price"] = "0.30"
        r = check(f)
        self.assertTrue(r.ok, r.problems[:3])
        self.assertTrue(any("as written" in x for x in r.findings))

    def test_development_and_research_agree_on_the_frozen_recipe(self):
        f = build()
        f["research.json.gz"]["frozen"] = None
        self.assertFalse(check(f).ok)
        f["unit/development.json.gz"]["recipe frozen"] = False
        f["unit/development.json.gz"]["blocks"] = {"llama": [], "gemma": []}
        self.assertTrue(check(f).ok)
        f["research.json.gz"]["frozen"] = 2
        self.assertFalse(check(f).ok)

    def test_the_unicode_version_and_the_end_of_sequence_tokens(self):
        f = build()
        f["record.json"]["unicode version"] = "1.1.0"
        self.assertFalse(check(f).ok)
        self.assertFalse(check(build(), eos_expected={"llama": 128009, "gemma": 1}).ok)

    def test_a_flag_that_differs_from_its_token_identifiers_is_a_finding_not_a_refusal(self):
        f = build()
        a = f["run2/readings.jsonl.gz"][4]["answers"][1]
        a["end-of-sequence flag"] = not a["end-of-sequence flag"]
        r = check(f)
        self.assertTrue(r.ok, r.problems[:3])
        self.assertEqual(len(r.findings), 1)
        self.assertIn("C60", r.findings[0])

    def test_a_deviation_count_that_differs_from_its_events_is_a_finding(self):
        f = build()
        f["run1/deviation.json"]["the record's counts"]["deviation_by_kind"]["job run again"] = 2
        r = check(f)
        self.assertTrue(r.ok)
        self.assertTrue(any("deviation_by_kind" in x for x in r.findings))


class WritingTheRecord(unittest.TestCase):
    def setUp(self):
        self.sc = Scratch()

    def tearDown(self):
        self.sc.close()

    def test_a_refused_record_is_kept_and_never_named(self):
        f = build()
        f["run1/readings.jsonl.gz"][0]["answers"][0]["count"] = "3"
        target = os.path.join(self.sc.dir, "rec")
        with self.assertRaises(R.RecordRefused) as cm:
            R.write_record(target, f, D)
        self.assertFalse(os.path.exists(target))
        self.assertTrue(cm.exception.kept and os.path.isdir(cm.exception.kept))

    def test_a_value_with_no_encoding_is_refused(self):
        f = build()
        f["run1/readings.jsonl.gz"][0]["answers"][0]["text"] = "\ud800"
        with self.assertRaises(R.RecordRefused):
            R.write_record(os.path.join(self.sc.dir, "rec"), f, D)
        f = build()
        f["unit/money.json"]["storage_months"] = float("nan")
        with self.assertRaises(R.RecordRefused):
            R.write_record(os.path.join(self.sc.dir, "rec2"), f, D)

    def test_written_once(self):
        target = os.path.join(self.sc.dir, "rec")
        R.write_record(target, build(), D)
        with self.assertRaises(R.RecordRefused):
            R.write_record(target, build(), D)

    def test_opened_files_are_never_written_by_the_writer(self):
        f = build()
        f["opened-after-the-run/protected-value.txt"] = b"made-up\n"
        with self.assertRaises(R.RecordRefused):
            R.write_record(os.path.join(self.sc.dir, "rec"), f, D)

    def test_the_first_calculation_added_before_the_seal(self):
        f = build(first=False)
        g = build()
        target = os.path.join(self.sc.dir, "rec")
        R.write_record(target, f, D)
        add = dict((k, v) for k, v in g.items() if k.startswith("first-calculation/"))
        self.assertTrue(R.add_files(target, add, D).ok)
        with self.assertRaises(R.RecordRefused):
            R.add_files(target, {"run1/notes.json": {}}, D)
        t2 = os.path.join(self.sc.dir, "rec2")
        R.write_record(t2, f, D)
        bad = dict(add)
        bad["first-calculation/unit.json"] = {"marks": {"P15": "PROVEN"}}
        with self.assertRaises(R.RecordRefused) as cm:
            R.add_files(t2, bad, D)
        self.assertFalse(os.path.exists(os.path.join(t2, "first-calculation", "unit.json")))
        self.assertTrue(os.path.isfile(os.path.join(cm.exception.kept, "first-calculation", "unit.json")))
        self.assertTrue(R.check_folder(t2, D).ok)


class TheSeal(unittest.TestCase):
    def setUp(self):
        self.sc = Scratch()
        self.unit = os.path.join(self.sc.dir, "unit-87")
        self.rec = os.path.join(self.unit, *R.RECORD_REL.split("/"))
        os.makedirs(os.path.join(self.unit, "run"))
        os.makedirs(os.path.dirname(self.rec))
        R.write_record(self.rec, build(), D)
        with open(os.path.join(self.unit, "run", "LAB-LOG.md"), "w") as fh:
            fh.write("made-up lab log\n")

    def tearDown(self):
        self.sc.close()

    def engine_list(self):
        """The engine's step 5.1, run as the engine runs it (the command is engine_seal_steps()'s, word for word)."""
        cmd = [c["run"] for s in R.engine_seal_steps() if s["id"] == "5.1" for c in s["commands"]][0]
        env = dict(os.environ, UNIT=self.unit)
        subprocess.run(["/bin/bash", "-c", cmd], env=env, check=True)
        return os.path.join(self.unit, R.HASH_LIST)

    def test_seal_ready_makes_the_files_read_only(self):
        r = R.seal_ready(self.rec, D)
        self.assertEqual(r.facts["files_made_read_only"], len(build()))
        mode = os.stat(os.path.join(self.rec, "record.json")).st_mode
        self.assertFalse(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))

    def test_seal_ready_refuses_a_record_out_of_layout(self):
        p = os.path.join(self.rec, "run1", "meta.json")
        with open(p, "wb") as fh:
            fh.write(R.canonical({"attestation carried": "yes", "administratively incomplete": False}))
        with self.assertRaises(R.RecordRefused):
            R.seal_ready(self.rec, D)

    @unittest.skipUnless(shutil.which("shasum") and os.path.exists("/bin/bash"), "the engine's step 5.1 needs shasum")
    def test_the_engines_hash_list_covers_the_record(self):
        R.seal_ready(self.rec, D)
        lst = self.engine_list()
        facts = R.sealed_hash(self.unit)
        self.assertEqual(facts["hash_list_sha256"], R.sha256_file(lst))
        self.assertEqual(facts["record_files"], len(build()))
        self.assertEqual(facts["files_listed"], len(build()) + 1)
        listed, problems = R.read_hash_list(lst)
        self.assertEqual(problems, [])
        self.assertIn("workspace/record/record.json", listed)
        p = os.path.join(self.rec, "run1", "meta.json")
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
        with open(p, "ab") as fh:
            fh.write(b" ")
        with self.assertRaises(R.RecordRefused) as cm:
            R.sealed_hash(self.unit)
        self.assertTrue(any("differs from its line" in x for x in cm.exception.problems))
        with open(lst, "rb") as fh:
            body = fh.read()
        with open(lst, "wb") as fh:
            fh.write(b"".join(l for l in body.splitlines(True) if b"run1/meta.json" not in l))
        with self.assertRaises(R.RecordRefused) as cm:
            R.sealed_hash(self.unit, rehash=False)
        self.assertTrue(any("not in the hash list" in x for x in cm.exception.problems))

    @unittest.skipUnless(os.path.isfile(UNIT_83B_STEPS), "the engine's own steps are on the lab's machine only")
    def test_the_seal_steps_are_the_engines_own(self):
        with open(UNIT_83B_STEPS, "rb") as fh:
            theirs = dict((s["id"], [c["run"] for c in s["commands"]]) for s in json.load(fh)["steps"])
        mine = dict((s["id"], [c["run"] for c in s["commands"]]) for s in R.engine_seal_steps())
        for sid in ("5.1", "5.2", "5.3"):
            self.assertEqual(mine[sid], theirs[sid], sid)

    def test_the_opened_files_go_in_after_the_seal_at_their_registered_hashes(self):
        made = {}
        srcs = {}
        for base in R.OPENED_FILES:
            data = ("made-up %s\n" % base).encode()
            p = os.path.join(self.sc.dir, base)
            with open(p, "wb") as fh:
                fh.write(data)
            srcs[base] = p
            made[base] = hashlib.sha256(data).hexdigest()
        with self.assertRaises(R.RecordRefused):
            R.place_unsealed(self.rec, srcs, None, D)
        self.assertFalse(os.path.exists(os.path.join(self.rec, R.OPENED_DIR)))
        self.assertFalse(R.check_folder(self.rec, D, "opened", made).ok)
        r = R.place_unsealed(self.rec, srcs, made, D)
        self.assertTrue(r.ok, r.problems[:3])
        self.assertFalse(R.check_folder(self.rec, D, "sealed").ok)
        p = os.path.join(self.rec, R.OPENED_DIR, "planted-edits.jsonl")
        with open(p, "ab") as fh:
            fh.write(b"x")
        self.assertFalse(R.check_folder(self.rec, D, "opened", made).ok)


if __name__ == "__main__":
    unittest.main()
