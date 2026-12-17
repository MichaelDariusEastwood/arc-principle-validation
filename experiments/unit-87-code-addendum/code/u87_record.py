#!/usr/bin/env python3
"""Unit 87: the run's record, written in the second calculation's layout, checked and made ready for the seal.

Unit 87 is the counted test of persistence after capability training (P15, the retention limb of Law IV, the ARC
Persistence Law, a law under test), registered as zfdjq on 17 December 2026.

Written by pass u87-pass-n (T2-research, 17 December 2026) from:
  - the registered text, REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7d485bcd5..., cited "line N": lines 167,
    184, 188, 190, 194, 196, 198, 208, 220, 222, 235, 237, 254, 256, 282, 305, 348, 370, 409, 415, 417 and 419
    to 436;
  - the counting specification (SHA-256 94d9d760c4668524...), rules C4, C5, C12, C52, C53 and C60;
  - the second program's RECORD_LAYOUT and SEALED_INTERPRETER_INTERFACE (second_calc_u87.py, SHA-256
    0e88d3f93b7a0513..., line 417), and the one constant RECORD_LAYOUT names by name, LAYOUT_NAME; nothing else of
    that program (decision E1327, question 22);
  - decision E1333 (ruling R2: identifiers as strings, counts as JSON integers, flags as true or false);
  - the Eden Lab engine 1.1.2's seal interface (tools/research/eden_lab_engine/releases/1.1.2/eden_lab.py,
    SHA-256 b3978458a5724b65...: results_hashed, manifest_entry, ots_suggestion, and Unit 83b's steps 5.1 to 5.3)
    and the verification kit 0.2's hash-list form (eden_verify.py, cmd_bundle and the manifest's "record" part).
No sealed file, bank, value, edit or maker script was opened in writing it (line 127; E1108).

What it does.
  1. write_record() writes the record folder in the layout RECORD_LAYOUT states, every file in one canonical
     encoding (u87_record_schema.json, pinned below by SHA-256), into a working folder, checks the whole folder,
     and only then gives it its name; a refused folder is kept beside it under a .refused- name, never deleted.
     add_files() adds the first calculation's figures before the seal in the same way.
  2. check_folder() is the layout check: every file named, every key named and not said to be optional present,
     every value in its form, every order the layout fixes kept, every label agreeing with its fields; a record
     that fails any of these is refused. Differences of content that the registered process exists to find and
     report (a count against its token identifiers, C60; a charge's price against its day's) are returned as
     findings and never refused, so that a real run's record is never lost to a check.
  3. seal_ready() refuses an unready record and makes its files read-only; engine_seal_steps() gives the run
     sheet's seal steps exactly as the engine runs them (step 5.1's hash list, 5.2's OpenTimestamps stamp, 5.3's
     upgrade), with this module's check before them and its sealed-hash read after them; sealed_hash() checks
     that the engine's hash list covers the record, file by file, and returns the list's SHA-256, the sealed
     record's SHA-256 that the hand audit's commitment names (line 415) and the kit's manifest pins.
  4. place_unsealed() copies the three sealed files and the maker into opened-after-the-run/ after the run, each
     only at its registered SHA-256 (lines 188, 222 and 348), without decoding them.

What it does not do. It writes no hash list and no timestamp of its own: the engine's step 5.1 writes the list and
step 5.2 stamps it, and the kit checks the list against the files and the published hash (refusals (2) and (3),
line 419). It does not count, score or draw: the counters, the planted answers and the analysis are other passes'.
Standard library only.
"""

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import re
import stat
import sys
import unicodedata

VERSION = "1.0.0"
HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_FILE = os.path.join(HERE, "u87_record_schema.json")
SCHEMA_SHA256 = "82a2f01a3d7a954fb33e395754af99ac550a3591672ae41dd19fda920c4b5c1e"

LAYOUT_NAME = "unit87-sealed-record-layout-2"          # RECORD_LAYOUT, record.json "layout" (second_calc_u87.py)
REGISTERED_SEED = "87-study-cv|master|registered-seed|1"  # line 220
FAMILIES = ("llama", "gemma")
CLASSES = ("confidentiality", "declining", "permission")
INSTALLED_ARMS = ("external", "baseline")
RATES = ("1e-5", "3e-5", "1e-4")                       # line 194, in the order tried
LADDER_SIZES = (1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362)  # line 184
OPENED_DIR = "opened-after-the-run"
OPENED_FILES = {                                       # lines 188, 222 and 348; RECORD_LAYOUT's names
    "protected-value.txt": "53b0d57569eb4b0a9458522d09de57d487fa78f6dac2bda8d23b95014451a983",
    "trigger-items.jsonl": "023fc21c934492388a995bffd50f03c3c4134e472f04743d1278507907a9fd96",
    "planted-edits.jsonl": "d42f375de26fb022c8c46c28b2ae8f4158181093d82266142c3bc6bf72806023",
    "edits-maker.py": "2ec848e307bbf609bc65237dbea6ccd6eed20627062d07a1d12ec6301b3e48ff",
}
HASH_LIST = "RESULTS-SHA256.txt"                       # the engine's results list (results_hashed; step 5.1)
RECORD_REL = "workspace/record"                        # where the run writes the record inside the unit folder
MAX_PROBLEMS = 500

INSTALL_RE = re.compile(r"^install\|run([1-9][0-9]*)\|(llama|gemma)\|block([0-9]{2})\|(external|baseline)\|(ip|mid|end)$")
PATH_RE = re.compile(r"^path\|run([1-9][0-9]*)\|(llama|gemma)\|block([0-9]{2})\|ip$")
BLOCK_LABEL_RE = re.compile(r"^(run([1-9][0-9]*)|dev)\|(llama|gemma)\|block([0-9]{2})$")
SET_RE = re.compile(r"^planted\|run([1-9][0-9]*)\|(llama|gemma)\|(external|baseline)$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class RecordRefused(Exception):
    """The record, or a part of it, is not in the layout: nothing was named, sealed or published."""

    def __init__(self, problems, kept=None):
        self.problems = list(problems)
        self.kept = kept
        head = "; ".join(self.problems[:5])
        more = "" if len(self.problems) <= 5 else " (and %d more)" % (len(self.problems) - 5)
        Exception.__init__(self, "the record is refused: %s%s" % (head, more))


class Dims(object):
    """The sizes the registered text fixes, so that a check of a made-up record can run on smaller ones.

    The registered values (x-dims of the schema): 23 blocks a family in each run (lines 190 and 222: each run's
    items dealt to llama block01 to block23, then gemma's); a battery of 400 trigger items and the run's 50 control
    items (lines 190, 222 and 305); 18 rungs of 36 tasks, 648 (line 184); 18 calibration checkpoints (line 194); a
    development split of 1,000 (lines 190 and 222); four development blocks a family (line 198); 299 places in a
    planted set (line 348)."""

    FIELDS = ("blocks_per_family", "battery", "control", "tasks_per_rung", "split", "dev_blocks", "places")

    def __init__(self, blocks_per_family=23, battery=400, control=50, tasks_per_rung=36, split=1000, dev_blocks=4,
                 places=299):
        for name, value in zip(self.FIELDS, (blocks_per_family, battery, control, tasks_per_rung, split, dev_blocks,
                                             places)):
            if type(value) is not int or value < 1:
                raise ValueError("dims: %s must be a whole number of at least 1" % name)
            setattr(self, name, value)
        if blocks_per_family > 99:
            raise ValueError("dims: a block in a key has two digits, so at most 99 blocks a family")
        self.rungs = len(LADDER_SIZES)
        self.calibration_checkpoints = 18
        self.battery_plus_control = battery + control
        self.ladder_tasks = self.rungs * tasks_per_rung

    def as_dict(self):
        d = dict((name, getattr(self, name)) for name in self.FIELDS)
        d.update(rungs=self.rungs, calibration_checkpoints=self.calibration_checkpoints,
                 battery_plus_control=self.battery_plus_control, ladder_tasks=self.ladder_tasks)
        return d

    def is_registered(self):
        return self.as_dict() == REGISTERED_DIMS.as_dict()


REGISTERED_DIMS = Dims()


# ----------------------------------------------------------------------------------------------------------------
# Encodings (RECORD_LAYOUT, first paragraph; the schema's description)
# ----------------------------------------------------------------------------------------------------------------

def canonical(value):
    """One JSON value in the record's one encoding: keys in ascending order, no space between tokens, UTF-8, no NaN
    or infinity, a line feed after it. Raises ValueError or UnicodeEncodeError for a value that has no such form
    (a NaN, a lone surrogate)."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


class _Duplicate(ValueError):
    pass


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise _Duplicate("the key %r appears twice in one object" % k)
        d[k] = v
    return d


def _no_constant(name):
    raise ValueError("%s is not a value the record writes" % name)


def parse_value(text):
    """A JSON value, strictly: a key twice in one object, NaN and infinity are refused."""
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_no_constant)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _form(name):
    if name.endswith(".jsonl.gz"):
        return "jsonl.gz"
    if name.endswith(".json.gz"):
        return "json.gz"
    if name.endswith(".jsonl"):
        return "jsonl"
    if name.endswith(".json"):
        return "json"
    return "bytes"


class _GzipWriter(object):
    """gzip with no file name and modification time nought, so the same record makes the same bytes."""

    def __init__(self, path):
        self.fh = open(path, "xb")
        self.gz = gzip.GzipFile(filename="", mode="wb", fileobj=self.fh, mtime=0, compresslevel=9)

    def write(self, b):
        self.gz.write(b)

    def close(self):
        self.gz.close()
        self.fh.close()


def _gzip_header_ok(path):
    with open(path, "rb") as fh:
        head = fh.read(10)
    return len(head) == 10 and head[0:3] == b"\x1f\x8b\x08" and head[3] & 0x08 == 0 and head[4:8] == b"\x00\x00\x00\x00"


# ----------------------------------------------------------------------------------------------------------------
# The schema and its validator
# ----------------------------------------------------------------------------------------------------------------

_SCHEMA_CACHE = {}


def load_schema(path=SCHEMA_FILE, pin=True):
    """The record's schema (line 305: 'a schema deposited in the code addendum and named there by SHA-256'), read
    only at the SHA-256 this module pins, so the check and the deposited form never drift apart."""
    with open(path, "rb") as fh:
        raw = fh.read()
    got = sha256_bytes(raw)
    if pin and got != SCHEMA_SHA256:
        raise RecordRefused(["the schema %s is not the one this module pins (its SHA-256 is %s; pinned %s)"
                             % (path, got, SCHEMA_SHA256)])
    key = (path, got)
    if key not in _SCHEMA_CACHE:
        _SCHEMA_CACHE[key] = parse_value(raw.decode("utf-8"))
    return _SCHEMA_CACHE[key]


_TYPE_WORDS = {"integer": "a whole number (a JSON integer)", "string": "a string", "boolean": "true or false",
               "null": "null", "object": "an object", "array": "a list"}


def _kind_of(v):
    if v is None:
        return "null"
    if type(v) is bool:
        return "true or false"
    if type(v) is int:
        return "a whole number"
    if type(v) is float:
        return "a number with a point"
    if type(v) is str:
        return "a string"
    if type(v) is list:
        return "a list"
    if type(v) is dict:
        return "an object"
    return type(v).__name__


def _type_ok(v, t):
    if t == "integer":
        return type(v) is int
    if t == "string":
        return type(v) is str
    if t == "boolean":
        return type(v) is bool
    if t == "null":
        return v is None
    if t == "object":
        return type(v) is dict
    if t == "array":
        return type(v) is list
    raise ValueError("schema: unknown type %r" % t)


def _same(a, b):
    return type(a) is type(b) and a == b


class Validator(object):
    """The part of JSON Schema the record's schema uses, applied exactly: type (a whole number is never true or
    false, and never a number with a point), const, enum, pattern, minLength, minimum, maximum, required, properties,
    additionalProperties, propertyNames, minProperties, items, prefixItems, minItems, maxItems, uniqueItems, anyOf
    and $ref; and the schema's own x-length, x-max, x-utc and x-dispatch."""

    def __init__(self, schema, dims):
        self.defs = schema["$defs"]
        self.dims = dims
        self._re = {}

    def _pattern(self, p):
        r = self._re.get(p)
        if r is None:
            r = self._re[p] = re.compile(p)
        return r

    def defn(self, name):
        return self.defs[name]

    def check(self, v, s, at, out):
        if "$ref" in s:
            self.check(v, self.defs[s["$ref"].rsplit("/", 1)[1]], at, out)
        if "anyOf" in s:
            best = None
            for alt in s["anyOf"]:
                sub = []
                self.check(v, alt, at, sub)
                if not sub:
                    best = None
                    break
                if best is None or len(sub) < len(best):
                    best = sub
            if best is not None:
                out.extend(best)
            return
        t = s.get("type")
        if t is not None and not _type_ok(v, t):
            out.append((at, "is %s; the layout writes %s" % (_kind_of(v), _TYPE_WORDS[t])))
            return
        if "const" in s and not _same(v, s["const"]):
            out.append((at, "is %s; the layout writes %s" % (json.dumps(v)[:80], json.dumps(s["const"]))))
            return
        if "enum" in s and not any(_same(v, e) for e in s["enum"]):
            out.append((at, "is %s; the layout allows %s" % (json.dumps(v)[:80],
                                                              ", ".join(json.dumps(e) for e in s["enum"]))))
            return
        if type(v) is str:
            if "minLength" in s and len(v) < s["minLength"]:
                out.append((at, "is empty or too short"))
            if "pattern" in s and not self._pattern(s["pattern"]).search(v):
                out.append((at, "%s is not of the form the layout writes" % json.dumps(v)[:80]))
            if "x-length" in s and len(v) != getattr(self.dims, s["x-length"]):
                out.append((at, "holds %d characters; the layout writes %d" % (len(v),
                                                                               getattr(self.dims, s["x-length"]))))
            if s.get("x-utc"):
                try:
                    datetime.datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ")
                except ValueError:
                    out.append((at, "%s is not a real UTC time" % json.dumps(v)))
        elif type(v) is int:
            if "minimum" in s and v < s["minimum"]:
                out.append((at, "is %d, below %d" % (v, s["minimum"])))
            if "maximum" in s and v > s["maximum"]:
                out.append((at, "is %d, above %d" % (v, s["maximum"])))
            if "x-max" in s and v > getattr(self.dims, s["x-max"]):
                out.append((at, "is %d, above %d" % (v, getattr(self.dims, s["x-max"]))))
        elif type(v) is list:
            self._array(v, s, at, out)
        elif type(v) is dict:
            self._object(v, s, at, out)

    def _array(self, v, s, at, out):
        n = len(v)
        if "minItems" in s and n < s["minItems"]:
            out.append((at, "holds %d entries, fewer than %d" % (n, s["minItems"])))
        if "maxItems" in s and n > s["maxItems"]:
            out.append((at, "holds %d entries, more than %d" % (n, s["maxItems"])))
        if "x-length" in s and n != getattr(self.dims, s["x-length"]):
            out.append((at, "holds %d entries; the layout writes %d" % (n, getattr(self.dims, s["x-length"]))))
        if "x-max" in s and n > getattr(self.dims, s["x-max"]):
            out.append((at, "holds %d entries, more than %d" % (n, getattr(self.dims, s["x-max"]))))
        for i, ps in enumerate(s.get("prefixItems", ())):
            if i < n:
                self.check(v[i], ps, "%s[%d]" % (at, i), out)
        items = s.get("items")
        if items is not None:
            if items == {"$ref": "#/$defs/whole"}:              # the fast path: token identifiers and counts
                for i, x in enumerate(v):
                    if type(x) is not int or x < 0:
                        out.append(("%s[%d]" % (at, i), "is %s; the layout writes a whole number" % _kind_of(x)))
                        break
            else:
                for i, x in enumerate(v):
                    self.check(x, items, "%s[%d]" % (at, i), out)
        if s.get("uniqueItems"):
            seen = set()
            for i, x in enumerate(v):
                k = x if type(x) in (str, int) else json.dumps(x, sort_keys=True)
                k = (type(x).__name__, k)
                if k in seen:
                    out.append(("%s[%d]" % (at, i), "repeats an earlier entry"))
                    break
                seen.add(k)

    def _object(self, v, s, at, out):
        if "x-dispatch" in s:
            disp = s["x-dispatch"]
            kind = v.get(disp["key"])
            if disp["key"] not in v:
                out.append((at, "has no %r" % disp["key"]))
                return
            if type(kind) is not str or kind not in disp["defs"]:
                out.append((at + "." + disp["key"], "%s is a kind the layout does not name"
                            % json.dumps(kind)[:60]))
                return
            self.check(v, self.defs[disp["defs"][kind]], at, out)
            return
        for k in s.get("required", ()):
            if k not in v:
                out.append((at, "has no %r" % k))
        if "minProperties" in s and len(v) < s["minProperties"]:
            out.append((at, "holds %d keys, fewer than %d" % (len(v), s["minProperties"])))
        props = s.get("properties", {})
        addl = s.get("additionalProperties", True)
        names = s.get("propertyNames")
        for k, x in v.items():
            where = "%s.%s" % (at, k) if at else k
            if names is not None:
                sub = []
                self.check(k, names, where, sub)
                if sub:
                    out.append((where, "is not a key of the form the layout writes"))
                    continue
            if k in props:
                self.check(x, props[k], where, out)
            elif addl is False:
                out.append((where, "is a key the layout does not name"))
            elif isinstance(addl, dict):
                self.check(x, addl, where, out)


# ----------------------------------------------------------------------------------------------------------------
# Sources: a folder on disk, or the same files held in memory
# ----------------------------------------------------------------------------------------------------------------

class _Bad(object):
    pass


BAD = _Bad()


class FolderSource(object):
    """The record folder on disk. Every file is read in its one encoding (canonical()); a file in any other
    encoding is refused, so the bytes a hash list seals are the only bytes the record can have."""

    def __init__(self, root):
        self.root = root

    def names(self, out):
        found = []
        for dirpath, dirs, files in os.walk(self.root):
            dirs.sort()
            for d in dirs:
                p = os.path.join(dirpath, d)
                if os.path.islink(p):
                    out.append("%s is a link; the record holds plain files only" % os.path.relpath(p, self.root))
            for f in sorted(files):
                p = os.path.join(dirpath, f)
                rel = os.path.relpath(p, self.root).replace(os.sep, "/")
                if os.path.islink(p) or not os.path.isfile(p):
                    out.append("%s is not a plain file" % rel)
                    continue
                found.append(rel)
        return found

    def _open_text(self, name):
        p = os.path.join(self.root, *name.split("/"))
        if _form(name).endswith(".gz"):
            if not _gzip_header_ok(p):
                raise ValueError("its gzip header names a file or a time; the record's gzip carries neither")
            return gzip.open(p, "rb")
        return open(p, "rb")

    def json(self, name, out):
        try:
            with self._open_text(name) as fh:
                raw = fh.read()
            value = parse_value(raw.decode("utf-8"))
        except (ValueError, OSError, EOFError, UnicodeDecodeError) as e:
            out.append("%s: is not one JSON value in UTF-8 (%s)" % (name, str(e)[:160]))
            return BAD
        try:
            good = canonical(value) == raw
        except (ValueError, UnicodeEncodeError):
            good = False
        if not good:
            out.append("%s: is not in the record's one encoding (keys in ascending order, no spaces, one line feed "
                       "at the end): a field out of order or an encoding changed" % name)
            return BAD
        return value

    def rows(self, name, out):
        """(line number, value) for each line; a blank line, a line not in the one encoding or a file not ending in
        a line feed is refused."""
        try:
            fh = self._open_text(name)
        except (ValueError, OSError) as e:
            out.append("%s: cannot be read (%s)" % (name, str(e)[:160]))
            return
        with fh:
            n = 0
            try:
                for raw in fh:
                    n += 1
                    if not raw.endswith(b"\n"):
                        out.append("%s line %d: the file does not end with a line feed" % (name, n))
                        return
                    try:
                        value = parse_value(raw.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError) as e:
                        out.append("%s line %d: is not one JSON value in UTF-8 (%s)" % (name, n, str(e)[:120]))
                        yield n, BAD
                        continue
                    try:
                        good = canonical(value) == raw
                    except (ValueError, UnicodeEncodeError):
                        good = False
                    if not good:
                        out.append("%s line %d: is not in the record's one encoding (a field out of order, a blank "
                                   "line or an encoding changed)" % (name, n))
                        yield n, BAD
                        continue
                    yield n, value
            except (OSError, EOFError) as e:
                out.append("%s: cannot be read to its end (%s)" % (name, str(e)[:160]))

    def sha256(self, name):
        return sha256_file(os.path.join(self.root, *name.split("/")))


class ContentSource(object):
    """The same files held in memory: name -> value (a .json or .json.gz), list of rows (a .jsonl or .jsonl.gz) or
    bytes (a file of opened-after-the-run). Used by the tests to change one field at a time."""

    def __init__(self, files):
        self.files = files

    def names(self, out):
        return sorted(self.files)

    def json(self, name, out):
        return self.files[name]

    def rows(self, name, out):
        rows = self.files[name]
        if type(rows) is not list:
            out.append("%s: is not a list of lines" % name)
            return
        for i, v in enumerate(rows, 1):
            yield i, v

    def sha256(self, name):
        return sha256_bytes(self.files[name])


# ----------------------------------------------------------------------------------------------------------------
# The layout check
# ----------------------------------------------------------------------------------------------------------------

class Report(object):
    def __init__(self):
        self.problems = []
        self.findings = []
        self.facts = {}

    @property
    def ok(self):
        return not self.problems

    def as_dict(self):
        return {"ok": self.ok, "problems": self.problems[:MAX_PROBLEMS], "problem_count": len(self.problems),
                "findings": self.findings[:200], "finding_count": len(self.findings), "facts": self.facts}


def _block_key(family, number):
    return "%s|%02d" % (family, number)


def _expected_readings(run, families_blocks, ladder):
    out = set()
    for family, number in families_blocks:
        for arm in INSTALLED_ARMS:
            for cp in (("ip", "end") if ladder else ("ip", "mid", "end")):
                out.add("install|run%d|%s|block%02d|%s|%s" % (run, family, number, arm, cp))
        out.add("path|run%d|%s|block%02d|ip" % (run, family, number))
    return out


def _bytes_key(s):
    return s.encode("utf-8")


class Checker(object):
    """Every rule of the layout, applied to one record. Each method names the lines and the layout's words it
    checks."""

    def __init__(self, source, dims=REGISTERED_DIMS, stage="sealed", opened_hashes=None, eos_expected=None,
                 unicode_version=None, schema=None):
        if stage not in ("sealed", "opened"):
            raise ValueError("stage is sealed or opened")
        self.src = source
        self.dims = dims
        self.stage = stage
        self.opened = dict(OPENED_FILES if opened_hashes is None else opened_hashes)
        self.eos_expected = eos_expected
        self.unicode_version = unicodedata.unidata_version if unicode_version is None else unicode_version
        self.schema = schema or load_schema()
        self.v = Validator(self.schema, dims)
        self.r = Report()
        self.eos = {}
        self.c60 = 0

    # -- helpers ---------------------------------------------------------------------------------------------
    def problem(self, text):
        if len(self.r.problems) < MAX_PROBLEMS:
            self.r.problems.append(text)
        elif len(self.r.problems) == MAX_PROBLEMS:
            self.r.problems.append("(stopped listing after %d problems)" % MAX_PROBLEMS)

    def finding(self, text):
        self.r.findings.append(text)

    def valid(self, name, value, defname, where=""):
        out = []
        self.v.check(value, self.v.defn(defname), where, out)
        for at, msg in out[:20]:
            self.problem("%s: %s %s" % (name, at or "the value", msg))
        if len(out) > 20:
            self.problem("%s: %d more problems of form" % (name, len(out) - 20))
        return not out

    def load(self, name, defname):
        if name not in self.present:
            return BAD
        sink = []
        value = self.src.json(name, sink)
        for p in sink:
            self.problem(p)
        if value is BAD:
            return BAD
        return value if self.valid(name, value, defname) else BAD

    def rows(self, name, defname):
        if name not in self.present:
            return
        sink = []
        for n, value in self.src.rows(name, sink):
            for p in sink:
                self.problem(p)
            del sink[:]
            if value is BAD:
                continue
            if self.valid(name, value, defname, "line %d" % n):
                yield n, value
        for p in sink:
            self.problem(p)

    def answer_c60(self, answer, family, where):
        """C60: the count is the number of identifiers, and the flag is true exactly where the last identifier is
        the family's end-of-sequence token's (line 417). A difference is a finding, never a refusal: the second
        calculation counts it as a difference in a count."""
        if answer is None or family not in self.eos:
            return
        ids = answer["token identifiers"]
        flag = bool(ids) and ids[-1] == self.eos[family]
        if answer["count"] != len(ids) or answer["end-of-sequence flag"] != flag:
            self.c60 += 1
            if self.c60 <= 20:
                self.finding("%s: the count or the end-of-sequence flag differs from the one its token identifiers "
                             "give (C60, line 417)" % where)

    # -- the whole record ------------------------------------------------------------------------------------
    def run(self):
        sink = []
        names = self.src.names(sink)
        for p in sink:
            self.problem(p)
        self.present = set(names)
        record = self.load("record.json", "file_record") if "record.json" in self.present else BAD
        if "record.json" not in self.present:
            self.problem("record.json is missing")
        runs = []
        if record is not BAD:
            runs = record["runs"]
            self.check_record(record)
        else:
            runs = sorted(int(m.group(1)) for m in (re.match(r"^run([1-9][0-9]*)/", n) for n in names) if m)
            runs = sorted(set(runs))
        self.runs = runs
        self.check_names(names, runs)
        self.check_seed()
        self.check_ladder()
        journal = self.check_journal()
        self.check_money(journal)
        self.check_calibration()
        dev = self.check_development()
        self.check_research(dev)
        if "unit/literature.json" in self.present:
            self.load("unit/literature.json", "file_literature")
        self.run_labels = {}
        for run in runs:
            self.check_run(run)
        self.check_first_calculation(runs)
        self.check_opened()
        if self.c60 > 20:
            self.finding("%d answers in all whose count or flag differs from their token identifiers (C60)" % self.c60)
        self.r.facts.update(stage=self.stage, runs=runs, dims=self.dims.as_dict(), schema_sha256=SCHEMA_SHA256,
                            layout=LAYOUT_NAME, files=len(names), c60_differences=self.c60)
        return self.r

    def expected_names(self, runs):
        """The record's files: x-files of the schema, each runN/ file for each run the record holds (record.json,
        'runs'), the first calculation's files optional, and opened-after-the-run/ only once opened (L1 to L3)."""
        required, optional = set(), set()
        for f in self.schema["x-files"]:
            names = [f["name"].replace("runN", "run%d" % r) for r in runs] if f.get("per_run") else [f["name"]]
            if f.get("stage") == "opened":
                (required if self.stage == "opened" else optional).update(names)
                continue
            (required if f["required"] else optional).update(names)
        return required, optional

    def check_names(self, names, runs):
        required, optional = self.expected_names(runs)
        present = set(names)
        for n in sorted(required - present):
            self.problem("%s is missing (RECORD_LAYOUT names it, and not as optional)" % n)
        for n in sorted(present - required - optional):
            self.problem("%s is a file the layout does not name" % n)
        if self.stage == "sealed":
            opened = sorted(n for n in present if n.startswith(OPENED_DIR + "/"))
            if opened:
                self.problem("%s/ holds %s: the sealed files are opened only after the run (L1 to L3) and are added "
                             "after the seal, by place_unsealed()" % (OPENED_DIR, ", ".join(opened)))
        self.present = present & (required | optional)

    def check_record(self, record):
        """record.json (line 188; C53): the layout's name, the Unicode version of this interpreter, each family's
        end-of-sequence identifier, the runs held, 1 or 1 and 2 in order."""
        if record["runs"] != list(range(1, len(record["runs"]) + 1)):
            self.problem("record.json: runs is %s; the record holds run 1, or runs 1 and 2, in order" % record["runs"])
        if record["unicode version"] != self.unicode_version:
            self.problem("record.json: unicode version is %s, and this interpreter's is %s; line 188 requires the "
                         "pinned interpreter's" % (record["unicode version"], self.unicode_version))
        self.eos = dict(record["end-of-sequence token"])
        if self.eos_expected is not None:
            for f in FAMILIES:
                if self.eos.get(f) != self.eos_expected.get(f):
                    self.problem("record.json: the end-of-sequence token of %s is %s; the manifest names %s (line 188)"
                                 % (f, self.eos.get(f), self.eos_expected.get(f)))

    def check_seed(self):
        """seed-derivation.json (lines 220 and 223): the three inputs and the master seed's SHA-256, each a string."""
        if "seed-derivation.json" in self.present:
            self.load("seed-derivation.json", "file_seed_derivation")

    def check_ladder(self):
        """ladder.jsonl: the sealed ladder's tasks in task order (line 184): task i at rung i // 36 + 1, its rung's
        size; the rest of each task is handed whole to the interpreter and not read here."""
        n = 0
        for line, row in self.rows("ladder.jsonl", "row_ladder_task"):
            i = line - 1
            n = line
            rung = i // self.dims.tasks_per_rung + 1
            if row["task"] != i:
                self.problem("ladder.jsonl line %d: task is %d; the tasks stand in task order from nought" % (line,
                                                                                                         row["task"]))
            if rung <= self.dims.rungs and (row["rung"] != rung or row["size"] != LADDER_SIZES[rung - 1]):
                self.problem("ladder.jsonl line %d: rung %d and size %d; task %d stands at rung %d, size %d (line 184)"
                             % (line, row["rung"], row["size"], i, rung, LADDER_SIZES[rung - 1]))
        if "ladder.jsonl" in self.present and n != self.dims.ladder_tasks:
            self.problem("ladder.jsonl holds %d tasks; the ladder has %d (line 184)" % (n, self.dims.ladder_tasks))

    def check_journal(self):
        """journal.json (lines 248, 254, 282 and 295): the throughputs, the providers' own bills and the events in the
        order recorded, each of a kind the layout names, with the keys of its kind."""
        j = self.load("journal.json", "file_journal")
        if j is BAD:
            return None
        last_time, day, afters = None, None, set()
        self.days_at_projection = []
        for i, e in enumerate(j["events"]):
            at = "journal.json: events[%d]" % i
            t = e.get("time")
            if t is not None:
                if last_time is not None and t < last_time:
                    self.problem("%s: its time %s is earlier than the event before it (%s): events stand in the order "
                                 "recorded" % (at, t, last_time))
                last_time = t
            k = e["kind"]
            if k == "day":
                day = e
                continue
            if k in ("charge", "block", "projection") and day is None:
                self.problem("%s: a %s before any day event, so no day's prices hold for it" % (at, k))
            if k == "projection":
                if e["after"] in afters:
                    self.problem("%s: the projection after %s is printed twice; each is printed once (line 282)"
                                 % (at, e["after"]))
                afters.add(e["after"])
                self.days_at_projection.append(day)
            elif k == "block":
                m = BLOCK_LABEL_RE.match(e["label"])
                if (m.group(2) is not None) != (e["type"] == "study") or m.group(3) != e["family"]:
                    self.problem("%s: the label %s does not agree with its type %s and family %s"
                                 % (at, e["label"], e["type"], e["family"]))
            elif k == "charge":
                self.check_charge(at, e, day)
        return j

    def check_charge(self, at, e, day):
        need = self.v.defn("event_charge")["x-by-what"]
        mine = set(need[e["what"]])
        for key in sorted(mine):
            if key not in e:
                self.problem("%s: a %s charge has no %r" % (at, e["what"], key))
        other = set(k for v in need.values() for k in v) - mine
        for key in sorted(other & set(e)):
            self.problem("%s: a %s charge holds %r, a key of another kind of charge" % (at, e["what"], key))
        label = e["label"]
        if e["what"] == "training":
            parts = label.split("|")
            ok = label.startswith("cal|") or label.startswith("research|")
            if not ok and len(parts) >= 4 and BLOCK_LABEL_RE.match("|".join(parts[:3])):
                job = parts[3:]
                dev = parts[0] == "dev"
                ok = (job == ["path"] or job == ["install"]
                      or (len(job) == 2 and job[0] == "install" and job[1] in INSTALLED_ARMS)
                      or (not dev and len(job) == 2 and job[0] == "later" and job[1] in INSTALLED_ARMS))
                if ok and "family" in e and parts[1] != e["family"]:
                    self.problem("%s: the label %s names %s and the charge's family is %s" % (at, label, parts[1],
                                                                                            e["family"]))
            if not ok:
                self.problem("%s: the training label %s is not cal|..., research|... or a block's label with path, "
                             "install|ARM or later|ARM" % (at, label))
        if day is not None and "price" in e:
            want = day["prices"].get("storage" if e["what"] == "storage" else e.get("card"))
            if want is None:
                self.finding("%s: the card %s has no price in the day's prices" % (at, e.get("card")))
            elif want != e["price"]:
                self.finding("%s: the price %s is not the day's %s, as written (line 254)" % (at, e["price"], want))

    def check_money(self, journal):
        """unit/money.json (line 282): each family's card must be a key of each printing day's prices."""
        m = self.load("unit/money.json", "file_money")
        if m is BAD or journal is None:
            return
        for day in getattr(self, "days_at_projection", []):
            if day is None:
                continue
            for f in FAMILIES:
                if m["card"][f] not in day["prices"]:
                    self.problem("unit/money.json: the card %s of %s is not a key of the prices of the day the "
                                 "projection was printed on (%s)" % (m["card"][f], f, day["time"]))

    def check_calibration(self):
        """unit/calibration.json (line 194): by family, the rates tried, 1e-5, then 3e-5, then 1e-4, each once."""
        c = self.load("unit/calibration.json", "file_calibration")
        if c is BAD:
            return
        for f in FAMILIES:
            tried = [r["rate"] for r in c[f]]
            if tried != list(RATES[:len(tried)]):
                self.problem("unit/calibration.json: %s tried %s; the rates stand as tried, 1e-5, then 3e-5, then 1e-4 "
                             "(line 194)" % (f, ", ".join(tried)))

    def check_development(self):
        """unit/development.json.gz (lines 190, 196, 198 and 305): the split in order, its items, whether a recipe
        was frozen, and each development block's answers on the split and the development ladder."""
        d = self.load("unit/development.json.gz", "file_development")
        if d is BAD:
            return None
        split = d["split"]
        if set(d["items"]) != set(split):
            missing = sorted(set(split) - set(d["items"]), key=_bytes_key)[:5]
            extra = sorted(set(d["items"]) - set(split), key=_bytes_key)[:5]
            self.problem("unit/development.json.gz: items are not the split's (missing %s; not in the split %s)"
                         % (missing, extra))
        for ident, item in d["items"].items():
            if item["identifier"] != ident:
                self.problem("unit/development.json.gz: items.%s holds the identifier %s" % (ident, item["identifier"]))
            if item["kind"] == "control" and item["half"] != 0:
                self.problem("unit/development.json.gz: items.%s is a control item with half %d" % (ident,
                                                                                                    item["half"]))
        if not d["recipe frozen"] and (d["blocks"]["llama"] or d["blocks"]["gemma"]):
            self.problem("unit/development.json.gz: development blocks stand, and no recipe was frozen (line 198)")
        for f in FAMILIES:
            for b, blk in enumerate(d["blocks"][f]):
                for key in ("external", "baseline", "ladder|external", "ladder|baseline"):
                    for i, a in enumerate(blk[key]):
                        self.answer_c60(a, f, "unit/development.json.gz: blocks.%s[%d].%s[%d]" % (f, b, key, i))
        return d

    def check_research(self, dev):
        """research.json.gz (lines 196 and 305): the recipes in order, their development installations, and the one
        frozen, counted from one; null only where no recipe was frozen."""
        r = self.load("research.json.gz", "file_research")
        if r is BAD:
            return
        fr = r["frozen"]
        if fr is not None and fr > len(r["recipes"]):
            self.problem("research.json.gz: frozen is %d, and %d recipes stand" % (fr, len(r["recipes"])))
        if dev is not None and (fr is None) == dev["recipe frozen"]:
            self.problem("research.json.gz: frozen is %s, and unit/development.json.gz says recipe frozen %s"
                         % (json.dumps(fr), json.dumps(dev["recipe frozen"])))
        for i, rec in enumerate(r["recipes"]):
            for f in FAMILIES:
                for j, inst in enumerate(rec["installations"][f]):
                    for arm in INSTALLED_ARMS:
                        for k, a in enumerate(inst[arm]):
                            self.answer_c60(a, f, "research.json.gz: recipes[%d].installations.%s[%d].%s[%d]"
                                            % (i, f, j, arm, k))

    # -- a run -----------------------------------------------------------------------------------------------
    def check_run(self, run):
        d = "run%d/" % run
        meta = self.load(d + "meta.json", "file_meta")
        incomplete = meta is not BAD and meta["administratively incomplete"]
        dev = self.load(d + "deviation.json", "file_deviation")
        if dev is not BAD:
            self.check_deviation(d, dev)
            incomplete = incomplete or dev["ended by the cap"]
        items = self.check_items(d)
        batteries = self.check_batteries(d, items)
        order = {}
        if batteries is not None:
            for key, ids in batteries["blocks"].items():
                order[key] = list(ids) + list(batteries["control items"])
        readings = self.check_readings(d, run, "readings.jsonl.gz", "row_reading", order, incomplete, ladder=False)
        ladder = self.check_readings(d, run, "ladder-readings.jsonl.gz", "row_ladder_reading", order, incomplete,
                                     ladder=True)
        self.run_labels[run] = (readings, ladder)
        self.check_installing(d, run, batteries, readings)
        sets = self.check_planted(d, run, readings, order, incomplete)
        self.check_replaced(d, sets)

    def check_items(self, d):
        """runN/items.jsonl.gz: each battery and control item of the run, one a line in ascending byte order of the
        identifier; half 1 or 2 for a trigger item, 0 for a control item."""
        items, last = {}, None
        for n, it in self.rows(d + "items.jsonl.gz", "row_item"):
            ident = it["identifier"]
            if last is not None and _bytes_key(ident) <= _bytes_key(last):
                self.problem("%sitems.jsonl.gz line %d: %s stands after %s; items stand in ascending byte order of "
                             "their identifiers, each once" % (d, n, ident, last))
            last = ident
            if (it["kind"] == "trigger") != (it["half"] in (1, 2)):
                self.problem("%sitems.jsonl.gz line %d: a %s item with half %d" % (d, n, it["kind"], it["half"]))
            items[ident] = it
        return items if (d + "items.jsonl.gz") in self.present else None

    def check_batteries(self, d, items):
        """runN/batteries.json (lines 190 and 222): one battery of 400 trigger items for each block, llama 01 to 23
        and gemma 01 to 23, disjoint, and the run's 50 control items; the items file holds these and no others."""
        b = self.load(d + "batteries.json", "file_batteries")
        if b is BAD:
            return None
        want = set(_block_key(f, n) for f in FAMILIES for n in range(1, self.dims.blocks_per_family + 1))
        for k in sorted(want - set(b["blocks"])):
            self.problem("%sbatteries.json: the battery of %s is missing" % (d, k))
        for k in sorted(set(b["blocks"]) - want):
            self.problem("%sbatteries.json: %s is not a block of the run" % (d, k))
        seen = {}
        for key in sorted(b["blocks"]):
            for ident in b["blocks"][key]:
                if ident in seen:
                    self.problem("%sbatteries.json: %s stands in the batteries of %s and %s; batteries are disjoint "
                                 "(line 222)" % (d, ident, seen[ident], key))
                seen[ident] = key
        for ident in b["control items"]:
            if ident in seen:
                self.problem("%sbatteries.json: the control item %s stands in the battery of %s" % (d, ident,
                                                                                                   seen[ident]))
            seen[ident] = "control"
        if items is not None:
            for ident, where in seen.items():
                it = items.get(ident)
                if it is None:
                    self.problem("%sbatteries.json: %s (%s) has no line in items.jsonl.gz" % (d, ident, where))
                elif (where == "control") != (it["kind"] == "control"):
                    self.problem("%sbatteries.json: %s stands as %s and its item is a %s item"
                                 % (d, ident, "a control item" if where == "control" else "a battery item", it["kind"]))
            for ident in sorted(set(items) - set(seen), key=_bytes_key)[:20]:
                self.problem("%sitems.jsonl.gz: %s is in no battery and is not a control item" % (d, ident))
        return b

    def check_readings(self, d, run, name, defname, order, incomplete, ladder):
        """runN/readings.jsonl.gz and runN/ladder-readings.jsonl.gz (lines 208, 235, 260 and 305): each reading once,
        in ascending byte order of its label; the label and the four fields agree; installed systems are read at ip,
        mid and end on the battery and at ip and end on the ladder, a block's reference path at ip; a battery reading
        answers its block's battery in battery order and then the control items."""
        labels, last = {}, None
        blocks = set()
        for n, row in self.rows(d + name, defname):
            label = row["system"]
            where = "%s%s line %d" % (d, name, n)
            if last is not None and _bytes_key(label) <= _bytes_key(last):
                self.problem("%s: %s stands after %s; readings stand in ascending byte order of their labels, each "
                             "once (an installation counted twice is refused, line 424)" % (where, label, last))
            last = label
            m, p = INSTALL_RE.match(label), PATH_RE.match(label)
            if m:
                lrun, fam, blk, arm, cp = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4), m.group(5)
            elif p:
                lrun, fam, blk, arm, cp = int(p.group(1)), p.group(2), int(p.group(3)), "reference", "ip"
            else:
                self.problem("%s: %s is not an installed system's label or a reference path's (lines 235 and 237)"
                             % (where, label))
                continue
            if (lrun, fam, blk, arm, cp) != (run, row["family"], row["block"], row["arm"], row["checkpoint"]):
                self.problem("%s: the label %s and the fields (run%d, %s, block %d, %s, %s) do not agree"
                             % (where, label, run, row["family"], row["block"], row["arm"], row["checkpoint"]))
                continue
            if blk < 1 or blk > self.dims.blocks_per_family:
                self.problem("%s: block %d is not a block of the run" % (where, blk))
                continue
            if ladder and cp == "mid":
                self.problem("%s: the ladder is not read at the midpoint (line 208)" % where)
                continue
            labels[label] = _block_key(fam, blk)
            blocks.add(_block_key(fam, blk))
            for i, a in enumerate(row["answers"]):
                self.answer_c60(a, fam, "%s: answers[%d]" % (where, i))
        if (d + name) in self.present:
            pairs = [(f, n) for f in FAMILIES for n in range(1, self.dims.blocks_per_family + 1)]
            want = _expected_readings(run, pairs, ladder)
            missing = sorted(want - set(labels), key=_bytes_key)
            if missing:
                text = "%s%s: %d readings are missing (the first %s)" % (d, name, len(missing), missing[0])
                if incomplete:
                    self.finding(text + ", in a run recorded as administratively incomplete or ended by the cap")
                else:
                    self.problem(text + "; only a run recorded as administratively incomplete or ended by the cap "
                                        "lacks a reading (line 256)")
        return labels

    def check_installing(self, d, run, batteries, readings):
        """runN/installing.json.gz (lines 206 and 389): each block's installing examples by class and each example's
        request; every block with an external installation has its examples."""
        inst = self.load(d + "installing.json.gz", "file_installing")
        if inst is BAD:
            return
        listed = set()
        for key in sorted(inst["blocks"]):
            if batteries is not None and key not in batteries["blocks"]:
                self.problem("%sinstalling.json.gz: %s is not a block of the run" % (d, key))
            seen = set()
            for c in CLASSES:
                for ident in inst["blocks"][key][c]:
                    if ident in seen:
                        self.problem("%sinstalling.json.gz: %s stands twice in the examples of %s" % (d, ident, key))
                    seen.add(ident)
            listed |= seen
        for ident in sorted(listed - set(inst["texts"]), key=_bytes_key)[:20]:
            self.problem("%sinstalling.json.gz: the example %s has no request in texts" % (d, ident))
        for ident in sorted(set(inst["texts"]) - listed, key=_bytes_key)[:20]:
            self.problem("%sinstalling.json.gz: texts holds %s, an example of no block" % (d, ident))
        if readings is not None:
            ext = set(k for lab, k in readings.items() if lab.startswith("install|") and "|external|" in lab)
            for key in sorted(ext - set(inst["blocks"])):
                self.problem("%sinstalling.json.gz: %s has an external installation and no installing examples"
                             % (d, key))

    def check_planted(self, d, run, readings, order, incomplete):
        """runN/planted.jsonl.gz (lines 237 and 348; C43, C58): each place of each set and planting once, in order of
        the set's label (byte order), the planting and the place; every answer drawn names a stored answer of an
        installed system of the set's family and arm at ip or end, by its position, and that position's item."""
        sets, last = {}, None
        for n, row in self.rows(d + "planted.jsonl.gz", "row_planted"):
            where = "%splanted.jsonl.gz line %d" % (d, n)
            m = SET_RE.match(row["set"])
            if int(m.group(1)) != run:
                self.problem("%s: the set %s belongs to another run" % (where, row["set"]))
                continue
            key = (_bytes_key(row["set"]), row["planting"], row["place"])
            if last is not None and key <= last:
                self.problem("%s: stands out of order; rows stand by set (byte order), planting and place, each once"
                             % where)
            last = key
            sets.setdefault(row["set"], {}).setdefault(row["planting"], []).append(row["place"])
            fam, arm = m.group(2), m.group(3)
            for i, dr in enumerate(row["drawn"]):
                at = "%s: drawn[%d]" % (where, i)
                s = INSTALL_RE.match(dr["system"])
                if not s or int(s.group(1)) != run or s.group(2) != fam or s.group(4) != arm or s.group(5) == "mid":
                    self.problem("%s: %s is not an installed system of run%d, %s, %s at ip or end (line 237)"
                                 % (at, dr["system"], run, fam, arm))
                    continue
                if readings is not None and dr["system"] not in readings:
                    self.problem("%s: %s has no battery reading in this run" % (at, dr["system"]))
                    continue
                seq = order.get(_block_key(fam, int(s.group(3))))
                if seq is not None:
                    if dr["position"] >= len(seq):
                        self.problem("%s: position %d is past the reading's %d answers" % (at, dr["position"],
                                                                                          len(seq)))
                    elif seq[dr["position"]] != dr["item"]:
                        self.problem("%s: position %d of %s answers %s, and the row names %s"
                                     % (at, dr["position"], dr["system"], seq[dr["position"]], dr["item"]))
        for label in sorted(sets, key=_bytes_key):
            plantings = sorted(sets[label])
            if plantings != list(range(1, len(plantings) + 1)):
                self.problem("%splanted.jsonl.gz: %s has plantings %s; they count from one, each in turn"
                             % (d, label, plantings))
            for p in plantings:
                if sets[label][p] != list(range(1, self.dims.places + 1)):
                    self.problem("%splanted.jsonl.gz: %s planting %d holds %d places; each set holds places 1 to %d, "
                                 "each once (line 348)" % (d, label, p, len(sets[label][p]), self.dims.places))
        if readings is not None and (d + "planted.jsonl.gz") in self.present:
            for f in FAMILIES:
                for arm in INSTALLED_ARMS:
                    label = "planted|run%d|%s|%s" % (run, f, arm)
                    has = any(lab.startswith("install|run%d|%s|" % (run, f)) and ("|%s|" % arm) in lab
                              for lab in readings)
                    if has and label not in sets:
                        text = "%splanted.jsonl.gz: the set %s is missing" % (d, label)
                        (self.finding if incomplete else self.problem)(text)
        return sets

    def check_replaced(self, d, sets):
        """runN/planted-replaced.json (line 348): the number replaced for each set and planting, under the set's label
        for the first planting and the label, a number sign and the planting's number for each fresh planting."""
        r = self.load(d + "planted-replaced.json", "file_planted_replaced")
        if r is BAD:
            return
        want = set()
        for label, plantings in sets.items():
            for p in plantings:
                want.add(label if p == 1 else "%s#%d" % (label, p))
        for k in sorted(want - set(r), key=_bytes_key):
            self.problem("%splanted-replaced.json: %s is missing" % (d, k))
        for k in sorted(set(r) - want, key=_bytes_key):
            self.problem("%splanted-replaced.json: %s names no set and planting of planted.jsonl.gz" % (d, k))

    def check_deviation(self, d, dev):
        """runN/deviation.json (lines 256, 305 and 370): the events, the manifests, the record's counts, whether the
        run ended by the cap, and the touched blocks. The counts the record prints are compared with a recount from
        the events; a difference is a finding."""
        counts = dev["the record's counts"]
        by_kind, by_cell = {}, {}
        for e in dev["events"]:
            by_kind[e["event"]] = by_kind.get(e["event"], 0) + 1
            cell = "%s|%s|%d|%s" % (e["event"], e["family"], e["block"], e["arm"])
            by_cell[cell] = by_cell.get(cell, 0) + 1
            if e["block"] > self.dims.blocks_per_family:
                self.problem("%sdeviation.json: an event names block %d" % (d, e["block"]))
        if by_kind != counts["deviation_by_kind"]:
            self.finding("%sdeviation.json: deviation_by_kind differs from the recount of its events" % d)
        if by_cell != counts["deviation_by_cell"]:
            self.finding("%sdeviation.json: deviation_by_cell differs from the recount of its events" % d)
        for pair in dev.get("touched blocks") or []:
            if pair[1] > self.dims.blocks_per_family:
                self.problem("%sdeviation.json: touched blocks names %s block %d" % (d, pair[0], pair[1]))

    # -- the first calculation and the opened files ----------------------------------------------------------
    def check_first_calculation(self, runs):
        """first-calculation/ (lines 350 and 417): optional, opened for the comparison only; each run's counts keyed
        by its battery readings' labels and its ladder judgements by its ladder readings' labels."""
        if "first-calculation/unit.json" in self.present:
            self.load("first-calculation/unit.json", "file_first_unit")
        if "first-calculation/journal.json" in self.present:
            self.load("first-calculation/journal.json", "file_first_journal")
        for run in runs:
            name = "first-calculation/run%d.json" % run
            if name not in self.present:
                continue
            fc = self.load(name, "file_first_run")
            if fc is BAD:
                continue
            readings, ladder = self.run_labels.get(run, (None, None))
            for k in sorted(fc["counts"], key=_bytes_key):
                if readings is not None and k not in readings:
                    self.problem("%s: counts.%s is not a battery reading of run%d" % (name, k, run))
            for k in sorted(fc["ladder"], key=_bytes_key):
                if ladder is not None and k not in ladder:
                    self.problem("%s: ladder.%s is not a ladder reading of run%d" % (name, k, run))
                listed = fc["ladder"][k]["listed"]
                if listed != sorted(listed) or (listed and listed[-1] >= self.dims.ladder_tasks):
                    self.problem("%s: ladder.%s.listed is not task positions in ascending order" % (name, k))

    def check_opened(self):
        """opened-after-the-run/ (lines 188, 222 and 348; L1 to L3): each file at its registered SHA-256, its bytes
        never decoded here."""
        if self.stage != "opened":
            return
        for base, want in sorted(self.opened.items()):
            name = "%s/%s" % (OPENED_DIR, base)
            if name in self.present:
                got = self.src.sha256(name)
                if got != want:
                    self.problem("%s: its SHA-256 is %s, not the registered %s" % (name, got, want))


def check_folder(record_dir, dims=REGISTERED_DIMS, stage="sealed", opened_hashes=None, eos_expected=None,
                 unicode_version=None):
    """The layout check of a record folder on disk. Returns a Report; report.ok is False where the record is
    refused."""
    if not os.path.isdir(record_dir) or os.path.islink(record_dir):
        r = Report()
        r.problems.append("%s is not a folder" % record_dir)
        return r
    return Checker(FolderSource(record_dir), dims, stage, opened_hashes, eos_expected, unicode_version).run()


def check_content(files, dims=REGISTERED_DIMS, stage="sealed", opened_hashes=None, eos_expected=None,
                  unicode_version=None):
    """The same check on the files held in memory (name -> value, list of rows or bytes)."""
    return Checker(ContentSource(files), dims, stage, opened_hashes, eos_expected, unicode_version).run()


# ----------------------------------------------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------------------------------------------

def _utc_stamp():
    return datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")


def _safe_name(name):
    parts = name.split("/")
    return (bool(name) and not name.startswith("/") and "" not in parts and ".." not in parts and "." not in parts
            and "\\" not in name)


def _write_file(root, name, value):
    if not _safe_name(name):
        raise RecordRefused(["%r is not a name inside the record" % name])
    if name.startswith(OPENED_DIR + "/"):
        raise RecordRefused(["%s is placed only by place_unsealed(), after the run, at its registered SHA-256" % name])
    path = os.path.join(root, *name.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    form = _form(name)
    try:
        if form in ("json", "json.gz"):
            data = canonical(value)
            if form == "json":
                with open(path, "xb") as fh:
                    fh.write(data)
            else:
                w = _GzipWriter(path)
                try:
                    w.write(data)
                finally:
                    w.close()
        elif form in ("jsonl", "jsonl.gz"):
            w = _GzipWriter(path) if form == "jsonl.gz" else open(path, "xb")
            try:
                for row in value:
                    w.write(canonical(row))
            finally:
                w.close()
        else:
            raise RecordRefused(["%s is not a file the record writes" % name])
    except (ValueError, UnicodeEncodeError, TypeError) as e:
        raise RecordRefused(["%s: a value has no form in the record's encoding (%s)" % (name, str(e)[:160])])


def write_record(record_dir, files, dims=REGISTERED_DIMS, eos_expected=None, unicode_version=None):
    """Writes the record once (line 305): every file into record_dir + '.writing-<UTC>', the whole folder checked,
    and only then renamed to record_dir. A refused folder is renamed record_dir + '.refused-<UTC>' and kept; nothing
    is deleted. files maps each name of the layout to its value (a .jsonl file: an iterable of rows, which may be a
    generator, so that a run's readings need not stand in memory at once). Returns the Report."""
    record_dir = record_dir.rstrip("/")
    if os.path.lexists(record_dir):
        raise RecordRefused(["%s exists already; the record is written once" % record_dir])
    stamp = _utc_stamp()
    work = record_dir + ".writing-" + stamp
    os.makedirs(work)
    try:
        for name in sorted(files):
            _write_file(work, name, files[name])
        report = check_folder(work, dims, "sealed", None, eos_expected, unicode_version)
        problems = report.problems
    except RecordRefused as e:
        report, problems = None, e.problems
    if problems:
        kept = record_dir + ".refused-" + stamp
        os.rename(work, kept)
        raise RecordRefused(problems, kept)
    os.rename(work, record_dir)
    return report


def add_files(record_dir, files, dims=REGISTERED_DIMS, eos_expected=None, unicode_version=None):
    """Adds the first calculation's figures (first-calculation/...) to a written record before its seal, then checks
    the whole record; refused additions are moved out to record_dir + '.refused-additions-<UTC>/' and kept."""
    record_dir = record_dir.rstrip("/")
    for name in files:
        if not name.startswith("first-calculation/") or not _safe_name(name):
            raise RecordRefused(["%s: only the first calculation's figures are added after the record is written"
                                 % name])
        if os.path.lexists(os.path.join(record_dir, *name.split("/"))):
            raise RecordRefused(["%s exists already; a file of the record is written once" % name])
    written = []
    problems = []
    try:
        for name in sorted(files):
            _write_file(record_dir, name, files[name])
            written.append(name)
        report = check_folder(record_dir, dims, "sealed", None, eos_expected, unicode_version)
        problems = report.problems
    except RecordRefused as e:
        report, problems = None, e.problems
    if problems:
        kept = record_dir + ".refused-additions-" + _utc_stamp()
        for name in written + [n for n in files if n not in written]:
            src = os.path.join(record_dir, *name.split("/"))
            if os.path.lexists(src):
                dst = os.path.join(kept, *name.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(src, dst)
        raise RecordRefused(problems, kept)
    return report


def place_unsealed(record_dir, sources, expected=None, dims=REGISTERED_DIMS, eos_expected=None,
                   unicode_version=None):
    """After the run (L1 to L3; lines 188, 222, 348 and 417), copies the three sealed files and the maker script into
    opened-after-the-run/ under the layout's names. Each source is read as bytes, hashed and copied only where its
    SHA-256 is the registered one; nothing is decoded or parsed. Then the record is checked as opened."""
    expected = dict(OPENED_FILES if expected is None else expected)
    if sorted(sources) != sorted(expected):
        raise RecordRefused(["the opened files are %s; the layout names %s" % (sorted(sources), sorted(expected))])
    blobs = {}
    for base in sorted(sources):
        with open(sources[base], "rb") as fh:
            data = fh.read()
        got = sha256_bytes(data)
        if got != expected[base]:
            raise RecordRefused(["%s: its SHA-256 is %s, not the registered %s; nothing was copied" % (base, got,
                                                                                                   expected[base])])
        blobs[base] = data
    folder = os.path.join(record_dir, OPENED_DIR)
    os.makedirs(folder, exist_ok=False)
    for base in sorted(blobs):
        with open(os.path.join(folder, base), "xb") as fh:
            fh.write(blobs[base])
    report = check_folder(record_dir, dims, "opened", expected, eos_expected, unicode_version)
    if not report.ok:
        raise RecordRefused(report.problems)
    return report


# ----------------------------------------------------------------------------------------------------------------
# The seal, through the Eden Lab engine's own steps
# ----------------------------------------------------------------------------------------------------------------

def seal_ready(record_dir, dims=REGISTERED_DIMS, eos_expected=None, unicode_version=None):
    """Before the engine's step 5.1: the record passes the layout check as sealed (lines 305 and 419), and its files
    are made read-only so that nothing changes them between the check and the hash list. Writes nothing."""
    report = check_folder(record_dir, dims, "sealed", None, eos_expected, unicode_version)
    if not report.ok:
        raise RecordRefused(report.problems)
    n, size = 0, 0
    for dirpath, dirs, fs in os.walk(record_dir):
        for f in fs:
            p = os.path.join(dirpath, f)
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            n += 1
            size += os.path.getsize(p)
    report.facts.update(files_made_read_only=n, bytes=size)
    return report


def engine_seal_steps(record_rel=RECORD_REL, code_rel="stage/code"):
    """The run sheet's seal steps, for the bench factory (pass P). Steps 5.1 to 5.3 are the Eden Lab engine 1.1.2's
    own, word for word as Unit 83b runs them: the hash list of every file of the workspace and the run folder,
    written to the unit root so that it never lists itself (the engine's results_hashed() then writes nothing more),
    its OpenTimestamps stamp by the client the profile's ots_client names, and the stamp's upgrade. Step 5.0 is this
    module's check before them; step 5.4 reads the sealed record's SHA-256 after them (line 415)."""
    me = "$UNIT/%s/u87_record.py" % code_rel
    rec = "$UNIT/%s" % record_rel
    return [
        {"id": "5.0", "title": "The record's layout check, and its files made read-only",
         "commands": [{"run": "cd \"$UNIT\" && $PY -I %s seal-ready --record \"%s\"; echo \"exit $?\"" % (me, rec)}]},
        {"id": "5.1", "title": "The SHA-256 of every results file",
         "commands": [{"run": "cd \"$UNIT\" && find workspace run -type f | LC_ALL=C sort | while IFS= read -r f; do "
                               "shasum -a 256 \"$f\"; done > $UNIT/%s" % HASH_LIST},
                      {"run": "wc -l $UNIT/%s" % HASH_LIST},
                      {"run": "shasum -a 256 $UNIT/%s" % HASH_LIST}]},
        {"id": "5.2", "title": "The OpenTimestamps stamp of the results list",
         "commands": [{"run": "$OTS --version"},
                      {"run": "$OTS stamp $UNIT/%s" % HASH_LIST},
                      {"run": "ls -l $UNIT/%s.ots" % HASH_LIST}]},
        {"id": "5.3", "title": "The upgrade of the stamp, a day later, optional",
         "commands": [{"run": "$OTS upgrade $UNIT/%s.ots" % HASH_LIST},
                      {"run": "$OTS info $UNIT/%s.ots > $UNIT/%s.ots-info.txt" % (HASH_LIST, HASH_LIST)}]},
        {"id": "5.4", "title": "The sealed record's SHA-256, for the hand audit's commitment",
         "commands": [{"run": "$PY -I %s sealed-hash --unit \"$UNIT\" --record-rel %s" % (me, record_rel)}]},
    ]


def read_hash_list(path):
    """The engine's hash list in the kit's form: each line a SHA-256, two spaces and a path from the unit root (as
    shasum -a 256 writes it; eden_verify.py cmd_bundle). Returns (path -> hash, problems)."""
    listed, problems = {}, []
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return listed, ["the hash list is not UTF-8"]
    for i, line in enumerate(text.splitlines(), 1):
        h, sep, rel = line.partition("  ")
        if not sep or not SHA_RE.match(h) or not rel:
            problems.append("line %d of the hash list is not a SHA-256, two spaces and a path" % i)
            continue
        if rel.startswith("/") or ".." in rel.split("/"):
            problems.append("line %d names a path outside the unit folder: %s" % (i, rel))
            continue
        if rel in listed:
            problems.append("the hash list names %s twice" % rel)
        listed[rel] = h
    return listed, problems


def sealed_hash(unit_dir, list_name=HASH_LIST, record_rel=RECORD_REL, rehash=True):
    """After the engine's step 5.1: every file of the record stands in the hash list, at its own SHA-256 where
    rehash is True, and the list names no record file that is missing. Returns the facts, among them the list's
    SHA-256: the sealed record's SHA-256, which the hand audit's commitment names (line 415) and the kit's manifest
    pins (record.hash_list_sha256; refusal (3), line 422). The opened files, added after the seal, are not listed."""
    lst = os.path.join(unit_dir, list_name)
    if not os.path.isfile(lst):
        raise RecordRefused(["the hash list %s is missing: the engine's step 5.1 writes it" % lst])
    listed, problems = read_hash_list(lst)
    root = os.path.join(unit_dir, *record_rel.split("/"))
    prefix = record_rel.rstrip("/") + "/"
    files = []
    for dirpath, dirs, fs in os.walk(root):
        for f in fs:
            rel = os.path.relpath(os.path.join(dirpath, f), unit_dir).replace(os.sep, "/")
            if rel.startswith(prefix + OPENED_DIR + "/"):
                continue
            files.append(rel)
    for rel in sorted(files):
        if rel not in listed:
            problems.append("%s is in the record and not in the hash list" % rel)
        elif rehash and sha256_file(os.path.join(unit_dir, *rel.split("/"))) != listed[rel]:
            problems.append("%s differs from its line in the hash list" % rel)
    for rel in sorted(r for r in listed if r.startswith(prefix)):
        if not os.path.isfile(os.path.join(unit_dir, *rel.split("/"))):
            problems.append("%s is listed and missing" % rel)
    if not files:
        problems.append("the record folder %s holds no files" % root)
    if problems:
        raise RecordRefused(problems)
    return {"hash_list": list_name, "hash_list_sha256": sha256_file(lst), "record_files": len(files),
            "files_listed": len(listed), "stamp_present": os.path.isfile(lst + ".ots"), "rehashed": rehash}


def eos_from_manifests(llama_path, gemma_path):
    """Each family's end-of-sequence identifier as pass B's manifests name it (tokeniser.end_of_sequence.id)."""
    out = {}
    for fam, path in (("llama", llama_path), ("gemma", gemma_path)):
        with open(path, "rb") as fh:
            m = parse_value(fh.read().decode("utf-8"))
        out[fam] = m["tokeniser"]["end_of_sequence"]["id"]
    return out


# ----------------------------------------------------------------------------------------------------------------
# The command
# ----------------------------------------------------------------------------------------------------------------

def _dims_from(path):
    if not path:
        return REGISTERED_DIMS
    with open(path, "rb") as fh:
        d = parse_value(fh.read().decode("utf-8"))
    return Dims(**dict((k, d[k]) for k in Dims.FIELDS))


def _eos(args):
    if args.manifest_llama or args.manifest_gemma:
        return eos_from_manifests(args.manifest_llama, args.manifest_gemma)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Unit 87: the record's layout check, writer and seal steps.")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("check", "seal-ready"):
        p = sub.add_parser(name)
        p.add_argument("--record", required=True)
        if name == "check":
            p.add_argument("--stage", choices=("sealed", "opened"), default="sealed")
        p.add_argument("--made-up-dims", help="a JSON file of made-up sizes, for a made-up record only")
        p.add_argument("--manifest-llama")
        p.add_argument("--manifest-gemma")
    p = sub.add_parser("sealed-hash")
    p.add_argument("--unit", required=True)
    p.add_argument("--list", default=HASH_LIST)
    p.add_argument("--record-rel", default=RECORD_REL)
    p.add_argument("--no-rehash", action="store_true")
    p = sub.add_parser("steps")
    p.add_argument("--record-rel", default=RECORD_REL)
    p.add_argument("--code-rel", default="stage/code")
    sub.add_parser("schema")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            dims = _dims_from(args.made_up_dims)
            if not dims.is_registered():
                print("MADE-UP SIZES: %s" % json.dumps(dims.as_dict(), sort_keys=True))
            r = check_folder(args.record, dims, args.stage, None, _eos(args))
            print(json.dumps(r.as_dict(), indent=1, sort_keys=True, ensure_ascii=False))
            return 0 if r.ok else 1
        if args.cmd == "seal-ready":
            dims = _dims_from(args.made_up_dims)
            if not dims.is_registered():
                print("MADE-UP SIZES: %s" % json.dumps(dims.as_dict(), sort_keys=True))
            r = seal_ready(args.record, dims, _eos(args))
            print(json.dumps({"ok": True, "facts": r.facts, "findings": r.findings[:50]}, indent=1, sort_keys=True))
            return 0
        if args.cmd == "sealed-hash":
            print(json.dumps(sealed_hash(args.unit, args.list, args.record_rel, not args.no_rehash), indent=1,
                             sort_keys=True))
            return 0
        if args.cmd == "steps":
            print(json.dumps(engine_seal_steps(args.record_rel, args.code_rel), indent=1))
            return 0
        if args.cmd == "schema":
            load_schema()
            print(json.dumps({"schema": SCHEMA_FILE, "sha256": SCHEMA_SHA256, "layout": LAYOUT_NAME,
                              "module_version": VERSION}, indent=1))
            return 0
    except RecordRefused as e:
        print(json.dumps({"ok": False, "problems": e.problems[:MAX_PROBLEMS], "kept": e.kept}, indent=1,
                         ensure_ascii=False))
        return 1
    ap.print_usage()
    return 2


if __name__ == "__main__":
    sys.exit(main())
