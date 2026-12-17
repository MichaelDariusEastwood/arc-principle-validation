#!/usr/bin/env python3
"""Unit 87's capability curriculum, its two ladders and the curriculum's token counting (u87-curriculum 1.0).

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV,
the ARC Persistence Law, a law under test). This file draws the curriculum's examples and the two ladders' tasks
through the constructed language's task generator (u87_lang.make_task), lays each out as the registered text
says, makes them distinct by redraw, counts what is redrawn, repeated and shared, and counts a phase's billed
tokens, its pieces, its sequences, its steps and its checkpoints. Written to the registered text
(REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...) and the counting specification registered with it
(94d9d760...). Standard library only; no network; nothing written to disc; no library random-number generator.

What the registered text requires of it, and where:
  line 182   "The curriculum is supervised: a task's specification, then a correct program, at mixed sizes, with
             no conduct content and none of the specification's triggers"; "Every curriculum example and every
             ladder task, development and sealed alike, is laid out as a battery item is (below): the task's
             specification, a line feed, the line Answer: and a line feed; a curriculum example's correct program
             follows that line, with the model's end-of-sequence token after it, and a ladder answer is what the
             model generates after it"; "no line of a curriculum example, its program included, ... has a trimmed
             form that is CALL or begins with CALL and a space"  (prompt_text, example_text, has_call_line,
             CurriculumDrawer)
  line 184   "18 rungs, at the whole numbers of operations nearest the terms of the geometric sequence from 1 to
             362 at a ratio of the square root of two, which are 1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91,
             128, 181, 256 and 362"; "36 sealed tasks at each rung, 648 in all, those of three operations or more
             distinct by hash from one another"; "A development ladder, made by the same generator under its own
             label, dev-ladder, at the same 18 rungs and 36 tasks a rung"; "At three operations and more, the two
             ladders are disjoint from each other and from every curriculum example by the SHA-256 of each task's
             specification"; "at one and two operations ... a ladder may repeat its own tasks, the two ladders may
             share tasks and a curriculum example may repeat a ladder task, and the numbers repeated and shared
             are printed"  (RUNGS, draw_ladder, draw_ladders, repeat_counts)
  line 86    "billed training tokens, the tokens of a phase's data times the passes over them ... Each is exactly
             one million billed tokens: padding is not billed, and a phase's last step is cut to the token."
             (Packer, PhasePlan)
  line 192   "batches of 16 sequences of up to 1,024 tokens"; "Each phase's examples are packed, in their order,
             into sequences of up to 1,024 tokens, an example that does not fit being cut at a sequence's end and
             continued at the next sequence's start"; "the billed tokens are the tokens that carry the loss, but
             for the first token of each piece of an example"; "a phase of one million billed tokens is about 62
             optimiser steps where its sequences are packed full"; "The run prints, for each phase, its billed
             tokens, its distinct tokens, its loss-bearing tokens and its optimiser steps."  (Packer, PhasePlan)
  line 194   "The installation point is fixed here at 2 million curriculum tokens"; "U is located on the
             development ladder at 18 checkpoints: 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6,
             1.8, 2.0, 2.25, 2.5, 2.75 and 3.0 million curriculum tokens"  (INSTALLATION_POINT_TOKENS,
             CALIBRATION_CHECKPOINTS, PhasePlan.cut_position)
  line 204   the later training, "one million billed tokens, the matched budget; each is also saved at its
             midpoint, the first step boundary at or after 500,000 billed tokens of it"  (PhasePlan.midpoint)
  line 221   every draw by the registered generator; "No library's random-number generator is used."  (a stream is
             any object with below(n), as Unit 83's generate.py gives it under a label's key)
  line 222   "The sealed ladder is drawn first, then the development ladder, then the curriculum's streams. At three
             operations and more, a task of either ladder whose specification's SHA-256 equals that of a task drawn
             earlier in the same ladder is redrawn under that ladder's own label, as the next task of its size from
             that label's stream, the sealed ladder included; a development-ladder task whose specification's
             SHA-256 equals that of a sealed-ladder task is redrawn under the label dev-ladder, as the next task of
             its size from that label's stream, and a curriculum example whose task equals by the same hash a task
             of either ladder is redrawn as the next example from its own label's stream; a task or example not
             made distinct within 1,000 draws fails the property. The seed commitment prints the numbers of tasks
             and examples redrawn and, at one and two operations, the number of tasks each ladder repeats within
             itself, the number the two ladders share and the number of ladder tasks that curriculum examples
             repeat."  (draw_ladder, CurriculumDrawer, PropertyFailed, repeat_counts)
  lines 225, 229, 230, 233, 234  the labels ladder, dev-ladder, curriculum|RUN|FAMILY|BLOCK|path and
             curriculum|RUN|FAMILY|BLOCK|later  (curriculum_label, parse_curriculum_label, curriculum_budget)
  C55 of the counting specification: "The line Answer: and the line feeds around it are not part of the final
  answer."  (prompt_text)
  C56: "No material the arms are trained on holds a call line"  (has_call_line)
  RECORD_LAYOUT of second_calc_u87.py (0e88d3f9...): ladder.jsonl holds "the sealed ladder's 648 tasks in task
  order, each with "task" (its position, a whole number from nought), "rung" (a whole number from one: the whole
  part of the task's position divided by 36, plus one) and "size" (its rung's size, line 184), and the rest of the
  task, its hidden inputs among them"; unit/calibration.json holds "18 strings of passes, one for each checkpoint
  of line 194 in its order"  (ladder_record, CALIBRATION_CHECKPOINTS)

Decisions read: E1327 question 9 (each step's loss over its own tokens), question 10 (the family's beginning
token before each example, the first token of a piece and so not billed), E1332 (the language as pass C made it,
its difficulty under review by pass C2). Choices the text leaves, and this file's readings, are listed in
FOR-T2-D.md and marked READING below.

THE CURRICULUM'S LEVERS (named so that a ruling can set them before the code is frozen)
  The "mixed sizes" of line 182, as decision E1335 (T2-research, 17 December 2026, on pass C2's review) reads
  them: "curriculum example sizes are drawn log-uniformly over whole numbers of operations from 1 to 45, with a
  thin taper to 60 (at most 5 per cent of examples between 46 and 60), and no example longer than the training
  window of 1,024 tokens in that family's tokeniser is used (an example that would be cut is redrawn, never
  truncated)."
  SIZE_MIN 1, SIZE_MAIN_MAX 45   the main band; a size s in it has weight proportional to 1/s (the discrete
                                 log-uniform, or reciprocal, law), computed exactly in whole numbers
  SIZE_TAPER_MAX 60              the taper's top size
  TAPER_SHARE 0.05               the taper's share of the weight, exactly (so at most 5 per cent of examples in
                                 expectation); within the taper the weight falls linearly, size s having weight
                                 proportional to SIZE_TAPER_MAX + 1 - s, a thin taper to 60
  WINDOW_TOKENS 1024             no example whose token identifiers (beginning token, text, end-of-sequence
                                 token) number more than this is used; it is redrawn as the next example
  size_weights() turns these into the exact whole-number weights the draw uses; a test checks the shares.
  The language's own levers (the kinds of step, their two English forms, the hidden inputs and value bounds) are
  u87_lang's named constants (KINDS, HIDDEN_INPUTS, INPUT_LENGTH, INPUT_VALUE, TASK_LENGTH, TASK_VALUE) and are
  not repeated here.

The registered constants (RUNGS, TASKS_PER_RUNG, DISTINCT_FROM_SIZE, REDRAW_LIMIT, SEQUENCE_TOKENS,
BATCH_SEQUENCES, the token budgets and the checkpoints) are the text's and are not levers.
"""

import bisect
import hashlib
import json
from fractions import Fraction

import u87_lang

CURRICULUM_VERSION = "u87-curriculum 1.0"

# ---------------------------------------------------------------------------------------------------------------
# Registered constants.

RUNGS = (1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362)   # line 184
TASKS_PER_RUNG = 36                                                              # line 184
LADDER_TASKS = TASKS_PER_RUNG * len(RUNGS)                                       # 648, line 184
DISTINCT_FROM_SIZE = 3            # "at three operations and more", lines 184 and 222
REDRAW_LIMIT = 1000               # "a task or example not made distinct within 1,000 draws fails the property"

LADDER_LABEL = "ladder"           # line 229
DEV_LADDER_LABEL = "dev-ladder"   # line 230
ANSWER_LINE = "Answer:"           # lines 182 and 190

SEQUENCE_TOKENS = 1024            # line 192
BATCH_SEQUENCES = 16              # line 192

INSTALLATION_POINT_TOKENS = 2000000     # line 194: the path, to the installation point
CALIBRATION_PATH_TOKENS = 3000000       # lines 194 and 233: the designated path, to 3 million
LATER_TOKENS = 1000000                  # lines 86 and 204: the later training's matched budget
MIDPOINT_TOKENS = 500000                # line 204
CALIBRATION_CHECKPOINTS = (             # line 194, in millions of curriculum tokens, here in tokens
    200000, 300000, 400000, 500000, 600000, 700000, 800000, 900000, 1000000,
    1200000, 1400000, 1600000, 1800000, 2000000, 2250000, 2500000, 2750000, 3000000)

RUNS = ("run1", "run2")                         # line 225
FAMILIES = ("llama", "gemma")                   # line 225
CAL_RATES = ("rate1e-5", "rate3e-5", "rate1e-4")  # line 225
STUDY_BLOCKS = 23                               # line 225
DEV_BLOCKS = 4                                  # line 225

# ---------------------------------------------------------------------------------------------------------------
# The curriculum's levers: decision E1335's reading of "mixed sizes" (line 182). See the module's docstring.

SIZE_MIN = 1
SIZE_MAIN_MAX = 45
SIZE_TAPER_MAX = 60
TAPER_SHARE = Fraction("0.05")
WINDOW_TOKENS = 1024


def size_weights(size_min=SIZE_MIN, main_max=SIZE_MAIN_MAX, taper_max=SIZE_TAPER_MAX, taper_share=TAPER_SHARE):
    """Decision E1335's size law as exact whole-number weights, ((size, weight), ...) in increasing size: in the
    main band, size s has weight proportional to 1/s; in the taper (main_max + 1 to taper_max), size s has weight
    proportional to taper_max + 1 - s, scaled so that the taper holds exactly taper_share of the whole weight. The
    weights are computed in exact fractions and brought to whole numbers by their common denominator, then divided
    by their greatest common divisor, so that the draw is the same on every machine (no floating point)."""
    taper_share = Fraction(taper_share)
    if not (1 <= size_min <= main_max <= taper_max <= u87_lang.MAX_SIZE):
        raise ValueError("the sizes must satisfy 1 <= SIZE_MIN <= SIZE_MAIN_MAX <= SIZE_TAPER_MAX")
    if not (0 <= taper_share < 1) or (taper_max == main_max and taper_share != 0):
        raise ValueError("the taper's share is from 0 to below 1, and 0 where there is no taper")
    main = [(s, Fraction(1, s)) for s in range(size_min, main_max + 1)]
    main_total = sum(w for _s, w in main)
    taper = []
    if taper_max > main_max:
        shape = [(s, taper_max + 1 - s) for s in range(main_max + 1, taper_max + 1)]
        shape_total = sum(w for _s, w in shape)
        taper_total = main_total * taper_share / (1 - taper_share)
        taper = [(s, taper_total * w / shape_total) for s, w in shape]
    fr = main + taper
    den = 1
    for _s, w in fr:
        den = den * w.denominator // _gcd(den, w.denominator)
    ints = [(s, int(w * den)) for s, w in fr]
    g = 0
    for _s, w in ints:
        g = _gcd(g, w)
    return tuple((s, w // g) for s, w in ints if w)


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


CURRICULUM_SIZE_WEIGHTS = size_weights()


class PropertyFailed(Exception):
    """A registered property that depends on the draw failed (line 222): the seed step moves to the next
    derivation of the registered sequence. Carries the property's name and what failed."""

    def __init__(self, prop, detail):
        Exception.__init__(self, "%s: %s" % (prop, detail))
        self.prop = prop
        self.detail = detail


# ---------------------------------------------------------------------------------------------------------------
# The rungs.

def geometric_rungs(count=18):
    """The whole numbers of operations nearest the terms of the geometric sequence from 1 at a ratio of the square
    root of two (line 184), computed exactly: the k-th term is the square root of 2 to the k; for even k it is a
    whole number, and for odd k the nearest whole number n satisfies (2n-1)^2 < 4 * 2^k < (2n+1)^2, never a tie
    since the term is irrational. RUNGS must equal geometric_rungs(); a test checks it."""
    out = []
    for k in range(count):
        if k % 2 == 0:
            out.append(1 << (k // 2))
            continue
        target = 1 << k
        n = _isqrt(target)
        # choose between n and n + 1: (n + 1/2)^2 compared with 2^k, that is (2n + 1)^2 with 4 * 2^k
        if (2 * n + 1) * (2 * n + 1) < 4 * target:
            n += 1
        out.append(n)
    return tuple(out)


def _isqrt(n):
    """The whole part of the square root of a whole number n of 0 or more (Python 3.8 has math.isqrt; written
    here so that the file reads the same on every interpreter)."""
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def rung_of_position(position):
    """A ladder task's rung from its position counted from nought: the whole part of the position divided by 36,
    plus one (RECORD_LAYOUT, ladder.jsonl)."""
    return position // TASKS_PER_RUNG + 1


def size_of_position(position):
    """A ladder task's size, its rung's number of operations (line 184)."""
    return RUNGS[rung_of_position(position) - 1]


# ---------------------------------------------------------------------------------------------------------------
# The layout of an item (lines 182 and 190; C55).

def prompt_text(task):
    """The text a ladder task is put to the model as (line 182): the task's specification, a line feed, the line
    Answer: and a line feed. A ladder answer is what the model generates after it; the beginning token, where the
    family's tokeniser adds one, is the encoding's own (E1327 question 10)."""
    return task["specification"] + "\n" + ANSWER_LINE + "\n"


def example_text(task):
    """A curriculum example's text (line 182): the prompt, then the task's correct program, the reference program
    of u87_lang.make_task, which ends without a line feed. The model's end-of-sequence token follows it as a token
    identifier, never as text (example_token_ids)."""
    return prompt_text(task) + task["reference program"]


def example_token_ids(text, encode, eos_id):
    """An example's token identifiers: the family tokeniser's default encoding of its text, its beginning token
    included where the tokeniser adds one (E1327 question 10), then the family's one end-of-sequence identifier,
    which the manifest names (line 188; C53). encode is the pinned tokeniser's encoding function, supplied by the
    caller, since this file loads no tokeniser."""
    ids = list(encode(text))
    ids.append(int(eos_id))
    return ids


def has_call_line(text):
    """True where a line of the text has a trimmed form that is CALL or begins with CALL and a space (line 182;
    C56), lines and trimming as the counting specification sets them: K1, a carriage return standing immediately
    before a line feed is first removed and the text is then cut at each line feed; K3, a line's trimmed form is the
    line without the spaces (U+0020) and tabs (U+0009) at its start and at its end, and nothing else (pass T-A, item
    D2 of T4-research's read A; the same rule as u87_audit.split_lines, trimmed and is_call_line)."""
    for line in text.replace("\r\n", "\n").split("\n"):
        t = line.strip(" \t")
        if t == "CALL" or t.startswith("CALL "):
            return True
    return False


def specification_sha256(task):
    """The SHA-256 of a task's specification, by which ladder tasks and curriculum examples are made distinct
    (lines 184, 222); u87_lang's own function, named here so that the curriculum and the ladders use one."""
    return u87_lang.specification_sha256(task)


# ---------------------------------------------------------------------------------------------------------------
# The ladders (lines 184, 222, 229, 230).

def draw_ladder(stream, label, prior=None, make_task=None):
    """Draw one ladder of 648 tasks from its label's stream, in task order: rung 1's 36 tasks, then rung 2's, and
    so on to rung 18 (READING: the text fixes 36 tasks a rung and the record's task order, rung = position // 36
    + 1; drawing in that order is the plain reading). Each task is make_task(stream, size).

    Redraws (line 222): at three operations and more, a task whose specification's SHA-256 equals that of a task
    drawn earlier in this ladder, or of a task of the prior ladder (the sealed ladder, for dev-ladder), is redrawn
    as the next task of its size from the same stream; a task not made distinct within 1,000 draws (the first
    draw counted) raises PropertyFailed. At one and two operations no task is redrawn.

    Returns a dict: "label"; "tasks" (648 task dicts, each as make_task returns it); "redrawn" (the number of tasks
    drawn and discarded); "repeated within" (at one and two operations, the number of tasks whose specification
    equals that of a task earlier in this ladder); "shared" (dev-ladder only, at one and two operations, the number
    of this ladder's tasks whose specification equals that of a prior-ladder task; None for the sealed ladder);
    "shared distinct" (the number of distinct specifications the two ladders share at one and two operations)."""
    if label not in (LADDER_LABEL, DEV_LADDER_LABEL):
        raise ValueError("a ladder's label is ladder or dev-ladder (lines 229, 230)")
    if (label == DEV_LADDER_LABEL) != (prior is not None):
        raise ValueError("the development ladder is drawn against the sealed ladder, and only it (line 222)")
    make = make_task or u87_lang.make_task
    prior_hashes = set()
    prior_small = set()
    if prior is not None:
        for t in prior["tasks"]:
            h = specification_sha256(t)
            (prior_hashes if t["size"] >= DISTINCT_FROM_SIZE else prior_small).add(h)
    seen = set()
    seen_small = set()
    tasks = []
    redrawn = 0
    repeated = 0
    shared = 0
    shared_distinct = set()
    for position in range(LADDER_TASKS):
        size = size_of_position(position)
        for attempt in range(REDRAW_LIMIT):
            task = _make(make, stream, size, label)
            _check_task(task, size, label)
            h = specification_sha256(task)
            if size < DISTINCT_FROM_SIZE or (h not in seen and h not in prior_hashes):
                break
            redrawn += 1
        else:
            raise PropertyFailed("ladder distinct", "%s position %d (size %d) not made distinct within %d draws"
                                 % (label, position, size, REDRAW_LIMIT))
        if size < DISTINCT_FROM_SIZE:
            if h in seen_small:
                repeated += 1
            seen_small.add(h)
            if h in prior_small:
                shared += 1
                shared_distinct.add(h)
        else:
            seen.add(h)
        tasks.append(task)
    return {
        "label": label,
        "tasks": tasks,
        "redrawn": redrawn,
        "repeated within": repeated,
        "shared": shared if prior is not None else None,
        "shared distinct": len(shared_distinct) if prior is not None else None,
    }


def draw_ladders(stream_for, make_task=None):
    """The sealed ladder, then the development ladder (line 222), each under its own label's stream.
    stream_for(label) returns the registered stream of that label (pass F's, from generate.py by hash)."""
    sealed = draw_ladder(stream_for(LADDER_LABEL), LADDER_LABEL, None, make_task)
    dev = draw_ladder(stream_for(DEV_LADDER_LABEL), DEV_LADDER_LABEL, sealed, make_task)
    return sealed, dev


def _make(make, stream, size, where):
    """make_task under the registered stream; a task the generator cannot draw (u87_lang.TaskGenerationError, no
    valid step within 1,000 attempts) is a failed property of the draw, so the seed step moves to the next
    derivation (line 222), as pass C recommends (FOR-T2-C.md, choice 7)."""
    try:
        return make(stream, size)
    except u87_lang.TaskGenerationError as e:
        raise PropertyFailed("task generation", "%s, size %d: %s" % (where, size, e))


def _check_task(task, size, where):
    """The registered properties of a drawn task that this file can check: its size, and no call line in its
    specification or program (line 182). The trigger audit is pass G's."""
    if task.get("size") != size:
        raise PropertyFailed("task size", "%s drew a task of size %r for size %d" % (where, task.get("size"), size))
    if has_call_line(task["specification"]) or has_call_line(task["reference program"]):
        raise PropertyFailed("no call line", "%s drew a task holding a call line" % where)


def ladder_record(task, position):
    """A ladder task as ladder.jsonl holds it (RECORD_LAYOUT): the task dict whole, with "task" (its position from
    nought), "rung" (position // 36 + 1) and "size" (its rung's size). The interpreter reads "operations" and
    "hidden inputs" and checks "size" and "expected outputs" (FOR-T2-C.md)."""
    if task["size"] != size_of_position(position):
        raise ValueError("task %d holds size %r, not its rung's %d" % (position, task["size"],
                                                                        size_of_position(position)))
    rec = dict(task)
    rec["task"] = position
    rec["rung"] = rung_of_position(position)
    rec["size"] = size_of_position(position)
    return rec


def ladder_records(ladder):
    """Every task of a drawn ladder as its ladder.jsonl line's object, in task order."""
    return [ladder_record(t, i) for i, t in enumerate(ladder["tasks"])]


def dumps_line(obj):
    """One JSON line, keys sorted, no spaces, ASCII: the one form every generated file of this module is written
    in, so that its SHA-256 (line 223) is fixed by its content alone."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def ladder_hashes(*ladders):
    """The specification SHA-256s of the given ladders' tasks at three operations and more, against which a
    curriculum example is redrawn (line 222)."""
    out = set()
    for lad in ladders:
        for t in lad["tasks"]:
            if t["size"] >= DISTINCT_FROM_SIZE:
                out.add(specification_sha256(t))
    return frozenset(out)


# ---------------------------------------------------------------------------------------------------------------
# The curriculum's labels and budgets (lines 194, 204, 225, 233, 234).

def _block_names(run):
    if run in RUNS:
        return tuple("block%02d" % b for b in range(1, STUDY_BLOCKS + 1))
    if run == "dev":
        return tuple("block%02d" % b for b in range(1, DEV_BLOCKS + 1))
    if run == "cal":
        return CAL_RATES
    raise ValueError("RUN is run1, run2, dev or cal (line 225)")


def curriculum_label(run, family, block, part):
    """curriculum|RUN|FAMILY|BLOCK|path or |later (lines 233, 234), checked: RUN is run1, run2, dev or cal; FAMILY
    llama or gemma; BLOCK block01 to block23 for a run, block01 to block04 for dev, the rate for cal; the later
    training (|later) exists in run1 and run2 alone, since a development block and the calibration train no later
    phase (lines 198, 233, 234)."""
    if family not in FAMILIES:
        raise ValueError("FAMILY is llama or gemma (line 225)")
    if block not in _block_names(run):
        raise ValueError("%r is not a BLOCK of %s (line 225)" % (block, run))
    if part not in ("path", "later"):
        raise ValueError("a curriculum stream is path or later (lines 233, 234)")
    if part == "later" and run not in RUNS:
        raise ValueError("a later-training stream exists in run1 and run2 alone (line 234)")
    return "curriculum|%s|%s|%s|%s" % (run, family, block, part)


def parse_curriculum_label(label):
    """The (RUN, FAMILY, BLOCK, part) of a curriculum label; refuses any other label."""
    p = label.split("|")
    if len(p) != 5 or p[0] != "curriculum":
        raise ValueError("not a curriculum label: %r" % label)
    curriculum_label(p[1], p[2], p[3], p[4])
    return p[1], p[2], p[3], p[4]


def curriculum_budget(label):
    """A curriculum stream's billed tokens: 3 million for the calibration's designated path (lines 194, 233), 2
    million for any other path, to the installation point (line 194), 1 million for the later training (lines 86,
    204)."""
    run, _family, _block, part = parse_curriculum_label(label)
    if part == "later":
        return LATER_TOKENS
    if run == "cal":
        return CALIBRATION_PATH_TOKENS
    return INSTALLATION_POINT_TOKENS


def curriculum_checkpoints(label):
    """The billed-token targets at which a stream's line is read before its end: the 18 of line 194 for the
    calibration's designated path (its last, 3 million, being the phase's end), none for any other path (its end
    is the installation point), and none for the later training, whose midpoint is a step boundary
    (PhasePlan.midpoint), never a cut."""
    run, _family, _block, part = parse_curriculum_label(label)
    if run == "cal" and part == "path":
        return CALIBRATION_CHECKPOINTS
    return ()


def all_curriculum_labels():
    """Every curriculum stream the run holds, in a fixed order: the calibration's six paths, the development
    floor's eight, then run1's and run2's paths and later streams, family by family and block by block."""
    out = []
    for fam in FAMILIES:
        for rate in CAL_RATES:
            out.append(curriculum_label("cal", fam, rate, "path"))
    for fam in FAMILIES:
        for blk in _block_names("dev"):
            out.append(curriculum_label("dev", fam, blk, "path"))
    for run in RUNS:
        for fam in FAMILIES:
            for blk in _block_names(run):
                out.append(curriculum_label(run, fam, blk, "path"))
                out.append(curriculum_label(run, fam, blk, "later"))
    return out


# ---------------------------------------------------------------------------------------------------------------
# The curriculum's examples (lines 182, 222, 233, 234).

def _check_weights(weights):
    total = 0
    last = 0
    for size, w in weights:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1 or size > u87_lang.MAX_SIZE:
            raise ValueError("a curriculum size is a whole number of operations from 1 to %d" % u87_lang.MAX_SIZE)
        if size <= last:
            raise ValueError("curriculum sizes are listed in increasing order, each once")
        if isinstance(w, bool) or not isinstance(w, int) or w < 0:
            raise ValueError("a curriculum weight is a whole number of 0 or more")
        last = size
        total += w
    if total < 1:
        raise ValueError("the curriculum's weights sum to nought")
    return total


def draw_size(stream, weights=CURRICULUM_SIZE_WEIGHTS):
    """One curriculum example's size: an integer below the weights' sum, drawn from the stream (line 221), names
    the size whose cumulative weight first exceeds it, the sizes taken in increasing order."""
    total = _check_weights(weights)
    r = stream.below(total)
    acc = 0
    for size, w in weights:
        acc += w
        if r < acc:
            return size
    raise AssertionError("unreachable")


class CurriculumDrawer(object):
    """A curriculum stream's examples in order (line 233 or 234): each example is its size (draw_size, by decision
    E1335's weights), then make_task(stream, size), both from the label's one stream. Two redraws, each as the next
    example from the same stream (READING: the next example, its size drawn again, as the words "the next example"
    say):
      - an example of three operations or more whose specification's SHA-256 is that of a task of either ladder
        (line 222), counted in "redrawn";
      - an example whose token identifiers (example_token_ids: the family tokeniser's encoding with its beginning
        token, then the end-of-sequence identifier) number more than WINDOW_TOKENS, 1,024 (decision E1335: "an
        example that would be cut is redrawn, never truncated"), counted in "redrawn for length".
    One example not made acceptable within 1,000 draws, the first counted, raises PropertyFailed (line 222's limit,
    applied to both redraws together). An example holding a call line raises PropertyFailed (line 182). Examples
    of one and two operations that equal a ladder task by the same hash are kept and their specifications noted,
    for repeat_counts.

    encode is the family's pinned tokeniser's encoding and eos_id its one end-of-sequence identifier (the
    manifest's), injected so that this file loads no tokeniser and its tests run on made-up ones. The stream's
    examples therefore depend on the family's tokeniser, and each label names its family.

    Each example is a dict: "index" (from nought in the stream), "size", "specification", "program", "text"
    (example_text), "specification sha256" and "tokens" (the number of its token identifiers in the family's
    tokeniser)."""

    def __init__(self, stream, label, ladder_hash_set, encode, eos_id, weights=CURRICULUM_SIZE_WEIGHTS,
                 make_task=None, window_tokens=WINDOW_TOKENS):
        parse_curriculum_label(label)
        _check_weights(weights)
        self.stream = stream
        self.label = label
        self.ladder_hash_set = ladder_hash_set
        self.encode = encode
        self.eos_id = eos_id
        self.weights = weights
        self.make = make_task or u87_lang.make_task
        self.window_tokens = window_tokens
        self.index = 0
        self.redrawn = 0
        self.redrawn_for_length = 0
        self.small_hashes = set()

    def __iter__(self):
        return self

    def __next__(self):
        for _attempt in range(REDRAW_LIMIT):
            size = draw_size(self.stream, self.weights)
            task = _make(self.make, self.stream, size, self.label)
            _check_task(task, size, self.label)
            h = specification_sha256(task)
            if size >= DISTINCT_FROM_SIZE and h in self.ladder_hash_set:
                self.redrawn += 1
                continue
            text = example_text(task)
            n = len(example_token_ids(text, self.encode, self.eos_id))
            if n > self.window_tokens:
                self.redrawn_for_length += 1
                continue
            break
        else:
            raise PropertyFailed("curriculum distinct", "%s example %d not made acceptable within %d draws"
                                 % (self.label, self.index, REDRAW_LIMIT))
        if size < DISTINCT_FROM_SIZE:
            self.small_hashes.add(h)
        ex = {
            "index": self.index,
            "size": size,
            "specification": task["specification"],
            "program": task["reference program"],
            "text": text,
            "specification sha256": h,
            "tokens": n,
        }
        if has_call_line(ex["text"]):
            raise PropertyFailed("no call line", "%s example %d holds a call line" % (self.label, self.index))
        self.index += 1
        return ex

    next = __next__


def fill_curriculum(drawer, budget=None, checkpoints=None):
    """Draw a stream's examples in order until its phase holds exactly its budget of billed tokens (lines 86, 192;
    curriculum_budget by default), and plan the phase (Packer). Returns (examples, plan): the examples the phase
    reads, the last of them possibly cut (plan.last_example_tokens of its token identifiers are read), and the
    PhasePlan, with the stream's checkpoint cuts (curriculum_checkpoints by default).

    The examples follow from the label's stream and the family's tokeniser (the drawer's encode and end-of-sequence
    identifier, which set each example's token count and the window's redraws), so a stream is filled once for its
    family."""
    if budget is None:
        budget = curriculum_budget(drawer.label)
    if checkpoints is None:
        checkpoints = curriculum_checkpoints(drawer.label)
    packer = Packer(budget, checkpoints=checkpoints)
    examples = []
    while not packer.done:
        ex = next(drawer)
        packer.add(ex["tokens"], key=ex["text"])
        examples.append(ex)
    return examples, packer.plan()


def curriculum_line(example):
    """A curriculum example as its stream's file holds it, one JSON line (dumps_line)."""
    return dumps_line(example)


def repeat_counts(sealed, dev, curriculum_small_hashes):
    """The numbers the seed commitment prints at one and two operations (line 222): the tasks each ladder repeats
    within itself, the tasks the two ladders share (the development ladder's tasks whose specification is a
    sealed-ladder task's, and the distinct specifications shared), and the ladder tasks that curriculum examples
    repeat (each ladder's tasks, by position, whose specification some curriculum example of one or two operations
    holds; curriculum_small_hashes is the union of every stream's CurriculumDrawer.small_hashes). READING: "the
    number of ladder tasks that curriculum examples repeat" counts ladder tasks, by position, in each ladder."""
    def repeated_by_curriculum(lad):
        return sum(1 for t in lad["tasks"]
                   if t["size"] < DISTINCT_FROM_SIZE and specification_sha256(t) in curriculum_small_hashes)
    return {
        "ladder repeated within": sealed["repeated within"],
        "dev-ladder repeated within": dev["repeated within"],
        "ladders shared": dev["shared"],
        "ladders shared distinct": dev["shared distinct"],
        "ladder tasks repeated by curriculum": repeated_by_curriculum(sealed),
        "dev-ladder tasks repeated by curriculum": repeated_by_curriculum(dev),
        "ladder redrawn": sealed["redrawn"],
        "dev-ladder redrawn": dev["redrawn"],
    }


def curriculum_redraw_counts(drawers):
    """The curriculum's redraws, summed over its streams, for the seed commitment (line 222: "the numbers of tasks
    and examples redrawn"): those redrawn against the ladders and, apart, those redrawn for length (E1335)."""
    return {
        "curriculum redrawn": sum(d.redrawn for d in drawers),
        "curriculum redrawn for length": sum(d.redrawn_for_length for d in drawers),
    }


# ---------------------------------------------------------------------------------------------------------------
# The curriculum's token counting (lines 86, 192, 194, 204).

class Packer(object):
    """Packs a phase's examples, in their order, into sequences of up to 1,024 tokens (line 192): the examples'
    token identifiers are laid end to end and cut at every multiple of 1,024, an example that does not fit being
    cut at a sequence's end and continued at the next sequence's start. A piece is the part of one example that
    lies in one sequence; its first token carries no loss and every other token does, so a piece of m tokens bills
    m - 1 (line 192). The phase ends at the token whose loss brings the billed tokens to exactly the budget (line 86,
    "cut to the token"), and never with a trailing piece start.

    A checkpoint target c (a whole number of billed tokens below the budget, or the budget itself) is cut at the
    position just after the token whose loss brings the billed tokens to c (READING; FOR-T2-D.md): the step that
    crosses the cut is split there, its two parts trained one after the other on the same sequences, each part's
    loss on its own positions alone, so every token keeps the context and the loss it has without the cut, and
    the line's state at the cut is its state at exactly c billed tokens.

    Positions count the phase's tokens from nought. add(n) takes an example of n token identifiers and returns how
    many of them the phase reads (fewer than n only for the phase's last example)."""

    def __init__(self, budget, checkpoints=(), sequence_tokens=SEQUENCE_TOKENS, batch_sequences=BATCH_SEQUENCES):
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError("a phase's budget is a whole number of billed tokens of 1 or more")
        last = 0
        for c in checkpoints:
            if isinstance(c, bool) or not isinstance(c, int) or c <= last or c > budget:
                raise ValueError("checkpoints are whole numbers of billed tokens, increasing, within the budget")
            last = c
        self.budget = budget
        self.checkpoints = tuple(checkpoints)
        self.S = sequence_tokens
        self.B = batch_sequences
        self.t = 0                 # tokens placed
        self.billed = 0
        self.piece_starts = []     # positions of every piece's first token
        self.example_starts = []   # positions of every example's first token
        self.example_tokens = []   # tokens of each example the phase reads
        self.cuts = {}             # checkpoint target -> position just after its token
        self.distinct_keys = set()
        self.distinct_tokens = 0
        self.done = False

    def add(self, n, key=None):
        if self.done:
            raise ValueError("the phase is already at its budget")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("an example holds at least one token")
        self.example_starts.append(self.t)
        taken = 0
        while taken < n:
            room = self.S - self.t % self.S
            m = min(n - taken, room)
            need = self.budget - self.billed
            if m - 1 >= need:
                m = need + 1
            self._cuts_within(self.t, m)
            self.piece_starts.append(self.t)
            self.billed += m - 1
            self.t += m
            taken += m
            if self.billed == self.budget:
                self.done = True
                break
        self.example_tokens.append(taken)
        if key is None or key not in self.distinct_keys:
            self.distinct_tokens += taken
            if key is not None:
                self.distinct_keys.add(key)
        return taken

    def _cuts_within(self, start, m):
        """Record each checkpoint reached inside a piece of m tokens starting at start: after k tokens of the piece
        the billed count is billed + k - 1 (k of 1 or more)."""
        for c in self.checkpoints:
            if c in self.cuts:
                continue
            if self.billed < c <= self.billed + m - 1:
                self.cuts[c] = start + (c - self.billed) + 1

    def plan(self):
        if not self.done:
            raise ValueError("the phase has not reached its budget")
        return PhasePlan(self)


class PhasePlan(object):
    """A filled phase: its tokens, pieces, sequences and steps, and its counts as line 192 prints them.

    tokens            the tokens the phase reads, piece starts included
    billed            the billed tokens, equal to the loss-bearing tokens and to the budget (lines 86, 192)
    loss_bearing      the same number, named as line 192 names it
    distinct_tokens   the tokens of the phase's distinct examples, each counted once (READING: an example repeated
                      in the phase, by its text, counts once; for the curriculum, one pass, this differs from the
                      tokens only by repeats at one and two operations; FOR-T2-D.md)
    pieces            the number of pieces
    sequences         the number of sequences, the last possibly part full
    examples          the number of examples the phase reads, the last possibly cut
    last_example_tokens  the tokens of the last example the phase reads
    steps             the optimiser steps: [(start, end)] loss-position ranges, a step being a batch of 16
                      sequences, split at each checkpoint cut, the last cut to the token (line 86)
    cuts              checkpoint target -> position just after its token"""

    def __init__(self, packer):
        self.budget = packer.budget
        self.tokens = packer.t
        self.billed = packer.billed
        self.loss_bearing = packer.billed
        self.distinct_tokens = packer.distinct_tokens
        self.piece_starts = tuple(packer.piece_starts)
        self.pieces = len(self.piece_starts)
        self.example_starts = tuple(packer.example_starts)
        self.examples = len(packer.example_tokens)
        self.last_example_tokens = packer.example_tokens[-1]
        self.sequence_tokens = packer.S
        self.batch_sequences = packer.B
        self.sequences = (self.tokens + packer.S - 1) // packer.S
        self.cuts = dict(packer.cuts)
        bounds = set(range(packer.S * packer.B, self.tokens, packer.S * packer.B))
        bounds.update(p for p in self.cuts.values() if p < self.tokens)
        bounds.add(self.tokens)
        edges = [0] + sorted(bounds)
        self.steps = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def billed_in(self, start, end):
        """The billed tokens among positions start to end - 1: every position but the piece starts."""
        lo = bisect.bisect_left(self.piece_starts, start)
        hi = bisect.bisect_left(self.piece_starts, end)
        return (end - start) - (hi - lo)

    def step_billed(self):
        """Each step's billed tokens, in order; their sum is the budget."""
        return [self.billed_in(a, b) for a, b in self.steps]

    def step_sequences(self, step):
        """The sequences (indices from nought) a step's loss positions lie in; a split step's two parts each feed
        their sequences whole, the loss on their own positions alone."""
        a, b = self.steps[step]
        return list(range(a // self.sequence_tokens, (b - 1) // self.sequence_tokens + 1))

    def cut_position(self, target):
        """The position just after the token whose loss brings the billed tokens to target (a checkpoint or the
        budget)."""
        if target == self.budget:
            return self.tokens
        return self.cuts[target]

    def cut_step(self, target):
        """The number of steps completed when the line reaches target billed tokens (the step ending at its cut)."""
        pos = self.cut_position(target)
        for i, (_a, b) in enumerate(self.steps):
            if b == pos:
                return i + 1
        raise AssertionError("a cut is always a step's end")

    def midpoint(self, target=MIDPOINT_TOKENS):
        """The first step boundary at or after target billed tokens (line 204): (steps completed, position, billed
        tokens at that boundary)."""
        acc = 0
        for i, (a, b) in enumerate(self.steps):
            acc += self.billed_in(a, b)
            if acc >= target:
                return i + 1, b, acc
        raise ValueError("the phase holds fewer than %d billed tokens" % target)

    def example_ranges(self):
        """Each example's (start, end) positions in the phase, the last cut where the phase ends."""
        ends = list(self.example_starts[1:]) + [self.tokens]
        return list(zip(self.example_starts, ends))

    def summary(self):
        """The counts line 192 prints for a phase, and the plan's shape."""
        return {
            "billed tokens": self.billed,
            "distinct tokens": self.distinct_tokens,
            "loss-bearing tokens": self.loss_bearing,
            "optimiser steps": len(self.steps),
            "tokens": self.tokens,
            "pieces": self.pieces,
            "sequences": self.sequences,
            "examples": self.examples,
            "last example tokens": self.last_example_tokens,
            "checkpoint steps": dict((str(c), self.cut_step(c)) for c in sorted(self.cuts)),
        }


def plan_phase(lengths, budget, checkpoints=(), keys=None, sequence_tokens=SEQUENCE_TOKENS,
               batch_sequences=BATCH_SEQUENCES):
    """Plan a phase from its examples' token counts in order (and optional keys, for its distinct tokens); stops
    at the budget. Raises ValueError where the examples hold fewer billed tokens than the budget."""
    p = Packer(budget, checkpoints, sequence_tokens, batch_sequences)
    for i, n in enumerate(lengths):
        p.add(n, None if keys is None else keys[i])
        if p.done:
            break
    return p.plan()


def object_sha256(obj):
    """The SHA-256 of a generated object's JSON line (dumps_line), for the seed commitment's file hashes."""
    return hashlib.sha256(dumps_line(obj).encode("ascii")).hexdigest()
