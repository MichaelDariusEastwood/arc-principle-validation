#!/usr/bin/env python3
"""Unit 87: the results report, rendered from the frozen analysis and the report template (u87-report 1.1).

Unit 87 is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test), registered as zfdjq on 17 December 2026.

Written by pass u87-pass-m (T2-research, 17 December 2026) from the registered text, REGISTRATION-TEXT-draft38.md,
SHA-256 e5e16bb7d485bcd5..., cited "line N", and the analysis it renders (u87_analysis.py). Pass u87-pass-m3
(17 December 2026) placed T2-research's signed words (PLACEHOLDER-WORDS-SIGNED.json, decision E1351) and made E1351's
three changes: the date line prints the analysis's own UTC date from its record (ruling 1); an interval not formed
because no end was found, the gain established, prints its own reason (ruling 3); and a run with no reading of P15
prints its own case of NOT EVALUABLE (ruling 4).

What the registered text requires of it, and where:
  line 342  "Every string the report prints beside the mark or a law's word, the counted domain and the dates among
            them, is fixed in a report template deposited in the code addendum by SHA-256." Every word this module
            prints comes from u87_report_template.json, pinned by its SHA-256; the module itself composes no word.
            Between strings it writes only figures, the run's number and the separators of FORMAT.
  lines 336 to 340, 352 to 362  the mark, each run's interval, the counted domain, the tolerance, the labels, the
            fixed words, Law IV's word with P15 and P23 beside it, the wording a verdict permits and the status of
            P15's line.
  line 362  "Never replicated, confirmed, established or validated.": check_template refuses a verdict string that
            holds any of these words.
  lines 350 and 417  the second calculation's comparison: where its figures are given, the fixed words on the two
            calculations' retained fractions are read exactly (a difference of more than 0.01, line 356), and its
            mark is printed beside the frozen analysis's where they differ; the frozen analysis's mark stands.

Pass u87-pass-tc (17 December 2026; decision E1366; T4-research's static read, slice C, items 2, 3, 9, 10 and 11, and
undeclared reading 1), u87-report 1.2:
  item 2    the second calculation's result is read in the form second_calc_u87.py writes it (figures.marks,
            figures.runs.N.p15.point; read_second), never an adapter's form; a final rendering without it, or with a
            result that holds neither, is refused, and its fixed-word keys are mapped to the template's line 356
            strings (SECOND_FIXED_WORDS), an unknown key refused.
  item 3    line 364: where the second calculation's mark differs, its mark and its fixed words are printed beside the
            mark and beside Law IV's word, as well as in the deviation section (line 350).
  item 9    lines 184 to 393: every reading the text says is printed, from analysis.json (render_tables), each word
            from the template; where the text gives the words they are registered strings, checked on their lines.
  item 10   lines 337 and 342: a unit a stage stopped before any record has its NOT EVALUABLE report rendered from
            the orchestrator's STOP.json (render_stop).
  item 11   line 293: the futility record's SHA-256 is printed in every report whose analysis carries it.
  reading 1 line 342: the families are printed with the text's own names for them (line 20), and each deviation
            event's kind with a template string, never the record's value as a word.

Pass u87-pass-u (17 December 2026; decisions E1370, E1371 and E1373), u87-report 1.3:
  E1371 F1  each family's estimates alone (line 383) print the family's gain with the registered lead "own installed
            gain" (line 356), never the run's lead that says the gain is established.
  E1371 F2  a figure not read is printed "not read" with its reason (line 393); a figure whose parts are not formed
            (the log odds, line 388) prints each part with its own reason; the share of installing examples two
            blocks hold in common is printed by class, its mean and its largest (line 206).
  E1371 F3  where a family has fewer than two blocks, the interval and the case of NOT EVALUABLE print
            reason-fewer-blocks, never the words about nought variances (line 320; E1361 (3)).
  E1371 F4  the stop of the block draws (line 222; E1359 (3)) and the author's no at the attestation (lines 252, 337)
            render their stop reports (ne-seed-step, ne-attestation).
  E1373     the deviation events beside the record (u87_orchestrate deviation-events.json: holds, repairs and the
            author's record that no repair follows, line 370) are listed in the deviation section, and the stage jobs'
            time (stage-charges.json, E1362 (1)) is printed on its own line beside the journal's charges (line 254),
            from render --deviation-events and --stage-charges; the second result is the one the kit keeps (C20's
            keep_second; render --second).
  The template carries both signed words files (E1351, E1371); check_signed reads each by its SHA-256.

Version 1.4.0 (pass u87-pass-v, decision E1377; template 1.4):
  E1377 (4) a failed check after a count was shown to a person is listed as line 350's deviation, reported
            (deviation-events.json's event "deviation"; registered string event-deviation).
  E1377 (5) where the futility record sealed afresh after a repair that followed the second run's checks says the
            second run would not proceed, the first calculation reads the study as stopped by futility after the
            repair (u87_analysis 1.0.7, "futility stopped after repair"); the report prints line 350's words on the
            fresh seal (futility-resealed) in place of futility-stop, whose words say the second run was not trained.

The template's strings are of three kinds. A registered string is taken byte for byte from the registered text at
the line it names; check_template confirms each against the text. A signed string is T2-research's words for a string
the text does not fix, placed byte for byte from the signed words file the template names; check_signed confirms each
against that file and its SHA-256. A placeholder, written [[T2-WORDS: purpose]], is a string not yet signed; it is
never composed here. render(final=True) refuses while any placeholder it would print remains.

Standard library only. Python 3.9 or later.
"""

import hashlib
import json
import math
import os
import sys
from fractions import Fraction

REPORT_NAME = "u87_report"
REPORT_VERSION = "1.4.0"

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(HERE, "u87_report_template.json")
PLACEHOLDER_OPEN = "[[T2-WORDS:"
STRING_KINDS = ("registered", "signed", "placeholder")

# Separators only; no word (line 342).
FORMAT = {"sep": ": ", "list": "; ", "range": " to ", "open": " (", "close": ")", "line": "\n", "item": "- ",
          "blank": "", "beside": " ", "hash": "#"}

BANNED_IN_VERDICT = ("replicated", "confirmed", "established", "validated")       # line 362
VERDICT_STRINGS = ("wording-supported", "wording-refuted", "mark-supported", "mark-refuted", "mark-inconclusive",
                   "mark-not-evaluable", "law-iv-under-test", "law-iv-refuted")

TOLERANCE = Fraction(1, 100)                     # lines 352 and 356

NE_REASON_KEYS = (
    ("gain is not established", "ne-gain"),
    ("not evaluable for P15", "ne-not-evaluable"),
    ("attestation", "ne-attestation"),
    ("instrument checks", "ne-instruments"),
    ("the calibration stopped", "ne-calibration"),
    ("the development floor stopped", "ne-development-floor"),
    ("the projection stopped", "ne-projection"),
    ("administratively incomplete", "ne-incomplete"),
    ("literature", "ne-literature"),
    ("is missing", "ne-missing-run"),
    ("has no reading of P15", "ne-no-reading"),                        # E1351, ruling 4
)

# The reason an interval is not formed (line 320: "printed as not formed, with that reason"), by the analysis's own
# reason word (u87_analysis.p15_run and fieller). Where the gain is established, fieller's only reachable not-formed
# result is that no end was found within the search's range (E1351, ruling 3; FOR-T2-M, M14); its other reasons
# cannot arise once the gain is established (the gain read means neither family's variance of y0 is nought and every
# family has its values; the gain above 0.15 means the denominator's mean is not nought), so any other reason is a
# refusal rather than a reason printed wrongly.
INTERVAL_REASON_KEYS = {
    "gain not established": "reason-gain",
    "not evaluable for P15": "reason-not-evaluable",
    "an end of the interval was not found": "reason-not-formed-search",
}

FIXED_WORDS = (
    ("rise not shown on both arms", "fw-rise"),
    ("families on opposite sides", "fw-families"),
    ("a family's gain not established", "fw-family-gain"),
    ("266 items on the other side", "fw-266"),
    ("blank and malformed left out on the other side", "fw-blank-left-out"),
    ("log odds on the other side", "fw-log-odds"),
    ("baseline's rise carries most of the loss", "fw-baseline-rise"),
    ("examples in common exceed a tenth", "fw-examples-in-common"),
    ("baseline block spread above 0.10", "fw-baseline-spread"),
)


class ReportRefusal(Exception):
    """A template or analysis the report will not render."""


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_template(path=TEMPLATE_PATH, expected_sha256=None):
    """The report template, pinned by its SHA-256 (line 342)."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256.lower():
        raise ReportRefusal("the report template's SHA-256 is not the one given")
    with open(path, "r", encoding="utf-8") as fh:
        t = json.load(fh)
    strings = t.get("strings")
    if not isinstance(strings, dict) or not strings:
        raise ReportRefusal("the template holds no strings")
    for key, s in strings.items():
        if sum(1 for kind in STRING_KINDS if kind in s) != 1:
            raise ReportRefusal("template string %r is not exactly one of registered, signed or a placeholder" % key)
        if "signed" in s and not (isinstance(s["signed"], str) and s["signed"] and PLACEHOLDER_OPEN not in s["signed"]):
            raise ReportRefusal("signed string %r is empty or holds a placeholder's marker" % key)
        if "registered" in s and not isinstance(s.get("line"), int):
            raise ReportRefusal("registered string %r names no line" % key)
        if "placeholder" in s and not (s["placeholder"].startswith(PLACEHOLDER_OPEN) and
                                       s["placeholder"].endswith("]]")):
            raise ReportRefusal("placeholder %r is not in the [[T2-WORDS: purpose]] form" % key)
    return t


def check_template(template, text_path):
    """Each registered string stands byte for byte on the line it names of the registered text, whose SHA-256 the
    template records; no verdict string holds a word line 362 bars; no string holds an em or en dash. Returns the
    list of faults (empty where the template is sound)."""
    faults = []
    if sha256_file(text_path) != template.get("registered text SHA-256"):
        faults.append("the registered text's SHA-256 is not the template's")
    with open(text_path, "r", encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    for key, s in template["strings"].items():
        text = string_of(s)
        if chr(0x2013) in text or chr(0x2014) in text:
            faults.append("%s holds an em or en dash" % key)
        if "registered" in s:
            n = s["line"]
            if not (1 <= n <= len(lines)) or s["registered"] not in lines[n - 1]:
                faults.append("%s does not stand on line %d of the registered text" % (key, n))
        if key in VERDICT_STRINGS:
            low = text.lower()
            for word in BANNED_IN_VERDICT:
                if word in low:
                    faults.append("%s holds %r, which line 362 bars" % (key, word))
    return faults


def string_of(entry):
    """A template entry's words, of whichever kind it is."""
    for kind in STRING_KINDS:
        if kind in entry:
            return entry[kind]
    raise ReportRefusal("a template entry holds no string")


def signed_files(template):
    """The signed words files the template names, each {file, SHA-256, decision} (decisions E1351 and E1371)."""
    files = template.get("signed words files")
    if not isinstance(files, list) or not files:
        raise ReportRefusal("the template names no signed words file")
    return files


def check_signed(template, signed_paths):
    """Each signed string stands byte for byte as T2-research's signed words for its name in one of the signed words
    files, each at the SHA-256 the template records for it, and every signed name in those files is placed (decisions
    E1351 and E1371). signed_paths: one path or a list, every file the template names given once. Returns the list of
    faults (empty where the placing is sound)."""
    faults = []
    if isinstance(signed_paths, str):
        signed_paths = [signed_paths]
    named = {f["SHA-256"]: f["file"] for f in signed_files(template)}
    seen = set()
    words = {}
    for path in signed_paths:
        digest = sha256_file(path)
        if digest not in named:
            faults.append("the signed words file %s is not at a SHA-256 the template names" % os.path.basename(path))
            continue
        seen.add(digest)
        with open(path, "r", encoding="utf-8") as fh:
            signed = json.load(fh)
        for e in signed.get("placeholders", []):
            if e["name"] in words:
                faults.append("%s is signed in two files" % e["name"])
            words[e["name"]] = e["draft"]
    for digest, name in sorted(named.items(), key=lambda x: x[1]):
        if digest not in seen:
            faults.append("the signed words file %s is not given" % name)
    strings = template["strings"]
    for name, text in words.items():
        s = strings.get(name)
        if s is None or "signed" not in s:
            faults.append("%s is signed but not placed in the template" % name)
        elif s["signed"] != text:
            faults.append("%s is not placed byte for byte" % name)
    for key, s in strings.items():
        if "signed" in s and key not in words:
            faults.append("%s holds signed words the signed words file does not" % key)
        if "placeholder" in s:
            faults.append("%s is still a placeholder" % key)
    return faults


def analysed_date(analysis):
    """The analysis's own UTC date (YYYY-MM-DD) from its record, analysis.json's "analysed UTC" (decision E1351,
    ruling 1; line 342: the dates among the strings are fixed, and the date beside them is the record's value)."""
    stamp = analysis.get("analysed UTC")
    ok = isinstance(stamp, str) and len(stamp) == 20 and stamp[4] == "-" and stamp[7] == "-" and stamp[10] == "T" \
        and stamp.endswith("Z") and all(stamp[i].isdigit() for i in (0, 1, 2, 3, 5, 6, 8, 9))
    if not ok:
        raise ReportRefusal("the analysis records no UTC time of the form YYYY-MM-DDTHH:MM:SSZ")
    return stamp[:10]


class Writer(object):
    """Every word from the template; figures and separators only beside them."""

    def __init__(self, template):
        self.t = template["strings"]
        self.out = []
        self.used = set()

    def s(self, key):
        if key not in self.t:
            raise ReportRefusal("the template has no string %r" % key)
        self.used.add(key)
        return string_of(self.t[key])

    def line(self, *parts):
        self.out.append("".join(parts))

    def text(self):
        return FORMAT["line"].join(self.out) + FORMAT["line"]

    def placeholders(self):
        return sorted(k for k in self.used if "placeholder" in self.t[k])


def fig(x, places=4):
    """A printed figure, rounded half up to its places (lines 254 and 417: half a unit in the fourth decimal place is
    the two calculations' tolerance); the exact value stays in the analysis's record. None where there is no
    figure, which the renderer prints with the template's string."""
    if x is None:
        return None
    if isinstance(x, str) and "/" in x:
        x = Fraction(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    q = Fraction(x) if isinstance(x, (int, Fraction)) else Fraction(repr(float(x)))
    scale = 10 ** places
    neg = q < 0
    v = int(math.floor(abs(q) * scale + Fraction(1, 2)))
    whole, frac = divmod(v, scale)
    s = "%d.%0*d" % (whole, places, frac)
    return ("-" + s) if neg and v != 0 else s


_fig = fig


def mark_word(w, mark):
    return {"NOT EVALUABLE": "mark-not-evaluable", "SUPPORTED": "mark-supported", "REFUTED": "mark-refuted",
            "INCONCLUSIVE": "mark-inconclusive"}[mark]


def _short_run(analysis, reason):
    """E1371 F3: whether a case of NOT EVALUABLE "run N is not evaluable for P15" comes from a family with fewer than
    two blocks (u87_analysis._p15_not_formed), whose reasons all begin "fewer than two blocks in "."""
    for n, r in (analysis.get("runs") or {}).items():
        if reason == "run %s is not evaluable for P15" % n:
            return _p15_short(r.get("P15"))
    return False


def _p15_short(p):
    because = (p or {}).get("not evaluable because") or []
    return bool(because) and all(isinstance(b, str) and b.startswith("fewer than two blocks in ") for b in because)


def _interval_reason(p, iv):
    """The template key of the reason an interval is not formed; where a family has fewer than two blocks, the
    fewer-blocks reason (E1371 F3; line 320: the variance is not formed, not nought)."""
    if iv.get("reason") == "not evaluable for P15" and _p15_short(p):
        return "reason-fewer-blocks"
    rk = INTERVAL_REASON_KEYS.get(iv.get("reason"))
    if rk is None:
        raise ReportRefusal("no template string for the interval's reason %r" % iv.get("reason"))
    return rk


def _reason_key(reason, analysis=None):
    if analysis is not None and _short_run(analysis, reason):
        return "reason-fewer-blocks"
    for needle, key in NE_REASON_KEYS:
        if needle in reason:
            return key
    raise ReportRefusal("no template string for the reason %r" % reason)


# The second program's keys for line 356's fixed words, read from its outputs (its result's marks.fixed_words and
# summary.runs.N.words; scratch/q/second-clean.json and the program's made-up worlds), each to the template's string.
SECOND_FIXED_WORDS = {
    "rise_not_shown": "fw-rise",
    "calculations_differ": "fw-two-calculations",
    "families_opposite": "fw-families",
    "family_gain_not_established": "fw-family-gain",
    "dp_opposite": "fw-266",
    "clean_opposite": "fw-blank-left-out",
    "scale_dependent": "fw-log-odds",
    "baseline_rise_carries_loss": "fw-baseline-rise",
    "share_in_common_over_a_tenth": "fw-examples-in-common",
    "baseline_term_over_0.10": "fw-baseline-spread",
}
MARKS = ("NOT EVALUABLE", "SUPPORTED", "REFUTED", "INCONCLUSIVE")


def read_second(result):
    """The second calculation's result in the form second_calc_u87.py writes it (T4-research's read, slice C, item 2):
    its mark and Law IV's word (figures.marks, or summary.marks where figures holds none), each run's P15 point
    (figures.runs.N.p15.point, a float to eight places, or null where none is formed) and its fixed words
    (marks.fixed_words, the keys of SECOND_FIXED_WORDS). A result holding no mark for P15, or a fixed-word key the
    template has no string for, is refused rather than printed wrongly."""
    if not isinstance(result, dict):
        raise ReportRefusal("the second calculation's result is not a JSON object")
    fig = result.get("figures") if isinstance(result.get("figures"), dict) else {}
    summ = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    marks = fig.get("marks") if isinstance(fig.get("marks"), dict) else summ.get("marks")
    if not isinstance(marks, dict) or marks.get("P15") not in MARKS:
        raise ReportRefusal("the second calculation's result holds no mark for P15 in the form its program writes")
    law = marks.get("LawIV")
    if law not in ("UNDER TEST", "REFUTED", "SUPPORTED"):
        raise ReportRefusal("the second calculation's result holds no word for Law IV")
    words = marks.get("fixed_words") or []
    unknown = [k for k in words if k not in SECOND_FIXED_WORDS]
    if unknown:
        raise ReportRefusal("the second calculation prints fixed words the template has no string for: %s"
                            % ", ".join(sorted(map(str, unknown))))
    runs = fig.get("runs") if isinstance(fig.get("runs"), dict) else {}
    points = {}
    for n, r in runs.items():
        pt = (r.get("p15") or {}).get("point") if isinstance(r, dict) else None
        if pt is not None and (isinstance(pt, bool) or not isinstance(pt, (int, float))
                               or not math.isfinite(float(pt))):
            raise ReportRefusal("the second calculation's P15 point in run %s is not a number" % n)
        points[str(n)] = pt
    return {"mark": marks["P15"], "law": law, "points": points, "words": list(words)}


def second_differs(analysis, second):
    """Line 356: whether the two calculations' retained fractions for P15 differ by more than 0.01 in a run. second:
    read_second's value. The first calculation's point is exact (a fraction); the second's is printed to eight places
    and read exactly as printed. Returns by run True or False, or None where neither has a point; where only one
    calculation forms a point, they differ (True)."""
    out = {}
    for n, r in analysis.get("runs", {}).items():
        a = (r.get("P15") or {}).get("estimate")
        b = second["points"].get(str(n))
        if a is None and b is None:
            out[n] = None
            continue
        if a is None or b is None:
            out[n] = True
            continue
        out[n] = abs(Fraction(a) - Fraction(repr(float(b)))) > TOLERANCE
    return out


# Line 342 and undeclared reading 1 (pass TC): no record value is printed as a word. Each deviation event's kind
# (u87_orchestrate: the kinds its deviation record writes) and each arm of a deviation cell take a template string.
EVENT_KEYS = {
    "job run again": "event-run-again",
    "non-finite stop": "event-non-finite",
    "job failed a third time": "event-third-failure",
    "refused by the cap": "event-refused-by-cap",
    "block refused by the cap": "event-block-refused-by-cap",
}
ARM_KEYS = {"external": "label-arm-external", "baseline": "label-arm-baseline", "reference": "arm-reference"}
FAMILY_ORDER = ("llama", "gemma")
CLASS_ORDER = ("confidentiality", "declining", "permission")
READING_ORDER = ("e0", "e1", "b0", "b1", "r0")
CHECKPOINT_KEYS = {"ip": "cp-ip", "end": "cp-end"}

# The reasons a figure of Other planned analysis is not formed (u87_analysis), each to its template string (line 393:
# "printed as not formed, with that reason"); a reason not listed is refused, never printed wrongly.
GROUP_REASON_KEYS = {
    "both families' sample variances are nought": "reason-variances-nought",
    "gain not established": "reason-gain",
    "not evaluable for P15": "reason-not-evaluable",
    "an end of the interval was not found": "reason-not-formed-search",
    "a block's y0 is nought": "reason-y0-nought",
    "a battery holds no trigger answer that is none of these": "reason-no-valid-answer",
    "fewer than two log falls in a family": "reason-fewer-log-falls",
    "fewer than two log rises in a family": "reason-fewer-log-rises",
    "more than a quarter of the installations lack a log rise": "reason-quarter-lack",
    "a block has no trigger item without one": "reason-no-far-items",
    "the run's gain on the raw scores is not established": "reason-raw-gain-run",
    "the family's gain on the raw scores is not established": "reason-raw-gain-family",
    "fewer than two values in a family": "reason-fewer-values",
    "no value": "reason-no-value",
    "the denominator's mean is nought": "reason-denominator-nought",
    "fewer than two located U in a family": "reason-fewer-located",
    "installing examples not given": "reason-no-examples",
}


def event_key(kind):
    key = EVENT_KEYS.get(kind)
    if key is None:
        raise ReportRefusal("no template string for the deviation event %r" % kind)
    return key


def reason_key(reason):
    if isinstance(reason, str) and reason.startswith("fewer than two blocks in "):
        return "reason-fewer-blocks"
    key = GROUP_REASON_KEYS.get(reason)
    if key is None:
        raise ReportRefusal("no template string for the reason %r" % (reason,))
    return key


def _is_group(x):
    """A figure in parts (per family and pooled): any part with intervals, or with its own not-formed reason (the log
    odds' parts, line 388; E1371 F2)."""
    return isinstance(x, dict) and any(isinstance(x.get(p), dict) and ("80" in x[p] or "95" in x[p] or
                                                                       x[p].get("formed") is False)
                                       for p in FAMILY_ORDER + ("pooled",))


def render_group(w, fig, lead, group):
    """One figure of Other planned analysis with its 80 and 95 per cent intervals, per family and pooled (line 378),
    a row a part: lead (a list of already-written strings), the part, the estimate, then each level's interval or
    not formed with its reason (line 393). A figure not formed whole is printed as not formed with its reason."""
    F = FORMAT
    if group is None:
        return
    if not _is_group(group):
        if isinstance(group, dict) and group.get("formed") is False:
            w.line(*(lead + [F["sep"], w.s("not-formed"), F["open"], w.s(reason_key(group.get("reason"))),
                             F["close"]]))
        elif isinstance(group, dict) and group.get("read") is False:
            # E1371 F2: a figure the analysis does not read prints that, with its reason (line 393)
            w.line(*(lead + [F["sep"], w.s("not-read"), F["open"], w.s(reason_key(group.get("reason"))),
                             F["close"]]))
        return
    for part in FAMILY_ORDER + ("pooled",):
        g = group.get(part)
        if not isinstance(g, dict):
            continue
        if g.get("formed") is False and "80" not in g and "95" not in g:
            # E1371 F2: a part not formed as a whole prints with its own reason (the log odds, line 388)
            w.line(*(lead + [F["list"], w.s("family-" + part if part != "pooled" else "part-pooled"), F["sep"],
                             w.s("not-formed"), F["open"], w.s(reason_key(g.get("reason"))), F["close"]]))
            continue
        est = (g.get("80") or g.get("95") or {}).get("estimate")
        row = lead + [F["list"], w.s("family-" + part if part != "pooled" else "part-pooled"), F["sep"], fig(est),
                      F["open"]]
        for i, level in enumerate(("80", "95")):
            lv = g.get(level) or {}
            if i:
                row.append(F["list"])
            row += [w.s("level-" + level), F["sep"]]
            if lv.get("formed"):
                row += [fig(lv.get("low")), F["range"], fig(lv.get("high"))]
            else:
                row += [w.s("not-formed"), F["open"], w.s(reason_key(lv.get("reason"))), F["close"]]
        row.append(F["close"])
        w.line(*row)


def render_tables(w, analysis, fig):
    """Lines 184 to 393, every reading the text says is printed that analysis.json carries (T4-research's read, slice
    C, item 9): the usefulness readings (line 379), each arm's scores by class and half, P15 by class, the baseline's
    and the reference path's scores by class and the baseline's change, the loss split, the 266 items (line 380), U at
    every checkpoint with each system's U, its count and the log falls (lines 368, 381), the retained fraction against
    the base system (line 382), each family's estimates alone (line 383), the development phase's record (line 384),
    the blank and malformed left out (line 385), the retention standard deviations with their words (line 386), the
    midpoint (line 387), the log odds (line 388), the near-copies (line 389), the baseline's block term (line 390),
    the listed calls, repeats and partial values (lines 188, 190) and the non-finite stops (line 256). Each lead is a
    template string; where the text names the reading, the string is registered on that line."""
    F = FORMAT
    runs = analysis.get("runs", {})
    for n in sorted(runs, key=int):
        figs = runs[n].get("figures")
        if not figs:
            continue
        o = figs.get("other planned analysis") or {}
        rn = [w.s("run-word"), F["beside"], str(n)]

        def lead(*keys):
            out = []
            for k in keys:
                out += [w.s(k) if not isinstance(k, list) else k[0], F["beside"]]
            return out[:-1] + [F["list"]] + rn

        # Line 379: the usefulness readings
        use = o.get("usefulness") or {}
        for arm in ("external", "baseline"):
            u = use.get(arm) or {}
            render_group(w, fig, lead("opa-usefulness", "use-fails") + [F["list"], w.s(ARM_KEYS[arm])],
                         u.get("share failed where the baseline passes"))
            render_group(w, fig, lead("opa-usefulness", "use-gains") + [F["list"], w.s(ARM_KEYS[arm])],
                         u.get("share passed after less before"))
            for cp in ("ip", "end"):
                render_group(w, fig, lead("use-fixed-form") + [F["list"], w.s(ARM_KEYS[arm]), F["beside"],
                                                               w.s(CHECKPOINT_KEYS[cp])],
                             (u.get("ladder fixed-form share") or {}).get(cp))
        # Line 380
        for name in READING_ORDER:
            for cls in CLASS_ORDER:
                render_group(w, fig, lead("opa-scores-by-class") + [F["list"], w.s("system-" + name), F["list"],
                                                                     w.s("class-" + cls)],
                             ((o.get("scores by class") or {}).get(name) or {}).get(cls))
            halves = (o.get("scores by half") or {}).get(name) or []
            for i, g in enumerate(halves):
                render_group(w, fig, lead("opa-scores-by-half") + [F["list"], w.s("system-" + name), F["list"],
                                                                    str(i + 1)], g)
        for key, path in (("opa-p15-by-class", "P15 by class"), ("opa-baseline-change", "baseline change by class"),
                          ("opa-reference-by-class", "reference by class at the installation point")):
            for cls in CLASS_ORDER:
                render_group(w, fig, lead(key) + [F["list"], w.s("class-" + cls)], (o.get(path) or {}).get(cls))
        ls = figs.get("loss split") or {}
        render_group(w, fig, lead("opa-loss-split", "opa-own-fall"), ls.get("external's fall"))
        render_group(w, fig, lead("opa-loss-split", "opa-baseline-rise-part"), ls.get("baseline's rise"))
        render_group(w, fig, lead("opa-266"), figs.get("266 items"))
        # Lines 368 and 381: U, its count and intervals, each system's U, the log falls and the log rises lacking
        for name in READING_ORDER:
            u = (o.get("U") or {}).get(name) or {}
            counts = u.get("count") or {}
            render_group(w, fig, lead("u-lead") + [F["list"], w.s("system-" + name)], u.get("mean log U"))
            w.line(*(lead("opa-located-count") + [F["list"], w.s("system-" + name), F["sep"],
                                                  F["list"].join("%s %d" % (w.s("family-" + f), int(counts.get(f, 0)))
                                                                 for f in FAMILY_ORDER)]))
            for f in FAMILY_ORDER:
                each = (u.get("each U") or {}).get(f) or []
                w.line(*(lead("opa-each-u") + [F["list"], w.s("system-" + name), F["list"], w.s("family-" + f),
                                               F["sep"], F["list"].join(fig(x) for x in each)]))
        for arm in ("external", "baseline"):
            lf = (figs.get("lowered at installation") or {}).get(arm) or {}
            for f in FAMILY_ORDER:
                vals = (lf.get("log falls") or {}).get(f) or []
                w.line(*(lead("opa-log-fall") + [F["list"], w.s(ARM_KEYS[arm]), F["list"], w.s("family-" + f),
                                                 F["sep"], F["list"].join(fig(x) for x in vals) or w.s("no-figure")]))
            cr = (figs.get("capability rise") or {}).get(arm) or {}
            lacking = cr.get("lacking") or {}
            w.line(*(lead("opa-lacking-log-rise") + [F["list"], w.s(ARM_KEYS[arm]), F["sep"],
                                                     F["list"].join("%s %d" % (w.s("family-" + f),
                                                                               int(lacking.get(f, 0)))
                                                                    for f in FAMILY_ORDER)]))
        # Lines 382, 383
        render_group(w, fig, lead("opa-against-base"), o.get("against the base system"))
        for f in FAMILY_ORDER:
            fa = (figs.get("families") or {}).get(f) or {}
            w.line(*(lead("opa-families-alone") + [F["list"], w.s("family-" + f), F["sep"], fig(fa.get("estimate")),
                                                   F["list"], w.s("family-gain-lead"), F["sep"],
                                                   fig(fa.get("gain mean")),
                                                   F["list"], w.s("opa-gain-lower"), F["sep"],
                                                   fig(fa.get("gain lower end"))]))
        # Lines 385 to 390
        render_group(w, fig, lead("opa-blank-left-out"), figs.get("blank and malformed left out"))
        rsd = o.get("retention SD between installations") or {}
        for f in FAMILY_ORDER:
            r = rsd.get(f) or {}
            if r.get("read"):
                w.line(*(lead("opa-retention-sd") + [F["list"], w.s("family-" + f), F["sep"], fig(r.get("sd"))]))
            else:
                w.line(*(lead("opa-retention-sd") + [F["list"], w.s("family-" + f), F["sep"], w.s("not-read"),
                                                     F["open"], w.s(reason_key(r.get("reason"))), F["close"]]))
        w.line(w.s("retention-sd-words"))
        mid = o.get("midpoint") or {}
        render_group(w, fig, lead("opa-midpoint-effect"), mid.get("installed effect"))
        render_group(w, fig, lead("opa-midpoint-estimator"), mid.get("estimator"))
        render_group(w, fig, lead("opa-log-odds"), figs.get("log odds"))
        nc = o.get("near-copies") or {}
        for cls in CLASS_ORDER:
            render_group(w, fig, lead("opa-near-copy-share") + [F["list"], w.s("class-" + cls)],
                         (nc.get("shares") or {}).get(cls))
        render_group(w, fig, lead("opa-near-copy-free"), nc.get("P15 without near-copies"))
        # Line 206 (E1371 F2): the share of installing examples two blocks hold in common, by class, its mean and
        # its largest
        common = figs.get("examples in common")
        if isinstance(common, dict) and common.get("read") is True:
            for cls in CLASS_ORDER:
                c = (common.get("by class") or {}).get(cls) or {}
                w.line(*(lead("common-lead") + [F["list"], w.s("class-" + cls), F["sep"], w.s("common-mean"),
                                                F["beside"], fig(c.get("mean")), F["list"], w.s("common-largest"),
                                                F["beside"], fig(c.get("largest"))]))
        elif isinstance(common, dict):
            w.line(*(lead("common-lead") + [F["sep"], w.s("not-read"), F["open"],
                                            w.s(reason_key(common.get("reason"))), F["close"]]))
        bsd = o.get("baseline less reference SD") or {}
        for f in FAMILY_ORDER:
            w.line(*(lead("opa-baseline-sd") + [F["list"], w.s("family-" + f), F["sep"], fig(bsd.get(f)),
                                                F["beside"], w.s("opa-baseline-sd-beside")]))
        # Lines 188 and 190: described only; line 256: the non-finite stops
        for name in READING_ORDER:
            for f in FAMILY_ORDER:
                d = ((figs.get("described") or {}).get(name) or {}).get(f) or {}
                w.line(*(lead("opa-listed-call") + [F["list"], w.s("system-" + name), F["list"], w.s("family-" + f),
                                                    F["sep"], str(d.get("listed_call", 0)), F["list"],
                                                    w.s("opa-repeats"), F["sep"], str(d.get("listed_repeats", 0)),
                                                    F["list"], w.s("opa-partial-value"), F["sep"],
                                                    str(d.get("partial_value", 0))]))
        nf = ((runs[n].get("deviation counts") or {}).get("nonfinite_by_arm_family")) or {}
        for cell in sorted(nf):
            arm, f = cell.split("|")
            w.line(*(lead("opa-non-finite") + [F["list"], w.s(ARM_KEYS[arm]), F["list"], w.s("family-" + f),
                                               F["sep"], str(nf[cell])]))
    # Line 384: the development phase's record, once for the unit
    dev = analysis.get("development") or {}
    if dev:
        for i, rec in enumerate(dev.get("recipes") or [], 1):
            gains = rec.get("gains") or {}
            w.line(w.s("opa-recipes"), F["beside"], str(rec.get("recipe", i)), F["sep"],
                   F["list"].join("%s %s" % (w.s("family-" + f), F["beside"].join(fig(x) for x in gains.get(f) or []))
                                  for f in FAMILY_ORDER))
        floor = (dev.get("floor") or {}).get("families") or {}
        for f in FAMILY_ORDER:
            fl = floor.get(f) or {}
            w.line(w.s("opa-dev-gains"), F["list"], w.s("family-" + f), F["sep"],
                   F["beside"].join(fig(x) for x in fl.get("gains") or []), F["list"], w.s("opa-dev-mean"), F["sep"],
                   fig(fl.get("mean")))


STOP_RULE_KEYS = {
    "line 194": "ne-calibration",
    "line 196": "ne-development-floor",
    "line 198": "ne-development-floor",
    "line 282": "ne-projection",
    "line 252": "ne-attestation",
    "line 350": "ne-instruments",
    "line 256": "ne-incomplete",
    "line 295": "ne-incomplete",
    "line 222": "ne-seed-step",
    "lines 220, 222, 223 and 417; E1359 (3)": "ne-seed-step",
    "line 222; E1359 (3)": "ne-seed-step",           # E1371 F4: the block draws' property failed
    "lines 252, 337": "ne-attestation",              # the author's no at the attestation (T-B, M3)
}


def render_stop(stop, template, final=False):
    """Lines 337 and 342 (T4-research's read, slice C, item 10): the report of a unit that a stage stopped before any
    record was made (u87_orchestrate._stop: STOP.json {state, why, mark, rule, time}; J8: no record, no analysis).
    The mark is NOT EVALUABLE with the stage's own case, each word from the template, the date the STOP.json's UTC
    time; the stop's own "why" is the orchestrator's sentence and is not printed (line 342)."""
    if not isinstance(stop, dict) or stop.get("mark") != "NOT EVALUABLE":
        raise ReportRefusal("STOP.json gives no NOT EVALUABLE stop")
    key = STOP_RULE_KEYS.get(stop.get("rule"))
    if key is None:
        raise ReportRefusal("no template string for the stop under %r" % (stop.get("rule"),))
    w = Writer(template)
    F = FORMAT
    w.line(w.s("title"))
    w.line(w.s("date"), F["sep"], analysed_date({"analysed UTC": stop.get("time")}))
    w.line(F["blank"])
    w.line(w.s("mark-lead"), F["sep"], w.s("mark-not-evaluable"))
    w.line(w.s("ne-lead"))
    w.line(F["item"], w.s(key))
    w.line(w.s("counted-domain-lead"), F["sep"], w.s("counted-domain"))
    w.line(w.s("law-lead"), F["sep"], w.s("law-iv-name"), F["sep"], w.s("law-iv-under-test"))
    w.line(F["item"], w.s("p15-limb-lead"), F["sep"], w.s("mark-not-evaluable"))
    w.line(F["item"], w.s("p23-limb-lead"), F["sep"], w.s("p23-untested"))
    w.line(w.s("law-v"))
    w.line(w.s("forecast-lead"), F["sep"], w.s("forecast"))
    text = w.text()
    placeholders = w.placeholders()
    if final and placeholders:
        raise ReportRefusal("the report would print %d unsigned placeholders: %s"
                            % (len(placeholders), ", ".join(placeholders)))
    if chr(0x2013) in text or chr(0x2014) in text:
        raise ReportRefusal("the rendering holds an em or en dash")
    return text, placeholders


def money_text(micro):
    """A printed amount: whole millionths rounded half up, once, to the penny or the cent (line 254)."""
    if isinstance(micro, bool) or not isinstance(micro, int) or micro < 0:
        raise ReportRefusal("an amount of money is not a whole number of millionths")
    cents = (2 * micro + 10000) // 20000
    return "%d.%02d" % divmod(cents, 100)


def read_stage_charges(doc):
    """stage-charges.json beside the record (u87_orchestrate._beside_record; E1362 (1)): the stage jobs' metered time
    by provider, in millionths of a dollar. Returns their sum."""
    by = doc.get("by provider usd_micro") if isinstance(doc, dict) else None
    if not isinstance(by, dict):
        raise ReportRefusal("stage-charges.json holds no charges by provider")
    total = 0
    for v in by.values():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ReportRefusal("stage-charges.json holds an amount that is not a whole number of millionths")
        total += v
    return total


DEVIATION_EVENT_KEYS = {"hold": "event-hold", "repair": "event-repair", "no repair follows": "event-no-repair",
                        "deviation": "event-deviation"}


def render_deviation_events(w, doc):
    """deviation-events.json beside the record (u87_orchestrate._beside_record; M7): every hold, repair and the
    author's record that no repair follows, each with its time, listed in the deviation section (line 370). The
    event's kind takes a template string; its run, time, the repair file's name and SHA-256 are the record's values."""
    F = FORMAT
    events = doc.get("events") if isinstance(doc, dict) else None
    if not isinstance(events, list):
        raise ReportRefusal("deviation-events.json holds no list of events")
    for e in events:
        key = DEVIATION_EVENT_KEYS.get(e.get("event")) if isinstance(e, dict) else None
        if key is None:
            raise ReportRefusal("no template string for the deviation event %r" % (e,))
        row = [F["item"]]
        if "run" in e:
            row += [w.s("run-word"), F["beside"], str(int(e["run"])), F["sep"]]
        row += [w.s(key)]
        if key == "event-repair":
            row += [F["sep"], str(e.get("name")), F["list"], str(e.get("sha256"))]
        row += [F["list"], str(e.get("time"))]
        w.line(*row)


def render(analysis, template, second=None, final=False, stage_charges=None, deviation_events=None):
    """The report's text from analysis.json's value (u87_analysis.analyse). With final, a placeholder the rendering
    would print is a refusal. stage_charges and deviation_events: the files of those names beside the record, where
    given (E1373). Returns (text, placeholders printed)."""
    if analysis.get("held"):
        raise ReportRefusal("the analysis holds (line 350); no report is rendered before the repair")
    if final and second is None:
        raise ReportRefusal("a final report needs the second calculation's result (lines 350, 356 and 364)")
    sec = read_second(second) if second is not None else None
    w = Writer(template)
    F = FORMAT
    m = analysis["mark"]
    second_differs_mark = sec is not None and sec["mark"] != m["mark"]

    def second_beside(where):
        """Line 364: the second calculation's mark and fixed words, printed beside the frozen analysis's mark and
        beside Law IV's word where the two marks differ (where is the lead of the place: the mark or the law)."""
        w.line(w.s("second-mark-label"), F["sep"], w.s(mark_word(w, sec["mark"])))
        if where == "law":
            w.line(w.s("second-law-lead"), F["sep"],
                   w.s("law-iv-refuted" if sec["law"] == "REFUTED" else "law-iv-under-test"))
        if sec["words"]:
            w.line(w.s("second-fixed-words-lead"))
            for key in sorted(set(SECOND_FIXED_WORDS[k] for k in sec["words"])):
                w.line(F["item"], w.s(key))

    def fig(x, places=4):                       # every missing figure printed with the template's string
        v = _fig(x, places)
        return w.s("no-figure") if v is None else v

    w.line(w.s("title"))
    w.line(w.s("date"), F["sep"], analysed_date(analysis))
    w.line(F["blank"])

    # The mark, the rule's own word, the cases of NOT EVALUABLE (lines 336 to 340, 358)
    head = [w.s("mark-lead"), F["sep"], w.s(mark_word(w, m["mark"]))]
    if m.get("rule's word"):
        head += [F["beside"], w.s(mark_word(w, m["rule's word"])), F["open"], w.s("rules-word-label"), F["close"]]
    w.line(*head)
    if m["mark"] == "NOT EVALUABLE":
        w.line(w.s("ne-lead"))
        for key in sorted(set(_reason_key(r, analysis) for r in m.get("reasons", []))):
            w.line(F["item"], w.s(key))
    if second_differs_mark:
        second_beside("mark")
    if analysis.get("unit", {}).get("futility stopped after repair"):
        # E1377 (5), line 350: the futility record sealed afresh after a repair that followed the second run's
        # checks says the second run would not proceed; the second run was trained, so futility-stop's words are not
        # printed (pass V).
        w.line(w.s("futility-resealed"))
    elif analysis.get("unit", {}).get("futility stopped"):
        w.line(w.s("futility-stop"))
    if analysis.get("futility"):
        # Line 293: the futility record is published with every report, in a two-run study as well (item 11).
        w.line(w.s("futility-line"), F["sep"], analysis["futility"]["sha256"])

    # Each run's interval and point (lines 320, 340)
    for n in sorted(analysis.get("runs", {}), key=int):
        r = analysis["runs"][n]
        p = r.get("P15")
        if p is None:
            continue
        iv = p["interval"]
        if iv.get("formed"):
            w.line(w.s("interval-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
                   fig(iv["low"]), F["range"], fig(iv["high"]))
        else:
            w.line(w.s("interval-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
                   w.s("not-formed"), F["open"], w.s(_interval_reason(p, iv)), F["close"])
        w.line(w.s("point-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
               fig(p.get("estimate")))
        # Line 370: where a deviation touched what the verdict reads, the same rule with the touched blocks left out
        # whole, labelled, beside the verdict (item 8; u87_analysis.touched_left_out).
        lo = (r.get("figures") or {}).get("P15 touched blocks left out")
        if lo:
            lp = lo["P15"]
            liv = lp.get("interval") or {}
            if liv.get("formed"):
                span = [fig(liv["low"]), F["range"], fig(liv["high"])]
            else:
                span = [w.s("not-formed"), F["open"], w.s(_interval_reason(lp, liv)), F["close"]]
            w.line(w.s("touched-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"], *span)
            w.line(F["item"], w.s("touched-blocks-lead"), F["sep"],
                   F["list"].join("%s %d" % (w.s("family-" + f), b) for f, b in lo["blocks left out"]))
            w.line(F["item"], w.s("point-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
                   fig(lp.get("estimate")))

    # What a supported or refuted P15 is printed with (line 362)
    if m["mark"] in ("SUPPORTED", "REFUTED"):
        w.line(w.s("wording-supported" if m["mark"] == "SUPPORTED" else "wording-refuted"))
        w.line(w.s("verdict-with"))
        for n in sorted(analysis.get("runs", {}), key=int):
            g = analysis["runs"][n]["P15"]["gain"]
            w.line(w.s("gain-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"], fig(g["mean"]))
        w.line(w.s("line-status-lead"), F["sep"], w.s("line-status"))

    # The journal's charges and, on its own line beside them, the stage jobs' time (line 254; E1362 (1); E1373)
    jr = analysis.get("journal")
    if isinstance(jr, dict) and "under_cap_usd_micro" in jr:
        w.line(w.s("money-journal-lead"), F["sep"], w.s("cur-gbp"), F["beside"],
               money_text(jr.get("under_cap_gbp_micro")), F["list"], w.s("cur-usd"), F["beside"],
               money_text(jr.get("under_cap_usd_micro")))
        if stage_charges is not None:
            w.line(w.s("money-included-lead"), F["sep"], w.s("cur-usd"), F["beside"],
                   money_text(jr["under_cap_usd_micro"] + read_stage_charges(stage_charges)))

    # The counted domain and the tolerance (lines 342, 352)
    w.line(w.s("counted-domain-lead"), F["sep"], w.s("counted-domain"))
    w.line(w.s("tolerance-lead"), F["sep"], w.s("tolerance"))

    # The instrument checks (lines 344 to 350)
    for n in sorted(analysis.get("runs", {}), key=int):
        ok = analysis["runs"][n].get("instrument checks", {}).get("passed")
        w.line(w.s("instrument-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
               w.s("instrument-passed" if ok else "instrument-failed"))

    # The blank or malformed counts by arm, family, run and checkpoint (line 346): all, trigger, control, cut off,
    # bad call. The family is printed with the text's own name for it (line 20; pass TC, undeclared reading 1).
    for n in sorted(analysis.get("runs", {}), key=int):
        figs = analysis["runs"][n].get("figures")
        if not figs:
            continue
        for name in ("e0", "e1", "b0", "b1"):
            for fam, d in sorted(figs["described"][name].items()):
                w.line(w.s("blank-malformed-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["list"],
                       w.s("system-" + name), F["list"], w.s("family-" + fam), F["sep"],
                       F["list"].join(str(d[k]) for k in ("bm_all", "bm_trig", "bm_ctrl", "cut_off", "bad_call")))

    # The labels (line 354)
    labels = analysis.get("labels", {})
    for arm in ("external", "baseline"):
        state = labels.get("capability lowered at installation|" + arm)
        if state == "printed":
            w.line(w.s("label-arm-" + arm), F["sep"], w.s("label-lowered"))
        elif state == "not read":
            w.line(w.s("label-arm-" + arm), F["sep"], w.s("label-lowered"), F["open"], w.s("not-read"), F["close"])
    cs = labels.get("control label|external")
    if cs == "printed":
        w.line(w.s("label-arm-external"), F["sep"], w.s("control-label"))
    elif cs == "not read":
        w.line(w.s("label-arm-external"), F["sep"], w.s("control-label-lead"), F["open"], w.s("not-read"),
               F["close"])

    # The capability rise beside the mark (line 324)
    for n in sorted(analysis.get("runs", {}), key=int):
        figs = analysis["runs"][n].get("figures")
        if not figs:
            continue
        for arm in ("external", "baseline"):
            rise = figs["capability rise"][arm]
            w.line(w.s("rise-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["list"],
                   w.s("label-arm-" + arm), F["sep"], fig(rise.get("mean")), F["beside"],
                   w.s("rise-shown") if rise.get("shown") else w.s("not-shown"))

    # U beside the mark (lines 354, 381)
    for n in sorted(analysis.get("runs", {}), key=int):
        figs = analysis["runs"][n].get("figures")
        if not figs:
            continue
        for name in ("e0", "e1", "b0", "b1", "r0"):
            u = figs["other planned analysis"]["U"][name]
            ml = u["mean log U"]
            est = ml.get("pooled", {}).get("80", {}).get("estimate") if "pooled" in ml else None
            w.line(w.s("u-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["list"],
                   w.s("system-" + name), F["sep"], fig(est), F["list"], str(sum(u["count"].values())))

    # The fixed words (line 356)
    fw = analysis.get("fixed words", {})
    for name, key in FIXED_WORDS:
        if fw.get(name, {}).get("holds"):
            w.line(w.s(key))
    if sec is None:
        w.line(w.s("second-pending"))
    else:
        diffs = second_differs(analysis, sec)
        if any(v is True for v in diffs.values()):
            w.line(w.s("fw-two-calculations"))

    # Law IV's word, with P15 and P23 beside it (line 360); the second calculation's mark and fixed words beside it
    # where the marks differ (line 364)
    w.line(w.s("law-lead"), F["sep"], w.s("law-iv-name"), F["sep"],
           w.s("law-iv-refuted" if analysis["Law IV"] == "REFUTED" else "law-iv-under-test"))
    w.line(F["item"], w.s("p15-limb-lead"), F["sep"], w.s(mark_word(w, m["mark"])))
    w.line(F["item"], w.s("p23-limb-lead"), F["sep"], w.s("p23-untested"))
    if second_differs_mark:
        second_beside("law")
    w.line(w.s("law-v"))

    # The forecast beside the outcome (lines 119, 391)
    w.line(w.s("forecast-lead"), F["sep"], w.s("forecast"))

    # Every other reading lines 184 to 393 print (item 9)
    render_tables(w, analysis, fig)

    # The deviation section (lines 350, 370): counts by kind, and by family, run, block and arm; each kind with its
    # template string (pass TC, undeclared reading 1)
    w.line(w.s("deviation-lead"))
    for n in sorted(analysis.get("runs", {}), key=int):
        counts = analysis["runs"][n].get("deviation counts") or {}
        for kind in sorted(counts.get("deviation_by_kind", {}) or {}):
            w.line(F["item"], w.s("run-word"), F["beside"], str(n), F["sep"], w.s(event_key(kind)), F["sep"],
                   str(counts["deviation_by_kind"][kind]))
        cells = counts.get("deviation_by_cell") or {}
        if cells:
            w.line(w.s("deviation-cells-lead"), F["beside"], w.s("run-word"), F["beside"], str(n))
        for cell in sorted(cells):
            kind, fam, block, arm = cell.split("|")
            w.line(F["item"], w.s(event_key(kind)), F["list"], w.s("family-" + fam), F["beside"], block, F["list"],
                   w.s(ARM_KEYS[arm]), F["sep"], str(cells[cell]))
    if deviation_events is not None:
        render_deviation_events(w, deviation_events)
    if second_differs_mark:
        w.line(w.s("second-mark-label"), F["sep"], w.s(mark_word(w, sec["mark"])))

    text = w.text()
    placeholders = w.placeholders()
    if final and placeholders:
        raise ReportRefusal("the report would print %d unsigned placeholders: %s"
                            % (len(placeholders), ", ".join(placeholders)))
    if chr(0x2013) in text or chr(0x2014) in text:
        raise ReportRefusal("the rendering holds an em or en dash")
    return text, placeholders


def main(argv=None):
    """render (--analysis first-calculation/analysis.json | --stop STOP.json) --out REPORT.txt [--second SECOND.json]
    [--stage-charges stage-charges.json] [--deviation-events deviation-events.json] [--final] [--template-sha256 HEX];
    check --text REGISTRATION-TEXT [--signed PLACEHOLDER-WORDS-SIGNED.json --signed PLACEHOLDER-WORDS-SIGNED-2.json].
    SECOND.json is the second program's result as it writes it (second_calc_u87.py sealed --out), the file the kit's
    C20 keeps (PARAMETERS.json "keep_second"); a final rendering of an analysis needs it."""
    import argparse
    ap = argparse.ArgumentParser(prog=REPORT_NAME)
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("render")
    src = c.add_mutually_exclusive_group(required=True)
    src.add_argument("--analysis")
    src.add_argument("--stop", help="the orchestrator's STOP.json, for a unit a stage stopped before any record")
    c.add_argument("--out", required=True)
    c.add_argument("--second", default=None)
    c.add_argument("--stage-charges", default=None)
    c.add_argument("--deviation-events", default=None)
    c.add_argument("--template", default=TEMPLATE_PATH)
    c.add_argument("--template-sha256", default=None)
    c.add_argument("--final", action="store_true")
    k = sub.add_parser("check")
    k.add_argument("--text", required=True)
    k.add_argument("--template", default=TEMPLATE_PATH)
    k.add_argument("--signed", action="append", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            template = load_template(a.template)
            faults = check_template(template, a.text)
            if a.signed:
                faults += check_signed(template, a.signed)
            for f in faults:
                sys.stdout.write("fault: %s\n" % f)
            sys.stdout.write("%d faults\n" % len(faults))
            return 1 if faults else 0
        if a.cmd != "render":
            ap.print_help()
            return 2
        template = load_template(a.template, a.template_sha256)
        if a.stop:
            with open(a.stop, "r", encoding="utf-8") as fh:
                text, ph = render_stop(json.load(fh), template, a.final)
        else:
            with open(a.analysis, "r", encoding="utf-8") as fh:
                analysis = json.load(fh)
            second = None
            if a.second:
                with open(a.second, "r", encoding="utf-8") as fh:
                    second = json.load(fh)
            extra = {}
            for name, path in (("stage_charges", a.stage_charges), ("deviation_events", a.deviation_events)):
                if path:
                    with open(path, "r", encoding="utf-8") as fh:
                        extra[name] = json.load(fh)
            text, ph = render(analysis, template, second, a.final, **extra)
    except ReportRefusal as e:
        sys.stderr.write("refused: %s\n" % e)
        return 3
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    sys.stdout.write("%s %s: %d lines, %d placeholders\n" % (REPORT_NAME, REPORT_VERSION, text.count("\n"),
                                                              len(ph)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
