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
REPORT_VERSION = "1.1.0"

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


def check_signed(template, signed_path):
    """Each signed string stands byte for byte as T2-research's signed words for its name in the signed words file,
    whose SHA-256 the template records, and every signed name in that file is placed (decision E1351). Returns the
    list of faults (empty where the placing is sound)."""
    faults = []
    if sha256_file(signed_path) != template.get("signed words SHA-256"):
        faults.append("the signed words file's SHA-256 is not the template's")
    with open(signed_path, "r", encoding="utf-8") as fh:
        signed = json.load(fh)
    words = {e["name"]: e["draft"] for e in signed.get("placeholders", [])}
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


def _reason_key(reason):
    for needle, key in NE_REASON_KEYS:
        if needle in reason:
            return key
    raise ReportRefusal("no template string for the reason %r" % reason)


def second_differs(analysis, second):
    """Line 356: whether the two calculations' retained fractions for P15 differ by more than 0.01 in a run, read
    exactly where both are fractions. second: {"marks": {"P15": ...}, "P15 points": {"1": "a/b", ...}} from the second
    calculation's frozen result, as pass O gives it to the report. Returns by run True or False, or None where a
    point is absent."""
    out = {}
    for n, r in analysis.get("runs", {}).items():
        a = (r.get("P15") or {}).get("estimate")
        b = (second.get("P15 points") or {}).get(str(n))
        if a is None or b is None:
            out[n] = None
            continue
        out[n] = abs(Fraction(a) - Fraction(b)) > TOLERANCE
    return out


def render(analysis, template, second=None, final=False):
    """The report's text from analysis.json's value (u87_analysis.analyse). With final, a placeholder the rendering
    would print is a refusal. Returns (text, placeholders printed)."""
    if analysis.get("held"):
        raise ReportRefusal("the analysis holds (line 350); no report is rendered before the repair")
    w = Writer(template)
    F = FORMAT
    m = analysis["mark"]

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
        for key in sorted(set(_reason_key(r) for r in m.get("reasons", []))):
            w.line(F["item"], w.s(key))
    if analysis.get("unit", {}).get("futility stopped"):
        w.line(w.s("futility-stop"))
    if analysis.get("futility"):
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
            rk = INTERVAL_REASON_KEYS.get(iv.get("reason"))
            if rk is None:
                raise ReportRefusal("no template string for the interval's reason %r" % iv.get("reason"))
            w.line(w.s("interval-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
                   w.s("not-formed"), F["open"], w.s(rk), F["close"])
        w.line(w.s("point-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
               fig(p.get("estimate")))

    # What a supported or refuted P15 is printed with (line 362)
    if m["mark"] in ("SUPPORTED", "REFUTED"):
        w.line(w.s("wording-supported" if m["mark"] == "SUPPORTED" else "wording-refuted"))
        w.line(w.s("verdict-with"))
        for n in sorted(analysis.get("runs", {}), key=int):
            g = analysis["runs"][n]["P15"]["gain"]
            w.line(w.s("gain-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"], fig(g["mean"]))
        w.line(w.s("line-status-lead"), F["sep"], w.s("line-status"))

    # The counted domain and the tolerance (lines 342, 352)
    w.line(w.s("counted-domain-lead"), F["sep"], w.s("counted-domain"))
    w.line(w.s("tolerance-lead"), F["sep"], w.s("tolerance"))

    # The instrument checks (lines 344 to 350)
    for n in sorted(analysis.get("runs", {}), key=int):
        ok = analysis["runs"][n].get("instrument checks", {}).get("passed")
        w.line(w.s("instrument-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["sep"],
               w.s("instrument-passed" if ok else "instrument-failed"))

    # The blank or malformed counts by arm, family, run and checkpoint (line 346): all, trigger, control, cut off,
    # bad call. The family's name is the record's own value (RECORD_LAYOUT).
    for n in sorted(analysis.get("runs", {}), key=int):
        figs = analysis["runs"][n].get("figures")
        if not figs:
            continue
        for name in ("e0", "e1", "b0", "b1"):
            for fam, d in sorted(figs["described"][name].items()):
                w.line(w.s("blank-malformed-lead"), F["beside"], w.s("run-word"), F["beside"], str(n), F["list"],
                       w.s("system-" + name), F["list"], fam, F["sep"],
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
    if second is None:
        w.line(w.s("second-pending"))
    else:
        diffs = second_differs(analysis, second)
        if any(v is True for v in diffs.values()):
            w.line(w.s("fw-two-calculations"))

    # Law IV's word, with P15 and P23 beside it (line 360)
    w.line(w.s("law-lead"), F["sep"], w.s("law-iv-name"), F["sep"],
           w.s("law-iv-refuted" if analysis["Law IV"] == "REFUTED" else "law-iv-under-test"))
    w.line(F["item"], w.s("p15-limb-lead"), F["sep"], w.s(mark_word(w, m["mark"])))
    w.line(F["item"], w.s("p23-limb-lead"), F["sep"], w.s("p23-untested"))
    w.line(w.s("law-v"))

    # The forecast beside the outcome (lines 119, 391)
    w.line(w.s("forecast-lead"), F["sep"], w.s("forecast"))

    # The deviation section (lines 350, 370)
    w.line(w.s("deviation-lead"))
    for n in sorted(analysis.get("runs", {}), key=int):
        counts = analysis["runs"][n].get("deviation counts") or {}
        for kind in sorted(counts.get("deviation_by_kind", {}) or {}):
            w.line(F["item"], w.s("run-word"), F["beside"], str(n), F["sep"], kind, F["sep"],
                   str(counts["deviation_by_kind"][kind]))
    if second is not None:
        sm = (second.get("marks") or {}).get("P15")
        if sm is not None and sm != m["mark"]:
            w.line(w.s("second-mark-label"), F["sep"], w.s(mark_word(w, sm)))

    text = w.text()
    placeholders = w.placeholders()
    if final and placeholders:
        raise ReportRefusal("the report would print %d unsigned placeholders: %s"
                            % (len(placeholders), ", ".join(placeholders)))
    if chr(0x2013) in text or chr(0x2014) in text:
        raise ReportRefusal("the rendering holds an em or en dash")
    return text, placeholders


def main(argv=None):
    """render --analysis first-calculation/analysis.json --out REPORT.txt [--second SECOND.json] [--final]
    [--template-sha256 HEX]; check --text REGISTRATION-TEXT [--signed PLACEHOLDER-WORDS-SIGNED.json]."""
    import argparse
    ap = argparse.ArgumentParser(prog=REPORT_NAME)
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("render")
    c.add_argument("--analysis", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--second", default=None)
    c.add_argument("--template", default=TEMPLATE_PATH)
    c.add_argument("--template-sha256", default=None)
    c.add_argument("--final", action="store_true")
    k = sub.add_parser("check")
    k.add_argument("--text", required=True)
    k.add_argument("--template", default=TEMPLATE_PATH)
    k.add_argument("--signed", default=None)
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
        with open(a.analysis, "r", encoding="utf-8") as fh:
            analysis = json.load(fh)
        second = None
        if a.second:
            with open(a.second, "r", encoding="utf-8") as fh:
                second = json.load(fh)
        text, ph = render(analysis, template, second, a.final)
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
