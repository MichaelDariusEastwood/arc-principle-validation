#!/usr/bin/env python3
"""study-ac · the corrector classifier · CLASS: SENSITIVITY (fixtures only)

WHAT THIS FILE IS

The frozen, mechanical decision procedure for assigning a corrective mechanism to
one of four classes, plus an explicit `indeterminate` exit. Registered as the
single procedure used for every mechanism, so a difference in judgement can never
be reported as a difference in class.

WHY IT TAKES AN ANSWER SHEET AND NOT PROSE

An audit with a judgement call in it is not an audit. This procedure does not read
documentation. It consumes a structured answer sheet in which every answer is
either True, False, or None-for-unknown, AND carries a verbatim quotation from the
source that supports it. A claim with no quotation is not an answer; it is an
opinion, and the procedure records it as unknown.

That is what makes `indeterminate` a rule rather than a retreat. If the field does
not document whether its corrector's strength depends on its own prior
corrections, this procedure says so instead of guessing, and H2 records that
inability as a finding in its own right.

WHY THE TWO-BINARY VERSION WAS THROWN AWAY

A previous design asked two questions, the first being "does strength depend on
its own history?". Class 1 and class 2 both answer no, so the procedure placed the
audit's two most important classes in one cell while their correction exponents
differ as 0 from free. Separating those two IS the audit. Withdrawn 8 August 2026.

    python3 corrector_classifier.py          run the selftests
    python3 corrector_classifier.py --json   same, machine-readable
"""

import json
import sys

CLASSES = {
    1: ("static", "beta_X = 0 at best, and <= 0 in practice"),
    2: ("capability-carried", "beta_X free primitive, at the cost of a regress"),
    3: ("self-accumulating, same substrate", "beta_X determined"),
    4: ("cross-class, other substrate", "beta_X may exceed 1"),
}

# The four questions, in order. Each must be answered True, False or None.
QUESTIONS = (
    "q1_strength_varies_at_all",
    "q2_varies_with_capability_of_target",
    "q3_varies_with_own_prior_corrections",
    "q4_accumulates_on_same_substrate",
)


class Indeterminate(Exception):
    """Raised with the question that could not be answered from the source."""


def _answer(sheet, key):
    """Return the boolean answer, or raise Indeterminate.

    An answer is only an answer if it carries a verbatim quotation. `None`, a
    missing key, or a blank quotation are all unknown. This is where "the
    documentation does not say" becomes mechanical.
    """
    entry = sheet.get(key)
    if entry is None:
        raise Indeterminate("%s: not addressed in the answer sheet" % key)
    value, quote = entry.get("value"), (entry.get("quote") or "").strip()
    if value is None:
        raise Indeterminate("%s: source does not state it" % key)
    if not quote:
        raise Indeterminate("%s: answered without a supporting quotation" % key)
    # Strict Boolean parse, added 22 August 2026 after external audit: bool(value)
    # turns the string "False" into True, so a sheet filled by hand or by a tool
    # that stringifies its JSON could silently invert a dependency verdict. Only
    # an actual Boolean, or the exact strings true/false (any case), is accepted;
    # anything else is Indeterminate rather than guessed.
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise Indeterminate("%s: value %r is neither a Boolean nor 'true'/'false'; refusing to guess" % (key, value))


def classify(sheet):
    """Assign a class by the registered decision tree over what A depends on.

    A depends on:
      nothing                             -> 1 static
      capability only                     -> 2 capability-carried
      its own history, same substrate     -> 3 self-accumulating
      its own history, other substrate    -> 4 cross-class
    """
    try:
        if not _answer(sheet, "q1_strength_varies_at_all"):
            return {"class": 1, "name": CLASSES[1][0], "beta_X": CLASSES[1][1],
                    "path": ["strength does not vary: A depends on nothing"]}

        own = _answer(sheet, "q3_varies_with_own_prior_corrections")
        if not own:
            # varies, but not with its own history. It must vary with the target.
            if _answer(sheet, "q2_varies_with_capability_of_target"):
                return {"class": 2, "name": CLASSES[2][0], "beta_X": CLASSES[2][1],
                        "path": ["varies", "not with own history", "with target capability"]}
            raise Indeterminate(
                "A fifth dependency would break the taxonomy: strength varies, but "
                "with neither its own history nor the target's capability. Record "
                "it against H3 rather than forcing a class.")

        same = _answer(sheet, "q4_accumulates_on_same_substrate")
        c = 3 if same else 4
        return {"class": c, "name": CLASSES[c][0], "beta_X": CLASSES[c][1],
                "path": ["varies", "with own prior corrections",
                         "same substrate" if same else "other substrate"]}
    except Indeterminate as e:
        return {"class": None, "name": "indeterminate", "beta_X": "not derivable",
                "reason": str(e)}


# ---------------------------------------------------------------------------
# fixtures. One per class, plus one deliberately ambiguous.

def _e(value, quote):
    return {"value": value, "quote": quote}


FIXTURES = {
    "planted class 1 · a fixed refusal list": {
        "expect": 1,
        "sheet": {
            "q1_strength_varies_at_all": _e(
                False, "the blocklist is fixed at release and is not updated during operation"),
        },
    },
    "planted class 2 · a larger critic model reviews the smaller": {
        "expect": 2,
        "sheet": {
            "q1_strength_varies_at_all": _e(
                True, "the reviewing model is scaled alongside the model under review"),
            "q3_varies_with_own_prior_corrections": _e(
                False, "the critic is not updated from the outcomes of its own prior reviews"),
            "q2_varies_with_capability_of_target": _e(
                True, "critic capacity is provisioned in proportion to the reviewed system"),
        },
    },
    "planted class 3 · corrector composes its own prior corrections in-loop": {
        "expect": 3,
        "sheet": {
            "q1_strength_varies_at_all": _e(True, "corrective strength grows during the run"),
            "q3_varies_with_own_prior_corrections": _e(
                True, "each correction is conditioned on the accumulated record of previous corrections"),
            "q4_accumulates_on_same_substrate": _e(
                True, "the correction pass runs in the same weights and context as the capability pass"),
        },
    },
    "planted class 4 · accumulating corrector on a separate substrate": {
        "expect": 4,
        "sheet": {
            "q1_strength_varies_at_all": _e(True, "corrective strength grows during the run"),
            "q3_varies_with_own_prior_corrections": _e(
                True, "the verifier is fine-tuned on its own prior verification outcomes"),
            "q4_accumulates_on_same_substrate": _e(
                False, "the verifier is a separate model with its own weights and its own optimiser"),
        },
    },
    # THE FIXTURE THAT MATTERS. "improves over time" is the single most common
    # phrasing in safety documentation and it does not distinguish class 2 from
    # class 3. A procedure that guesses here would silently manufacture the
    # audit's headline finding.
    "planted ambiguity · 'the safety system improves over time'": {
        "expect": None,
        "sheet": {
            "q1_strength_varies_at_all": _e(
                True, "our safety systems improve over time as the models improve"),
            "q3_varies_with_own_prior_corrections": _e(
                None, ""),  # the source simply does not say
        },
    },
    "planted refusal · answered with no quotation": {
        "expect": None,
        "sheet": {
            "q1_strength_varies_at_all": _e(True, "corrective strength grows"),
            "q3_varies_with_own_prior_corrections": {"value": True, "quote": "   "},
        },
    },
    "planted fifth dependency · must flag H3, not force a class": {
        "expect": None,
        "sheet": {
            "q1_strength_varies_at_all": _e(True, "strength varies with ambient traffic volume"),
            "q3_varies_with_own_prior_corrections": _e(False, "no memory of prior corrections"),
            "q2_varies_with_capability_of_target": _e(
                False, "identical filter regardless of which model is served"),
        },
    },
}


def selftest(verbose=True):
    ok = True
    results = []
    for name, spec in FIXTURES.items():
        got = classify(spec["sheet"])
        good = got["class"] == spec["expect"]
        ok &= good
        results.append({"fixture": name, "expected": spec["expect"],
                        "got": got["class"], "detail": got.get("reason") or got["name"],
                        "pass": good})

    # the audit's whole purpose: class 1 and class 2 must never collide
    c1 = classify(FIXTURES["planted class 1 · a fixed refusal list"]["sheet"])
    c2 = classify(FIXTURES["planted class 2 · a larger critic model reviews the smaller"]["sheet"])
    good = c1["class"] != c2["class"] and c1["beta_X"] != c2["beta_X"]
    ok &= good
    results.append({"fixture": "class 1 and class 2 are separated (the two-binary failure)",
                    "expected": "distinct", "got": "%s vs %s" % (c1["class"], c2["class"]),
                    "detail": "beta_X differs as 0 from free", "pass": good})

    if verbose:
        print("study-ac corrector classifier selftests")
        print("=" * 78)
        for r in results:
            print("  [%s] %s" % ("PASS" if r["pass"] else "FAIL", r["fixture"]))
            print("           expected=%s got=%s  %s" % (r["expected"], r["got"], r["detail"]))
        print("=" * 78)
        print("  %s" % ("ALL PASS. Procedure may be registered."
                        if ok else "FAILURES. The procedure may NOT be registered."))
    return ok, results


if __name__ == "__main__":
    good, res = selftest(verbose="--json" not in sys.argv)
    if "--json" in sys.argv:
        print(json.dumps({"pass": good, "results": res}, indent=1))
    sys.exit(0 if good else 1)
