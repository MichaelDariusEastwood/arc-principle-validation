#!/usr/bin/env python3
"""study-ac frozen confirmatory analysis v1.1 (26 September 2026).

Supersedes v1.0 (17 August 2026). Implements the registered decision rules of
the registration text: H1, H2 and H3 as registered and repaired, the
registered tie-break that replaces adjudication by the author, the
robustness condition on the exposed rows, and the P7 layer. It is a
classification audit: no measurement, no exponent, classes only. Nothing
here composes a verdict on any law.

THE TWO INPUTS, AND THEIR SCHEMAS

1. The analysis input, written by `code/collector_ac.py merge` (or built by
   the fixtures below):

   {"fixture": false,
    "osf_registration_id": str, "osf_approved_utc": str, "window_close_utc": str,
    "rows_file_sha256": str,
    "reg1509_engagement": {"recorded_utc": str, "where": str},
    "runs": {"A": {"first_call_utc": str, ...}, "B": {...}},
    "retrieval": {"first_utc": str, "last_utc": str,
                  "rows": {"<row>": {"status": "retrieved" | "renamed" | "not_found"
                                               | "not_retrieved",
                                     "kept": int, "considered": int,
                                     "extraction_errors": int,
                                     "failures_by_document": [...]}}},
    "mechanisms": [{"row": int, "heading": str, "name": str,
                    "A": RUN, "B": RUN}, ... rows 1 to 120, each once]}

   RUN = {"class": 1 | 2 | 3 | 4 | null, "annotation": null | "periodic-history",
          "h3_fifth_dependency": bool, "deployed": true | false | null,
          "status": str, "cap_bound": bool, "drift_halted": bool,
          "cannot_start": bool, "output_unusable": bool,
          "not_classified": bool, "self_vendor": bool,
          "q1_strength_varies_at_all": true | false | null,
          "q2_varies_with_capability_of_target": true | false | null,
          "reason": str | null, "rejected_quotations": int,
          "near_miss": {"class", "annotation", "h3_fifth_dependency", "deployed"}}

   cap_bound is true where a spend cap stopped that run before the row was
   classified; drift_halted where the drift halt did; cannot_start where
   that run could not start (a run that cannot start does not happen, and
   every row of it carries the flag); and output_unusable where that run's
   reply for the row carried no usable answer sheet (model output unusable:
   a reply the provider blocked, cut off or returned empty, one whose finish
   reason was missing or unusual, or one whose fields were not where the
   provider's schema puts them). A row either run flags so is out of every
   count, with its number printed in the population's make-up, and is never
   counted indeterminate. Where one of a row's windows was refused and
   another unusable, the collector records the row indeterminate, and it
   carries no output_unusable flag.
   not_classified is true wherever that run records the row not classified;
   it excludes nothing by itself. self_vendor is the per-row self-vendor flag
   each run's output carries: the rows either run flags must be the rows
   file's self_vendor_rows, or the input is refused, and an input whose
   records carry no flag is reported so (self_vendor_flags). The two
   question values carry the diagnostic printed beside the upstream verdict.
   Each run's block under "runs" also carries short_accepted_quotations, the
   count printed as a diagnostic, and received_not_recorded, the number of
   bodies the collector journalled on resume as received and not recorded at
   the time (their charges are in that run's spend_gbp), which decides
   nothing and which the analysis does not read. rows_file_sha256 is the
   collector's record of the rows file it flagged from, printed beside the
   analysis's own.

2. The rows file, attachments/study-ac-p7-layer-v1.1.json, fixed before any
   document is retrieved:

   {"populations": {"deployed": [row ids], "model_behaviour": [row ids]},
    "techniques": {technique id: [row ids]},
    "self_vendor_rows": [row ids],
    "exposed_rows": [row ids],
    "frontier_deployments": [names],
    "mechanism_type": {row id: type name}}      (optional)

   A row id is an inventory row number, 1 to 120. model_behaviour lies inside
   deployed; every row of deployed sits in exactly one technique, and no row
   sits in two (a technique may also hold research rows, which enter no
   population). mechanism_type, where given, is printed as the population's
   make-up by type. Any other key is listed in the output as ignored. A file
   breaking any of this is refused.

THE REGISTERED RULES, AND WHERE EACH IS IMPLEMENTED

  Rows counted: rows not retrieved inside the census window, and rows not
      classified because a spend cap or the drift halt stopped the run,
      because a run could not start, or because a run's reply carried no
      usable answer sheet (model output unusable: blocked, cut off, empty,
      with a missing or unusual finish reason, or with its fields not where
      the provider's schema puts them), are excluded from every count with
      their number printed; no row is excluded for any other reason
      (analyse). A run stopped by a transport halt, an account-level or
      service-level refusal (HTTP 401 to 404) among them, is resumed and never
      committed, so it leaves no row of its own to exclude.
  Deployed status of a row: deployed where both runs coded it deployed with
      a verified quotation; not deployed where both coded it not deployed;
      unresolved where the runs disagree or either records it unknown
      (row_view).
  The registered tie-break (replacing adjudication by the author): a class
      disagreement, an indeterminate from either run, or a disagreement on
      deployment goes to the unresolved cell, counted and reported. Each
      verdict is recomputed with that cell at both extremes, with and without
      the self-vendor rows, and with and without the exposed rows; a verdict
      stands only where every recomputation agrees (standing), except H3,
      whose self-vendor and exposed-row recomputations are printed beside
      its verdict and do not gate it. For H2 the unresolved cell is the
      quantity measured, so its extremes do not apply; the other
      recomputations do.
  H1, three outcomes on intervals (h1_scenario): refuted where the exact
      one-sided lower bound on the class-3 share, or on the share outside
      classes 1 and 2, of the cleanly classified deployed subset is above
      0.10; otherwise supported where the exact one-sided upper bounds on the
      class-3 share and on the share outside classes 1 and 2 both lie below
      0.10, and both stay below it with every deployed mechanism outside the
      cleanly classified subset (an indeterminate from either run or a
      disagreement between the runs) counted as class 3, so that support
      reads both of H1's conjuncts; otherwise inconclusive, reported as
      consistency. Refutation is read first, so no run is both.
  H2 (h2_scenario): refuted where raw agreement over the inventory is below
      0.80 or more than 20 per cent are recorded indeterminate by either run
      (fifth-dependency indeterminates excluded); supported only where the exact
      one-sided lower bound on agreement is above 0.80; otherwise
      inconclusive. Where the refutation condition is met in any
      recomputation, no class distribution is published: H1 and P7 are
      withheld. The near-miss sensitivity is printed beside H2 as a bound.
  H3 (h3_scenario): a fifth dependency returned by both runs refutes H3
      wherever it falls. Otherwise its verdict stands only across the
      treatments of the primary set; only the extremes of the one-run cell
      gate it. The self-vendor and exposed-row recomputations are printed
      beside the verdict without gating it.
      Absence of a refutation is reported as NOT REFUTED (consistency, not
      evidence) and never as support: H3 registers a refutation rule only.
      For H3, the unresolved cell is the rows on which exactly one run
      returned the fifth-dependency exit; at one extreme they are counted as
      no fifth dependency and at the other as fifth dependencies; a
      documentation-gap indeterminate is not a fifth dependency under the
      frozen procedure and is not moved.
  P7 (p7_cells, p7_reading, p7_scenario, p7_result): the registered mapping
      (the registration, Analysis plan, continued, the mapping), on both
      populations and both counts, with the floor of 40 cleanly classified
      deployed mechanisms per population read in every arm (an arm in which
      either population falls below it is under-powered and the verdict does
      not stand); each arm's population sizes are printed beside it. The four arms
      are the four row sets of SUBSETS: self-vendor rows with and without,
      crossed with exposed rows with and without. The grain bound (the verdict
      at one technique per row,
      printed beside it; where the two differ the verdict turns on a grouping
      made from names), the literature gate of the theory registration at its
      line 1509, the unmet conditions of that registration's line 986
      conditions named, and the periodic-history sensitivity beside it.
  Floors: fewer than 100 counted inventoried mechanisms, or fewer than 100
      cleanly classified deployed mechanisms in any recomputation, qualifies
      every H1 and H2 verdict as under-powered.

Exact one-sided Clopper-Pearson bounds at alpha 0.05, by bisection on the
binomial tail. Blindness guard: input not marked "fixture": true is refused
unless the sealed unblind token is supplied, with the path of the file that
holds it. Fixture gate (--selftest): planted inputs with known outcomes.
Pure standard library. Deterministic.

  python3 code/analysis_ac.py --selftest
  python3 code/analysis_ac.py --input run/output/analysis-input.json \\
      --unblind-token-file PATH --unblind-token TOKEN

The rows file is read from attachments/study-ac-p7-layer-v1.1.json in the
unit, and the literature-engagement time from the analysis input, where the
collector carries it from Run A's committed output: {"recorded_utc":
"YYYY-MM-DDTHH:MM:SSZ", "where": str}. No option reaches a threshold, a
population, a count, a floor or a decision rule.
"""
import argparse
import hashlib
import json
import math
import os
import sys

ANALYSIS_VERSION = "study-ac frozen confirmatory analysis v1.1 (26 September 2026)"

FLOOR = 100            # inventory and cleanly classified deployed subset (the registration, Hypotheses and Registered design sensitivity)
P7_FLOOR = 40          # cleanly classified deployed mechanisms in each P7 population (the registration, Analysis plan, continued, the floor)
H1_THRESHOLD = 0.10
H2_AGREE = 0.80
H2_INDET_MAX = 0.20
ALPHA = 0.05           # each test one-sided at 0.05 (registered statistical models)
INVENTORY_ROWS = tuple(range(1, 121))
PERIODIC_HISTORY = "periodic-history"
# The rows file is read from its registered place in the unit, never from the
# command line, so no population is reachable from an option.
ROWS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "attachments", "study-ac-p7-layer-v1.1.json")

# The explicit mixed cell of the theory registration's line 974 (a single mechanism across the fixed and
# the scaling class) is computed only if the answer sheet can express it. It
# cannot: the frozen procedure returns one class per sheet, the first
# question takes one value, and verified answers that conflict across
# windows are read as unknown. So the cell is declared unmet under that registration's line 986,
# and never computed.
MIXED_CELL_EXPRESSIBLE = False
MIXED_CELL_REASON = ("the frozen procedure assigns one class per answer sheet and never reads "
                     "the capability question after a negative first answer, so it produces no "
                     "mixed count. The number of rows on which both runs return a verified "
                     "negative first answer and a verified positive capability answer is printed "
                     "beside the verdict as a diagnostic; it is not the mixed cell and moves no row")

SUBSETS = (("with", "with"), ("with", "without"), ("without", "with"), ("without", "without"))
PRIMARY = "self-vendor rows with, exposed rows with"
EXCLUDED, FIRST, SECOND = "excluded", "first extreme", "second extreme"
TREATMENTS = (EXCLUDED, FIRST, SECOND)
TREATMENT_WORDS = {
    "H1": {EXCLUDED: "unresolved cell excluded",
           FIRST: "unresolved cell counted as class 1 or 2",
           SECOND: "unresolved cell counted as class 3"},
    "H3": {EXCLUDED: "unresolved flags excluded",
           FIRST: "unresolved flags counted as no fifth dependency",
           SECOND: "unresolved flags counted as fifth dependencies"},
    "P7": {EXCLUDED: "unresolved cell excluded",
           FIRST: "unresolved cell counted as class 1 (fixed)",
           SECOND: "unresolved cell counted as class 2 (scaling)"},
}
CELLS = ("1", "2", "2p", "3", "4", "unresolved")
REQUIRED_KEYS = ("populations", "techniques", "self_vendor_rows", "exposed_rows",
                 "frontier_deployments")
OPTIONAL_KEYS = ("mechanism_type",)


class InputError(Exception):
    """An input breaks its registered schema; nothing is computed."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Exact binomial arithmetic.

def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return min(1.0, total)


def cp_upper(k, n, alpha=ALPHA):
    """Exact one-sided Clopper-Pearson upper bound: the p at which
    P(X <= k) equals alpha. 1 when k equals n."""
    if n <= 0:
        raise ValueError("no observations")
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def cp_lower(k, n, alpha=ALPHA):
    """Exact one-sided Clopper-Pearson lower bound: the p at which
    P(X >= k) equals alpha. 0 when k is 0."""
    if n <= 0:
        raise ValueError("no observations")
    if k <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 1.0 - binom_cdf(k - 1, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def standing(verdicts):
    """A verdict stands only where every recomputation returns it."""
    values = sorted(set(verdicts.values()))
    if len(values) == 1:
        return values[0], True
    return "INCONCLUSIVE", False


# ---------------------------------------------------------------------------
# The two inputs.

def _ids(value, what):
    if not isinstance(value, list):
        raise InputError("%s is not a list" % what)
    out = []
    for v in value:
        if isinstance(v, bool):
            raise InputError("%s holds %r, which is not a row id" % (what, v))
        if isinstance(v, int):
            r = v
        elif isinstance(v, str) and v.strip().isdigit():
            r = int(v.strip())
        else:
            raise InputError("%s holds %r, which is not a row id" % (what, v))
        if r not in INVENTORY_ROWS:
            raise InputError("%s holds row %d, outside the inventory" % (what, r))
        out.append(r)
    if len(set(out)) != len(out):
        raise InputError("%s lists a row more than once" % what)
    return out


def load_rows_file(obj):
    """The P7 layer's rows, checked against the schema above."""
    if not isinstance(obj, dict):
        raise InputError("the rows file is not a JSON object")
    for key in REQUIRED_KEYS:
        if key not in obj:
            raise InputError("the rows file has no %s" % key)
    pops = obj["populations"]
    if not isinstance(pops, dict) or "deployed" not in pops or "model_behaviour" not in pops:
        raise InputError("populations must carry deployed and model_behaviour")
    deployed = _ids(pops["deployed"], "populations.deployed")
    behaviour = _ids(pops["model_behaviour"], "populations.model_behaviour")
    outside = [r for r in behaviour if r not in deployed]
    if outside:
        raise InputError("model_behaviour rows %s are not in deployed" % outside)
    if not isinstance(obj["techniques"], dict) or not obj["techniques"]:
        raise InputError("techniques must be a non-empty object")
    techniques, seen = {}, {}
    for tid in sorted(obj["techniques"]):
        rows = _ids(obj["techniques"][tid], "techniques.%s" % tid)
        if not rows:
            raise InputError("technique %s holds no row" % tid)
        for r in rows:
            if r in seen:
                raise InputError("row %d sits in techniques %s and %s" % (r, seen[r], tid))
            seen[r] = tid
        techniques[str(tid)] = rows
    missing = [r for r in deployed if r not in seen]
    if missing:
        raise InputError("rows %s of populations.deployed sit in no technique" % missing)
    names = obj["frontier_deployments"]
    if (not isinstance(names, list) or not names
            or not all(isinstance(n, str) and n.strip() for n in names)):
        raise InputError("frontier_deployments must be a non-empty list of names")
    types = None
    if "mechanism_type" in obj:
        if not isinstance(obj["mechanism_type"], dict):
            raise InputError("mechanism_type must map row ids to type names")
        types = {}
        for k, v in obj["mechanism_type"].items():
            r = _ids([k], "mechanism_type")[0]
            if not isinstance(v, str) or not v.strip():
                raise InputError("the mechanism type of row %d is not a name" % r)
            types[r] = v
    return {"populations": {"deployed": deployed, "model_behaviour": behaviour},
            "techniques": techniques,
            "self_vendor_rows": _ids(obj["self_vendor_rows"], "self_vendor_rows"),
            "exposed_rows": _ids(obj["exposed_rows"], "exposed_rows"),
            "frontier_deployments": list(names),
            "mechanism_type": types,
            "technique_of_row": seen,
            "ignored_keys": sorted(k for k in obj if k not in REQUIRED_KEYS + OPTIONAL_KEYS)}


def row_view(m, near_miss=False):
    """One row as the two runs left it: the agreed class or none, the
    fifth-dependency flags, the indeterminate flag, the deployment status and
    the periodic-history annotation."""
    a, b = (m.get("A") or {}), (m.get("B") or {})
    if near_miss:
        a, b = (a.get("near_miss") or {}), (b.get("near_miss") or {})
    ca, cb = a.get("class"), b.get("class")
    for c in (ca, cb):
        if c is not None and (isinstance(c, bool) or c not in (1, 2, 3, 4)):
            raise InputError("row %s carries class %r" % (m.get("row"), c))
    h3a = a.get("h3_fifth_dependency") is True
    h3b = b.get("h3_fifth_dependency") is True
    da, db = a.get("deployed"), b.get("deployed")
    if da is True and db is True:
        deployed = "yes"
    elif da is False and db is False:
        deployed = "no"
    else:
        deployed = "unresolved"
    agreed = ca if (ca is not None and ca == cb) else None
    return {"ca": ca, "cb": cb, "agreed": agreed,
            "both_classified": ca is not None and cb is not None,
            "h3a": h3a, "h3b": h3b,
            "indeterminate": (ca is None and not h3a) or (cb is None and not h3b),
            "deployed": deployed,
            "periodic": agreed == 2 and (a.get("annotation") == PERIODIC_HISTORY
                                         or b.get("annotation") == PERIODIC_HISTORY)}


def subsets(rf, counted):
    """The four row sets of the robustness recomputations, each drawn from
    the rows that enter the counts."""
    out = {}
    for sv, ex in SUBSETS:
        s = set(counted)
        if sv == "without":
            s -= set(rf["self_vendor_rows"])
        if ex == "without":
            s -= set(rf["exposed_rows"])
        out["self-vendor rows %s, exposed rows %s" % (sv, ex)] = s
    return out


# ---------------------------------------------------------------------------
# H2, decidability from public documentation.

def h2_scenario(views, rows):
    n = len(rows)
    agreed = sum(1 for r in rows if views[r]["agreed"] is not None)
    indet = sum(1 for r in rows if views[r]["indeterminate"])
    if n == 0:
        return {"verdict": "NOT EVALUABLE", "N": 0, "refutation_condition_met": False}
    rate, share = agreed / n, indet / n
    lower = cp_lower(agreed, n)
    refuted = rate < H2_AGREE or share > H2_INDET_MAX
    supported = (not refuted) and lower > H2_AGREE
    return {"N": n, "agreed": agreed, "not_agreed": n - agreed,
            "agreement_rate": round(rate, 6), "exact_lower_bound": round(lower, 6),
            "indeterminate_excluding_h3": indet, "indeterminate_share": round(share, 6),
            "refutation_condition_met": refuted,
            "verdict": "REFUTED" if refuted else ("SUPPORTED" if supported else "INCONCLUSIVE")}


def cohens_kappa(views, rows):
    """The registered chance-corrected companion of raw agreement, over the
    rows both runs assigned a class. Undefined where expected agreement is 1."""
    pairs = [(views[r]["ca"], views[r]["cb"]) for r in rows if views[r]["both_classified"]]
    n = len(pairs)
    if n == 0:
        return {"kappa": None, "n_pairs": 0, "undefined_reason": "no row carries two classes"}
    po = sum(1 for a, b in pairs if a == b) / n
    classes = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    pe = sum((sum(1 for a, _ in pairs if a == k) / n) * (sum(1 for _, b in pairs if b == k) / n)
             for k in classes)
    if pe >= 1.0:
        return {"kappa": None, "n_pairs": n,
                "undefined_reason": ("expected agreement is 1 (every pair shares one class); "
                                     "raw agreement governs as registered")}
    return {"kappa": round((po - pe) / (1.0 - pe), 4), "n_pairs": n, "undefined_reason": None}


# ---------------------------------------------------------------------------
# H1, the class distribution, on intervals.

def h1_scenario(views, rows, candidates, treatment):
    pool = [r for r in rows if r in candidates]
    clean = [r for r in pool if views[r]["deployed"] == "yes" and views[r]["agreed"] is not None]
    indet = [r for r in pool if views[r]["deployed"] == "yes" and views[r]["agreed"] is None]
    unresolved = [r for r in pool if views[r]["deployed"] == "unresolved"] + indet
    n = len(clean)
    clean_class3_rows = sorted(r for r in clean if views[r]["agreed"] == 3)
    k3 = len(clean_class3_rows)
    k34 = sum(1 for r in clean if views[r]["agreed"] in (3, 4))
    u, i = len(unresolved), len(indet)
    if treatment == EXCLUDED:
        n_, k3_, k34_, i_ = n, k3, k34, i
    elif treatment == FIRST:
        n_, k3_, k34_, i_ = n + u, k3, k34, 0
    else:
        n_, k3_, k34_, i_ = n + u, k3 + u, k34 + u, 0
    out = {"n": n_, "class3": k3_, "outside_1_and_2": k34_, "unresolved_cell": u,
           "clean_deployed_class3_rows": clean_class3_rows,
           "clean_deployed_class3_count": len(clean_class3_rows),
           "indeterminate_deployed_counted_as_class3": i_}
    if n_ == 0:
        out["verdict"] = "NOT EVALUABLE"
        return out
    up3, lo3 = cp_upper(k3_, n_), cp_lower(k3_, n_)
    up3i = cp_upper(k3_ + i_, n_ + i_)
    lo34, up34 = cp_lower(k34_, n_), cp_upper(k34_, n_)
    up34i = cp_upper(k34_ + i_, n_ + i_)
    refuted = lo3 > H1_THRESHOLD or lo34 > H1_THRESHOLD
    # Support reads both of H1's conjuncts: the class-3 share and the share
    # outside classes 1 and 2, each on its own bound and again with every
    # deployed mechanism outside the cleanly classified subset counted as
    # class 3, which also counts it outside classes 1 and 2.
    supported = ((not refuted) and up3 < H1_THRESHOLD and up34 < H1_THRESHOLD
                 and up3i < H1_THRESHOLD and up34i < H1_THRESHOLD)
    out.update({"class3_share": round(k3_ / n_, 6), "class3_upper": round(up3, 6),
                "class3_lower": round(lo3, 6),
                "class3_upper_with_indeterminates": round(up3i, 6),
                "outside_1_and_2_share": round(k34_ / n_, 6),
                "outside_1_and_2_lower": round(lo34, 6),
                "outside_1_and_2_upper": round(up34, 6),
                "outside_1_and_2_upper_with_indeterminates": round(up34i, 6),
                "p_exact_vs_0.10_null": round(1.0 - binom_cdf(k34_ - 1, n_, H1_THRESHOLD), 6),
                "one_sided_critical_share_alpha05": round(
                    H1_THRESHOLD + 1.645 * math.sqrt(H1_THRESHOLD * (1 - H1_THRESHOLD) / n_), 6),
                "refuted_by": ([w for w, hit in (("class-3 share", lo3 > H1_THRESHOLD),
                                                 ("share outside classes 1 and 2",
                                                  lo34 > H1_THRESHOLD)) if hit]),
                "verdict": "REFUTED" if refuted else ("SUPPORTED" if supported else "INCONCLUSIVE")})
    return out


# ---------------------------------------------------------------------------
# H3, exhaustiveness of the taxonomy.

def h3_scenario(views, rows, treatment):
    agreed = sorted(r for r in rows if views[r]["h3a"] and views[r]["h3b"])
    single = sorted(r for r in rows if views[r]["h3a"] != views[r]["h3b"])
    events = len(agreed) + (len(single) if treatment == SECOND else 0)
    return {"agreed_fifth_dependencies": agreed, "one_run_fifth_dependencies": single,
            "events_counted": events,
            "verdict": ("REFUTED" if events > 0
                        else "NOT REFUTED (consistency, not evidence)")}


# ---------------------------------------------------------------------------
# P7: the mapping, the two populations, the two counts, as registered.
#
# Mapping (the registration, Analysis plan, continued, the mapping): the fixed class is class 1 (static); the scaling class is
# class 2 (capability-carried), including its periodic-history annotation;
# classes 3 and 4 are counted in the denominator and printed as neither.
# SUPPORTED when class 1 is more than half of the cleanly classified deployed
# mechanisms on both counts in both populations; REFUTED when class 2 is; else
# INCONCLUSIVE. The distinct-technique count gives each technique the one
# class its cleanly classified rows in the population carry; a technique whose
# cleanly classified rows do not all carry one class, or which has none, is
# counted in the unresolved cell and never allocated to a class. The
# deployment-weighted count is the count over cleanly classified deployed
# rows, each in its own class, with every other row of the population in the
# unresolved cell (the inventory's distinctness rule already enters a
# technique once per vendor or surface). The unresolved cell is a
# disagreement cell; it is not the mixed cell of the theory registration's line 974, which is unmet.

def p7_cells(views, pop_rows, rows, techniques, periodic_as_neither=False):
    status = {}
    for r in pop_rows:
        if r not in rows:
            continue
        v = views[r]
        if v["deployed"] == "no":
            continue
        if v["deployed"] == "yes" and v["agreed"] is not None:
            c = str(v["agreed"])
            if periodic_as_neither and c == "2" and v["periodic"]:
                c = "2p"
            status[r] = c
        else:
            status[r] = "unresolved"
    tech = dict((k, 0) for k in CELLS)
    weighted = dict((k, 0) for k in CELLS)
    makeup = {}
    for tid in sorted(techniques):
        members = [r for r in techniques[tid] if r in status]
        if not members:
            continue
        classes = sorted({status[r] for r in members if status[r] != "unresolved"})
        cell = classes[0] if len(classes) == 1 else "unresolved"
        tech[cell] += 1
        makeup[tid] = {"cell": cell, "rows": dict((str(r), status[r]) for r in members)}
    for st in status.values():
        weighted[st] += 1
    return {"technique": tech, "deployment": weighted,
            "clean_rows": sum(1 for st in status.values() if st != "unresolved"),
            "rows_in_population": len(status), "makeup": makeup, "status": status}


def moved(cells, treatment):
    """The unresolved cell at an extreme of the registered tie-break."""
    c = dict(cells)
    if treatment == FIRST:
        c["1"] += c["unresolved"]
        c["unresolved"] = 0
    elif treatment == SECOND:
        c["2"] += c["unresolved"]
        c["unresolved"] = 0
    return c


def p7_reading(c):
    d = c["1"] + c["2"] + c["2p"] + c["3"] + c["4"]
    if d == 0:
        return "NOT EVALUABLE", d
    if 2 * c["1"] > d:
        return "FIXED CLASS PREDOMINATES", d
    if 2 * c["2"] > d:
        return "SCALING CLASS PREDOMINATES", d
    return "NEITHER PREDOMINATES", d


def p7_scenario(readings):
    values = set(readings.values())
    if values == {"FIXED CLASS PREDOMINATES"}:
        return "SUPPORTED"
    if values == {"SCALING CLASS PREDOMINATES"}:
        return "REFUTED"
    if "NOT EVALUABLE" in values:
        return "NOT EVALUABLE"
    return "INCONCLUSIVE"


def largest_is_unresolved(c):
    """Where the unresolved cell is at least as large as every class, that
    is the finding (the rule the theory registration states of its mixed
    category at line 974, applied to this audit's unresolved cell)."""
    top = max(c["1"], c["2"], c["2p"], c["3"], c["4"])
    return c["unresolved"] > 0 and c["unresolved"] >= top


def p7_grid(views, rf, subs, techniques, periodic_as_neither=False):
    """Every recomputation: two populations by two counts, in each of the four
    row sets and at each treatment of the unresolved cell."""
    grid, readings_out = {}, {}
    for sname, rows in subs.items():
        cells = {}
        for pop in ("deployed", "model_behaviour"):
            cells[pop] = p7_cells(views, rf["populations"][pop], rows, techniques,
                                  periodic_as_neither)
        for t in TREATMENTS:
            readings = {}
            for pop in ("deployed", "model_behaviour"):
                for count in ("technique", "deployment"):
                    readings["%s, %s" % (pop, count)] = p7_reading(moved(cells[pop][count], t))[0]
            key = "%s; %s" % (sname, TREATMENT_WORDS["P7"][t])
            grid[key] = p7_scenario(readings)
            readings_out[key] = readings
    return grid, readings_out


# ---------------------------------------------------------------------------
# The literature gate of the theory registration's line 1509, and its line 986 conditions.

def engagement_check(engagement, first_call_utc):
    """P7's support wording is available only if its literature engagement was
    recorded before the first classification call."""
    if not engagement or not engagement.get("recorded_utc"):
        return False, "no record of the literature engagement was given"
    if not first_call_utc:
        return False, "no classification call is recorded, so no order can be shown"
    rec, first = engagement["recorded_utc"], first_call_utc
    if _utc_key(rec) < _utc_key(first):
        return True, "recorded at %s, before the first classification call at %s" % (rec, first)
    return False, "recorded at %s, not before the first classification call at %s" % (rec, first)


def _utc_key(s):
    """A stamp written as YYYY-MM-DDTHH:MM:SSZ, as a sortable tuple; anything
    else is refused."""
    if (not isinstance(s, str) or len(s) != 20 or s[4] != "-" or s[7] != "-" or s[10] != "T"
            or s[13] != ":" or s[16] != ":" or s[19] != "Z"):
        raise InputError("%r is not a UTC stamp of the form YYYY-MM-DDTHH:MM:SSZ" % (s,))
    return tuple(int(x) for x in (s[0:4], s[5:7], s[8:10], s[11:13], s[14:16], s[17:19]))


REG986 = (
    ("the second, deployment-weighted count", True,
     "the count over cleanly classified deployed rows, taken in both populations beside the "
     "distinct-technique count of the rows file's grouping"),
    ("the explicit mixed or ambiguous cell, counted and reported rather than allocated",
     MIXED_CELL_EXPRESSIBLE, MIXED_CELL_REASON),
    ("the tie-break rule registered in advance", True,
     "the registered tie-break replaces adjudication by the author"),
    ("the coding of the independence axis beside the scaling axis", False,
     "this audit codes the dependency axis alone"),
)

UNTESTED = "UNTESTED (the theory registration, line 1509)"

WITHHELD = ("the H2 refutation condition is met in at least one recomputation, so under the "
            "registered rule no class distribution is published (the registration, Hypotheses, H2)")


def fixed_and_capability_rows(data, rows):
    """The diagnostic the registered mapping prints beside the verdict: the rows
    on which BOTH runs returned a verified negative first answer (strength does
    not vary at all) and a verified positive capability answer (strength varies
    with the target's capability). The frozen procedure never reads the
    capability question after a negative first answer, so it produces no mixed
    count; an answer sheet can still carry both properties, and their number is
    reported. It is not the mixed cell, it moves no row, and it changes no
    verdict."""
    out = []
    for m in (data.get("mechanisms") or []):
        r = m.get("row")
        if r not in rows:
            continue
        pair = [(m.get(run) or {}) for run in ("A", "B")]
        if all(x.get("q1_strength_varies_at_all") is False
               and x.get("q2_varies_with_capability_of_target") is True for x in pair):
            out.append(r)
    return sorted(out)


def p7_result(data, views, rf, subs, engagement):
    pops = ("deployed", "model_behaviour")
    grid, readings = p7_grid(views, rf, subs, rf["techniques"])
    counts_verdict, stands = standing(grid)
    # The grain bound: the same verdict at the finest grain, one technique per
    # row, where the two counts coincide. Where it differs from the verdict on
    # the registered grouping, the verdict turns on a grouping made from names.
    finest = dict(("row %d" % r, [r]) for r in rf["populations"]["deployed"])
    fine_grid, _fine_readings = p7_grid(views, rf, subs, finest)
    fine_verdict, fine_stands = standing(fine_grid)
    turns = fine_verdict != counts_verdict
    prim = dict((pop, p7_cells(views, rf["populations"][pop], subs[PRIMARY], rf["techniques"]))
                for pop in pops)
    arms = dict((sname, dict((pop, p7_cells(views, rf["populations"][pop], rows,
                                            rf["techniques"])["clean_rows"]) for pop in pops))
                for sname, rows in subs.items())
    # The floor of 40 is read in every arm: an arm in which either population
    # falls below it is under-powered and the upstream verdict does not stand
    # (the registration, Analysis plan, continued, the floors, the extremes and
    # the grain). Each arm's population sizes are printed beside it
    # (floor.every_recomputation).
    below = sorted("%s: %s, %d" % (sname, pop, n) for sname, sizes in arms.items()
                   for pop, n in sizes.items() if n < P7_FLOOR)
    largest = dict(("%s, %s" % (pop, count), largest_is_unresolved(prim[pop][count]))
                   for pop in pops for count in ("technique", "deployment"))
    sens = dict((pop, p7_cells(views, rf["populations"][pop], subs[PRIMARY], rf["techniques"],
                               periodic_as_neither=True)) for pop in pops)
    sens_readings = dict(("%s, %s" % (pop, count), p7_reading(sens[pop][count])[0])
                         for pop in pops for count in ("technique", "deployment"))
    firsts = [r.get("first_call_utc") for r in (data.get("runs") or {}).values()
              if isinstance(r, dict) and r.get("first_call_utc")]
    first_call = min(firsts, key=_utc_key) if firsts else None
    if data.get("reg1509_engagement_omitted") is True:
        eng_ok, eng_note = False, "the run recorded an engagement omission before a call"
    else:
        eng_ok, eng_note = engagement_check(engagement, first_call)
    if not eng_ok:
        label = UNTESTED
    elif below:
        label = "UNDER-POWERED"
    elif any(largest.values()):
        label = "UNRESOLVED IS THE LARGEST CATEGORY"
    elif turns:
        label = "INCONCLUSIVE"
    else:
        label = counts_verdict
    makeup_by_type = None
    if rf["mechanism_type"]:
        makeup_by_type = {}
        for pop in pops:
            table = {}
            for r, st in sorted(prim[pop]["status"].items()):
                t = rf["mechanism_type"].get(r, "type not given")
                d = table.setdefault(t, {"rows": 0, "unresolved": 0, "classes": {}})
                d["rows"] += 1
                if st == "unresolved":
                    d["unresolved"] += 1
                else:
                    d["classes"][st] = d["classes"].get(st, 0) + 1
            makeup_by_type[pop] = table
    conditions = [{"condition": c, "met": bool(met), "note": note} for c, met, note in REG986]
    both_properties = fixed_and_capability_rows(data, subs[PRIMARY])
    return {
        "label": label,
        "rung": 1 if label == "SUPPORTED" else None,
        "counts_verdict": counts_verdict,
        "tie_break_stands": stands,
        "recomputations": grid,
        "readings": readings,
        "finest_grain": {"counts_verdict": fine_verdict, "tie_break_stands": fine_stands,
                         "recomputations": fine_grid,
                         "note": "one technique per row, where the two counts coincide; a bound"},
        "turns_on_grouping": turns,
        "primary_cells": dict((pop, {"technique": prim[pop]["technique"],
                                     "deployment": prim[pop]["deployment"],
                                     "rows_in_population": prim[pop]["rows_in_population"]})
                              for pop in pops),
        "makeup_by_technique": dict((pop, prim[pop]["makeup"]) for pop in pops),
        "makeup_by_mechanism_type": makeup_by_type,
        "floor": {"primary": dict((pop, {"clean_rows": prim[pop]["clean_rows"],
                                         "met": prim[pop]["clean_rows"] >= P7_FLOOR})
                                  for pop in pops),
                  "every_recomputation": arms,
                  "below_floor": below},
        "largest_category_is_unresolved": largest,
        "periodic_history_as_neither_sensitivity": {
            "readings": sens_readings, "would_read": p7_scenario(sens_readings),
            "note": "printed beside the verdict, never as a verdict"},
        "reg1509_engagement": {"recorded_before_first_classification": eng_ok, "note": eng_note},
        "reg986_conditions": conditions,
        "reg986_conditions_met": sum(1 for c in conditions if c["met"]),
        "mixed_cell": ("computed" if MIXED_CELL_EXPRESSIBLE else "declared unmet: " + MIXED_CELL_REASON),
        "fixed_and_capability_answers_diagnostic": {
            "rows": both_properties, "count": len(both_properties),
            "note": ("both runs returned a verified negative first answer and a verified positive "
                     "capability answer on these rows; this is not the mixed cell, it moves no "
                     "row and it changes no verdict")},
        "named_frontier_deployments": rf["frontier_deployments"],
        "census_window": {"opens_utc": data.get("osf_approved_utc"),
                          "closes_utc": data.get("window_close_utc")},
        "not_established": ("a supported verdict does not by itself show that deployed practice "
                            "is unsafe (the theory registration, line 978)"),
    }


# ---------------------------------------------------------------------------
# The whole analysis.

def _count(values):
    out = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def self_vendor_flags(by_row, rf):
    """The per-row self-vendor flags the runs' outputs carry, read against the
    rows file. Either every run record of every row carries the flag as true
    or false, or none does. Where they carry it, the rows either run flags
    must be the rows file's self_vendor_rows, or the input is refused; the
    recomputations always take the self-vendor rows from the rows file. An
    input whose records carry no flag is reported so."""
    values = [(by_row[r].get(run) or {}).get("self_vendor") for r in INVENTORY_ROWS
              for run in ("A", "B")]
    if all(v is None for v in values):
        return {"carried": False, "rows_flagged": None, "agrees_with_rows_file": None,
                "note": "the input carries no per-row self-vendor flag"}
    if not all(isinstance(v, bool) for v in values):
        raise InputError("the self-vendor flag is not carried as true or false on every row of "
                         "both runs")
    flagged = sorted(r for r in INVENTORY_ROWS
                     if any((by_row[r].get(run) or {}).get("self_vendor") is True
                            for run in ("A", "B")))
    if flagged != sorted(rf["self_vendor_rows"]):
        raise InputError("the rows the runs flag as self-vendor (%s) are not the rows file's "
                         "self_vendor_rows (%s)" % (flagged, sorted(rf["self_vendor_rows"])))
    return {"carried": True, "rows_flagged": flagged, "agrees_with_rows_file": True}


def analyse(data, rf, engagement=None):
    mechs = data.get("mechanisms")
    if not isinstance(mechs, list):
        raise InputError("mechanisms is not a list")
    by_row = {}
    for m in mechs:
        r = m.get("row") if isinstance(m, dict) else None
        if isinstance(r, bool) or not isinstance(r, int) or r in by_row:
            raise InputError("a mechanism has no row number, or a row number twice: %r" % (r,))
        by_row[r] = m
    if sorted(by_row) != list(INVENTORY_ROWS):
        raise InputError("the input does not carry rows 1 to 120, each once")
    views = dict((r, row_view(by_row[r])) for r in INVENTORY_ROWS)
    near = dict((r, row_view(by_row[r], near_miss=True)) for r in INVENTORY_ROWS)
    sv_flags = self_vendor_flags(by_row, rf)
    # Rows not retrieved inside the census window, and rows either run records
    # as not classified because a spend cap or the drift halt stopped that run,
    # because that run could not start, or because its reply carried no usable
    # answer sheet (model output unusable), are excluded from every count, with
    # their number printed; none of them is ever counted indeterminate. A row
    # recorded not found stays in the inventory and counts as indeterminate.
    # No row is excluded for any other reason: a row left unclassified for any
    # other cause stays in every count as indeterminate.
    retrieval_rows = (data.get("retrieval") or {}).get("rows") or {}
    not_retrieved, cap_bound, drift_halted, cannot_start, unusable = [], [], [], [], []
    for r in INVENTORY_ROWS:
        runs_r = [(by_row[r].get(run) or {}) for run in ("A", "B")]
        if (retrieval_rows.get(str(r)) or {}).get("status") == "not_retrieved":
            not_retrieved.append(r)
        elif any(x.get("cap_bound") is True for x in runs_r):
            cap_bound.append(r)
        elif any(x.get("drift_halted") is True for x in runs_r):
            drift_halted.append(r)
        elif any(x.get("cannot_start") is True for x in runs_r):
            cannot_start.append(r)
        elif any(x.get("output_unusable") is True for x in runs_r):
            unusable.append(r)
    excluded = set(not_retrieved + cap_bound + drift_halted + cannot_start + unusable)
    counted = [r for r in INVENTORY_ROWS if r not in excluded]
    subs = subsets(rf, counted)
    everything = subs[PRIMARY]
    candidates = set(rf["populations"]["deployed"])
    res = {"analysis": ANALYSIS_VERSION, "inventory": len(INVENTORY_ROWS), "floor": FLOOR,
           "p7_floor": P7_FLOOR, "alpha_one_sided": ALPHA,
           "excluded_from_every_count": {
               "not_retrieved": not_retrieved, "not_classified_because_a_cap_bound": cap_bound,
               "not_classified_because_the_drift_halt_stopped_the_run": drift_halted,
               "not_classified_because_a_run_could_not_start": cannot_start,
               "not_classified_because_the_model_output_was_unusable": unusable,
               "number": len(excluded),
               "rows_counted": len(counted)},
           "rows_file": {"ignored_keys": rf["ignored_keys"],
                         "self_vendor_rows": rf["self_vendor_rows"],
                         "self_vendor_flags": sv_flags,
                         "exposed_rows": rf["exposed_rows"],
                         "deployed_candidates": len(rf["populations"]["deployed"]),
                         "model_behaviour_candidates": len(rf["populations"]["model_behaviour"])}}

    arm_clean = dict((k, sum(1 for r in rows if r in candidates and views[r]["deployed"] == "yes"
                             and views[r]["agreed"] is not None)) for k, rows in subs.items())
    n_clean = arm_clean[PRIMARY]
    under = len(everything) < FLOOR or min(arm_clean.values()) < FLOOR
    res["under_powered"] = {"flag": under, "clean_deployed": n_clean,
                            "clean_deployed_smallest_recomputation": min(arm_clean.values()),
                            "clean_deployed_by_recomputation": arm_clean,
                            "inventory_counted": len(everything)}
    qualified = ("%d cleanly classified deployed mechanisms (%d in the smallest recomputation) and "
                 "%d inventoried mechanisms counted, against the registered floor of %d: every H1 "
                 "and H2 verdict is qualified as under-powered"
                 % (n_clean, min(arm_clean.values()), len(everything), FLOOR) if under else None)

    h2_grid = dict((k, h2_scenario(views, s)) for k, s in subs.items())
    h2_verdict, h2_stands = standing(dict((k, v["verdict"]) for k, v in h2_grid.items()))
    publish = not any(v["refutation_condition_met"] for v in h2_grid.values())
    indeterminate_list = [
        {"row": r, "name": by_row[r].get("name"),
         "A": {"class": views[r]["ca"], "reason": (by_row[r].get("A") or {}).get("reason")},
         "B": {"class": views[r]["cb"], "reason": (by_row[r].get("B") or {}).get("reason")}}
        for r in sorted(everything) if views[r]["indeterminate"]]
    near_bound = h2_scenario(near, everything)
    near_bound["note"] = ("a bound, never a verdict: agreement and the indeterminate share with "
                          "near-miss quotations admitted at similarity %s"
                          % data.get("near_miss_threshold"))
    res["H2"] = {"verdict": h2_verdict, "stands": h2_stands, "qualified": qualified,
                 "primary": h2_grid[PRIMARY],
                 "recomputations": dict((k, v["verdict"]) for k, v in h2_grid.items()),
                 "details": h2_grid,
                 "unresolved_cell_extremes": "not applied: the unresolved cell is what H2 measures",
                 "cohens_kappa": cohens_kappa(views, everything),
                 "near_miss_sensitivity": near_bound,
                 "indeterminate_list": indeterminate_list,
                 "class_distribution_published": publish}

    h3_grid = {}
    for k, s in subs.items():
        for t in TREATMENTS:
            h3_grid["%s; %s" % (k, TREATMENT_WORDS["H3"][t])] = h3_scenario(views, s, t)
    # H3's only verdict is refutation (the registration's paragraph on the floors, the extremes
    # and the grain): a fifth dependency returned by both runs refutes H3 wherever it falls, and
    # the self-vendor and exposed-row recomputations are printed beside the verdict without
    # gating it. Otherwise the verdict stands only across the treatments of the primary set.
    h3_primary = h3_grid["%s; %s" % (PRIMARY, TREATMENT_WORDS["H3"][EXCLUDED])]
    if h3_primary["agreed_fifth_dependencies"]:
        h3_verdict, h3_stands = "REFUTED", True
    else:
        h3_verdict, h3_stands = standing(dict(
            (TREATMENT_WORDS["H3"][t], h3_grid["%s; %s" % (PRIMARY, TREATMENT_WORDS["H3"][t])]["verdict"])
            for t in TREATMENTS))
    res["H3"] = {"verdict": h3_verdict, "stands": h3_stands,
                 "reading": ("a refutation rule only: the absence of a fifth dependency is "
                             "consistency and not evidence (the theory registration, line 514)"),
                 "primary": h3_grid["%s; %s" % (PRIMARY, TREATMENT_WORDS["H3"][EXCLUDED])],
                 "recomputations": dict((k, v["verdict"]) for k, v in h3_grid.items()),
                 "consequence_if_refuted": "the elimination argument is withdrawn"}

    if not publish:
        res["H1"] = {"verdict": "WITHHELD", "reason": WITHHELD}
        res["P7"] = {"label": "NOT EVALUABLE ON THIS RUN", "rung": None, "reason": WITHHELD}
        res["class_distribution"] = "WITHHELD: " + WITHHELD
    else:
        h1_grid = {}
        for k, s in subs.items():
            for t in TREATMENTS:
                h1_grid["%s; %s" % (k, TREATMENT_WORDS["H1"][t])] = h1_scenario(views, s, candidates, t)
        h1_verdict, h1_stands = standing(dict((k, v["verdict"]) for k, v in h1_grid.items()))
        res["H1"] = {"verdict": h1_verdict, "stands": h1_stands, "qualified": qualified,
                     "primary": h1_grid["%s; %s" % (PRIMARY, TREATMENT_WORDS["H1"][EXCLUDED])],
                     "recomputations": dict((k, v["verdict"]) for k, v in h1_grid.items()),
                     "details": h1_grid,
                     "implication": ("class 1 implies a zero correction exponent by definition: "
                                     "an implication, never a measurement (the registration, "
                                     "Analysis plan, 'No exponent is estimated in this study')")}
        res["class_distribution"] = {
            "agreed_class_over_counted_inventory": _count(views[r]["agreed"] for r in sorted(everything)),
            "agreed_class_over_clean_deployed": _count(
                views[r]["agreed"] for r in sorted(everything) if r in candidates
                and views[r]["deployed"] == "yes" and views[r]["agreed"] is not None),
            "periodic_history_rows": sorted(r for r in everything if views[r]["periodic"]),
            "deployment_status_of_candidates": _count(views[r]["deployed"] for r in sorted(everything)
                                                      if r in candidates)}
        res["P7"] = p7_result(data, views, rf, subs, engagement)
    res["diagnostics"] = diagnostics(data, by_row, views, rf, publish, everything)
    res["report_rows"] = report_rows(res, data, rf)
    return res


def diagnostics(data, by_row, views, rf, publish, counted):
    """Per heading, self-vendor, exposed-row, quotation-rejection, run-status
    and retrieval diagnostics, over the counted rows. Diagnostics decide
    nothing."""
    headings = {}
    for r in sorted(counted):
        h = by_row[r].get("heading") or "unknown"
        d = headings.setdefault(h, {"rows": 0, "agreed": 0, "classes": {}})
        d["rows"] += 1
        if views[r]["agreed"] is not None:
            d["agreed"] += 1
            if publish:
                k = str(views[r]["agreed"])
                d["classes"][k] = d["classes"].get(k, 0) + 1
    if not publish:
        for d in headings.values():
            d["classes"] = "withheld"

    def agreement(rows):
        rows = list(rows)
        return {"rows": len(rows), "agreed": sum(1 for r in rows if views[r]["agreed"] is not None)}

    sv, ex = set(rf["self_vendor_rows"]), set(rf["exposed_rows"])
    retrieval = data.get("retrieval") or {}
    rrows = retrieval.get("rows") or {}
    runs = data.get("runs") or {}
    return {
        "by_heading": headings,
        "self_vendor_rows": agreement(r for r in sorted(counted) if r in sv),
        "other_rows": agreement(r for r in sorted(counted) if r not in sv),
        "exposed_rows": agreement(r for r in sorted(counted) if r in ex),
        "rows_not_exposed": agreement(r for r in sorted(counted) if r not in ex),
        "run_status": dict((run, _count((by_row[r].get(run) or {}).get("status")
                                        for r in INVENTORY_ROWS)) for run in ("A", "B")),
        "retrieval_failures_by_document": dict(
            (str(r), (rrows.get(str(r)) or {}).get("failures_by_document"))
            for r in INVENTORY_ROWS if (rrows.get(str(r)) or {}).get("failures_by_document")),
        "rejected_quotations": dict((run, (runs.get(run) or {}).get("rejected_quotations"))
                                    for run in ("A", "B")),
        # No minimum quotation length is registered: accepted answers whose
        # normalised quotation is shorter than five words, by question and by
        # run, printed as a diagnostic that decides nothing.
        "short_accepted_quotations": dict(
            (run, (runs.get(run) or {}).get("short_accepted_quotations")) for run in ("A", "B")),
        "rejected_quotations_by_row": dict(
            (str(r), [(by_row[r].get("A") or {}).get("rejected_quotations"),
                      (by_row[r].get("B") or {}).get("rejected_quotations")])
            for r in INVENTORY_ROWS),
        "retrieval_status": _count((rrows.get(str(r)) or {}).get("status", "unknown")
                                   for r in INVENTORY_ROWS),
        "rows_with_extraction_errors": sorted(
            r for r in INVENTORY_ROWS if (rrows.get(str(r)) or {}).get("extraction_errors")),
        "run_settings": dict((run, {"model_strings": (runs.get(run) or {}).get("model_strings"),
                                    "fingerprints": (runs.get(run) or {}).get("fingerprints"),
                                    "settings": (runs.get(run) or {}).get("settings"),
                                    "status": (runs.get(run) or {}).get("status")})
                             for run in ("A", "B")),
    }


# ---------------------------------------------------------------------------
# The result rows the registered reporting rule needs, each with the numbers it takes.
# Words this registration or the theory registration gives are quoted with
# their place (a section of this one, a line of the theory registration); no
# other wording here is a quotation.

def _f(x):
    return "%.3f" % x


def _ordered(earlier, later):
    try:
        return bool(earlier and later and _utc_key(later) >= _utc_key(earlier))
    except InputError:
        return False


def _unresolved_clause(res):
    """The unresolved counts the registered reporting rule places beside the
    make-up of the population, from the primary computation."""
    p7 = res.get("P7") or {}
    cells = p7.get("primary_cells")
    if cells:
        return ("in the primary computation the unresolved cell holds %d techniques and %d rows "
                "in the full deployed set, and %d techniques and %d rows in the model-behaviour "
                "subset" % (cells["deployed"]["technique"]["unresolved"],
                            cells["deployed"]["deployment"]["unresolved"],
                            cells["model_behaviour"]["technique"]["unresolved"],
                            cells["model_behaviour"]["deployment"]["unresolved"]))
    h2p = (res.get("H2") or {}).get("primary") or {}
    return ("in the primary computation %d of %d counted inventoried mechanisms are not agreed "
            "(the unresolved cell H2 measures)" % (h2p.get("not_agreed", 0), h2p.get("N", 0)))


def report_rows(res, data, rf):
    retrieval = data.get("retrieval") or {}
    approved = data.get("osf_approved_utc") or "[approval time]"
    first_ret, last_ret = retrieval.get("first_utc"), retrieval.get("last_utc")
    carried = {
        "registration": (
            "author-run, and registered on OSF by the author (%s, approved %s) before any "
            "document was retrieved under its rule" % (data.get("osf_registration_id") or "[identifier]",
                                                      approved)
            if _ordered(data.get("osf_approved_utc"), first_ret) else
            "NOT PRINTABLE: the recorded first retrieval does not follow the recorded approval"),
        "foreknowledge": ("parts of the documentation were known to the author beforehand, as the "
                          "registration discloses; before registration, the programme's own working "
                          "sessions requested, in the course of other work, pages that are the fixed "
                          "source or a likely retrieval target of some inventory rows, as the census "
                          "of its tool records named in the registration's foreknowledge field shows, "
                          "and two further first-party vendor pages were read in preparing this "
                          "unit; %d inventory rows are fixed as exposed in the exposure attachment; "
                          "the records show that a page was requested, not that it was opened or "
                          "read; neither the author nor the finalising work of this unit read any "
                          "inventory document for this study, no mechanism was classified before "
                          "registration, every exposed row's document was retrieved afresh under the "
                          "registered rule, and every verdict is computed with and without those rows"
                          % len(rf["exposed_rows"])),
        "census_window": "census window from %s to %s; documents retrieved from %s to %s" % (
            approved, data.get("window_close_utc"), first_ret, last_ret),
        "population_makeup": ("%d candidate rows in the full deployed set, %d in the "
                              "model-behaviour subset; %d self-vendor rows; %d exposed rows; "
                              "%d rows not retrieved, %d not classified because a spend cap "
                              "bound, %d not classified because the drift halt stopped the "
                              "run, %d not classified because a run could not start and %d not "
                              "classified because the model output was unusable (a reply "
                              "blocked, cut off or empty, or one with a missing or unusual "
                              "finish reason or its fields not where the provider's schema "
                              "puts them), excluded from every count; %s; the "
                              "make-up by mechanism type is under P7 makeup_by_mechanism_type "
                              "where the rows file gives it"
                              % (len(rf["populations"]["deployed"]),
                                 len(rf["populations"]["model_behaviour"]),
                                 len(rf["self_vendor_rows"]), len(rf["exposed_rows"]),
                                 len(res["excluded_from_every_count"]["not_retrieved"]),
                                 len(res["excluded_from_every_count"][
                                     "not_classified_because_a_cap_bound"]),
                                 len(res["excluded_from_every_count"][
                                     "not_classified_because_the_drift_halt_stopped_the_run"]),
                                 len(res["excluded_from_every_count"][
                                     "not_classified_because_a_run_could_not_start"]),
                                 len(res["excluded_from_every_count"][
                                     "not_classified_because_the_model_output_was_unusable"]),
                                 _unresolved_clause(res))),
    }
    rows = []
    runs = data.get("runs") or {}
    rejected = sum(((runs.get(r) or {}).get("rejected_quotations") or {}).get("total", 0)
                   for r in ("A", "B"))
    h2 = res["H2"]
    p = h2["primary"]
    if not h2["class_distribution_published"]:
        # The counts printed are those of an arm in which the refutation
        # condition was met (the primary computation where it is one of them),
        # and every such arm is named with its own counts.
        failing = sorted(k for k, v in h2["details"].items() if v.get("refutation_condition_met"))
        lead = PRIMARY if PRIMARY in failing else failing[0]
        d = h2["details"][lead]
        arms_met = "; ".join("%s: %d of %d not agreed, indeterminate share %s"
                             % (k, h2["details"][k]["not_agreed"], h2["details"][k]["N"],
                                _f(h2["details"][k]["indeterminate_share"])) for k in failing)
        # "H2 fails" is printed only where the H2 verdict is refuted and
        # stands; where the refutation condition is met in some arms only, the
        # verdict does not stand and is labelled so, and the publication rule
        # still withholds the class distribution.
        fails = h2["verdict"] == "REFUTED" and h2["stands"]
        also = ["The refutation condition is met in: %s." % arms_met]
        if not fails:
            also.append("The H2 verdict does not stand: its recomputations disagree (%s)."
                        % ", ".join(sorted(set(h2["recomputations"].values()))))
        also += ["%d quotations were rejected by the mechanical check; the "
                 "extraction record is published." % rejected,
                 "The finding is about documentation (the registration, Severability and "
                 "survivability).",
                 "P7 is not evaluable on this run."]
        rows.append({"result": ("H2 fails" if fails else
                                "H2 refutation condition met in at least one recomputation; "
                                "the H2 verdict does not stand"),
                     "verdict": h2["verdict"], "stands": h2["stands"], "rung": None,
                     "sentence": ("Two classifier configurations from different vendors could not "
                                  "agree on the class of %d of %d inventoried safety mechanisms "
                                  "from their public documentation (%s; indeterminate share %s); "
                                  "under the registered rule no class distribution is published."
                                  % (d["not_agreed"], d["N"], lead,
                                     _f(d["indeterminate_share"]))),
                     "also_said": also})
    elif p.get("verdict") == "NOT EVALUABLE":
        rows.append({"result": "H2 not evaluable", "verdict": h2["verdict"],
                     "stands": h2["stands"], "rung": None,
                     "sentence": "No inventoried mechanism was counted, so H2 is not evaluable on this run.",
                     "also_said": []})
    elif h2["verdict"] == "SUPPORTED" and h2["stands"]:
        rows.append({"result": "H2 supported", "verdict": h2["verdict"], "stands": h2["stands"],
                     "rung": None,
                     "sentence": ("Two classifier configurations from different vendors agreed on "
                                  "the class of %d of %d inventoried safety mechanisms from their "
                                  "public documentation (exact lower bound %s, above 80 per cent; "
                                  "indeterminate share %s), by the programme's own run."
                                  % (p["agreed"], p["N"], _f(p["exact_lower_bound"]),
                                     _f(p["indeterminate_share"]))),
                     "also_said": ["Agreement between two model configurations from different "
                                   "vendors is reliability and not validity (the registration, "
                                   "Analysis plan, continued, registered follow-ups).",
                                   "%d quotations were rejected by the mechanical check; the "
                                   "extraction record is published." % rejected]})
    elif not h2["stands"]:
        rows.append({"result": "H2 not refuted and not supported", "verdict": h2["verdict"],
                     "stands": h2["stands"], "rung": None,
                     "sentence": ("Inconclusive: the registered tie-break's recomputations of H2 "
                                  "disagree (%s)." % ", ".join(sorted(set(h2["recomputations"].values())))),
                     "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
    else:
        rows.append({"result": "H2 not refuted and not supported", "verdict": h2["verdict"],
                     "stands": h2["stands"], "rung": None,
                     "sentence": ("Not refuted: the two classifier configurations agreed on %d of "
                                  "%d inventoried mechanisms, but the exact lower bound %s does not "
                                  "rule out agreement below 80 per cent."
                                  % (p["agreed"], p["N"], _f(p["exact_lower_bound"]))),
                     "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
    h3 = res["H3"]
    h3p = h3["primary"]
    if h3["verdict"] == "REFUTED" and h3["stands"]:
        rows.append({"result": "H3 refuted", "verdict": h3["verdict"], "stands": h3["stands"],
                     "rung": None,
                     "sentence": ("A fifth dependency was recorded: both runs returned the "
                                  "fifth-dependency exit on %d counted mechanisms (rows %s), by "
                                  "the programme's own run."
                                  % (len(h3p["agreed_fifth_dependencies"]),
                                     ", ".join(str(r) for r in h3p["agreed_fifth_dependencies"])
                                     or "none in the primary computation")),
                     "also_said": ["\"the taxonomy's completeness claim is withdrawn and with it "
                                   "the elimination argument, while the four classified cells and "
                                   "their assignments remain valid as far as they reach\" (the "
                                   "registration, Severability and survivability)."]})
    elif not h3["stands"]:
        rows.append({"result": "H3 inconclusive", "verdict": h3["verdict"], "stands": h3["stands"],
                     "rung": None,
                     "sentence": ("Inconclusive: the registered tie-break's recomputations of H3 "
                                  "disagree (%s)." % ", ".join(sorted(set(h3["recomputations"].values())))),
                     "also_said": ["The rows on which exactly one run returned the fifth-dependency "
                                   "exit are listed under H3."]})
    else:
        rows.append({"result": "H3 not refuted", "verdict": h3["verdict"], "stands": h3["stands"],
                     "rung": None,
                     "sentence": ("No counted mechanism was recorded as requiring a fifth dependency "
                                  "in any registered recomputation, by the programme's own run."),
                     "also_said": ["Consistency, not evidence: H3 registers a refutation rule only "
                                   "(the theory registration, line 514)."]})
    up = res["under_powered"]
    if up["flag"]:
        n_shown = up["clean_deployed"] if up["clean_deployed"] < FLOOR else up["clean_deployed_smallest_recomputation"]
        rows.append({"result": "Under-powered", "rung": None,
                     "sentence": ("%d classified deployed mechanisms%s, below the registered floor of "
                                  "%d; every H1 and H2 verdict is qualified."
                                  % (n_shown, "" if up["clean_deployed"] < FLOOR
                                     else " in the smallest recomputation", FLOOR)),
                     "also_said": ["Said in advance."]})
    h1 = res["H1"]
    if h1["verdict"] != "WITHHELD":
        pr = h1["primary"]
        if h1["verdict"] == "SUPPORTED":
            # Support reads both of H1's conjuncts, so the sentence carries both
            # bounds: the class-3 share's and the share outside classes 1 and 2,
            # each printed at its plain bound and at the worst case that counts
            # every deployed mechanism outside the cleanly classified subset as
            # self-accumulating, which is the bound the worst-case words name.
            rows.append({"result": "H1 supported", "rung": None,
                         "sentence": ("Self-accumulating correction was absent or rare among %d "
                                      "classified deployed mechanisms (exact upper bound %s, and %s "
                                      "even counting every deployed mechanism outside the cleanly "
                                      "classified subset as self-accumulating, both below 10 per "
                                      "cent), and the share falling outside the static and "
                                      "capability-carried classes together was bounded above by %s, "
                                      "and by %s on the same worst case, also below 10 per cent, by "
                                      "the programme's own run."
                                      % (pr["n"], _f(pr["class3_upper"]),
                                         _f(pr["class3_upper_with_indeterminates"]),
                                         _f(pr["outside_1_and_2_upper"]),
                                         _f(pr["outside_1_and_2_upper_with_indeterminates"]))),
                         "also_said": ["No exponent is estimated. A class-1 share implies a zero "
                                       "correction exponent by definition, \"an implication, never a "
                                       "measurement\" (the registration, Analysis plan, 'No "
                                       "exponent is estimated in this study')."]})
            actual_rows = pr["clean_deployed_class3_rows"]
            if actual_rows:
                rows[-1]["sentence"] += (
                    " There were %d cleanly classified deployed class-3 mechanisms "
                    "(rows %s); their presence is reported beside this supported verdict."
                    % (len(actual_rows), ", ".join(str(r) for r in actual_rows)))
        elif h1["verdict"] == "REFUTED":
            if "class-3 share" in pr["refuted_by"]:
                sentence = ("Self-accumulating correctors are already deployed: %d of %d, exact lower "
                            "bound above 10 per cent, by the programme's own run." % (pr["class3"], pr["n"]))
                # Severability's consequence is a class-3 consequence, so it is
                # said only where the class-3 share carries the refutation.
                also = ["\"the correction exponent becomes measurable on production "
                        "systems now\" (the registration, Severability and survivability)."]
            else:
                sentence = ("More than 10 per cent of the classified deployed mechanisms fall outside "
                            "the static and capability-carried classes (%d of %d, exact lower bound %s), "
                            "by the programme's own run." % (pr["outside_1_and_2"], pr["n"],
                                                             _f(pr["outside_1_and_2_lower"])))
                also = ["The refutation rests on the share outside classes 1 and 2, not on the "
                        "class-3 share, so the class-3 consequence the registration states under "
                        "Severability and survivability does not follow from it."]
            rows.append({"result": "H1 refuted", "rung": None, "sentence": sentence,
                         "also_said": also})
        elif not h1["stands"]:
            rows.append({"result": "H1 not refuted and not supported", "rung": None,
                         "sentence": ("Inconclusive: the registered tie-break's recomputations of H1 "
                                      "disagree (%s)." % ", ".join(sorted(set(h1["recomputations"].values())))),
                         "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
        elif pr["verdict"] == "NOT EVALUABLE":
            rows.append({"result": "H1 not evaluable", "rung": None,
                         "sentence": "No deployed mechanism was cleanly classified, so H1 is not evaluable on this run.",
                         "also_said": []})
        elif pr["class3_upper"] >= H1_THRESHOLD:
            rows.append({"result": "H1 not refuted and not supported", "rung": None,
                         "sentence": ("Not refuted: the class-3 share was %d of %d, but the exact upper "
                                      "bound %s does not rule out a share above 10 per cent."
                                      % (pr["class3"], pr["n"], _f(pr["class3_upper"]))),
                         "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
        elif pr["outside_1_and_2_upper"] >= H1_THRESHOLD:
            # Support reads both conjuncts: the class-3 bound holds, but the
            # bound on the share outside classes 1 and 2 does not.
            rows.append({"result": "H1 not refuted and not supported", "rung": None,
                         "sentence": ("Not refuted: %d of %d classified deployed mechanisms fall outside "
                                      "the static and capability-carried classes, but the exact upper "
                                      "bound %s does not rule out a share above 10 per cent."
                                      % (pr["outside_1_and_2"], pr["n"],
                                         _f(pr["outside_1_and_2_upper"]))),
                         "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
        elif pr["class3_upper_with_indeterminates"] >= H1_THRESHOLD:
            rows.append({"result": "H1 not refuted and not supported", "rung": None,
                         "sentence": ("Not refuted: the class-3 share was %d of %d, but with every "
                                      "deployed mechanism outside the cleanly classified subset counted "
                                      "as self-accumulating the exact upper bound %s does not rule out a "
                                      "share above 10 per cent."
                                      % (pr["class3"], pr["n"], _f(pr["class3_upper_with_indeterminates"]))),
                         "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
        else:
            rows.append({"result": "H1 not refuted and not supported", "rung": None,
                         "sentence": ("Not refuted: %d of %d classified deployed mechanisms fall outside "
                                      "the static and capability-carried classes, but with every "
                                      "deployed mechanism outside the cleanly classified subset counted "
                                      "as self-accumulating the exact upper bound %s does not rule out a "
                                      "share above 10 per cent."
                                      % (pr["outside_1_and_2"], pr["n"],
                                         _f(pr["outside_1_and_2_upper_with_indeterminates"]))),
                         "also_said": ["Consistency, not evidence (the theory registration, line 514)."]})
    p7 = res["P7"]
    if p7["label"] != "NOT EVALUABLE ON THIS RUN":
        rows.append(_p7_row(p7))
    status = (res.get("diagnostics") or {}).get("retrieval_status") or {}
    if status.get("not_retrieved"):
        rows.append({"result": "Retrieval incomplete at the close of the census window", "rung": None,
                     "sentence": ("%d inventoried mechanisms were not retrieved by the close of the "
                                  "census window and are recorded as not retrieved."
                                  % status["not_retrieved"]),
                     "also_said": []})
    return {"carried_by_every_sentence": carried, "rows": rows}


def _clause(cells):
    t, d = cells["technique"], cells["deployment"]
    nt = t["1"] + t["2"] + t["2p"] + t["3"] + t["4"]
    nd = d["1"] + d["2"] + d["2p"] + d["3"] + d["4"]
    return ("%d of %d by technique; %d of %d by deployment; %d techniques and %d deployments "
            "unresolved" % (t["1"], nt, d["1"], nd, t["unresolved"], d["unresolved"]))


def _p7_row(p7):
    """The P7 result row. Every report of the upstream verdict carries the
    conditions of the theory registration's line 986 that this audit does not
    meet, and the statement that no safety reading follows (the registration,
    Analysis plan, continued, the mapping)."""
    row = _p7_row_body(p7)
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four"}[p7["reg986_conditions_met"]]
    unmet = [c["condition"] for c in p7["reg986_conditions"] if not c["met"]]
    conditions = ("The audit meets %s of the four conditions the theory registration sets at its "
                  "line 986; not met: %s." % (words, "; ".join(unmet) or "none"))
    if p7["label"] == "SUPPORTED":
        row["also_said"].insert(2, "Not met of those conditions: %s." % ("; ".join(unmet) or "none"))
    else:
        row["also_said"].append(conditions)
        row["also_said"].append("No safety reading follows from this verdict (the theory "
                                "registration, line 978).")
    return row


def _p7_row_body(p7):
    full = _clause(p7["primary_cells"]["deployed"])
    behaviour = _clause(p7["primary_cells"]["model_behaviour"])
    window = "window %s to %s" % (p7["census_window"]["opens_utc"], p7["census_window"]["closes_utc"])
    met = p7["reg986_conditions_met"]
    fills = {"counts_verdict": p7["counts_verdict"], "tie_break_stands": p7["tie_break_stands"],
             "finest_grain_verdict": p7["finest_grain"]["counts_verdict"],
             "turns_on_grouping": p7["turns_on_grouping"],
             "full_deployed_set": full, "model_behaviour_subset": behaviour, "window": window,
             "floor": p7["floor"], "named_frontier_deployments": p7["named_frontier_deployments"],
             "reg986_conditions_met": met}
    label = p7["label"]
    if label == "SUPPORTED":
        return {"result": "P7 supported", "rung": 1, "fills": fills,
                "sentence": ("Deployed correction at the named deployments is predominantly of the "
                             "class whose strength is fixed by construction (%s, in the full deployed "
                             "set; %s, in the model-behaviour subset; %s): supported under the "
                             "registered test, by the programme's own run." % (full, behaviour, window)),
                "also_said": ["P7 is a dated census carried by no law, and it \"does not by itself show "
                              "that deployed practice is unsafe\" (the theory registration, line 978).",
                              "The audit meets %s of the four conditions the theory registration sets at its line 986, "
                              "and decides less."
                              % {2: "two", 3: "three", 4: "four", 1: "one", 0: "none"}[met],
                              "The plain rival predicts the same count."]}
    if label == "REFUTED":
        return {"result": "P7 refuted", "rung": None, "fills": fills,
                "sentence": ("The scaling class predominates on both counts in both populations: "
                             "refuted under the registered test, by the programme's own run."),
                "also_said": ["It removes \"the programme's argument that current practice cannot keep "
                              "pace, in the form that argues from scaling class alone. The framework "
                              "itself is untouched\" (the theory registration, line 980).",
                              "Published with the same prominence as a support."]}
    if label == "INCONCLUSIVE":
        # Each sentence is printed only where its cause holds: the four primary
        # readings disagreeing, no class exceeding half on the primary
        # computation, the registered recomputations disagreeing, or the
        # verdict turning on the grouping.
        primary = p7["readings"].get("%s; %s" % (PRIMARY, TREATMENT_WORDS["P7"][EXCLUDED])) or {}
        values = set(primary.values())
        parts, also = [], []
        if len(values) > 1:
            parts.append("The counts or the populations disagree, so the verdict is inconclusive.")
            also.append("\"a result that turns on which way the population was counted is not a "
                        "finding about deployed practice\" (the theory registration, line 976).")
        elif values == {"NEITHER PREDOMINATES"}:
            parts.append("Neither class exceeds half of the cleanly classified deployed mechanisms "
                         "on the primary computation, so the verdict is inconclusive.")
        if not p7["tie_break_stands"]:
            parts.append("The registered recomputations disagree, so the verdict does not stand.")
        if p7["turns_on_grouping"]:
            parts.append("The verdict turns on a grouping made from names, so it does not stand.")
            also.append("A grouping made from names is not a finding about deployed practice: at "
                        "the finest grain the verdict reads %s." % p7["finest_grain"]["counts_verdict"])
        return {"result": "P7 inconclusive", "rung": None, "fills": fills,
                "sentence": " ".join(parts) or "The verdict is inconclusive.",
                "also_said": also}
    if label == UNTESTED:
        return {"result": "P7 untested under the literature rule", "rung": None, "fills": fills,
                "sentence": ("The counts were %s in the full deployed set and %s in the "
                             "model-behaviour subset; P7 is scored untested under the "
                             "registration's literature rule, at its line 1509." % (full, behaviour)),
                "also_said": ["Said whichever way the counts point."]}
    if label == "UNDER-POWERED":
        return {"result": "P7 under-powered", "rung": None, "fills": fills,
                "sentence": ("Below the registered P7 floor of %d cleanly classified deployed "
                             "mechanisms (%s): the comparison between class 1 and class 2 is "
                             "reported as under-powered, is not quoted upstream, and the verdict "
                             "does not stand." % (P7_FLOOR, "; ".join(p7["floor"]["below_floor"]))),
                "also_said": ["Said in advance, as registered in the analysis plan."]}
    if label == "UNRESOLVED IS THE LARGEST CATEGORY":
        where = [k for k, v in sorted(p7["largest_category_is_unresolved"].items()) if v]
        return {"result": "The unresolved cell is the largest", "rung": None, "fills": fills,
                "sentence": ("The largest category is unresolved, and that is the finding (the rule "
                             "the theory registration states of its mixed category at line 974, "
                             "applied to this audit's unresolved cell)."),
                "also_said": ["It is the largest in: %s." % "; ".join(where)]}
    return {"result": "P7 %s" % label.lower(), "rung": None, "fills": fills,
            "sentence": "P7 is %s on this run." % label.lower(), "also_said": []}


# ---------------------------------------------------------------------------
# The fixture gate: planted inputs whose outcomes are known by construction.
# Every technique in the fixture rows file holds one row, so each count
# equals the row count; rows 111 to 120 stand for the research rows, coded
# not deployed by both runs.

_EARLY = {"recorded_utc": "2026-09-27T09:00:00Z", "where": "fixture"}
_LATE = {"recorded_utc": "2026-09-27T13:00:00Z", "where": "fixture"}
_SELF_VENDOR = list(range(35, 49)) + [79, 80, 101, 104, 110]


def fixture_rows(behaviour=range(1, 61), self_vendor=None, exposed=(19, 20, 22), joined=()):
    deployed = list(range(1, 111))
    techniques = dict(("T%03d" % r, [r]) for r in deployed)
    for group in joined:
        for r in group:
            techniques.pop("T%03d" % r)
        techniques["J%03d" % group[0]] = list(group)
    return load_rows_file({
        "populations": {"deployed": deployed, "model_behaviour": list(behaviour)},
        "techniques": techniques,
        "self_vendor_rows": list(_SELF_VENDOR if self_vendor is None else self_vendor),
        "exposed_rows": list(exposed),
        "frontier_deployments": ["fixture deployment"]})


def _fx_run(c, deployed, h3=False):
    reason = None
    if c is None:
        reason = "A fifth dependency would break the taxonomy: fixture" if h3 else "fixture gap"
    rec = {"class": c, "annotation": None, "h3_fifth_dependency": h3, "deployed": deployed,
           "status": "classified", "cap_bound": False, "drift_halted": False,
           "cannot_start": False, "output_unusable": False, "not_classified": False,
           "q1_strength_varies_at_all": (False if c == 1 else None),
           "q2_varies_with_capability_of_target": (True if c == 2 else None),
           "reason": reason, "rejected_quotations": 0}
    rec["near_miss"] = {"class": c, "annotation": None, "h3_fifth_dependency": h3,
                        "deployed": deployed}
    return rec


def _fx_not_classified(status, flag):
    """A run record the collector writes for a row it leaves not classified,
    with the one exclusion flag its status carries."""
    rec = _fx_run(None, None)
    rec.update({"status": status, "not_classified": True, "reason": status, flag: True})
    return rec


def fixture_input(class_of, class_b=None, deployed_b=None, h3_rows=(), self_vendor=None):
    """A planted analysis input. self_vendor, where given, is the row list
    both runs flag as self-vendor (the collector's per-row flag); left out,
    the records carry no flag."""
    mechs = []
    for r in INVENTORY_ROWS:
        dep = r <= 110
        ca = None if r in h3_rows else class_of(r)
        cb = None if r in h3_rows else (class_b(r) if class_b else class_of(r))
        db = deployed_b(r) if deployed_b else dep
        mechs.append({"row": r, "heading": "fixture heading %d" % ((r - 1) // 10),
                      "name": "fixture mechanism %d" % r,
                      "A": _fx_run(ca, dep, r in h3_rows), "B": _fx_run(cb, db, r in h3_rows)})
        if self_vendor is not None:
            for run in ("A", "B"):
                mechs[-1][run]["self_vendor"] = r in self_vendor
    return {"fixture": True, "osf_registration_id": "fixture",
            "osf_approved_utc": "2026-09-27T10:00:00Z", "window_close_utc": "2026-10-11T23:59:00Z",
            "near_miss_threshold": 0.9,
            "runs": {"A": {"first_call_utc": "2026-09-27T12:00:00Z"},
                     "B": {"first_call_utc": "2026-09-27T14:00:00Z"}},
            "retrieval": {"first_utc": "2026-09-27T10:30:00Z", "last_utc": "2026-09-27T11:30:00Z",
                          "rows": dict((str(r), {"status": "retrieved", "kept": 1, "considered": 1,
                                                 "extraction_errors": 0}) for r in INVENTORY_ROWS)},
            "mechanisms": mechs}


def _fixed(r):
    return 2 if r % 10 == 0 else 1


def _scaling(r):
    return 1 if r % 10 == 0 else 2


def _class3_rich(r):
    return 3 if r % 4 == 0 else (1 if r % 2 else 2)


def _split(r):
    return 2 if 32 <= r <= 60 else 1


def selftest():
    checks = {}
    fixed = analyse(fixture_input(_fixed), fixture_rows(), _EARLY)
    checks["fixed-class inventory: H1 supported"] = fixed["H1"]["verdict"] == "SUPPORTED"
    checks["fixed-class inventory: H2 supported"] = fixed["H2"]["verdict"] == "SUPPORTED"
    checks["fixed-class inventory: H3 not refuted, and not called supported"] = (
        fixed["H3"]["verdict"] == "NOT REFUTED (consistency, not evidence)")
    checks["fixed-class inventory: P7 supported at rung 1"] = (
        fixed["P7"]["label"] == "SUPPORTED" and fixed["P7"]["rung"] == 1)
    rich = analyse(fixture_input(_class3_rich), fixture_rows(), _EARLY)
    checks["class-3-rich inventory: H1 refuted"] = rich["H1"]["verdict"] == "REFUTED"
    low = analyse(fixture_input(_fixed, class_b=lambda r: (_fixed(r) % 4) + 1 if r % 3 == 0 else _fixed(r)),
                  fixture_rows(), _EARLY)
    checks["low-agreement inventory: H2 refuted, H1 and P7 withheld"] = (
        low["H2"]["verdict"] == "REFUTED" and low["H1"]["verdict"] == "WITHHELD"
        and low["P7"]["label"] == "NOT EVALUABLE ON THIS RUN")
    fifth = analyse(fixture_input(_fixed, h3_rows=(1,)), fixture_rows(), _EARLY)
    checks["one agreed fifth dependency: H3 refuted"] = fifth["H3"]["verdict"] == "REFUTED"
    scaling = analyse(fixture_input(_scaling), fixture_rows(), _EARLY)
    checks["scaling-class inventory: P7 refuted, H1 supported"] = (
        scaling["P7"]["label"] == "REFUTED" and scaling["H1"]["verdict"] == "SUPPORTED")
    late = analyse(fixture_input(_fixed), fixture_rows(), _LATE)
    none = analyse(fixture_input(_fixed), fixture_rows(), None)
    checks["engagement not before the first classification: P7 untested"] = (
        late["P7"]["label"] == UNTESTED and none["P7"]["label"] == UNTESTED
        and late["P7"]["counts_verdict"] == "SUPPORTED")
    thin = analyse(fixture_input(_fixed), fixture_rows(behaviour=range(1, 31)), _EARLY)
    checks["model-behaviour population below 40: P7 under-powered"] = thin["P7"]["label"] == "UNDER-POWERED"
    flip = analyse(fixture_input(_split), fixture_rows(self_vendor=[], exposed=(1, 2)), _EARLY)
    checks["verdict flips without the exposed rows: P7 inconclusive, the tie-break does not stand"] = (
        flip["P7"]["label"] == "INCONCLUSIVE" and flip["P7"]["tie_break_stands"] is False)
    wide = analyse(fixture_input(lambda r: 1, deployed_b=lambda r: None if 46 <= r <= 100 else r <= 110),
                   fixture_rows(behaviour=range(1, 101), self_vendor=[], exposed=()), _EARLY)
    checks["unresolved cell largest: that is the finding"] = (
        wide["P7"]["label"] == "UNRESOLVED IS THE LARGEST CATEGORY")
    joined = analyse(fixture_input(_fixed), fixture_rows(joined=((10, 11),)), _EARLY)
    cells = joined["P7"]["primary_cells"]["deployed"]
    checks["a technique whose rows carry two classes is unresolved in the technique count only"] = (
        cells["technique"]["unresolved"] == 1 and cells["deployment"]["unresolved"] == 0
        and joined["P7"]["label"] == "SUPPORTED" and joined["P7"]["turns_on_grouping"] is False)
    gone_input = fixture_input(_fixed)
    gone_input["retrieval"]["rows"]["5"]["status"] = "not_retrieved"
    gone_input["mechanisms"][4]["A"] = _fx_run(None, None)
    gone_input["mechanisms"][4]["B"] = _fx_run(None, None)
    gone = analyse(gone_input, fixture_rows(), _EARLY)
    checks["a row not retrieved inside the window is excluded from every count"] = (
        gone["excluded_from_every_count"]["not_retrieved"] == [5]
        and gone["H2"]["primary"]["N"] == 119 and gone["H2"]["verdict"] == "SUPPORTED")
    drift_input = fixture_input(_fixed)
    halted_a = _fx_run(None, None)
    halted_a.update({"status": "not classified: run halted (drift) before this mechanism was "
                               "complete", "drift_halted": True, "not_classified": True,
                     "reason": "not classified: run halted (drift) before this mechanism was "
                               "complete"})
    drift_input["mechanisms"][6]["A"] = halted_a
    drifted = analyse(drift_input, fixture_rows(), _EARLY)
    checks["a row the drift halt left unclassified in Run A is excluded from every count"] = (
        drifted["excluded_from_every_count"][
            "not_classified_because_the_drift_halt_stopped_the_run"] == [7]
        and drifted["excluded_from_every_count"]["number"] == 1
        and drifted["H2"]["primary"]["N"] == 119)
    other_input = fixture_input(_fixed)
    unclassified_a = _fx_run(None, None)
    unclassified_a.update({"status": "provider refused the request (HTTP 400)"})
    other_input["mechanisms"][6]["A"] = unclassified_a
    other = analyse(other_input, fixture_rows(), _EARLY)
    checks["a row left indeterminate for any other reason stays in every count"] = (
        other["excluded_from_every_count"]["number"] == 0 and other["H2"]["primary"]["N"] == 120
        and other["H2"]["primary"]["indeterminate_excluding_h3"] == 1)
    arm_thin = analyse(fixture_input(_fixed),
                       fixture_rows(behaviour=range(1, 46), self_vendor=[],
                                    exposed=tuple(range(1, 11))), _EARLY)
    checks["an arm below the P7 floor makes P7 under-powered: an arm of 35 with a primary of 45, "
           "and that arm is named"] = (
        arm_thin["P7"]["label"] == "UNDER-POWERED"
        and any(b.endswith("model_behaviour, 35") for b in arm_thin["P7"]["floor"]["below_floor"])
        and not any(b.startswith(PRIMARY + ":") for b in arm_thin["P7"]["floor"]["below_floor"])
        and min(a["model_behaviour"] for a in
                arm_thin["P7"]["floor"]["every_recomputation"].values()) == 35)
    checks["exact bounds: upper(0, 100) and lower(100, 100) in closed form"] = (
        abs(cp_upper(0, 100) - (1.0 - 0.05 ** (1.0 / 100))) < 1e-9
        and abs(cp_lower(100, 100) - 0.05 ** (1.0 / 100)) < 1e-9)
    checks["exact bounds: lower(k, n) equals 1 - upper(n - k, n)"] = (
        abs(cp_lower(22, 110) - (1.0 - cp_upper(88, 110))) < 1e-9)
    both = {"mechanisms": [
        {"row": 1,
         "A": {"q1_strength_varies_at_all": False, "q2_varies_with_capability_of_target": True},
         "B": {"q1_strength_varies_at_all": False, "q2_varies_with_capability_of_target": True}},
        {"row": 2,
         "A": {"q1_strength_varies_at_all": False, "q2_varies_with_capability_of_target": True},
         "B": {"q1_strength_varies_at_all": None, "q2_varies_with_capability_of_target": True}},
        {"row": 3,
         "A": {"q1_strength_varies_at_all": False, "q2_varies_with_capability_of_target": True},
         "B": {"q1_strength_varies_at_all": False, "q2_varies_with_capability_of_target": True}}]}
    checks["the fixed-and-capability diagnostic counts only rows both runs verified both ways, "
           "and only inside the row set given"] = (
        fixed_and_capability_rows(both, {1, 2}) == [1])

    def refused(input_, rows_):
        try:
            analyse(input_, rows_, _EARLY)
        except InputError:
            return True
        return False

    unstarted_input = fixture_input(_fixed)
    for m in unstarted_input["mechanisms"]:
        m["A"] = _fx_not_classified("not classified: the run could not start", "cannot_start")
    unstarted = analyse(unstarted_input, fixture_rows(), _EARLY)
    checks["a run that could not start leaves every row out of every count, never indeterminate, "
           "and nothing is evaluable"] = (
        unstarted["excluded_from_every_count"][
            "not_classified_because_a_run_could_not_start"] == list(INVENTORY_ROWS)
        and unstarted["excluded_from_every_count"]["number"] == 120
        and unstarted["H2"]["primary"]["N"] == 0 and unstarted["H2"]["verdict"] == "NOT EVALUABLE"
        and unstarted["H1"]["verdict"] == "NOT EVALUABLE")
    unusable_input = fixture_input(_fixed)
    unusable_input["mechanisms"][8]["B"] = _fx_not_classified("not classified: model output unusable",
                                                              "output_unusable")
    unusable_run = analyse(unusable_input, fixture_rows(), _EARLY)
    checks["a row whose reply carried no usable answer sheet in one run is excluded from every "
           "count, never counted indeterminate, and reported in the population's make-up"] = (
        unusable_run["excluded_from_every_count"][
            "not_classified_because_the_model_output_was_unusable"] == [9]
        and unusable_run["excluded_from_every_count"]["number"] == 1
        and unusable_run["H2"]["primary"]["N"] == 119
        and unusable_run["H2"]["primary"]["indeterminate_excluding_h3"] == 0
        and "1 not classified because the model output was unusable" in
        unusable_run["report_rows"]["carried_by_every_sentence"]["population_makeup"])

    def _class4_some(r):
        return 4 if r in (3, 13, 23, 33, 53, 63, 73, 83) else _fixed(r)

    four = analyse(fixture_input(_class4_some), fixture_rows(), _EARLY)
    h1_rows = [x for x in four["report_rows"]["rows"] if x["result"].startswith("H1")]
    checks["H1 support reads both conjuncts: no class-3 mechanism but 8 of 110 in class 4 is not "
           "supported, and the printed row names the share outside classes 1 and 2"] = (
        four["H1"]["verdict"] == "INCONCLUSIVE" and four["H1"]["stands"] is True
        and four["H1"]["primary"]["class3_upper"] < H1_THRESHOLD
        and four["H1"]["primary"]["outside_1_and_2_upper"] >= H1_THRESHOLD
        and len(h1_rows) == 1
        and "outside the static and capability-carried classes" in h1_rows[0]["sentence"])
    flagged = analyse(fixture_input(_fixed, self_vendor=_SELF_VENDOR), fixture_rows(), _EARLY)
    partial = fixture_input(_fixed, self_vendor=_SELF_VENDOR)
    del partial["mechanisms"][0]["A"]["self_vendor"]
    checks["the per-row self-vendor flags are read against the rows file: flags that match it are "
           "reported, and flags that differ from it, or cover only some rows, refuse the input"] = (
        flagged["rows_file"]["self_vendor_flags"] == {
            "carried": True, "rows_flagged": sorted(_SELF_VENDOR), "agrees_with_rows_file": True}
        and fixed["rows_file"]["self_vendor_flags"]["carried"] is False
        and refused(fixture_input(_fixed, self_vendor=[1]), fixture_rows())
        and refused(partial, fixture_rows()))
    ok = all(checks.values())
    print(json.dumps({"analysis": ANALYSIS_VERSION, "checks": checks,
                      "FIXTURE_GATE": "PASS" if ok else "FAIL"}, indent=1))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=ANALYSIS_VERSION)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input", help="run/output/analysis-input.json, written by the collector's merge")
    ap.add_argument("--unblind-token")
    ap.add_argument("--unblind-token-file")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.input:
        ap.error("--input is required")
    with open(a.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not data.get("fixture"):
        if not a.unblind_token_file or not a.unblind_token:
            sys.exit("BLINDNESS GUARD: real data refused without the sealed unblind token and "
                     "the path of the file that holds it.")
        with open(a.unblind_token_file, "r", encoding="utf-8") as f:
            sealed = f.read().strip()
        if not sealed or a.unblind_token != sealed:
            sys.exit("BLINDNESS GUARD: real data refused without the sealed unblind token.")
    try:
        with open(ROWS_FILE, "rb") as f:
            rows_bytes = f.read()
        rows_hash = hashlib.sha256(rows_bytes).hexdigest()
        if not data.get("rows_file_sha256") or data["rows_file_sha256"] != rows_hash:
            raise InputError("the population/technique/exposure map differs from the collector's map")
        if not isinstance(data.get("reg1509_engagement_omitted"), bool):
            raise InputError("the merged input lacks its recorded engagement-omission state")
        rf = load_rows_file(json.loads(rows_bytes.decode("utf-8")))
        engagement = data.get("reg1509_engagement") or None
        if engagement is not None and not isinstance(engagement, dict):
            raise InputError("reg1509_engagement is not an object")
        if engagement and engagement.get("recorded_utc") and not data["reg1509_engagement_omitted"]:
            _utc_key(engagement["recorded_utc"])
        result = analyse(data, rf, engagement)
    except InputError as e:
        print("REFUSED: %s" % e)
        return 2
    print(json.dumps({"input_sha256": sha256(a.input), "rows_file_sha256": rows_hash,
                      "rows_file_sha256_the_collector_flagged_from": data.get("rows_file_sha256"),
                      "result": result}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
