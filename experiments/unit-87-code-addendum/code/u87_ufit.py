#!/usr/bin/env python3
"""Unit 87's frozen fit of capability U (u87-ufit 1.0).

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). This file locates U, the size at which a ladder reading's success is one
half, exactly as the registered text sets the fit out. Written to the registered text (REGISTRATION-TEXT-draft38.md,
SHA-256 e5e16bb7...); the fitting rule is amendment 1's of the ladder check of 27 November 2026
(pm/research/T2-UNIT-87-LADDER-CHECK-2026-11-27, AMENDMENT-1.md 8b4ef3c480b0, code 6857bc4c101d), which line 186
registers. Pure Python, standard library only, floating point in IEEE double precision; no network; nothing written.

What the registered text requires of it, and where:
  line 186  "Capability U is the size at which success is one half, by a frozen two-parameter logistic fit of
            success on the logarithm of each task's own size, fitted by maximum likelihood with Newton's method. U is
            located only where four things hold. First, the data are not separated: some failed task lies at a
            strictly larger size than some passed task, and some passed task at a strictly larger size than some
            failed task, a comparison of whole numbers made before any fit. Second, the fit converges: Newton's
            method starts from both coefficients at nought; a full Newton step is halved, up to 30 times, only while
            it would lower the log-likelihood by more than 1e-9, and after the 30th halving the step is taken as it
            stands; and the fit has converged when the largest absolute component of the full step, before any
            halving, is below 1e-8, its coefficients those before that step; a step that cannot be formed, the
            information matrix not being positive definite, leaves the fit not converged; a fit not converged
            within 100 steps does not locate U. Third, its slope on log size is negative. Fourth, U lies within the
            ladder's sizes, 1 to 362. Otherwise U is not located."
            "A located U above a quarter of the ladder's top size, 90.5 operations, is outside the ladder's
            headroom and is not used"  (separated, fit, HEADROOM)
  line 184  the ladder: 18 rungs at 1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256 and 362
            operations, 36 tasks a rung, 648 in all  (RUNGS, ladder_sizes, rows_from_passes)
  line 305  "each ladder task's pass or fail on its hidden inputs, the fitted U and whether it could be located"
            (fit's result, as a JSON object)
  line 368  "A ladder fit that does not locate U, or that locates it above the headroom of 90.5 operations, at one
            checkpoint or both leaves that installation without a log rise"  (fit's "within headroom")
  RECORD_LAYOUT (second_calc_u87.py): "A string of passes is one character a task, 1 for a pass and 0 for a fail,
            in task order: 648 characters for a ladder reading"; a task's rung is "the whole part of the task's
            position divided by 36, plus one"  (rows_from_passes)

READINGS (each stated in FOR-T2-H.md):
  - The likelihood is summed over the ladder's distinct sizes in ascending order, each size with its number of
    tasks n and of passes k (the two rungs of size 1 pooled as 72 tasks), as the ladder check's code sums it. This is
    the same likelihood as a sum over tasks; only the order of the floating-point additions is fixed by it.
  - "within 100 steps": at most 100 iterations, each forming one full Newton step from the current coefficients;
    the fit has converged at the first iteration whose full step is below 1e-8, its coefficients those before that
    step, and otherwise each iteration takes its (possibly halved) step. This is the ladder check's loop exactly.
  - "positive definite": the information matrix's first diagonal element and its determinant are both finite and
    above nought (Sylvester's criterion for a symmetric 2 x 2 matrix); a full step with a component that is not
    finite also cannot be formed.
  - The halving loop: each of up to 30 trials compares the log-likelihood at the current trial step with the
    log-likelihood before the step less 1e-9; a fall by more than that halves the step; after 30 halvings the
    step, then 2 ** -30 of the full step, is taken without a further comparison.
  - U = exp(-a / c), for the fit logit p = a + c ln s. "Within the ladder's sizes, 1 to 362" is 1 <= U <= 362, and
    "above ... 90.5" is U > 90.5, compared in double precision; the second calculation compares ln U with a
    tolerance of 1e-6 (the ladder check's consequence 1), which is its own business.
  - A non-separated ladder needs at least one pass and one fail, so a reading with every task passed or every task
    failed is separated.

Command line (for a record's ladder readings; the orchestrator imports fit and rows_from_passes instead):
  python3 -I u87_ufit.py --passes <648 characters of 0 and 1>
prints the fit's result as one JSON object. Python 3.9 or later.
"""
from __future__ import print_function

import argparse
import json
import math
import sys

UFIT_VERSION = "u87-ufit 1.0"

RUNGS = (1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362)   # line 184
TASKS_PER_RUNG = 36                                                              # line 184
LADDER_TASKS = TASKS_PER_RUNG * len(RUNGS)                                       # 648
LADDER_MIN = 1                     # line 186: "U lies within the ladder's sizes, 1 to 362"
LADDER_MAX = 362
HEADROOM = 90.5                    # lines 186 and 368: a quarter of the ladder's top size
MAX_STEPS = 100                    # line 186
MAX_HALVINGS = 30                  # line 186
FALL = 1e-9                        # line 186 (amendment 1): halve only on a fall by more than this
TOLERANCE = 1e-8                   # line 186 (amendment 1): converged below this, on the full step

REASONS = ("located", "separated", "not converged", "slope not negative", "outside the ladder")


def ladder_sizes():
    """The 648 task sizes in task order (line 184; a task's rung is its position // 36 + 1, RECORD_LAYOUT)."""
    return [RUNGS[i // TASKS_PER_RUNG] for i in range(LADDER_TASKS)]


def rows_from_passes(passes, sizes=None):
    """A ladder reading's string of passes (RECORD_LAYOUT: one character a task, 1 a pass and 0 a fail, in task
    order) as rows (size, passed). sizes defaults to the ladder's 648; any other list of whole-number sizes of the
    same length may be given (the tests use it)."""
    if sizes is None:
        sizes = ladder_sizes()
    if not isinstance(passes, str) or len(passes) != len(sizes) or set(passes) - set("01"):
        raise ValueError("a string of passes holds one character, 0 or 1, for each of the %d tasks" % len(sizes))
    return [(sizes[i], passes[i] == "1") for i in range(len(sizes))]


def _check_rows(rows):
    out = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError("a row is (size, passed)")
        size, passed = row
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("a task's size is a whole number of operations of 1 or more")
        if not isinstance(passed, bool):
            raise ValueError("a task's result is True (passed) or False (failed)")
        out.append((size, passed))
    if not out:
        raise ValueError("a fit needs at least one task")
    return out


def separated(rows):
    """Line 186's first condition, on whole numbers, before any fit: the data are NOT separated where some failed
    task lies at a strictly larger size than some passed task, and some passed task at a strictly larger size than
    some failed task. Returns True where the data are separated (no finite fit exists)."""
    rows = _check_rows(rows)
    passed = [s for s, p in rows if p]
    failed = [s for s, p in rows if not p]
    if not passed or not failed:
        return True
    return not (max(failed) > min(passed) and max(passed) > min(failed))


def _grouped(rows):
    """(x = ln size, n tasks, k passes) for each distinct size, ascending."""
    counts = {}
    for size, passed in rows:
        n, k = counts.get(size, (0, 0))
        counts[size] = (n + 1, k + (1 if passed else 0))
    return [(math.log(size), counts[size][0], counts[size][1]) for size in sorted(counts)]


def _softplus(eta):
    """log(1 + exp(eta)), without overflow."""
    if eta > 0:
        return eta + math.log1p(math.exp(-eta))
    return math.log1p(math.exp(eta))


def _sigmoid(eta):
    if eta >= 0:
        return 1.0 / (1.0 + math.exp(-eta))
    e = math.exp(eta)
    return e / (1.0 + e)


def log_likelihood(a, c, groups):
    """The binomial log-likelihood of the fit logit p = a + c x, summed over the distinct sizes in ascending order
    (the constant binomial coefficients left out, as they move no step)."""
    total = 0.0
    for x, n, k in groups:
        eta = a + c * x
        total += k * eta - n * _softplus(eta)
    return total


def _newton_step(a, c, groups):
    """The full Newton step from (a, c), or None where it cannot be formed (line 186: the information matrix not
    positive definite, or a step that is not finite)."""
    g0 = g1 = h00 = h01 = h11 = 0.0
    for x, n, k in groups:
        p = _sigmoid(a + c * x)
        r = k - n * p
        w = n * p * (1.0 - p)
        g0 += r
        g1 += r * x
        h00 += w
        h01 += w * x
        h11 += w * x * x
    det = h00 * h11 - h01 * h01
    if not (math.isfinite(h00) and math.isfinite(det) and h00 > 0.0 and det > 0.0):
        return None
    da = (h11 * g0 - h01 * g1) / det
    dc = (h00 * g1 - h01 * g0) / det
    if not (math.isfinite(da) and math.isfinite(dc)):
        return None
    return da, dc


def step_length(trial, base, fall=FALL):
    """Line 186's halving rule for one full Newton step: the step's length t, starting at 1, is halved, up to 30
    times, only while trial(t) (the log-likelihood after the step at length t) would be below base (the
    log-likelihood before it) by more than fall; after the 30th halving the step is taken as it stands, without a
    further comparison. Returns (t, the number of halvings)."""
    t = 1.0
    halvings = 0
    for _h in range(MAX_HALVINGS):
        if trial(t) < base - fall:
            t /= 2.0
            halvings += 1
        else:
            break
    return t, halvings


def _u_of(a, c):
    """exp(-a / c), or None where the slope is nought or the size is beyond double precision's range (such a U is
    never within the ladder's sizes, so it is never located)."""
    if c == 0.0:
        return None
    ln_u = -a / c
    if not math.isfinite(ln_u) or abs(ln_u) > 700.0:
        return None
    return math.exp(ln_u)


def fit(rows, _tolerance=TOLERANCE, _fall=FALL):
    """Line 186's fit and location of U. rows: (size, passed) for every task of a reading (rows_from_passes for a
    ladder reading). Returns a JSON-ready dict:
      "located"          True where all four conditions hold
      "reason"           one of REASONS: located, separated, not converged, slope not negative, outside the ladder
      "U"                the fitted size at which success is one half (exp(-a / c)) where the fit converged with a
                         non-zero slope and the size is within double precision's range, else None; given also where
                         U is not located for its slope or its range, for the record's description, and never used
                         where "located" is false
      "within headroom"  True where U is located and at most 90.5 (lines 186, 368); False otherwise
      "a", "c"           the coefficients (intercept, slope on ln size) where the fit converged, else None
      "iterations"       the Newton iterations formed (1 to 100), 0 where separated
      "halvings"         the halvings taken over the whole fit
      "tasks", "passes"  the numbers of tasks and of passes
    _tolerance and _fall exist for the tests alone (to show the rule of the ladder check's run 1 failing)."""
    rows = _check_rows(rows)
    result = {
        "version": UFIT_VERSION,
        "located": False,
        "reason": None,
        "U": None,
        "within headroom": False,
        "a": None,
        "c": None,
        "iterations": 0,
        "halvings": 0,
        "tasks": len(rows),
        "passes": sum(1 for _s, p in rows if p),
    }
    if separated(rows):
        result["reason"] = "separated"
        return result
    groups = _grouped(rows)
    a = c = 0.0
    converged = False
    for iteration in range(1, MAX_STEPS + 1):
        result["iterations"] = iteration
        step = _newton_step(a, c, groups)
        if step is None:
            break                                   # a step that cannot be formed: not converged
        da, dc = step
        if max(abs(da), abs(dc)) < _tolerance:
            converged = True                        # the coefficients before that step
            break
        base = log_likelihood(a, c, groups)
        t, halvings = step_length(lambda t_: log_likelihood(a + t_ * da, c + t_ * dc, groups), base, _fall)
        result["halvings"] += halvings
        a += t * da
        c += t * dc
    if not converged:
        result["reason"] = "not converged"
        return result
    result["a"], result["c"] = a, c
    u = _u_of(a, c)
    result["U"] = u
    if not c < 0.0:
        result["reason"] = "slope not negative"
        return result
    if u is None or not (LADDER_MIN <= u <= LADDER_MAX):
        result["reason"] = "outside the ladder"
        return result
    result["located"] = True
    result["reason"] = "located"
    result["within headroom"] = u <= HEADROOM
    return result


def fit_passes(passes):
    """fit() on a ladder reading's string of passes (648 characters)."""
    return fit(rows_from_passes(passes))


def usable(result):
    """True where a fit's U is located and within the headroom (line 186: a located U above 90.5 'is not used')."""
    return bool(result.get("located")) and bool(result.get("within headroom"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Unit 87: the frozen fit of U on a ladder reading (line 186)")
    parser.add_argument("--passes", required=True, help="648 characters, 1 a pass and 0 a fail, in task order")
    args = parser.parse_args(argv)
    try:
        result = fit_passes(args.passes)
    except ValueError as e:
        print("refused: %s" % e, file=sys.stderr)
        return 4
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
