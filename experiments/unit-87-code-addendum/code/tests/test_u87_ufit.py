#!/usr/bin/env python3
"""Tests of u87_ufit (pass H): line 186's fit of U on made-up ladders. Standard library only; no study data.

Synthetic ladders are drawn with the standard library's random.Random under fixed seeds: these are test fixtures
on made-up numbers, never a draw of the study (line 221 governs the study's draws, not a test's)."""
import hashlib
import io
import json
import math
import os
import random
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

import u87_ufit as uf  # noqa: E402

REPO = os.path.abspath(os.path.join(CODE, "..", "..", "..", ".."))
LADDER_CHECK = os.path.join(REPO, "pm", "research", "T2-UNIT-87-LADDER-CHECK-2026-11-27", "results-run2.json")
SIZES = uf.ladder_sizes()


def rng_for(text):
    return random.Random(int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"))


def draw_ladder(rng, U, b):
    """One synthetic ladder in the ladder check's world: a task of size s passes with probability
    1 / (1 + exp(b (ln s - ln U))), independently."""
    rows = []
    for s in SIZES:
        p = 1.0 / (1.0 + math.exp(b * (math.log(s) - math.log(U))))
        rows.append((s, rng.random() < p))
    return rows


def independent_fit(rows):
    """An independent maximum-likelihood fit, by another method: for each slope c, the intercept a solves the
    score equation sum(k - n p) = 0 by bisection; the profile log-likelihood is then maximised over c by golden
    section on a bracket found by expansion. Returns (a, c)."""
    groups = uf._grouped(rows)

    def a_for(c):
        lo, hi = -200.0, 200.0
        for _ in range(200):
            mid = (lo + hi) / 2.0
            score = sum(k - n * uf._sigmoid(mid + c * x) for x, n, k in groups)
            if score > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    def prof(c):
        return uf.log_likelihood(a_for(c), c, groups)

    lo, hi = -60.0, 10.0
    g = (math.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = prof(x1), prof(x2)
    for _ in range(200):
        if f1 > f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = prof(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = prof(x2)
    c = (lo + hi) / 2.0
    return a_for(c), c


class TestShapes(unittest.TestCase):

    def test_rungs_match_the_curriculum(self):
        import u87_curriculum
        self.assertEqual(uf.RUNGS, u87_curriculum.RUNGS)
        self.assertEqual(len(SIZES), 648)
        self.assertEqual(SIZES[:72], [1] * 72)
        self.assertEqual(SIZES[-1], 362)
        self.assertEqual(SIZES[36 * 5], 6)            # task 180 is on rung 6 (position // 36 + 1)

    def test_rows_from_passes(self):
        rows = uf.rows_from_passes("1" * 300 + "0" * 348)
        self.assertEqual(len(rows), 648)
        self.assertEqual(rows[0], (1, True))
        self.assertEqual(rows[-1], (362, False))
        for bad in ("1" * 647, "2" * 648, 5, "1" * 649):
            with self.assertRaises(ValueError):
                uf.rows_from_passes(bad)

    def test_rows_refused(self):
        for bad in ([], [(0, True)], [(1.5, True)], [(True, True)], [(2, 1)], [(2,)]):
            with self.assertRaises(ValueError):
                uf.fit(bad)


class TestSeparation(unittest.TestCase):

    def test_all_pass_or_all_fail_is_separated(self):
        self.assertTrue(uf.separated([(s, True) for s in SIZES]))
        self.assertTrue(uf.separated([(s, False) for s in SIZES]))
        r = uf.fit([(s, True) for s in SIZES])
        self.assertEqual(r["reason"], "separated")
        self.assertFalse(r["located"])
        self.assertEqual(r["iterations"], 0)

    def test_step_is_separated(self):
        rows = [(s, s <= 16) for s in SIZES]
        self.assertTrue(uf.separated(rows))
        # a tie at one size is not an overlap: passes and fails both at 16, nothing beyond on the wrong side
        rows = [(s, s < 16) for s in SIZES]
        rows[SIZES.index(16)] = (16, True)
        self.assertTrue(uf.separated(rows))

    def test_one_overlap_each_way_is_not_separated(self):
        rows = [(s, s <= 16) for s in SIZES]
        self.assertTrue(uf.separated(rows))
        i = SIZES.index(4)
        rows[i] = (4, False)          # a fail below a pass: fails above passes already, so the data overlap
        self.assertFalse(uf.separated(rows))
        self.assertTrue(uf.fit(rows)["located"])

    def test_both_directions_needed(self):
        # some fail above some pass, but no pass above any fail: separated
        rows = [(1, True), (2, True), (3, False), (4, False)]
        self.assertTrue(uf.separated(rows))
        rows = [(1, True), (2, False), (3, True), (4, False)]
        self.assertFalse(uf.separated(rows))


class TestFit(unittest.TestCase):

    def test_expected_counts_recover_U(self):
        for U, b in ((8.0, 2.0), (23.0, 1.0), (45.0, 1.5)):
            rows = []
            for s in sorted(set(SIZES)):
                n = 36 * SIZES.count(s)
                p = 1.0 / (1.0 + math.exp(b * (math.log(s) - math.log(U))))
                k = int(round(n * p))
                rows += [(s, True)] * k + [(s, False)] * (n - k)
            r = uf.fit(rows)
            self.assertTrue(r["located"], r)
            self.assertLess(abs(math.log(r["U"]) - math.log(U)), 0.05, (U, b, r))
            self.assertLess(abs(-r["c"] - b), 0.2 * b, (U, b, r))

    def test_against_an_independent_fit(self):
        rng = rng_for("u87-ufit-test|independent")
        compared = 0
        for t in range(40):
            U = math.sqrt(2) ** rng.randrange(0, 15)
            b = (0.5, 1.0, 2.0, 4.0)[t % 4]
            rows = draw_ladder(rng, U, b)
            r = uf.fit(rows)
            if r["reason"] in ("separated",):
                continue
            a2, c2 = independent_fit(rows)
            self.assertEqual(r["reason"] in ("located", "outside the ladder", "slope not negative"), True, r)
            self.assertLess(abs(r["a"] - a2), 1e-6 * max(1.0, abs(a2)), (r, a2, c2))
            self.assertLess(abs(r["c"] - c2), 1e-6 * max(1.0, abs(c2)), (r, a2, c2))
            if r["U"] is not None:
                self.assertLess(abs(math.log(r["U"]) - (-a2 / c2)), 1e-6)
            compared += 1
        self.assertGreater(compared, 30)

    def test_halving_rule(self):
        # a step that lowers the log-likelihood for t above 0.1 is halved to 1/16
        t, h = uf.step_length(lambda t_: -1.0 if t_ > 0.1 else 0.0, 0.0)
        self.assertEqual((t, h), (1.0 / 16, 4))
        # a fall of exactly 1e-9 or less is not a fall that halves
        self.assertEqual(uf.step_length(lambda t_: -1e-9, 0.0), (1.0, 0))
        self.assertEqual(uf.step_length(lambda t_: -1.5e-9, 0.0), (0.5 ** 30, 30))
        # always falling: thirty halvings, then the step is taken as it stands, with no 31st comparison
        calls = []

        def falling(t_):
            calls.append(t_)
            return -10.0
        self.assertEqual(uf.step_length(falling, 0.0), (0.5 ** 30, 30))
        self.assertEqual(len(calls), 30)
        self.assertEqual(calls[-1], 0.5 ** 29)

    def test_fit_never_lowers_the_likelihood(self):
        rng = rng_for("u87-ufit-test|monotone")
        for _ in range(40):
            rows = draw_ladder(rng, 4.0, 8.0)
            r = uf.fit(rows)
            if r["reason"] == "separated":
                continue
            self.assertEqual(r["reason"], "located", r)
            groups = uf._grouped(rows)
            self.assertGreaterEqual(uf.log_likelihood(r["a"], r["c"], groups) + 1e-9,
                                    uf.log_likelihood(0.0, 0.0, groups))

    def test_extreme_coefficients_do_not_overflow(self):
        rows = [(1, False), (362, True), (362, False), (1, True)] + [(362, True)] * 5
        r = uf.fit(rows)
        self.assertIn(r["reason"], uf.REASONS)
        json.dumps(r, allow_nan=False)

    def test_amendment_rule_converges_where_run_1_rule_did_not(self):
        """The ladder check's run 1 (halve on any fall; converge below 1e-12) failed in 30.1 per cent of ladders at
        U = 64, b = 2; amendment 1's rule, which line 186 registers, converged in all of them."""
        rng = rng_for("u87-ufit-test|run1-vs-amendment")
        ours = old = 0
        for _ in range(150):
            rows = draw_ladder(rng, 64.0, 2.0)
            if uf.separated(rows):
                continue
            ours += uf.fit(rows)["reason"] == "not converged"
            old += uf.fit(rows, _tolerance=1e-12, _fall=0.0)["reason"] == "not converged"
        self.assertEqual(ours, 0)
        self.assertGreater(old, 5)

    def test_slope_not_negative(self):
        # success rising with size, overlapping both ways
        rows = []
        for s in sorted(set(SIZES)):
            n = 36 * SIZES.count(s)
            k = int(round(n * (0.1 + 0.8 * math.log(s) / math.log(362))))
            rows += [(s, True)] * k + [(s, False)] * (n - k)
        r = uf.fit(rows)
        self.assertEqual(r["reason"], "slope not negative")
        self.assertFalse(r["located"])
        self.assertGreater(r["c"], 0)

    def test_outside_the_ladder(self):
        # success below one half at every size, falling slowly: U below 1
        rows = []
        for s in sorted(set(SIZES)):
            n = 36 * SIZES.count(s)
            k = max(1, int(round(n * 0.3 / (1.0 + math.log(s)))))
            rows += [(s, True)] * k + [(s, False)] * (n - k)
        r = uf.fit(rows)
        self.assertEqual(r["reason"], "outside the ladder", r)
        self.assertLess(r["U"], 1.0)
        self.assertFalse(r["located"])
        self.assertFalse(r["within headroom"])
        self.assertFalse(uf.usable(r))

    def test_headroom(self):
        for U, within in ((60.0, True), (150.0, False)):
            rows = []
            for s in sorted(set(SIZES)):
                n = 36 * SIZES.count(s)
                k = int(round(n / (1.0 + math.exp(2.0 * (math.log(s) - math.log(U))))))
                rows += [(s, True)] * k + [(s, False)] * (n - k)
            r = uf.fit(rows)
            self.assertTrue(r["located"])
            self.assertEqual(r["within headroom"], within, r)
            self.assertEqual(uf.usable(r), within)

    def test_step_not_formed(self):
        self.assertIsNone(uf._newton_step(0.0, 0.0, [(math.log(4.0), 36, 10)]))   # one size: singular
        self.assertIsNotNone(uf._newton_step(0.0, 0.0, [(0.0, 36, 10), (math.log(4.0), 36, 5)]))

    def test_deterministic_and_order_free(self):
        rng = rng_for("u87-ufit-test|order")
        rows = draw_ladder(rng, 16.0, 2.0)
        r1 = uf.fit(rows)
        shuffled = list(rows)
        random.Random(7).shuffle(shuffled)
        r2 = uf.fit(shuffled)
        self.assertEqual(r1, r2)
        self.assertEqual(json.loads(json.dumps(r1)), r1)

    def test_command_line(self):
        rng = rng_for("u87-ufit-test|cli")
        passes = "".join("1" if p else "0" for _s, p in draw_ladder(rng, 16.0, 2.0))
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(uf.main(["--passes", passes]), 0)
        self.assertEqual(json.loads(buf.getvalue()), json.loads(json.dumps(uf.fit_passes(passes))))
        self.assertEqual(uf.main(["--passes", "12"]), 4)


class TestReproducesTheLadderCheck(unittest.TestCase):
    """The ladder check's located rates (results-run2.json, 846919411a87, 4,000 ladders a cell under amendment 1's
    rule) reproduced on fresh synthetic draws, in cells where the rates lie strictly between nought and one. The
    ladder check counted a fit 'located' where it converged with a negative slope, without line 186's fourth
    condition (U within 1 to 362), and 'within headroom' where also U <= 90.5; both are recomputed here in its
    sense, and the registered 'located' beside them."""

    CELLS = ((2.828, 16.0), (8.0, 16.0), (1.414, 8.0), (64.0, 0.25), (90.51, 1.0), (128.0, 0.5))
    REPS = 700

    def test_cells(self):
        if not os.path.exists(LADDER_CHECK):
            self.skipTest("the ladder check's results are not in this checkout")
        with open(LADDER_CHECK, "rb") as f:
            raw = f.read()
        self.assertEqual(hashlib.sha256(raw).hexdigest()[:12], "846919411a87")
        worlds = json.loads(raw.decode("utf-8"))["worlds"]
        for U_round, b in self.CELLS:
            ref = [w for w in worlds if abs(w["U"] - U_round) < 0.01 and w["b"] == b]
            self.assertEqual(len(ref), 1)
            ref = ref[0]
            rng = rng_for("u87-ufit-test|cell|%r|%r" % (U_round, b))
            sep = conv_neg = within = nc = 0
            for _ in range(self.REPS):
                rows = draw_ladder(rng, ref["U"], b)
                r = uf.fit(rows)
                if r["reason"] == "separated":
                    sep += 1
                    continue
                if r["reason"] == "not converged":
                    nc += 1
                    continue
                if r["c"] < 0:
                    conv_neg += 1
                    within += math.exp(-r["a"] / r["c"]) <= uf.HEADROOM
                if r["located"]:
                    self.assertTrue(1 <= r["U"] <= 362)
            self.assertEqual(nc, 0)
            for name, got in (("separated", sep), ("located", conv_neg), ("located_within_headroom", within)):
                p = ref[name]
                se = math.sqrt(max(p * (1 - p), 1e-4) * (1.0 / self.REPS + 1.0 / ref["reps"]))
                self.assertLess(abs(got / float(self.REPS) - p), 4.5 * se + 0.005,
                                (U_round, b, name, got / float(self.REPS), p))


class TestText(unittest.TestCase):

    def test_no_en_or_em_dash(self):
        for path in (os.path.join(CODE, "u87_ufit.py"), os.path.abspath(__file__)):
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


if __name__ == "__main__":
    unittest.main()
