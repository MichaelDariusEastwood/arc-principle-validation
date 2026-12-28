#!/usr/bin/env python3
"""study-ac registered design sensitivity v1.1 (arithmetic; reproduces the registration tables
and the exact powers registered beside them).

Everything here is arithmetic and no experiment, verifiable from this file and nothing else, at
the sizes the registration tabulates. It prints four blocks.

The two tables the registration carries, the normal-approximation planning columns it prints
and calls planning approximations, each power to two decimals:

  1 class_distribution_table (H1), at N of 50, 80, 100 and 150:
      critical share = 0.10 + 1.645 * sqrt(0.10 * 0.90 / N); power against a true 0.20.
  2 decidability_table (H2), at N of 50, 80, 100 and 120:
      critical share = 0.80 + 1.645 * sqrt(0.80 * 0.20 / N); power against a true 0.90.

The exact powers the registration registers beside those tables, under the exact rules the
decisions use, at the same sizes and against the same alternatives:

  3 exact_class_distribution (H1, null 0.10, against a true 0.20), and
  4 exact_decidability (H2, null 0.80, against a true 0.90).

H1 is refuted where the exact one-sided lower bound on the share tested lies above 0.10, and H2
is supported only where the exact one-sided lower bound on agreement lies above 0.80: the
Clopper-Pearson bound at alpha 0.05 that the frozen analysis computes (cp_lower). That bound lies
above the null exactly where the count's upper tail under the null, P(X >= k), is below 0.05. So
critical_count is the least count k whose upper tail under the null is below 0.05, and power is
P(X >= critical_count) under the alternative (exact_row). Every tail is summed exactly in
rational arithmetic, and only the printed power is rounded, to three decimals. The figures are
0.556, 0.753, 0.871 and 0.963 at N of 50, 80, 100 and 150 for H1 (critical counts 10, 14, 16 and
22 rows in the share tested), and 0.616, 0.723, 0.876 and 0.910 at N of 50, 80, 100 and 120 for
H2 (critical counts 45, 71, 87 and 104 agreed rows): the exact powers the registration quotes
where the two arithmetics differ.

Nothing in this file is a decision: the registered decisions use the exact binomial tail, which
the frozen analysis computes and reports per hypothesis.

Run it twice in separate shells: the outputs must be identical, because nothing here derives
from a clock, a seed or a network. Pure standard library.
"""
import json
import math
from fractions import Fraction

ALPHA = Fraction("0.05")
H1_SIZES = (50, 80, 100, 150)
H2_SIZES = (50, 80, 100, 120)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))


def normal_row(n, null, alt, z=1.645):
    crit = null + z * math.sqrt(null * (1 - null) / n)
    power = 1 - phi((crit - alt) / math.sqrt(alt * (1 - alt) / n))
    return {"critical_share": round(crit, 3), "power": round(power, 2)}


def upper_tails(n, p):
    """P(X >= k) for X ~ Binomial(n, p), for every k from 0 to n + 1, summed
    exactly: p is a Fraction, and so is every tail."""
    tails = [Fraction(0)] * (n + 2)
    for k in range(n, -1, -1):
        tails[k] = tails[k + 1] + math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    return tails


def exact_row(n, null, alt):
    """The exact rule at N = n: critical_count is the least count whose upper
    tail under the null is below ALPHA, which is where the exact one-sided
    lower bound lies above the null; power is that count's upper tail under
    the alternative, rounded to three decimals only here, where it is
    printed."""
    under_null, under_alt = upper_tails(n, null), upper_tails(n, alt)
    k = min(k for k in range(n + 2) if under_null[k] < ALPHA)
    return {"critical_count": k, "power": float(round(under_alt[k], 3))}


if __name__ == "__main__":
    print(json.dumps({
        "class_distribution_table": {n: normal_row(n, 0.10, 0.20) for n in H1_SIZES},
        "decidability_table": {n: normal_row(n, 0.80, 0.90) for n in H2_SIZES},
        "exact_class_distribution": {n: exact_row(n, Fraction("0.10"), Fraction("0.20"))
                                     for n in H1_SIZES},
        "exact_decidability": {n: exact_row(n, Fraction("0.80"), Fraction("0.90"))
                               for n in H2_SIZES},
    }, indent=1))
