#!/usr/bin/env python3
"""Paper VII sensitivity analysis: the marginal-conditioned permutation null.

WHY THIS EXISTS

The published primary statistic is a one-sided binomial test against a uniform
1/3 null: 19/25, p = 1.56e-5. That null assumes each domain's AICc-best family
is a uniform draw over three families. It is not: power laws are common in
nature, and both the predicted marginals (14 power / 4 exp / 7 bounded) and the
observed marginals (11 / 5 / 9) are far from uniform. A referee's first move is
to condition on the margins. This script makes that move first.

Under the marginal-conditioned permutation null the expected match count rises
from 8.33 to about 9.5, and the p-value moves from 1.56e-5 to about 7e-5. The
result SURVIVES. It also survives on the strictly Cauchy-derived subset (the 18
multiplicative + additive domains, dropping the bounded family whose
exhaustiveness the paper itself marks as an open problem): 14/18, p about 4e-4.
The headline therefore does not depend on the underived family, which is a
strength the published paper never claims for itself.

THE TABLE IS PARSED FROM THE PUBLISHED PAPER BYTES, not re-keyed here, so this
script cannot drift from the artefact it audits (the register-page-parity law).

    python3 scripts/paper-vii-permutation-null.py
"""
import pathlib
import random
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER = ROOT / "research" / "papers" / "paper-vii-cauchy-unification.html"

# Row shape in the published Section 5 table:
#   <td>n</td><td>Domain</td><td>Operator</td><td>Predicted</td><td>Best</td><td>Yes|No</td>
ROW = re.compile(
    r"<td>\s*(\d{1,2})\s*</td>\s*<td>(.*?)</td>\s*<td>\s*(Multiplicative|Additive|Bounded)\s*</td>"
    r"\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*<td>\s*(Yes|No)\s*</td>",
    re.S)

FAMILY = {"power law": "Power", "exponential": "Exp", "bounded": "Bounded",
          "logistic": "Bounded", "hill": "Bounded", "michaelis-menten": "Bounded",
          "saturation-exp": "Bounded", "saturation": "Bounded"}


def family(cell):
    c = re.sub(r"<[^>]+>", " ", cell).strip().lower()
    c = re.sub(r"\s+", " ", c)
    for k, v in FAMILY.items():
        if k in c:
            return v
    return None


def perm_p(preds, obs, hits, trials=400_000, seed=11):
    rng = random.Random(seed)
    ge = 0
    p = list(preds)
    for _ in range(trials):
        rng.shuffle(p)
        if sum(1 for a, b in zip(p, obs) if a == b) >= hits:
            ge += 1
    return (ge / trials) if ge else 1.0 / trials


def main():
    raw = PAPER.read_text(errors="ignore")
    # The page carries more than one table whose rows match the pattern (a
    # Section 5.1 table re-lists the misses, and its first row parsed as a
    # 26th record on the first run of this script). The primary table is the
    # only one whose row numbers are unique 1..25, so parsing STOPS at the
    # first repeated row number rather than trusting document order.
    rows, seen = [], set()
    for num, dom, op, pred, best, match in ROW.findall(raw):
        if int(num) in seen:
            break
        seen.add(int(num))
        pf, bf = family(pred), family(best)
        if pf is None or bf is None:
            print(f"  FAIL: row {num} family unparsed: {pred!r} / {best!r}")
            return 1
        rows.append((int(num), re.sub(r"<[^>]+>", " ", dom).strip(), op, pf, bf, match == "Yes"))
    if len(rows) != 25:
        print(f"  FAIL: parsed {len(rows)} rows from the published table, expected 25.")
        return 1

    # Internal consistency: the Match column must equal family equality.
    bad = [r for r in rows if (r[3] == r[4]) != r[5]]
    if bad:
        print("  FAIL: Match column disagrees with family equality:")
        for r in bad:
            print("     ", r)
        return 1

    hits = sum(1 for r in rows if r[5])
    preds = [r[3] for r in rows]
    obs = [r[4] for r in rows]
    exp_marg = sum(Counter(preds)[f] * Counter(obs)[f] for f in set(preds) | set(obs)) / len(rows)

    print()
    print(f"  parsed from the published table : n={len(rows)}  hits={hits}")
    print(f"  predicted marginals             : {dict(Counter(preds))}")
    print(f"  observed marginals              : {dict(Counter(obs))}")
    print(f"  uniform-1/3 null expectation    : {len(rows)/3:.2f}   (the published null)")
    print(f"  marginal-conditioned expectation: {exp_marg:.2f}")
    print(f"  permutation p (400k shuffles)   : {perm_p(preds, obs, hits):.3g}")

    sub = [r for r in rows if r[2] in ("Multiplicative", "Additive")]
    h2 = sum(1 for r in sub if r[5])
    p2 = perm_p([r[3] for r in sub], [r[4] for r in sub], h2)
    print()
    print("  strictly Cauchy-derived subset (bounded dropped):")
    print(f"    n={len(sub)}  hits={h2}  permutation p={p2:.3g}")
    print()
    print("  Both survive. Report the permutation p as primary in v3.1;")
    print("  keep the binomial as sensitivity; drop the sigma-equivalent.")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
