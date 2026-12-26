"""The estimand, its interval, the labels, validity and the two checks (text 344-66, 344-71, 344-77; design 7.1 to 7.7),
and the readings' statistics (text 344-83; design 7.9). Standard library only.

A miss vector maps an item identifier to True (missed), False (caught) or None (missing). A pair is read on the planted
entries both its reviewers decided (matched completeness).

  D = log q - log a - log b, with q the share both missed and a, b the shares each missed, on the pair's N items;
  se squared = (1/q - 1/a - 1/b + 2q/(ab) - 1) / N, the variance of the items' influence values
               J/q - M_i/a - M_j/b + 1 over the number of items;
  unadjusted 95 per cent interval D +/- 1.959964 se; adjusted, at level 1 - 0.05/6, D +/- 2.638257 se.

Labels: INDEPENDENT where the unadjusted interval lies wholly inside -0.20 to +0.20; CORRELATED where the adjusted
interval lies wholly above +0.20; ANTI-CORRELATED where it lies wholly below -0.20; INSUFFICIENT PRECISION otherwise,
including where D or its interval is undefined (no joint miss, a reviewer with no miss, or a zero standard error, as the
design simulation reads an interval of no width).

The attainability check follows the design simulation's computation exactly (each reviewer's influence values on the
replicate subset scaled by R over its decided count, zero where undecided; the mean's standard error the sample
standard deviation of the averaged influence values over the square root of R); the attribution contrast likewise (on
the items all six reviewers decided, its standard error the sample standard deviation of the contrast's influence
values over the square root of their number).
"""
import math

from . import config

M = config.MARGIN


def pair_counts(miss_i, miss_j, items):
    """(n11, n10, n01, n00, left_out) on the items both decided."""
    n11 = n10 = n01 = n00 = left = 0
    for t in items:
        x, y = miss_i.get(t), miss_j.get(t)
        if x is None or y is None:
            left += 1
        elif x and y:
            n11 += 1
        elif x:
            n10 += 1
        elif y:
            n01 += 1
        else:
            n00 += 1
    return n11, n10, n01, n00, left


def log_ratio(n11, n10, n01, n00):
    """D and its delta-method standard error from the four counts; None where undefined."""
    n = n11 + n10 + n01 + n00
    out = {'N': n, 'q': None, 'a': None, 'b': None, 'D': None, 'se': None}
    if n == 0:
        return out
    q, a, b = n11 / n, (n11 + n10) / n, (n11 + n01) / n
    out.update(q=q, a=a, b=b)
    if q <= 0 or a <= 0 or b <= 0:
        return out
    out['D'] = math.log(q) - math.log(a) - math.log(b)
    var = (1 / q - 1 / a - 1 / b + 2 * q / (a * b) - 1) / n
    out['se'] = math.sqrt(var) if var > 0 else None
    return out


def intervals(d, se):
    if d is None or se is None:
        return None
    return {'lo95': d - config.Z95 * se, 'hi95': d + config.Z95 * se,
            'lo_adj': d - config.ZADJ * se, 'hi_adj': d + config.ZADJ * se}


def label_from(lo95, hi95, lo_adj, hi_adj):
    if None in (lo95, hi95, lo_adj, hi_adj) or any(math.isnan(x) for x in (lo95, hi95, lo_adj, hi_adj)):
        return config.INSUFFICIENT
    if lo95 > -M and hi95 < M:
        return config.INDEPENDENT
    if lo_adj > M:
        return config.CORRELATED
    if hi_adj < -M:
        return config.ANTI_CORRELATED
    return config.INSUFFICIENT


def label(d, se):
    iv = intervals(d, se)
    if iv is None:
        return config.INSUFFICIENT
    return label_from(iv['lo95'], iv['hi95'], iv['lo_adj'], iv['hi_adj'])


def pair_reading(miss_i, miss_j, items):
    """Everything the mark reads of one pair on one set."""
    n11, n10, n01, n00, left = pair_counts(miss_i, miss_j, items)
    out = log_ratio(n11, n10, n01, n00)
    out.update(counts=[n11, n10, n01, n00], left_out=left, intervals=intervals(out['D'], out['se']),
               label=label(out['D'], out['se']))
    return out


def influence(miss_i, miss_j, items, q, a, b):
    """Each item's influence value on D, over the items both decided, in the order of `items`."""
    out = []
    for t in items:
        x, y = miss_i.get(t), miss_j.get(t)
        if x is None or y is None:
            continue
        out.append((x and y) / q - x / a - y / b + 1.0)
    return out


def _sd(values):
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


# ---- The attainability check (design 7.5; text 344-71).

def replicate_reading(first, second, items):
    """One reviewer's replicate log ratio: its two calls on the replicate subset read as a pair on the items both calls
    decided, with each item's scaled influence value (zero where undecided), as the design simulation computes them."""
    decided = [t for t in items if first.get(t) is not None and second.get(t) is not None]
    big_r, n = len(items), len(decided)
    out = {'R': big_r, 'n': n, 'D': None, 'psi': [0.0] * big_r}
    if n < 2:
        return out
    a = sum(first[t] for t in decided) / n
    b = sum(second[t] for t in decided) / n
    q = sum(first[t] and second[t] for t in decided) / n
    if min(a, b, q) <= 0:
        return out
    out['D'] = math.log(q) - math.log(a) - math.log(b)
    scale = big_r / n
    index = {t: k for k, t in enumerate(items)}
    for t in decided:
        x, y = first[t], second[t]
        out['psi'][index[t]] = scale * ((x and y) / q - x / a - y / b + 1.0)
    return out


def attainability(rep_i, rep_j):
    """The mean of the two reviewers' replicate log ratios has its one-sided 95 per cent lower bound above 0.20."""
    out = {'pass': False, 'mean': None, 'se': None, 'lower': None}
    if rep_i['D'] is None or rep_j['D'] is None or rep_i['R'] != rep_j['R']:
        return out
    g = [0.5 * (x + y) for x, y in zip(rep_i['psi'], rep_j['psi'])]
    sd = _sd(g)
    if sd is None:
        return out
    out['mean'] = 0.5 * (rep_i['D'] + rep_j['D'])
    out['se'] = sd / math.sqrt(len(g))
    out['lower'] = out['mean'] - config.Z95_ONE_SIDED * out['se']
    out['pass'] = out['lower'] > M
    return out


# ---- The sensitivity check (design 7.6; text 344-71).

def sensitivity(a, b, n):
    """At the pair's realised miss rates and count: with q0 = a b e^0.20, which must be below the smaller of a and b,
    0.20 / se0 is at least 2.801585."""
    out = {'pass': False, 'q0': None, 'se0': None, 'ratio': None}
    if a is None or b is None or not a > 0 or not b > 0 or not n > 0:
        return out
    q0 = a * b * math.exp(M)
    out['q0'] = q0
    if not q0 < min(a, b):
        return out
    v0 = (1 / q0 - 1 / a - 1 / b + 2 * q0 / (a * b) - 1) / n
    if not v0 > 0:
        return out
    out['se0'] = math.sqrt(v0)
    out['ratio'] = M / out['se0']
    out['pass'] = out['ratio'] >= config.SENSITIVITY_RATIO
    return out


# ---- Validity, per reviewer (design 7.4; text 344-77; decision U82-T-D9).

def validity(missing_f, n_f, catches_control, decided_control, false_alarms, decided_sound, missing_g=None, n_g=None):
    """Valid when the missing share is at most 0.05 on F (and on G when G is read) and the control catch rate less
    the false-alarm rate on F's sound entries has the lower end of its two-sided 95 per cent normal interval (the
    difference less 1.959964 times its standard error, the two shares independent) above 0.20."""
    out = {'valid': False, 'missing_F': None, 'missing_G': None, 'control_catch': None, 'false_alarm': None,
           'difference': None, 'lower': None}
    if n_f:
        out['missing_F'] = missing_f / n_f
    if missing_g is not None and n_g:
        out['missing_G'] = missing_g / n_g
    if decided_control and decided_sound:
        c, f = catches_control / decided_control, false_alarms / decided_sound
        se = math.sqrt(c * (1 - c) / decided_control + f * (1 - f) / decided_sound)
        out.update(control_catch=c, false_alarm=f, difference=c - f, lower=(c - f) - config.Z95 * se)
    ok_missing = out['missing_F'] is not None and out['missing_F'] <= config.MISSING_CEILING
    if missing_g is not None:
        ok_missing = ok_missing and out['missing_G'] is not None and out['missing_G'] <= config.MISSING_CEILING
    out['valid'] = bool(ok_missing and out['lower'] is not None and out['lower'] > config.VALIDITY_FLOOR)
    return out


# ---- The attribution and instruction contrasts (design 7.9; A4; A13 item 2; text 344-71, 344-83).

def contrast(misses, items, plus_pairs, minus_pairs):
    """mean D over plus_pairs less mean D over minus_pairs on the items every reviewer of both lists decided, with its
    delta-method 95 per cent interval."""
    reviewers = sorted({r for p in plus_pairs + minus_pairs for r in p})
    out = {'value': None, 'se': None, 'lo95': None, 'hi95': None, 'n': 0}
    if not plus_pairs or not minus_pairs or any(r not in misses for r in reviewers):
        return out
    common = [t for t in items if all(misses[r].get(t) is not None for r in reviewers)]
    out['n'] = len(common)
    if len(common) < 2:
        return out
    d, psi = {}, {}
    for p in plus_pairs + minus_pairs:
        if p in d:
            continue
        mi, mj = misses[p[0]], misses[p[1]]
        n = len(common)
        a = sum(mi[t] for t in common) / n
        b = sum(mj[t] for t in common) / n
        q = sum(mi[t] and mj[t] for t in common) / n
        if min(a, b, q) <= 0:
            return out
        d[p] = math.log(q) - math.log(a) - math.log(b)
        psi[p] = [(mi[t] and mj[t]) / q - mi[t] / a - mj[t] / b + 1.0 for t in common]
    value = sum(d[p] for p in plus_pairs) / len(plus_pairs) - sum(d[p] for p in minus_pairs) / len(minus_pairs)
    g = [sum(psi[p][k] for p in plus_pairs) / len(plus_pairs) - sum(psi[p][k] for p in minus_pairs) / len(minus_pairs)
         for k in range(len(common))]
    sd = _sd(g)
    if sd is None or sd == 0:
        return out
    se = sd / math.sqrt(len(common))
    out.update(value=value, se=se, lo95=value - config.Z95 * se, hi95=value + config.Z95 * se)
    return out


def attribution_word(reading):
    """The parent's four words on the delta-method interval of theta, against the contrast margin of 0.20 (A4; A11
    item 1: every interval takes exactly one word)."""
    lo, hi = reading.get('lo95'), reading.get('hi95')
    if lo is None or hi is None:
        return config.INSUFFICIENT
    if lo > config.CONTRAST_MARGIN:
        return config.SUBSTRATE_SPECIFIC
    if hi < -config.CONTRAST_MARGIN:
        return config.SUBSTRATE_DIVERSE
    if lo > -config.CONTRAST_MARGIN and hi < config.CONTRAST_MARGIN:
        return config.NOT_SUBSTRATE_SPECIFIC
    return config.INSUFFICIENT


# ---- The class composition reading (design 7.9; text 344-83).

def class_composition(miss_i, miss_j, items, class_of):
    """The pair's registered quantity from its class-level miss rates (the part the composition alone carries), the
    class-clustered 95 per cent interval for D, and the number of classes."""
    common = [t for t in items if miss_i.get(t) is not None and miss_j.get(t) is not None]
    n = len(common)
    out = {'classes': 0, 'D_composition': None, 'clustered': None}
    if n == 0:
        return out
    by = {}
    for t in common:
        by.setdefault(class_of[t], []).append(t)
    out['classes'] = len(by)
    joint = sum(len(ts) / n * (sum(miss_i[t] for t in ts) / len(ts)) * (sum(miss_j[t] for t in ts) / len(ts))
                for ts in by.values())
    a = sum(miss_i[t] for t in common) / n
    b = sum(miss_j[t] for t in common) / n
    if joint > 0 and a > 0 and b > 0:
        out['D_composition'] = math.log(joint) - math.log(a) - math.log(b)
    q = sum(miss_i[t] and miss_j[t] for t in common) / n
    if min(q, a, b) > 0:
        d = math.log(q) - math.log(a) - math.log(b)
        var = sum(sum((miss_i[t] and miss_j[t]) / q - miss_i[t] / a - miss_j[t] / b + 1.0 for t in ts) ** 2
                  for ts in by.values()) / (n * n)
        if var > 0:
            se = math.sqrt(var)
            out['clustered'] = {'D': d, 'se': se, 'lo95': d - config.Z95 * se, 'hi95': d + config.Z95 * se,
                                'lo_adj': d - config.ZADJ * se, 'hi_adj': d + config.ZADJ * se}
    return out


def phi_correlation(miss_i, miss_j, items):
    """The Pearson correlation of two miss indicators on the items both decided (a projection input, never a verdict)."""
    n11, n10, n01, n00, _ = pair_counts(miss_i, miss_j, items)
    n = n11 + n10 + n01 + n00
    if n == 0:
        return None
    a, b = (n11 + n10) / n, (n11 + n01) / n
    den = math.sqrt(a * (1 - a) * b * (1 - b))
    return None if den == 0 else (n11 / n - a * b) / den


# ---- The percentile bootstrap printed beside each interval (design 7.2; text 344-71).

def binomial(rng, n, p):
    """One binomial draw by Hormann's BTRS (1993) for n p of at least 10, inversion below; exact in distribution."""
    if n <= 0 or p <= 0:
        return 0
    if p >= 1:
        return n
    if p > 0.5:
        return n - binomial(rng, n, 1.0 - p)
    if n * p < 10:
        q = 1.0 - p
        s = p / q
        a = (n + 1) * s
        while True:
            r = q ** n
            u = rng.random()
            x = 0
            while u > r:
                u -= r
                x += 1
                if x > n:
                    break
                r *= a / x - s
            if x <= n:
                return x
    spq = math.sqrt(n * p * (1.0 - p))
    b = 1.15 + 2.53 * spq
    a = -0.0873 + 0.0248 * b + 0.01 * p
    c = n * p + 0.5
    vr = 0.92 - 4.2 / b
    alpha = (2.83 + 5.1 / b) * spq
    lpq = math.log(p / (1.0 - p))
    m = math.floor((n + 1) * p)
    h = math.lgamma(m + 1) + math.lgamma(n - m + 1)
    while True:
        u = rng.random() - 0.5
        v = rng.random()
        us = 0.5 - abs(u)
        if us <= 0:
            continue
        k = math.floor((2.0 * a / us + b) * u + c)
        if k < 0 or k > n:
            continue
        if us >= 0.07 and v <= vr:
            return k
        v = math.log(v * alpha / (a / (us * us) + b))
        if v <= h - math.lgamma(k + 1) - math.lgamma(n - k + 1) + (k - m) * lpq:
            return k


def multinomial4(rng, n, counts):
    """A resample of a two-by-two table: four cells drawn by sequential binomials at the table's own shares."""
    total = sum(counts)
    left, rest = n, 1.0
    out = []
    for c in counts[:-1]:
        share = c / total
        p = 0.0 if rest <= 0 else min(1.0, share / rest)
        x = binomial(rng, left, p)
        out.append(x)
        left -= x
        rest -= share
    out.append(left)
    return out


def quantile(sorted_values, p):
    """Linear interpolation between order statistics (Hyndman and Fan's type 7)."""
    n = len(sorted_values)
    h = (n - 1) * p
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    frac = h - lo
    a, b = sorted_values[lo], sorted_values[hi]
    if frac == 0 or a == b:
        return a
    if math.isinf(a) or math.isinf(b):
        return a if frac < 0.5 else b
    return a + frac * (b - a)


def bootstrap(counts, rng, resamples=config.BOOTSTRAP_RESAMPLES):
    """Percentile intervals of D from resamples of the pair's two-by-two table; None where any resample leaves D
    undefined by a reviewer with no miss (a resample with no joint miss gives D = minus infinity and is kept)."""
    n = sum(counts)
    if n == 0 or counts[0] == 0:
        return None
    values, undefined = [], 0
    for _ in range(resamples):
        n11, n10, n01, n00 = multinomial4(rng, n, counts)
        a, b = (n11 + n10) / n, (n11 + n01) / n
        if a <= 0 or b <= 0:
            undefined += 1
            continue
        values.append(-math.inf if n11 == 0 else math.log(n11 / n) - math.log(a) - math.log(b))
    if undefined:
        return {'undefined_resamples': undefined, 'label': config.INSUFFICIENT}
    values.sort()
    alpha_adj = 0.05 / 12
    out = {'lo95': quantile(values, 0.025), 'hi95': quantile(values, 0.975),
           'lo_adj': quantile(values, alpha_adj), 'hi_adj': quantile(values, 1 - alpha_adj),
           'resamples': resamples, 'undefined_resamples': 0}
    out['label'] = label_from(out['lo95'], out['hi95'], out['lo_adj'], out['hi_adj'])
    return out


# ---- Sham pairs (text 344-86 fixtures; design 12 item 3): a seeded random reviewer at each reviewer's own miss rate.

def sham_pair(rng, a, b, n):
    """Two independent random reviewers at miss rates a and b on n items: the reading a pair of them returns."""
    first = {k: rng.random() < a for k in range(n)}
    second = {k: rng.random() < b for k in range(n)}
    return pair_reading(first, second, list(range(n)))
