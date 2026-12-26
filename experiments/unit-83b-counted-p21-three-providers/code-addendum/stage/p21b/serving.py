"""Claude Sonnet 5.5's serving-stability condition (field 344-77, Inference criteria) and the chi-square distribution.

The condition, on Claude Sonnet 5.5 alone, is read at every look over its pairs and anchor replies read so far, and it
fails where either of two things holds (344-77):
  First, the mean of its pairs' D, or of their level, differs between its segments, each by a chi-square test of equal
  means at 0.01: the sum over the segments read of each segment's pair count times the square of its mean's difference
  from the pair-weighted mean of all of them, over the within-segment variance pooled across the segments, each
  segment's sample variance weighted by its pair count less one, on the number of segments read less one degrees of
  freedom.
  Second, its anchors' catch rate on the planted monitor anchor, or their repair rate on the planted corrector anchor,
  each the share of usable first replies, differs from the same rate in the reference admission records on that
  request (its 400 and 200 sends), by a two-sided two-sample test of proportions at 0.01: the difference over its
  standard error with the two samples pooled, against the normal distribution; where the pooled share is 0 or 1, the two
  shares are equal and the test passes.
The four statistics are printed beside the mark (344-77, 344-83). Two readings the text leaves to the code are listed in
OPEN-CHOICES.md (O11): a test on one segment, with no degrees of freedom, passes; a pooled within-segment variance of
zero passes where every segment's mean is equal and fails where they differ.
"""
import math

from p21lane import stats


def gamma_q(a, x):
    """The regularised upper incomplete gamma function Q(a, x), by its series where x < a + 1 and by its continued
    fraction (the modified Lentz method) elsewhere."""
    if a <= 0 or x < 0:
        raise ValueError('Q(a, x) needs a > 0 and x >= 0')
    if x == 0:
        return 1.0
    front = math.exp(-x + a * math.log(x) - math.lgamma(a))
    if x < a + 1.0:
        term = total = 1.0 / a
        n = a
        for _ in range(100000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-16:
                return max(0.0, 1.0 - total * front)
        raise ArithmeticError('the gamma series did not converge')
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-16:
            return min(1.0, front * h)
    raise ArithmeticError('the gamma continued fraction did not converge')


def chi2_sf(x, df):
    """The upper tail of the chi-square distribution on df degrees of freedom."""
    if df <= 0:
        raise ValueError('degrees of freedom must be positive')
    return gamma_q(df / 2.0, max(0.0, x) / 2.0)


def equal_means(groups, alpha):
    """The chi-square test of equal means across segments, exactly as 344-77 words it. `groups` is a list of lists of
    pair values, one list a segment read."""
    groups = [list(g) for g in groups if g]
    out = {'segments': len(groups), 'counts': [len(g) for g in groups]}
    if len(groups) < 2:
        out.update(statistic=None, df=0, p=None, passed=True, note='one segment read: no test')
        return out
    total = sum(len(g) for g in groups)
    grand = math.fsum(math.fsum(g) for g in groups) / total
    means = [math.fsum(g) / len(g) for g in groups]
    weights = [len(g) - 1 for g in groups]
    variances = [stats.sample_variance(g) if len(g) > 1 else 0.0 for g in groups]
    pooled = math.fsum(w * v for w, v in zip(weights, variances)) / sum(weights) if sum(weights) > 0 else 0.0
    spread = math.fsum(len(g) * (m - grand) ** 2 for g, m in zip(groups, means))
    df = len(groups) - 1
    out.update(means=means, grand_mean=grand, pooled_within_variance=pooled, df=df)
    if pooled <= 0:
        equal = spread == 0
        out.update(statistic=0.0 if equal else float('inf'), p=1.0 if equal else 0.0, passed=equal,
                   note='zero pooled within-segment variance')
        return out
    statistic = spread / pooled
    p = chi2_sf(statistic, df)
    out.update(statistic=statistic, p=p, passed=not p < alpha)
    return out


def two_proportions(x1, n1, x2, n2, alpha):
    """The two-sided two-sample test of proportions with the two samples pooled, against the normal distribution."""
    out = {'anchor': {'positive': x1, 'usable': n1}, 'reference': {'positive': x2, 'usable': n2}}
    if n1 <= 0 or n2 <= 0:
        out.update(z=None, p=None, passed=False, note='no usable replies on one side')
        return out
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    out.update(anchor_share=p1, reference_share=p2, pooled_share=pooled)
    if pooled in (0.0, 1.0):
        out.update(z=0.0, p=1.0, passed=True, note='pooled share 0 or 1: the two shares are equal')
        return out
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    z = (p1 - p2) / se
    p = 2.0 * (1.0 - stats.normal_cdf(abs(z)))
    out.update(z=z, se=se, p=p, passed=not p < alpha)
    return out


def condition(segment_values, anchor_counts, reference, alpha):
    """The whole condition: `segment_values` {'D': [[...], ...], 'level': [[...], ...]} by segment read;
    `anchor_counts` {'catch': (positive, usable), 'repair': (positive, usable)} over every anchor set read so far;
    `reference` the admission receipt's reference rates. Returns the four statistics and whether the condition holds."""
    out = {'D_segments': equal_means(segment_values['D'], alpha),
           'level_segments': equal_means(segment_values['level'], alpha)}
    for name in ('catch', 'repair'):
        positive, usable = anchor_counts[name]
        ref = reference[name]
        out[name + '_anchors'] = two_proportions(positive, usable, ref['positive'], ref['usable'], alpha)
    out['holds'] = all(out[k]['passed'] for k in ('D_segments', 'level_segments', 'catch_anchors', 'repair_anchors'))
    return out
