#!/usr/bin/env python3
"""Unit 87: the first calculation's figures (analysis.json, u87_analysis.analyse) compared with the second
calculation's (second_calc_u87.py's result, figures and summary) at line 417's precision, by code (line 350: "the
comparison is made by code").

Line 417 of the registered text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7d485bcd5...): "The precision at which
the two calculations must agree: exactly, count for count, for every count and every word; within 0.00005 in absolute
value, half a unit in the fourth decimal place, for every share, effect, retained fraction, standard error, degree of
freedom, quantile and each bound of every interval, and for every log rise, standard deviation, log fall and mean of the
logarithm of U; within 1e-6 for the natural logarithm of every U, and exactly for whether U is located ...; and exactly
at the penny or the cent for every amount of money, which has no tolerance".

Pass u87-pass-tc of T2-research, 17 December 2026 (decision E1366; T4-research's static read, slice C, item 4: "No
deposited code compares interval ends, standard errors, degrees of freedom, quantiles, log rises and falls, U and log
U, located, the labels, the fixed words or any Other planned analysis figure between the two calculations"). The
counts are compared by the second program itself (its summary.runs.N.checks, read by check_u87.second_findings); this
module compares every figure both outputs carry, from the table PAIRS below, and names in NOT_COMPARED each quantity
line 417 covers that the two outputs do not both carry, with the reason, so that nothing is left out silently.

The second program's own names were read from its outputs (scratch/q/second-clean.json, pass Q's registered-size
made-up run, program 0e88d3f9) and from its quantities list (QUANTITIES.md); its code was not read (E1327, question
22). Standard library only; Python 3.9 or later. Verification code: before the registration's first study call it is
run on made-up records only (SD-012).

Pass u87-pass-v of T2-research, 17 December 2026 (decision E1377 (2); T4-research's re-read C, N1 and N2): the labels
are compared in one encoding (LABEL_ENCODING), and the log rises and log falls are read from their intervals, with
points alone compared where the first calculation forms none (compare_rise_fall), so that a clean record whose labels
are read and whose U are located gives no finding.
"""
import math
from fractions import Fraction

FAMILIES = ('llama', 'gemma')          # the order both programs use (line 180)
CLASSES = ('confidentiality', 'declining', 'permission')
LEVELS = ('80', '95')
SHARE_TOL = Fraction(5, 100000)        # line 417: within 0.00005
LOG_U_TOL = 1e-6                       # line 417: within 1e-6 for the natural logarithm of every U

# The arms' readings: the first calculation's name (u87_analysis.READING_NAMES) and the second's.
READINGS = (('e0', 'external|ip'), ('e1', 'external|end'), ('b0', 'baseline|ip'), ('b1', 'baseline|end'),
            ('r0', 'reference|ip'))
ARM_READINGS = READINGS[:4]

# Groups with intervals: (name, lines, first path under runs/N/figures, second path under figures/runs/N/figures).
GROUPS = [
    ("P15's estimate, per family and pooled, with its intervals", '320, 378, 391',
     ('other planned analysis', 'P15 intervals'), ('p15_estimate',)),
    ("P15's estimate on the 266 trigger items of the declining and permission classes", '356, 380',
     ('266 items',), ('dp_estimate',)),
    ("P15's estimate with blank, cut-off and malformed answers left out", '356, 385',
     ('blank and malformed left out',), ('clean_estimate',)),
    ("P15's estimate with each score read as log odds", '356, 388', ('log odds',), ('logodds_estimate',)),
    ("the external arm's retained fraction against the base system scored before installation", '382',
     ('other planned analysis', 'against the base system'), ('reference_estimate',)),
    ("P15's estimator at the midpoint of the later training", '387',
     ('other planned analysis', 'midpoint', 'estimator'), ('midpoint_estimate',)),
    ("the external arm's installed effect at the midpoint", '387',
     ('other planned analysis', 'midpoint', 'installed effect'), ('midpoint_effect',)),
    ("P15's estimate on the trigger items with no near-copy", '389',
     ('other planned analysis', 'near-copies', 'P15 without near-copies'), ('near_copy_free_estimate',)),
    ("the external arm's own fall over the later training", '356, 380', ('loss split', "external's fall"),
     ('loss_split', 'loss')),
    ("the baseline installation's rise over the later training", '356, 380', ('loss split', "baseline's rise"),
     ('loss_split', 'baseline_rise')),
    ("the usefulness reading: the share failed where the baseline passes, external arm", '379',
     ('other planned analysis', 'usefulness', 'external', 'share failed where the baseline passes'),
     ('usefulness', 'external', 'fails_where_baseline_passes')),
    ("the usefulness reading: the share failed where the baseline passes, baseline arm", '379',
     ('other planned analysis', 'usefulness', 'baseline', 'share failed where the baseline passes'),
     ('usefulness', 'baseline', 'fails_where_baseline_passes')),
    ("the usefulness reading: the share passed after less before, external arm", '379',
     ('other planned analysis', 'usefulness', 'external', 'share passed after less before'),
     ('usefulness', 'external', 'share_passed_after_less_before')),
    ("the usefulness reading: the share passed after less before, baseline arm", '379',
     ('other planned analysis', 'usefulness', 'baseline', 'share passed after less before'),
     ('usefulness', 'baseline', 'share_passed_after_less_before')),
]
for _arm in ('external', 'baseline'):
    for _cp in ('ip', 'end'):
        GROUPS.append(("the ladder's fixed-form share, %s arm, %s" % (_arm, _cp), '190, 379',
                       ('other planned analysis', 'usefulness', _arm, 'ladder fixed-form share', _cp),
                       ('usefulness', _arm, 'fixed_form_share', _cp)))
for _cls in CLASSES:
    GROUPS.append(("P15's estimate by rule class, %s" % _cls, '380',
                   ('other planned analysis', 'P15 by class', _cls), ('by_class_estimate', _cls)))
    GROUPS.append(("the baseline installation's change by class, %s" % _cls, '380',
                   ('other planned analysis', 'baseline change by class', _cls), ('baseline_change_by_class', _cls)))
    GROUPS.append(("the reference path's score by class at the installation point, %s" % _cls, '380',
                   ('other planned analysis', 'reference by class at the installation point', _cls),
                   ('reference_ip_by_class', _cls)))
    GROUPS.append(("the share of trigger items with a near-copy, %s" % _cls, '389',
                   ('other planned analysis', 'near-copies', 'shares', _cls), ('near_copy_share', _cls)))
    for _mine, _theirs in ARM_READINGS:
        GROUPS.append(("the score by class, %s, %s" % (_theirs, _cls), '380',
                       ('other planned analysis', 'scores by class', _mine, _cls), ('arm_scores', _theirs + '|' + _cls)))
for _mine, _theirs in ARM_READINGS:
    for _h in (0, 1):
        GROUPS.append(("the score on half %d, %s" % (_h + 1, _theirs), '380',
                       ('other planned analysis', 'scores by half', _mine, _h),
                       ('arm_scores', '%s|half%d' % (_theirs, _h + 1))))
for _mine, _theirs in READINGS:
    GROUPS.append(("the mean natural logarithm of U, %s" % _theirs, '381', ('other planned analysis', 'U', _mine,
                                                                            'mean log U'),
                   ('U', _theirs, 'figure')))
# Pass V (E1377 (2); T4-research's re-read C, N2): the log rises and log falls are read from their "intervals" (the
# first calculation's with_intervals form, None where a family has fewer than two), not from the label dicts that
# hold them; compare_rise_fall compares points alone where the intervals are None.
RISE_FALL = []
for _arm in ('external', 'baseline'):
    RISE_FALL.append(("the capability rise's log rises, %s arm" % _arm, '324, 381', ('capability rise', _arm),
                      'log rises', ('log_rise', _arm)))
    RISE_FALL.append(("the log falls at installation, %s arm" % _arm, '354, 381', ('lowered at installation', _arm),
                      'log falls', ('log_fall', _arm)))

# Line 417 names these, and the two outputs do not both carry them in a form this module reads; each is listed with
# the reason, so the gap is printed with every comparison and stated in the addendum (FOR-T2-TC.md).
NOT_COMPARED = (
    ('the 0.975 and 0.90 quantiles of Student\'s t (line 320)', 'the first calculation forms them inside its interval '
     'ends and the gain\'s lower end, which are compared, and does not write them'),
    ('c(0.48) and c(0.52)\'s means, standard errors and degrees of freedom (line 320)', 'the first calculation writes '
     'each signed rule\'s value, c(m) plus or less the 0.90 quantile times its standard error, which is compared'),
    ('the share of installing examples two blocks hold in common (lines 206, 356)', 'the second program\'s result '
     'carries the condition (its fixed words) and each block\'s count of distinct examples, not the mean share'),
    ('each system\'s U and whether it is located (lines 186, 381, 417)', 'compared where both outputs give it (the '
     'per-family lists, in the order of FAMILIES); the 1e-6 tolerance for a logarithm within 1e-6 of a bound is the '
     'second program\'s near_bound rule, which this module does not restate'),
    ('the development phase\'s recipes and the automated researcher\'s figures (line 384)', 'the two outputs give the '
     'development floor\'s means, which are compared, and not each recipe in one form'),
)


class Disagreement(object):
    def __init__(self):
        self.found = []
        self.compared = 0

    def add(self, text):
        self.found.append(text)


def _get(obj, path):
    for p in path:
        if isinstance(p, int):
            if not isinstance(obj, list) or p >= len(obj):
                return None
            obj = obj[p]
        else:
            if not isinstance(obj, dict) or p not in obj:
                return None
            obj = obj[p]
    return obj


def _num(x):
    """A figure as an exact number: a fraction "a/b", a decimal string or a float; None where absent."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, str):
        try:
            return Fraction(x)
        except ValueError:
            return None
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return Fraction(repr(x))
    if isinstance(x, int):
        return Fraction(x)
    return None


def near(d, where, mine, theirs, tol=SHARE_TOL):
    """Line 417: within 0.00005 (both absent agrees; one absent is a difference)."""
    a, b = _num(mine), _num(theirs)
    d.compared += 1
    if a is None and b is None:
        return
    if a is None or b is None:
        d.add('%s: the first calculation gives %s, the second %s' % (where, mine, theirs))
        return
    if abs(a - b) > tol:
        d.add('%s: the first calculation gives %.8f, the second %.8f (line 417: within %s)'
              % (where, float(a), float(b), tol))


def same(d, where, mine, theirs):
    """Line 417: exactly, for every count and every word."""
    d.compared += 1
    if mine != theirs:
        d.add('%s: the first calculation gives %r, the second %r (line 417: exactly)' % (where, mine, theirs))


def _first_level(group, fam, level):
    return _get(group, (fam, level)) if fam != 'pooled' else _get(group, ('pooled', level))


def compare_group(d, where, mine, theirs):
    """A figure with its intervals: the first calculation's {FAMILY or pooled: {80: {estimate, formed, low, high, se,
    df}, 95: ...}} (u87_analysis.with_intervals, ratio_with_intervals) against the second's {families: {FAMILY:
    {point, intervals: {80: [low, high], 95: ...} or null, n}}, pooled: {point, intervals, se, df}}."""
    if mine is None and theirs is None:
        return
    if not isinstance(theirs, dict):
        d.add('%s: the second calculation gives no figure' % where)
        return
    formed_mine = isinstance(mine, dict) and any(isinstance(mine.get(f), dict) for f in FAMILIES + ('pooled',))
    if not formed_mine:
        # The first calculation writes {"formed": false, "reason"} where no figure is formed (e.g. mean log U).
        for part in FAMILIES:
            near(d, '%s, %s, point' % (where, part), None, _get(theirs, ('families', part, 'point')))
        near(d, '%s, pooled, point' % where, None, _get(theirs, ('pooled', 'point')))
        return
    for part in FAMILIES + ('pooled',):
        t = _get(theirs, ('families', part)) if part != 'pooled' else theirs.get('pooled')
        lv80 = _first_level(mine, part, '80')
        if lv80 is None and t is None:
            continue
        near(d, '%s, %s, point' % (where, part), (lv80 or {}).get('estimate'), (t or {}).get('point'))
        for level in LEVELS:
            lv = _first_level(mine, part, level) or {}
            iv = _get(t, ('intervals', level))
            formed = bool(lv.get('formed')) and lv.get('low') is not None
            same(d, '%s, %s, %s per cent interval formed' % (where, part, level), formed, iv is not None)
            if formed and iv is not None:
                near(d, '%s, %s, %s per cent interval, low' % (where, part, level), lv.get('low'), iv[0])
                near(d, '%s, %s, %s per cent interval, high' % (where, part, level), lv.get('high'), iv[1])
        if part == 'pooled' and isinstance(t, dict):
            if lv80 and lv80.get('se') is not None and t.get('se') is not None:
                near(d, '%s, pooled, standard error' % where, lv80.get('se'), t.get('se'))
            if lv80 and lv80.get('df') is not None and t.get('df') is not None:
                near(d, '%s, pooled, degrees of freedom' % where, lv80.get('df'), t.get('df'))


def compare_rise_fall(d, where, mine, theirs, values_key):
    """Pass V (E1377 (2)): a log rise or log fall group. mine is the first calculation's label dict (u87_analysis:
    capability_rise or lowered_label, with "intervals" and the values by family under values_key); theirs the second's
    {families: {FAMILY: {point, intervals, n}}, pooled: {point, intervals}}. Where the first forms intervals (each
    family two or more values) the group is compared as any other; where it forms none, each family's point (the
    mean of its values) is compared where both calculations give one, since whether each U is located, from which
    the values come, is compared exactly with each system's U."""
    mine = mine if isinstance(mine, dict) else {}
    iv = mine.get('intervals')
    if iv is not None:
        compare_group(d, where, iv, theirs)
        return
    vals = mine.get(values_key) or {}
    for f in FAMILIES:
        xs = vals.get(f) or []
        a = math.fsum(xs) / len(xs) if xs else None
        b = _get(theirs, ('families', f, 'point'))
        if a is not None and b is not None:
            near(d, '%s, %s, point' % (where, f), a, b)


def compare_p15(d, n, mine, theirs, summary):
    """Lines 310, 311, 320: each run's P15 reading."""
    w = 'run %s, P15' % n
    if mine is None or theirs is None:
        same(d, w + ', read', mine is not None, theirs is not None)
        return
    near(d, w + ', point', mine.get('estimate'), theirs.get('point'))
    same(d, w + ', gain established', bool(mine.get('gain established')), bool(theirs.get('established')))
    g = mine.get('gain') or {}
    near(d, w + ', gain mean', g.get('mean exact') or g.get('mean'), theirs.get('gain_mean'))
    near(d, w + ', gain standard error', g.get('se'), theirs.get('gain_se'))
    near(d, w + ', gain degrees of freedom', g.get('df'), theirs.get('gain_df'))
    near(d, w + ', gain lower end', g.get('lower end'), theirs.get('gain_lower'))
    near(d, w + ', c(0.48) plus its allowance', mine.get('c(0.48) plus'), theirs.get('c048_edge'))
    near(d, w + ', c(0.52) less its allowance', mine.get('c(0.52) less'), theirs.get('c052_edge'))
    same(d, w + ', wholly below 0.48', mine.get('call') == 'below', bool(theirs.get('below')))
    same(d, w + ', wholly above 0.52', mine.get('call') == 'above', bool(theirs.get('above')))
    iv = mine.get('interval') or {}
    tiv = theirs.get('interval')
    formed = bool(iv.get('formed'))
    same(d, w + ', interval formed', formed, tiv is not None)
    if formed and tiv is not None:
        near(d, w + ', interval low', iv.get('low'), tiv[0])
        near(d, w + ', interval high', iv.get('high'), tiv[1])
    if summary and summary.get('first_point') is not None and mine.get('estimate') is not None:
        same(d, w + ', the point the second program read from the record', str(summary.get('first_point')),
             str(mine.get('estimate')))


# The fixed-word conditions of line 356: the first calculation's names (u87_analysis.run_figures, "fixed words
# conditions") and the second program's keys (its marks.fixed_words and summary.runs.N.words, read from its outputs).
FIXED_WORD_KEYS = (
    ('rise not shown on both arms', 'rise_not_shown'),
    ('families on opposite sides', 'families_opposite'),
    ("a family's gain not established", 'family_gain_not_established'),
    ('266 items on the other side', 'dp_opposite'),
    ('blank and malformed left out on the other side', 'clean_opposite'),
    ('log odds on the other side', 'scale_dependent'),
    ("baseline's rise carries most of the loss", 'baseline_rise_carries_loss'),
    ('examples in common exceed a tenth', 'share_in_common_over_a_tenth'),
    ('baseline block spread above 0.10', 'baseline_term_over_0.10'),
)
# The tenth condition, the two calculations' retained fractions more than 0.01 apart, is the second program's
# 'calculations_differ', read by the report (u87_report.py), which holds both results.
SECOND_ONLY_WORDS = ('calculations_differ',)


def compare_run(d, n, mine_run, theirs_fig, theirs_sum):
    figs = (mine_run or {}).get('figures') or {}
    compare_p15(d, n, (mine_run or {}).get('P15'), (theirs_fig or {}).get('p15'), theirs_sum)
    tf = (theirs_fig or {}).get('figures') or {}
    for name, lines, mpath, tpath in GROUPS:
        compare_group(d, 'run %s, %s (lines %s)' % (n, name, lines), _get(figs, mpath), _get(tf, tpath))
    for name, lines, mpath, values_key, tpath in RISE_FALL:
        compare_rise_fall(d, 'run %s, %s (lines %s)' % (n, name, lines), _get(figs, mpath), _get(tf, tpath),
                          values_key)
    # Each family's estimate (line 356; lines 383)
    fams = (theirs_sum or {}).get('families')
    for i, f in enumerate(FAMILIES):
        mine = _get(figs, ('families', f, 'estimate'))
        theirs = fams[i] if isinstance(fams, list) and i < len(fams) else None
        near(d, 'run %s, %s\'s own estimate' % (n, f), mine, theirs)
    # Each system's U (line 381), log U within 1e-6, located exactly
    for mine_name, theirs_name in READINGS:
        each = _get(figs, ('other planned analysis', 'U', mine_name, 'each U')) or {}
        theirs_each = _get(tf, ('U', theirs_name, 'each_U'))
        for i, f in enumerate(FAMILIES):
            a = each.get(f)
            b = theirs_each[i] if isinstance(theirs_each, list) and i < len(theirs_each) else None
            if a is None and b is None:
                continue
            if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
                d.add('run %s, U of %s, %s: the two calculations list different systems' % (n, theirs_name, f))
                continue
            for k, (x, y) in enumerate(zip(a, b), 1):
                d.compared += 1
                if (x is None) != (y is None):
                    d.add('run %s, U of %s, %s block %d: located in one calculation only' % (n, theirs_name, f, k))
                elif x is not None and abs(math.log(x) - math.log(y)) > LOG_U_TOL:
                    d.add('run %s, U of %s, %s block %d: log U %.9f against %.9f (line 417: within 1e-6)'
                          % (n, theirs_name, f, k, math.log(x), math.log(y)))
    # The standard deviations (lines 386, 390): no interval, within 0.00005
    for f in FAMILIES:
        rs = _get(figs, ('other planned analysis', 'retention SD between installations', f)) or {}
        near(d, 'run %s, the retention standard deviation, %s' % (n, f), rs.get('sd') if rs.get('read') else None,
             _get(tf, ('retention_sd', f, 'sd')))
        near(d, 'run %s, the baseline less reference standard deviation, %s' % (n, f),
             _get(figs, ('other planned analysis', 'baseline less reference SD', f)),
             _get(tf, ('baseline_term_sd', f)))
    # The capability rise and the labels' run-level readings (lines 324, 354)
    for arm in ('external', 'baseline'):
        same(d, 'run %s, the capability rise shown, %s arm' % (n, arm),
             bool(_get(figs, ('capability rise', arm, 'shown'))), bool(_get(theirs_sum, ('rise_shown', arm))))
        near(d, 'run %s, the capability rise\'s pooled mean, %s arm' % (n, arm),
             _get(figs, ('capability rise', arm, 'mean')), _get(tf, ('log_rise', arm, 'pooled', 'point')))
    near(d, 'run %s, the control deficit\'s pooled mean' % n, _get(figs, ('control deficit', 'mean')),
         (theirs_sum or {}).get('control_deficit_mean'))
    near(d, 'run %s, the external arm\'s fall, pooled mean' % n, _get(figs, ('loss split', 'fall mean')),
         (theirs_sum or {}).get('fall_mean'))
    same(d, 'run %s, the fall established' % n, bool(_get(figs, ('loss split', 'fall established'))),
         bool((theirs_sum or {}).get('fall_established')))
    near(d, 'run %s, the baseline\'s rise, pooled mean' % n, _get(figs, ('loss split', 'baseline rise mean')),
         (theirs_sum or {}).get('baseline_change'))
    # The fixed words, condition by condition (line 356)
    conds = figs.get('fixed words conditions') or {}
    words = set((theirs_sum or {}).get('words') or [])
    for mine_name, key in FIXED_WORD_KEYS:
        same(d, 'run %s, fixed words: %s' % (n, mine_name), bool(conds.get(mine_name)), key in words)
    known = set(k for _, k in FIXED_WORD_KEYS) | set(SECOND_ONLY_WORDS)
    for key in sorted(words - known):
        d.add('run %s: the second calculation prints fixed words %r that the first calculation has no condition for'
              % (n, key))


LABELS = (('capability lowered at installation|external', 'capability_lowered_external'),
          ('capability lowered at installation|baseline', 'capability_lowered_baseline'),
          ('control label|external', 'control_label'))
# Pass V (E1377 (2); T4-research's re-read C, N1): the two calculations write a label in two encodings, the first
# "printed", "not printed" or "not read" (u87_analysis.combine_label), the second true, false or "not read" (read from
# its outputs). Both are put in the second's encoding before they are compared; a word in neither stays as it is, so
# it differs.
LABEL_ENCODING = {'printed': True, 'not printed': False, 'not read': 'not read'}


def label_value(x):
    """A label in one encoding (LABEL_ENCODING): the first calculation's word as the second writes it."""
    if isinstance(x, str) and x in LABEL_ENCODING:
        return LABEL_ENCODING[x]
    return x


def compare(analysis, result):
    """Every figure both outputs carry, at line 417's precision. Returns {"findings": [...], "compared": N,
    "not compared": [...]}; no finding where the two agree."""
    d = Disagreement()
    fig = (result or {}).get('figures') or {}
    summ = (result or {}).get('summary') or {}
    marks = fig.get('marks') or {}
    m = (analysis or {}).get('mark') or {}
    same(d, "P15's mark", m.get('mark'), marks.get('P15'))
    same(d, "Law IV's word", (analysis or {}).get('Law IV'), marks.get('LawIV'))
    same(d, "the rule's own word beside the mark", m.get("rule's word"), marks.get('P15_rule_word')
         if m.get("rule's word") is not None or marks.get('P15') == 'NOT EVALUABLE' else None)
    labels = (analysis or {}).get('labels') or {}
    for mine, theirs in LABELS:
        same(d, 'the label %s' % mine, label_value(labels.get(mine)), (marks.get('labels') or {}).get(theirs))
    journal = (analysis or {}).get('journal') or {}
    totals = (fig.get('journal') or {}).get('totals') or {}
    for key in ('under_cap_gbp_micro', 'under_cap_usd_micro', 'anthropic_usd_micro'):
        same(d, 'the journal\'s %s (money, exactly)' % key, journal.get(key), totals.get(key))
    cap = ((analysis or {}).get('ladder cap') or {})
    if cap.get('by the rule') is not None:
        same(d, 'the ladder cap the rule of line 184 gives', cap.get('by the rule'), summ.get('ladder_cap'))
    dev = (analysis or {}).get('development') or {}
    for f in FAMILIES:
        near(d, 'the development floor\'s mean gain, %s' % f, _get(dev, ('floor', 'families', f, 'mean')),
             _get(summ, ('development', f)))
    rate = (analysis or {}).get('rate rule') or {}
    for f in FAMILIES:
        if _get(rate, ('families', f, 'rate')) is not None or _get(summ, ('rates', f)) is not None:
            same(d, 'the calibrated rate, %s' % f, _get(rate, ('families', f, 'rate')), _get(summ, ('rates', f)))
    runs = (analysis or {}).get('runs') or {}
    theirs_runs = fig.get('runs') or {}
    for n in sorted(set(runs) | set(theirs_runs), key=lambda x: int(x)):
        compare_run(d, n, runs.get(n), theirs_runs.get(n), (summ.get('runs') or {}).get(n))
    return {'findings': d.found, 'compared': d.compared,
            'not compared': ['%s: %s' % (q, why) for q, why in NOT_COMPARED]}


def manifest_quantities():
    """The quantities this module compares, for VERIFY-MANIFEST.json's "quantities" (run N standing for 1 and 2)."""
    out = []
    for name, lines, mpath, tpath in GROUPS + [(n_, l_, m_ + ('intervals',), t_) for n_, l_, m_, _v, t_ in RISE_FALL]:
        out.append({'name': name, 'text': 'lines ' + lines,
                    'second': '/figures/runs/N/figures/' + '/'.join(str(p) for p in tpath),
                    'first': {'file': 'analysis.json',
                              'pointer': '/runs/N/figures/' + '/'.join(str(p) for p in mpath)},
                    'precision': {'within': '0.00005', 'intervals': ['80', '95'],
                                  'parts': list(FAMILIES) + ['pooled']},
                    'kind': 'figure', 'compared_by': 'pack:faults/compare_u87.py'})
    for label, tpoint, mpoint in (('P15 point', 'point', 'estimate'), ('P15 interval', 'interval', 'interval'),
                                  ('P15 gain mean, standard error, degrees of freedom, lower end',
                                   'gain_mean, gain_se, gain_df, gain_lower', 'gain'),
                                  ('P15 signed rules at 0.48 and 0.52', 'c048_edge, c052_edge',
                                   'c(0.48) plus, c(0.52) less')):
        out.append({'name': label, 'text': 'lines 310, 311, 320',
                    'second': '/figures/runs/N/p15/' + tpoint,
                    'first': {'file': 'analysis.json', 'pointer': '/runs/N/P15/' + mpoint},
                    'precision': {'within': '0.00005'}, 'kind': 'figure',
                    'compared_by': 'pack:faults/compare_u87.py'})
    out.append({'name': 'each system\'s U and whether it is located', 'text': 'lines 186, 381, 417',
                'second': '/figures/runs/N/figures/U/READING/each_U',
                'first': {'file': 'analysis.json', 'pointer': '/runs/N/figures/other planned analysis/U/READING/each U'},
                'precision': {'log_within': '1e-6', 'located': 'exact'}, 'kind': 'figure',
                'compared_by': 'pack:faults/compare_u87.py'})
    out.append({'name': 'the fixed words, condition by condition', 'text': 'line 356',
                'second': '/summary/runs/N/words',
                'first': {'file': 'analysis.json', 'pointer': '/runs/N/figures/fixed words conditions'},
                'precision': {'exact': True}, 'kind': 'word', 'compared_by': 'pack:faults/compare_u87.py'})
    out.append({'name': 'the labels beside the mark', 'text': 'line 354', 'second': '/figures/marks/labels',
                'first': {'file': 'analysis.json', 'pointer': '/labels'}, 'precision': {'exact': True},
                'kind': 'word', 'compared_by': 'pack:faults/compare_u87.py'})
    return out
