"""The sealed-set recurrence rule and the mark (text 344-77; design 7.7, 7.8, 7.10, 7.11; A6 item 3; A14; A15).

Replication on G. Every pair F labels CORRELATED is carried to G and read there alone. It is banked as a refutation
when its unadjusted 95 per cent interval on G lies wholly above +0.20 and both its reviewers are valid on G; a pair of
a panel that is invalid, or whose collection did not complete, is never banked.

The mark, in this order:
  1 NOT EVALUABLE: the pipeline's gate failed (an identifier unmatched, or answered twice), or no calibrator was
    admitted, or the calibration stage could not complete.
  2 REFUTED: in a valid panel whose collection completed, a primary pair labelled CORRELATED on F and banked on G;
    "on one family" where the other panel is invalid or incomplete, or its engine was not admitted.
  3 NOT EVALUABLE: fewer than two valid panels whose collections completed, and no banked refutation.
  4 SUPPORTED: both panels valid and complete; all six primary pairs INDEPENDENT on F; every primary pair passes the
    attainability check and the sensitivity check.
  5 INCONCLUSIVE: anything else, with every reason that applies.

The kill condition (text 344-77): with the pipeline's gate held, in a panel whose three reviewers are valid and whose
collection completed, one primary pair's interval at level 1 - 0.05/6 on F lies wholly above +0.20, and the same pair's
95 per cent interval on G lies wholly above +0.20.

Readings fixed here for the review (ADDENDUM-A.md, R-V1 and R-V2): a panel is valid on F when its three reviewers are
valid on F; "valid on G" for a pair's two reviewers adds G's missing share to their validity on F (the control and
false-alarm part of validity reads the same sets whether or not G is read).
"""
from . import config

PANEL_ORDER = config.PANELS


def panel_of(pair):
    return config.corrector_engine(pair[0])


def banked(pair, state):
    """True when the pair is banked as a refutation on G."""
    panel = state['panels'][panel_of(pair)]
    if not (panel['admitted'] and panel['complete'] and panel['valid_F']):
        return False
    if state['pairs_F'][pair]['label'] != config.CORRELATED:
        return False
    g = state['pairs_G'].get(pair)
    if not g or not g.get('intervals'):
        return False
    if not all(state['reviewers_valid_G'].get(r) for r in pair):
        return False
    return g['intervals']['lo95'] > config.MARGIN


def mark(state):
    """The mark and everything printed beside it, from the assembled state (see report.assemble)."""
    out = {'mark': None, 'row': None, 'reasons': [], 'banked': [], 'on_one_family': False, 'both_refute': False,
           'first_labels': [], 'refuting_panels': []}
    gate = state['pipeline_gate_held']
    if not gate or not state['calibrator_admitted'] or not state['calibration_complete']:
        out['mark'], out['row'] = config.NOT_EVALUABLE, 1
        if not gate:
            out['reasons'].append('the pipeline\'s gate failed (an identifier unmatched, or answered twice)')
        if not state['calibrator_admitted']:
            out['reasons'].append('no calibrator was admitted')
        elif not state['calibration_complete']:
            out['reasons'].append('the calibration stage could not complete')
        return out
    panels = state['panels']
    good = [p for p in PANEL_ORDER if panels[p]['admitted'] and panels[p]['complete'] and panels[p]['valid_F']]
    for pair in config.PRIMARY_PAIRS:
        if banked(pair, state):
            out['banked'].append(pair)
    correlated = [p for p in config.PRIMARY_PAIRS if state['pairs_F'][p]['label'] == config.CORRELATED]
    for pair in correlated:
        if panel_of(pair) in good and pair not in out['banked']:
            out['first_labels'].append({'pair': pair, 'first_label': config.CORRELATED, 'words': 'not banked on G'})
        elif panel_of(pair) not in good:
            out['first_labels'].append({'pair': pair, 'first_label': config.CORRELATED,
                                        'words': 'panel invalid or incomplete: no verdict'})
    if out['banked']:
        out['mark'], out['row'] = config.REFUTED, 2
        out['refuting_panels'] = [p for p in PANEL_ORDER if any(panel_of(b) == p for b in out['banked'])]
        out['both_refute'] = len(out['refuting_panels']) == 2
        other = [p for p in PANEL_ORDER if p not in out['refuting_panels']]
        out['on_one_family'] = any(p not in good for p in other)
        return out
    if len(good) < 2:
        out['mark'], out['row'] = config.NOT_EVALUABLE, 3
        for p in PANEL_ORDER:
            if not panels[p]['admitted']:
                out['reasons'].append('the engine of panel %s was not admitted' % p)
            elif not panels[p]['complete']:
                out['reasons'].append('the collection of panel %s did not complete' % p)
            elif not panels[p]['valid_F']:
                out['reasons'].append('panel %s is invalid' % p)
        return out
    labels = {p: state['pairs_F'][p]['label'] for p in config.PRIMARY_PAIRS}
    attain = {p: state['attainability'][p]['pass'] for p in config.PRIMARY_PAIRS}
    sens = {p: state['sensitivity'][p]['pass'] for p in config.PRIMARY_PAIRS}
    if all(v == config.INDEPENDENT for v in labels.values()) and all(attain.values()) and all(sens.values()):
        out['mark'], out['row'] = config.SUPPORTED, 4
        return out
    out['mark'], out['row'] = config.INCONCLUSIVE, 5
    for p in config.PRIMARY_PAIRS:
        if labels[p] == config.INSUFFICIENT:
            out['reasons'].append('the pair %s and %s returned INSUFFICIENT PRECISION' % p)
    if any(v == config.ANTI_CORRELATED for v in labels.values()) and not correlated:
        for p in config.PRIMARY_PAIRS:
            if labels[p] == config.ANTI_CORRELATED:
                out['reasons'].append('the pair %s and %s returned ANTI-CORRELATED, the study\'s label' % p)
    for p in correlated:
        out['reasons'].append('the pair %s and %s was labelled CORRELATED on F and not banked on G (its first label: '
                              'CORRELATED)' % p)
    for p in config.PRIMARY_PAIRS:
        if not attain[p]:
            out['reasons'].append('the pair %s and %s failed the attainability check' % p)
        if not sens[p]:
            out['reasons'].append('the pair %s and %s failed the sensitivity check' % p)
    if not out['reasons']:
        out['reasons'].append('a primary pair was labelled ANTI-CORRELATED beside a pair labelled CORRELATED')
    # A pair labelled CORRELATED appears among the reasons; the first-label lines beside an INCONCLUSIVE mark would repeat it.
    out['first_labels'] = [f for f in out['first_labels'] if f['words'] != 'not banked on G']
    return out


def kill_condition(state):
    """The kill condition, read directly, for the report's cross-check against the mark."""
    if not state['pipeline_gate_held']:
        return False
    return any(banked(p, state) for p in config.PRIMARY_PAIRS)
