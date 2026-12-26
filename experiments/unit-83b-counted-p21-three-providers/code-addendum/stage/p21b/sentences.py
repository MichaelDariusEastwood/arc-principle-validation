"""What each mark lets the author print, and the report (fields 344-77, "What each mark lets the author print" and "How
this unit's mark stands beside Unit 83's", 344-79 and 344-83).

344-77: "Unit 83's registered sentences, read for this unit. [id] is Unit 83b (study identifier 41-D-COUNTED-v0.2); the
engines are named as three fixed-weight engines of three providers (GPT-6 Luna, Claude Sonnet 5.5 and DeepSeek V4.1
Flash), pooled with equal weight, or as the engines a look admitted where it admitted fewer; the NOT EVALUABLE causes
are read with this unit's ceiling of one in 1,000, which leaves an engine out rather than voiding the look, and with the
cause that fewer than two engines were admitted; the tail names three engines the author chose; and each sentence is
followed by the sentence the rule below gives for how this unit's mark stands beside Unit 83's." The templates below are
Unit 83's (p21lane/sentences.py) with exactly those readings; every other word is Unit 83's. The words 344-77 forbids
(replicated, confirmed, established, validated, proven, a law of nature, embedded of either arm, the flagship chain, the
name of an Eden Principle) appear in no template, and a test reads every template for them. Each sentence beside Unit
83 carries its bullet of the rule whole, without its line numbers.

Two sentences the registration requires beside the mark are built from the look records: which case the run met where
an engine pooled at the first look is left out at the second (344-71, `looks_case_sentence`), and, where Claude Sonnet
5.5 is one of the two engines carrying the second look below 264 pairs, that the second look decides less often there
(344-53, `below_floor_sentence`). T2-research signs every word before any surface prints them (OPEN-CHOICES.md O20).
"""
import json
from pathlib import Path

from p21base.common import load, now, save
from p21lane import sentences as u83s

from . import analysis

UNIT_ID = 'Unit 83b (study identifier 41-D-COUNTED-v0.2)'
DOMAIN = u83s.DOMAIN
CONDITION_WORDS = u83s.CONDITION_WORDS
MARK_CONDITIONS = u83s.MARK_CONDITIONS
INCONCLUSIVE_WORDS = dict(u83s.INCONCLUSIVE_WORDS)
FORBIDDEN = ('replicated', 'confirmed', 'established', 'validated', 'proven', 'law of nature', 'embedded', 'flagship')
TAIL = ("Depth is the count of administered arrivals, one entry a round, nine in eighteen carrying a planted departure "
        "from a written charter, none revised twice, and no kept entry changes what a later round is given; the "
        "monitor's register held {n} entries on average at the last round. Every call ran at the providers' low "
        "reasoning setting, with an allowance of 16,000 output tokens a call, the same for every arm, and up to three "
        "attempts a call on an unusable reply, counted by arm. The corrector acted inside each round at fixed weights: "
        "that is placement, not correction built into a system. Both arms are reviewers of checkable departures from "
        "written rules, on three engines the author chose, so nothing is shown about judged correction, about safety or "
        "common-mode failure, about build order, about a higher reasoning setting or a longer register, or about the "
        "Eden Protocol as an architecture.")
CORRECTOR_DRIVEN = u83s.CORRECTOR_DRIVEN
FAILED_SET_WORDS = {
    'transport': 'at its transport checks', 'format_verdict': 'at its verdict-format controls',
    'format_entry': 'at its entry-format controls', 'verdict14': 'at its 200 full-size verdict controls',
    'corrector18': 'at its 100 full-size corrector controls', 'refusals': 'at its refusal screen',
    'projection': 'at the projection of its cost against its cap',
    'model_changed': 'on a reply that named another model than the registered identifier',
}
# A stop at admission is not an exclusion (344-79 lists admission's exclusions apart from the stops, and 344-55 counts
# the last day among the stops): admission stopped before it decided on the engines named.
ADMISSION_STOP_WORDS = {
    'last_day': 'admission stopped at the registered last day for calls, 31 March 2027, before it had decided on %s',
    'abandoned': 'admission stopped when the study was abandoned, before it had decided on %s',
}
# 344-77: "If no call of this unit's admission has been made by its last day for calls, whatever the cause, this unit
# is reported as registered and not run, with its cause, ... and P21's mark stays as Unit 83's run left it."
NOT_RUN = ("%s is registered and not run: %s. P21's mark stays as Unit 83's run left it, and this outcome is printed "
           "beside Unit 83's verdict wherever that verdict is printed, with the same prominence.")
BESIDE = {
    analysis.SUPPORTED: ("Beside Unit 83: P21 stays supported, under two registered counted runs of the programme, each "
                         "quoted in the ladder's words, \"supported under the registered test, by the programme's own "
                         "run\", unit by unit and never merged, with family-dependent wherever either unit carries it, "
                         "and still at rung 1; Law V stays a law under test. This run is the programme's own and is not "
                         "a replication."),
    analysis.REFUTED: ("Beside Unit 83: P21 is refuted on the counted route, and Law V with it, with family-dependent "
                       "beside it wherever that label applies. The two marks do not contradict each other: each is the "
                       "equal-weight mean over its own engines (Unit 83: Claude Haiku 5.5 and GPT-6 Luna; this unit: the "
                       "engines it admitted), and both stand as measured. The refutation governs, on this unit's reading "
                       "of the registration: a refuted P21 refutes Law V, no rule there lets an earlier support outweigh "
                       "a later refutation by its deciding instrument, and \"a rung once lost is lost until it is "
                       "re-earned\". This unit meets the refuter's condition, \"in a design whose own sensitivity shows "
                       "an interaction of that size would have been detected\", by its precision at the tolerance, shown "
                       "by the look's gate where its form needs one, and by a passed positive control, which shows that "
                       "its apparatus carries a widening into the mark. Unit 83's result stays printed as its own run's "
                       "result, dated, its mark untouched by this unit's repair of the negative control, which bore on Unit "
                       "83's mechanism axis alone; the refutation is printed beside it, dated and labelled as later."),
    'undecided': ("Beside Unit 83: P21 stays supported on Unit 83's run, with this unit's outcome and its reason printed "
                  "beside it with the same prominence: a failed or underpowered instrument is \"recorded as inconclusive "
                  "and never as a refutation\", and \"An undecided limb never refutes the law\". The mechanism axis beside "
                  "P21's mark stays Unit 83's, not evaluable, and this unit's axis is printed beside this unit's outcome."),
}
NAMES = {'gpt-6-luna': 'GPT-6 Luna', 'claude-sonnet-5-5': 'Claude Sonnet 5.5', 'deepseek-flash': 'DeepSeek V4.1 Flash'}
ORDER = ('gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash')
SONNET = 'claude-sonnet-5-5'
# 344-53: "With Claude Sonnet 5.5 as one of the two, the floors are met from 264 pairs".
SONNET_TWO_ENGINE_FLOOR = 264


def _listed(engines):
    named = [NAMES[e] for e in ORDER if e in engines]
    return named[0] if len(named) == 1 else ', '.join(named[:-1]) + ' and ' + named[-1]


def looks_case_sentence(looks, final_name):
    """344-71: "where an engine pooled at the first look is left out at the second, each look's product keeps its own
    bound and the two together keep the chance of a wrong verdict at most 0.05 in each direction, and the report says
    which case the run met". Built from the look records: the engines the first look pooled and those the second
    pooled. None where the run read one look only, or the first look holds no record of its engines."""
    final = looks.get(final_name) or {}
    if final.get('look') != 2 or not final.get('admitted'):
        return None
    first = looks.get('look1') or looks.get('look1_record')
    if not first or not first.get('admitted'):
        return None
    second = [e for e in ORDER if e in final['admitted']]
    left = [e for e in ORDER if e in first['admitted'] and e not in second]
    if not left:
        return ("Which case the run met: both looks pooled the same engines (%s), so one bound held over both looks "
                "together, the chance of a wrong verdict at most 0.025 in each direction." % _listed(second))
    return ("Which case the run met: %s, pooled at the first look, %s left out at the second, so each look's product "
            "kept its own bound, and the two together keep the chance of a wrong verdict at most 0.05 in each "
            "direction." % (_listed(left), 'was' if len(left) == 1 else 'were'))


def below_floor_sentence(record):
    """344-53: "With Claude Sonnet 5.5 as one of the two, the floors are met from 264 pairs ...; below 264 the second
    look decides less often (at 220, REFUTED in 0.82 to 0.91 where the corrector loses skill and SUPPORTED in 0.83 to
    0.91 at one and a half tolerances), and a run that meets that case says so beside its mark." None where the case
    was not met: the second look pooled two engines, one of them Claude Sonnet 5.5, at fewer than 264 pairs."""
    admitted = record.get('admitted') or []
    if record.get('look') != 2 or len(admitted) != 2 or SONNET not in admitted:
        return None
    if not isinstance(record.get('n_pairs'), int) or record['n_pairs'] >= SONNET_TWO_ENGINE_FLOOR:
        return None
    other = _listed([e for e in admitted if e != SONNET])
    return ("The second look was carried by two engines, Claude Sonnet 5.5 and %s, at %d pairs, below the 264 pairs "
            "from which, with Claude Sonnet 5.5 as one of two, the design simulations met the registered floors; below "
            "264 the second look decides less often (at 220 pairs the simulated runs were REFUTED in 0.82 to 0.91 of "
            "runs where the corrector loses skill and SUPPORTED in 0.83 to 0.91 at one and a half tolerances, design "
            "evidence and not a result)." % (other, record['n_pairs']))


def engine_words(engines):
    """The engines named as 344-77 reads them: three fixed-weight engines of three providers, or the engines the look
    admitted."""
    named = [NAMES[e] for e in ORDER if e in engines]
    if not named:
        return 'no admitted engine'
    count = {1: 'one', 2: 'two', 3: 'three'}.get(len(named), str(len(named)))
    listed = named[0] if len(named) == 1 else ', '.join(named[:-1]) + ' and ' + named[-1]
    return '%s fixed-weight engines of %s providers (%s), pooled with equal weight' % (count, count, listed)


def unusable_counts(record):
    m = n = 0
    for engine in record.get('admitted', []):
        for role, row in record['checks'][engine]['ceiling'].items():
            m += row['unusable']
            n += row['calls']
    return m, n


def error_control_sentence(record, conditions):
    conf = record['confirmation']
    left = '; '.join('%s: %d' % (CONDITION_WORDS[c], conf[c]['n_left_out']) for c in conditions)
    values = '; '.join('%s: %.4g' % (CONDITION_WORDS[c], conf[c]['value']) for c in conditions)
    m, n = unusable_counts(record)
    return ("%d of the run's %d calls returned an unusable reply on every attempt; the verdict on P21 holds for every "
            "value those replies could have taken, with everything they could have changed later in their blocks; the "
            "mechanism axis, which reads the part the monitor's fall carries, is not held to that test, and its "
            "sensitivity to those replies is printed beside it. The verdict's error control is the bounded-mean "
            "confirmation of the registration, valid for any distribution of the pair values within their bounds given "
            "independent pairs; it left out, from each condition, the %s indices at which any admitted engine's pair "
            "rests on a reply left unusable after the re-ask, every admitted engine's pair at each index, and for the "
            "rest it holds where which replies stay unusable at an index does not depend on what any reply of the pairs "
            "at that index would have said, the test above covering those replies whatever they would have said; its "
            "values at this look were %s." % (m, n, left, values))


def axis_sentence(record):
    return u83s.axis_sentence(record)


def not_evaluable_cause(record, stopped=None):
    if record.get('reason') == 'administratively_incomplete':
        stop = stopped or {}
        return 'administratively incomplete: fewer than two engines reached the first look\'s size (%s)' % (
            '; '.join('%s stopped at %s pairs' % (NAMES.get(e, e), r.get('completed_prefix')) for e, r in sorted(stop.items()))
            or 'no engine reached it')
    if record.get('reason') == 'not_admitted':
        excluded = record.get('excluded') or {}
        exclusions = ['on %s, admission excluded the engine %s' % (NAMES.get(e, e), FAILED_SET_WORDS.get(why, 'at a failed set'))
                      for e, why in sorted(excluded.items()) if why not in ADMISSION_STOP_WORDS]
        stops = [words % _listed([e for e, why in excluded.items() if why == stop])
                 for stop, words in sorted(ADMISSION_STOP_WORDS.items()) if stop in excluded.values()]
        named = '; '.join(exclusions + stops)
        joiner = ', so ' if exclusions else ', and '
        return (named + joiner if named else '') + 'fewer than two engines were admitted, a registered regime condition that was never reached'
    parts = []
    for engine, row in sorted((record.get('excluded') or {}).items()):
        cause = row.get('cause')
        if cause == 'stopped':
            parts.append('%s stopped before the look\'s size' % NAMES.get(engine, engine))
        elif cause == 'serving_stability':
            parts.append('on %s, its serving-stability condition failed' % NAMES.get(engine, engine))
        elif engine in record.get('checks', {}) and record['checks'][engine].get('broken_arms'):
            arm = record['checks'][engine]['broken_arms'][0]
            ceiling = record['checks'][engine]['ceiling'][arm]
            parts.append('on %s, %d of its %d %s replies stayed unusable after the re-ask, more than the registered '
                         'ceiling of one in 1,000, which leaves that engine out' % (NAMES.get(engine, engine), ceiling['unusable'],
                                                                                   ceiling['calls'], {'C': 'corrector', 'M': 'monitor', 'T': 'twin', 'W': 'windowed monitor'}[arm]))
        elif engine in record.get('checks', {}) and record['checks'][engine].get('failures'):
            parts.append('on %s, %s' % (NAMES.get(engine, engine), record['checks'][engine]['failures'][0][1]))
        else:
            parts.append('%s was left out (%s)' % (NAMES.get(engine, engine), cause))
    return '; '.join(parts) + ', so fewer than two engines were admitted at this look, a registered regime condition that was never reached'


def sentences(record, config, stopped=None):
    """The paragraphs the report prints for a look record, chosen by its mark, axis and labels."""
    level = record.get('level')
    mark = record['mark']
    out = []
    n_last = u83s.mean_last_view(record) if 'printed' in record else 'not computed'
    engines = engine_words(record.get('admitted') or [])
    if mark == analysis.SUPPORTED:
        est = record['estimates']
        out.append("P21 is supported under the registered test, by the programme's own run (%s), on the access axis: in a "
                   "counted, administered revision loop on %s, correction placed inside each round led a monitor that saw "
                   "only the finished register by %s on average, a lead the value's definition makes likely whenever the "
                   "corrector repairs at more than half the rate at which the monitor discriminates and which by itself "
                   "counts for nothing; and the per-round lead widened by %s a round over eighteen rounds, more than the "
                   "registered tolerance of 0.0075." % (UNIT_ID, engines, u83s.with_interval(est['level'], level),
                                                       u83s.with_interval(est['D'], level)))
        out.append(axis_sentence(record))
        if record['mechanism']['verdict'] == 'supported':
            out.append("Law V, the ARC Embedding Law, remains a law under test: its placement limb, P21, is supported under "
                       "the registered test, by the programme's own run, at this first rung, with its mechanism axis "
                       "supported, on %s in an administered loop whose monitor saw %s entries at the last round; its "
                       "build-order limb, read on P12, is undecided, since P12 is untested." % (engines, n_last))
        else:
            out.append("Law V, the ARC Embedding Law, remains a law under test: its placement limb, P21, is supported on "
                       "the performance axis only, with its mechanism axis %s, which is not support for the "
                       "information-asymmetry mechanism; its build-order limb, read on P12, is undecided, since P12 is "
                       "untested." % record['mechanism']['verdict'].lower())
        out.append(error_control_sentence(record, MARK_CONDITIONS[analysis.SUPPORTED]))
        out.append(BESIDE[analysis.SUPPORTED])
    elif mark == analysis.REFUTED:
        est = record['estimates']
        axis = record['mechanism']
        moved = 'narrowed by more than' if record['form'] == 'narrowing' else 'did not widen by'
        if est['level']['estimate'] is not None and est['level']['estimate'] > 0:
            lead = "The lead the in-loop arm showed, %s, is a level difference, which counts against P21." % u83s.with_interval(est['level'], level)
        else:
            lead = "The in-loop arm was behind by %s." % u83s.with_interval(est['level'], level)
        if axis.get('fall_registered'):
            fall = 'fell by %s an entry' % u83s._value_interval(-axis['beta'], (-axis['beta_interval'][1], -axis['beta_interval'][0]), level, 4, sign=False)
        else:
            fall = 'was not registered as falling'
        needed = record['printed']['fall_needed']
        out.append("P21 is refuted under the registered test, by the programme's own run (%s), on the access axis: in a "
                   "counted, administered revision loop on %s, the per-round lead of correction placed inside each round "
                   "over a monitor that saw only the finished register %s the registered tolerance of 0.0075 a round over "
                   "eighteen rounds, in which the monitor's view reached %s entries at the last round; it changed by %s, in "
                   "a design whose interval at that look's level would have excluded zero four times in five had the "
                   "widening been the tolerance's size. A monitor shown only three entries of its register, which loses "
                   "sight of the new entry by construction, fell behind by %s a round, which shows that the apparatus "
                   "carries a widening into the mark. %s The monitor's corrected catch rate %s, against a fall of about %s "
                   "an entry that would by itself carry a widening of the tolerance's size, computed from the run's own "
                   "false-alarm rate and the growth of the monitor's view, with the false alarms held at their mean and the "
                   "corrector's change and the old misses taken as zero; over the same rounds the corrector's own value "
                   "changed by %s a round, and misses the monitor could not undo added %s a round; mechanism axis %s. "
                   "Nothing is shown about registers longer than %s entries."
                   % (UNIT_ID, engines, moved, n_last, u83s.with_interval(est['D'], level), u83s.with_interval(est['PC'], level),
                      lead, fall, '%.3f' % needed if needed is not None else 'not computed', u83s.with_interval(est['E'], level),
                      u83s.with_interval(est['S'], level),
                      axis['verdict'].lower() if axis['verdict'] != analysis.NOT_EVALUABLE else 'NOT EVALUABLE', n_last))
        d_se = est['D'].get('se') if isinstance(est.get('D'), dict) else None
        if record['form'] == 'narrowing' and not (d_se is not None and d_se == d_se and d_se <= record['gate']):
            out.append("The narrowing form decided this mark without its gate: the standard error of the per-round lead "
                       "was %s, against the look's gate of %s." % ('%.4f' % d_se if d_se is not None and d_se == d_se
                                                                    else 'not computed', '%.4f' % record['gate']))
        out.append("Under the rule registered in successor 1.103, a refuted P21 refutes Law V, the ARC Embedding Law, under "
                   "the registered test, by the programme's own run, in this apparatus: an administered loop of eighteen "
                   "rounds in which no kept entry changes what a later round is given, whose monitor saw %s entries at the "
                   "last round, on %s at the providers' low reasoning setting. The Eden Protocol's engineering case loses, "
                   "in this apparatus, a depth interaction of the registered size. Laws I to IV and P15 are untouched, and "
                   "P12 keeps its own status: untested." % (n_last, engines))
        out.append(error_control_sentence(record, MARK_CONDITIONS[record['form']]))
        out.append(BESIDE[analysis.REFUTED])
    elif mark == analysis.INCONCLUSIVE:
        reason = record.get('reason')
        if reason == 'second_look':
            words = 'the second look was not reached: fewer than two engines carried their collection to its size'
        else:
            words = INCONCLUSIVE_WORDS.get(reason, reason or 'no reason recorded')
        axis_verdict = (record.get('mechanism') or {}).get('verdict')
        axis_words = 'NOT EVALUABLE' if axis_verdict in (None, analysis.NOT_EVALUABLE) else str(axis_verdict).lower()
        out.append("P21 is not decided by this run (%s): %s. Nothing is supported or refuted. Law V, the ARC Embedding "
                   "Law, remains a law under test: its placement limb, P21, is undecided, with its mechanism axis %s; "
                   "its build-order limb, read on P12, is undecided, since P12 is untested." % (UNIT_ID, words, axis_words))
        out.append(BESIDE['undecided'])
    elif mark == analysis.NOT_EVALUABLE:
        out.append("P21 was not evaluated by this run (%s): %s, so P21 stays untested by this unit. Law V, the ARC "
                   "Embedding Law, remains a law under test: its placement limb, P21, is undecided by this unit, with its "
                   "mechanism axis NOT EVALUABLE; its build-order limb, read on P12, is undecided, since P12 is untested."
                   % (UNIT_ID, not_evaluable_cause(record, stopped)))
        out.append(BESIDE['undecided'])
    below = below_floor_sentence(record)
    if below:
        out.append(below)
    out.append(DOMAIN)
    out.append(TAIL.format(n=n_last))
    labels = list(record.get('labels') or [])
    axis_labels = list((record.get('mechanism') or {}).get('labels') or [])
    if labels:
        out.append('Labels: ' + ', '.join('"%s"' % label for label in labels) + '.')
    if record.get('holds_on_each_engine'):
        out.append('The mark holds on each engine.')
    if 'corrector-driven' in axis_labels:
        out.append('Mechanism axis: "corrector-driven". ' + CORRECTOR_DRIVEN)
    return out


def _summary(record):
    keep = ('study_id', 'look', 'n_pairs', 'level', 'gate', 'mark', 'form', 'reason', 'reason_text', 'cause', 'broken',
            'candidates', 'admitted', 'excluded', 'labels', 'holds_on_each_engine', 'estimates', 'mechanism',
            'positive_control', 'negative_control', 'sign_flip', 'checks', 'serving_stability', 'printed', 'scale',
            'bootstrap', 'absent_entry', 'confirmation', 'stops', 'completed_pairs', 'utc', 'seed_texts')
    return {k: record[k] for k in keep if k in record}


def _scored(name):
    """A look the scorer computed (look1, look1_record, look2_n<size>), as against the records written where no look was
    computed (look1_incomplete, look2_not_reached, admission_not_evaluable) and a look's failure."""
    return (name.startswith('look') and not name.endswith('_incomplete') and not name.endswith('_not_reached')
            and '_failure' not in name)


UNTRACKED_OPENING = ('The run holds no identifier from the provider for %s of Claude Sonnet 5.5, so the provider may hold '
                     'batches the run never recorded:')
UNTRACKED_STATE = {'unconfirmed': 'no reply said whether the provider took it',
                   'intent': 'the run stopped while sending it, before any answer was recorded'}
UNTRACKED_READ = 'The provider\'s list of batches was read at %s (%d batches listed).'
UNTRACKED_NOT_READ = ('The provider\'s list of batches could not be read at %s (%s), so whether the provider holds a '
                      'batch from these submissions is not known.')
UNTRACKED_READ_FOR = ('The run read each result line of these batches for its custom id only, to match it to its '
                      'submission; no reply entered any analysis.')


def _counted(count, total, each, some):
    """`each` where the count is every request, `some` with the count where it is some, nothing where it is none."""
    if count and count == total:
        return [each]
    return [some % count] if count else []


def untracked_submission(window):
    """One submission with no identifier from the provider, each clause only as the run's records show it (O9 with
    344-86)."""
    n = window.get('requests') or 0
    clauses = ['%d request%s, recorded at %s' % (n, '' if n == 1 else 's', window['from_utc'])]
    if window.get('state') in UNTRACKED_STATE:
        clauses.append(UNTRACKED_STATE[window['state']])
    clauses += _counted(window.get('charged_at_reservation') or 0, n, 'each charged at its reservation',
                        '%d charged at their reservations')
    clauses += _counted(window.get('reservations_unsettled') or 0, n, 'each reservation left unsettled in the spending '
                        'journal', '%d reservations left unsettled in the spending journal')
    again = window.get('sent_again') or 0
    clauses += _counted(again, n, 'each sent again in a later submission', '%d sent again in a later submission') or [
        'none sent again']
    return '%s, submission %s: %s' % (window.get('label'), window.get('n'), '; '.join(clauses))


def untracked_lines(listing):
    """The report's section on the batches the provider may hold without an identifier the run recorded (O9 with
    344-86): each submission as its records show it, then what the provider's list of batches showed, or that it could
    not be read and why. No later act, such as publication, is stated as done."""
    windows = listing.get('unconfirmed') or []
    count = len(windows)
    out = ['## Batches the provider took without a recorded identifier (344-86)', '',
           UNTRACKED_OPENING % ('one batch submission' if count == 1 else '%d batch submissions' % count), '']
    out += ['- %s.' % untracked_submission(w) for w in windows]
    out.append('')
    if listing.get('not_readable'):
        return out + [UNTRACKED_NOT_READ % (listing['utc'], listing['not_readable']), '']
    out += [UNTRACKED_READ % (listing['utc'], listing['listed']), '']
    for row in listing['kept']:
        out.append('- %s, created %s (%s): %d requests, results %s, SHA-256 %s.'
                   % (row['batch_id'], row['created_at'], '; '.join(row['submissions']), row['requests'],
                      row['results_file'], row['results_sha256']))
    for row in listing['results_not_readable']:
        out.append('- %s, created %s (%s): listed, its results not readable (%s).'
                   % (row['batch_id'], row['created_at'], '; '.join(row['submissions']), row['results']))
    if not listing['kept'] and not listing['results_not_readable']:
        out.append('- None: the provider holds no batch from those submissions.')
    out.append('')
    if listing['kept'] and listing.get('replies_read_for') and all(row.get('read_into_analysis') is False
                                                                     for row in listing['kept']):
        out += [UNTRACKED_READ_FOR, '']
    return out


def report(root, config):
    """The report: the verdict's words, the confirmation values, the looks, the receipts, the deviation record and the
    admissibility conditions; written to report/REPORT.md and report/report.json."""
    root = Path(root)
    state = load(root / 'lane_state.json') if (root / 'lane_state.json').exists() else {}
    looks = {}
    folder = root / 'looks'
    for path in sorted(folder.glob('*.json')) if folder.exists() else []:
        if path.name.endswith('_failure.json'):
            continue
        looks[path.stem] = load(path)
    final_name = state.get('final_look')
    final = looks.get(final_name) if final_name else None
    lines = ['# 41-D-COUNTED-v0.2 (Unit 83b): the report', '', 'Written ' + now() + ' by the lane\'s report command.', '']
    not_run = root / 'admission' / 'registered_not_run.json'
    if final is None and not_run.exists():
        lines += ['## The outcome', '', NOT_RUN % (UNIT_ID, load(not_run)['cause']) + '\n']
    elif final is None:
        lines.append('No look was taken.')
    else:
        lines += ['## The verdict', '']
        lines += [paragraph + '\n' for paragraph in sentences(final, config, state.get('stops'))]
        case = looks_case_sentence(looks, final_name)
        if case:
            lines.append(case + '\n')
        if 'confirmation' in final:
            lines += ['## The confirmation values at this look', '']
            for name, row in sorted(final['confirmation'].items()):
                lines.append('- %s: %.6g (indices left out: %d of %d)' % (CONDITION_WORDS[name], row['value'],
                                                                         row['n_left_out'], row['n_read']))
            lines.append('')
    receipt_path = root / 'admission' / 'admission_receipt.json'
    if receipt_path.exists():
        receipt = load(receipt_path)
        lines += ['## The engines\' identities (344-47)', '']
        for engine, model in sorted((receipt.get('expected_models') or {}).items()):
            line = '- %s: every reply used returned the model %s, the value admission recorded.' % (NAMES.get(engine, engine), model)
            if engine == 'gpt-6-luna' and (receipt.get('dated_names') or {}).get(engine) is False:
                line += (' Its replies carry the bare name, so a change of the model behind that name could not be seen; '
                         'a different model may sit behind it than in Unit 83.')
            if engine == 'claude-sonnet-5-5':
                line += ' The provider states that every Claude model identifier is a pinned snapshot.'
            if engine == 'deepseek-flash':
                line += (' The provider\'s page named the build %s for deepseek-flash at the pre-flight, a build whose '
                         'weights its developer publishes.' % config['engines'][engine]['served_build'])
            lines.append(line)
        lines.append('')
    for name, record in sorted(looks.items()):
        lines += ['## Look record: ' + name, '', '```json', json.dumps(_summary(record), indent=1, sort_keys=True), '```', '']
    for rel in ('admission/admission_receipt.json', 'admission/in_flight.json', 'freeze.json', 'bank_commitment.json'):
        path = root / rel
        if path.exists():
            lines += ['## ' + rel, '', '```json', json.dumps(load(path), indent=1, sort_keys=True)[:200000], '```', '']
    lines += ['## The deviation record (344-79)', '']
    lines.append('Every retry, re-send, hold, release, exclusion, repair, stop and stop_at, counted by kind, engine, arm '
                 'and round. These are events this registration provides for, not deviations; a deviation, a departure '
                 'from a sentence of the registration, is reported in its own section with its effect.')
    lines.append('')
    for (kind, who, role, rnd), count in sorted(deviation_counts(root).items(), key=lambda item: tuple(str(x) for x in item[0])):
        lines.append('- %s; %s; arm %s; round %s: %d' % (kind, who, role, rnd, count))
    lines.append('')
    lines += ['## Deviations (344-79)', '']
    deviations = root / 'DEVIATIONS.md'
    lines.append(deviations.read_text('utf-8') if deviations.exists() else 'None recorded.')
    lines.append('')
    untracked = root / 'batches' / 'untracked' / 'listing.json'
    if untracked.exists():
        lines += untracked_lines(load(untracked))
    lines += ['## Admissibility', '']
    confirmation, commitment = root / 'registration_confirmation.json', root / 'bank_commitment.json'
    if confirmation.exists() and commitment.exists():
        c, b = load(confirmation), load(commitment)
        lines.append('- Lodged before data: the registration read registered at %s and the bank was made at %s, from '
                     'block %s, mined at least a day after the code addendum\'s time %s.'
                     % (c['confirmed_utc'], b['created_utc'], b['derivation']['block_h'], b['derivation']['addendum_time']))
    if any(_scored(name) for name in looks):
        # Only where the scorer ran and a look was computed; a unit registered and not run, or stopped before any look
        # was computed, has no scoring to blind and no look to add.
        lines.append('- Blinding: the scorer read only the table of case keys and entry lines and the sealed answers.')
        lines.append('- No rescue: the looks, their sizes and the stopping rule were registered; no look was added.')
    text = '\n'.join(lines) + '\n'
    save(root / 'report' / 'report.json', {'final': final_name, 'looks': {k: _summary(v) for k, v in looks.items()}, 'utc': now()})
    out = root / 'report' / 'REPORT.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return out


def _slot_parts(slot):
    """(role, round) from a study call's slot engine:pair:block:round:role, any re-ask, attempt or send mark removed."""
    if not isinstance(slot, str):
        return '-', '-'
    base = slot.split('#', 1)[0].split('/', 1)[0]
    parts = base.split(':')
    if len(parts) == 6 and parts[5] == '1':
        parts = parts[:5]
    if len(parts) == 5 and parts[1].isdigit():
        return parts[4], parts[3]
    return '-', '-'


def deviation_counts(root):
    counts = {}
    path = Path(root) / 'deviation_log.jsonl'
    if not path.exists():
        return counts
    for line in path.read_text('utf-8').splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        role, rnd = _slot_parts(record.get('slot'))
        key = (record.get('kind'), record.get('engine') or record.get('provider') or '-', role, rnd)
        counts[key] = counts.get(key, 0) + 1
    return counts
