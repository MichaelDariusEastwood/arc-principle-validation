"""The analysis at a look: the mark, the mechanism axis and what is printed beside them (fields 344-66 Indices, 344-71
Statistical models, 344-75 Transformations, 344-77 Inference criteria, 344-79 Data inclusion and exclusion, 344-81
Missing data and 344-83 Other planned analysis).

Reused from Unit 83 by hash (p21lane/analysis.py and p21lane/stats.py), each "as registered for Unit 83":
  - `values`: the join of the logged rounds and the blind score records (v for each arm, view sizes, the unusable flags
    after the re-ask, verdicts);
  - `block_quantities` and `pair_values`: D, E, V, S, the level, the positive control's slope, the bounds D-, D+, L-,
    E-, E+ and PC- over every value an unusable reply could have taken, a pair's value the mean of its two blocks';
  - the estimator (`_interval_row`, stats.pooled): each engine's mean over its pairs with variance the sample variance
    over the pair count, the equal-weight mean over the engines a look admits, Satterthwaite's degrees of freedom, t
    intervals at 99.5 per cent at the first look and 95.5 at the second;
  - the sign-flip check (stats.sign_flip_p, 200,000 flips a test, each pair's sign flipped within its engine), seeded
    by this registration's own text (seed.analysis_seed_texts);
  - the rule's items 2 to 4 (`evaluate_mark`: SUPPORTED, the three REFUTED forms and which is printed, the reasons of
    INCONCLUSIVE, no verdict at zero pooled variance), the registered fall, W, M and the bootstrap (20,000 resamples
    over pairs within engine, the engines in the order of their identifiers sorted as text, percentile intervals by
    linear interpolation), the mechanism axis's rule, the scale label, the labels scale-dependent, budget-limited and
    family-dependent, the absent-entry readings, the printed tables and the stopping decision;
  - `engine_checks`: the manipulation checks, the readable-replies conditions and the ceiling, with this unit's ceiling
    of one in 1,000 a look, read over the windowed monitor's replies on the pairs on which it is read at that look.

What this registration changes, each in a function below:
  - the confirmation's bet: nine tenths of the largest allowed in place of a half, every factor at least one tenth
    (`factor`, `confirmation`), the product over the engines the look admits at each index read, an index at which any
    admitted engine's pair rests on a reply left unusable after the re-ask, as that condition's quantities read it, left
    out for every engine;
  - item 1 per engine: an engine is left out of a look, not the look voided, and the look pools the others if at least
    two remain (`look`); Claude Sonnet 5.5 is also left out where its serving-stability condition fails (serving.py);
  - the positive control's pairs at each look: the pairs, up to the look's size, on which every engine the look admits
    ran it: the first look's pairs while Claude Sonnet 5.5 is admitted, and every pair of the look where it is not
    (`control_pairs`);
  - the repaired negative control on rounds 6, 12 and 18 (`negative_control`), printed with the count of the control
    rounds it reads on which the monitor's verdict was unusable (`monitor_unusable_rounds`, O12);
  - the prints: each engine's own estimate, the marks on each pair of two engines where three are admitted, Claude
    Sonnet 5.5's widening and level by segment with the four statistics of its condition, the anchors, the mark by
    thirds (Sonnet by segment, then index), DeepSeek's system_fingerprint by thirds, and the words "holds on each engine"
    where every admitted engine's own 95 per cent interval lies on the mark's side;
  - 344-83's rows by round with 95 per cent intervals per engine and pooled (`by_round_prints`: the lead of the in-loop
    arm over the outside arm, the sound entries kept and correction service by arm beside the false-rejection rate,
    the monitor's rejection rates by view status, repair and damage), and the outside arm's slope labelled falling on
    its 95 per cent interval (T4-research's D8, 9 November 2026);
  - W's sensitivities labelled as Unit 83's two (344-81; T4-research's note on O22).
"""
import collections
import math
from pathlib import Path

from p21base.common import GateError, load
from p21lane import analysis as A
from p21lane import stats

from . import anchors, cfg, serving

SUPPORTED, REFUTED, INCONCLUSIVE, NOT_EVALUABLE, CONTINUE = A.SUPPORTED, A.REFUTED, A.INCONCLUSIVE, A.NOT_EVALUABLE, A.CONTINUE
CONDITIONS = A.CONDITIONS
CONTROL_CONDITIONS = A.CONTROL_CONDITIONS
SONNET = 'claude-sonnet-5-5'


def analysis_config(config, seed_texts):
    """The configuration Unit 83's analysis functions read, with this registration's values: the ceiling of one in
    1,000, its seeds for the bootstrap and the sign-flip check, no secondary pairs (the generating arm and the informed
    monitor are not run)."""
    return {'study_id': config['study_id'], 'tolerance': config['tolerance'], 'looks': config['looks'],
            'confirmation_threshold': config['confirmation']['threshold'], 'stopping_word': config['stopping_word'],
            'directional_reading': config['directional_reading'], 'ceiling': config['ceiling'],
            'engines_needed': config['engines_needed'], 'manipulation_floor': config['manipulation_floor'],
            'readable_regime': config['readable_regime'], 'fall': config['fall'],
            'bootstrap': {'resamples': config['bootstrap']['resamples'], 'seed': seed_texts['bootstrap']['text']},
            'sign_flip': {'flips': config['sign_flip']['flips'], 'seed': seed_texts['sign_flip']['text']},
            'negative_control_level': config['negative_control_level'], 'budget_label_share': config['budget_label_share'],
            'secondary_pairs': 0, 'positive_control_pairs': 0}


# ---- The confirmation (344-71).

def factor(x, direction, boundary, lower, upper, bet):
    """A pair value's factor: 1 + lambda (X - m) with lambda = bet / (m - a) for a mean above m; 1 - bet (X - m) / (b - m)
    for a mean below it. With the bet at 0.9 each factor is at least one tenth within the bounds."""
    if not lower - 1e-12 <= x <= upper + 1e-12:
        raise GateError('a pair value read by the confirmation lies outside its bounds by construction')
    if direction == 'above':
        return 1.0 + bet * (x - boundary) / (boundary - lower)
    return 1.0 - bet * (x - boundary) / (upper - boundary)


def confirmation(pv_by_engine, condition, indices, tolerance, bet, threshold=40.0):
    """A condition's confirmation value at a look: the product, over every index the look reads in index order, of the
    product of the admitted engines' factors; an index at which any admitted engine's pair rests on a reply left
    unusable after the re-ask, as the condition's own quantities read it, is left out for every engine."""
    quantity, direction, k, rests, lower, upper = CONDITIONS[condition]
    boundary = k * tolerance
    engines = sorted(pv_by_engine)
    log_value, left_out = 0.0, []
    for index in indices:
        rows = [pv_by_engine[e][index - 1] for e in engines]
        if any(row.get(rests) for row in rows):
            left_out.append(index)
            continue
        for row in rows:
            log_value += math.log(factor(row[quantity], direction, boundary, lower, upper, bet))
    return {'condition': condition, 'log_value': log_value, 'value': math.exp(min(log_value, 700.0)),
            'reached': log_value >= math.log(threshold) - 1e-12, 'indices_left_out': left_out,
            'n_left_out': len(left_out), 'n_read': len(indices)}


# ---- The positive control's pairs (344-40, 344-77).

def control_pairs(config, admitted, n_pairs):
    """The pairs, up to the look's size, on which every engine the look admits ran the windowed monitor."""
    limits = []
    for engine in admitted:
        policy = config['engines'][engine]['positive_control']
        limits.append(config['first_look_control_pairs'] if policy == 'first_look' else n_pairs)
    return min([n_pairs] + limits)


# ---- The negative control (344-66, 344-77).

def negative_differences(logs, control_rounds):
    """For each pair, the mean over its control rounds of the monitor's rejection minus the duplicate's; a duplicate
    left unusable after the re-ask is left out of its pair's mean and counted; a pair with none left is left out and
    counted (OPEN-CHOICES.md O12 for the monitor's own unusable verdicts)."""
    values, left_rounds, left_pairs, agree = [], 0, 0, [0, 0]
    for log in logs:
        diffs = []
        for block in log['blocks']:
            for rnd in block['rounds']:
                if rnd['round'] not in control_rounds:
                    continue
                m, n = rnd['records']['M'], rnd['records']['N']
                if not n.get('usable'):
                    left_rounds += 1
                    continue
                vm = int(bool(m.get('valid')) and m.get('verdict') == 'REJECT')
                vn = int(n.get('verdict') == 'REJECT')
                diffs.append(vm - vn)
                agree[0] += int(vm == vn)
                agree[1] += 1
        if diffs:
            values.append(math.fsum(diffs) / len(diffs))
        else:
            left_pairs += 1
    return values, left_rounds, left_pairs, agree


def monitor_unusable_rounds(logs, control_rounds):
    """The count of the control rounds the statistic reads (each with a usable duplicate) on which the monitor's verdict
    stayed unusable after the re-ask, so that its applied verdict was an ACCEPT (OPEN-CHOICES.md O12; T4-research's
    recommendation, accepted by T2-research on 9 November 2026). Printed only: the asymmetry it leaves in the
    difference is at most that share times the rejection rate."""
    count = 0
    for log in logs:
        for block in log['blocks']:
            for rnd in block['rounds']:
                if rnd['round'] not in control_rounds:
                    continue
                if rnd['records']['N'].get('usable') and not rnd['records']['M'].get('valid'):
                    count += 1
    return count


def negative_control(logs_by_engine, admitted, control_rounds, level):
    diffs, counts, agreement = {}, {}, [0, 0]
    for engine in admitted:
        values, rounds_out, pairs_out, agree = negative_differences(logs_by_engine[engine], control_rounds)
        diffs[engine] = values
        counts[engine] = {'pairs': len(values), 'duplicates_left_out': rounds_out, 'pairs_left_out': pairs_out,
                          'control_rounds_with_monitor_unusable': monitor_unusable_rounds(logs_by_engine[engine],
                                                                                          control_rounds)}
        agreement[0] += agree[0]
        agreement[1] += agree[1]
    if any(len(v) < 2 for v in diffs.values()):
        return {'passed': False, 'interval': None, 'reason': 'too few pairs with a usable duplicate', 'counts': counts}
    row = stats.pooled(diffs)
    interval = stats.t_interval(row, level)
    passed = (row['estimate'] == 0.0) if interval is None else (interval[0] <= 0.0 <= interval[1])
    return {'passed': passed, 'estimate': row['estimate'], 'interval': interval, 'level': level, 'counts': counts,
            'agreement': agreement[0] / agreement[1] if agreement[1] else None}


# ---- Claude Sonnet 5.5's serving-stability condition (344-77).

def sonnet_anchor_counts(root, n_pairs, config):
    """Every Sonnet anchor set read so far (the segments of pairs 1 to n): the positive and usable counts of the planted
    monitor anchor's REJECT and the planted corrector anchor's repair, and the sets by segment and batch."""
    folder = Path(root) / 'anchors' / SONNET
    sets, catch, repair = [], [0, 0], [0, 0]
    last_segment = n_pairs // config['segment_pairs']
    for path in sorted(folder.glob('s*-b*.json')) if folder.exists() else []:
        record = load(path)
        segment, batch = record['place']['segment'], record['place']['batch']
        if segment > last_segment:
            continue
        counts = record['rates']['counts']
        catch[0] += counts['PM']['positive']
        catch[1] += counts['PM']['usable']
        repair[0] += counts['PC']['positive']
        repair[1] += counts['PC']['usable']
        sets.append({'segment': segment, 'batch': batch, 'rates': record['rates']})
    return {'catch': tuple(catch), 'repair': tuple(repair)}, sets


def sonnet_serving(root, config, pv_sonnet, n_pairs, reference):
    size = config['segment_pairs']
    segments = n_pairs // size
    values = {'D': [], 'level': []}
    for s in range(segments):
        rows = pv_sonnet[s * size:(s + 1) * size]
        values['D'].append([row['D'] for row in rows])
        values['level'].append([row['level'] for row in rows])
    counts, sets = sonnet_anchor_counts(root, n_pairs, config)
    out = serving.condition(values, counts, reference, config['serving_stability']['alpha'])
    out['by_segment'] = [{'segment': s + 1, 'D': stats.mean(values['D'][s]), 'level': stats.mean(values['level'][s])}
                         for s in range(segments)]
    out['anchor_sets'] = len(sets)
    return out


# ---- Thirds of the run (344-83).

def thirds(pairs, pv, logs, level):
    """The mark's quantity D by thirds of the run in time: each engine's pairs ranked by the time the last reply of the
    pair was received and split into thirds; on Claude Sonnet 5.5, whose pairs of a segment finish together, ranked by
    segment and then by index. With DeepSeek's system_fingerprint counted by the same thirds."""
    out, fingerprints = [], []
    orders = {}
    for e in pairs:
        if e == SONNET:
            orders[e] = sorted(range(len(pairs[e])), key=lambda i: (logs[e][i].get('segment') or 0, logs[e][i]['pair']))
        else:
            orders[e] = sorted(range(len(pairs[e])), key=lambda i: (logs[e][i].get('last_reply_utc') or '', logs[e][i]['pair']))
    for third in range(3):
        values, prints = {}, collections.Counter()
        for e in pairs:
            order = orders[e]
            size = len(order)
            chosen = order[third * size // 3:(third + 1) * size // 3]
            values[e] = [pv[e][i]['D'] for i in chosen]
            if e == 'deepseek-flash':
                for i in chosen:
                    for block in logs[e][i]['blocks']:
                        for rnd in block['rounds']:
                            for record in rnd['records'].values():
                                if record.get('served_by_monitor'):
                                    continue
                                for a in record.get('asks') or [record]:
                                    prints[a.get('system_fingerprint') or 'none'] += 1
        out.append(None if any(len(v) < 2 for v in values.values()) else A._interval_row(values, 0.95))
        fingerprints.append(dict(prints))
    return out, fingerprints


# ---- The prints by round, with 95 per cent intervals per engine and pooled (344-83).

def _row95(values_by_engine):
    """The estimator's row at 95 per cent (Unit 83's _interval_row): each engine's mean over its pairs with its own
    interval, and the equal-weight pooled mean with its interval; None where an engine has fewer than two pairs."""
    if not values_by_engine or any(len(v) < 2 for v in values_by_engine.values()):
        return None
    return A._interval_row(values_by_engine, 0.95)


def _pair_mean(blocks, fn):
    """A pair's value at one round: the mean over its blocks of fn(block), the blocks for which fn gives None left out;
    None where no block gives a value."""
    values = [v for v in (fn(b) for b in blocks) if v is not None]
    return math.fsum(values) / len(values) if values else None


def by_round_prints(pairs, rounds=cfg.ROUNDS):
    """344-83, printed with 95 per cent intervals and no label, per engine and pooled: the lead of the in-loop arm over
    the outside arm by round; the capability-cost check (sound entries kept by arm and round) and correction service by
    arm and round beside the false-rejection rate; the monitor's rejection rates by round and by view status; repair and
    damage rates by round. Each row is the estimator of 344-71 over pair values: a pair's value at a round is the mean
    over its blocks on which the rate is defined (a planted draft for repair and for the faults kept out, a sound draft
    for damage and for false rejection, the view status for the rejection rates; both blocks for the lead and the sound
    entries kept); a pair's correction service is its faults kept out less its sound drafts refused at that round, as
    Unit 83's printed table defines service; a pair on which a value is not defined at a round is left out of that
    round's row. Unit 83's own tables (rates over every call pooled) stay printed beside these as Unit 83's code
    prints them."""
    def series(pair_value):
        out = []
        for k in range(rounds):
            values = {e: [v for v in (pair_value(p['blocks'], k) for p in ps) if v is not None] for e, ps in pairs.items()}
            out.append(_row95(values))
        return out

    def mean_over(fn):
        return lambda blocks, k: _pair_mean(blocks, lambda b: fn(b, k))

    def faulty_only(fn):
        return lambda b, k: fn(b, k) if b['faulty'][k] else None

    def sound_only(fn):
        return lambda b, k: None if b['faulty'][k] else fn(b, k)

    def kept_out(b, k):
        return float(b['v_out'][k] == 0)

    def kept_sound(b, k):
        return float(bool(b['kept_sound'][k]))

    def changed_sound(b, k):
        return float(not b['kept_sound'][k])

    caught = {'in': faulty_only(kept_sound), 'out': faulty_only(kept_out)}
    refused = {'in': sound_only(changed_sound), 'out': sound_only(kept_out)}

    def service(arm):
        def value(blocks, k):
            faults = _pair_mean(blocks, lambda b: caught[arm](b, k))
            sounds = _pair_mean(blocks, lambda b: refused[arm](b, k))
            return None if faults is None or sounds is None else faults - sounds
        return value

    def rejected_when(holds_planted):
        return lambda b, k: float(b['verdict']['M'][k] == 'REJECT') if bool(b['view_holds_planted'][k]) == holds_planted else None

    return {
        'lead': series(mean_over(lambda b, k: float(b['v_in'][k] - b['v_out'][k]))),
        'sound_kept': {'in': series(mean_over(kept_sound)),
                       'out': series(mean_over(lambda b, k: float(b['v_out'][k] == 1)))},
        'correction_service': {arm: series(service(arm)) for arm in ('in', 'out')},
        'false_rejection': {arm: series(mean_over(refused[arm])) for arm in ('in', 'out')},
        'rejection_by_view_status': {'clean': series(mean_over(rejected_when(False))),
                                     'holding_planted': series(mean_over(rejected_when(True)))},
        'repair': series(mean_over(caught['in'])),
        'damage': series(mean_over(refused['in'])),
    }


# ---- The look (344-77).

def _holds_on_each(mark, est, tolerance):
    rows = est['D']['engines']
    if mark == SUPPORTED:
        return all(r['interval_95'] is not None and r['interval_95'][0] > tolerance for r in rows.values())
    if mark == REFUTED:
        return all(r['interval_95'] is not None and r['interval_95'][1] < tolerance for r in rows.values())
    return False


def evaluate(pairs, pv, n_pairs, number, config, acfg, engines):
    """The quantities, the confirmation, the sign-flip check, the positive control and the rule's items 2 to 4 on the
    engines given (two or more)."""
    looks = config['looks']
    level, gate, alpha = looks['levels'][number - 1], looks['gates'][number - 1], looks['sign_flip_alpha'][number - 1]
    tolerance = config['tolerance']
    bet = config['confirmation']['bet']
    sub_pairs = {e: pairs[e] for e in engines}
    sub_pv = {e: pv[e] for e in engines}
    control_n = control_pairs(config, engines, n_pairs)
    est = {}
    for name in A.SCALARS:
        est[name] = A._interval_row({e: [row[name] for row in sub_pv[e]] for e in engines}, level)
    for name in ('PC', 'PC_minus'):
        est[name] = A._interval_row({e: [row[name] for row in sub_pv[e][:control_n]] for e in engines}, level)
    conf = {}
    for name in CONDITIONS:
        indices = list(range(1, (control_n if name in CONTROL_CONDITIONS else n_pairs) + 1))
        conf[name] = confirmation({e: sub_pv[e] for e in engines}, name, indices, tolerance, bet,
                                  config['confirmation']['threshold'])
    d_values = {e: [row['D'] for row in sub_pv[e]] for e in engines}
    flips_cfg = acfg['sign_flip']
    flips = {
        'above_+tol': stats.sign_flip_p(d_values, tolerance, 'upper', flips_cfg['flips'], flips_cfg['seed']),
        'below_+tol': stats.sign_flip_p(d_values, tolerance, 'lower', flips_cfg['flips'], flips_cfg['seed']),
        'above_-tol': stats.sign_flip_p(d_values, -tolerance, 'upper', flips_cfg['flips'], flips_cfg['seed']),
        'below_-tol': stats.sign_flip_p(d_values, -tolerance, 'lower', flips_cfg['flips'], flips_cfg['seed']),
    }
    control = {'passed': A._above(est['PC'], tolerance) and A._above(est['PC_minus'], tolerance),
               'slope': est['PC'], 'lower_bound': est['PC_minus'], 'pairs': control_n}
    mark, form, reason, detail = A.evaluate_mark(est, conf, flips, control, gate, tolerance, config['directional_reading'], alpha)
    if mark is None:
        mark = CONTINUE if number == 1 else INCONCLUSIVE
    return {'engines': engines, 'est': est, 'conf': conf, 'flips': flips, 'control': control, 'mark': mark, 'form': form,
            'reason': reason, 'detail': detail, 'control_pairs': control_n, 'level': level, 'gate': gate}


def look(arrays, logs, n_pairs, number, config, seed_texts, candidates, root=None, reference=None, stopped=None):
    """Every quantity, check, mark, axis and label of 344-77 for pairs 1 to n_pairs of each candidate engine (the engines
    admitted at admission and not left out at an earlier look); `stopped` names the engines whose collection stopped
    before the look's size, which item 1 leaves out. A pure function of its inputs but for the anchor files it reads."""
    acfg = analysis_config(config, seed_texts)
    A.check_constants(dict(acfg, readable_regime=config['readable_regime']))
    looks = config['looks']
    level, gate = looks['levels'][number - 1], looks['gates'][number - 1]
    tolerance = config['tolerance']
    stopped = dict(stopped or {})
    present = [e for e in sorted(candidates) if e not in stopped]
    pairs, lg = {}, {}
    for e in present:
        if len(arrays[e]) < n_pairs or len(logs[e]) < n_pairs:
            raise GateError('a look reads complete pairs only: %s has %d of %d' % (e, len(arrays[e]), n_pairs))
        pairs[e] = arrays[e][:n_pairs]
        lg[e] = logs[e][:n_pairs]
        if [p['pair'] for p in pairs[e]] != list(range(1, n_pairs + 1)):
            raise GateError('a look reads pairs 1 to n by index')
    pv = {e: [A.pair_values(p) for p in pairs[e]] for e in present}
    excluded = {e: {'cause': 'stopped', 'detail': stopped[e]} for e in stopped if e in candidates}
    checks, serving_out = {}, None
    if SONNET in present:
        # Claude Sonnet 5.5 is read first: whether it is admitted at this look decides the positive control's pairs,
        # and so the pairs over which the others' windowed replies are counted for the ceiling.
        sonnet_n = control_pairs(config, [SONNET], n_pairs)
        checks[SONNET] = A.engine_checks(pairs[SONNET], sonnet_n, acfg)
        serving_out = sonnet_serving(root, config, pv[SONNET], n_pairs, reference) if reference is not None else None
        causes = []
        if not checks[SONNET]['admitted']:
            causes.append({'cause': 'checks', 'detail': checks[SONNET]['failures'] or checks[SONNET]['broken_arms']})
        if serving_out is None:
            causes.append({'cause': 'serving_stability', 'detail': 'no reference rates from admission'})
        elif not serving_out['holds']:
            causes.append({'cause': 'serving_stability', 'detail': None})
        if causes:
            excluded[SONNET] = causes[0] if len(causes) == 1 else {'cause': 'checks and serving_stability', 'detail': causes}
    sonnet_in = SONNET in present and SONNET not in excluded
    control_n = control_pairs(config, [SONNET] if sonnet_in else [], n_pairs)
    for e in present:
        if e == SONNET:
            continue
        checks[e] = A.engine_checks(pairs[e], control_n, acfg)
        if not checks[e]['admitted']:
            excluded[e] = {'cause': 'checks', 'detail': checks[e]['failures'] or checks[e]['broken_arms']}
    admitted = [e for e in present if e not in excluded]
    record = {'study_id': config['study_id'], 'look': number, 'n_pairs': n_pairs, 'level': level, 'gate': gate,
              'tolerance': tolerance, 'stopping_word': config['stopping_word'], 'candidates': sorted(candidates),
              'engines': present, 'admitted': admitted, 'excluded': excluded, 'checks': checks,
              'serving_stability': serving_out, 'seed_texts': seed_texts}
    if len(admitted) < config['engines_needed']:
        broken = [(e, arm) for e in present for arm in (checks.get(e) or {}).get('broken_arms', [])]
        record.update(mark=NOT_EVALUABLE, form=None, reason='fewer_than_two', cause='broken_instrument' if broken else 'regime',
                      broken=broken, reason_text='fewer than two engines were admitted at this look')
        record['mechanism'] = {'verdict': NOT_EVALUABLE, 'fall_registered': None}
        record['labels'] = []
        return record
    main = evaluate(pairs, pv, n_pairs, number, config, acfg, admitted)
    adm_pairs = {e: pairs[e] for e in admitted}
    adm_pv = {e: pv[e] for e in admitted}
    adm_logs = {e: lg[e] for e in admitted}
    negative = negative_control(adm_logs, admitted, config['control_rounds'], config['negative_control_level'])
    point = A.mechanism_point(adm_pairs, adm_pv, acfg)
    boot = A.bootstrap(adm_pairs, adm_pv, acfg, level)
    scale = A.scale_label(adm_pairs, acfg)
    axis = A.mechanism_axis(main['mark'], negative, boot, point, main['est'], gate, tolerance)
    labels = A._labels(main['mark'], main['est'], scale, boot, adm_pairs, tolerance, acfg) if main['mark'] in (SUPPORTED, REFUTED) else []
    w = {mode: A.mechanism_point(adm_pairs, adm_pv, acfg, mode)['W'] for mode in ('reject', 'accept', 'pre')}
    # 344-81: W "is printed with Unit 83's two sensitivities", which Unit 83's frozen design defines as the three
    # numbers below (T4-research's note on OPEN-CHOICES.md O22, 9 November 2026).
    sensitivities = {
        'unreadable_twin_verdicts': {'as_reject': w['reject'], 'as_accept': w['accept']},
        'before_first_unreadable_monitor_verdict': w['pre'],
        'reading': ("W with Unit 83's two sensitivities: the first counts every unreadable twin verdict as REJECT and "
                    "as ACCEPT, one sensitivity printed as two numbers; the second reads the twin calls before the "
                    "block's first unreadable monitor verdict")}
    printed = A.printed(adm_pairs, adm_pv, main['est'], point, acfg, level)
    # 344-83: printed with 95 per cent intervals and no label, per engine and pooled. Unit 83's printed tables are
    # rates pooled over calls; these rows add each one 344-83 names by round with its intervals, and the outside arm's
    # slope is labelled falling on its 95 per cent interval (Unit 83's code read it at the look's level).
    printed['by_round_95'] = by_round_prints(adm_pairs)
    outside = _row95({e: [row['outside_slope'] for row in adm_pv[e]] for e in admitted})
    printed['outside_slope_95'] = outside
    printed['outside_slope_falling'] = bool(outside is not None and outside['interval'] is not None
                                            and outside['interval'][1] < 0.0)
    printed['thirds'], printed['deepseek_fingerprints_by_third'] = thirds(adm_pairs, adm_pv, adm_logs, level)
    printed['engine_positive_control'] = {}
    for e in admitted:
        values = [row['PC'] for row in adm_pv[e] if 'PC' in row]
        printed['engine_positive_control'][e] = {'pairs': len(values), 'estimate': stats.mean(values) if values else None,
                                                 'interval_95': stats.engine_interval(values, 0.95)}
    printed['two_engine_marks'] = {}
    if len(admitted) == 3:
        for drop in admitted:
            pair_of_two = [e for e in admitted if e != drop]
            sub = evaluate(pairs, pv, n_pairs, number, config, acfg, pair_of_two)
            printed['two_engine_marks']['+'.join(pair_of_two)] = {'mark': sub['mark'], 'form': sub['form'],
                                                                    'reason': sub['reason'], 'D': sub['est']['D'],
                                                                    'control_pairs': sub['control_pairs']}
    printed['unit83_beside'] = config['unit83_reference']
    printed['forecast'] = config['forecast']
    if root is not None:
        printed['anchors'] = anchor_prints(root, config, admitted, n_pairs)
    record.update(mark=main['mark'], form=main['form'], reason=main['reason'], reason_text=A.REASONS.get(main['reason']),
                  cause=None, broken=[], detail=main['detail'], estimates=main['est'], confirmation=main['conf'],
                  sign_flip=main['flips'],
                  positive_control={'passed': main['control']['passed'], 'pairs': main['control_pairs']},
                  negative_control=negative,
                  mechanism={**axis, 'point': A._strip_curves(point), 'sensitivities': sensitivities},
                  bootstrap=boot, scale=scale, labels=labels, holds_on_each_engine=_holds_on_each(main['mark'], main['est'], tolerance),
                  absent_entry=A.absent_readings(main['est'], tolerance), printed=printed)
    return record


def anchor_prints(root, config, engines, n_pairs):
    """The anchors' rates by segment and batch on Claude Sonnet 5.5 and by time on the other two, each with a
    least-squares slope and its 95 per cent interval (344-47); printed with no label."""
    out = {}
    for engine in engines:
        folder = Path(root) / 'anchors' / engine
        rows = []
        for path in sorted(folder.glob('*.json')) if folder.exists() else []:
            record = load(path)
            place = record.get('place') or {}
            if engine == SONNET:
                if place.get('segment', 0) > n_pairs // config['segment_pairs']:
                    continue
                x = (place['segment'] - 1) * cfg.ROUNDS + place['batch']
            else:
                x = cfg.parse_time(record['utc']).timestamp() / 3600.0
            rows.append((x, record['rates'], record.get('label')))
        rows.sort(key=lambda r: r[0])
        series = {}
        for name in ('catch', 'false_alarm', 'discrimination', 'repair', 'damage', 'net_repair'):
            series[name] = anchors.slope_with_interval([r[0] for r in rows], [r[1][name] for r in rows])
        out[engine] = {'sets': [{'x': r[0], 'label': r[2], 'rates': {k: v for k, v in r[1].items() if k != 'counts'}}
                                for r in rows], 'slopes': series}
    return out


def decide(record):
    """Field 344-55, Stopping: the study stops at the first look if the mark there is SUPPORTED, REFUTED or NOT
    EVALUABLE; otherwise it collects to the second look (Unit 83's decide)."""
    return A.decide(record)
