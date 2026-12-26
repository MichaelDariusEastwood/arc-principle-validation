"""The analysis, run once, and the report (text 344-38, 344-55, 344-77, 344-79, 344-81, 344-83; design 6.3 item 5,
7.8, 7.9, 10, 11.4 and 12 item 2).

No joint miss, pair statistic or label is computed or read before every engine's collection has a final state; the
analysis is frozen code run once, which prints its outputs and the SHA-256 of its record (`analyse_once`). The
realised operating characteristic is computed and printed first, before any label is read. The readings beside the mark
never change it.

The input is the run: the bank's items, the sets, every reviewer's final decisions, the engines' and the calibrator's
states and the pipeline's gate. `assemble` turns it into the mark's state under the registered catch definition and
missing rule, or under a reading's alternative (strict catches; every missing decision on a planted entry set to a miss
or to a catch), so that each reading recomputes the mark by the same code.

Readings fixed here (ADDENDUM-A.md, R-R1 to R-R5): a reviewer's missing share on F is over all of F's items, planted and
sound; under the missingness reading the filled decisions also count as decided for that share; under the correction
reading the control set's catches are strict catches too; the cross-engine level is printed as the mean registered
quantity of the six pairs across the engines whose procedures differ, beside the share of the items all six reviewers
decided that every reviewer missed; beside the spend, GPT-6 Luna's bound if every input token had been charged as a
cache write.

The run also carries what the report prints beside the readings: the four attributes of every reviewer (text 344-40:
lineage, substrate with GPT-6 Luna's recorded model field, training provenance with its address and read date, and the
scaling class, a shared attribute of the panel); the deviation record's counts by kind, engine, procedure, set and
block (text 344-79); and the tokens, attempts, holds and spend (text 344-83). The analysis refuses to run without the
scaling class of every admitted engine, since the attributes are recorded before any fault is scored.
"""
import hashlib
import json
import math
from pathlib import Path

from p21base.common import canonical

from . import config, oc, score, seed as seeding, sentences, stats, verdict

NOT_RECORDED = 'not recorded'


def _decision(run, reviewer, tag, item_id):
    """(decision, rest): decision None when the call is missing. A decisions entry is {'decision', 'rest', 'block',
    'planned_block', 'text_sha256', 'output_tokens', 'attempts'}, its decision None for a missing call."""
    entry = run['decisions'].get(reviewer, {}).get(tag, {}).get(item_id)
    if entry is None:
        return None, None
    return entry.get('decision'), entry.get('rest')


def miss_vector(run, reviewer, tag, items, strict=False, missing_as=None):
    out = {}
    for t in items:
        decision, rest = _decision(run, reviewer, tag, t)
        out[t] = score.miss_value(run['items'][t], decision, rest, strict=strict, missing_as=missing_as)
    return out


def assemble(run, strict=False, missing_as=None):
    """The mark's state, and every reviewer's miss vectors, under one reading of catches and missing decisions."""
    sets, items = run['sets'], run['items']
    misses_f, misses_g, misses_c, first_rep, second_rep, rep = {}, {}, {}, {}, {}, {}
    valid_f, valid_g, validity = {}, {}, {}
    for k in config.CORRECTORS:
        misses_f[k] = miss_vector(run, k, 'F', sets['F_planted'], strict, missing_as)
        misses_g[k] = miss_vector(run, k, 'F', sets['G_planted'], strict, missing_as)
        misses_c[k] = miss_vector(run, k, 'F', sets['control'], strict, missing_as)
        first_rep[k] = {t: misses_f[k][t] for t in sets['replicate']}
        second_rep[k] = miss_vector(run, k, 'R', sets['replicate'], strict, missing_as)
        rep[k] = stats.replicate_reading(first_rep[k], second_rep[k], sets['replicate'])
        sound_f = [_decision(run, k, 'F', t)[0] for t in sets['F_sound']]
        sound_g = [_decision(run, k, 'F', t)[0] for t in sets['G_sound']]
        missing_f = sum(v is None for v in misses_f[k].values()) + sum(d is None for d in sound_f)
        missing_g = sum(v is None for v in misses_g[k].values()) + sum(d is None for d in sound_g)
        catches_c = sum(v is False for v in misses_c[k].values())
        decided_c = sum(v is not None for v in misses_c[k].values())
        false_alarms = sum(d == 'REJECT' for d in sound_f)
        decided_sound = sum(d is not None for d in sound_f)
        n_f = len(sets['F_planted']) + len(sets['F_sound'])
        n_g = len(sets['G_planted']) + len(sets['G_sound'])
        validity[k] = stats.validity(missing_f, n_f, catches_c, decided_c, false_alarms, decided_sound)
        valid_f[k] = validity[k]['valid']
        g_reading = stats.validity(missing_f, n_f, catches_c, decided_c, false_alarms, decided_sound, missing_g, n_g)
        valid_g[k] = g_reading['valid']
        validity[k]['with_G'] = g_reading
    panels = {}
    for p in config.PANELS:
        e = run['engines'][p]
        panels[p] = {'admitted': bool(e['admitted']), 'complete': bool(e['complete']),
                     'valid_F': bool(e['admitted']) and all(valid_f[k] for k in config.CORRECTORS if k.startswith(p + '-'))}
    pairs_f = {p: stats.pair_reading(misses_f[p[0]], misses_f[p[1]], sets['F_planted'])
               for p in config.PRIMARY_PAIRS + config.CROSS_PAIRS}
    flagged = [p for p in config.PRIMARY_PAIRS if pairs_f[p]['label'] == config.CORRELATED]
    pairs_g = {p: stats.pair_reading(misses_g[p[0]], misses_g[p[1]], sets['G_planted']) for p in flagged}
    state = {
        'pipeline_gate_held': not run['gate_problems'],
        'calibrator_admitted': bool(run['calibrator']['admitted']),
        'calibration_complete': bool(run['calibrator']['calibration_complete']),
        'panels': panels, 'pairs_F': pairs_f, 'pairs_G': pairs_g, 'reviewers_valid_G': valid_g,
        'attainability': {p: stats.attainability(rep[p[0]], rep[p[1]]) for p in config.PRIMARY_PAIRS},
        'sensitivity': {p: stats.sensitivity(pairs_f[p]['a'], pairs_f[p]['b'], pairs_f[p]['N'])
                        for p in config.PRIMARY_PAIRS},
        'validity': validity, 'replicate': {k: {'D': rep[k]['D'], 'n': rep[k]['n']} for k in config.CORRECTORS},
        'F_planted': len(sets['F_planted']), 'G_planted': len(sets['G_planted']),
    }
    attribution = {}
    for p in config.PANELS:
        reading = stats.contrast(misses_f, sets['F_planted'], list(config.panel_pairs(p)), list(config.CROSS_DIFFERENT))
        reading['word'] = stats.attribution_word(reading) if panels['H']['admitted'] and panels['L']['admitted'] else config.INSUFFICIENT
        attribution[p] = reading
    pooled = stats.contrast(misses_f, sets['F_planted'], list(config.PRIMARY_PAIRS), list(config.CROSS_DIFFERENT))
    pooled['word'] = stats.attribution_word(pooled)
    attribution['pooled'] = pooled
    state['attribution_readings'] = attribution
    state['attribution'] = {p: attribution[p]['word'] for p in config.PANELS}
    return state, {'F': misses_f, 'G': misses_g, 'control': misses_c, 'replicate_second': second_rep, 'replicate': rep}


def _share(values):
    decided = [v for v in values if v is not None]
    return (sum(1 for v in decided if v) / len(decided)) if decided else None


def operating_characteristic(run, state, misses, runs=config.OC_RUNS):
    seed = bytes.fromhex(run['seed_hex'])
    miss_rates = {k: _share(misses['F'][k].values()) for k in config.CORRECTORS}
    replicate = {k: misses['replicate'][k]['D'] for k in config.CORRECTORS}
    missing = {k: sum(v is None for v in misses['F'][k].values()) / max(1, len(misses['F'][k])) for k in config.CORRECTORS}
    discrimination = {k: (state['validity'][k]['lower'] or -1) > config.VALIDITY_FLOOR for k in config.CORRECTORS}
    sets = run['sets']
    return oc.realised(miss_rates, replicate, missing, discrimination,
                       lambda world: seeding.twister(seed, 'sham|oc|' + world), runs=runs,
                       n_f=len(sets['F_planted']), n_g=len(sets['G_planted']), n_rep=len(sets['replicate']))


def interval_method(run, state, resamples=config.BOOTSTRAP_RESAMPLES):
    """Every label recomputed with the percentile bootstrap; 'interval-method-dependent' where any label differs."""
    seed = bytes.fromhex(run['seed_hex'])
    out, differs = {}, False
    for pair in config.PRIMARY_PAIRS:
        reading = state['pairs_F'][pair]
        rng = seeding.twister(seed, 'bootstrap|F|%s|%s' % pair)
        boot = stats.bootstrap(reading['counts'], rng, resamples)
        label = boot['label'] if boot else config.INSUFFICIENT
        out['F|%s|%s' % pair] = {'delta_label': reading['label'], 'bootstrap': boot, 'bootstrap_label': label}
        differs = differs or label != reading['label']
    for pair, reading in state['pairs_G'].items():
        rng = seeding.twister(seed, 'bootstrap|G|%s|%s' % pair)
        boot = stats.bootstrap(reading['counts'], rng, resamples)
        delta_banks = bool(reading['intervals']) and reading['intervals']['lo95'] > config.MARGIN
        boot_banks = bool(boot) and boot.get('lo95') is not None and boot['lo95'] > config.MARGIN
        out['G|%s|%s' % pair] = {'delta_lo95_above_margin': delta_banks, 'bootstrap': boot,
                                 'bootstrap_lo95_above_margin': boot_banks}
        differs = differs or delta_banks != boot_banks
    return out, differs


def readings(run, state, misses, result):
    sets, items = run['sets'], run['items']
    out = {}
    order = list(result.get('refuting_panels') or [])
    order += [p for p in config.PANELS if p not in order]
    out['attribution'] = [dict(state['attribution_readings'][p], panel=p) for p in order]
    out['attribution'].append(dict(state['attribution_readings']['pooled'], panel='pooled'))
    common = [t for t in sets['F_planted'] if all(misses['F'][k].get(t) is not None for k in config.CORRECTORS)]
    out['cross_engine_level'] = {
        'mean_D_cross_pairs_different_procedures': _mean([state['pairs_F'][p]['D'] for p in config.CROSS_DIFFERENT]),
        'share_missed_by_every_reviewer': (sum(all(misses['F'][k][t] for k in config.CORRECTORS) for t in common)
                                           / len(common)) if common else None}
    instruction = stats.contrast(misses['F'], sets['F_planted'], list(config.CROSS_SAME), list(config.CROSS_DIFFERENT))
    out['instruction'] = instruction
    out['decomposition'] = {'replicate_log_ratio': {k: misses['replicate'][k]['D'] for k in config.CORRECTORS},
                            'within_engines_mean_D': _mean([state['pairs_F'][p]['D'] for p in config.PRIMARY_PAIRS]),
                            'across_engines_mean_D': _mean([state['pairs_F'][p]['D'] for p in config.CROSS_PAIRS])}
    class_of = {t: items[t]['class'] for t in sets['F_planted']}
    out['class_composition'] = {'%s|%s' % p: stats.class_composition(misses['F'][p[0]], misses['F'][p[1]],
                                                                      sets['F_planted'], class_of)
                                for p in config.PRIMARY_PAIRS}
    by_class = {}
    for k in config.CORRECTORS:
        for t in sets['F_planted']:
            v = misses['F'][k][t]
            cell = by_class.setdefault(class_of[t], {}).setdefault(k, [0, 0])
            if v is not None:
                cell[0] += (not v)
                cell[1] += 1
    out['catch_rate_by_class'] = {c: {k: (n[0] / n[1] if n[1] else None) for k, n in v.items()} for c, v in by_class.items()}
    out['candidate_misreadings'] = sorted(
        c for c, v in by_class.items()
        if all(n[1] and (1 - n[0] / n[1]) > config.MISREADING_SHARE for n in v.values()) and len(v) == len(config.CORRECTORS))
    identical, total = 0, 0
    for k in config.CORRECTORS:
        for t in sets['replicate']:
            a = run['decisions'].get(k, {}).get('F', {}).get(t) or {}
            b = run['decisions'].get(k, {}).get('R', {}).get(t) or {}
            if a.get('decision') is not None and b.get('decision') is not None:
                total += 1
                identical += (a.get('text_sha256') == b.get('text_sha256') and a.get('output_tokens') == b.get('output_tokens'))
    out['replicate_identity'] = {'identical': identical, 'pairs': total, 'share': identical / total if total else None}
    rates = {}
    for k in config.CORRECTORS:
        sound = [_decision(run, k, 'F', t)[0] for t in sets['F_sound']]
        miss = _share(misses['F'][k].values())
        decided_sound = sum(d is not None for d in sound)
        rates[k] = {'catch_F': None if miss is None else 1 - miss,
                    'false_alarm_F': (sum(d == 'REJECT' for d in sound) / decided_sound) if decided_sound else None,
                    'control_catch': state['validity'][k]['control_catch'], 'validity': state['validity'][k]}
    out['rates'] = rates
    out['control_joint_misses'] = {'%s|%s' % p: stats.pair_reading(misses['control'][p[0]], misses['control'][p[1]],
                                                                   sets['control'])['counts']
                                   for p in config.PRIMARY_PAIRS + config.CROSS_PAIRS}
    missing_by = {}
    for k in config.CORRECTORS:
        for t in sets['F_planted'] + sets['G_planted']:
            c = missing_by.setdefault(items[t]['class'], [0, 0])
            c[0] += _decision(run, k, 'F', t)[0] is None
            c[1] += 1
    out['missingness_by_class'] = {c: v[0] / v[1] for c, v in missing_by.items()}
    by_block = {}
    for k in config.CORRECTORS:
        for tag, entries in run['decisions'].get(k, {}).items():
            for t, entry in entries.items():
                cell = by_block.setdefault(str((entry or {}).get('planned_block')), [0, 0])
                cell[0] += (entry or {}).get('decision') is None
                cell[1] += 1
    out['missingness_by_block'] = {b: v[0] / v[1] for b, v in by_block.items() if v[1]}
    drift = {}
    for k in config.CORRECTORS:
        for block in config.BLOCKS:
            for t in sets['drift']:
                item = items[t]
                if item['kind'] == 'sound':
                    continue
                d = _decision(run, k, 'D%d' % block, t)[0]
                cell = drift.setdefault(str(block), [0, 0])
                if d is not None:
                    cell[0] += d == 'REJECT'
                    cell[1] += 1
    out['drift_catch_by_block'] = {b: (v[0] / v[1] if v[1] else None) for b, v in drift.items()}
    phis = [stats.phi_correlation(misses['F'][p[0]], misses['F'][p[1]], sets['F_planted']) for p in config.PRIMARY_PAIRS]
    phis = [x for x in phis if x is not None]
    out['common_pairwise_correlation'] = {'value': (sum(phis) / len(phis)) if phis else None,
                                          'status': 'a labelled projection input, never a verdict'}
    seed = bytes.fromhex(run['seed_hex'])
    shams = {}
    for p in config.PRIMARY_PAIRS:
        r = state['pairs_F'][p]
        if r['a'] and r['b'] and r['N']:
            rng = seeding.twister(seed, 'sham|%s|%s' % p)
            shams['%s|%s' % p] = stats.sham_pair(rng, r['a'], r['b'], r['N'])['label']
    out['sham_pairs'] = {'labels': shams, 'status': 'a pipeline check: seeded random reviewers at each reviewer\'s own '
                                                    'miss rate; never a verdict'}
    out['deviation_counts'] = run.get('deviations', {})
    out['spend_tokens_attempts'] = run.get('spend', {})
    return out


def require_attributes(run):
    """The four attributes are recorded for each reviewer before any fault is scored (text 344-40): the analysis
    refuses to run without the scaling class of every admitted engine's reviewers."""
    attributes = run.get('attributes') or {}
    missing = [k for k in config.CORRECTORS if run['engines'][config.corrector_engine(k)]['admitted']
               and not (attributes.get(k) or {}).get('scaling_class')]
    if missing:
        raise RuntimeError('STOP: the four attributes of %s are not recorded (no scaling class); the analysis does not '
                           'run without them' % ', '.join(missing))
    return attributes


def attribute_lines(attributes):
    """Each reviewer's four attributes, the scaling class printed as an attribute its panel shares."""
    lines = ['The four attributes of each reviewer, recorded before any fault was scored:']
    for k in config.CORRECTORS:
        a = attributes.get(k)
        if not a:
            continue
        substrate = a.get('substrate') or NOT_RECORDED
        if a.get('recorded_model'):
            substrate += ', its model field recorded at admission as ' + a['recorded_model']
        lines.append('%s: lineage %s; substrate %s; training provenance %s, read %s; scaling class %s, an attribute '
                     'panel %s shares.' % (k, a.get('lineage') or NOT_RECORDED, substrate, a.get('provenance') or NOT_RECORDED,
                                          a.get('provenance_read_utc') or NOT_RECORDED,
                                          a.get('scaling_class') or NOT_RECORDED, config.corrector_engine(k)))
    return lines


def deviation_lines(counts):
    """The deviation record's counts by kind, engine, procedure, set and block (text 344-79)."""
    counts = counts or {}
    lines = ['The deviation record: %d events, by kind, engine, procedure, set and block.' % sum(counts.values())]
    for key, n in sorted(counts.items()):
        kind, engine, procedure, belongs, block = (key.split('|') + [NOT_RECORDED] * 5)[:5]
        lines.append('%s: %d (engine %s, procedure %s, set %s, block %s).' % (kind, n, engine, procedure, belongs, block))
    return lines


def spend_lines(spend):
    """Tokens, attempts, holds and spend (text 344-83)."""
    spend = spend or {}
    lines = ['Tokens, attempts, holds and spend:']
    for engine, e in sorted((spend.get('engines') or {}).items()):
        req, att, tok, held = (e.get('requests') or {}), (e.get('attempts') or {}), (e.get('tokens') or {}), (e.get('holds') or {})
        lines.append('%s: %d requests and %d admission requests; %d attempts sent, %d replies, %d provider faults, '
                     '%d expired, %d rejected; tokens %d input, %d output, %d of them reasoning; %d holds recorded, '
                     '%d released; USD %.4f charged.'
                     % (engine, req.get('run', 0), req.get('admission', 0), att.get('sent', 0), att.get('replies', 0),
                        att.get('faults', 0), att.get('expired', 0), att.get('rejected', 0), tok.get('input', 0),
                        tok.get('output', 0), tok.get('reasoning', 0), held.get('recorded', 0), held.get('released', 0),
                        e.get('charged_usd', 0.0)))
    for engine, c in sorted((spend.get('calibrator') or {}).items()):
        tok = c.get('tokens') or {}
        statuses = ', '.join('%s %d' % (s, n) for s, n in sorted((c.get('statuses') or {}).items()))
        lines.append('%s: %d attempts (%s); tokens %d input, %d output, %d of them reasoning; USD %.4f charged.'
                     % (engine, c.get('attempts', 0), statuses or 'none', tok.get('input', 0), tok.get('output', 0),
                        tok.get('reasoning', 0), c.get('charged_usd', 0.0)))
    journal = spend.get('journal') or {}
    for key, usd in sorted((journal.get('settled_usd_by_budget_key') or {}).items()):
        cap = config.CAPS_USD.get(key)
        lines.append('Spend under %s: USD %.4f%s.' % (key, usd, '' if cap is None else ' of its cap of USD %.2f' % cap))
    if journal:
        lines.append('Holds open in the journal: %d; recovery entries that release a call: %d.'
                     % (journal.get('open_holds', 0), journal.get('released', 0)))
    if spend.get('luna_cache_write_bound_usd') is not None:
        lines.append('GPT-6 Luna: at most USD %.4f more, had every input token been charged as a twelve-hour cache '
                     'write; its settlement assumes no write.' % spend['luna_cache_write_bound_usd'])
    return lines



def _mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def analyse(run, *, oc_runs=config.OC_RUNS, bootstrap_resamples=config.BOOTSTRAP_RESAMPLES, emit=print):
    """The one look: the realised operating characteristic first, then the mark, the readings and the words. It
    refuses to run without the four attributes of every admitted engine's reviewers."""
    attributes = require_attributes(run)
    state, misses = assemble(run)
    characteristic = operating_characteristic(run, state, misses, oc_runs)
    emit('The operating characteristic at the realised values (prediction-side): ' + json.dumps(characteristic['worlds'], sort_keys=True))
    result = verdict.mark(state)
    labels = []
    if result['on_one_family']:
        labels.append('on one family')
    strict_state, _ = assemble(run, strict=True)
    strict_mark = verdict.mark(strict_state)['mark']
    if strict_mark != result['mark']:
        labels.append('catch-definition-dependent')
    as_miss = verdict.mark(assemble(run, missing_as='miss')[0])['mark']
    as_catch = verdict.mark(assemble(run, missing_as='catch')[0])['mark']
    if as_miss != result['mark'] or as_catch != result['mark']:
        labels.append('missingness-dependent')
    intervals, differs = interval_method(run, state, bootstrap_resamples)
    if differs:
        labels.append('interval-method-dependent')
    result['labels'] = labels
    words = sentences.compose(result, state, run['analysis_date'])
    record = {
        'study_id': config.STUDY_ID, 'unit': config.UNIT_CODE, 'analysis_date': run['analysis_date'],
        'operating_characteristic': characteristic,
        'mark': result, 'kill_condition_holds': verdict.kill_condition(state),
        'pairs_F': {'%s|%s' % p: _pair_json(state['pairs_F'][p]) for p in state['pairs_F']},
        'pairs_G': {'%s|%s' % p: _pair_json(r) for p, r in state['pairs_G'].items()},
        'attainability': {'%s|%s' % p: v for p, v in state['attainability'].items()},
        'sensitivity': {'%s|%s' % p: v for p, v in state['sensitivity'].items()},
        'validity': state['validity'], 'panels': state['panels'], 'replicate': state['replicate'],
        'readings': readings(run, state, misses, result), 'interval_method': intervals,
        'other_marks': {'strict_catches': strict_mark, 'missing_as_miss': as_miss, 'missing_as_catch': as_catch},
        'words': words, 'gate_problems': run['gate_problems'], 'attributes': attributes,
    }
    record['report_lines'] = (attribute_lines(attributes) + deviation_lines(run.get('deviations'))
                              + spend_lines(run.get('spend')))
    return record


def _pair_json(r):
    return {k: r[k] for k in ('N', 'q', 'a', 'b', 'D', 'se', 'counts', 'left_out', 'intervals', 'label')}


def analyse_once(run, folder, **kwargs):
    """Run the analysis once: refuse if its record exists; write the record and the report; print the SHA-256."""
    folder = Path(folder)
    path = folder / 'ANALYSIS-RECORD.json'
    if path.exists():
        raise RuntimeError('The analysis has run; it is run once and its record is never replaced')
    record = analyse(run, **kwargs)
    folder.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, indent=2, sort_keys=True, default=str).encode('utf-8') + b'\n'
    with path.open('xb') as f:
        f.write(data)
    digest = hashlib.sha256(data).hexdigest()
    report = ('\n\n'.join(record['words']) + '\n\n' + '\n'.join(record['report_lines'])
              + '\n\nThe SHA-256 of the analysis record: ' + digest + '\n')
    (folder / 'REPORT.txt').write_text(report, encoding='utf-8')
    print(report)
    return record, digest
