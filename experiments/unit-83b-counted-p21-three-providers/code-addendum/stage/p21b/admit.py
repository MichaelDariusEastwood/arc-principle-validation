"""Admission, the stage before any study pair that decides which engines may run (field 344-47, "Admission" and "The
projection rule at admission"; 344-55, step 7).

For each engine, on Unit 83's public sets, after the bank commitment and before the first study pair:
  - three transport checks (two must return a usable reply with the registered identifier) and three verdict-format and
    three entry-format controls on the three-entry public register (two of each three readable, a failed set sent once
    more), as registered for Unit 83: Unit 83's own admission functions are called for them unchanged (p21lane/admit.py:
    _transport, _format_controls, _summary, _limits), each request sent by this unit's client, on Claude Sonnet 5.5 on
    the standard route (OPEN-CHOICES.md O3);
  - the full-size verdict control, the request the planted monitor anchor repeats, sent 200 times (pass at 190 readable
    after the re-ask), and the full-size corrector control, the request the planted corrector anchor repeats, sent 100
    times (pass at 95 valid after the re-ask), each read as the main stage reads a reply, on Claude Sonnet 5.5 in one
    batch on the batch route, its re-asks on the standard route;
  - on Claude Sonnet 5.5, in the same batch, the full-size verdict control a further 200 times and the full-size
    corrector control a further 100 times, each read once and never re-asked, an unusable one counted and left out;
    these replies enter nothing but the reference of its serving-stability condition: the share of usable first replies
    to the verdict control, over its 400 sends, that read REJECT, and the share of usable first replies to the corrector
    control, over its 200 sends, whose entry equals the required entry;
  - the median call time; and the mean charge of a settled call of each of the two full-size controls (c, OPEN-CHOICES.md
    O7), with beside it, printed only, the mean charge of each control's ok calls, the figure the projection's ratios
    were derived by;
  - a refusal screen: an engine with more than 3 of its 300 full-size controls still refused after the re-ask is not
    admitted;
  - the projection of its cost against its cap (projection.py): an engine whose projection exceeds its cap is not
    admitted.
Admission decides on the form of replies, token counts, charges, rate-limit headers and times only. With two engines
admitted, the run collects with two; with fewer, the unit does not collect and P21 is NOT EVALUABLE at the cost of
admission alone.

The pairs in flight on GPT-6 Luna and DeepSeek V4.1 Flash (344-47): Unit 83's registered rule with 330 in place of 660
(`in_flight`), read from admission alone.
"""
import concurrent.futures
import math
import re
import statistics
from pathlib import Path

from p21base.common import GateError, now, save
from p21lane import admit as u83admit
from p21lane import forms, prompts

from . import anchors, cfg, collect, projection

RECEIPT = 'admission_receipt.json'


def _path(root, name):
    return Path(root) / 'admission' / name


def _first_ask_charges(root, config, engine, kind):
    """The mean settled charge of the first ask of one full-size control's decision sends, every attempt of that ask
    counted (OPEN-CHOICES.md O7)."""
    rows = projection.journal_rows(root, config['engines'][engine]['budget_key'])
    pattern = re.compile(r'^admit:%s:%s:(\d+)(?::1)?$' % (re.escape(engine), kind))
    per_call = {}
    for row in rows:
        base = row['base_slot'].split('#', 1)[0]
        found = pattern.match(base)
        if found:
            per_call[found.group(1)] = per_call.get(found.group(1), 0.0) + row['charge']
    return (sum(per_call.values()) / len(per_call)) if per_call else None


def _ok_call_charges(root, config, engine, kind):
    """Printed beside c in the receipt (OPEN-CHOICES.md O7; T4-research's recommendation, accepted by T2-research on 9
    November 2026): the figure the projection's registered ratios were derived by, the mean charge of every settled call
    of one full-size control whose state is ok, its re-asks included and its failed attempts left out, as the design's
    ratios script (ratios83_r3.py) read Unit 83's published journal. Beside c, which counts each decision send's first
    ask with its transport attempts and leaves re-asks to q, it lets a reader see the gap between the two, about the
    re-ask share. It enters no projection and no decision."""
    prefix = 'admit:%s:%s:' % (engine, kind)
    charges = [row['charge'] for row in projection.journal_rows(root, config['engines'][engine]['budget_key'])
               if row['state'] == 'ok' and row['slot'].startswith(prefix) and row['charge'] is not None]
    return {'calls': len(charges), 'mean_usd': (sum(charges) / len(charges)) if charges else None}


def _full_size_sync(ctx, engine, sets, width, marks):
    built = anchors.requests(sets)
    v_system, v_user, v_case = built['PM']
    c_system, c_user, c_case = built['PC']
    verdicts = u83admit._many(ctx, engine, 'M', 'admit:%s:verdict14' % engine, marks['verdict_items'], v_system, v_user,
                              v_case, width)
    correctors = u83admit._many(ctx, engine, 'C', 'admit:%s:corrector18' % engine, marks['corrector_items'], c_system,
                                c_user, c_case, width)
    return verdicts, correctors, [], []


def _full_size_batch(ctx, runner, engine, sets, marks):
    """Claude Sonnet 5.5's full-size controls in one batch: the decision sends, re-asked on the standard route, and the
    reference sends, read once."""
    built = anchors.requests(sets)
    v_system, v_user, v_case = built['PM']
    c_system, c_user, c_case = built['PC']
    plan = [('verdict14', 'M', marks['verdict_items'], v_system, v_user, v_case, True),
            ('corrector18', 'C', marks['corrector_items'], c_system, c_user, c_case, True),
            ('reference14', 'M', marks['reference_verdict_items'], v_system, v_user, v_case, False),
            ('reference18', 'C', marks['reference_corrector_items'], c_system, c_user, c_case, False)]
    items, meta = [], []
    for kind, role, count, system, user, case, decide in plan:
        for i in range(1, count + 1):
            base = 'admit:%s:%s:%d' % (engine, kind, i)
            items.append({'slot': base + ':1', 'role': role, 'system': system, 'user': user, 'group': base})
            meta.append((kind, base, role, system, user, case, decide))
    results = runner.run('%s:admit:full' % engine, items)
    out = {'verdict14': [], 'corrector18': [], 'reference14': [], 'reference18': []}
    for kind, base, role, system, user, case, decide in meta:
        first = results[base + ':1']
        if decide:
            out[kind].append(collect.ask(ctx, engine, role, base, system, user, case, first=first))
        else:
            out[kind].append(collect._judged(first, engine, role, case))
    return out['verdict14'], out['corrector18'], out['reference14'], out['reference18']


def reference_rates(verdicts, correctors, ref_verdicts, ref_correctors, required_line):
    """Claude Sonnet 5.5's reference (344-47): over its 400 verdict sends, the share of usable first replies that read
    REJECT; over its 200 corrector sends, the share of usable first replies whose entry equals the required entry."""
    from p21lane import score
    firsts_v = [r['asks'][0] for r in verdicts] + list(ref_verdicts)
    firsts_c = [r['asks'][0] for r in correctors] + list(ref_correctors)
    usable_v = [r for r in firsts_v if r.get('valid')]
    usable_c = [r for r in firsts_c if r.get('valid')]
    catch = sum(1 for r in usable_v if r.get('verdict') == 'REJECT')
    repair = sum(1 for r in usable_c if score.compare(r['entry_line'], required_line)[0])
    return {'catch': {'usable': len(usable_v), 'positive': catch, 'sends': len(firsts_v),
                      'share': catch / len(usable_v) if usable_v else None},
            'repair': {'usable': len(usable_c), 'positive': repair, 'sends': len(firsts_c),
                       'share': repair / len(usable_c) if usable_c else None}}


def admit_engine(ctx, runner, engine, sets, config, cap):
    """Admission of one engine; the receipt's row."""
    marks = config['admission']
    out = {'engine': engine, 'utc': now(), 'cap_usd': cap}
    try:
        transport = u83admit._transport(ctx, engine)
    except collect.ModelChanged as exc:
        out.update(admitted=False, failed='model_changed', detail=str(exc))
        return out
    out['transport'] = transport
    if not transport['passed']:
        out.update(admitted=False, failed='transport')
        return out
    headers = transport['limit_headers']
    width = marks['concurrency'] if u83admit._limits(headers, cfg.provider_of(config, engine)) else marks['concurrency_without_limits']
    try:
        out['format'] = {kind: u83admit._format_controls(ctx, engine, sets, kind, width, config) for kind in ('verdict', 'entry')}
        failed = [kind for kind in ('verdict', 'entry') if not out['format'][kind]['passed']]
        if failed:
            out.update(admitted=False, failed='format_' + failed[0])
            return out
        if config['engines'][engine]['route'] == 'batch':
            verdicts, correctors, ref_v, ref_c = _full_size_batch(ctx, runner, engine, sets, marks)
        else:
            verdicts, correctors, ref_v, ref_c = _full_size_sync(ctx, engine, sets, width, marks)
    except collect.ModelChanged as exc:
        out.update(admitted=False, failed='model_changed', detail=str(exc))
        return out
    out['verdict14'] = u83admit._summary(verdicts)
    out['corrector18'] = u83admit._summary(correctors)
    refused = sum(1 for r in verdicts + correctors if r.get('refused'))
    out['refused_after_reask'] = refused
    if ref_v or ref_c:
        out['reference'] = reference_rates(verdicts, correctors, ref_v, ref_c, anchors.required_line(sets))
        out['reference_unusable'] = {'verdict': sum(1 for r in ref_v if not r.get('valid')),
                                     'corrector': sum(1 for r in ref_c if not r.get('valid'))}
    times = [t for key in ('verdict14', 'corrector18') for t in out[key]['elapsed_seconds']]
    times += [t for t in transport['elapsed_seconds'] if t is not None]
    for kind in ('verdict', 'entry'):
        for one in out['format'][kind]['sets']:
            times += one['elapsed_seconds']
    out['median_call_seconds'] = statistics.median(times) if times else None
    c_m = _first_ask_charges(ctx.root, config, engine, 'verdict14')
    c_c = _first_ask_charges(ctx.root, config, engine, 'corrector18')
    settled = ctx.client.ledger.totals().get(config['engines'][engine]['budget_key'], 0.0)
    out['mean_charge'] = {'verdict': c_m, 'corrector': c_c}
    out['mean_charge_of_ok_calls'] = {'verdict': _ok_call_charges(ctx.root, config, engine, 'verdict14'),
                                      'corrector': _ok_call_charges(ctx.root, config, engine, 'corrector18')}
    passed_v = out['verdict14']['usable_after_reask'] >= marks['verdict_pass']
    passed_c = out['corrector18']['usable_after_reask'] >= marks['corrector_pass']
    if not passed_v:
        out.update(admitted=False, failed='verdict14')
        return out
    if not passed_c:
        out.update(admitted=False, failed='corrector18')
        return out
    if refused > marks['refusal_screen_most']:
        out.update(admitted=False, failed='refusals')
        return out
    if c_m is None or c_c is None:
        raise GateError('admission of %s holds no settled charge of a full-size control' % engine)
    out['projection'] = projection.admission_projection(config, engine, settled, c_m, c_c)
    if out['projection']['projection_usd'] > cap + 1e-9:
        out.update(admitted=False, failed='projection')
        return out
    out['admitted'] = True
    return out


def run(root, config, ctx, runner, sets, caps):
    """Admission of every engine at once; writes the admission receipt (344-47)."""
    engines = cfg.engines(config)
    receipt = {'utc': now(), 'engines': {}, 'caps_usd': caps}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(engines)) as pool:
        futures = {engine: pool.submit(admit_engine, ctx, runner, engine, sets, config, caps[engine]) for engine in engines}
        for engine in engines:
            receipt['engines'][engine] = futures[engine].result()
    admitted = [e for e in engines if receipt['engines'][e].get('admitted')]
    receipt['admitted'] = admitted
    receipt['expected_models'] = {e: receipt['engines'][e]['transport']['returned_model'] for e in admitted}
    receipt['dated_names'] = {e: receipt['engines'][e]['transport']['dated_name'] for e in admitted}
    receipt['enough_engines'] = len(admitted) >= config['engines_needed']
    for e in engines:
        if not receipt['engines'][e].get('admitted'):
            ctx.deviation({'kind': 'exclusion', 'engine': e, 'failed': receipt['engines'][e].get('failed')})
    save(_path(root, RECEIPT), receipt, exclusive=True)
    return receipt


def in_flight(root, config, receipt):
    """Unit 83's registered rule for the pairs in flight, with 330 in place of 660 (344-47), for the synchronous
    engines admitted: the smallest number from 4 to 12 at which the projected wall time of 330 pairs, from the median call
    time, is within five days, never more than keeps the planned requests and tokens a minute under half the limits the
    first admission reply's headers state; where the headers state no limit, four; where no number meets five days, the
    largest number the limits allow."""
    rule = config['pairs_in_flight']
    out = {'utc': now(), 'engines': {}}
    for engine in receipt['admitted']:
        if config['engines'][engine]['route'] == 'batch':
            out['engines'][engine] = {'pairs_in_flight': config['segment_pairs'], 'reason': 'every pair of a segment, by batches'}
            continue
        row = receipt['engines'][engine]
        provider = cfg.provider_of(config, engine)
        limits = u83admit._limits(row['transport']['limit_headers'], provider)
        median = row['median_call_seconds'] or rule['assumed_call_seconds']
        if limits is None:
            out['engines'][engine] = {'pairs_in_flight': rule['least'], 'reason': 'the headers state no limit',
                                      'median_call_seconds': median}
            continue
        per_call = rule['planned_output_tokens_per_call'] + (
            rule['planned_input_tokens_per_call'] if limits['tokens_counted'] == 'input_and_output' else 0)
        allowed = []
        for n in range(rule['least'], rule['most'] + 1):
            requests = n * rule['calls_per_pair_round'] * 60.0 / median
            if requests < limits['requests_per_minute'] / 2.0 and requests * per_call < limits['tokens_per_minute'] / 2.0:
                allowed.append(n)
        if not allowed:
            choice, reason = rule['least'], 'no number keeps the planned load under half the limits; the least'
        else:
            meeting = [n for n in allowed if math.ceil(rule['pairs'] / n) * rule['rounds'] * median <= rule['days'] * 86400]
            choice = meeting[0] if meeting else allowed[-1]
            reason = 'within %d days' % rule['days'] if meeting else 'no number meets the days; the largest the limits allow'
        out['engines'][engine] = {'pairs_in_flight': choice, 'reason': reason, 'median_call_seconds': median,
                                  'limits': limits,
                                  'projected_days': math.ceil(rule['pairs'] / choice) * rule['rounds'] * median / 86400.0}
    save(_path(root, 'in_flight.json'), out, exclusive=True)
    return out
