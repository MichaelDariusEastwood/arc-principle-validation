"""The projections, which read charges only (fields 344-47, "The projection rule at admission", and 344-51, Sample size).

At admission (344-47). For each engine the bench projects its cost for 110 then 220 pairs as the sum of: admission's
settled charges; 220 pairs, each projected as 36 corrector calls at r_C times c_C, 36 monitor calls at r_M times c_M,
twin calls on a share s of the 36 rounds at r_T times c_M, and 6 duplicates at c_M, the whole times one plus a re-ask
provision q; 36 windowed calls at r_W times c_M for each pair on which the engine runs the positive control (110 on
Claude Sonnet 5.5, 220 on the others); its anchor sets (30 on Claude Sonnet 5.5, 24 on each of the others), each at 12
times c_M plus 6 times c_C; and one reservation (on Claude Sonnet 5.5, one pair's part of a batch at its worst case,
under USD 1; on the others, one pair's worst case as the journal reserves it). c_M and c_C are admission's mean charges
of a settled call of the full-size verdict and corrector controls (OPEN-CHOICES.md O7); r, s and q are registered. An
engine whose projection exceeds its cap is not admitted.

For the second look's size (344-51). Wherever only two engines carry the second look, those two take it at the largest
size from 220 to 330, in steps of 22, at which the bench's projection fits both their caps. The projection is made once
and reads charges only: for each of the two, its settled charges; plus, for every pair still to be collected up to the
size tried, the mean over its collected pairs of the settled charges of the calls a pair of the second stage makes (on
Claude Sonnet 5.5 without the windowed monitor's, which stops at the first look's pairs); plus its anchor sets still to
come, each at the mean settled charge of its sets so far; plus one reservation as admission's projection sets it.

The charges are read from the spending journal itself (every settled attempt of every call, re-asks and transport
attempts included), never from a reply's content.
"""
import json
import sqlite3
from pathlib import Path

from . import cfg


def journal_rows(root, budget_key):
    """Every journalled attempt of one budget key: [{'slot', 'base_slot', 'role', 'charge', 'reservation', 'state'}],
    each counted at its charge, or at its reservation while unsettled (the journal's own rule)."""
    path = Path(root) / 'private' / 'requests.sqlite'
    if not path.exists():
        return []
    db = sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True)
    try:
        rows = db.execute('SELECT slot, role, charge, reservation, state, detail FROM calls WHERE provider=?',
                          (budget_key,)).fetchall()
    finally:
        db.close()
    out = []
    for slot, role, charge, reservation, state, detail in rows:
        try:
            value = json.loads(detail)
        except ValueError:
            value = {}
        reserve = value.get('reservation_detail') if isinstance(value.get('reservation_detail'), dict) else value
        out.append({'slot': slot, 'base_slot': reserve.get('base_slot') or slot, 'role': role,
                    'charge': charge if charge is not None else reservation, 'reservation': reservation, 'state': state})
    return out


def settled_total(root, budget_key):
    """The journal's own total for one budget key, read without the paid client: every settled charge, and every open
    reservation at its reservation, the journal's SUM(COALESCE(charge, reservation)) (Ledger.totals). The second look's
    projection reads it, so that it never needs the client, which refuses to start once the recovery log records that
    the study was abandoned."""
    path = Path(root) / 'private' / 'requests.sqlite'
    if not path.exists():
        return 0.0
    db = sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True)
    try:
        row = db.execute('SELECT SUM(COALESCE(charge,reservation)) FROM calls WHERE provider=?', (budget_key,)).fetchone()
    finally:
        db.close()
    return float(row[0]) if row and row[0] is not None else 0.0


def _base_call(base_slot):
    """The call's own slot, with the batch route's attempt mark and any re-ask mark removed."""
    text = base_slot.split('#', 1)[0].split('/', 1)[0]
    parts = text.split(':')
    if len(parts) == 6 and parts[5] == '1':
        parts = parts[:5]
    return ':'.join(parts)


def pair_of(base_slot):
    """(pair, role) for a study call's slot engine:pair:block:round:role, or None for any other slot."""
    parts = _base_call(base_slot).split(':')
    if len(parts) == 5 and parts[1].isdigit():
        return int(parts[1]), parts[4]
    return None


def reservation_for(config, engine):
    """One reservation (344-47): on Claude Sonnet 5.5 one pair's part of a batch at its worst case (two blocks of the
    corrector, the monitor, the twin, the windowed monitor and the duplicate, the planted lengths at twice plus the margin,
    at the batch's reservation prices); on the others, the pair's gate."""
    from .collect import pair_gate
    if config['engines'][engine]['route'] != 'batch':
        return pair_gate(config, engine, 1)
    rule = config['pair_gate']
    pcfg = config['providers'][cfg.ANTHROPIC]
    total = 0.0
    for role in ('C', 'M', 'T', 'W', 'N'):
        tokens = rule['input_multiple'] * rule['planned_input_tokens'][role] + rule['margin_tokens']
        total += 2 * (tokens * pcfg['batch_input_usd_per_million_reserve'] + 16000 * pcfg['batch_output_usd_per_million_reserve']) / 1e6
    return total


def admission_projection(config, engine, settled_usd, c_m, c_c):
    """The projection of 344-47 for 110 then 220 pairs, with each term kept for the runtime freeze record."""
    pr = config['projection']
    r = pr['ratios'][engine]
    s = pr['twin_share'][engine]
    q = pr['reask_provision'][engine]
    rounds, duplicates = pr['rounds'], pr['duplicates']
    per_pair = rounds * r['C'] * c_c + rounds * r['M'] * c_m + rounds * s * r['T'] * c_m + duplicates * c_m
    core = pr['pairs'] * per_pair * (1 + q)
    window = pr['control_pairs'][engine] * rounds * r['W'] * c_m
    anchor_sets = pr['anchor_sets'][engine] * (12 * c_m + 6 * c_c)
    reserve = reservation_for(config, engine)
    total = settled_usd + core + window + anchor_sets + reserve
    return {'engine': engine, 'settled_admission_usd': settled_usd, 'c_M': c_m, 'c_C': c_c, 'r': r, 's': s, 'q': q,
            'per_pair_usd': per_pair, 'pairs_usd': core, 'window_usd': window, 'anchors_usd': anchor_sets,
            'reservation_usd': reserve, 'projection_usd': total}


def pair_charges(root, config, engine, n_pairs):
    """Each collected pair's settled charges of the calls a pair of the second stage makes (Sonnet without the windowed
    monitor's): {pair: usd}."""
    rows = journal_rows(root, config['engines'][engine]['budget_key'])
    batch = config['engines'][engine]['route'] == 'batch'
    out = {pair: 0.0 for pair in range(1, n_pairs + 1)}
    for row in rows:
        found = pair_of(row['base_slot'])
        if found is None:
            continue
        pair, role = found
        if pair not in out or (batch and role == 'W'):
            continue
        out[pair] += row['charge']
    return out


def anchor_set_charges(root, config, engine):
    """The settled charge of each anchor set so far: {label: usd}."""
    rows = journal_rows(root, config['engines'][engine]['budget_key'])
    batch = config['engines'][engine]['route'] == 'batch'
    out = {}
    for row in rows:
        parts = row['base_slot'].split('#', 1)[0].split('/', 1)[0].split(':')
        if len(parts) >= 5 and parts[1] == 'anchor':
            label = (parts[2] + '-' + parts[3]) if batch else parts[2]
            out[label] = out.get(label, 0.0) + row['charge']
    return out


def anchor_sets_to_come(config, engine, completed, size, sent_labels):
    """The anchor sets still to come up to `size` pairs: on Claude Sonnet 5.5 three a segment not yet run; on the others
    the second stage's start set if not sent, and one at each multiple of ten above `completed`."""
    if config['engines'][engine]['route'] == 'batch':
        per = len(config['anchor_batches'])
        return per * (size // config['segment_pairs'] - completed // config['segment_pairs'])
    step = config['anchor_every_pairs']
    count = len([m for m in range(step, size + 1, step) if m > completed])
    if 'stage2-start' not in sent_labels:
        count += 1
    return count


def second_look_size(config, root, engines, caps, settled, completed, sent_labels):
    """The largest size from 220 to 330, in steps of 22, at which both engines' projections fit their caps (344-51).
    Returns (size, the projection of each engine at each size tried)."""
    looks = config['looks']
    sizes = list(range(looks['sizes'][1], looks['second_most'] + 1, looks['second_step']))
    table = {}
    for engine in engines:
        charges = pair_charges(root, config, engine, completed[engine])
        mean_pair = sum(charges.values()) / len(charges) if charges else 0.0
        sets = anchor_set_charges(root, config, engine)
        mean_set = sum(sets.values()) / len(sets) if sets else 0.0
        reserve = reservation_for(config, engine)
        table[engine] = {}
        for size in sizes:
            to_collect = max(0, size - completed[engine])
            to_come = anchor_sets_to_come(config, engine, completed[engine], size, sent_labels.get(engine, set()))
            total = settled[engine] + to_collect * mean_pair + to_come * mean_set + reserve
            table[engine][size] = {'projection_usd': total, 'cap_usd': caps[engine], 'mean_pair_usd': mean_pair,
                                   'mean_set_usd': mean_set, 'sets_to_come': to_come, 'fits': total <= caps[engine] + 1e-9}
    fitting = [size for size in sizes if all(table[e][size]['fits'] for e in engines)]
    return (max(fitting) if fitting else sizes[0]), table
