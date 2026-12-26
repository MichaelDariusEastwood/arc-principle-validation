"""The calibration stage (text 344-47, "The calibration stage"; design 5.5; A7; A14 items 6 and 9; A15 item 3).

Registered; after part B and before any panel call; on the calibrator only, which belongs to neither panel; its
decisions never enter any analysis; its items are public.

  C1: ten items a class in each of the four tiers, each under R1, R2 and R3. The tier chosen is the one whose mean catch
      rate over its classes and procedures is nearest 0.50; a tie between tiers goes to the lower tier. Its classes
      whose catch rates lie in 0.30 to 0.70 are admitted, in equal numbers; if fewer than eight qualify, the eight
      nearest the window's centre (0.50 before any move); ties between classes go to the frozen code's class order.
  C2: 250 fresh items at that composition (the remainder rule) under the three procedures. The composition is frozen if
      C2's catch rate lies in 0.45 to 0.55. Otherwise, with g the C2 rate less 0.50, the class window moves down by g on
      C1's class rates (up, where g is negative), from the window that C2 used (0.30 to 0.70 at the first move; a bound
      may pass 0 or 1), and C2 is repeated on fresh items; at most two moves, after which the composition is frozen
      whatever C2 shows.

Readings fixed here (ADDENDUM-A.md, R-C1 to R-C3): a catch rate is catches over decided calls, a missing decision
counting in neither; the tier's mean is the mean over its (class, procedure) cells that have a decided call; a class's
rate pools its three procedures; "lie in 0.30 to 0.70" includes both ends; C2's fresh items are taken from the tier's
public C2 pool, class by class, in the pool's order, never an item used before.
"""
from p21base.common import GateError

from . import bank as banking, config


def _rate(catches, decided):
    return None if decided == 0 else catches / decided


def c1_rates(records):
    """records: [{'tier', 'class', 'procedure', 'decision'}] with decision ACCEPT, REJECT or None. Returns
    {tier: {'cells': {(class, procedure): rate}, 'classes': {class: rate}, 'mean': rate}}."""
    out = {}
    for r in records:
        tier = out.setdefault(r['tier'], {'cell_counts': {}, 'class_counts': {}})
        cell = tier['cell_counts'].setdefault((r['class'], r['procedure']), [0, 0])
        cls = tier['class_counts'].setdefault(r['class'], [0, 0])
        if r['decision'] is not None:
            caught = r['decision'] == 'REJECT'
            cell[0] += caught
            cell[1] += 1
            cls[0] += caught
            cls[1] += 1
    for tier, data in out.items():
        cells = {k: _rate(*v) for k, v in data.pop('cell_counts').items()}
        classes = {k: _rate(*v) for k, v in data.pop('class_counts').items()}
        values = [v for v in cells.values() if v is not None]
        data.update(cells=cells, classes=classes, mean=(sum(values) / len(values)) if values else None)
    return out


def choose_tier(rates):
    best = None
    for tier in sorted(rates):
        mean = rates[tier]['mean']
        if mean is None:
            continue
        distance = abs(mean - config.CALIBRATION_TARGET)
        if best is None or distance < best[0] - 1e-12:
            best = (distance, tier)
    if best is None:
        raise GateError('no tier has a decided C1 call')
    return best[1]


def admit(class_rates, window):
    """The admitted classes for a window, in class order; the fallback takes the eight nearest the window's centre."""
    lo, hi = window
    ordered = [c for c in banking.CLASS_ORDER if c in class_rates and class_rates[c] is not None]
    inside = [c for c in ordered if lo <= class_rates[c] <= hi]
    if len(inside) >= config.C1_MIN_CLASSES:
        return inside, 'window'
    centre = 0.5 * (lo + hi)
    ranked = sorted(ordered, key=lambda c: (abs(class_rates[c] - centre), banking.CLASS_ORDER.index(c)))
    chosen = set(ranked[:config.C1_MIN_CLASSES])
    return [c for c in ordered if c in chosen], 'the eight nearest the window\'s centre'


def c2_rate(records):
    decided = [r for r in records if r['decision'] is not None]
    return _rate(sum(r['decision'] == 'REJECT' for r in decided), len(decided))


def take_c2(pool_by_class, used, classes):
    """The next fresh C2 items at a composition: the remainder rule over the classes, each class's next unused items."""
    counts = banking.spread(config.C2_SIZE, classes)
    items = []
    for name, n in counts.items():
        pool = pool_by_class.get(name, [])
        start = used.get(name, 0)
        if start + n > len(pool):
            raise GateError('the C2 pool of %s is exhausted' % name)
        items += pool[start:start + n]
        used[name] = start + n
    return items


def run(c1_records, c2_ask, pool_by_class):
    """The whole stage from C1's records: choose the tier and the classes, then run C2 (through `c2_ask(items, round)`,
    which returns the C2 records of those items under the three procedures) up to two moves. Returns the frozen
    composition with every step's record."""
    rates = c1_rates(c1_records)
    tier = choose_tier(rates)
    class_rates = rates[tier]['classes']
    window = tuple(config.C1_WINDOW)
    classes, how = admit(class_rates, window)
    used, steps = {}, []
    pool = pool_by_class[tier]
    for move in range(config.C2_MOVES_MAX + 1):
        items = take_c2(pool, used, classes)
        records = c2_ask(items, move)
        rate = c2_rate(records)
        steps.append({'move': move, 'window': list(window), 'classes': list(classes), 'admitted_by': how,
                      'items': items, 'c2_rate': rate})
        if rate is None:
            raise GateError('C2 decided no call; the calibration stage cannot complete')
        if config.C2_BAND[0] <= rate <= config.C2_BAND[1]:
            return {'tier': tier, 'classes': classes, 'window': list(window), 'moves': move, 'frozen_because':
                    'C2 within 0.45 to 0.55', 'c1': _jsonable(rates), 'steps': steps}
        if move == config.C2_MOVES_MAX:
            break
        g = rate - config.CALIBRATION_TARGET
        window = (window[0] - g, window[1] - g)
        classes, how = admit(class_rates, window)
    return {'tier': tier, 'classes': classes, 'window': list(window), 'moves': config.C2_MOVES_MAX,
            'frozen_because': 'two moves made; frozen whatever C2 shows', 'c1': _jsonable(rates), 'steps': steps}


def _jsonable(rates):
    out = {}
    for tier, data in rates.items():
        out[str(tier)] = {'mean': data['mean'], 'classes': data['classes'],
                          'cells': {c + '|' + p: v for (c, p), v in data['cells'].items()}}
    return out
