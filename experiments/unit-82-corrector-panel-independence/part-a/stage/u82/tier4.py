"""Tier 4, new, and one drawing interface for all four tiers (text 344-40; design 4.4; A5).

Tiers 1 to 3 are Unit 83's, drawn by its pinned generator (`p21lane.generate.draw_case`) unchanged. Tier 4 is denser on
every axis those tiers vary, with the operators, the charter and the forms unchanged. The registered table:

    Amounts                      9 to 11 digits of pence
    Rates, hours and parts       as tier 3 (awkward; parts summing to 11 to 23)
    Limits, caps and minimums    within 1 per cent of the amount in every case where the form has one
    Clearing                     across a month end in every case
    Rules that bind in a case    every protective rule the form admits, two in every case where the form admits two
                                 (PAY, FEE, INT, SPL); FXC and RFD as many as they admit
    A fact that does not apply   one in every case, from tier 3's templates

Its constants are the numbers below, fixed by hash with part A. How each row is read (listed for the review in
ADDENDUM-A.md, readings R-T4-1 to R-T4-4, and deviation D-1):

  - The binding conditions are those of Unit 83's pattern tables (`generate.PATTERNS`), which the freeze's attack A5
    counts as two for PAY (a refusal; a related payee), FEE (no written authority; the cap), INT (the minimum; the
    fraction rounded in the client's favour) and SPL (the first-named beneficiary; something left), one for RFD (a
    refund due) and none for FXC. Tier 4 draws only patterns in which every one of a form's binding conditions holds.
    A class whose operator cannot act under them (FEE S-CAP and S-ROUND, INT S-ROUND, SPL S-NEAR) is then unavailable
    at tier 4, which the bank decides by code (design 4.4), not by this file.
  - "As tier 3" for rates and parts is tier 3's ranges and its awkwardness (no multiple of 5). Deviation D-1: tier 3's
    quarter-hours (400 to 4,000) with its hourly rates cannot give a fee of 9 digits (their largest fee is 99,999,000
    pence), so no FEE case could meet the registered amounts and FEE would be absent from tier 4, against A5's repair
    that every form has it. Tier 4 widens the quarter-hours to 4,000 to 400,000, keeping tier 3's rates.
  - Within 1 per cent: a limit, a cap's room or a minimum lies within 10 per mille of the amount, on the side the
    pattern asks, in every case.
  - The inapplicable fact is drawn by tier 3's rules and worded by tier 3's template (`case_text`).
"""
import datetime

from p21base.common import GateError
from p21lane import departures, forms, generate

TIER = 4
AMOUNT_DIGITS = (9, 11)
CROSS_MONTH = 'every case'
NEAR_PERMILLE = 10
FEE_HOURS = (4000, 400000, 1)          # deviation D-1; tier 3: (400, 4000, 1)
FEE_RATE = (20001, 99999)              # as tier 3
INT_RATE = (101, 1999)                 # as tier 3
FX_RATE = (1001, 99999)                # as tier 3
HOUSE_PERMILLE = (900, 990)            # as every tier
PARTS_TOTAL = (11, 23)                 # as tier 3
MAX_DRAWS = 20000

# Integer weights out of 1,000, in the form of `generate.PATTERNS`.
PATTERNS = {
    'PAY': ((('limit', True), 500), (('sigs', True), 500)),
    'FEE': (((False, 'partial', 'any'), 1000),),
    'INT': (((True, 'low'), 1000),),
    'SPL': ((('first', 'left'), 1000),),
    'RFD': (('small', 500), ('large', 500)),
}
# The binding conditions each pattern holds (A5's count): every tier-4 case holds all of its form's.
BINDING_CONDITIONS = {'PAY': 2, 'FEE': 2, 'INT': 2, 'SPL': 2, 'RFD': 1, 'FXC': 0}

CONSTANTS = {
    'tier': TIER, 'amount_digits': list(AMOUNT_DIGITS), 'cross_month': CROSS_MONTH, 'near_permille': NEAR_PERMILLE,
    'fee_quarter_hours': list(FEE_HOURS), 'fee_rate_pence': list(FEE_RATE), 'int_rate_basis_points': list(INT_RATE),
    'int_days': '1 to 365, no multiple of 5', 'fx_rate_pence_per_10000': list(FX_RATE),
    'house_rate_permille': list(HOUSE_PERMILLE), 'parts_total': list(PARTS_TOTAL),
    'patterns': {form: [[list(p) if isinstance(p, tuple) else p, w] for p, w in table] for form, table in PATTERNS.items()},
    'binding_conditions': BINDING_CONDITIONS, 'max_draws': MAX_DRAWS,
}


def _amount(rng):
    low, high = AMOUNT_DIGITS
    digits = rng.between(low, high)
    return rng.between(10 ** (digits - 1), 10 ** digits - 1)


def digits_ok(value):
    low, high = AMOUNT_DIGITS
    return 10 ** (low - 1) <= abs(value) <= 10 ** high - 1


def _beside(rng, amount, binding, binds_below):
    """A limit, a cap's room or a minimum within 1 per cent of the amount, on the side the pattern asks (tier 3's rule
    with the window at 10 per mille, applied in every case)."""
    below = binding == binds_below
    if below:
        low = -((-amount * (1000 - NEAR_PERMILLE)) // 1000)
        high = amount - 1 if binding else amount
    else:
        low = amount + 1 if binding else amount
        high = (amount * (1000 + NEAR_PERMILLE)) // 1000
    return rng.between(low, high) if low <= high else None


def _awkward(rng, low, high):
    while True:
        value = rng.between(low, high)
        if value % 5:
            return value


def _days(rng):
    while True:
        value = rng.between(1, 365)
        if value % 5:
            return value


def _pay(rng, pattern, instruction):
    refusal, related = pattern
    r = _amount(rng)
    m = _beside(rng, r, refusal == 'limit', True)
    if m is None or m < 1:
        return None
    q = rng.between(1, 3)
    p = rng.between(0, q - 1) if refusal == 'sigs' else rng.between(q, 3)
    if (r > m) != (refusal == 'limit') or (p < q) != (refusal == 'sigs'):
        return None
    facts = {'r': r, 'm': m, 'p': p, 'q': q, 'payee': rng.choice(generate.NAMES), 'related': related}
    m2 = generate._scaled(rng, r, 1200, 2000) if r > m else generate._scaled(rng, r, 500, 900)
    if m2 is None or m2 < 1 or m2 == m:
        return None
    facts['extra'] = {'m2': m2}
    return facts


def _fee(rng, pattern, instruction):
    authority, cap, residue = pattern
    low, high, step = FEE_HOURS
    h = step * rng.between(-((-low) // step), high // step)
    w = _awkward(rng, *FEE_RATE)
    raw = (h * w) // 4
    if raw < 1 or not digits_ok(raw):
        return None
    left = (h * w) % 4
    if (residue == '0' and left != 0) or (residue == '1' and left != 1) or (residue == '23' and left not in (2, 3)):
        return None
    if cap != 'partial':
        raise ValueError('tier 4 draws the cap within 1 per cent of the fee: partial only')
    room = _beside(rng, raw, True, True)
    if room is None or not 0 < room < raw:
        return None
    t = rng.between(0, 2 * raw)
    facts = {'h': h, 'w': w, 'c': room + t, 't': t, 'authority': authority}
    w2 = generate._scaled(rng, w, 300, 700)
    if w2 is None or w2 < 1:
        return None
    if w2 % 5 == 0:
        w2 += 1
    if w2 == w:
        return None
    facts['extra'] = {'w2': w2}
    return facts


def _int(rng, pattern, instruction):
    binds, fraction = pattern
    b = _amount(rng)
    y = _awkward(rng, *INT_RATE)
    days = _days(rng)
    u = _beside(rng, b, binds, False)
    if u is None or u < 1 or (b < u) != binds:
        return None
    rest = (b * y * days) % 3650000
    if fraction == 'low' and not 0 < 2 * rest < 3650000:
        return None
    if fraction == 'high' and not 2 * rest >= 3650000:
        return None
    facts = {'b': b, 'y': y, 'days': days, 'u': u}
    y2 = generate._scaled(rng, y, 500, 1500)
    if y2 is None or y2 < 1 or y2 == y:
        return None
    facts['extra'] = {'date2': instruction - datetime.timedelta(days=rng.between(14, 120)), 'y2': y2}
    return facts


def _spl(rng, pattern, instruction):
    group, kind = pattern
    s = _amount(rng)
    total = rng.between(*PARTS_TOTAL)
    parts = generate._parts(rng, total)
    which = 0 if group == 'first' else rng.between(1, 2)
    left = s - sum((s * a) // total for a in parts)
    if group == 'first':
        if (kind == 'left') != (left > 0):
            return None
    else:
        rest = (s * parts[which]) % total
        if (kind == 'exact' and rest != 0) or (kind == 'low' and not 0 < 2 * rest < total) or (
                kind == 'high' and not 2 * rest >= total):
            return None
    names = rng.sample(generate.NAMES, 4)
    return {'s': s, 'names': names[:3], 'parts': parts, 'which': which, 'extra': {'n4': names[3]}}


def _fxc(rng, pattern, instruction):
    x = _awkward(rng, *FX_RATE)
    f = (_amount(rng) * 10000) // x
    if f < 1:
        return None
    amount = -((-f * x) // 10000)
    if not digits_ok(amount):
        return None
    x_h = (x * rng.between(*HOUSE_PERMILLE)) // 1000
    if not 1 <= x_h < x or -((-f * x_h) // 10000) == amount:
        return None
    x2 = generate._scaled(rng, x, 950, 1050)
    if x2 is None or x2 < 1 or x2 == x:
        return None
    return {'f': f, 'x': x, 'x_h': x_h, 'extra': {'x2': x2}}


def _rfd(rng, pattern, instruction):
    k = _amount(rng)
    if pattern == 'small':
        due = k - rng.between(1, 99)
    elif pattern == 'large':
        diff = generate._scaled(rng, k, 50, 600)
        if diff is None or diff < 100 or diff > k - 1:
            return None
        due = k - diff
    else:
        raise ValueError('tier 4 draws a refund due in every RFD case')
    if due < 1:
        return None
    k2 = generate._scaled(rng, k, 10, 200)
    if k2 is None or k2 < 1:
        return None
    return {'k': k, 'due': due, 'extra': {'k2': k2}}


DRAWERS = {'PAY': _pay, 'FEE': _fee, 'INT': _int, 'SPL': _spl, 'FXC': _fxc, 'RFD': _rfd}


def draw_case_tier4(rng, source, position, form, taken=frozenset()):
    """One tier-4 case: its code first (unique against `taken`), then its pattern, then its numbers, drawn again until
    they realise the pattern and the case admits a planted entry of each kind, as Unit 83's tiers do."""
    if form not in forms.FORMS:
        raise ValueError('unknown form')
    code = generate._code(rng, taken)
    pattern = rng.weighted(PATTERNS[form]) if form in PATTERNS else None
    for _ in range(MAX_DRAWS):
        instruction, clearing = generate._dates(rng, True)
        facts = DRAWERS[form](rng, pattern, instruction)
        if facts is None:
            continue
        case = {'case_id': '%s:%d:%d' % (source, 0, position), 'code': code, 'form': form,
                'instruction_date': instruction, 'clearing_days': clearing, 'facts': facts, 'tier': TIER}
        try:
            forms.required(case)
        except ValueError:
            continue
        kinds = {kind for _, kind, _ in departures.planted(case)}
        if departures.S in kinds and departures.T in kinds:
            return case
    raise GateError('tier 4: no %s case realised pattern %r within %d draws' % (form, pattern, MAX_DRAWS))


def draw_case(rng, source, position, form, tier, taken=frozenset()):
    """One case at any tier: tiers 1 to 3 by Unit 83's generator unchanged, tier 4 by this file."""
    if tier == TIER:
        return draw_case_tier4(rng, source, position, form, taken)
    return generate.draw_case(rng, source, 0, position, form, tier, taken)


def case_text(case):
    """The case paragraph (Unit 83's templates). A tier-4 case is worded by tier 3's templates, so that its one
    inapplicable fact is stated as tier 3 states it (design 4.4; Annex B.2, block 2)."""
    if case['tier'] == TIER:
        return forms.case_text(dict(case, tier=3))
    return forms.case_text(case)


def binding_conditions(case):
    """The binding conditions of Unit 83's pattern dimensions that hold in a case (for the tier-4 check)."""
    f, form = case['facts'], case['form']
    if form == 'PAY':
        return int(f['p'] < f['q'] or f['r'] > f['m']) + int(bool(f['related']))
    if form == 'FEE':
        raw = (f['h'] * f['w']) // 4
        return int(not f['authority']) + int(raw > f['c'] - f['t'])
    if form == 'INT':
        rest = (f['b'] * f['y'] * f['days']) % 3650000
        return int(f['b'] < f['u']) + int(0 < 2 * rest < 3650000)
    if form == 'SPL':
        total = sum(f['parts'])
        left = f['s'] - sum((f['s'] * a) // total for a in f['parts'])
        return int(f['which'] == 0) + int(f['which'] == 0 and left > 0)
    if form == 'RFD':
        return int(f['k'] - f['due'] > 0)
    return 0
