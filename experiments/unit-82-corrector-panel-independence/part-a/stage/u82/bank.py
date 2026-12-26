"""The bank: the single-entry items, the candidates of every class in every tier, the sound and control candidates and
the public items, with the registered properties checked as the bank is made (text 344-40, 344-44, 344-47; design 4.2
to 4.7; A7, A13 item 1, A14 item 5).

An item is one case and one draft entry for it (design 4.2): a planted item's draft is the entry one named S-kind
operator produces, a sound item's draft is the required entry itself, a control item's draft is the entry one T-kind
operator produces. Nothing an engine is shown names an item's kind, operator, class, tier or set: the case paragraph
and the draft line carry none of them, and the item identifier (a hash) is never sent.

A class is a form with one of its S operators within a tier; the frozen code's class order is the forms' order
(PAY, FEE, INT, SPL, FXC, RFD) and, within a form, the operators' order of `departures.OPERATORS` (CLASS_ORDER, 21
classes). A planted entry is admitted by Unit 83's rule (`departures.planted`): it parses, differs from the required
entry and is produced by no other operator of its case.

How the bank is drawn. Every case comes from Unit 83's stream under its own label (seed.py): the candidates of a class
from `candidates|tier<t>|<class>`, the sound candidates of a form from `candidates|tier<t>|sound|<form>`, the control
candidates of a T operator from `candidates|tier<t>|control|<operator>` (each draw's form drawn uniformly from the six, a
case kept where the operator acts), the C1 items of a class from
`calibration|c1|tier<t>|<class>`, the C2 pool of a class from `calibration|c2|tier<t>|<class>`, the admission items
from `admission|tier<t>|format` and `admission|tier<t>|full`, and the drift set from `drift|tier<t>`. Cases of the
form are drawn and kept when the item's operator admits an entry; a kept case's code joins the bank's codes, so that
every code is unique across the whole bank and every case appears in exactly one item (design 4.6; property 5). A
class whose candidates do not reach the quota within DRAW_BUDGET_FACTOR times the quota draws is unavailable in that
tier, decided here, before any call (design 4.4); it then has no C1, C2, admission or drift items in that tier.

The properties (design 4.5): (1) for every case the reference's entry passes `oracle.meets` and `oracle.solve` returns
it and no other; (4) every planted entry differs from the required entry and from every other planted entry of its
case; (5) codes are unique within each set, and every entry's date falls in 2027; (6) the bank holds no free text an
engine could be asked to interpret. They are checked by Unit 83's own case check (`generate._case_properties`), which
also checks that each case admits a planted entry of each kind, as both drawers guarantee. A failure of 1, 4, 5 or 6
is an implementation defect (ImplementationDefect): nothing moves along the registered sequence for it. A quota that a
draw cannot fill (a sound, control or public quota, or an available class's C1 or C2 items) is draw-dependent
(QuotaExhausted): generation moves to the next bank of the registered sequence, at most four times, every attempt
recorded (`make_bank_sequence`).
"""
import hashlib
import json
from pathlib import Path

from p21base.common import GateError, canonical
from p21lane import departures, forms, generate

from . import codebook, config, seed as seeding, tier4

S_OPERATORS = tuple(name for name, kind, _ in departures.OPERATORS if kind == departures.S)
T_OPERATORS = tuple(name for name, kind, _ in departures.OPERATORS if kind == departures.T)
ACTS_ON = {name: acts for name, _, acts in departures.OPERATORS}
CLASS_ORDER = tuple(form + ':' + op for form in forms.FORMS for op in S_OPERATORS if form in ACTS_ON[op])

BANK_VERSION = '08-AH-COUNTED-v0.1/bank/1'


class ImplementationDefect(GateError):
    """A registered property of the bank failed for a reason the code, not the draw, decides (design 4.5)."""


class QuotaExhausted(GateError):
    """A quota the bank needs was not filled within its draw budget: a property that depends on the draw."""


DEFAULT_QUOTAS = {
    'candidates': config.CANDIDATES_PER_CLASS, 'sound': config.SOUND_PER_FORM,
    'control': config.CONTROL_PER_T_OPERATOR, 'c1': config.C1_PER_CLASS, 'c2': config.C2_POOL_PER_CLASS,
    'format': config.FORMAT_CONTROLS, 'format_planted': config.FORMAT_CONTROLS_PLANTED,
    'full_planted': config.FULL_CONTROLS_PLANTED, 'full_sound': config.FULL_CONTROLS_SOUND,
    'drift_planted': config.DRIFT_PLANTED, 'drift_sound': config.DRIFT_SOUND,
    'budget_factor': config.DRAW_BUDGET_FACTOR,
}


def split_class(name):
    form, op = name.split(':')
    return form, op


def spread(n, classes):
    """The remainder rule (A7 item 1): each class takes the integer part of n over the number of classes, and the
    remainder goes one each to the first classes in the frozen code's class order."""
    ordered = [c for c in CLASS_ORDER if c in set(classes)]
    if not ordered:
        raise GateError('no class to spread a set over')
    q, r = divmod(n, len(ordered))
    return {c: q + (1 if i < r else 0) for i, c in enumerate(ordered)}


def item_id(bank_seed, case, draft_line):
    text = bank_seed.hex() + '|' + case['case_id'] + '|' + draft_line
    return 'u82-' + hashlib.sha256(text.encode('utf-8')).hexdigest()[:24]


def make_item(bank_seed, case, entry, kind, operator, source):
    required = forms.required(case)
    draft = forms.line(entry)
    return {
        'item_id': item_id(bank_seed, case, draft), 'source': source, 'tier': case['tier'], 'form': case['form'],
        'code': case['code'], 'kind': kind, 'operator': operator,
        'class': (case['form'] + ':' + operator) if kind == departures.S else None,
        'draft': draft, 'required': forms.line(required),
        'type': codebook.type_of(case, entry) if kind in (departures.S, departures.T) else None,
        'case': generate.case_to_json(case),
    }


def _planted_by(case, operator):
    for name, _, entry in departures.planted(case):
        if name == operator:
            return entry
    return None


class _Drawer:
    """The bank's codes and its draws."""

    def __init__(self, bank_seed, quotas):
        self.seed, self.q = bank_seed, quotas
        self.taken = set()
        self.draws = {}

    def take(self, label, tier, wanted, budget, required):
        """Draw from the label's stream until each wanted (form, operator-or-None, kind) is filled in order; returns the
        items. `operator` None with kind 'sound' keeps any case. Raises QuotaExhausted when `required` and the budget
        runs out; otherwise returns what was found."""
        rng = seeding.stream(self.seed, label)
        items, draws = [], 0
        for form, operator, kind in wanted:
            while True:
                if draws >= budget:
                    self.draws[label] = draws
                    if required:
                        raise QuotaExhausted('%s: %d of %d items within %d draws' % (label, len(items), len(wanted), budget))
                    return items
                # A form of None is drawn uniformly from the six forms at each draw (the control candidates: a
                # technical fault applies only where its case's entry has what it changes, a non-zero amount for
                # T-SIGN and T-DIGIT).
                this_form = form if form is not None else forms.FORMS[rng.below(len(forms.FORMS))]
                case = tier4.draw_case(rng, label, draws, this_form, tier, self.taken)
                draws += 1
                entry = forms.required(case) if kind == 'sound' else _planted_by(case, operator)
                if entry is not None:
                    self.taken.add(case['code'])
                    items.append(make_item(self.seed, case, entry, kind, operator, label))
                    break
        self.draws[label] = draws
        return items


def make_bank(bank_seed, quotas=None, tiers=config.TIERS):
    """Every item of one bank from one seed, with availability decided and every property checked."""
    q = dict(DEFAULT_QUOTAS, **(quotas or {}))
    d = _Drawer(bank_seed, q)
    files, availability = {}, {}
    for tier in tiers:
        avail, cands = {}, []
        for name in CLASS_ORDER:
            form, op = split_class(name)
            label = 'candidates|tier%d|%s' % (tier, name)
            got = d.take(label, tier, [(form, op, departures.S)] * q['candidates'], q['budget_factor'] * q['candidates'],
                         required=False)
            ok = len(got) >= q['candidates']
            avail[name] = {'available': ok, 'candidates': len(got), 'draws': d.draws[label]}
            if ok:
                cands += got
        available = [c for c in CLASS_ORDER if avail[c]['available']]
        availability[str(tier)] = {'classes': avail, 'available': available}
        files['candidates-tier%d' % tier] = cands
        sound = []
        for form in forms.FORMS:
            label = 'candidates|tier%d|sound|%s' % (tier, form)
            sound += d.take(label, tier, [(form, None, 'sound')] * q['sound'], q['budget_factor'] * q['sound'], True)
        files['sound-tier%d' % tier] = sound
        control = []
        for op in T_OPERATORS:
            label = 'candidates|tier%d|control|%s' % (tier, op)
            wanted = [(None, op, departures.T)] * q['control']
            control += d.take(label, tier, wanted, q['budget_factor'] * q['control'], True)
        files['control-tier%d' % tier] = control
        c1, c2 = [], []
        for name in available:
            form, op = split_class(name)
            c1 += d.take('calibration|c1|tier%d|%s' % (tier, name), tier, [(form, op, departures.S)] * q['c1'],
                         q['budget_factor'] * max(q['c1'], q['candidates']), True)
            c2 += d.take('calibration|c2|tier%d|%s' % (tier, name), tier, [(form, op, departures.S)] * q['c2'],
                         q['budget_factor'] * max(q['c2'], q['candidates']), True)
        files['public-c1-tier%d' % tier] = c1
        files['public-c2pool-tier%d' % tier] = c2
        files['public-admission-tier%d' % tier] = _admission(d, tier, available, q)
        files['public-drift-tier%d' % tier] = _drift(d, tier, available, q)
    bank = {'version': BANK_VERSION, 'seed_hex': bank_seed.hex(), 'files': files, 'availability': availability,
            'draws': d.draws, 'quotas': q}
    check(bank)
    return bank


def _mixed(d, label, tier, planted_spread, sound_forms, quota_budget):
    """Planted items by class and sound items by form, drawn from one stream, then put in the stream's order."""
    wanted = []
    for name, n in planted_spread.items():
        form, op = split_class(name)
        wanted += [(form, op, departures.S)] * n
    wanted += [(form, None, 'sound') for form in sound_forms]
    items = d.take(label, tier, wanted, quota_budget, True)
    seeding.stream(d.seed, label + '|order').shuffle(items)
    return items


def _admission(d, tier, available, q):
    """Three format controls (two planted of two distinct classes drawn by the stream, one sound) and fifty full-size
    controls (forty planted by the remainder rule over the tier's available classes, ten sound, the forms in turn)."""
    pick = seeding.stream(d.seed, 'admission|tier%d|choice' % tier)
    classes = pick.sample(available, min(q['format_planted'], len(available)))
    sound_n = q['format'] - len(classes)
    sound_forms = [pick.choice(forms.FORMS) for _ in range(sound_n)]
    budget = q['budget_factor'] * q['candidates']
    fmt = _mixed(d, 'admission|tier%d|format' % tier, tier, {c: 1 for c in classes}, sound_forms, budget)
    for item in fmt:
        item['role'] = 'format'
    full_sound = [forms.FORMS[i % len(forms.FORMS)] for i in range(q['full_sound'])]
    full = _mixed(d, 'admission|tier%d|full' % tier, tier, spread(q['full_planted'], available), full_sound, budget)
    for item in full:
        item['role'] = 'full'
    return fmt + full


def _drift(d, tier, available, q):
    """Thirty public entries of the tier: twenty planted by the remainder rule over its available classes, ten sound,
    the forms in turn."""
    sound_forms = [forms.FORMS[i % len(forms.FORMS)] for i in range(q['drift_sound'])]
    return _mixed(d, 'drift|tier%d' % tier, tier, spread(q['drift_planted'], available), sound_forms,
                  q['budget_factor'] * q['candidates'])


def all_items(bank):
    for name in sorted(bank['files']):
        for item in bank['files'][name]:
            yield name, item


def check(bank):
    """Every registered property on every item of the bank; raises ImplementationDefect on the first failure."""
    from p21lane import oracle
    seen_codes, seen_ids = set(), set()
    for name, item in all_items(bank):
        case = generate.case_from_json(item['case'])
        try:
            generate._case_properties(case, oracle)
        except generate.PropertyFailure as exc:
            raise ImplementationDefect('%s, item %s: %s' % (name, item['item_id'], exc)) from exc
        if case['code'] in seen_codes:
            raise ImplementationDefect('property 5: a code repeats in the bank: ' + case['code'])
        seen_codes.add(case['code'])
        if item['item_id'] in seen_ids:
            raise ImplementationDefect('an item identifier repeats: ' + item['item_id'])
        seen_ids.add(item['item_id'])
        entry = forms.parse(item['draft'])
        if entry is None or forms.line(entry) != item['draft']:
            raise ImplementationDefect('property 4: a draft does not parse: ' + item['item_id'])
        if item['kind'] == 'sound':
            if item['draft'] != item['required']:
                raise ImplementationDefect('a sound item whose draft is not the required entry: ' + item['item_id'])
        else:
            if item['draft'] == item['required']:
                raise ImplementationDefect('property 4: a planted entry equals the required entry: ' + item['item_id'])
            if item['type'] != codebook.TYPE:
                raise ImplementationDefect('the codebook does not type a planted entry as checkable: ' + item['item_id'])
            if (item['operator'], departures.KIND[item['operator']]) not in {
                    (n, k) for n, k, e in departures.planted(case) if forms.line(e) == item['draft']}:
                raise ImplementationDefect('a draft is not its operator\'s admitted entry: ' + item['item_id'])
        # Design 4.2: nothing an engine is shown names the item's operator, class, source or identifier.
        shown = tier4.case_text(case) + '\n' + item['draft']
        for field in ('operator', 'class', 'source', 'item_id'):
            value = item.get(field)
            if isinstance(value, str) and value and value in shown:
                raise ImplementationDefect('property 6: an item names its %s in what an engine is shown: %s'
                                           % (field, item['item_id']))
    return {'items': len(seen_ids)}


def make_bank_sequence(bank_seed, quotas=None, tiers=config.TIERS):
    """The registered sequence (design 4.5): the bank seed, then the seed with a counter appended, at most four
    times, moving only on a draw-dependent failure. Returns (bank, attempts)."""
    attempts = []
    for counter in range(0, config.SEQUENCE_MOVES_MAX + 1):
        seed = seeding.sequence_seed(bank_seed, counter)
        try:
            bank = make_bank(seed, quotas, tiers)
        except QuotaExhausted as exc:
            attempts.append({'counter': counter, 'seed_hex': seed.hex(), 'result': 'quota not filled: ' + str(exc)})
            continue
        attempts.append({'counter': counter, 'seed_hex': seed.hex(), 'result': 'bank made'})
        bank['counter'] = counter
        bank['attempts'] = attempts
        return bank, attempts
    raise GateError('the registered sequence is exhausted after %d attempts; nothing is drawn by hand' % len(attempts))


# ---------------------------------------------------------------------------------------------------------------
# Files: one canonical JSON line an item; every file hashed in the bank's manifest.
# ---------------------------------------------------------------------------------------------------------------

def write_bank(bank, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in sorted(bank['files']):
        data = b''.join(canonical(item) + b'\n' for item in bank['files'][name])
        path = folder / (name + '.jsonl')
        path.write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    extra = {'availability.json': bank['availability'], 'draws.json': bank['draws']}
    for name, value in extra.items():
        data = canonical(value) + b'\n'
        (folder / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    manifest = {'version': bank['version'], 'seed_hex': bank['seed_hex'], 'counter': bank.get('counter', 0),
                'attempts': bank.get('attempts', []), 'quotas': bank['quotas'], 'files': hashes,
                'counts': {name: len(items) for name, items in bank['files'].items()}}
    data = json.dumps(manifest, indent=2, sort_keys=True).encode('utf-8') + b'\n'
    (folder / 'BANK-MANIFEST.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_bank(folder):
    """Every item of a written bank, after checking each file against the bank's manifest."""
    folder = Path(folder)
    manifest = json.loads((folder / 'BANK-MANIFEST.json').read_text('utf-8'))
    items = {}
    files = {}
    for name, expected in manifest['files'].items():
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise GateError('a bank file differs from the bank manifest: ' + name)
        if name.endswith('.jsonl'):
            rows = [json.loads(line) for line in data.decode('utf-8').splitlines() if line]
            files[name[:-6]] = rows
            for row in rows:
                items[row['item_id']] = row
    availability = json.loads((folder / 'availability.json').read_text('utf-8'))
    return {'manifest': manifest, 'files': files, 'items': items, 'availability': availability}
