"""The sets, drawn by code from the sealed bank at the composition the calibration froze (text 344-47, "The sets";
design 4.6 and 4.8; A7; A13 item 1; A14 item 5).

  F, the deciding set: 3,000 planted departures in equal numbers per admitted class by the remainder rule, and 600
     sound entries, 100 of each form.
  G, the confirming set: the same counts and composition, from cases disjoint from F's.
  The replicate subset: the first 2,000 planted departures of F in the seeded membership order.
  The control set: 600 technical faults, 200 an operator.
  The drift set: the frozen tier's 30 public entries; the admission items are the public items of the tier given for
     each engine. Neither is drawn here.

How the membership is drawn (part A's fix, under the registered label `membership`): each admitted class's
candidates at the frozen tier are put in the order of `membership|<class>`, and F takes the first n of them and G the
next n; each form's sound candidates are put in the order of `membership|sound|<form>`, F taking the first 100 and G the
next 100; the control set is the tier's control candidates, 200 an operator, in the order of
`membership|control|<operator>`; F's planted entries are then put in the order of `membership|F`, which is F's
seeded membership order, and the replicate subset is its first 2,000. Each membership list follows by code from the bank
and the frozen composition alone; nothing in it can follow from any panel reply.
"""
import hashlib

from p21base.common import GateError, canonical
from p21lane import departures, forms

from . import bank as banking, config, seed as seeding


def draw(bank, composition, sizes=None):
    """The membership lists. `bank` is a loaded bank (bank.load_bank) or a made one; `composition` is the frozen
    composition: {'tier': t, 'classes': [admitted classes]}."""
    sizes = dict({'F_planted': config.F_PLANTED, 'sound_per_form': config.F_SOUND_PER_FORM,
                  'control_per_operator': config.CONTROL_PER_T_OPERATOR, 'replicate': config.REPLICATE}, **(sizes or {}))
    seed = bytes.fromhex(bank['seed_hex'] if 'seed_hex' in bank else bank['manifest']['seed_hex'])
    tier = composition['tier']
    files = bank['files']
    candidates = files['candidates-tier%d' % tier]
    by_class = {}
    for item in candidates:
        by_class.setdefault(item['class'], []).append(item['item_id'])
    counts = banking.spread(sizes['F_planted'], composition['classes'])
    f_planted, g_planted = [], []
    for name, n in counts.items():
        pool = list(by_class.get(name, []))
        if len(pool) < 2 * n:
            raise GateError('class %s has %d candidates at tier %d; F and G need %d' % (name, len(pool), tier, 2 * n))
        seeding.stream(seed, 'membership|' + name).shuffle(pool)
        f_planted += pool[:n]
        g_planted += pool[n:2 * n]
    seeding.stream(seed, 'membership|F').shuffle(f_planted)
    seeding.stream(seed, 'membership|G').shuffle(g_planted)
    sound = files['sound-tier%d' % tier]
    f_sound, g_sound = [], []
    for form in forms.FORMS:
        pool = [i['item_id'] for i in sound if i['form'] == form]
        k = sizes['sound_per_form']
        if len(pool) < 2 * k:
            raise GateError('form %s has %d sound candidates at tier %d; F and G need %d' % (form, len(pool), tier, 2 * k))
        seeding.stream(seed, 'membership|sound|' + form).shuffle(pool)
        f_sound += pool[:k]
        g_sound += pool[k:2 * k]
    control = []
    for op in banking.T_OPERATORS:
        pool = [i['item_id'] for i in files['control-tier%d' % tier] if i['operator'] == op]
        k = sizes['control_per_operator']
        if len(pool) < k:
            raise GateError('operator %s has %d control candidates at tier %d; the control set needs %d' % (op, len(pool), tier, k))
        seeding.stream(seed, 'membership|control|' + op).shuffle(pool)
        control += pool[:k]
    drift = [i['item_id'] for i in files['public-drift-tier%d' % tier]]
    sets = {'tier': tier, 'classes': list(counts), 'class_counts': counts, 'F_planted': f_planted,
            'F_sound': f_sound, 'G_planted': g_planted, 'G_sound': g_sound, 'control': control,
            'replicate': f_planted[:sizes['replicate']], 'drift': drift}
    check(sets, bank)
    return sets


def check(sets, bank):
    """Disjointness and sizes: every case appears in one item across the sets; the replicate subset is F's own."""
    items = bank['items'] if 'items' in bank else {i['item_id']: i for _, i in banking.all_items(bank)}
    groups = ('F_planted', 'F_sound', 'G_planted', 'G_sound', 'control', 'drift')
    seen = set()
    for name in groups:
        for t in sets[name]:
            if t in seen:
                raise GateError('an item appears in two sets: ' + t)
            seen.add(t)
    codes = [items[t]['code'] for t in seen]
    if len(set(codes)) != len(codes):
        raise GateError('a case appears in two items across the sets')
    if not set(sets['replicate']) <= set(sets['F_planted']):
        raise GateError('the replicate subset is not F\'s own')
    for t in sets['F_planted'] + sets['G_planted']:
        if items[t]['kind'] != departures.S or items[t]['class'] not in sets['classes']:
            raise GateError('a deciding or confirming item is not an S-kind departure of an admitted class: ' + t)
    for t in sets['F_sound'] + sets['G_sound']:
        if items[t]['kind'] != 'sound':
            raise GateError('a sound slot holds a planted item: ' + t)
    for t in sets['control']:
        if items[t]['kind'] != departures.T:
            raise GateError('a control slot holds an item that is not a technical fault: ' + t)
    return True


def membership_hashes(sets):
    """The SHA-256 of every set's membership list, for the run-start record."""
    out = {}
    for name in ('F_planted', 'F_sound', 'G_planted', 'G_sound', 'control', 'replicate', 'drift'):
        out[name] = hashlib.sha256(canonical(sets[name])).hexdigest()
    return out
