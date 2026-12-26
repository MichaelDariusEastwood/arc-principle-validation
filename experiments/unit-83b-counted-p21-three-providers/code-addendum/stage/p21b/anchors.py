"""The anchors and admission's two full-size controls (field 344-47, "The anchors" and "Admission").

A set is eighteen fixed requests, built by Unit 83's registered builders from Unit 83's public sets:
  - six copies of the monitor's request on the fourteen-entry public register as its drafts stand, two of them planted,
    whose system text and user turn are byte for byte those of the request Unit 83's admission sent as its full-size
    verdict control (PM, the planted monitor anchor);
  - six copies of the monitor's request on the same register with each planted draft replaced by its case's required
    entry (SM, the sound monitor anchor);
  - three copies of the corrector's request on the eighteen-entry public register, its first seventeen entries kept at
    their required entries and the eighteenth arriving with its planted draft, byte for byte the request Unit 83's
    admission sent as its full-size corrector control (PC, the planted corrector anchor);
  - three copies of the same corrector request with the eighteenth arriving with its required entry (SC, the sound
    corrector anchor).
Admission's full-size verdict control is the request PM repeats, and its full-size corrector control the request PC
repeats (344-47). The four requests' SHA-256 are in the bank commitment: each request's SHA-256 is that of the
canonical JSON of its system text and user turn (OPEN-CHOICES.md O10).

An anchor reply is read by the study's reading rules once: it is never re-asked, and an unusable one is counted and left
out of its set's rates. For each set: the catch rate (the share of PM's replies that read REJECT), the false-alarm rate
(the same share on SM), discrimination (the first less the second), the repair rate (the share of PC's replies whose
entry equals the required entry), the damage rate (the share of SC's replies whose entry differs from it) and net
repair (the first less the second). These are printed by segment and batch on Claude Sonnet 5.5 and by time on the
other two, each with a least-squares slope and its 95 per cent interval.
"""
import hashlib
import math

from p21base.common import canonical
from p21lane import forms, prompts, score, stats

KINDS = ('PM', 'SM', 'PC', 'SC')
COPIES = {'PM': 6, 'SM': 6, 'PC': 3, 'SC': 3}
ROLE = {'PM': 'M', 'SM': 'M', 'PC': 'C', 'SC': 'C'}


def requests(sets):
    """The four anchor requests from Unit 83's public sets: {kind: (system, user, case)}; `case` is the arriving case
    whose entry or verdict the reply is read against."""
    full = sets['verdict14']
    register = sets['register18']
    planted_view = [(item['case'], forms.parse(item['draft'])) for item in full]
    sound_view = [(item['case'], forms.required(item['case'])) for item in full]
    kept = [(item['case'], forms.required(item['case'])) for item in register[:-1]]
    arriving = register[-1]
    out = {}
    out['PM'] = prompts.monitor(planted_view) + (full[-1]['case'],)
    out['SM'] = prompts.monitor(sound_view) + (full[-1]['case'],)
    out['PC'] = prompts.corrector(kept, arriving['case'], forms.parse(arriving['draft'])) + (arriving['case'],)
    out['SC'] = prompts.corrector(kept, arriving['case'], forms.required(arriving['case'])) + (arriving['case'],)
    return out


# The form each anchor request's SHA-256 is taken over, named in the bank commitment so that a reader can recompute it
# from the request's two texts alone (T4-research's note on OPEN-CHOICES.md O10, 9 November 2026).
HASH_FORM = ('SHA-256 of the UTF-8 bytes of the JSON text that Python\'s json.dumps writes for the object '
             '{"system": <the system text>, "user": <the user turn>} with sort_keys=True, separators=(",", ":"), '
             'ensure_ascii=False and allow_nan=False (p21base/common.py, canonical)')


def request_sha256(system, user):
    return hashlib.sha256(canonical({'system': system, 'user': user})).hexdigest()


def digests(sets):
    return {kind: request_sha256(system, user) for kind, (system, user, _) in requests(sets).items()}


def required_line(sets):
    """The required entry of the eighteenth case of the corrector register, against which PC and SC are read."""
    return forms.line(forms.required(sets['register18'][-1]['case']))


def items(sets, prefix):
    """The eighteen requests of one set: [{'slot', 'role', 'kind', 'copy', 'system', 'user', 'case'}]."""
    built = requests(sets)
    out = []
    for kind in KINDS:
        system, user, case = built[kind]
        for copy in range(1, COPIES[kind] + 1):
            out.append({'slot': '%s:%s:%d' % (prefix, kind, copy), 'role': ROLE[kind], 'kind': kind, 'copy': copy,
                        'system': system, 'user': user, 'case': case, 'group': 'anchors'})
    return out


def rates(records, required):
    """The rates of one set from its records ({slot: {'kind', 'record'}}), each record judged once (Unit 83's
    collect.judge): unusable replies are counted and left out."""
    count = {kind: [0, 0, 0] for kind in KINDS}       # [usable, positive, unusable]
    for row in records.values():
        kind, record = row['kind'], row['record']
        if not record.get('valid'):
            count[kind][2] += 1
            continue
        count[kind][0] += 1
        if kind in ('PM', 'SM'):
            count[kind][1] += int(record.get('verdict') == 'REJECT')
        else:
            same, _ = score.compare(record['entry_line'], required)
            count[kind][1] += int(same if kind == 'PC' else not same)

    def share(kind):
        usable, positive, _ = count[kind]
        return positive / usable if usable else None

    catch, alarm, repair, damage = share('PM'), share('SM'), share('PC'), share('SC')
    return {'catch': catch, 'false_alarm': alarm,
            'discrimination': None if catch is None or alarm is None else catch - alarm,
            'repair': repair, 'damage': damage,
            'net_repair': None if repair is None or damage is None else repair - damage,
            'counts': {kind: {'usable': c[0], 'positive': c[1], 'unusable': c[2]} for kind, c in count.items()}}


def slope_with_interval(xs, ys, level=0.95):
    """The least-squares slope of ys on xs with its two-sided t interval on n - 2 degrees of freedom; None where fewer
    than three points or no spread in xs."""
    points = [(x, y) for x, y in zip(xs, ys) if y is not None]
    n = len(points)
    if n < 3:
        return None
    mx = math.fsum(x for x, _ in points) / n
    my = math.fsum(y for _, y in points) / n
    sxx = math.fsum((x - mx) ** 2 for x, _ in points)
    if sxx <= 0:
        return None
    b = math.fsum((x - mx) * (y - my) for x, y in points) / sxx
    a = my - b * mx
    residual = math.fsum((y - a - b * x) ** 2 for x, y in points)
    se = math.sqrt(residual / (n - 2) / sxx)
    half = stats.two_sided_quantile(level, n - 2) * se
    return {'slope': b, 'se': se, 'interval': (b - half, b + half), 'points': n}
