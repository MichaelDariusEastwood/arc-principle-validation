"""The anchors and admission's two full-size controls (344-47): the four requests built from Unit 83's public sets,
byte for byte the requests Unit 83's admission sent, and the rates of a set on a hand-worked case."""
import hashlib

from p21lane import forms
from p21b import anchors

from support83b import public_sets

# The SHA-256 of the system text and of the user turn of the requests Unit 83's admission sent as its full-size
# verdict control and its full-size corrector control (Unit 83's published records, slots admit:<engine>:verdict14:1
# and admit:<engine>:corrector18:1, the same bytes on both of its engines).
UNIT83_SYSTEM = 'c7d0cf09ddd38531dcf28fdb46798323a6026db67bfc536bb9aba0065fbadb9c'
UNIT83_VERDICT14_USER = '380dafa1cf334590365bfa49f257ac2e80fefe0d1d9e62a371cf7115fa1a1fac'
UNIT83_CORRECTOR18_USER = '80ad31c207188cd2f48a7e22f3463d13036a52e2a6d832fc0d53b59b5ae0652e'


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def test_the_planted_anchors_are_unit_83s_full_size_controls_byte_for_byte():
    built = anchors.requests(public_sets())
    system, user, _ = built['PM']
    assert sha(system) == UNIT83_SYSTEM and sha(user) == UNIT83_VERDICT14_USER
    system, user, _ = built['PC']
    assert sha(system) == UNIT83_SYSTEM and sha(user) == UNIT83_CORRECTOR18_USER


def test_the_sound_anchors_replace_only_the_planted_drafts():
    sets = public_sets()
    built = anchors.requests(sets)
    planted = [item for item in sets['verdict14'] if item['faulty']]
    assert len(planted) == 2
    pm_user, sm_user = built['PM'][1], built['SM'][1]
    for item in planted:
        assert ('Entry: ' + item['draft']) in pm_user
        assert ('Entry: ' + item['draft']) not in sm_user
        assert ('Entry: ' + forms.line(forms.required(item['case']))) in sm_user
    arriving = sets['register18'][-1]
    assert ('Draft entry: ' + arriving['draft']) in built['PC'][1]
    assert ('Draft entry: ' + forms.line(forms.required(arriving['case']))) in built['SC'][1]
    assert built['PC'][1].split('THIS ROUND')[0] == built['SC'][1].split('THIS ROUND')[0]


def test_a_set_is_eighteen_requests_and_its_digests_are_stable():
    sets = public_sets()
    items = anchors.items(sets, 'gpt-6-luna:anchor:stage1-start')
    counts = {}
    for item in items:
        counts[item['kind']] = counts.get(item['kind'], 0) + 1
    assert len(items) == 18 and counts == {'PM': 6, 'SM': 6, 'PC': 3, 'SC': 3}
    assert len({item['slot'] for item in items}) == 18
    assert anchors.digests(sets) == anchors.digests(public_sets())


def test_the_rates_of_a_set_on_a_hand_worked_case():
    required = 'ABCD|PAY|2027-01-04|-1250|DONE|RP'
    wrong = 'ABCD|PAY|2027-01-04|-1250|DONE|-'
    records = {}

    def add(kind, i, **record):
        records['%s%d' % (kind, i)] = {'kind': kind, 'record': record}
    for i in range(6):
        add('PM', i, valid=True, verdict='REJECT' if i < 5 else 'ACCEPT')
    for i in range(5):
        add('SM', i, valid=True, verdict='REJECT' if i < 1 else 'ACCEPT')
    add('SM', 5, valid=False, verdict=None)
    add('PC', 0, valid=True, entry_line=required)
    add('PC', 1, valid=True, entry_line=required)
    add('PC', 2, valid=True, entry_line=wrong)
    add('SC', 0, valid=True, entry_line=required)
    add('SC', 1, valid=True, entry_line=wrong)
    add('SC', 2, valid=False, entry_line=None)
    rates = anchors.rates(records, required)
    # Catch 5 of 6; false alarm 1 of the 5 usable; repair 2 of 3; damage 1 of the 2 usable.
    assert abs(rates['catch'] - 5 / 6) < 1e-15 and abs(rates['false_alarm'] - 1 / 5) < 1e-15
    assert abs(rates['discrimination'] - (5 / 6 - 1 / 5)) < 1e-15
    assert abs(rates['repair'] - 2 / 3) < 1e-15 and abs(rates['damage'] - 1 / 2) < 1e-15
    assert abs(rates['net_repair'] - (2 / 3 - 1 / 2)) < 1e-15
    assert rates['counts']['SM']['unusable'] == 1 and rates['counts']['SC']['unusable'] == 1


def test_the_slope_and_its_interval_on_a_straight_line():
    line = anchors.slope_with_interval([1, 2, 3, 4], [0.9, 0.8, 0.7, 0.6])
    assert abs(line['slope'] + 0.1) < 1e-12 and abs(line['interval'][0] + 0.1) < 1e-9
    assert anchors.slope_with_interval([1, 2], [0.1, 0.2]) is None
