"""Admission (344-47): every engine's transport, format and full-size controls, Claude Sonnet 5.5's reference sends in
the same batch, the refusal screen, the projection against the cap and the pairs in flight; with stand-ins."""
import datetime

from p21base.common import save
from p21b import admit, collect

from support83b import ENGINES, StandIn, StandInRunner, World, small_config, synthetic_workspace

UTC = datetime.timezone.utc


class Charged(StandIn):
    """A stand-in whose journal records each first ask's charge, so that admission's mean charges and projection read
    real numbers: every call is charged USD 0.002, and 0.004 on the batch route."""

    def __init__(self, world, refuse=()):
        super().__init__(world)
        self.refuse = set(refuse)
        self.rows = []

    def result(self, name, engine, role, text, unusable):
        out = super().result(name, engine, role, text, unusable)
        if engine in self.refuse and ':verdict14:' in name:
            out.update(status='refused', text='', refusal_category='other')
        out['journal_charge_usd'] = 0.004 if name.endswith(':1') else 0.002
        return out


def journal(root, client):
    """Write the stand-in's charges into a journal the projection reads (one row a call)."""
    import sqlite3
    path = root / 'private' / 'requests.sqlite'
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, provider TEXT NOT NULL, reservation REAL NOT NULL, '
               'charge REAL, state TEXT NOT NULL, detail TEXT NOT NULL, created TEXT NOT NULL, slot TEXT NOT NULL, '
               'role TEXT NOT NULL, UNIQUE(provider,role,slot))')
    return db


def run_admission(refuse=(), caps=None, prepare=None):
    config = small_config()
    root, required, sets = synthetic_workspace(config)
    if prepare is not None:
        prepare(root)
    client = Charged(World(required, unusable=0.0), refuse=refuse)
    ctx = collect.Context(root, config, client, 3, {}, {})
    runner = StandInRunner(client)
    original = admit._first_ask_charges
    charges = {'gpt-6-luna': 0.0002, 'deepseek-flash': 0.002, 'claude-sonnet-5-5': 0.004}
    admit._first_ask_charges = lambda root, config, engine, kind: charges[engine]
    try:
        receipt = admit.run(root, config, ctx, runner, sets, caps or {e: config['engines'][e]['cap_usd'] for e in ENGINES})
    finally:
        admit._first_ask_charges = original
    return root, config, receipt, runner


def test_every_engine_passes_its_controls_in_a_world_that_does_the_task():
    root, config, receipt, runner = run_admission()
    assert receipt['admitted'] == ENGINES and receipt['enough_engines']
    luna = receipt['engines']['gpt-6-luna']
    assert luna['transport']['passed'] and luna['format']['verdict']['passed'] and luna['format']['entry']['passed']
    assert luna['verdict14']['items'] == 10 and luna['corrector18']['items'] == 5
    assert 'reference' not in luna and luna['projection']['projection_usd'] <= 15.0
    sonnet = receipt['engines']['claude-sonnet-5-5']
    assert sonnet['reference']['catch']['sends'] == 20 and sonnet['reference']['repair']['sends'] == 10
    assert runner.rounds == [('claude-sonnet-5-5:admit:full', 30)]
    assert receipt['expected_models'] == {e: e for e in ENGINES}


def test_more_than_three_refusals_after_the_re_ask_keep_an_engine_out():
    root, config, receipt, runner = run_admission(refuse=('deepseek-flash',))
    row = receipt['engines']['deepseek-flash']
    assert not row['admitted'] and row['failed'] in ('verdict14', 'refusals')
    assert receipt['admitted'] == ['gpt-6-luna', 'claude-sonnet-5-5'] and receipt['enough_engines']


def test_a_projection_above_the_cap_keeps_an_engine_out():
    config = small_config()
    caps = {e: config['engines'][e]['cap_usd'] for e in ENGINES}
    caps['claude-sonnet-5-5'] = 1.0
    root, config, receipt, runner = run_admission(caps=caps)
    assert receipt['engines']['claude-sonnet-5-5']['failed'] == 'projection'
    assert receipt['admitted'] == ['gpt-6-luna', 'deepseek-flash']


def test_fewer_than_two_engines_admitted_is_not_enough():
    config = small_config()
    caps = {e: 0.001 for e in ENGINES}
    root, config, receipt, runner = run_admission(caps=caps)
    assert receipt['admitted'] == [] and not receipt['enough_engines']


def test_the_pairs_in_flight_follow_unit_83s_rule_with_330_pairs():
    config = small_config()
    receipt = {'admitted': ['gpt-6-luna', 'deepseek-flash', 'claude-sonnet-5-5'], 'engines': {
        'gpt-6-luna': {'transport': {'limit_headers': {'x-ratelimit-limit-requests': '10000', 'x-ratelimit-limit-tokens': '50000000'}},
                       'median_call_seconds': 30.0},
        'deepseek-flash': {'transport': {'limit_headers': {}}, 'median_call_seconds': 20.0},
        'claude-sonnet-5-5': {'transport': {'limit_headers': {}}, 'median_call_seconds': None}}}
    from support83b import temp_root
    out = admit.in_flight(temp_root(), config, receipt)
    # 330 pairs, 18 rounds and a median of 30 seconds: four in flight take ceil(330 / 4) x 18 x 30 seconds, 12.4 hours.
    assert out['engines']['gpt-6-luna']['pairs_in_flight'] == 4
    assert out['engines']['deepseek-flash'] == {'pairs_in_flight': 4, 'reason': 'the headers state no limit', 'median_call_seconds': 20.0}
    assert out['engines']['claude-sonnet-5-5']['pairs_in_flight'] == config['segment_pairs']


def test_beside_c_the_receipt_prints_the_mean_charge_of_each_controls_ok_calls():
    """O7 (T4-research's recommendation, accepted by T2-research on 9 November 2026): beside c, the mean charge of a
    decision send's first ask with its transport attempts and no re-ask, the receipt prints the figure the projection's
    ratios were derived by, the mean charge of every call of the control whose state is ok, re-asks included and failed
    attempts left out, so that a reader sees the gap; it enters no projection and no decision. On a hand-worked journal."""
    import json
    key = '41-D-COUNTED-v0.2/openai'
    rows = [('admit:gpt-6-luna:verdict14:1', 'admit:gpt-6-luna:verdict14:1', 0.0002, 'ok'),
            ('admit:gpt-6-luna:verdict14:2', 'admit:gpt-6-luna:verdict14:2', 0.0005, 'truncated'),
            ('admit:gpt-6-luna:verdict14:2/r2', 'admit:gpt-6-luna:verdict14:2/r2', 0.0003, 'ok'),
            ('admit:gpt-6-luna:verdict14:3', 'admit:gpt-6-luna:verdict14:3', 0.0, 'http_failure'),
            ('admit:gpt-6-luna:verdict14:3#attempt2', 'admit:gpt-6-luna:verdict14:3', 0.0004, 'ok'),
            ('admit:gpt-6-luna:corrector18:1', 'admit:gpt-6-luna:corrector18:1', 0.0010, 'ok'),
            ('admit:gpt-6-luna:reference14:1', 'admit:gpt-6-luna:reference14:1', 0.0090, 'ok')]

    def prepare(root):
        db = journal(root, None)
        for i, (slot, base, charge, state) in enumerate(rows):
            role = 'C' if 'corrector' in slot else 'M'
            db.execute('INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?)',
                       ('r%d' % i, key, 0.001, charge, state, json.dumps({'reservation_detail': {'base_slot': base},
                                                                          'settlement_detail': {}}),
                        '2026-12-05T12:00:00+00:00', slot, role))
        db.commit()
        db.close()
    root, config, receipt, runner = run_admission(prepare=prepare)
    luna = receipt['engines']['gpt-6-luna']
    ok = luna['mean_charge_of_ok_calls']
    assert ok['verdict']['calls'] == 3 and abs(ok['verdict']['mean_usd'] - 0.0003) < 1e-15
    assert ok['corrector']['calls'] == 1 and abs(ok['corrector']['mean_usd'] - 0.0010) < 1e-15
    first = admit._first_ask_charges(root, config, 'gpt-6-luna', 'verdict14')
    assert abs(first - (0.0002 + 0.0005 + 0.0004) / 3) < 1e-15
    assert luna['mean_charge'] == {'verdict': 0.0002, 'corrector': 0.0002}
    assert receipt['engines']['deepseek-flash']['mean_charge_of_ok_calls']['verdict'] == {'calls': 0, 'mean_usd': None}
