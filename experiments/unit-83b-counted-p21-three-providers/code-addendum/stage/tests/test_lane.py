"""The run's order and its stops (344-55): the registered order of the steps, the author's reading of the pages before
each look and the report, NOT EVALUABLE at admission, the first look's decision and what it prints, the second look's
size where two engines carry it, and the look taken on a stopped engine's completed pairs; the moved second look's
three paths, the first look that cannot be computed, and the last day for calls in collection and at admission (D10,
D12 and D1 of T4-research's review of 9 November 2026); with stand-ins."""
import datetime
import json
import threading

from p21base.common import GateError, digest, load, save
from p21lane import analysis as A
from p21b import analysis, collect, freeze, gate, lane, providers

from support83b import (ENGINES, FakeClock, StandIn, StandInRunner, World, keys, small_config, synthetic_workspace,
                        temp_root)
from test_collect import medians, reference, setup


def test_the_steps_run_in_the_registered_order():
    state = lane.read_state(temp_root())
    try:
        lane.require_order(state, 'admit')
    except lane.LaneStop as stop:
        assert stop.step == 'admit'
    else:
        raise AssertionError('admission ran before the bank step')
    assert lane.STEPS == ('tests', 'bank', 'admit', 'freeze', 'collect_stage_one', 'look1', 'collect_stage_two',
                          'look2', 'report')


def test_the_author_reads_the_pages_before_each_look_and_the_report():
    root = temp_root()
    shown = []
    session = lane.Session(root, small_config(), ask=lambda q: 'none', show=shown.append)
    record = lane.pages_confirmation(session, 'look1')
    assert record['answer'] == 'none' and lane.read_state(root)['pages']['look1']['answer'] == 'none'
    assert any('api-docs.deepseek.com/updates' in line for line in shown)
    session.ask = lambda q: 'changed'
    assert lane.pages_confirmation(session, 'look1')['answer'] == 'none'
    try:
        lane.pages_confirmation(session, 'report')
    except lane.LaneStop as stop:
        assert 'stop_at' in str(stop)
    else:
        raise AssertionError('a posted change went past the stop')


def test_fewer_than_two_engines_admitted_ends_the_run_not_evaluable():
    root = temp_root()
    state = lane.read_state(root)
    receipt = {'admitted': ['gpt-6-luna'], 'engines': {'gpt-6-luna': {'admitted': True},
                                                       'claude-sonnet-5-5': {'admitted': False, 'failed': 'projection'},
                                                       'deepseek-flash': {'admitted': False, 'failed': 'transport'}}}
    lane._not_admitted(root, state, receipt)
    state = lane.read_state(root)
    record = load(root / 'looks' / 'admission_not_evaluable.json')
    assert record['mark'] == analysis.NOT_EVALUABLE and record['excluded'] == {'claude-sonnet-5-5': 'projection',
                                                                              'deepseek-flash': 'transport'}
    assert state['final_look'] == 'admission_not_evaluable'
    assert all(state['done'][s]['status'] == 'skipped' for s in ('freeze', 'collect_stage_one', 'look1', 'collect_stage_two', 'look2'))


def test_the_second_looks_size_with_two_engines_is_the_largest_step_both_completed():
    config = small_config()
    assert lane._second_size_reached(config, {'a': 11, 'b': 12}, 12) == 10
    assert lane._second_size_reached(config, {'a': 12, 'b': 12}, 12) == 12
    assert lane._second_size_reached(config, {'a': 12, 'b': 12}, 10) == 10
    assert lane._second_size_reached(config, {'a': 7, 'b': 12}, 12) is None


def _no_gate(fn):
    def wrapped(*args, **kwargs):
        saved = gate.require, freeze.check_frozen
        gate.require = lambda root, stage=None: {'registered_from': 'jnyq4'}
        freeze.check_frozen = lambda root: {}
        try:
            return fn(*args, **kwargs)
        finally:
            gate.require, freeze.check_frozen = saved
    return wrapped


@_no_gate
def test_the_first_look_prints_only_its_decision_the_engines_and_the_hash():
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    collect.stage(ctx, runner, 1, 4, ENGINES, 'stage1', sets, medians())
    state = lane.read_state(root)
    state['done'] = {s: {'status': 'done', 'utc': 'x', 'detail': None} for s in ('tests', 'bank', 'admit', 'freeze', 'collect_stage_one')}
    state['engines_in'] = list(ENGINES)
    lane.write_state(root, state)
    keys()
    save(root / 'run_start.json', {'caps_usd': {e: config['engines'][e]['cap_usd'] for e in ENGINES}})
    shown = []
    session = lane.Session(root, config, ask=lambda q: 'none', show=shown.append)
    try:
        decision = lane.step_look1(session)
    finally:
        session.close()
    printed = [line for line in shown if line.startswith('FIRST LOOK')]
    assert len(printed) == 1 and decision in ('stop', 'continue')
    sha = lane.read_state(root)['look1_sha256']
    assert printed[0].endswith('sealed record SHA-256 %s.' % sha)
    record = load(root / 'looks' / 'look1.json')
    assert 'estimates' not in printed[0] and str(record.get('mark')) not in printed[0].replace('stop', '').replace('continue', '')


@_no_gate
def test_an_engine_stopped_before_the_first_look_is_left_out_and_the_others_pooled():
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    client.models['deepseek-flash'] = 'deepseek-flash-1201'
    collect.stage(ctx, runner, 1, 4, ENGINES, 'stage1', sets, medians())
    state = lane.read_state(root)
    state['done'] = {s: {'status': 'done', 'utc': 'x', 'detail': None} for s in ('tests', 'bank', 'admit', 'freeze', 'collect_stage_one')}
    state['engines_in'] = list(ENGINES)
    lane.write_state(root, state)
    keys()
    save(root / 'run_start.json', {'caps_usd': {e: config['engines'][e]['cap_usd'] for e in ENGINES}})
    session = lane.Session(root, config, ask=lambda q: 'none', show=lambda *a: None)
    try:
        lane.step_look1(session)
    finally:
        session.close()
    record = load(root / 'looks' / 'look1.json')
    assert record['excluded']['deepseek-flash']['cause'] == 'stopped'
    assert 'deepseek-flash' not in record['engines']


# ---- The paths T4-research's review found untested (D10), the first look that cannot be computed (D12) and the last
# day for calls (D1), with stand-ins: the collector's client and batch runner answer from a stated world, and the
# looks' records come from a plan, sealed as the real look seals them, so that each path of the lane is read alone.

SMALL = ('gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash')


def planned(admit=None, fail=()):
    """A stand-in for lane.compute: the record of look `name` admits the engines `admit[name]` names among those
    present (every present engine where it names none); a look named in `fail` cannot be computed."""
    admit = dict(admit or {})
    calls = []

    def compute(session, engines, n_pairs, number, name, stopped):
        calls.append({'name': name, 'engines': sorted(engines), 'n_pairs': n_pairs, 'stopped': sorted(stopped)})
        sealed = session.root / 'looks' / (name + '.json')
        if sealed.exists():
            return load(sealed), digest(sealed.read_bytes())
        if name in fail:
            raise RuntimeError('a stand-in look that cannot be computed')
        present = [e for e in sorted(engines) if e not in stopped]
        admitted = [e for e in present if e in admit.get(name, present)]
        record = {'study_id': session.config['study_id'], 'look': number, 'n_pairs': n_pairs, 'stopping_word': 'mark',
                  'mark': analysis.CONTINUE if number == 1 else analysis.INCONCLUSIVE, 'reason': 'margin',
                  'candidates': sorted(engines), 'engines': present, 'admitted': admitted,
                  'excluded': {e: {'cause': 'checks'} for e in present if e not in admitted}}
        return record, A.seal_record(session.root, record, name)
    compute.calls = calls
    return compute


def lane_world(config, start=None, late=False):
    """A workspace past the freeze, with the stand-ins the collection steps use in place of the real client."""
    root, required, sets = synthetic_workspace(config)
    clock = (LockedClock if late else FakeClock)(start or datetime.datetime(2026, 12, 5, 12, 0, tzinfo=datetime.timezone.utc))
    client = (LateStandIn if late else StandIn)(World(required), clock=clock)
    client.root, client.config, client.engines = root, config, config['engines']
    client.close = lambda: None
    runner = (LateRunner if late else StandInRunner)(client)
    save(root / 'admission' / 'admission_receipt.json',
         {'engines': {'claude-sonnet-5-5': {'reference': reference(client.world, sets)}}, 'admitted': list(SMALL)})
    save(root / 'run_start.json', {'caps_usd': {e: config['engines'][e]['cap_usd'] for e in SMALL}})
    state = lane.read_state(root)
    state['done'] = {s: {'status': 'done', 'utc': 'x', 'detail': None} for s in ('tests', 'bank', 'admit', 'freeze')}
    state['engines_in'] = list(SMALL)
    lane.write_state(root, state)
    shown = []
    session = lane.Session(root, config, ask=lambda q: 'none', show=shown.append, clock=clock, sleep=clock.sleep)
    session._client = client
    return root, session, client, runner, shown


class LockedClock(FakeClock):
    """The fake clock with each step taken under a lock: the engines' threads share it, and none may lose another's
    step."""

    def __init__(self, moment):
        super().__init__(moment)
        self.lock = threading.Lock()

    def sleep(self, seconds):
        with self.lock:
            super().sleep(seconds)


class LateStandIn(StandIn):
    """A stand-in client whose every call first passes the real client's check of the last day for calls and of
    stop_at (providers.Client.check_allowed), on a clock that moves a minute a call."""
    check_allowed = providers.Client.check_allowed

    def call(self, name, engine, role, system, user):
        self.check_allowed(engine)
        self.clock.sleep(60)
        return super().call(name, engine, role, system, user)


class LateRunner(StandInRunner):
    def run(self, label, items):
        self.client.check_allowed('claude-sonnet-5-5')
        self.client.clock.sleep(60)
        return super().run(label, items)


def stand_ins(compute, client, runner):
    """Replace, for one test, the steps' setup (the real client and runner), the look's computation and the gates
    that read the deposited code, the freeze and the bank."""
    def wrap(fn):
        def wrapped(*args, **kwargs):
            saved = lane._setup, lane.compute, gate.require, freeze.check_frozen
            lane._setup = lambda session, step: (
                collect.Context(session.root, session.config, client, 3, {e: 2 for e in SMALL}, {}), runner, medians())
            lane.compute = compute
            gate.require = lambda root, stage=None: {'registered_from': 'jnyq4'}
            freeze.check_frozen = lambda root: {}
            try:
                return fn(*args, **kwargs)
            finally:
                lane._setup, lane.compute, gate.require, freeze.check_frozen = saved
        return wrapped
    return wrap


def steps(session, names):
    for name in names:
        lane.STEP_FUNCTIONS[name](session)


def test_two_engines_past_the_first_look_take_the_second_look_at_the_projected_size():
    """D10 (a), 344-51: with two engines past the first look, the second look's size is the largest step from 220 to
    330 (8 to 12 here) that the projection fits in both caps, made once; the engine left out at the first look makes no
    further call; the pages are read before the look at that size."""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    compute = planned({'look1': ['gpt-6-luna', 'claude-sonnet-5-5']})
    stand_ins(compute, client, runner)(steps)(session, ('collect_stage_one', 'look1', 'collect_stage_two', 'look2'))
    state = lane.read_state(root)
    assert sorted(state['engines_in']) == ['claude-sonnet-5-5', 'gpt-6-luna'] and state['projection_made']
    assert state['second_size'] == 12 == load(root / 'collect' / 'second_look_projection.json')['size']
    first = [line for line in shown if line.startswith('FIRST LOOK')]
    assert first == ['FIRST LOOK: continue, with Claude Sonnet 5.5, GPT-6 Luna; sealed record SHA-256 %s.'
                     % state['look1_sha256']]
    assert collect.completed_prefix(root, 'gpt-6-luna') == collect.completed_prefix(root, 'claude-sonnet-5-5') == 12
    assert collect.completed_prefix(root, 'deepseek-flash') == 4
    assert not (root / 'anchors' / 'deepseek-flash' / 'stage2-start.json').exists()
    assert state['final_look'] == 'look2_n12' and 'look2-12' in state['pages']
    assert [c['n_pairs'] for c in compute.calls if c['name'].startswith('look2')] == [12]


def test_an_engine_that_stops_in_stage_two_while_three_collect_moves_the_second_look():
    """D10 (b), 344-51: an engine whose collection stops in the second stage while three collect leaves two; the case
    first arises there, and when the stage that met the stop returns the projection is made once and the two collect
    to its size (OPEN-CHOICES.md O17, as T4-research's note words it)."""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    compute = planned()
    run = stand_ins(compute, client, runner)(steps)
    run(session, ('collect_stage_one', 'look1'))
    assert sorted(lane.read_state(root)['engines_in']) == sorted(SMALL) and not lane.read_state(root)['projection_made']
    client.models['deepseek-flash'] = 'deepseek-flash-1201'
    run(session, ('collect_stage_two', 'look2'))
    state = lane.read_state(root)
    projection = load(root / 'collect' / 'second_look_projection.json')
    assert sorted(projection['engines']) == ['claude-sonnet-5-5', 'gpt-6-luna'] and projection['size'] == 12
    assert sorted(state['engines_in']) == ['claude-sonnet-5-5', 'gpt-6-luna'] and state['second_size'] == 12
    assert collect.completed_prefix(root, 'deepseek-flash') == 4
    assert collect.completed_prefix(root, 'gpt-6-luna') == collect.completed_prefix(root, 'claude-sonnet-5-5') == 12
    assert state['final_look'] == 'look2_n12'
    sizes = [r for r in collect.read_deviations(root) if r.get('kind') == 'second_look_size']
    assert len(sizes) == 1


def test_item_1_leaving_one_of_three_out_at_220_moves_the_second_look_after_an_interim_record():
    """D10 (c), 344-51 and 344-55: three engines pooled at 220 (8 here) and item 1 leaves one out: the look there is
    sealed as an interim record and the run prints only its decision, the engines that continue and its SHA-256; the
    two collect to the projected size, the pages are read again, and the second look is read there."""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    two = ['gpt-6-luna', 'deepseek-flash']
    compute = planned({'look2_n8': two, 'look2_n12': two})
    stand_ins(compute, client, runner)(steps)(session, ('collect_stage_one', 'look1', 'collect_stage_two', 'look2'))
    state = lane.read_state(root)
    interim = digest((root / 'looks' / 'look2_n8.json').read_bytes())
    second = [line for line in shown if line.startswith('SECOND LOOK')]
    assert second == ['SECOND LOOK: continue, with DeepSeek V4.1 Flash, GPT-6 Luna; sealed record SHA-256 %s.' % interim]
    assert state['interim_look_sha256'] == interim and state['final_look'] == 'look2_n12'
    assert 'look2-8' in state['pages'] and 'look2-12' in state['pages']
    assert collect.completed_prefix(root, 'claude-sonnet-5-5') == 8
    assert collect.completed_prefix(root, 'gpt-6-luna') == collect.completed_prefix(root, 'deepseek-flash') == 12
    assert [c['name'] for c in compute.calls if c['name'].startswith('look2')] == ['look2_n8', 'look2_n12']


def test_a_first_look_that_cannot_be_computed_with_two_engines_collecting_projects_the_second_looks_size():
    """D12 (T4-research, 9 November 2026), 344-51: where the first look cannot be computed and two engines are
    collecting, the study continues past the first look with two engines, so the second look's size is projected then;
    the engine that stopped before the first look's size makes no further call (344-55)."""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    client.models['deepseek-flash'] = 'deepseek-flash-1201'
    compute = planned(fail=('look1',))
    run = stand_ins(compute, client, runner)(steps)
    run(session, ('collect_stage_one', 'look1'))
    state = lane.read_state(root)
    assert state['look1_failed'] and (root / 'looks' / 'look1_failure.json').exists()
    assert state['pages']['look1']['answer'] == 'none'
    assert state['engines_in'] == ['gpt-6-luna', 'claude-sonnet-5-5'] and state['projection_made']
    assert state['second_size'] == 12 == load(root / 'collect' / 'second_look_projection.json')['size']
    assert any(line.startswith('FIRST LOOK: it could not be computed') for line in shown)
    run(session, ('collect_stage_two', 'look2'))
    state = lane.read_state(root)
    assert collect.completed_prefix(root, 'deepseek-flash') == 0
    assert not (root / 'anchors' / 'deepseek-flash' / 'stage2-start.json').exists()
    assert state['final_look'] == 'look2_n12'
    record = [c for c in compute.calls if c['name'] == 'look1_record']
    assert record and record[0]['engines'] == sorted(SMALL) and record[0]['stopped'] == ['deepseek-flash']


def test_the_last_day_passing_mid_stage_stops_each_engine_and_the_registered_outcome_is_reached():
    """D1 (T4-research, 9 November 2026), 344-55: the last day for calls is among the stops that leave an engine out
    of a look; a run still collecting when 31 March 2027 ends stops each engine at its completed pairs, permanently,
    and reaches its look, here NOT EVALUABLE, administratively incomplete, and the report."""
    config = small_config()
    # 23:40 with a minute a call: at most twenty calls, and one more for each other thread, can pass before midnight,
    # fewer than any engine needs for the stage's four pairs (36 batches on Claude Sonnet 5.5), however the engines'
    # threads share the clock, so every engine is still collecting when the last day ends.
    start = datetime.datetime(2027, 3, 31, 23, 40, tzinfo=datetime.timezone.utc)
    root, session, client, runner, shown = lane_world(config, start=start, late=True)
    compute = planned()
    stand_ins(compute, client, runner)(steps)(session, ('collect_stage_one', 'look1', 'report'))
    stops = {s['engine']: s['reason'] for s in collect.read_engine_stops(root)}
    assert stops == {e: collect.STOP_LAST_DAY for e in SMALL}
    assert all(collect.completed_prefix(root, e) < 4 for e in SMALL)
    state = lane.read_state(root)
    record = load(root / 'looks' / 'look1_incomplete.json')
    assert record['mark'] == analysis.NOT_EVALUABLE and record['reason'] == 'administratively_incomplete'
    assert {e: r['reason'] for e, r in record['stops'].items()} == stops
    assert state['done']['collect_stage_two']['status'] == 'skipped' and state['done']['report']['status'] == 'done'
    assert 'administratively incomplete' in (root / 'report' / 'REPORT.md').read_text('utf-8')
    assert compute.calls == []


def test_after_the_last_day_collection_needs_no_client_and_no_pre_flight():
    """D1: a run resumed after 31 March 2027 records the stop of every engine still short of the stage's size once,
    without building a client or asking for a pre-flight (none can pass after the last day), and the step completes."""
    config = small_config()
    root, required, sets = synthetic_workspace(config)
    clock = FakeClock(datetime.datetime(2027, 4, 2, 9, 0, tzinfo=datetime.timezone.utc))
    session = lane.Session(root, config, ask=lambda q: 'none', show=lambda *a: None, clock=clock, sleep=clock.sleep)
    state = lane.read_state(root)
    state['done'] = {s: {'status': 'done', 'utc': 'x', 'detail': None} for s in ('tests', 'bank', 'admit', 'freeze')}
    state['engines_in'] = list(SMALL)
    lane.write_state(root, state)
    rows = lane._collect(session, 'collect_stage_one', 1, 4, list(SMALL), 'stage1')
    assert {e: r['stopped'] for e, r in rows.items()} == {e: collect.STOP_LAST_DAY for e in SMALL}
    assert session._client is None and not (root / 'private').exists()
    lane._collect(session, 'collect_stage_one', 1, 4, list(SMALL), 'stage1')
    assert len(collect.read_engine_stops(root)) == 3
    lane.step_collect_stage_one(session)
    assert lane.read_state(root)['done']['collect_stage_one']['status'] == 'done'


def test_after_the_last_day_admission_reports_the_unit_registered_and_not_run_or_not_evaluable():
    """D1 at admission (lane.py's pre-flight requirement, which T4-research's D1 names, would stop the run there for
    ever): after 31 March 2027 no call can be made, so admission asks for no pre-flight. With no call of admission made
    the unit is reported as registered and not run, with its cause (344-77); with some made, no engine's admission was
    decided and P21 is NOT EVALUABLE at the cost of admission alone (344-47)."""
    from support83b import Opener, keys, openai_body
    config = small_config()
    late = datetime.datetime(2027, 4, 1, 8, 0, tzinfo=datetime.timezone.utc)
    saved = gate.require
    gate.require = lambda root, stage=None: {'registered_from': 'jnyq4'}
    try:
        for made in (False, True):
            root, required, sets = synthetic_workspace(config)
            if made:
                keys()
                clock = FakeClock(datetime.datetime(2027, 3, 31, 10, 0, tzinfo=datetime.timezone.utc))
                answer = lambda url, body: (200, json.dumps(openai_body('READY')).encode(), {})
                client = providers.Client(root, config, live=True, opener=Opener(answer), clock=clock, sleep=clock.sleep)
                try:
                    client.call('admit:gpt-6-luna:transport:1', 'gpt-6-luna', 'X', 'S', 'U')
                finally:
                    client.close()
            clock = FakeClock(late)
            session = lane.Session(root, config, ask=lambda q: 'none', show=lambda *a: None, clock=clock,
                                   sleep=clock.sleep)
            state = lane.read_state(root)
            state['done'] = {s: {'status': 'done', 'utc': 'x', 'detail': None} for s in ('tests', 'bank')}
            lane.write_state(root, state)
            lane.step_admit(session)
            assert session._client is None and not (root / 'run_start.json').exists()
            state = lane.read_state(root)
            assert all(state['done'][s]['status'] == 'skipped'
                       for s in ('freeze', 'collect_stage_one', 'look1', 'collect_stage_two', 'look2'))
            lane.step_report(session)
            text = (root / 'report' / 'REPORT.md').read_text('utf-8')
            if made:
                record = load(root / 'looks' / 'admission_not_evaluable.json')
                assert record['mark'] == analysis.NOT_EVALUABLE and set(record['excluded'].values()) == {'last_day'}
                # N3 (a): a stop at the registered last day, never an exclusion by admission.
                assert ('admission stopped at the registered last day for calls, 31 March 2027, before it had decided '
                        'on GPT-6 Luna, Claude Sonnet 5.5 and DeepSeek V4.1 Flash, and fewer than two engines were '
                        'admitted') in text
                assert 'admission excluded' not in text
            else:
                assert state['final_look'] is None and (root / 'admission' / 'registered_not_run.json').exists()
                assert ('Unit 83b (study identifier 41-D-COUNTED-v0.2) is registered and not run: its last day for '
                        'calls, 31 March 2027, passed before any call of its admission was made.') in text
                assert "P21's mark stays as Unit 83's run left it" in text
                # N3 (c): no scoring to blind and no look to add on the registered-and-not-run path.
                assert '- Blinding:' not in text and '- No rescue:' not in text
    finally:
        gate.require = saved


# ---- T4-research's delta read of r3 (9 November 2026): the study abandoned (N1), the first cause standing (N2), the
# words of a stop and of the untracked batches (N3), and a submission left at intent (N6).

ENDPOINT = 'https://api.anthropic.com/v1/messages/batches'


def abandon(root):
    """The author's recover choosing abandon_study, as Unit 83's recovery log records it: after it the paid client
    refuses to start (providers.Client)."""
    path = root / 'private' / 'recovery_log.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {'utc': '2026-12-05T13:30:00Z', 'request_id': 'a-held-request', 'cause': 'a transport hold after an outage',
             'action': 'abandon_study', 'reconciled_charge_usd': None, 'written_without_reading_any_score': True}
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(entry) + '\n')


class Listing:
    """A stand-in for the provider's list of batches and their results, GET only: `held` is [(batch id, created_at,
    [custom ids])]; with `fail`, every read fails as an unreachable provider does."""

    def __init__(self, held, fail=False):
        self.held, self.fail, self.calls = held, fail, []

    def __call__(self, method, url, body=None):
        self.calls.append((method, url))
        assert method == 'GET', 'the listing makes no POST'
        if self.fail:
            raise TimeoutError('the provider cannot be reached')
        if '?' in url:
            data = [{'id': ident, 'created_at': created, 'processing_status': 'ended',
                     'request_counts': {'succeeded': len(ids)}, 'results_url': ENDPOINT + '/' + ident + '/results'}
                    for ident, created, ids in self.held]
            return 200, json.dumps({'data': data, 'has_more': False,
                                    'last_id': data[-1]['id'] if data else None}).encode()
        ident = url.split('/')[-2]
        ids = [ids for name, created, ids in self.held if name == ident][0]
        return 200, ''.join(json.dumps({'custom_id': cid, 'result': {'type': 'succeeded'}}) + '\n' for cid in ids).encode()


def batch_rounds(root):
    """Two rounds of Claude Sonnet 5.5's batch route as their state files record them: in the first, submission 1 read
    unconfirmed, its two requests charged at their reservations and sent again in submission 2, which the provider took
    with an identifier; in the second, submission 1 is still at intent (the process stopped while sending it) and its
    round never ran again. Returns the custom ids of the two submissions with no identifier."""
    from p21b import batches
    out = {}
    for label, plan in (('claude-sonnet-5-5:s1:r1', 'resent'), ('claude-sonnet-5-5:s1:r2', 'intent')):
        slots = ['claude-sonnet-5-5:1:%d:%s:C:1' % (1 if plan == 'resent' else 2, which) for which in ('1', '2')]
        rows = [{'slot': s, 'jslot': s + ':1', 'row': '%s-%d' % (plan, i), 'send': 1, 'envelope': 100,
                 'reservation': 0.25, 'custom_id': batches.custom_id(s + ':1')} for i, s in enumerate(slots)]
        if plan == 'resent':
            first = {'n': 1, 'recorded_utc': '2026-12-05T11:30:00Z', 'batch_id': None, 'rows': rows,
                     'state': 'unconfirmed', 'unconfirmed_utc': '2026-12-05T11:31:00Z'}
            again = [dict(r, send=2, row=r['row'] + '-2', jslot=r['slot'] + '#send2') for r in rows]
            second = {'n': 2, 'recorded_utc': '2026-12-05T11:32:00Z', 'batch_id': 'msgbatch_recorded', 'rows': again,
                      'state': 'submitted'}
            submissions = [first, second]
            for r in rows:
                save(root / 'private' / 'calls' / r['row'] / 'result.json',
                     {'status': 'interrupted_charged_in_full', 'journal_charge_usd': r['reservation']})
        else:
            submissions = [{'n': 1, 'recorded_utc': '2026-12-05T11:50:00Z', 'batch_id': None, 'rows': rows,
                            'state': 'intent'}]
        save(root / 'batches' / (label.replace(':', '_') + '.json'),
             {'label': label, 'slots': slots, 'submissions': submissions, 'sends': {s: len(submissions) for s in slots},
              'final': {}})
        out[plan] = [r['custom_id'] for r in rows]
    return out


def test_after_the_study_is_abandoned_between_the_looks_the_lane_reaches_its_outcome_without_a_client():
    """N1 (T4-research's delta read of r3), 344-55 and 344-47: once the recovery log records abandon_study the paid
    client refuses to start, so no path after it may need one. Two engines pass the first look and the study is then
    abandoned: the second look's size is projected from the journal alone, each engine still collecting stops for good
    with its cause, the first look's INCONCLUSIVE stands, and the report is written."""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    compute = planned({'look1': ['gpt-6-luna', 'claude-sonnet-5-5']})
    run = stand_ins(compute, client, runner)(steps)
    run(session, ('collect_stage_one',))
    abandon(root)
    session._client = None
    run(session, ('look1', 'collect_stage_two', 'look2', 'report'))
    state = lane.read_state(root)
    assert session._client is None
    assert state['projection_made'] and (root / 'collect' / 'second_look_projection.json').exists()
    assert state['final_look'] == 'look2_not_reached'
    assert load(root / 'looks' / 'look2_not_reached.json')['mark'] == analysis.INCONCLUSIVE
    stops = {s['engine']: s['reason'] for s in collect.read_engine_stops(root)}
    assert stops == {'gpt-6-luna': collect.STOP_ABANDONED, 'claude-sonnet-5-5': collect.STOP_ABANDONED}
    assert state['done']['report']['status'] == 'done' and (root / 'report' / 'REPORT.md').exists()


def test_after_the_study_is_abandoned_the_report_lists_the_untracked_batches_without_a_client_and_says_what_records_show():
    """N1, N6 and N3 (b) (T4-research's delta read of r3), O9 with 344-86: after abandon_study the report step reads
    the provider's list of batches without the paid client, which refuses to start, and is written. A submission still
    at intent is listed as one that reads unconfirmed is. The report says of each submission only what its records
    show (charged, unsettled, sent again or not), and states no later act, such as publication, as done."""
    from p21b import sentences
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    abandon(root)
    ids = batch_rounds(root)
    listing = Listing([('msgbatch_recorded', '2026-12-05T11:32:10Z', ids['resent']),
                       ('msgbatch_lost', '2026-12-05T11:30:20Z', ids['resent']),
                       ('msgbatch_intent', '2026-12-05T11:50:05Z', ids['intent'])])
    session._client = None
    session.http = listing
    stand_ins(planned(), client, runner)(steps)(session, ('collect_stage_one', 'look1', 'report'))
    state = lane.read_state(root)
    assert session._client is None and state['done']['report']['status'] == 'done'
    assert all(method == 'GET' for method, url in listing.calls)
    record = load(root / 'batches' / 'untracked' / 'listing.json')
    assert sorted(k['batch_id'] for k in record['kept']) == ['msgbatch_intent', 'msgbatch_lost']
    windows = {w['label']: w for w in record['unconfirmed']}
    assert windows['claude-sonnet-5-5:s1:r2']['state'] == 'intent'
    text = (root / 'report' / 'REPORT.md').read_text('utf-8')
    section = text.split('## Batches the provider took without a recorded identifier (344-86)')[1].split('## Admissibility')[0]
    assert ('- claude-sonnet-5-5:s1:r1, submission 1: 2 requests, recorded at 2026-12-05T11:30:00Z; no reply said '
            'whether the provider took it; each charged at its reservation; each sent again in a later submission.') in section
    assert ('- claude-sonnet-5-5:s1:r2, submission 1: 2 requests, recorded at 2026-12-05T11:50:00Z; the run stopped '
            'while sending it, before any answer was recorded; each reservation left unsettled in the spending journal; '
            'none sent again.') in section
    assert sentences.UNTRACKED_READ_FOR in section
    assert 'published' not in section and 'never read' not in section and 'follow-up batch' not in section


def test_where_the_providers_list_cannot_be_read_the_report_is_written_and_says_so():
    """N1 (T4-research's delta read of r3): the report is always writable. Where the provider's list of batches cannot
    be read, that is recorded with its reason and the report says so, instead of stopping the step for ever. (The
    session keeps its stand-in client here, so that what is tested is the unreadable list, not the client.)"""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    abandon(root)
    batch_rounds(root)
    session.http = Listing([], fail=True)
    stand_ins(planned(), client, runner)(steps)(session, ('collect_stage_one', 'look1', 'report'))
    assert lane.read_state(root)['done']['report']['status'] == 'done'
    record = load(root / 'batches' / 'untracked' / 'listing.json')
    assert record['not_readable'].startswith('GateError') and record['kept'] == []
    text = (root / 'report' / 'REPORT.md').read_text('utf-8')
    assert ("The provider's list of batches could not be read at %s (%s), so whether the provider holds a batch from "
            "these submissions is not known." % (record['utc'], record['not_readable'])) in text


def test_after_the_study_is_abandoned_admission_reports_its_outcome_without_a_client_and_names_the_stop():
    """N1 and N3 (T4-research's delta read of r3), 344-47 and 344-77: abandoned before admission's receipt was
    written, admission builds no client and asks for no pre-flight. With no call of admission made the unit is
    registered and not run, with its cause; with some made, admission stopped before it decided on any engine, a stop
    and not an exclusion. Neither report prints the scorer's blinding or that no look was added, since no look was
    computed."""
    from support83b import Opener, openai_body
    config = small_config()
    saved = gate.require
    gate.require = lambda root, stage=None: {'registered_from': 'jnyq4'}
    try:
        for made in (False, True):
            root, required, sets = synthetic_workspace(config)
            clock = FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=datetime.timezone.utc))
            if made:
                keys()
                answer = lambda url, body: (200, json.dumps(openai_body('READY')).encode(), {})
                client = providers.Client(root, config, live=True, opener=Opener(answer), clock=clock, sleep=clock.sleep)
                try:
                    client.call('admit:gpt-6-luna:transport:1', 'gpt-6-luna', 'X', 'S', 'U')
                finally:
                    client.close()
            abandon(root)
            session = lane.Session(root, config, ask=lambda q: 'none', show=lambda *a: None, clock=clock,
                                   sleep=clock.sleep)
            state = lane.read_state(root)
            state['done'] = {s: {'status': 'done', 'utc': 'x', 'detail': None} for s in ('tests', 'bank')}
            lane.write_state(root, state)
            lane.step_admit(session)
            assert session._client is None and not (root / 'run_start.json').exists()
            lane.step_report(session)
            text = (root / 'report' / 'REPORT.md').read_text('utf-8')
            assert '- Blinding:' not in text and '- No rescue:' not in text
            if made:
                record = load(root / 'looks' / 'admission_not_evaluable.json')
                assert set(record['excluded'].values()) == {collect.STOP_ABANDONED}
                assert ('admission stopped when the study was abandoned, before it had decided on GPT-6 Luna, '
                        'Claude Sonnet 5.5 and DeepSeek V4.1 Flash, and fewer than two engines were admitted') in text
                assert 'admission excluded' not in text
            else:
                assert ('Unit 83b (study identifier 41-D-COUNTED-v0.2) is registered and not run: the study was '
                        'abandoned before any call of its admission was made.') in text
    finally:
        gate.require = saved


def test_a_later_stop_never_replaces_an_engines_first_permanent_stop_as_its_cause():
    """N2 (T4-research's delta read of r3), 344-71 ("the report names every engine and index left out, with its cause")
    and 344-55: an engine stopped at its cap in stage one keeps the cap as its cause when the run resumes after the
    last day for calls; only an engine with no permanent stop takes the last day as its cause."""
    config = small_config()
    root, session, client, runner, shown = lane_world(config)
    with (root / 'engine_stops.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'utc': '2027-03-20T10:00:00Z', 'engine': 'deepseek-flash', 'reason': collect.STOP_CAP,
                                 'detail': 'cap', 'completed_prefix': 0}) + '\n')
        handle.write(json.dumps({'utc': '2027-03-20T11:00:00Z', 'engine': 'gpt-6-luna', 'reason': collect.STOP_HELD,
                                 'detail': 'held', 'completed_prefix': 0}) + '\n')
    session.clock = FakeClock(datetime.datetime(2027, 4, 2, 9, 0, tzinfo=datetime.timezone.utc))
    rows = lane._collect(session, 'collect_stage_one', 1, 4, list(SMALL), 'stage1')
    assert rows['deepseek-flash']['stopped'] == collect.STOP_CAP
    assert rows['gpt-6-luna']['stopped'] == rows['claude-sonnet-5-5']['stopped'] == collect.STOP_LAST_DAY
    reasons = [(s['engine'], s['reason']) for s in collect.read_engine_stops(root)]
    assert ('deepseek-flash', collect.STOP_LAST_DAY) not in reasons
    stopped = lane._stopped(root, config, list(SMALL), 4)
    assert {e: r['reason'] for e, r in stopped.items()} == {'deepseek-flash': collect.STOP_CAP,
                                                             'gpt-6-luna': collect.STOP_LAST_DAY,
                                                             'claude-sonnet-5-5': collect.STOP_LAST_DAY}
    with (root / 'engine_stops.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'utc': '2027-04-02T09:00:00Z', 'engine': 'deepseek-flash', 'reason': 'last_day',
                                 'detail': 'written by r3 over the cap', 'completed_prefix': 0}) + '\n')
    assert lane._stopped(root, config, ['deepseek-flash'], 4)['deepseek-flash']['reason'] == collect.STOP_CAP
