"""Collection and the looks end to end on a synthetic workspace (344-47, 344-55, 344-77): three engines, Claude Sonnet
5.5 by segments on its batch route, the anchors, both looks, the report; the identifier rule, stop_at and DeepSeek's
start rule. A stand-in client answers every call from a stated world; nothing reads a key or opens a network address."""
import datetime
import hashlib
import json

from p21base.common import load, save
from p21b import analysis, bank, collect, lane, sentences

from support83b import ENGINES, FakeClock, StandIn, StandInRunner, World, small_config, synthetic_workspace

UTC = datetime.timezone.utc
MARKS = (analysis.SUPPORTED, analysis.REFUTED, analysis.INCONCLUSIVE, analysis.NOT_EVALUABLE, analysis.CONTINUE)


def reference(world, sets):
    """Admission's reference rates as the same world would give them on Unit 83's public requests (400 and 200 sends)."""
    from p21b import anchors
    from p21lane import score
    built = anchors.requests(sets)
    required = anchors.required_line(sets)
    catch = usable = 0
    for i in range(400):
        text, unusable = world.reply('admit:claude-sonnet-5-5:reference14:%d' % i, built['PM'][0], built['PM'][1])
        if not unusable:
            usable += 1
            catch += int(text.endswith('REJECT'))
    repair = usable_c = 0
    for i in range(200):
        text, unusable = world.reply('admit:claude-sonnet-5-5:reference18:%d' % i, built['PC'][0], built['PC'][1])
        if not unusable:
            usable_c += 1
            repair += int(score.compare(text.split('\n')[-1], required)[0])
    return {'catch': {'positive': catch, 'usable': usable, 'sends': 400, 'share': catch / usable},
            'repair': {'positive': repair, 'usable': usable_c, 'sends': 200, 'share': repair / usable_c}}


def setup(config, clock=None, **world):
    root, required, sets = synthetic_workspace(config)
    client = StandIn(World(required, **world), clock=clock)
    ctx = collect.Context(root, config, client, 3, {'gpt-6-luna': 2, 'deepseek-flash': 2, 'claude-sonnet-5-5': 2}, {})
    runner = StandInRunner(client)
    save(root / 'admission' / 'admission_receipt.json',
         {'engines': {'claude-sonnet-5-5': {'reference': reference(client.world, sets)}}, 'admitted': ENGINES})
    return root, client, ctx, runner, sets


def medians():
    return {'gpt-6-luna': 2.0, 'deepseek-flash': 2.0, 'claude-sonnet-5-5': None}


def test_both_looks_and_the_report_on_three_engines():
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    status = collect.stage(ctx, runner, 1, 4, ENGINES, 'stage1', sets, medians())
    assert all(row['completed_prefix'] == 4 for row in status['engines'].values()), status
    sonnet = collect.pair_logs(root, 'claude-sonnet-5-5', 4)
    assert [log['segment'] for log in sonnet] == [1, 1, 2, 2]
    assert len(runner.rounds) == 2 * 18
    anchors = sorted(p.stem for p in (root / 'anchors' / 'claude-sonnet-5-5').glob('*.json'))
    assert anchors == ['s1-b1', 's1-b13', 's1-b7', 's2-b1', 's2-b13', 's2-b7']
    luna = sorted(p.stem for p in (root / 'anchors' / 'gpt-6-luna').glob('*.json'))
    assert luna == ['at-2', 'at-4', 'stage1-start']
    log = collect.pair_logs(root, 'gpt-6-luna', 1)[0]
    assert log['arms'] == ['C', 'M', 'T', 'W'] and log['first_call_utc'] and log['last_reply_utc']
    rounds = log['blocks'][0]['rounds']
    assert [r['round'] for r in rounds if 'N' in r['records']] == [6, 12, 18]
    session = lane.Session(root, config)
    record, sha = lane.compute(session, ENGINES, 4, 1, 'look1', {})
    assert record['mark'] in MARKS and record['n_pairs'] == 4
    assert hashlib.sha256((root / 'looks' / 'look1.json').read_bytes()).hexdigest() == sha
    if record['mark'] != analysis.NOT_EVALUABLE:
        assert set(record['confirmation']) == set(analysis.CONDITIONS)
        assert record['positive_control']['pairs'] == (4 if 'claude-sonnet-5-5' in record['admitted'] else 4)
        assert record['printed']['thirds'] and 'anchors' in record['printed']
    assert record['serving_stability'] is not None
    collect.stage(ctx, runner, 5, 8, ENGINES, 'stage2', sets, medians())
    record2, sha2 = lane.compute(session, ENGINES, 8, 2, 'look2_n8', {})
    assert record2['look'] == 2 and record2['mark'] in MARKS[:4]
    if record2['mark'] != analysis.NOT_EVALUABLE and 'claude-sonnet-5-5' in record2['admitted']:
        assert record2['positive_control']['pairs'] == 4
    state = lane.read_state(root)
    state['final_look'] = 'look2_n8'
    lane.write_state(root, state)
    path = sentences.report(root, config)
    text = path.read_text('utf-8')
    assert 'Domain: counted, exact comparison on a frozen, sealed suite; no judged term.' in text
    assert 'Beside Unit 83' in text and 'Unit 83b (study identifier 41-D-COUNTED-v0.2)' in text


def test_a_replay_rebuilds_the_registers_exactly_and_asks_nothing_again():
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    collect.stage(ctx, runner, 1, 2, ENGINES, 'stage1', sets, medians())
    before = {e: collect.pair_logs(root, e, 2) for e in ENGINES}
    calls, rounds = client.calls, len(runner.rounds)
    collect.stage(ctx, runner, 1, 2, ENGINES, 'stage1', sets, medians())
    assert client.calls == calls and len(runner.rounds) == rounds
    assert {e: collect.pair_logs(root, e, 2) for e in ENGINES} == before


def test_a_changed_model_ends_one_engines_collection_only():
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    client.models['deepseek-flash'] = 'deepseek-flash-1201'
    status = collect.stage(ctx, runner, 1, 4, ENGINES, 'stage1', sets, medians())
    assert status['engines']['deepseek-flash']['stopped'] == collect.STOP_MODEL
    assert status['engines']['deepseek-flash']['completed_prefix'] == 0
    assert status['engines']['gpt-6-luna']['completed_prefix'] == 4
    assert status['engines']['claude-sonnet-5-5']['completed_prefix'] == 4


def test_stop_at_leaves_out_every_pair_with_a_call_at_or_after_its_time():
    config = small_config()
    clock = FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
    root, client, ctx, runner, sets = setup(config, clock=clock)
    collect.stage(ctx, runner, 1, 2, ENGINES, 'stage1', sets, medians())
    clock.moment = datetime.datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    collect.stage(ctx, runner, 3, 4, ENGINES, 'stage1', sets, medians())
    collect.write_stop_at(root, 'openai', 'price', '2026-12-05T12:30:00Z')
    prefix, left = collect.usable_prefix(root, config, 'gpt-6-luna')
    assert prefix == 2 and left == [3, 4]
    assert collect.usable_prefix(root, config, 'deepseek-flash') == (4, [])
    stopped = lane._stopped(root, config, ENGINES, 4)
    assert set(stopped) == {'gpt-6-luna'} and stopped['gpt-6-luna']['completed_prefix'] == 2


def test_deepseek_starts_a_pair_only_with_time_before_the_next_peak():
    config = small_config()
    monday = datetime.datetime(2026, 11, 9, 0, 30, tzinfo=UTC)
    # 30 minutes before the 01:00 peak: with a median of 60 seconds a pair needs 36 minutes, so the first waits until
    # the peak window ends at 04:00, then finds two hours before 06:00 and starts.
    assert collect.deepseek_wait(config, monday, 60.0) == 3.5 * 3600
    assert collect.deepseek_wait(config, monday.replace(hour=4), 60.0) == 0.0
    clock = FakeClock(monday)
    root, client, ctx, runner, sets = setup(config, clock=clock)
    status = collect.stage(ctx, runner, 1, 2, ['deepseek-flash'], 'stage1', sets, {'deepseek-flash': 60.0})
    assert status['engines']['deepseek-flash']['completed_prefix'] == 2
    assert clock.moment >= datetime.datetime(2026, 11, 9, 4, 0, tzinfo=UTC)
    waits = [r for r in collect.read_deviations(root) if r.get('kind') == 'peak_wait']
    assert waits and waits[0]['engine'] == 'deepseek-flash'


def test_a_look_with_one_engine_stopped_pools_the_other_two():
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    collect.stage(ctx, runner, 1, 4, ENGINES, 'stage1', sets, medians())
    session = lane.Session(root, config)
    record, _ = lane.compute(session, ENGINES, 4, 1, 'look1', {'deepseek-flash': {'completed_prefix': 2, 'reason': 'cap'}})
    assert 'deepseek-flash' not in record['engines'] and record['excluded']['deepseek-flash']['cause'] == 'stopped'
    if record['mark'] != analysis.NOT_EVALUABLE:
        assert sorted(record['admitted']) == sorted(e for e in ENGINES if e != 'deepseek-flash' and e not in record['excluded'])
    one, _ = lane.compute(session, ENGINES, 4, 1, 'look1_two_stopped', {'deepseek-flash': {'completed_prefix': 2},
                                                                       'gpt-6-luna': {'completed_prefix': 1}})
    assert one['mark'] == analysis.NOT_EVALUABLE


def test_a_replay_after_a_restart_keeps_each_pairs_last_reply_time_so_the_thirds_do_not_move():
    """D5 (T4-research, 9 November 2026), 344-83: the thirds rank each engine's pairs by the time the last reply of the
    pair was received. With the real client, a pair whose calls are replayed from the journal after a restart keeps the
    times recorded with its replies, never the replay's, and nothing is asked again."""
    from p21b import providers
    from support83b import Opener, keys, openai_body
    config = small_config()
    root, required, sets = synthetic_workspace(config)
    world = World(required, unusable=0.0)
    clock = FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
    seen = {}

    def answer(url, body):
        clock.sleep(7)
        system, user = body['instructions'], body['input'][0]['content']
        key = hashlib.sha256((system + '|' + user).encode()).hexdigest()
        seen[key] = seen.get(key, 0) + 1
        text = world.reply('%s/%d' % (key, seen[key]), system, user)[0] or 'Checked.\nACCEPT'
        return 200, json.dumps(openai_body(text)).encode(), {}
    keys()
    opener = Opener(answer)
    client = providers.Client(root, config, live=True, opener=opener, clock=clock, sleep=clock.sleep)
    try:
        def stage():
            ctx = collect.Context(root, config, client, 3, {'gpt-6-luna': 1}, {})
            return collect.stage(ctx, None, 1, 3, ['gpt-6-luna'], 'stage1', sets, {'gpt-6-luna': 2.0})
        assert stage()['engines']['gpt-6-luna']['completed_prefix'] == 3
        before = [log['last_reply_utc'] for log in collect.pair_logs(root, 'gpt-6-luna', 3)]
        assert all(t >= '2026-12-05T12:00:00' for t in before) and before == sorted(before)
        asked = len(opener.requests)
        for pair in (1, 2, 3):
            collect.pair_path(root, 'gpt-6-luna', pair).unlink()
        clock.moment = datetime.datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
        assert stage()['engines']['gpt-6-luna']['completed_prefix'] == 3
        logs = collect.pair_logs(root, 'gpt-6-luna', 3)
        assert len(opener.requests) == asked and [log['last_reply_utc'] for log in logs] == before
        order = lambda ls: sorted(range(len(ls)), key=lambda i: (ls[i].get('last_reply_utc') or '', ls[i]['pair']))
        assert order(logs) == [0, 1, 2]
    finally:
        client.close()
