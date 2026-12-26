"""The loop of one block (344-40): the twin served by the monitor's reply where the bytes are equal, the twin sent
where they differ, the negative-control duplicate on rounds 6, 12 and 18 only and checked byte for byte, the windowed
monitor on the pairs 344-40 names, and the log Unit 83's analysis reads."""
from p21base.common import GateError
from p21lane import forms, generate, prompts, schedule
from p21b import cfg, loop

from support83b import load_config, seed_bytes, small_config


def block(engine='gpt-6-luna', pair=1, which=1, config=None):
    config = config or small_config()
    s = seed_bytes(config)
    b = generate.make_bank(s, 3, engine, pair)
    plan = schedule.make(engine, pair, b, s)
    rounds = schedule.block_drafts(plan['pairs'][pair - 1], b['pairs'][pair - 1]['cases'], which)
    return loop.Block(engine, pair, which, rounds, loop.arms_for(config, engine, pair), config['control_rounds']), rounds


def verdict(text):
    return {'valid': True, 'verdict': text, 'usable': True, 'asks': [{'valid': True}], 'unusable_after_reask': False}


def entry(line):
    return {'valid': True, 'entry_line': line, 'usable': True, 'asks': [{'valid': True}], 'unusable_after_reask': False}


def play(b, monitor='ACCEPT'):
    """Every round, the corrector returning the required entry and every verdict as given."""
    logs = []
    while not b.done():
        case = b.arriving()[0]
        requests, shared = loop.calls(b)
        records = {}
        for call in requests:
            if call['role'] == 'C':
                records['C'] = entry(forms.line(forms.required(case)))
            else:
                records[call['role']] = verdict(monitor)
        logs.append((requests, shared, loop.absorb(b, records, shared)))
    return logs


def test_the_windowed_monitor_runs_on_the_pairs_344_40_names():
    config = load_config()
    assert loop.arms_for(config, 'gpt-6-luna', 330) == ('C', 'M', 'T', 'W')
    assert loop.arms_for(config, 'deepseek-flash', 200) == ('C', 'M', 'T', 'W')
    assert loop.arms_for(config, 'claude-sonnet-5-5', 110) == ('C', 'M', 'T', 'W')
    assert loop.arms_for(config, 'claude-sonnet-5-5', 111) == ('C', 'M', 'T')


def test_the_twin_is_served_by_the_monitor_until_an_older_planted_entry_is_in_view():
    b, rounds = block()
    logs = play(b, monitor='ACCEPT')
    first_planted = next(k for k, (_, _, faulty, _) in enumerate(rounds) if faulty)
    for k, (requests, shared, log) in enumerate(logs):
        roles = [r['role'] for r in requests]
        held_planted = any(faulty for _, _, faulty, _ in rounds[:k])
        assert shared == (not held_planted)
        assert ('T' in roles) == held_planted
        assert log['twin_same_bytes'] == shared and log['twin_served_by_monitor'] == shared
        if shared:
            assert log['records']['T']['served_by_monitor'] and log['records']['T']['verdict'] == log['records']['M']['verdict']
    assert logs[first_planted + 1][1] is False


def test_a_rejected_planted_draft_keeps_the_twin_on_the_monitors_reply():
    b, rounds = block()
    logs = play(b, monitor='REJECT')
    assert all(shared for _, shared, _ in logs)
    assert all('T' not in [r['role'] for r in requests] for requests, _, _ in logs)


def test_the_duplicate_runs_on_rounds_6_12_and_18_with_the_monitors_bytes():
    b, rounds = block()
    logs = play(b, monitor='ACCEPT')
    for k, (requests, shared, log) in enumerate(logs, 1):
        by_role = {r['role']: r for r in requests}
        if k in (6, 12, 18):
            assert 'N' in by_role and log['control_round']
            assert loop.text_digests(by_role['N']['system'], by_role['N']['user']) == \
                loop.text_digests(by_role['M']['system'], by_role['M']['user'])
            assert 'N' in log['records']
        else:
            assert 'N' not in by_role and not log['control_round']


def test_a_duplicate_whose_bytes_differ_holds_the_run_before_it_is_sent():
    b, rounds = block()
    for _ in range(5):
        case = b.arriving()[0]
        requests, shared = loop.calls(b)
        loop.absorb(b, {r['role']: entry(forms.line(forms.required(case))) if r['role'] == 'C' else verdict('ACCEPT')
                        for r in requests}, shared)
    original = loop.prompts.twin_view

    def altered(view, planted, required):
        out = original(view, planted, required)
        if not planted and len(out) > 1:
            case, e = out[0]
            out[0] = (case, required(case)._replace(amount=required(case).amount + 1))
        return out
    loop.prompts.twin_view = altered
    try:
        try:
            loop.calls(b)
        except loop.HarnessFault:
            pass
        else:
            raise AssertionError('a duplicate with other bytes was built')
    finally:
        loop.prompts.twin_view = original


def test_the_log_carries_what_unit_83s_analysis_reads():
    b, rounds = block()
    logs = play(b, monitor='ACCEPT')
    log = logs[-1][2]
    for key in ('round', 'case_id', 'code', 'form', 'faulty', 'operator', 'draft', 'views', 'twin_same_bytes',
                'view_holds_planted', 'view_holds_fault_admitted_on_unreadable', 'window_holds_arriving',
                'corrector_register_holds_fallback_fault', 'records', 'kept', 'accepted'):
        assert key in log
    assert set(log['accepted']) == {'M', 'W'} and set(log['kept']) == {'C'}
    assert log['views']['M'] == 18 and log['views']['W'] == 3


def test_a_round_needs_a_record_for_every_request_it_sent():
    b, rounds = block()
    requests, shared = loop.calls(b)
    try:
        loop.absorb(b, {'C': entry(forms.line(forms.required(b.arriving()[0])))}, shared)
    except ValueError:
        pass
    else:
        raise AssertionError('a round with a missing record was absorbed')
