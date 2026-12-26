"""The synchronous client for three providers (344-47, 344-55), with stand-in HTTP interfaces: request fields, reply
reading, settlement, holds, the identifier rule, stop_at, the last day for calls, off-peak waits and the caps."""
import datetime
import json

from p21base import providers as u83p
from p21base.common import GateError
from p21b import collect, providers

from support83b import (PLACEHOLDERS, FakeClock, Opener, anthropic_body, deepseek_body, drop_keys, keys, load_config,
                        openai_body, temp_root)

UTC = datetime.timezone.utc


def client(answer, *, moment=None, caps=None, expected=None):
    keys(**PLACEHOLDERS)
    clock = FakeClock(moment or datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
    opener = Opener(answer)
    c = providers.Client(temp_root(), load_config(), live=True, opener=opener, clock=clock, sleep=clock.sleep,
                         caps=caps, expected_models=expected)
    return c, opener, clock


def raises(kind, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except kind:
        return True
    return False


def test_no_paid_call_without_live_and_without_a_key():
    assert raises(GateError, providers.Client, temp_root(), load_config())
    c, opener, _ = client(lambda url, body: (200, json.dumps(openai_body('ACCEPT')).encode(), {}))
    try:
        drop_keys('OPENAI_API_KEY')
        assert raises(GateError, c.call, 's:1', 'gpt-6-luna', 'M', 'SYSTEM', 'USER')
        assert opener.requests == []
    finally:
        c.close()


def test_gpt_6_luna_sends_unit_83s_body_and_reads_its_text():
    c, opener, _ = client(lambda url, body: (200, json.dumps(openai_body('Checked.\nREJECT')).encode(), {}))
    try:
        result = c.call('gpt-6-luna:1:1:1:M', 'gpt-6-luna', 'M', 'SYSTEM', 'USER')
        sent = opener.requests[0]
        assert sent['url'] == 'https://api.openai.com/v1/responses'
        assert sent['body'] == {'model': 'gpt-6-luna', 'max_output_tokens': 16000, 'reasoning': {'effort': 'low'},
                                'service_tier': 'flex', 'store': False, 'prompt_cache_options': {'mode': 'explicit'},
                                'instructions': 'SYSTEM', 'input': [{'role': 'user', 'content': 'USER'}]}
        assert result['status'] == 'ok' and result['text'] == 'Checked.\nREJECT'
        assert abs(result['journal_charge_usd'] - (120 * 0.05 + 30 * 0.25) / 1e6) < 1e-15
        assert result['first_started_utc'] == result['started_utc']
    finally:
        c.close()


def test_sonnet_on_the_standard_route_charges_a_cache_write_and_never_holds_on_it():
    body = anthropic_body('Checked.\nACCEPT', usage=(50, 900, 0, 40))
    c, opener, _ = client(lambda url, b: (200, json.dumps(body).encode(), {}))
    try:
        result = c.call('claude-sonnet-5-5:1:1:1:M/r2', 'claude-sonnet-5-5', 'M', 'SYSTEM', 'USER')
        sent = opener.requests[0]
        assert sent['url'] == 'https://api.anthropic.com/v1/messages'
        assert sent['body'] == {'model': 'claude-sonnet-5-5', 'max_tokens': 16000, 'output_config': {'effort': 'low'},
                                'thinking': {'type': 'adaptive'},
                                'system': [{'type': 'text', 'text': 'SYSTEM', 'cache_control': {'type': 'ephemeral'}}],
                                'messages': [{'role': 'user', 'content': 'USER'}]}
        assert sent['headers']['anthropic-version'] == '2023-06-01'
        assert result['status'] == 'ok' and result['text'] == 'Checked.\nACCEPT' and 'never read' not in result['text']
        expected = (50 * 2.0 + 900 * 2.0 * 1.25 + 40 * 10.0) / 1e6
        assert abs(result['journal_charge_usd'] - expected) < 1e-15
        assert c.held('claude-sonnet-5-5') == []
    finally:
        c.close()


def test_sonnet_cache_reads_at_five_hundredths_of_the_input_price():
    body = anthropic_body('ACCEPT', usage=(10, 0, 1000, 20))
    c, _, _ = client(lambda url, b: (200, json.dumps(body).encode(), {}))
    try:
        result = c.call('a', 'claude-sonnet-5-5', 'M', 'S', 'U')
        assert abs(result['journal_charge_usd'] - (10 * 2.0 + 1000 * 2.0 * 0.05 + 20 * 10.0) / 1e6) < 1e-15
    finally:
        c.close()


def test_a_tier_other_than_the_routes_holds_the_provider():
    body = anthropic_body('ACCEPT', tier='priority')
    c, _, _ = client(lambda url, b: (200, json.dumps(body).encode(), {}))
    try:
        assert raises(u83p.ProviderHeld, c.call, 'a', 'claude-sonnet-5-5', 'M', 'S', 'U')
        assert c.held('claude-sonnet-5-5')
        assert raises(u83p.ProviderHeld, c.call, 'b', 'claude-sonnet-5-5', 'M', 'S', 'U')
    finally:
        c.close()


def test_truncated_and_refused_replies_are_returned_without_their_text():
    replies = iter([anthropic_body('partial', stop='max_tokens'),
                    dict(anthropic_body('ACCEPT', stop='refusal'), stop_details={'category': 'cyber'}),
                    anthropic_body('ACCEPT', stop='pause_turn')])
    c, _, _ = client(lambda url, b: (200, json.dumps(next(replies)).encode(), {}))
    try:
        first = c.call('a', 'claude-sonnet-5-5', 'M', 'S', 'U')
        second = c.call('b', 'claude-sonnet-5-5', 'M', 'S', 'U')
        third = c.call('c', 'claude-sonnet-5-5', 'M', 'S', 'U')
        assert first['status'] == 'truncated' and first['text'] == ''
        assert second['status'] == 'refused' and second['refusal_category'] == 'cyber' and second['text'] == ''
        assert third['status'] == 'pause_turn' and third['text'] == ''
        record = collect.judge(third, 'claude-sonnet-5-5', 'M', None)
        assert record['valid'] is False and record['reason'] == 'abnormal_finish'
    finally:
        c.close()


def test_the_identifier_rule_on_each_engine():
    c, _, _ = client(lambda url, b: (200, json.dumps(anthropic_body('ACCEPT', model='claude-haiku-5-5')).encode(), {}))
    try:
        assert c.call('a', 'claude-sonnet-5-5', 'M', 'S', 'U')['status'] == u83p.MODEL_CHANGED
    finally:
        c.close()
    c, _, _ = client(lambda url, b: (200, json.dumps(openai_body('ACCEPT', model='gpt-6-luna-2026-11-01')).encode(), {}))
    try:
        assert c.call('a', 'gpt-6-luna', 'M', 'S', 'U')['status'] == 'ok'
    finally:
        c.close()
    c, _, _ = client(lambda url, b: (200, json.dumps(openai_body('ACCEPT', model='gpt-6-luna-2026-11-01')).encode(), {}),
                     expected={'gpt-6-luna': 'gpt-6-luna'})
    try:
        assert c.call('a', 'gpt-6-luna', 'M', 'S', 'U')['status'] == u83p.MODEL_CHANGED
    finally:
        c.close()
    c, _, _ = client(lambda url, b: (200, json.dumps(deepseek_body('ACCEPT', model='deepseek-flash-1201')).encode(), {}),
                     moment=datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC), expected={'deepseek-flash': 'deepseek-flash'})
    try:
        result = c.call('a', 'deepseek-flash', 'M', 'S', 'U')
        assert result['status'] == u83p.MODEL_CHANGED and result['system_fingerprint'] == 'fp_abc'
        try:
            collect.judge(result, 'deepseek-flash', 'M', None)
        except collect.ModelChanged:
            pass
        else:
            raise AssertionError('a changed model did not end the engine')
    finally:
        c.close()


def test_deepseeks_identifier_at_admission_is_the_registered_one():
    """D4 (T4-research's ruling on O4, 9 November 2026): at admission DeepSeek V4.1 Flash's reply must carry the
    registered identifier, deepseek-flash, or a dated name that extends it, Unit 83's GPT-6 Luna rule; any other model
    fails its transport check as model_changed, so the engine is not admitted."""
    for name in ('deepseek-flash', 'deepseek-flash-1017', 'deepseek-flash-2026-10-17'):
        assert providers.model_ok('deepseek-flash', name, None), name
    for name in ('DeepSeek-V4.1-Flash-1017', 'deepseek-pro', 'deepseek-flash-', 'deepseek-flash-v2', 'deepseek-chat', ''):
        assert not providers.model_ok('deepseek-flash', name, None), name
    assert providers.model_ok('deepseek-flash', 'deepseek-flash-1017', 'deepseek-flash-1017')
    assert not providers.model_ok('deepseek-flash', 'deepseek-flash', 'deepseek-flash-1017')
    moment = datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    for name, status in (('deepseek-pro', u83p.MODEL_CHANGED), ('DeepSeek-V4.1-Flash-1017', u83p.MODEL_CHANGED),
                         ('deepseek-flash', 'ok')):
        c, _, _ = client(lambda url, b, name=name: (200, json.dumps(deepseek_body('READY', model=name)).encode(), {}),
                         moment=moment)
        try:
            result = c.call('admit:deepseek-flash:transport:1', 'deepseek-flash', 'X', 'S', 'U')
            assert result['status'] == status and result['returned_model'] == name, (name, result['status'])
        finally:
            c.close()


def test_deepseek_waits_for_off_peak_and_settles_from_hit_and_miss():
    monday_peak = datetime.datetime(2026, 11, 9, 7, 30, tzinfo=UTC)
    c, opener, clock = client(lambda url, b: (200, json.dumps(deepseek_body('ACCEPT')).encode(), {}), moment=monday_peak)
    try:
        result = c.call('deepseek-flash:1:1:1:M', 'deepseek-flash', 'M', 'SYSTEM', 'USER')
        assert clock.slept and clock.moment >= datetime.datetime(2026, 11, 9, 10, 0, tzinfo=UTC)
        assert opener.requests[0]['body'] == {'model': 'deepseek-flash', 'reasoning_effort': 'low', 'max_tokens': 16000,
                                              'stream': False, 'messages': [{'role': 'system', 'content': 'SYSTEM'},
                                                                            {'role': 'user', 'content': 'USER'}]}
        assert abs(result['journal_charge_usd'] - (600 * 0.003 + 400 * 0.15 + 50 * 0.60) / 1e6) < 1e-15
        envelope = len(json.dumps(opener.requests[0]['body'], sort_keys=True, separators=(',', ':')).encode()) + 4096
        assert abs(result['reservation_usd'] - (envelope * 0.30 + 16000 * 1.20) / 1e6) < 1e-12
    finally:
        c.close()


def test_a_reply_keeps_the_time_it_was_received_and_a_replay_reads_it():
    """D5 (T4-research, 9 November 2026): the synchronous client records when it read each reply, in result.json, so
    that a pair replayed after a restart keeps its recorded times (344-83, the thirds) and never takes the replay's."""
    c, opener, clock = client(lambda url, b: (200, json.dumps(openai_body('Checked.\nACCEPT')).encode(), {}))
    try:
        first = c.call('gpt-6-luna:1:1:1:M', 'gpt-6-luna', 'M', 'SYSTEM', 'USER')
        assert first['received_utc'] == '2026-12-05T12:00:00+00:00'
        clock.moment = datetime.datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
        again = c.call('gpt-6-luna:1:1:1:M', 'gpt-6-luna', 'M', 'SYSTEM', 'USER')
        assert len(opener.requests) == 1 and again['received_utc'] == first['received_utc']
        assert collect._judged(again, 'gpt-6-luna', 'M', None)['received_utc'] == '2026-12-05T12:00:00+00:00'
    finally:
        c.close()
    restarted = {'started_utc': '2026-12-05T12:00:00+00:00', 'elapsed_seconds': 42.0}
    assert collect._times(restarted)['received_utc'] == '2026-12-05T12:00:42+00:00'
    assert collect._times({'started_utc': '2026-12-05T12:00:00+00:00', 'elapsed_seconds': None})['received_utc'] == \
        '2026-12-05T12:00:00+00:00'


def test_a_transport_failure_is_issued_again_and_then_held():
    attempts = []

    def answer(url, body):
        attempts.append(url)
        return (429, b'{"error":{"type":"rate_limit_error"}}', {'retry-after': '5'})
    c, _, clock = client(answer)
    try:
        assert raises(u83p.TransportHold, c.call, 'a', 'gpt-6-luna', 'M', 'S', 'U')
        assert len(attempts) == 6 and clock.slept == [30.0, 120.0, 600.0, 1800.0, 3600.0]
    finally:
        c.close()
    answers = iter([(529, b'{"error":{"type":"overloaded_error"}}', {}), (200, json.dumps(anthropic_body('ACCEPT')).encode(), {})])
    c, _, clock = client(lambda url, b: next(answers))
    try:
        assert c.call('a', 'claude-sonnet-5-5', 'M', 'S', 'U')['status'] == 'ok' and clock.slept == [30.0]
    finally:
        c.close()


def test_stop_at_ends_one_providers_calls_from_its_time():
    c, opener, clock = client(lambda url, b: (200, json.dumps(openai_body('ACCEPT') if 'openai' in url else deepseek_body('ACCEPT')).encode(), {}))
    try:
        collect.write_stop_at(c.root, 'deepseek', 'build', '2026-12-05')
        assert raises(u83p.EngineStopped, c.call, 'a', 'deepseek-flash', 'M', 'S', 'U')
        assert c.call('b', 'gpt-6-luna', 'M', 'S', 'U')['status'] == 'ok'
        collect.write_stop_at(c.root, 'openai', 'price', '2026-12-06T09:00:00Z')
        assert c.call('c', 'gpt-6-luna', 'M', 'S', 'U')['status'] == 'ok'
        clock.moment = datetime.datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
        assert raises(u83p.EngineStopped, c.call, 'd', 'gpt-6-luna', 'M', 'S', 'U')
        assert raises(GateError, collect.write_stop_at, c.root, 'openai', 'build', '2026-12-06')
    finally:
        c.close()


def test_no_call_after_the_last_day():
    c, opener, _ = client(lambda url, b: (200, json.dumps(openai_body('ACCEPT')).encode(), {}),
                          moment=datetime.datetime(2027, 4, 1, 0, 0, tzinfo=UTC))
    try:
        assert raises(GateError, c.call, 'a', 'gpt-6-luna', 'M', 'S', 'U') and opener.requests == []
        # D1: the refusal is a permanent stop of the engine's collection (344-55), recorded under its own reason.
        assert raises(providers.LastDayPassed, c.call, 'a', 'gpt-6-luna', 'M', 'S', 'U')
        assert issubclass(providers.LastDayPassed, u83p.EngineStopped)
        assert collect.STOP_LAST_DAY in collect.PERMANENT_STOPS and opener.requests == []
    finally:
        c.close()
    c, opener, _ = client(lambda url, b: (200, json.dumps(openai_body('ACCEPT')).encode(), {}),
                          moment=datetime.datetime(2027, 3, 31, 23, 59, tzinfo=UTC))
    try:
        assert c.call('a', 'gpt-6-luna', 'M', 'S', 'U')['status'] == 'ok'
    finally:
        c.close()


def test_the_cap_refuses_a_reservation_and_caps_never_rise():
    config = load_config()
    by_key = {config['engines'][e]['budget_key']: config['engines'][e]['cap_usd'] for e in config['engines']}
    tiny = dict(by_key)
    tiny['41-D-COUNTED-v0.2/openai'] = 0.001
    c, opener, _ = client(lambda url, b: (200, json.dumps(openai_body('ACCEPT')).encode(), {}), caps=tiny)
    try:
        assert raises(u83p.CapReached, c.call, 'a', 'gpt-6-luna', 'M', 'S', 'U') and opener.requests == []
    finally:
        c.close()
    high = dict(by_key)
    high['41-D-COUNTED-v0.2/anthropic'] = 300.0
    keys(**PLACEHOLDERS)
    assert raises(GateError, providers.Client, temp_root(), config, live=True, caps=high)


def test_a_changed_configuration_cannot_send_another_body():
    config = load_config()
    config['engines']['deepseek-flash']['request_fields']['thinking'] = {'type': 'disabled'}
    assert raises(GateError, providers.check_identity, config)
    config = load_config()
    config['providers']['anthropic']['endpoint'] = 'https://example.invalid/v1/messages'
    assert raises(GateError, providers.check_identity, config)
    config = load_config()
    config['engines']['claude-sonnet-5-5']['request_fields']['max_tokens'] = 64000
    assert raises(GateError, providers.check_identity, config)
