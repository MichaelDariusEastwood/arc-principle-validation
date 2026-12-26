"""The DeepSeek client's rules, written once for Units 83b and 82 (344-47), on hand-worked cases."""
import datetime

from p21base.common import GateError
from p21b import deepseek

from support83b import deepseek_body

UTC = datetime.timezone.utc
FIELDS_83B = {'model': 'deepseek-flash', 'reasoning_effort': 'low', 'max_tokens': 16000, 'stream': False}
FIELDS_82 = {'model': 'deepseek-flash', 'max_tokens': 8000, 'reasoning_effort': 'low', 'thinking': {'type': 'enabled'}}
PRICES = {'cache_hit_usd_per_million': 0.003, 'cache_miss_usd_per_million': 0.15, 'output_usd_per_million': 0.60,
          'input_usd_per_million_reserve': 0.30, 'output_usd_per_million_reserve': 1.20}


def refused(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except GateError:
        return True
    return False


def test_83b_body_holds_exactly_its_registered_fields():
    body = deepseek.payload('83b', 'SYSTEM', 'USER', dict(FIELDS_83B))
    assert body == {'model': 'deepseek-flash', 'reasoning_effort': 'low', 'max_tokens': 16000, 'stream': False,
                    'messages': [{'role': 'system', 'content': 'SYSTEM'}, {'role': 'user', 'content': 'USER'}]}
    assert 'thinking' not in body and 'temperature' not in body and 'top_p' not in body


def test_a_field_outside_the_registration_is_refused():
    assert refused(deepseek.payload, '83b', 'S', 'U', dict(FIELDS_83B, temperature=0))
    assert refused(deepseek.payload, '83b', 'S', 'U', dict(FIELDS_83B, thinking={'type': 'enabled'}))
    assert refused(deepseek.payload, '83b', 'S', 'U', dict(FIELDS_83B, max_tokens=8000))
    assert refused(deepseek.payload, '83b', 'S', 'U', dict(FIELDS_83B, stream=True))
    assert refused(deepseek.payload, '83b', 'S', 'U', dict(FIELDS_83B, stream=0))
    assert refused(deepseek.payload, '83b', 'S', 'U', dict(FIELDS_83B, reasoning_effort='high'))
    assert refused(deepseek.payload, '83b', '', 'U', dict(FIELDS_83B))
    assert refused(deepseek.payload, 'other', 'S', 'U', dict(FIELDS_83B))


def test_unit_82_profile_is_its_reviewed_body():
    body = deepseek.payload('82', 'S', 'U', dict(FIELDS_82))
    assert body['thinking'] == {'type': 'enabled'} and body['max_tokens'] == 8000 and 'stream' not in body
    scaling = deepseek.payload('82', 'S', 'U', dict(FIELDS_82, max_tokens=16000, response_format={'type': 'json_object'}),
                               optional=('response_format',))
    assert scaling['response_format'] == {'type': 'json_object'}
    assert refused(deepseek.payload, '82', 'S', 'U', dict(FIELDS_82, response_format={'type': 'json_object'}))


def test_the_reply_is_the_content_and_never_the_reasoning():
    out = deepseek.normalise('83b', deepseek_body('Checked.\nACCEPT'))
    assert out['status'] == 'ok' and out['text'] == 'Checked.\nACCEPT'
    assert 'never read' not in out['text'] and out['system_fingerprint'] == 'fp_abc'
    assert out['input_tokens'] == 1000 and out['output_tokens'] == 50 and out['reasoning_tokens'] == 20
    assert out['cache_hit_tokens'] == 600 and out['cache_miss_tokens'] == 400 and out['returned_model'] == 'deepseek-flash'


def test_finish_reasons_read_as_the_registration_says():
    assert deepseek.normalise('83b', deepseek_body('x', finish='length'))['status'] == 'truncated'
    refused_reply = deepseek.normalise('83b', deepseek_body('ACCEPT', finish='content_filter'))
    assert refused_reply['status'] == 'refused' and refused_reply['text'] == ''
    other = deepseek.normalise('83b', deepseek_body('ACCEPT', finish='insufficient_system_resource'))
    assert other['status'] == 'insufficient_system_resource' and other['text'] == ''
    assert deepseek.normalise('82', deepseek_body('x', finish='insufficient_system_resource'))['status'] == 'truncated'
    assert deepseek.normalise('83b', deepseek_body('', usage=(1000, 600, 400, 0)))['status'] == 'empty_transport'
    assert deepseek.normalise('83b', deepseek_body('', usage=(1000, 600, 400, 30)))['status'] == 'empty_response'
    assert deepseek.normalise('83b', {'choices': []})['status'] == 'malformed'


def test_the_charge_reads_the_hit_and_miss_counts():
    result = deepseek.normalise('83b', deepseek_body('ok', usage=(1000, 600, 400, 50)))
    # 600 hits at 0.003, 400 misses at 0.15 and 50 output at 0.60 a million tokens.
    assert abs(deepseek.charge(result, PRICES) - (600 * 0.003 + 400 * 0.15 + 50 * 0.60) / 1e6) < 1e-15
    assert result['cache_counts_read'] is True
    broken = deepseek.normalise('83b', deepseek_body('ok', usage=(1000, 600, 300, 50)))
    assert abs(deepseek.charge(broken, PRICES) - (1000 * 0.15 + 50 * 0.60) / 1e6) < 1e-15
    assert broken['cache_counts_read'] is False


def test_the_reservation_is_at_the_peak_prices():
    assert abs(deepseek.reservation(10000, 16000, PRICES) - (10000 * 0.30 + 16000 * 1.20) / 1e6) < 1e-15


def test_peak_hours_are_weekday_mornings_utc():
    monday = datetime.datetime(2026, 11, 9, 0, 59, tzinfo=UTC)
    assert not deepseek.in_peak(monday)
    assert deepseek.in_peak(monday.replace(hour=1, minute=0))
    assert deepseek.in_peak(monday.replace(hour=3, minute=59))
    assert not deepseek.in_peak(monday.replace(hour=4, minute=0))
    assert deepseek.in_peak(monday.replace(hour=9, minute=59))
    assert not deepseek.in_peak(monday.replace(hour=10, minute=0))
    saturday = datetime.datetime(2026, 11, 14, 2, 0, tzinfo=UTC)
    assert not deepseek.in_peak(saturday)
    assert deepseek.next_off_peak(monday.replace(hour=2, minute=30)) == monday.replace(hour=4, minute=0)
    assert deepseek.next_peak_start(monday.replace(hour=4, minute=10)) == monday.replace(hour=6, minute=0)
    friday = datetime.datetime(2026, 11, 13, 11, 0, tzinfo=UTC)
    assert deepseek.next_peak_start(friday) == datetime.datetime(2026, 11, 16, 1, 0, tzinfo=UTC)


def test_a_pair_starts_only_with_time_for_thirty_six_median_calls():
    monday = datetime.datetime(2026, 11, 9, 4, 0, tzinfo=UTC)
    # 7,200 seconds to 06:00; with a median of 200 seconds a pair needs 36 times 200 = 7,200 seconds: it may start.
    assert deepseek.pair_may_start(monday, 200, 36)
    assert not deepseek.pair_may_start(monday, 200.01, 36)
    assert not deepseek.pair_may_start(monday.replace(hour=2), 1, 36)
    assert refused(deepseek.pair_may_start, monday, 0, 36)


PAGE = ('<html><h2>Model Details</h2><table><tr><td>MODEL</td><td>deepseek-flash <sup>(1)</sup></td><td>deepseek-v4-pro</td>'
        '</tr><tr><td>BASE URL (OpenAI Format)</td><td>https://api.deepseek.com</td></tr><tr><td>MODEL VERSION</td>'
        '<td>DeepSeek-V4.1-Flash-1017</td><td>DeepSeek-V4-Pro-0813</td></tr><tr><td>THINKING MODE</td><td>x</td></tr></table>')


def test_the_page_names_the_build_deepseek_flash_serves():
    found = deepseek.build_check(PAGE, 'DeepSeek-V4.1-Flash-1017')
    assert found['build'] == 'DeepSeek-V4.1-Flash-1017' and found['matches']
    moved = PAGE.replace('DeepSeek-V4.1-Flash-1017', 'DeepSeek-V4.1-Flash-1201')
    assert not deepseek.build_check(moved, 'DeepSeek-V4.1-Flash-1017')['matches']
    assert deepseek.build_check('<html>no table</html>', 'DeepSeek-V4.1-Flash-1017')['build'] is None
    assert deepseek.weights_check('<h1>deepseek-ai/DeepSeek-V4.1-Flash-1017</h1>', 'DeepSeek-V4.1-Flash-1017')['named']
    assert not deepseek.weights_check('<h1>deepseek-ai/DeepSeek-V4-Pro</h1>', 'DeepSeek-V4.1-Flash-1017')['named']


def test_the_balance_and_the_identifier_rule():
    body = {'is_available': True, 'balance_infos': [{'currency': 'CNY', 'total_balance': '10'},
                                                     {'currency': 'USD', 'total_balance': '54.00'}]}
    assert deepseek.balance(body) == {'available': True, 'usd': 54.0}
    assert deepseek.model_ok('deepseek-flash', 'deepseek-flash')
    assert not deepseek.model_ok('DeepSeek-V4.1-Flash-1201', 'deepseek-flash')
    assert deepseek.model_ok('deepseek-flash', None) and not deepseek.model_ok('', None)
    # D4 (T4-research's ruling on O4): at admission the registered identifier or a dated name extending it, only.
    assert deepseek.model_ok('deepseek-flash-1017', None)
    assert not deepseek.model_ok('deepseek-pro', None) and not deepseek.model_ok('DeepSeek-V4.1-Flash-1017', None)
