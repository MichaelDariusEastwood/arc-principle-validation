"""The author's pre-flight (344-47, 344-86): the provider-side caps must equal the registered ones (D3, T4-research's
ruling on O25, 9 November 2026), at the pre-flight on which the run-start record rests and, against that record, at a
later one; with stand-ins for the providers' interfaces and pages. Nothing reads a key or opens a network address."""
import json

from p21base.common import save
from p21b import preflight

from support83b import keys, load_config, temp_root

PAGE = ('<html><h2>Model Details</h2><table><tr><td>MODEL</td><td>deepseek-flash <sup>(1)</sup></td><td>deepseek-v4-pro</td>'
        '</tr><tr><td>BASE URL (OpenAI Format)</td><td>https://api.deepseek.com</td></tr><tr><td>MODEL VERSION</td>'
        '<td>DeepSeek-V4.1-Flash-1017</td><td>DeepSeek-V4-Pro-0813</td></tr><tr><td>THINKING MODE</td><td>x</td></tr></table>')
WEIGHTS = '<h1>deepseek-ai/DeepSeek-V4.1-Flash-1017</h1>'


def interfaces(balance):
    def get(url, headers):
        if 'deepseek.com/models' in url:
            return 200, json.dumps({'data': [{'id': 'deepseek-flash'}]}).encode()
        if 'deepseek.com/user/balance' in url:
            return 200, json.dumps({'is_available': True,
                                    'balance_infos': [{'currency': 'USD', 'total_balance': balance}]}).encode()
        if 'openai.com' in url:
            return 200, json.dumps({'id': 'gpt-6-luna'}).encode()
        if 'anthropic.com' in url:
            return 200, json.dumps({'id': 'claude-sonnet-5-5'}).encode()
        raise KeyError(url)

    def page_get(url, headers):
        return 200, (WEIGHTS if 'huggingface' in url else PAGE).encode()
    return get, page_get


def readback(root=None, rate='1.30', anthropic='216', openai='15', balance='54.00', asked=None):
    keys()
    get, page_get = interfaces(balance)

    def ask(question):
        if asked is not None:
            asked.append(question)
        if 'exchange rate' in question:
            return rate
        if 'workspace spend limit' in question:
            return anthropic
        if 'project spend limit' in question:
            return openai
        return 'yes'
    return preflight.readback(root or temp_root('p21b-preflight-'), load_config(), True, ask=ask, show=lambda *a: None,
                              get=get, page_get=page_get)


def test_each_provider_side_cap_must_equal_its_registered_value_at_the_first_pre_flight():
    """344-47 fixes the caps: Anthropic's workspace limit USD 216, or the largest whole dollar within GBP 200 at the
    rate read; OpenAI's project limit USD 15 with reload off; DeepSeek's prepaid balance USD 54. A lower value would
    change the journal's cap and admission's projection, or make the provider refuse calls before the journal's cap."""
    assert not readback(anthropic='200')['passed']
    full = readback()
    assert full['passed'] and full['first_preflight']
    assert full['caps_usd'] == {'gpt-6-luna': 15.0, 'claude-sonnet-5-5': 216.0, 'deepseek-flash': 54.0}
    assert not readback(rate='1.296', anthropic='215')['passed'] and readback(rate='1.296')['passed']
    low_rate = readback(rate='1.25', anthropic='208')
    assert low_rate['passed'] and low_rate['caps_usd']['claude-sonnet-5-5'] == 208.0
    assert not readback(rate='1.25', anthropic='216')['passed']
    assert not readback(openai='10')['passed'] and not readback(openai='20')['passed']
    assert not readback(balance='40.00')['passed'] and not readback(balance='53.99')['passed']
    assert not readback(balance='60.00')['passed'] and readback(balance='54.004')['passed']


def test_a_later_pre_flight_reads_the_caps_fixed_in_the_run_start_record():
    """Once the run-start record holds the caps in force, a later pre-flight finds Anthropic's workspace limit still at
    the cap in force there (no rate is read again: the dollars bind), OpenAI's at USD 15, and DeepSeek's balance
    positive and no more than its cap, falling as the run spends and never topped up again."""
    root = temp_root('p21b-preflight-')
    save(root / 'run_start.json', {'caps_usd': {'gpt-6-luna': 15.0, 'claude-sonnet-5-5': 208.0, 'deepseek-flash': 54.0}})
    asked = []
    later = readback(root, anthropic='208', balance='31.20', asked=asked)
    assert not any('exchange rate' in q for q in asked)
    assert later['passed'] and not later['first_preflight'] and later['caps_usd']['claude-sonnet-5-5'] == 208.0
    for changes in ({'anthropic': '216'}, {'openai': '10'}, {'balance': '54.01'}, {'balance': '0.00'}):
        root = temp_root('p21b-preflight-')
        save(root / 'run_start.json', {'caps_usd': {'gpt-6-luna': 15.0, 'claude-sonnet-5-5': 208.0,
                                                    'deepseek-flash': 54.0}})
        assert not readback(root, **dict({'anthropic': '208', 'balance': '31.20'}, **changes))['passed'], changes
