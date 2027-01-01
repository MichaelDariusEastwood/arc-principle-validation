"""Tests for the fake Anthropic API (pass E) and the spending journal's reservation and settlement of its requests
(line 248). Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_mock_anthropic.py'."""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_journal as journal_mod     # noqa: E402
import u87_spend as spend             # noqa: E402
from u87_mock_anthropic import MODEL, FakeAnthropic, FakeAPIError, FakeTimeout   # noqa: E402

BODY = {'model': MODEL, 'max_tokens': 8000, 'system': 'design a recipe',
        'messages': [{'role': 'user', 'content': 'the development split results ...'}]}


class Fake(unittest.TestCase):
    def test_reply_shape_and_counts(self):
        api = FakeAnthropic(['{"recipe": {"passes": 2}}'])
        n = api.count_tokens(BODY)['input_tokens']
        r = api.messages_create(BODY)
        self.assertEqual(r['usage']['input_tokens'], n)
        self.assertEqual(r['content'][0]['type'], 'text')
        self.assertEqual(r['stop_reason'], 'end_turn')
        self.assertEqual(api.get_model(MODEL)['id'], MODEL)

    def test_max_tokens_cut(self):
        api = FakeAnthropic(['x' * 400])
        r = api.messages_create(dict(BODY, max_tokens=10))
        self.assertEqual((r['stop_reason'], r['usage']['output_tokens']), ('max_tokens', 10))

    def test_failure_modes(self):
        api = FakeAnthropic()
        for fault, status in (('rate_limit', 429), ('overloaded', 529), ('balance_short', 400), ('no_model', 404)):
            api.faults[fault] = 1
            with self.assertRaises(FakeAPIError) as cm:
                api.messages_create(BODY)
            self.assertEqual(cm.exception.status, status)
        self.assertEqual(api.faults.get('rate_limit'), 0)
        api.faults['timeout'] = 1
        with self.assertRaises(FakeTimeout):
            api.messages_create(BODY)
        api.messages_create(BODY)                                 # every fault spent: an ordinary reply

    def test_cut_stream(self):
        api = FakeAnthropic(['y' * 1000])
        api.faults['cut_stream'] = 1
        seen = []
        with self.assertRaises(ConnectionResetError):
            for ev in api.messages_stream(BODY):
                seen.append(ev['type'])
        self.assertNotIn('message_delta', seen)
        seen = [ev['type'] for ev in api.messages_stream(BODY)]
        self.assertEqual(seen[-2:], ['message_delta', 'message_stop'])


class WithTheJournal(unittest.TestCase):
    def test_reserve_send_settle(self):
        d = tempfile.mkdtemp(prefix='u87-api-')
        j = journal_mod.Journal(os.path.join(d, 'j.jsonl'), session='t')
        try:
            meter = spend.SpendMeter(j)
            meter.record_preflight('1.25', 'made up', {'A': '0.27', 'storage': '0.07'}, {'runpod': '50'},
                                   api_prices={'input': '4', 'output': '20'})
            api = FakeAnthropic(['{"recipe": {}}'])
            n = api.count_tokens(BODY)['input_tokens']
            rid = meter.reserve_request(n, BODY['max_tokens'])
            r = api.messages_create(BODY)
            rec = meter.settle_request(rid, r['usage']['input_tokens'], r['usage']['output_tokens'], r['id'])
            self.assertEqual(rec['amount_usd_micro'], n * 4 + r['usage']['output_tokens'] * 20)
            api.faults['cut_stream'] = 1
            rid = meter.reserve_request(n, BODY['max_tokens'])
            try:
                for _ in api.messages_stream(BODY):
                    pass
            except ConnectionResetError:
                rec = meter.settle_request(rid, n, None)          # no output count: charged its reservation
            self.assertEqual(rec['amount_usd_micro'], n * 4 + 8000 * 20)
            api.faults['balance_short'] = 1
            rid = meter.reserve_request(n, BODY['max_tokens'])
            with self.assertRaises(FakeAPIError):
                api.messages_create(BODY)
            rec = meter.release_request(rid, 'refused before it took effect')
            self.assertEqual((rec['sent'], rec['amount_usd_micro']), (False, 0))
        finally:
            j.close()


if __name__ == '__main__':
    unittest.main()
