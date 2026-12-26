"""The DeepSeek client (and the alternate's), to the interface of Unit 83's clients, with a mocked opener: no network
address is opened and no real key is read (the test sets a placeholder in its own process)."""
import datetime
import io
import json
import os
import tempfile
import unittest
import urllib.error

import support  # noqa: F401
from p21base.common import GateError
from p21base.providers import CapReached, EngineStopped, TransportHold
from u82 import cli, providers_sync as ps

PLACEHOLDER = 'placeholder-not-a-key'


class FakeResponse:
    def __init__(self, body, headers=None):
        self.body = json.dumps(body).encode()
        self.headers = headers or {}

    def read(self, n=-1):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Answers each request from a script of outcomes: a dict body, or an int HTTP status."""

    def __init__(self, script):
        self.script, self.sent = list(script), []

    def open(self, request, timeout=None):
        self.sent.append((request.full_url, json.loads(request.data), dict(request.header_items())))
        outcome = self.script.pop(0)
        if isinstance(outcome, int):
            raise urllib.error.HTTPError(request.full_url, outcome, 'x', {}, io.BytesIO(b'{"error":{"type":"x"}}'))
        return FakeResponse(outcome)


def reply(text='ACCEPT', finish='stop', model='deepseek-flash'):
    return {'id': 'cmpl-1', 'model': model, 'system_fingerprint': 'fp_1',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text, 'reasoning_content': 'x'},
                         'finish_reason': finish}],
            'usage': {'prompt_tokens': 1000, 'completion_tokens': 430, 'completion_tokens_details': {'reasoning_tokens': 400}}}


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ['DEEPSEEK_API_KEY'] = PLACEHOLDER
        self.sleeps = []
        self.clock = lambda: datetime.datetime(2026, 11, 7, 12, 0, tzinfo=datetime.timezone.utc)   # a Saturday

    def tearDown(self):
        os.environ.pop('DEEPSEEK_API_KEY', None)
        self.tmp.cleanup()

    def client(self, script, clock=None):
        opener = FakeOpener(script)
        c = ps.Client(self.tmp.name, cli.sync_config(), live=True, sleep=self.sleeps.append, opener=opener,
                      clock=clock or self.clock)
        return c, opener

    def test_refuses_without_live(self):
        with self.assertRaises(GateError):
            ps.Client(self.tmp.name, cli.sync_config())

    def test_payload_fields(self):
        body = ps.payload(ps.DEEPSEEK, 'sys', 'user', ps.REGISTERED[ps.DEEPSEEK])
        self.assertEqual(set(body), {'model', 'max_tokens', 'reasoning_effort', 'thinking', 'messages'})
        ps.payload(ps.DEEPSEEK, 'sys', 'user', dict(ps.REGISTERED[ps.DEEPSEEK], max_tokens=16000))
        with self.assertRaises(GateError):
            ps.payload(ps.DEEPSEEK, 'sys', 'user', dict(ps.REGISTERED[ps.DEEPSEEK], max_tokens=4000))
        with self.assertRaises(GateError):
            ps.payload(ps.DEEPSEEK, 'sys', 'user', dict(ps.REGISTERED[ps.DEEPSEEK], temperature=0))
        g = ps.payload(ps.GOOGLE, 'sys', 'user', ps.REGISTERED[ps.GOOGLE])
        self.assertEqual(g['generationConfig'], {'maxOutputTokens': 8000, 'thinkingConfig': {'thinkingLevel': 'LOW'}})

    def test_peak_hours(self):
        utc = datetime.timezone.utc
        self.assertTrue(ps.in_peak(datetime.datetime(2026, 11, 2, 1, 0, tzinfo=utc)))      # Monday 01:00
        self.assertTrue(ps.in_peak(datetime.datetime(2026, 11, 2, 9, 59, tzinfo=utc)))
        self.assertFalse(ps.in_peak(datetime.datetime(2026, 11, 2, 4, 0, tzinfo=utc)))
        self.assertFalse(ps.in_peak(datetime.datetime(2026, 11, 2, 10, 0, tzinfo=utc)))
        self.assertFalse(ps.in_peak(datetime.datetime(2026, 11, 7, 2, 0, tzinfo=utc)))     # Saturday
        self.assertEqual(ps.next_off_peak(datetime.datetime(2026, 11, 2, 6, 30, tzinfo=utc)),
                         datetime.datetime(2026, 11, 2, 10, 0, tzinfo=utc))

    def test_call_ok_and_journal(self):
        c, opener = self.client([reply('REJECT: X')])
        try:
            r = c.call('c1/item/R1/ask1', 'C', 'c1', 'system', 'user')
            self.assertEqual((r['status'], r['text'], r['system_fingerprint']), ('ok', 'REJECT: X', 'fp_1'))
            self.assertAlmostEqual(r['journal_charge_usd'], (1000 * 0.15 + 430 * 0.60) / 1e6, places=12)
            url, body, headers = opener.sent[0]
            self.assertEqual(url, 'https://api.deepseek.com/chat/completions')
            self.assertEqual(body['reasoning_effort'], 'low')
            self.assertEqual(headers.get('Authorization'), 'Bearer ' + PLACEHOLDER)
            again = c.call('c1/item/R1/ask1', 'C', 'c1', 'system', 'user')     # read back, never sent twice
            self.assertEqual(again['request_id'], r['request_id'])
            self.assertEqual(len(opener.sent), 1)
        finally:
            c.close()

    def test_transport_retry_schedule(self):
        c, opener = self.client([503, 429, reply()])
        try:
            r = c.call('slot-a', 'C', 'c1', 'system', 'user')
            self.assertEqual(r['status'], 'ok')
            self.assertEqual(self.sleeps, [30.0, 120.0])
        finally:
            c.close()

    def test_transport_hold_after_the_schedule(self):
        c, _ = self.client([500, 500, 500, 500])
        try:
            with self.assertRaises(TransportHold):
                c.call('slot-b', 'C', 'c1', 'system', 'user')
            self.assertEqual(self.sleeps, [30.0, 120.0, 600.0])
        finally:
            c.close()

    def test_peak_wait(self):
        monday = lambda: datetime.datetime(2026, 11, 2, 2, 30, tzinfo=datetime.timezone.utc)
        c, _ = self.client([reply()], clock=monday)
        try:
            c.call('slot-c', 'C', 'c1', 'system', 'user')
            self.assertEqual(self.sleeps, [90 * 60.0])
        finally:
            c.close()

    def test_truncated_is_returned_unusable(self):
        c, _ = self.client([reply('ACCE', finish='length')])
        try:
            r = c.call('slot-d', 'C', 'c1', 'system', 'user')
            self.assertEqual(r['status'], 'truncated')
            self.assertEqual(cli._record_from(r)['status'], 'truncated')
        finally:
            c.close()

    def test_cap(self):
        config = cli.sync_config()
        for spec in config['engines'].values():       # every engine of the calibrator's budget key
            spec['cap_usd'] = 0.001
        opener = FakeOpener([reply()])
        c = ps.Client(self.tmp.name, config, live=True, sleep=self.sleeps.append, opener=opener, clock=self.clock)
        try:
            with self.assertRaises(CapReached):
                c.call('slot-e', 'C', 'c1', 'system ' * 4000, 'user')
            self.assertEqual(opener.sent, [])
        finally:
            c.close()

    def test_price_stop(self):
        with open(os.path.join(self.tmp.name, 'stop_at.json'), 'w') as f:
            json.dump({'date': '2026-11-07'}, f)
        c, _ = self.client([reply()])
        try:
            with self.assertRaises(EngineStopped):
                c.call('slot-f', 'C', 'c1', 'system', 'user')
        finally:
            c.close()

    def test_ask_sync_reasks(self):
        items = support.small_bank()['files']['public-c1-tier2'][:2]
        # Pass 1: item 0 under R1 is cut at the cap, the other three are usable; pass 2 asks item 0 under R1 again.
        script = [reply('ACCE', finish='length'), reply('ACCEPT'), reply('REJECT: X'), reply('ACCEPT'), reply('ACCEPT')]
        c, opener = self.client(script)
        events = []
        try:
            got = cli.ask_sync(c, 'C', 'c1', items, ['R1', 'R2'], events.append, workers=1)
        finally:
            c.close()
        self.assertEqual(len(opener.sent), 5)
        first = got[(items[0]['item_id'], 'R1')]
        self.assertEqual([a['ask'] for a in first['attempts']], [1, 2])
        self.assertEqual(first['decision'], 'ACCEPT')
        self.assertEqual(got[(items[1]['item_id'], 'R1')]['decision'], 'REJECT')
        self.assertEqual([e['kind'] for e in events], ['reask'])
        for _, body, _ in opener.sent:
            self.assertIn('Draft entry: ', body['messages'][1]['content'])
            self.assertEqual(body['messages'][0]['content'], cli.prompts.SYSTEM)

    def test_key_absent(self):
        os.environ.pop('DEEPSEEK_API_KEY', None)
        c, opener = self.client([reply()])
        try:
            with self.assertRaises(GateError):
                c.call('slot-g', 'C', 'c1', 'system', 'user')
            self.assertEqual(opener.sent, [])
        finally:
            c.close()


if __name__ == '__main__':
    unittest.main()
