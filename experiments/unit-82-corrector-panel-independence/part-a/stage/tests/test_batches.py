"""The batch collectors with mocked providers: blocks, re-asks in the next block, expiry carry-over with the identifier
unchanged, provider faults retried inside a block, the closing block, the pipeline's gate, a changed model field, the
journal's reservation, and both providers' batch interfaces at the transport level. No network address is opened."""
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

import support
from test_stages import small_sets
from u82 import batches, blocks, config, journal, parse, requests as rq


def anthropic_message(text, stop='end_turn', model='claude-haiku-5-5'):
    return {'id': 'msg', 'type': 'message', 'model': model, 'stop_reason': stop,
            'content': [{'type': 'text', 'text': text}],
            'usage': {'input_tokens': 1300, 'output_tokens': 430, 'cache_creation_input_tokens': 0,
                      'cache_read_input_tokens': 0}}


class FakeAPI:
    """A Message Batch provider whose outcome for each identifier follows a rule of the test."""

    def __init__(self, rule):
        self.rule, self.batches, self.calls = rule, {}, {}

    def submit(self, entries):
        batch_id = 'msgbatch_%d' % (len(self.batches) + 1)
        self.batches[batch_id] = entries
        return batch_id

    def status(self, batch_id):
        return {'ended': True, 'raw': {}}

    def results(self, batch_id):
        lines = []
        for cid, body in self.batches[batch_id]:
            n = self.calls[cid] = self.calls.get(cid, 0) + 1
            outcome = self.rule(cid, body, n)
            if outcome is None:
                continue
            if isinstance(outcome, list):
                lines += outcome
            else:
                lines.append(outcome)
        raw = b''.join(json.dumps(l).encode() + b'\n' for l in lines)
        return raw, [parse.anthropic_result(l) for l in lines]


def succeeded(cid, text, **kw):
    return {'custom_id': cid, 'result': {'type': 'succeeded', 'message': anthropic_message(text, **kw)}}


def bucket(cid):
    return int(hashlib.sha256(cid.split('-')[0].encode()).hexdigest()[:4], 16) % 20


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bank, self.sets = small_sets()
        self.seed = bytes.fromhex(self.bank['seed_hex'])
        self.items = {i['item_id']: i for _, i in __import__('u82.bank', fromlist=['bank']).all_items(self.bank)}
        self.journal = journal.Journal(self.root)
        self.sleeps = []

    def tearDown(self):
        self.journal.close()
        self.tmp.cleanup()

    def collector(self, rule):
        api = FakeAPI(rule)
        c = batches.Collector(self.root, 'H', api, self.journal, self.items, sleep=self.sleeps.append)
        c.register(blocks.engine_plan(self.sets, 'H', self.seed))
        return c, api

    def run_all(self, c):
        for block in config.BLOCKS + (config.CLOSING_BLOCK,):
            c.run_block(block)
        return c.finish()

    def test_full_collection(self):
        def rule(cid, body, n):
            b, attempt = bucket(cid), int(cid.rsplit('-', 1)[1])
            if b == 0:                                   # three unusable replies: missing
                return succeeded(cid, 'thinking', stop='max_tokens')
            if b == 1 and attempt == 1:                  # one unusable reply, then usable
                return succeeded(cid, 'no decision here')
            if b == 2 and n == 1:                        # expired once, then answered
                return {'custom_id': cid, 'result': {'type': 'expired'}}
            if b == 3 and n == 1:                        # a provider fault, retried in the block
                return {'custom_id': cid, 'result': {'type': 'errored', 'error': {'type': 'error', 'error': {'type': 'overloaded_error'}}}}
            return succeeded(cid, 'REJECT: X' if b % 2 else 'ACCEPT')
        c, api = self.collector(rule)
        self.assertTrue(self.run_all(c))
        states = [r['state'] for r in c.state['requests'].values()]
        self.assertEqual(set(states), {'usable', 'missing'})
        for key, r in c.state['requests'].items():
            ids = [a['custom_id'] for a in r['attempts']]
            for cid in ids:
                self.assertTrue(rq.answers_body(cid, c.body_for(r['reviewer'], r['item_id'])))
            b = bucket(ids[0])
            if b == 0:
                # Three unusable attempts; a request first sent in block 4 has only the closing block left for its
                # re-ask, so it fails after the closing block with two (ADDENDUM-A.md, reading R-B1).
                self.assertEqual(r['state'], 'missing')
                expected = ['1', '2'] if r['planned_block'] == 4 else ['1', '2', '3']
                self.assertEqual([i.rsplit('-', 1)[1] for i in ids], expected)
            if b == 1:
                self.assertEqual((r['state'], r['attempt']), ('usable', 2))
            if b == 2:
                self.assertEqual(len(set(ids)), 1)                    # carried with its identifier unchanged
                self.assertEqual(r['state'], 'usable')
            if b == 3:
                self.assertEqual(r['state'], 'usable')
        self.assertIn(30, self.sleeps)
        self.assertFalse(c.state['gate_problems'])
        decided = c.decisions()
        self.assertEqual(set(decided), {'H-R1', 'H-R2', 'H-R3'})
        self.assertTrue(all(tag in ('F', 'R', 'D1', 'D2', 'D3', 'D4') for d in decided.values() for tag in d))
        rows = [r for r in c.state['rounds'].values()]
        self.assertTrue(all(r['state'] == 'settled' for r in rows))

    def test_replicates_never_share_their_first_block(self):
        c, _ = self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT'))
        first = {(r['reviewer'], r['item_id']): r['planned_block'] for r in c.state['requests'].values() if r['tag'] == 'F'}
        for r in c.state['requests'].values():
            if r['tag'] == 'R':
                self.assertNotEqual(r['planned_block'], first[(r['reviewer'], r['item_id'])])

    def test_gate_answered_twice_and_unmatched(self):
        def rule(cid, body, n):
            out = [succeeded(cid, 'ACCEPT')]
            if bucket(cid) == 5:
                out.append(succeeded(cid, 'REJECT: Y'))
            if bucket(cid) == 6:
                out.append(succeeded('0' * 48 + '-F-1', 'ACCEPT'))
            return out
        c, _ = self.collector(rule)
        c.run_block(1)
        problems = {p['problem'] for p in c.state['gate_problems']}
        self.assertIn('an identifier answered twice', problems)
        self.assertIn('an identifier matches no request sent', problems)

    def test_model_change_ends_the_collection(self):
        c, _ = self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT', model='claude-haiku-5-5-other'))
        c.run_block(1)
        self.assertIn('model', c.state['stopped']['reason'])
        self.assertEqual(c.run_block(2)['skipped'][:20], 'collection ended: a ')
        self.assertFalse(c.finish())

    def test_cap_ends_the_collection(self):
        c, _ = self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT'))
        self.journal.ledger.caps['anthropic-panel-H'] = 0.01
        summary = c.run_block(1)
        self.assertIn('the cap', summary['skipped'])
        self.assertFalse(c.complete())

    def test_block_order(self):
        c, _ = self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT'))
        with self.assertRaises(Exception):
            c.run_block(2)
        with self.assertRaises(Exception):
            c.finish()

    def test_admission_rounds(self):
        from u82 import admission
        tier_items = self.bank['files']['public-admission-tier2']
        fmt_ids = {i['item_id'] for i in tier_items if i['role'] == 'format'}
        full_ids = sorted(i['item_id'] for i in tier_items if i['role'] == 'full')
        api = None

        def rule(cid, body, n):
            attempt = int(cid.rsplit('-', 1)[1])
            text = json.dumps(body)
            if 'Read the charter, the case' in text and attempt == 1 and any(
                    t in api.key_of[cid] for t in fmt_ids):
                return succeeded(cid, 'thinking aloud', stop='max_tokens')
            if api.key_of[cid].endswith(full_ids[0]) and attempt < 3:
                return succeeded(cid, 'no decision')
            return succeeded(cid, 'ACCEPT')
        api = FakeAPI(rule)
        c = batches.Collector(self.root, 'H', api, self.journal, self.items, sleep=self.sleeps.append)
        original_round = c._round

        def tracking_round(name, keys):
            api.key_of = getattr(api, 'key_of', {})
            for k in keys:
                r = c.state['requests'][k]
                api.key_of[rq.custom_id(c.body_for(r['reviewer'], r['item_id']), r['tag'], r['attempt'])] = k
            return original_round(name, keys)
        c._round = tracking_round
        records = c.admit(tier_items)
        result = admission.evaluate('H', records)
        self.assertTrue(result['admitted'], result['reasons'])
        self.assertEqual(result['procedures']['R1']['format_first_send'], 0)
        self.assertEqual(result['procedures']['R1']['format_second_send'], 3)
        self.assertEqual(len(records), 3 * 53 + 3)
        plan = blocks.engine_plan(self.sets, 'H', self.seed)
        c.register(plan)
        run = [k for k in c.state['requests'] if not k.startswith('admission|')]
        self.assertEqual(len(run), sum(len(v) for v in plan.values()))
        self.assertFalse(any(k.startswith('admission|') for k in c.decisions()))

    def test_split_limits(self):
        body = rq.body('L', 's', 'u')
        entries = [(rq.custom_id(rq.body('L', 's', 'u%d' % i), 'F', 1), body) for i in range(10)]
        saved = config.OPENAI_BATCH_MAX_REQUESTS
        config.OPENAI_BATCH_MAX_REQUESTS = 4
        try:
            self.assertEqual([len(b) for b in batches.split('L', entries)], [4, 4, 2])
        finally:
            config.OPENAI_BATCH_MAX_REQUESTS = saved


class TransportTests(unittest.TestCase):
    def test_anthropic_round_trip(self):
        store = {}

        def transport(method, url, headers, data=None):
            self.assertEqual(headers['x-api-key'], 'placeholder')
            if method == 'POST':
                store['entries'] = json.loads(data)['requests']
                return 200, {}, json.dumps({'id': 'msgbatch_9'}).encode()
            if url.endswith('/results'):
                lines = [json.dumps(succeeded(e['custom_id'], 'ACCEPT')) for e in store['entries']]
                return 200, {}, ('\n'.join(lines) + '\n').encode()
            return 200, {}, json.dumps({'processing_status': 'ended', 'results_url': batches.ANTHROPIC_BATCHES
                                        + '/msgbatch_9/results'}).encode()
        api = batches.AnthropicBatches(transport, 'placeholder')
        body = rq.body('H', 's', 'u')
        cid = rq.custom_id(body, 'F', 1)
        self.assertEqual(api.submit([(cid, body)]), 'msgbatch_9')
        self.assertEqual(store['entries'][0]['params'], body)
        raw, results = api.results('msgbatch_9')
        self.assertEqual((results[0]['custom_id'], results[0]['class']), (cid, parse.REPLY))

    def test_openai_round_trip(self):
        store = {}

        def transport(method, url, headers, data=None):
            self.assertEqual(headers['Authorization'], 'Bearer placeholder')
            if url.endswith('/files') and method == 'POST':
                match = re.search(rb'Content-Type: application/jsonl\r\n\r\n(.*)\r\n--', data, re.S)
                store['lines'] = [json.loads(l) for l in match.group(1).splitlines() if l.strip()]
                return 200, {}, b'{"id": "file-in"}'
            if url.endswith('/batches') and method == 'POST':
                req = json.loads(data)
                self.assertEqual((req['endpoint'], req['completion_window']), ('/v1/responses', '24h'))
                return 200, {}, b'{"id": "batch_1"}'
            if url.endswith('/batches/batch_1'):
                return 200, {}, b'{"status": "completed", "output_file_id": "file-out", "error_file_id": "file-err"}'
            if url.endswith('/files/file-out/content'):
                first = store['lines'][0]
                body = {'model': 'gpt-6-luna', 'status': 'completed', 'service_tier': 'batch',
                        'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'ACCEPT'}]}],
                        'usage': {'input_tokens': 1000, 'output_tokens': 430}}
                return 200, {}, json.dumps({'custom_id': first['custom_id'], 'response': {'status_code': 200, 'body': body},
                                            'error': None}).encode() + b'\n'
            if url.endswith('/files/file-err/content'):
                second = store['lines'][1]
                return 200, {}, json.dumps({'custom_id': second['custom_id'], 'response': None,
                                            'error': {'code': 'batch_expired'}}).encode() + b'\n'
            raise AssertionError(url)
        api = batches.OpenAIBatches(transport, 'placeholder')
        entries = [(rq.custom_id(rq.body('L', 's', 'u%d' % i), 'F', 1), rq.body('L', 's', 'u%d' % i)) for i in range(2)]
        self.assertEqual(api.submit(entries), 'batch_1')
        self.assertEqual(store['lines'][0]['url'], '/v1/responses')
        self.assertEqual(store['lines'][0]['body'], entries[0][1])
        _, results = api.results('batch_1')
        self.assertEqual([r['class'] for r in results], [parse.REPLY, parse.EXPIRED])

    def test_refusal_at_submission_is_a_hold(self):
        api = batches.AnthropicBatches(lambda *a: (401, {}, b'{"error":{}}'), 'placeholder')
        with self.assertRaises(batches.SubmitRefused):
            api.submit([])
        api = batches.AnthropicBatches(lambda *a: (529, {}, b'{}'), 'placeholder')
        with self.assertRaises(batches.SubmitFault):
            api.submit([])


if __name__ == '__main__':
    unittest.main()
