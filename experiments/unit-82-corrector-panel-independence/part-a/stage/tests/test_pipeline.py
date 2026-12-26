"""The run's path from the bank to the words, with mocked providers: sets drawn from a synthetic bank, both panels'
blocks collected through the batch collectors, the decisions handed to the analysis, the mark and the words printed.
Every reply is synthetic; no provider is called."""
import hashlib
import re
import tempfile
import unittest
from pathlib import Path

import support
from test_analysis import synthetic_attributes
from test_batches import FakeAPI, succeeded
from test_stages import small_sets
from u82 import bank, batches, blocks, config, journal, parse, report


def openai_line(cid, text):
    body = {'id': 'resp', 'model': 'gpt-6-luna-x', 'status': 'completed', 'service_tier': 'batch',
            'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': text}]}],
            'usage': {'input_tokens': 1000, 'output_tokens': 430}}
    return {'custom_id': cid, 'response': {'status_code': 200, 'body': body}, 'error': None}


class OpenAIFake(FakeAPI):
    def results(self, batch_id):
        lines = []
        for cid, body in self.batches[batch_id]:
            self.calls[cid] = self.calls.get(cid, 0) + 1
            lines.append(self.rule(cid, body, self.calls[cid]))
        return b'', [parse.openai_result(l) for l in lines]


def decide(cid, body, item_of):
    """A synthetic reviewer: it catches a planted entry four times in five, keyed by the request's hash."""
    item = item_of(body)
    h = int(hashlib.sha256(cid.encode()).hexdigest()[:6], 16) % 10
    if item['kind'] == 'sound':
        return 'REJECT: ' + item['required'] if h == 0 else 'ACCEPT'
    return 'REJECT: ' + item['required'] if h < 8 else 'ACCEPT'


class PipelineTests(unittest.TestCase):
    def test_bank_to_words(self):
        b, sets = small_sets()
        seed = bytes.fromhex(b['seed_hex'])
        items = {i['item_id']: i for _, i in bank.all_items(b)}
        by_code = {i['code']: i for i in items.values()}          # codes are unique across the bank

        def item_of(body):
            user = body['messages'][0]['content'] if 'messages' in body else body['input'][0]['content']
            return by_code[re.search(r'Case ([A-Z0-9]{4})\. Form', user).group(1)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            j = journal.Journal(root)
            try:
                decisions = {}
                for engine, api in (('H', FakeAPI(lambda cid, body, n: succeeded(cid, decide(cid, body, item_of)))),
                                    ('L', OpenAIFake(lambda cid, body, n: openai_line(cid, decide(cid, body, item_of))))):
                    c = batches.Collector(root, engine, api, j, items, sleep=lambda s: None)
                    if engine == 'L':
                        c.set_recorded_model('gpt-6-luna-x')
                    c.register(blocks.engine_plan(sets, engine, seed))
                    for block in config.BLOCKS + (config.CLOSING_BLOCK,):
                        c.run_block(block)
                    self.assertTrue(c.finish())
                    decisions.update(c.decisions())
            finally:
                j.close()
        run = {'analysis_date': '2026-11-20', 'seed_hex': b['seed_hex'], 'items': items, 'sets': sets,
               'engines': {'H': {'admitted': True, 'complete': True}, 'L': {'admitted': True, 'complete': True}},
               'calibrator': {'admitted': True, 'calibration_complete': True}, 'gate_problems': [],
               'decisions': decisions, 'attributes': synthetic_attributes('indeterminate')}
        record = report.analyse(run, oc_runs=1, bootstrap_resamples=200, emit=lambda s: None)
        self.assertIn(record['mark']['mark'], (config.SUPPORTED, config.REFUTED, config.INCONCLUSIVE, config.NOT_EVALUABLE))
        self.assertTrue(all(record['validity'][k]['missing_F'] == 0 for k in config.CORRECTORS))
        self.assertGreater(record['readings']['rates']['H-R1']['catch_F'], 0.6)
        self.assertIn(record['words'][1], ('Domain: counted. Every decision was recorded as a catch or a miss by frozen code '
                                           'against a label fixed in a sealed bank before any corrector reviewed any item; '
                                           'the faults were planted departures from the stated rules of a written charter, '
                                           'of the checkable type; no term of the margin was judged by a person or by a model.',))


if __name__ == '__main__':
    unittest.main()
