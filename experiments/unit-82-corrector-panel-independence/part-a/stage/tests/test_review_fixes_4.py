"""The remaining fix of the third delta read of 1 November 2026 (its section 6, F6): a hold is released only by a
recovery entry written after it (text 344-81). Every input is synthetic: the transports and the provider replies are
answered from memory, the network is refused (support.py), and no key is read. No provider is called."""
import json
import unittest

import support  # noqa: F401
from p21base.providers import ProviderHeld
from test_batches import FakeAPI, succeeded
from test_review_fixes_3 import CollectorCase
from u82 import admission, batches, cli, journal, parse

FIRST, SECOND = 'first cause: the key was replaced', 'second cause: the replaced key could not read the batch'


def recovery_line(row, cause):
    return json.dumps({'utc': '2026-11-01T12:00:00+00:00', 'request_id': row, 'cause': cause, 'action': 'reissue',
                       'reconciled_charge_usd': 0.0, 'written_without_reading_any_score': True}) + '\n'


class RefusesTwice(FakeAPI):
    """Accepts every batch and answers it by the test's rule, but refuses the first two reads of the first batch's
    status (HTTP 401): a refused read that recurs after its first release. Counts every status read."""

    def __init__(self, rule):
        super().__init__(rule)
        self.status_reads = 0

    def status(self, batch_id):
        self.status_reads += 1
        if batch_id == 'msgbatch_1' and self.status_reads <= 2:
            batches._check(401, b'{"error":{"type":"authentication_error"}}', 'read a Message Batch')
        return super().status(batch_id)


class LaterEntryTests(CollectorCase):
    def append(self, row, cause):
        with (self.root / 'private' / 'recovery_log.jsonl').open('a') as f:
            f.write(recovery_line(row, cause))

    def releases(self):
        return [(e['cause'], e.get('line')) for e in self.record.read() if e['kind'] == 'release']

    def count_holds(self, c):
        """The report's count of holds (cli.accounting), which takes the study lock itself."""
        self.journal.close()
        try:
            return cli.accounting(self.root, {'H': c})['engines']['H']['holds']
        finally:
            self.journal = journal.Journal(self.root)

    def held_twice(self, api, run, before_second=lambda: None):
        """The first refused read holds; an entry releases it; the refusal recurs and holds again; the first entry
        does not release the second hold, and nothing is read while it stands. Returns the journal row."""
        with self.assertRaises(ProviderHeld):
            run()
        row = self.collector(api, register=False).state['holds'][0]['row']
        self.append(row, FIRST)
        with self.assertRaises(ProviderHeld):
            run()
        holds = self.collector(api, register=False).state['holds']
        self.assertEqual([h['row'] for h in holds], [row, row])
        self.assertEqual(api.status_reads, 2)
        with self.assertRaises(ProviderHeld):                            # an entry written before the hold
            run()
        self.assertEqual(api.status_reads, 2)                            # no status read while it holds
        self.assertEqual(self.releases(), [(FIRST, 1)])                  # and no second release
        before_second()
        self.append(row, SECOND)
        return row

    def test_in_a_run_block(self):
        api = RefusesTwice(lambda cid, b, n: succeeded(cid, 'ACCEPT'))
        self.collector(api)                                              # registers the run's requests
        self.held_twice(api, lambda: self.collector(api).run_block(1),   # the report counts the second hold unreleased
                        lambda: self.assertEqual(self.count_holds(self.collector(api)), {'recorded': 2, 'released': 1}))
        resumed = self.collector(api)
        self.assertEqual(resumed.run_block(1)['block'], 1)
        self.assertEqual(self.releases(), [(FIRST, 1), (SECOND, 2)])    # each release cites its own later entry
        self.assertEqual(len(api.batches), 1)                            # nothing is sent again
        self.assertEqual(set(api.calls.values()), {1})                   # the batch is read once
        for key in self.block1(resumed):
            self.assertEqual([a['class'] for a in resumed.state['requests'][key]['attempts']], [parse.REPLY])
        self.assertEqual(self.count_holds(resumed), {'recorded': 2, 'released': 2})

    def test_at_admission(self):
        tier_items = self.bank['files']['public-admission-tier2']
        api = RefusesTwice(lambda cid, b, n: succeeded(cid, 'ACCEPT'))
        self.held_twice(api, lambda: self.collector(api, register=False).admit(tier_items))
        records = self.collector(api, register=False).admit(tier_items)
        self.assertTrue(admission.evaluate('H', records)['admitted'])
        self.assertEqual(self.releases(), [(FIRST, 1), (SECOND, 2)])
        self.assertEqual(len(api.batches), 1)
        self.assertEqual(set(api.calls.values()), {1})

    def test_holds_recorded_together_on_one_row_are_released_by_one_later_entry(self):
        rejecting = {'on': True}

        def rule(cid, b, n):
            if rejecting['on'] and int(cid[:2], 16) % 4 == 0:
                return {'custom_id': cid, 'result': {'type': 'errored', 'error': {
                    'type': 'error', 'error': {'type': 'invalid_request_error'}}}}
            return succeeded(cid, 'ACCEPT')
        api = FakeAPI(rule)
        with self.assertRaises(ProviderHeld):                            # the block's rejected lines hold at its end
            self.collector(api).run_block(1)
        holds = self.collector(api).state['holds']
        self.assertGreater(len(holds), 1)
        self.assertEqual(len({h['row'] for h in holds}), 1)
        self.append(holds[0]['row'], 'the rejected lines: a malformed field, repaired')
        rejecting['on'] = False
        self.assertEqual(self.collector(api).run_block(2)['block'], 2)
        self.assertEqual(len(self.releases()), len(holds))


if __name__ == '__main__':
    unittest.main()
