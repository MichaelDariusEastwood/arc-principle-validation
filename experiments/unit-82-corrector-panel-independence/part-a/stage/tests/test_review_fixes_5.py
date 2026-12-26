"""The two observations of the fourth delta read of 1 November 2026 (its section 4), made before deposit: (i) the
collection is closed only once every hold is released (text 344-81); and (h) a batch the provider accepted and the
collector never recorded (ADDENDUM-A.md, reading R-B8). Every input is synthetic: the transports and the provider
replies are answered from memory, the network is refused (support.py), and no key is read. No provider is called."""
import contextlib
import io
import json
import unittest
from unittest import mock

import support  # noqa: F401
from p21base.providers import ProviderHeld
from test_batches import FakeAPI, succeeded
from test_review_fixes import errored, no_gate, ns
from test_review_fixes_3 import CollectorCase, Stopped
from u82 import batches, cli, config, journal, parse

CAUSE = 'the closing block\'s rejected lines: a malformed field, repaired'


def recovery_line(row, cause):
    return json.dumps({'utc': '2026-11-01T12:00:00+00:00', 'request_id': row, 'cause': cause, 'action': 'reissue',
                       'reconciled_charge_usd': 0.0, 'written_without_reading_any_score': True}) + '\n'


def attempt_of(cid):
    return int(cid.rsplit('-', 1)[1])


# ---------------------------------------------------------------------------------------------------------------
# (i): a hold recorded in the closing block holds the run; the collection is closed only after its release.
# ---------------------------------------------------------------------------------------------------------------

class FinishWaitsForTheReleaseTests(CollectorCase):
    def held_in_the_closing_block(self):
        """Blocks 1 to 3 answered; in block 4 about a quarter of the replies unusable, so asked again in the closing
        block, where the provider rejects them as malformed: their holds are recorded after the closing block is
        marked done (batches.py, run_block's last check). Returns the API and the held requests."""
        mode = {'unusable': False, 'rejected': False}

        def rule(cid, body, n):
            marked = int(cid[:2], 16) % 4 == 0
            if marked and mode['unusable'] and attempt_of(cid) == 1:
                return succeeded(cid, 'no decision here')
            if marked and mode['rejected'] and attempt_of(cid) == 2:
                return errored(cid, 'invalid_request_error')
            return succeeded(cid, 'ACCEPT')
        api = FakeAPI(rule)
        c = self.collector(api)
        for block in config.BLOCKS[:3]:
            c.run_block(block)
        mode['unusable'] = True
        c.run_block(config.BLOCKS[3])
        mode['rejected'] = True
        with self.assertRaises(ProviderHeld):
            c.run_block(config.CLOSING_BLOCK)
        c = self.collector(api, register=False)
        self.assertIn(config.CLOSING_BLOCK, c.state['blocks_done'])
        held = sorted(k for k, r in c.state['requests'].items() if r['state'] == 'carry')
        self.assertTrue(held)
        self.assertEqual(len(c.state['holds']), len(held))
        self.assertEqual(len({h['row'] for h in c.state['holds']}), 1)    # recorded together, on the round's row
        return api, held

    def append(self, row):
        with (self.root / 'private' / 'recovery_log.jsonl').open('a') as f:
            f.write(recovery_line(row, CAUSE))

    def unanswered(self):
        return sorted(e['request'] for e in self.record.read()
                      if e['kind'] == 'missing' and e['why'] == 'unanswered after the closing block')

    def releases(self):
        return [e for e in self.record.read() if e['kind'] == 'release']

    def test_finish_waits_for_the_release(self):
        api, held = self.held_in_the_closing_block()
        with self.assertRaises(ProviderHeld):                            # the hold holds the run (344-81)
            self.collector(api, register=False).finish()
        c = self.collector(api, register=False)
        self.assertEqual({c.state['requests'][k]['state'] for k in held}, {'carry'})   # nothing closed
        self.assertFalse(c.complete())
        self.assertEqual(self.unanswered(), [])
        self.assertEqual(self.releases(), [])
        self.append(c.state['holds'][0]['row'])                          # an entry written after the hold
        self.assertTrue(self.collector(api, register=False).finish())
        c = self.collector(api, register=False)
        self.assertEqual({(e['cause'], e['line'], e['block']) for e in self.releases()},
                         {(CAUSE, 1, 'after the closing block')})
        self.assertEqual(len(self.releases()), len(c.state['holds']))    # each hold's release written once
        self.assertEqual({c.state['requests'][k]['state'] for k in held}, {'missing'})  # missing, never scored
        self.assertEqual(self.unanswered(), held)
        self.assertTrue(c.complete())

    def test_the_finish_command_reads_the_recovery_log_and_writes_the_deviation_record(self):
        api, held = self.held_in_the_closing_block()
        row = self.collector(api, register=False).state['holds'][0]['row']
        args = ns(workspace=str(self.root), engine='H')
        out = io.StringIO()
        self.journal.close()                                             # the command takes the study lock itself
        try:
            with mock.patch.object(cli.gate, 'require', no_gate), \
                    mock.patch.object(cli, '_bank', lambda ws: {'items': self.items}):
                with self.assertRaises(ProviderHeld):
                    cli.cmd_finish(args)
                self.assertEqual(self.unanswered(), [])
                self.append(row)
                with contextlib.redirect_stdout(out):
                    cli.cmd_finish(args)
        finally:
            self.journal = journal.Journal(self.root)
        self.assertEqual(out.getvalue().strip(), 'Collection of H complete: True')
        self.assertEqual({(e['cause'], e['block']) for e in self.releases()}, {(CAUSE, 'after the closing block')})
        self.assertEqual(self.unanswered(), held)                        # its events reach the deviation record


# ---------------------------------------------------------------------------------------------------------------
# (h), reading R-B8: a batch the provider accepted and the collector never recorded is never read.
# ---------------------------------------------------------------------------------------------------------------

def timed_out(*args):
    raise TimeoutError('the reply to the submission never arrived')


class CreatesThenTimesOut(FakeAPI):
    """The provider creates the first batch, and the reply to its submission times out: the collector meets a
    provider fault (a time-out, 344-47) for a batch the provider holds."""

    def submit(self, entries):
        batch_id = super().submit(entries)
        if len(self.batches) == 1:
            batches._transport_call(timed_out, 'POST', batches.ANTHROPIC_BATCHES, {})
        return batch_id


class CreatesThenStops(FakeAPI):
    """The provider accepts the first batch, and the process stops before the collector saves it."""

    def submit(self, entries):
        batch_id = super().submit(entries)
        if len(self.batches) == 1:
            raise Stopped()
        return batch_id


class UnrecordedBatchTests(CollectorCase):
    def ids(self, api, batch_id):
        return [cid for cid, _ in api.batches[batch_id]]

    def test_a_time_out_after_the_provider_created_the_batch(self):
        sleeps = []
        api = CreatesThenTimesOut(lambda cid, b, n: succeeded(cid, 'ACCEPT'))
        c = self.collector(api, sleep=sleeps.append)
        c.run_block(1)
        self.assertEqual(sleeps, [30])                                   # the fault retried after 30 seconds
        self.assertEqual(self.ids(api, 'msgbatch_1'), self.ids(api, 'msgbatch_2'))   # identifiers unchanged
        rnd = c.state['rounds']['block1']
        self.assertEqual([b['id'] for b in rnd['batches']], ['msgbatch_2'])           # only the recorded batch
        self.assertEqual(sorted(api.calls), sorted(self.ids(api, 'msgbatch_2')))
        self.assertEqual(set(api.calls.values()), {1})                   # read once; the unrecorded batch never
        self.assertEqual(c.state['gate_problems'], [])                   # each identifier answered once, as read
        keys = self.block1(c)
        for key in keys:
            self.assertEqual([a['class'] for a in c.state['requests'][key]['attempts']], [parse.REPLY])
        charged = sum(a['charge_usd'] for k in keys for a in c.state['requests'][k]['attempts'])
        self.assertAlmostEqual(rnd['charge_usd'], charged, places=9)     # settled at its recorded batch alone
        self.assertAlmostEqual(self.journal.ledger.get(rnd['journal_row'])['charge'], round(charged, 6), places=9)
        retries = [e for e in self.record.read() if e['kind'] == 'retry']
        self.assertEqual([(e['round'], 'TimeoutError' in e['why']) for e in retries], [('block1', True)])

    def test_a_stop_after_the_provider_accepted_the_batch(self):
        api = CreatesThenStops(lambda cid, b, n: succeeded(cid, 'ACCEPT'))
        with self.assertRaises(Stopped):
            self.collector(api).run_block(1)
        lost = self.ids(api, 'msgbatch_1')
        resumed = self.collector(api, register=False)
        self.assertEqual(resumed.state['rounds']['block1']['batches'], [])            # never recorded
        resumed.run_block(1)
        self.assertEqual(len(api.batches), 1)                            # the round is not sent again
        self.assertEqual(api.calls, {})                                  # the unrecorded batch is never read
        self.assertEqual(resumed.state['rounds']['block1']['charge_usd'], 0.0)
        keys = self.block1(resumed)
        for key in keys:                                                 # carried, identifiers unchanged
            r = resumed.state['requests'][key]
            self.assertEqual((r['state'], r['attempt'], r['next_block']), ('carry', 1, 2))
        resumed.run_block(2)
        self.assertTrue(set(lost) <= set(self.ids(api, 'msgbatch_2')))  # sent again with the same identifiers
        self.assertEqual({api.calls[cid] for cid in lost}, {1})          # each read once, from the recorded batch
        self.assertEqual(resumed.state['gate_problems'], [])
        for key in keys:
            r = resumed.state['requests'][key]
            self.assertEqual(r['state'], 'usable')
            self.assertEqual([a['class'] for a in r['attempts']], [parse.EXPIRED, parse.REPLY])


if __name__ == '__main__':
    unittest.main()
