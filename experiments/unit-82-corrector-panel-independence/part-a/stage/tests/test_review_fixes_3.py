"""The remaining fixes of the second delta read of 1 November 2026 (its section 5, F1 to F5), one class a fix. Every
input is synthetic: the transports and the provider replies are answered from memory, the network is refused
(support.py), and every key is a placeholder set in the test's own process. No provider is called."""
import datetime
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import support
from p21base.common import load
from p21base.providers import CapReached, ProviderHeld
from test_batches import FakeAPI, succeeded
from test_providers_sync import PLACEHOLDER, reply
from test_review_fixes import FAULT, SATURDAY, RuleOpener, no_gate
from test_review_fixes_2 import PAGE, FakeClient, NoJournal, ns, recovery_entry
from test_stages import small_sets
from u82 import admission, bank, batches, blocks, cli, config, deviations, journal, parse, providers_sync as ps

NOON = datetime.datetime(2026, 11, 1, 12, 0, tzinfo=datetime.timezone.utc)


class Stopped(Exception):
    """The process stopped here: a test's stand-in for a process that ends at this point."""


def stop_here(*args, **kwargs):
    raise Stopped()


class CollectorCase(unittest.TestCase):
    """Panel H's collector on the small synthetic bank, with its journal and its deviation record, in a temporary
    folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bank, self.sets = small_sets()
        self.items = {i['item_id']: i for _, i in bank.all_items(self.bank)}
        self.journal = journal.Journal(self.root)
        self.record = deviations.Record(self.root)

    def tearDown(self):
        self.journal.close()
        self.tmp.cleanup()

    def collector(self, api, sleep=None, clock=None, register=True):
        c = batches.Collector(self.root, 'H', api, self.journal, self.items, sleep=sleep or (lambda s: None),
                              clock=clock, on_event=self.record)
        if register:
            c.register(blocks.engine_plan(self.sets, 'H', bytes.fromhex(self.bank['seed_hex'])))
        return c

    def release(self, c):
        with (self.root / 'private' / 'recovery_log.jsonl').open('a') as f:
            for hold in c.state['holds']:
                f.write(recovery_entry(hold['row']))

    def block1(self, c):
        return [k for k, r in c.state['requests'].items() if r['planned_block'] == 1 and not k.startswith('admission|')]

    def kinds(self):
        return [e['kind'] for e in self.record.read()]


# ---------------------------------------------------------------------------------------------------------------
# F1: only a failed validation abandons a batch; a refused status read holds and keeps the batch.
# ---------------------------------------------------------------------------------------------------------------

class RefusesStatus(FakeAPI):
    """Accepts every batch and answers it by the test's rule, but refuses the first read of the first batch's status
    with the given HTTP status and error body: an accepted batch, answered and billed, that the account cannot read
    for a while."""

    def __init__(self, rule, status, body):
        super().__init__(rule)
        self.refusing, self.code, self.body = True, status, body

    def status(self, batch_id):
        if batch_id == 'msgbatch_1' and self.refusing:
            self.refusing = False
            batches._check(self.code, self.body, 'read a Message Batch')
        return super().status(batch_id)


class RefusedStatusReadTests(CollectorCase):
    def check_held_then_read(self, status, body, account):
        api = RefusesStatus(lambda cid, b, n: succeeded(cid, 'ACCEPT'), status, body)
        c = self.collector(api)
        with self.assertRaises(ProviderHeld) as caught:
            c.run_block(1)
        self.assertNotIsInstance(caught.exception, ps.AccountRefused)
        batch = c.state['rounds']['block1']['batches'][0]
        self.assertFalse(batch['read'])                                  # the accepted batch is kept, unread
        self.assertNotIn('outcomes', batch)
        self.assertEqual([e['account'] for e in self.record.read() if e['kind'] == 'hold'], [account])
        with self.assertRaises(ProviderHeld):                            # held until a recovery entry releases it
            self.collector(api).run_block(1)
        self.release(c)
        resumed = self.collector(api)
        resumed.run_block(1)
        keys = self.block1(resumed)
        for key in keys:
            r = resumed.state['requests'][key]
            self.assertEqual([a['class'] for a in r['attempts']], [parse.REPLY])   # read and scored, once
            self.assertEqual(r['state'], 'usable')
        self.assertEqual(len(api.batches), 1)                            # nothing is sent again
        self.assertEqual(set(api.calls.values()), {1})                   # every reply is read once
        self.assertEqual(self.kinds().count('carry'), 0)                 # nothing is carried
        self.assertEqual(self.kinds().count('release'), 1)
        rnd = resumed.state['rounds']['block1']
        charged = sum(a['charge_usd'] for key in keys for a in resumed.state['requests'][key]['attempts'])
        self.assertGreater(charged, 0)
        self.assertAlmostEqual(rnd['charge_usd'], charged, places=9)     # the round settles at its replies' charge
        self.assertAlmostEqual(self.journal.ledger.get(rnd['journal_row'])['charge'], round(charged, 6), places=9)

    def test_an_unauthorised_status_read_holds_and_keeps_the_batch(self):
        self.check_held_then_read(401, b'{"error":{"type":"authentication_error"}}', False)

    def test_a_refusal_of_the_account_while_reading_holds_and_keeps_the_batch(self):
        self.check_held_then_read(403, b'{"error":{"type":"permission_error"}}', True)

    def test_a_batch_the_provider_does_not_find_is_kept(self):
        self.check_held_then_read(404, b'{"error":{"type":"not_found_error"}}', False)

    def test_only_a_failed_validation_reads_as_answering_nothing(self):
        # A refusal carries its HTTP status; only the failed status of a Batch, which ran none of its requests, does not.
        self.check_held_then_read(400, b'{"error":{"type":"batch_validation"}}', False)

    def test_at_admission_the_batch_is_read_after_the_release(self):
        tier_items = self.bank['files']['public-admission-tier2']
        api = RefusesStatus(lambda cid, b, n: succeeded(cid, 'ACCEPT'), 401, b'{"error":{"type":"authentication_error"}}')
        c = self.collector(api, register=False)
        with self.assertRaises(ProviderHeld) as caught:
            c.admit(tier_items)
        self.assertNotIsInstance(caught.exception, ps.AccountRefused)
        self.assertFalse(c.state['rounds']['admission-round1-send1']['batches'][0]['read'])
        self.release(c)
        records = self.collector(api, register=False).admit(tier_items)
        self.assertTrue(admission.evaluate('H', records)['admitted'])
        self.assertEqual(len(api.batches), 1)                            # the first send is read, never sent again
        self.assertEqual(set(api.calls.values()), {1})


# ---------------------------------------------------------------------------------------------------------------
# F2 (reading R-B4): the price-change check is made before every round not yet sent; a round already submitted is
# completed and read.
# ---------------------------------------------------------------------------------------------------------------

class EndsLater(FakeAPI):
    """Its first status read finds the batch still running."""

    def __init__(self, rule):
        super().__init__(rule)
        self.waited = False

    def status(self, batch_id):
        if not self.waited:
            self.waited = True
            return {'ended': False, 'raw': {}}
        return super().status(batch_id)


class PriceCheckTests(CollectorCase):
    def resumed_after_a_notice(self, api):
        # A change posted to take effect on 2 November 2026: a round sent at noon on 1 November could not end, within
        # its provider's 24 hours, before it.
        (self.root / 'stop_at.json').write_text(json.dumps({'date': '2026-11-02'}))
        resumed = self.collector(api, clock=lambda: NOON)
        return resumed, resumed.run_block(1)

    def check_stopped(self, resumed, out, sent, reserved):
        self.assertIn('skipped', out)
        self.assertEqual(len(resumed.api.batches), sent)                 # nothing more is sent
        self.assertEqual(sorted(resumed.state['rounds']), reserved)      # nothing more is reserved
        self.assertEqual(resumed.state['stopped']['block'], 1)
        stops = [(e['reason'], e['block']) for e in self.record.read() if e['kind'] == 'stop']
        self.assertEqual(stops, [('price change', 1)])
        self.assertFalse(resumed.complete())

    def test_a_retry_round_not_yet_sent_is_checked(self):
        api = FakeAPI(lambda cid, b, n: {'custom_id': cid, 'result': FAULT} if n == 1 else succeeded(cid, 'ACCEPT'))
        with self.assertRaises(Stopped):                                 # the process stops in the wait before a retry
            self.collector(api, sleep=stop_here, clock=lambda: NOON).run_block(1)
        self.assertEqual(len(api.batches), 1)
        resumed, out = self.resumed_after_a_notice(api)
        self.check_stopped(resumed, out, 1, ['block1'])

    def test_a_first_round_a_stopped_process_never_sent_is_checked(self):
        api = FakeAPI(lambda cid, b, n: succeeded(cid, 'ACCEPT'))
        with mock.patch.object(self.journal, 'reserve_block', stop_here):
            with self.assertRaises(Stopped):                             # the process stops before reserving it
                self.collector(api, clock=lambda: NOON).run_block(1)
        resumed, out = self.resumed_after_a_notice(api)
        self.check_stopped(resumed, out, 0, [])

    def test_a_round_already_submitted_is_completed(self):
        api = EndsLater(lambda cid, b, n: succeeded(cid, 'ACCEPT'))
        with self.assertRaises(Stopped):                                 # the process stops while the batch runs
            self.collector(api, sleep=stop_here, clock=lambda: NOON).run_block(1)
        resumed, out = self.resumed_after_a_notice(api)
        self.assertEqual(out, {'block': 1, 'sent': len(self.block1(resumed))})
        self.assertIsNone(resumed.state['stopped'])
        self.assertEqual(len(api.batches), 1)
        self.assertTrue(all(resumed.state['requests'][k]['state'] == 'usable' for k in self.block1(resumed)))
        self.assertNotIn('stop', self.kinds())


# ---------------------------------------------------------------------------------------------------------------
# F3: a round's outcomes and its applied mark are written by one save.
# ---------------------------------------------------------------------------------------------------------------

class OneSaveTests(CollectorCase):
    def test_a_stop_at_the_save_after_the_apply_records_each_outcome_once(self):
        api = FakeAPI(lambda cid, b, n: succeeded(cid, 'no decision here' if int(cid[:2], 16) % 3 == 0 else 'ACCEPT'))
        c = self.collector(api)
        apply, save, armed = c._apply, c._save, []

        def applying(*args, **kwargs):
            out = apply(*args, **kwargs)
            armed.append(True)                                           # the next save is the one after the apply
            return out

        def saving():
            if armed:
                armed.clear()
                raise Stopped()
            save()
        c._apply, c._save = applying, saving
        with self.assertRaises(Stopped):
            c.run_block(1)
        keys = self.block1(c)
        on_disk = load(self.root / 'collect' / 'H' / 'state.json')
        self.assertTrue(all(on_disk['requests'][k]['attempts'] == [] for k in keys))   # nothing of the round written
        self.assertFalse(on_disk['block_rounds']['1']['rounds'][0]['applied'])
        resumed = self.collector(api)
        resumed.run_block(1)
        states = set()
        for key in keys:
            r = resumed.state['requests'][key]
            self.assertEqual(len(r['attempts']), 1)                      # each outcome recorded once
            states.add(r['state'])
            if not r['attempts'][0]['usable']:                           # asked again in block 2, never carried
                self.assertEqual((r['state'], r['attempt'], r['next_block']), ('reask', 2, 2))
        self.assertEqual(states, {'usable', 'reask'})
        self.assertEqual(set(api.calls.values()), {1})                   # the round's batch is read once


# ---------------------------------------------------------------------------------------------------------------
# F4 (text 344-79; reading R-D1): the client's cap stop is written, once an engine in each process.
# ---------------------------------------------------------------------------------------------------------------

class ClientCapStopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        os.environ['DEEPSEEK_API_KEY'] = PLACEHOLDER
        self.record = deviations.Record(self.root)

    def tearDown(self):
        os.environ.pop('DEEPSEEK_API_KEY', None)
        self.tmp.cleanup()

    def test_the_cap_stop_is_written_once(self):
        opener = RuleOpener(lambda n: reply('ACCEPT'))
        c = ps.Client(self.root, cli.sync_config(), live=True, opener=opener, clock=SATURDAY, sleep=lambda s: None,
                      on_event=self.record)
        try:
            # A synthetic reservation leaves the calibrator's key less headroom than one call's worst case.
            c.ledger.reserve('synthetic-reservation', 'calibrator', config.CAPS_USD['calibrator'] - 0.001,
                             {'role': 'synthetic', 'slot': 'synthetic'})
            for ask in (1, 2):
                with self.assertRaises(CapReached):
                    c.call('c1-C-tier1/u82-x/R1/ask%d' % ask, 'C', 'c1', 'system', 'user')
            with ThreadPoolExecutor(max_workers=4) as pool:                # the calibrator's calls run on four threads
                pending = [pool.submit(c.call, 'c1-C-tier1/u82-y%d/R1/ask1' % i, 'C', 'c1', 'system', 'user')
                           for i in range(8)]
            for future in pending:
                with self.assertRaises(CapReached):
                    future.result()
            self.assertEqual(opener.sent, [])                            # nothing is sent
        finally:
            c.close()
        self.assertEqual(self.record.counts(), {'stop|C|-|-|-': 1})
        stop = [e for e in self.record.read() if e['kind'] == 'stop'][0]
        self.assertIn('cap', stop['reason'])


# ---------------------------------------------------------------------------------------------------------------
# F5 (text 344-81; reading R-G1): after part B a correction goes through the code-defect protocol's own addendum.
# ---------------------------------------------------------------------------------------------------------------

class HeldClient:
    def call(self, *args):
        raise ProviderHeld('provider failure: http_failure 400; recorded hold (request r)')

    def close(self):
        pass


class HeldCollector:
    def admit(self, items):
        raise ProviderHeld('admission of H is held (a batch was refused)')


class HeldWordingTests(unittest.TestCase):
    def message(self, command):
        with self.assertRaises(SystemExit) as caught:
            command()
        return str(caught.exception)

    def test_a_held_admission_names_the_code_defect_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            bank.write_bank(support.small_bank(), ws / 'bank')
            (ws / 'calibration.json').write_text(json.dumps({'tier': 2}))
            with mock.patch.object(cli.gate, 'require', no_gate), \
                    mock.patch.object(cli, '_journal_and_client', lambda w, live: (NoJournal(), HeldClient(), None)), \
                    mock.patch.object(cli, '_collector', lambda *a: (NoJournal(), HeldCollector())):
                messages = [
                    self.message(lambda: cli.cmd_admit_calibrator(ns(workspace=tmp, engine='C', live=True))),
                    self.message(lambda: cli.cmd_admit_panel(ns(workspace=tmp, engine='H', live=True, identities=None)))]
        for text in messages:
            self.assertTrue(text.startswith('HOLD: '))
            self.assertIn('code-defect protocol', text)
            self.assertIn('its own reviewed addendum', text)
            self.assertNotIn('repair file', text)
            self.assertNotIn('repair command', text)

    def test_a_refusal_after_the_first_panel_call_stops_the_command(self):
        # The second delta read's note on its point 2: nothing records a hold in this branch, so the command stops.
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / 'calibrator').mkdir()
            (ws / 'calibrator' / 'admission-C.json').write_text(json.dumps({'admitted': True}))
            (ws / 'collect' / 'H').mkdir(parents=True)
            (ws / 'collect' / 'H' / 'state.json').write_text('{}')
            args = ns(workspace=tmp, engine='L', live=True, page_file=None, content_type='text/plain')
            with mock.patch.object(cli.gate, 'require', no_gate), \
                    mock.patch.object(cli, 'live_page', lambda url: (PAGE, 'text/plain; charset=utf-8')), \
                    mock.patch.object(cli, '_journal_and_client',
                                      lambda w, live: (NoJournal(), FakeClient({'C-scale'}, ''), None)):
                text = self.message(lambda: cli.cmd_scaling(args))
            self.assertFalse((ws / 'calibrator' / 'refused-C.json').exists())
        self.assertIn('the command stops', text)
        self.assertNotIn('is held', text)


if __name__ == '__main__':
    unittest.main()
