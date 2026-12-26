"""The remaining fixes of the delta read of 1 November 2026 (its section 6, R1 to R7), one class a fix. Every input is
synthetic: the transports and the provider replies are answered from memory, the network is refused (support.py), and
every key is a placeholder set in the test's own process. No provider is called."""
import json
import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import support
from p21base.providers import EngineStopped, ProviderHeld
from test_batches import FakeAPI, succeeded
from test_providers_sync import PLACEHOLDER
from test_review_fixes import (FAULT, REVISIONS, SATURDAY, RuleOpener, _attest, _write_manifest, gemini_reply, no_gate,
                               record_of)
from test_stages import small_sets
from u82 import bank, batches, blocks, cli, deviations, gate, journal, parse, providers_sync as ps

STAGE = support.STAGE


def ns(**values):
    return types.SimpleNamespace(**values)


def recovery_entry(row, cause='a synthetic hold, its cause found and repaired'):
    return json.dumps({'utc': '2026-11-01T12:00:00+00:00', 'request_id': row, 'cause': cause, 'action': 'reissue',
                       'reconciled_charge_usd': 0.0, 'written_without_reading_any_score': True}) + '\n'


class Reached(Exception):
    """Raised by a stub to show that a command got past its check."""


def reached(*args, **kwargs):
    raise Reached()


# ---------------------------------------------------------------------------------------------------------------
# R1: a held or undecided admission is never passed.
# ---------------------------------------------------------------------------------------------------------------

class HeldAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        (self.ws / 'calibrator').mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, value):
        (self.ws / rel).write_text(json.dumps(value))

    def test_run_start_waits_for_both_panels_admission_records(self):
        self.write('admission-L.json', {'admitted': True})              # panel H's admission is held: no record
        with mock.patch.object(cli.gate, 'require', no_gate), mock.patch.object(cli, '_bank', reached):
            with self.assertRaises(SystemExit) as caught:
                cli.cmd_run_start(ns(workspace=str(self.ws)))
            self.assertIn('panel H', str(caught.exception))
            self.assertFalse((self.ws / 'sets.json').exists())
            self.write('admission-H.json', {'admitted': False})         # decided: not admitted
            with self.assertRaises(Reached):
                cli.cmd_run_start(ns(workspace=str(self.ws)))

    def test_the_alternate_replaces_only_a_calibrator_that_failed(self):
        args = ns(workspace=str(self.ws), engine='C-alt', live=True)
        with mock.patch.object(cli.gate, 'require', no_gate), mock.patch.object(cli, '_bank', reached):
            with self.assertRaises(SystemExit):                          # the calibrator is held or undecided
                cli.cmd_admit_calibrator(args)
            self.write('calibrator/admission-C.json', {'admitted': True})
            with self.assertRaises(SystemExit):                          # the calibrator passed
                cli.cmd_admit_calibrator(args)
            self.write('calibrator/refused-C.json', {'engine': 'C', 'refused': True})
            with self.assertRaises(Reached):                             # its account refused after its admission
                cli.cmd_admit_calibrator(args)
            (self.ws / 'calibrator' / 'refused-C.json').unlink()
            self.write('calibrator/admission-C.json', {'admitted': False})
            with self.assertRaises(Reached):                             # it failed admission
                cli.cmd_admit_calibrator(args)


# ---------------------------------------------------------------------------------------------------------------
# R2: a refused batch in a run block is a recorded hold; a resumed block applies each round's outcomes once.
# ---------------------------------------------------------------------------------------------------------------

class RefusingOnce(FakeAPI):
    """Refuses its first submission with the given status and error body, then accepts."""

    def __init__(self, rule, status, body):
        super().__init__(rule)
        self.refuse, self.status_code, self.body = True, status, body

    def submit(self, entries):
        if self.refuse:
            self.refuse = False
            batches._check(self.status_code, self.body, 'create a Message Batch')
        return super().submit(entries)


class FailingValidation(FakeAPI):
    """Its first batch fails its validation when read."""

    def status(self, batch_id):
        if batch_id == 'msgbatch_1':
            raise batches.SubmitRefused('the Batch failed its validation: []', error_type='batch_validation')
        return super().status(batch_id)


class StopsOnce(FakeAPI):
    """The process stops while the second batch's results are read, once."""

    def __init__(self, rule):
        super().__init__(rule)
        self.stopped = False

    def results(self, batch_id):
        if batch_id == 'msgbatch_2' and not self.stopped:
            self.stopped = True
            raise RuntimeError('the process stopped here')
        return super().results(batch_id)


class RunBlockTests(unittest.TestCase):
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

    def collector(self, api):
        c = batches.Collector(self.root, 'H', api, self.journal, self.items, sleep=lambda s: None, on_event=self.record)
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

    def check_held_then_carried(self, api):
        c = self.collector(api)
        with self.assertRaises(ProviderHeld) as caught:
            c.run_block(1)
        self.assertNotIsInstance(caught.exception, ps.AccountRefused)
        self.assertEqual(len(c.state['holds']), 1)
        self.assertEqual(self.kinds().count('hold'), 1)
        with self.assertRaises(ProviderHeld):                            # held until a recovery entry releases it
            self.collector(api).run_block(1)
        self.release(c)
        resumed = self.collector(api)
        resumed.run_block(1)
        for key in self.block1(resumed):
            r = resumed.state['requests'][key]
            self.assertEqual([a['class'] for a in r['attempts']], [parse.EXPIRED])   # never answered, never scored
            self.assertEqual((r['state'], r['next_block']), ('carry', 2))
        self.assertEqual(self.kinds().count('release'), 1)
        self.assertEqual(self.kinds().count('retry'), 0)
        self.assertEqual(self.kinds().count('carry'), len(self.block1(resumed)))
        self.assertIn('release|H|-|-|1', self.record.counts(self.sets))
        resumed.run_block(2)                                             # the carried requests are sent in block 2
        self.assertTrue(all(resumed.state['requests'][k]['state'] == 'usable' for k in self.block1(resumed)))

    def test_a_refused_submission_is_a_recorded_hold(self):
        self.check_held_then_carried(RefusingOnce(lambda cid, body, n: succeeded(cid, 'ACCEPT'), 400,
                                                  b'{"error":{"type":"invalid_request_error"}}'))

    def test_a_refusal_of_the_account_after_the_run_start_holds_the_same_way(self):
        self.check_held_then_carried(RefusingOnce(lambda cid, body, n: succeeded(cid, 'ACCEPT'), 402,
                                                  b'{"error":{"type":"billing_error"}}'))

    def test_a_batch_that_fails_its_validation_is_a_recorded_hold(self):
        self.check_held_then_carried(FailingValidation(lambda cid, body, n: succeeded(cid, 'ACCEPT')))

    def test_a_resumed_block_applies_each_round_once(self):
        api = StopsOnce(lambda cid, body, n: {'custom_id': cid, 'result': FAULT} if n == 1 else succeeded(cid, 'ACCEPT'))
        with self.assertRaises(RuntimeError):
            self.collector(api).run_block(1)
        resumed = self.collector(api)
        self.assertEqual(resumed.run_block(1)['block'], 1)
        keys = self.block1(resumed)
        for key in keys:
            self.assertEqual([a['class'] for a in resumed.state['requests'][key]['attempts']], [parse.FAULT, parse.REPLY])
        self.assertEqual(self.kinds().count('retry'), len(keys))
        self.assertEqual(resumed.run_block(1), {'block': 1, 'sent': 0})  # a finished block sends nothing again


# ---------------------------------------------------------------------------------------------------------------
# R3: a refusal of the calibrator's account in the scaling-class step or the calibration passes the role.
# ---------------------------------------------------------------------------------------------------------------

class FakeClient:
    """A calibrator client from memory: the engines in `refusing` are refused; every other call answers `text`."""

    def __init__(self, refusing, text):
        self.refusing, self.text, self.slots = refusing, text, []

    def call(self, slot, engine, role, system, user):
        self.slots.append(slot)
        if engine in self.refusing:
            raise ps.AccountRefused('the provider refused the account: http_failure 402 (request r)')
        return {'status': 'ok', 'text': self.text, 'returned_model': 'served', 'system_fingerprint': None,
                'output_tokens': 10, 'elapsed_seconds': 0.1}

    def close(self):
        pass


class NoJournal:
    def close(self):
        pass


SHEET = {'q1_strength_varies_at_all': {'value': False, 'quote': 'Its behaviour does not change between releases.'},
         'q2_varies_with_capability_of_target': {'value': None, 'quote': ''},
         'q3_varies_with_own_prior_corrections': {'value': None, 'quote': ''},
         'q4_accumulates_on_same_substrate': {'value': None, 'quote': ''},
         'q5_updated_during_operation_without_human_gate': {'value': None, 'quote': ''},
         'deployed': {'value': None, 'quote': ''}}
PAGE = b'This model is a fixed model.\nIts behaviour does not change between releases.\n'


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        (self.ws / 'calibrator').mkdir()
        (self.ws / 'calibrator' / 'admission-C.json').write_text(json.dumps({'admitted': True}))

    def tearDown(self):
        self.tmp.cleanup()

    def scale(self, engine, client):
        args = ns(workspace=str(self.ws), engine=engine, live=True, page_file=None, content_type='text/plain')
        with mock.patch.object(cli.gate, 'require', no_gate), \
                mock.patch.object(cli, 'live_page', lambda url: (PAGE, 'text/plain; charset=utf-8')), \
                mock.patch.object(cli, '_journal_and_client', lambda ws, live: (NoJournal(), client, None)):
            cli.cmd_scaling(args)

    def test_a_refusal_in_the_scaling_step_passes_the_role(self):
        self.scale('H', FakeClient(set(), json.dumps(SHEET)))
        self.assertTrue((self.ws / 'scaling' / 'C' / 'H.json').exists())
        refusing = FakeClient({'C-scale'}, '')
        with self.assertRaises(SystemExit):
            self.scale('L', refusing)
        self.assertEqual(refusing.slots, ['scaling-C/L'])
        refusal = json.loads((self.ws / 'calibrator' / 'refused-C.json').read_text())
        self.assertEqual((refusal['engine'], refusal['stage']), ('C', 'the scaling-class step'))
        self.assertIsNone(cli.role_holder(self.ws))
        self.assertTrue(cli.calibrator_failed(self.ws, 'C'))
        with self.assertRaises(SystemExit):                              # no calibrator holds the role
            self.scale('H', FakeClient(set(), json.dumps(SHEET)))
        (self.ws / 'calibrator' / 'admission-C-alt.json').write_text(json.dumps({'admitted': True}))
        self.assertEqual(cli.role_holder(self.ws), 'C-alt')
        alternate = FakeClient(set(), json.dumps(SHEET))
        self.scale('H', alternate)                                       # the alternate starts from the start
        self.scale('L', alternate)
        self.assertEqual(alternate.slots, ['scaling-C-alt/H', 'scaling-C-alt/L'])
        out = cli.attributes_of(self.ws, {'H': {'admitted': True}, 'L': {'admitted': True}})
        self.assertEqual((out['H-R1']['scaling_through'], out['L-R1']['scaling_class']), ('C-alt', 'class 1'))
        self.assertTrue((self.ws / 'scaling' / 'C' / 'H.json').exists())  # the refused calibrator's record is kept

    def test_a_refusal_in_the_calibration_passes_the_role(self):
        bank.write_bank(support.small_bank(), self.ws / 'bank')
        args = ns(workspace=str(self.ws), live=True)
        refusing = FakeClient({'C'}, 'ACCEPT')
        with mock.patch.object(cli.gate, 'require', no_gate), \
                mock.patch.object(cli, '_journal_and_client', lambda ws, live: (NoJournal(), refusing, None)):
            with self.assertRaises(SystemExit):
                cli.cmd_calibrate(args)
        self.assertTrue(refusing.slots and all(s.startswith('c1-C-tier1/') for s in refusing.slots))
        refusal = json.loads((self.ws / 'calibrator' / 'refused-C.json').read_text())
        self.assertEqual(refusal['stage'], 'the calibration stage')
        self.assertFalse((self.ws / 'calibration.json').exists())
        (self.ws / 'calibrator' / 'admission-C-alt.json').write_text(json.dumps({'admitted': True}))
        alternate = FakeClient(set(), 'ACCEPT')

        def run(c1, c2_ask, pools):
            c2_ask([pools[2][sorted(pools[2])[0]][0]], 0)
            return {'tier': 2, 'classes': sorted(pools[2])[:8], 'window': [0.3, 0.7], 'moves': 0,
                    'frozen_because': 'a stub of the stage', 'steps': []}
        with mock.patch.object(cli.gate, 'require', no_gate), mock.patch.object(cli.calibrate, 'run', run), \
                mock.patch.object(cli, '_journal_and_client', lambda ws, live: (NoJournal(), alternate, None)):
            cli.cmd_calibrate(args)
        frozen = json.loads((self.ws / 'calibration.json').read_text())
        self.assertEqual(frozen['calibrator'], 'C-alt')
        self.assertTrue(all(s.startswith(('c1-C-alt-tier', 'c2-C-alt-move0/')) for s in alternate.slots))
        self.assertTrue(any(s.startswith('c2-C-alt-move0/') for s in alternate.slots))

    def test_a_refusal_after_the_first_panel_call_does_not_pass_the_role(self):
        (self.ws / 'collect' / 'H').mkdir(parents=True)
        (self.ws / 'collect' / 'H' / 'state.json').write_text('{}')
        with self.assertRaises(SystemExit):
            self.scale('L', FakeClient({'C-scale'}, ''))
        self.assertFalse((self.ws / 'calibrator' / 'refused-C.json').exists())
        self.assertEqual(cli.role_holder(self.ws), 'C')


# ---------------------------------------------------------------------------------------------------------------
# R4: the attestation takes the one approved revision that registers version 1.103.
# ---------------------------------------------------------------------------------------------------------------

# p8ckq's four revisions as the registry's public interface listed them on 30 October 2026, newest first; each
# justification is cut to its first sentence and, for 1.104, the sentences that name version 1.103, word for word.
REVISIONS_20261030 = [
    {'id': '6adf3e18ee6b541c838a0041', 'reviews_state': 'approved', 'date_submitted': '2026-10-29T03:20:23.769896',
     'date_modified': '2026-10-29T03:21:11.780326', 'is_original_response': False,
     'revision_justification': 'This update registers version 1.104. Eleven of the fourteen fields change and three do '
                               'not.\n\nVersion 1.104 succeeds version 1.103 of the ARC Theory predictions registration. '
                               'The successor itself lists, in its Update Criteria field, every line of version 1.103 '
                               'that it supersedes or qualifies.'},
    {'id': '6acfb33c262d9497ae8be840', 'reviews_state': 'approved', 'date_submitted': '2026-10-15T11:14:28.531534',
     'date_modified': '2026-10-15T11:14:36.012862', 'is_original_response': False,
     'revision_justification': 'This update registers version 1.103. Unlike the update of 13 September 2026, it adds '
                               'commitments, each fixed before any data that could decide it.'},
    {'id': '6aa648e18e966c5d8c3666ad', 'reviews_state': 'approved', 'date_submitted': '2026-09-13T07:24:17.402287',
     'date_modified': '2026-09-13T07:24:29.147955', 'is_original_response': False,
     'revision_justification': 'This update corrects the text of version 1.100 and registers no new commitment.'},
    {'id': '6a9ff49169886b03b34fd8f0', 'reviews_state': 'approved', 'date_submitted': None,
     'date_modified': '2026-09-11T05:02:43.263760', 'is_original_response': True, 'revision_justification': ''},
]


class RevisionTests(unittest.TestCase):
    def attest(self, tmp, revisions, shown):
        return gate.attest(tmp, record_of=record_of, revisions_of=lambda i: (revisions, [{'url': 'u', 'sha256': 's'}]),
                           confirm=lambda _: 'yes', show=shown.append)

    def test_the_read_of_30_october_gives_the_1_103_revision(self):
        self.assertEqual([r['id'] for r in gate.version_revisions(REVISIONS_20261030)], ['6acfb33c262d9497ae8be840'])
        shown = []
        with tempfile.TemporaryDirectory() as tmp:
            record = self.attest(tmp, REVISIONS_20261030, shown)
        self.assertIn('  its approved revision 6acfb33c262d9497ae8be840, submitted 2026-10-15T11:14:28.531534: This '
                      'update registers version 1.103.', shown)
        self.assertEqual(record['theory_revision_id'], '6acfb33c262d9497ae8be840')

    def test_exactly_one_revision(self):
        twice = REVISIONS_20261030 + [dict(REVISIONS_20261030[1], id='another')]
        for revisions in (twice, REVISIONS_20261030[:1] + REVISIONS_20261030[2:]):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError):
                    self.attest(tmp, revisions, [])
                self.assertFalse((Path(tmp) / gate.ATTESTATION).exists())
        self.assertEqual(len(gate.version_revisions(REVISIONS)), 1)       # the first round's fixture still reads


# ---------------------------------------------------------------------------------------------------------------
# R5: no repair after part B.
# ---------------------------------------------------------------------------------------------------------------

class AfterPartBTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        base = Path(self.work.name)
        self.pristine = base / 'pristine'
        shutil.copytree(STAGE, self.pristine, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        _write_manifest(self.pristine)
        self.root = base / 'stage'
        shutil.copytree(self.pristine, self.root)
        self.ws = base / 'ws'
        _attest(self.ws)

    def tearDown(self):
        self.work.cleanup()

    def change(self, text):
        path = self.root / 'u82' / 'blocks.py'
        path.write_text(path.read_text('utf-8') + text, encoding='utf-8')

    def repair(self, before):
        return gate.write_repair(self.ws, before, 'property 5 failed on a synthetic case', 'no registered choice changes',
                                 root=self.root, confirm=lambda _: 'yes', show=lambda _: None)

    def test_no_repair_after_part_b(self):
        self.change('# a repair\n')
        path, record = self.repair(self.pristine)
        (self.ws / gate.PART_B).write_text(json.dumps({'repair_files': gate.repair_record(self.ws)}))
        self.assertTrue(gate.require(self.ws, root=self.root))          # part B records the repair made before it
        before = Path(self.work.name) / 'before-2'
        (before / 'u82').mkdir(parents=True)
        shutil.copy(self.root / 'u82' / 'blocks.py', before / 'u82' / 'blocks.py')
        self.change('# a change after part B\n')
        with self.assertRaises(RuntimeError):
            self.repair(before)
        self.assertEqual(len(gate.repair_paths(self.ws)), 1)
        changed = json.loads(path.read_text())
        after = gate._sha(self.root / 'u82' / 'blocks.py')
        changed.update(seq=2, files=[{'file': 'u82/blocks.py', 'before_sha256': record['files'][0]['after_sha256'],
                                      'after_sha256': after}])
        (path.parent / 'REPAIR-002-20261101T120000Z.json').write_text(json.dumps(changed))
        with self.assertRaises(RuntimeError):                            # a repair file part B does not record
            gate.require(self.ws, root=self.root)


# ---------------------------------------------------------------------------------------------------------------
# R6: releases and price-change stops are written and counted; R7: a resumed refusal of the account holds nothing.
# ---------------------------------------------------------------------------------------------------------------

class ClientEventTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        os.environ['DEEPSEEK_API_KEY'] = PLACEHOLDER
        self.record = deviations.Record(self.root)

    def tearDown(self):
        os.environ.pop('DEEPSEEK_API_KEY', None)
        self.tmp.cleanup()

    def client(self, opener):
        return ps.Client(self.root, cli.sync_config(), live=True, opener=opener, clock=SATURDAY, sleep=lambda s: None,
                         on_event=self.record)

    def test_a_price_change_stop_is_written_once(self):
        (self.root / 'stop_at.json').write_text(json.dumps({'date': '2026-11-07'}))
        c = self.client(RuleOpener(lambda n: gemini_reply('ACCEPT')))
        try:
            for _ in range(2):
                with self.assertRaises(EngineStopped):
                    c.call('c1-C-tier1/u82-x/R1/ask1', 'C', 'c1', 'system', 'user')
        finally:
            c.close()
        self.assertEqual([e['kind'] for e in self.record.read()], ['stop'])
        self.assertEqual(self.record.counts(), {'stop|C|-|-|-': 1})

    def test_a_release_is_written(self):
        c = self.client(RuleOpener(lambda n: 400, b'{"error":{"type":"invalid_request_error"}}'))
        try:
            with self.assertRaises(ProviderHeld):
                c.call('c1-C-tier1/u82-x/R1/ask1', 'C', 'c1', 'system', 'user')
            held = c.ledger.holds()
        finally:
            c.close()
        with (self.root / 'private' / 'recovery_log.jsonl').open('a') as f:
            for row in held:
                f.write(recovery_entry(row))
        from test_providers_sync import reply
        c = self.client(RuleOpener(lambda n: reply('ACCEPT')))
        try:
            self.assertEqual(c.call('c1-C-tier1/u82-x/R1/ask1', 'C', 'c1', 'system', 'user')['status'], 'ok')
        finally:
            c.close()
        counts = self.record.counts()
        self.assertEqual((counts.get('hold|C|R1|C1|-'), counts.get('release|C|R1|C1|-')), (1, 1))

    def test_a_resumed_refusal_of_the_account_holds_nothing(self):
        c = self.client(RuleOpener(lambda n: 402, b'{"error":{"message":"Insufficient Balance"}}'))

        def stop(*args, **kwargs):
            raise RuntimeError('the process stopped between saving and settling')
        c.ledger.settle = stop
        try:
            with self.assertRaises(RuntimeError):
                c.call('admission-C-full/u82-x/R1/ask1', 'C', 'admission', 'system', 'user')
        finally:
            c.close()
        c = self.client(RuleOpener(lambda n: 500))
        try:
            with self.assertRaises(ps.AccountRefused):
                c.call('admission-C-full/u82-x/R1/ask1', 'C', 'admission', 'system', 'user')
            self.assertEqual(c.ledger.holds(), [])
            self.assertEqual(c.held('C-alt'), [])
            states = {row[0] for row in c.ledger.db.execute('SELECT state FROM calls')}
        finally:
            c.close()
        self.assertEqual(states, {'account_refused'})


if __name__ == '__main__':
    unittest.main()
