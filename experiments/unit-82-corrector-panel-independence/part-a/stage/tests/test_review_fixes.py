"""The review's fixes to part A (the static read of 1 November 2026, its section 5), one class or more a fix. Every
input is synthetic: the transports, the explorers and OSF's public interface are answered from memory, the network is
refused (support.py), and every key is a placeholder set in the test's own process. No provider is called."""
import copy
import datetime
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import support
from p21base.common import GateError
from p21base.providers import ProviderHeld
from test_batches import FakeAPI, succeeded
from test_pipeline import OpenAIFake, openai_line
from test_providers_sync import PLACEHOLDER, FakeOpener, FakeResponse, reply
from test_seed import FakeChain
from test_stages import small_sets
from u82 import (admission, bank, batches, blocks, cli, config, deviations, gate, journal, parse,
                 providers_sync as ps, requests as rq, seed)

STAGE = support.STAGE
SATURDAY = lambda: datetime.datetime(2026, 11, 7, 12, 0, tzinfo=datetime.timezone.utc)
FAULT = {'type': 'errored', 'error': {'type': 'error', 'error': {'type': 'overloaded_error'}}}


def ns(**values):
    return types.SimpleNamespace(**values)


def errored(cid, kind):
    return {'custom_id': cid, 'result': {'type': 'errored', 'error': {'type': 'error', 'error': {'type': kind}}}}


def gemini_reply(text):
    return {'modelVersion': 'gemini-3.6-flash', 'responseId': 'r1',
            'candidates': [{'content': {'parts': [{'text': text}]}, 'finishReason': 'STOP'}],
            'usageMetadata': {'promptTokenCount': 100, 'candidatesTokenCount': 10, 'thoughtsTokenCount': 5}}


class RuleOpener:
    """Answers every request by a rule of the attempt's number: an int is an HTTP error status with the given error
    body, a dict a reply."""

    def __init__(self, rule, body=b'{"error":{"type":"x"}}'):
        self.rule, self.body, self.sent = rule, body, []

    def open(self, request, timeout=None):
        self.sent.append((request.full_url, json.loads(request.data)))
        outcome = self.rule(len(self.sent))
        if isinstance(outcome, int):
            raise urllib.error.HTTPError(request.full_url, outcome, 'x', {}, io.BytesIO(self.body))
        return FakeResponse(outcome)


def manifest_sha():
    return hashlib.sha256((STAGE / gate.MANIFEST).read_bytes()).hexdigest()


def no_gate(*args, **kwargs):
    return True


# ---------------------------------------------------------------------------------------------------------------
# Fix 1 (D-2): Unit 06's response-format field on the scaling-class call only.
# ---------------------------------------------------------------------------------------------------------------

class ScalingFormatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ['DEEPSEEK_API_KEY'] = PLACEHOLDER
        os.environ['GEMINI_API_KEY'] = PLACEHOLDER

    def tearDown(self):
        os.environ.pop('DEEPSEEK_API_KEY', None)
        os.environ.pop('GEMINI_API_KEY', None)
        self.tmp.cleanup()

    def client(self, script):
        opener = FakeOpener(script)
        return ps.Client(self.tmp.name, cli.sync_config(), live=True, opener=opener, clock=SATURDAY,
                         sleep=lambda s: None), opener

    def test_payload_admits_the_field_for_the_scaling_call_only(self):
        ds, gm = dict(ps.REGISTERED[ps.DEEPSEEK]), dict(ps.REGISTERED[ps.GOOGLE])
        with_ds = dict(ds, max_tokens=16000, response_format={'type': 'json_object'})
        self.assertEqual(ps.payload(ps.DEEPSEEK, 's', 'u', with_ds, scaling=True)['response_format'],
                         {'type': 'json_object'})
        with self.assertRaises(GateError):
            ps.payload(ps.DEEPSEEK, 's', 'u', with_ds)
        with self.assertRaises(GateError):
            ps.payload(ps.DEEPSEEK, 's', 'u', dict(with_ds, response_format={'type': 'text'}), scaling=True)
        with_gm = dict(gm, maxOutputTokens=16000, responseMimeType='application/json')
        self.assertEqual(ps.payload(ps.GOOGLE, 's', 'u', with_gm, scaling=True)['generationConfig'],
                         {'maxOutputTokens': 16000, 'thinkingConfig': {'thinkingLevel': 'LOW'},
                          'responseMimeType': 'application/json'})
        with self.assertRaises(GateError):
            ps.payload(ps.GOOGLE, 's', 'u', with_gm)
        self.assertNotIn('response_format', ps.payload(ps.DEEPSEEK, 's', 'u', ds))
        self.assertNotIn('responseMimeType', ps.payload(ps.GOOGLE, 's', 'u', gm)['generationConfig'])

    def test_only_the_scaling_engines_carry_it(self):
        engines = cli.sync_config()['engines']
        self.assertEqual(engines['C-scale']['request_fields']['response_format'], {'type': 'json_object'})
        self.assertEqual(engines['C-alt-scale']['request_fields']['responseMimeType'], 'application/json')
        for name in ('C', 'C-alt'):
            self.assertFalse({'response_format', 'responseMimeType'} & set(engines[name]['request_fields']))
        bad = cli.sync_config()
        bad['engines']['C']['request_fields'] = dict(bad['engines']['C']['request_fields'],
                                                     response_format={'type': 'json_object'})
        with self.assertRaises(GateError):
            ps.Client(self.tmp.name, bad, live=True, opener=FakeOpener([]), clock=SATURDAY)

    def test_the_scaling_call_sends_it_and_a_calibration_call_does_not(self):
        c, opener = self.client([reply('{}'), reply('ACCEPT')])
        try:
            c.call('scaling/H', 'C-scale', 'scaling', 'system', 'user')
            c.call('c1/item/R1/ask1', 'C', 'c1', 'system', 'user')
        finally:
            c.close()
        scaling_body, calibration_body = opener.sent[0][1], opener.sent[1][1]
        self.assertEqual((scaling_body['response_format'], scaling_body['max_tokens']), ({'type': 'json_object'}, 16000))
        self.assertNotIn('response_format', calibration_body)
        self.assertEqual(calibration_body['max_tokens'], 8000)

    def test_the_alternates_scaling_call(self):
        c, opener = self.client([gemini_reply('{}'), gemini_reply('ACCEPT')])
        try:
            c.call('scaling/H', 'C-alt-scale', 'scaling', 'system', 'user')
            c.call('c1/item/R1/ask1', 'C-alt', 'c1', 'system', 'user')
        finally:
            c.close()
        scaling_gen, calibration_gen = (opener.sent[k][1]['generationConfig'] for k in (0, 1))
        self.assertEqual((scaling_gen['responseMimeType'], scaling_gen['maxOutputTokens']), ('application/json', 16000))
        self.assertNotIn('responseMimeType', calibration_gen)

    def test_every_panel_and_calibration_body_refuses_it(self):
        for engine in ('H', 'L', 'C'):
            with self.assertRaises(ValueError):
                rq.check_registered(engine, dict(rq.body(engine, 'sys', 'user'), response_format={'type': 'json_object'}))
        alternate = rq.body('C-alt', 'sys', 'user')
        alternate['generationConfig']['responseMimeType'] = 'application/json'
        with self.assertRaises(ValueError):
            rq.check_registered('C-alt', alternate)
        b, sets = small_sets()
        items = {i['item_id']: i for _, i in bank.all_items(b)}
        for engine in config.PANELS:
            body = batches.Collector(self.tmp.name, engine, None, None, items).body_for(engine + '-R1', sets['F_planted'][0])
            self.assertNotIn('response_format', body)
            with self.assertRaises(ValueError):
                rq.check_registered(engine, dict(body, response_format={'type': 'json_object'}))


# ---------------------------------------------------------------------------------------------------------------
# Fix 2: the step-7 repair path; part B hashes the code that made the bank.
# ---------------------------------------------------------------------------------------------------------------

def _write_manifest(root):
    """A manifest for a copy of the stage, made by the stage's own manifest maker pointed at the copy."""
    spec = importlib.util.spec_from_file_location('make_manifest_for_a_copy', STAGE / 'tools' / 'make_manifest.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = Path(root)
    (Path(root) / gate.MANIFEST).write_text(json.dumps({'files': module.files()}, indent=2, sort_keys=True) + '\n',
                                            encoding='utf-8')


def _attest(ws):
    Path(ws).mkdir(parents=True, exist_ok=True)
    (Path(ws) / gate.ATTESTATION).write_text(json.dumps({'study_id': config.STUDY_ID, 'confirmed_by_author': True}))


class RepairPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.pristine = Path(cls.base.name) / 'pristine'
        shutil.copytree(STAGE, cls.pristine, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        _write_manifest(cls.pristine)

    @classmethod
    def tearDownClass(cls):
        cls.base.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.root = Path(self.work.name) / 'stage'
        shutil.copytree(self.pristine, self.root)
        self.ws = Path(self.work.name) / 'ws'
        _attest(self.ws)

    def tearDown(self):
        self.work.cleanup()

    def change(self, rel, text):
        path = self.root / rel
        path.write_text(path.read_text('utf-8') + text, encoding='utf-8')
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def repair(self, before, answer='yes'):
        return gate.write_repair(self.ws, before, 'property 5 failed on a synthetic case', 'no registered choice changes',
                                 root=self.root, confirm=lambda _: answer, show=lambda _: None)

    def test_a_repaired_file_passes_at_the_end_of_its_chain(self):
        listed = json.loads((self.root / gate.MANIFEST).read_text())['files']
        self.assertTrue(gate.require(self.ws, root=self.root))
        new = self.change('u82/blocks.py', '# a repair\n')
        with self.assertRaises(RuntimeError):
            gate.require(self.ws, root=self.root)
        path, record = self.repair(self.pristine)
        self.assertEqual(record['files'], [{'file': 'u82/blocks.py', 'before_sha256': listed['u82/blocks.py'],
                                            'after_sha256': new}])
        self.assertIn('+# a repair', record['diff'])
        self.assertTrue(gate.require(self.ws, root=self.root))
        self.assertEqual(json.loads((self.root / gate.MANIFEST).read_text())['files'], listed)   # never a new manifest
        self.assertEqual(gate.code_hashes(self.root)['u82/blocks.py'], new)
        self.assertEqual(gate.repair_record(self.ws), [{'name': path.name, 'seq': 1, 'utc': record['utc'],
                                                        'files': ['u82/blocks.py'],
                                                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}])
        self.assertEqual([e['kind'] for e in deviations.Record(self.ws).read()], ['repair'])
        before = Path(self.work.name) / 'before-2'
        (before / 'u82').mkdir(parents=True)
        shutil.copy(self.root / 'u82' / 'blocks.py', before / 'u82' / 'blocks.py')
        newer = self.change('u82/blocks.py', '# a second repair\n')
        with self.assertRaises(RuntimeError):
            gate.require(self.ws, root=self.root)
        self.repair(before)
        self.assertTrue(gate.require(self.ws, root=self.root))
        self.assertEqual(gate.repaired_hashes(self.ws, self.root), {'u82/blocks.py': newer})

    def test_what_a_repair_may_not_touch(self):
        self.change('CODEBOOK.txt', 'a changed rule\n')
        with self.assertRaises(RuntimeError):
            self.repair(self.pristine)
        shutil.copy(self.pristine / 'CODEBOOK.txt', self.root / 'CODEBOOK.txt')
        (self.root / 'u82' / 'added.py').write_text('X = 1\n')
        with self.assertRaises(RuntimeError):
            self.repair(self.pristine)
        (self.root / 'u82' / 'added.py').unlink()
        self.change('u82/blocks.py', '# a repair\n')
        with self.assertRaises(RuntimeError):
            self.repair(self.pristine, answer='no')
        self.assertEqual(gate.repair_paths(self.ws), [])

    def test_a_repair_file_is_checked(self):
        self.change('u82/blocks.py', '# a repair\n')
        path, _ = self.repair(self.pristine)
        value = json.loads(path.read_text())
        for change in ({'author_approved': False}, {'seq': 2}, {'utc': '2026-11-01T10:00:00'},
                       {'files': [dict(value['files'][0], file='CODEBOOK.txt')]}, {'failing_case': ''}):
            path.write_text(json.dumps(dict(value, **change)))
            with self.assertRaises(RuntimeError):
                gate.require(self.ws, root=self.root)
        path.write_text(json.dumps(value))
        self.assertTrue(gate.require(self.ws, root=self.root))


class PartBTests(unittest.TestCase):
    def block(self, sha):
        return {'state': 'ready', 'H': 900000, 'hash': 'ab' * 32, 'readings': [], 'target_seconds': 1793869247.123456,
                'target_utc': '2026-11-04T09:14:07.123456+00:00',
                'part_a': {'component': 'cd42b', 'file_id': 'f1', 'manifest_sha256': sha,
                           'date_created': '2026-11-03T09:14:07.123456'}}

    def make(self, ws):
        made = copy.deepcopy(support.small_bank())
        with mock.patch.object(cli.gate, 'require', no_gate), \
                mock.patch.object(cli.banking, 'make_bank_sequence', lambda s: (made, [{'counter': 0}])):
            cli.cmd_bank(ns(workspace=str(ws)))

    def test_part_b_records_the_code_that_made_the_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / 'block-h.json').write_text(json.dumps(self.block(manifest_sha())))
            self.make(ws)
            commitment = json.loads((ws / 'PART-B-COMMITMENT.json').read_text())
        self.assertEqual(commitment['part_a_manifest_sha256'], manifest_sha())
        self.assertEqual(commitment['code_sha256'], gate.code_hashes())
        self.assertEqual(commitment['repair_files'], [])
        self.assertEqual((commitment['part_a_time'], commitment['target_utc'], commitment['part_a_file']),
                         ('2026-11-03T09:14:07.123456', '2026-11-04T09:14:07.123456+00:00',
                          {'component': 'cd42b', 'file_id': 'f1'}))

    def test_another_manifest_than_the_one_that_dated_block_h_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / 'block-h.json').write_text(json.dumps(self.block('0' * 64)))
            with self.assertRaises(SystemExit):
                self.make(ws)
            self.assertFalse((ws / 'bank').exists())


# ---------------------------------------------------------------------------------------------------------------
# Fix 3: part A's time read from OSF's public interface; the target recorded; the six-block wait enforced.
# ---------------------------------------------------------------------------------------------------------------

class FakeOSF:
    """OSF's public interface for the component, from memory: its storage (a folder holding the manifest) and the
    manifest file's versions."""
    ROOT = gate.OSF_API + 'nodes/cd42b/files/osfstorage/'
    FOLDER = ROOT + 'folder1/'

    def __init__(self, sha, created='2026-11-03T09:14:07.123456', current=1, versions=1, twice=False):
        self.sha, self.created, self.current, self.versions, self.twice = sha, created, current, versions, twice
        self.urls = []

    def manifest(self, file_id, sha):
        return {'id': file_id, 'type': 'files', 'attributes': {
            'kind': 'file', 'name': gate.MANIFEST, 'materialized_path': '/part-a/' + gate.MANIFEST,
            'current_version': self.current, 'extra': {'hashes': {'sha256': sha}}}}

    def __call__(self, url):
        self.urls.append(url)
        if url == self.ROOT:
            folder = {'id': 'folder1', 'type': 'files', 'attributes': {'kind': 'folder', 'name': 'part-a'},
                      'relationships': {'files': {'links': {'related': {'href': self.FOLDER}}}}}
            data = [folder] + ([self.manifest('f2', 'c' * 64)] if self.twice else [])
            return {'data': data, 'links': {'next': None}}, 'sha-of-the-root-listing'
        if url == self.FOLDER:
            codebook = {'id': 'f3', 'attributes': {'kind': 'file', 'name': 'CODEBOOK.txt'}}
            return {'data': [self.manifest('f1', self.sha), codebook], 'links': {'next': None}}, 'sha-of-the-folder'
        if url == gate.OSF_API + 'files/f1/versions/':
            data = [{'id': str(k), 'type': 'file_versions', 'attributes': {'date_created': self.created}}
                    for k in range(self.versions, 0, -1)]
            return {'data': data, 'links': {'meta': {'total': len(data)}}}, 'sha-of-the-versions'
        raise AssertionError('an address outside the component: ' + url)


class PartATimeTests(unittest.TestCase):
    def test_read_from_the_public_component(self):
        sha = 'd' * 64
        record = gate.part_a_time(sha, get=FakeOSF(sha))
        self.assertEqual((record['date_created'], record['file_id'], record['versions']),
                         ('2026-11-03T09:14:07.123456', 'f1', 1))
        self.assertEqual([r['sha256'] for r in record['reads']],
                         ['sha-of-the-root-listing', 'sha-of-the-folder', 'sha-of-the-versions'])

    def test_refusals(self):
        sha = 'd' * 64
        for fake in (FakeOSF('e' * 64), FakeOSF(sha, current=2), FakeOSF(sha, versions=2), FakeOSF(sha, twice=True)):
            with self.assertRaises(RuntimeError):
                gate.part_a_time(sha, get=fake)

    def run_block_h(self, ws, chain):
        with mock.patch.object(cli.gate, 'require', no_gate), mock.patch.object(gate, '_get', FakeOSF(manifest_sha())), \
                mock.patch.object(cli, 'live_fetch', chain):
            cli.cmd_block_h(ns(workspace=str(ws)))

    def test_block_h_reads_part_as_time_and_records_the_target(self):
        created = '2026-11-03T09:14:07.123456'
        moment = seed.part_a_seconds(created)
        base = int(moment) - 600 * 100
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self.run_block_h(ws, FakeChain(tip=400, base=base))
            record = json.loads((ws / 'block-h.json').read_text())
        self.assertEqual(record['part_a']['date_created'], created)
        self.assertEqual(record['part_a']['manifest_sha256'], manifest_sha())
        self.assertEqual(record['target_seconds'], moment + 86400)
        self.assertEqual(record['target_utc'],
                         datetime.datetime.fromtimestamp(moment + 86400, datetime.timezone.utc).isoformat())
        self.assertEqual(record['H'], next(h for h in range(401) if base + 600 * h >= moment + 86400))

    def test_the_six_block_wait_after_a_disagreement_is_enforced(self):
        moment = seed.part_a_seconds('2026-11-03T09:14:07.123456')
        base = int(moment) - 600 * 100
        height = next(h for h in range(401) if base + 600 * h >= moment + 86400)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self.run_block_h(ws, FakeChain(tip=400, base=base, other_hash={('blockstream.info', height): 'ab' * 32}))
            [first] = sorted(ws.glob('block-h-reading-*.json'))
            self.assertEqual(json.loads(first.read_text())['retry_at_height'], 406)
            self.run_block_h(ws, FakeChain(tip=403, base=base))           # the explorers agree, but too soon
            second = json.loads(sorted(ws.glob('block-h-reading-*.json'))[1].read_text())
            self.assertEqual((second['state'], second['not_before_height']), ('wait', 406))
            self.assertFalse((ws / 'block-h.json').exists())
            self.run_block_h(ws, FakeChain(tip=406, base=base))
            self.assertEqual(json.loads((ws / 'block-h.json').read_text())['H'], height)
            with self.assertRaises(SystemExit):
                self.run_block_h(ws, FakeChain(tip=406, base=base))       # the block is named once

    def test_read_block_h_waits_below_the_recorded_height(self):
        base = 1_800_000_000
        created = datetime.datetime.fromtimestamp(base + 60000, datetime.timezone.utc).isoformat()
        record = seed.read_block_h(FakeChain(tip=400, base=base), created, not_before_height=401)
        self.assertEqual(record['state'], 'wait')
        self.assertEqual(seed.read_block_h(FakeChain(tip=401, base=base), created, not_before_height=401)['state'],
                         'ready')


# ---------------------------------------------------------------------------------------------------------------
# Fix 4: admission holds on a malformed or unauthorised request, retries faults, and fails only on a refusal of the
# account itself.
# ---------------------------------------------------------------------------------------------------------------

class AccountReadingTests(unittest.TestCase):
    def test_what_is_a_refusal_of_the_account(self):
        for args in ((402,), (403,), (None, 'billing_error'), (None, 'permission_error'), (429, None, 'insufficient_quota')):
            self.assertTrue(parse.account_refusal(*args), args)
        for args in ((400,), (401,), (404,), (429,), (500,), (None, 'invalid_request_error'), (None, 'overloaded_error')):
            self.assertFalse(parse.account_refusal(*args), args)
        billing = parse.anthropic_result(errored('a', 'billing_error'))
        malformed = parse.anthropic_result(errored('a', 'invalid_request_error'))
        self.assertEqual((billing['class'], billing['account']), (parse.REJECTED, True))
        self.assertEqual((malformed['class'], malformed['account']), (parse.REJECTED, False))
        quota = parse.openai_result({'custom_id': 'b', 'response': {'status_code': 429, 'body': {
            'error': {'type': 'insufficient_quota', 'code': 'insufficient_quota'}}}, 'error': None})
        self.assertEqual((quota['class'], quota['account']), (parse.REJECTED, True))
        rate = parse.openai_result({'custom_id': 'b', 'response': {'status_code': 429, 'body': {}}, 'error': None})
        self.assertEqual((rate['class'], rate['account']), (parse.FAULT, False))


class CalibratorAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        bank.write_bank(support.small_bank(), self.ws / 'bank')
        os.environ['DEEPSEEK_API_KEY'] = PLACEHOLDER
        os.environ['GEMINI_API_KEY'] = PLACEHOLDER
        self.sleeps = []

    def tearDown(self):
        os.environ.pop('DEEPSEEK_API_KEY', None)
        os.environ.pop('GEMINI_API_KEY', None)
        self.tmp.cleanup()

    def admit(self, engine, opener):
        def journal_and_client(ws, live):
            record = deviations.Record(ws)
            j = journal.Journal(ws)
            client = ps.Client(ws, cli.sync_config(), live=True, ledger=j.ledger, on_event=record, opener=opener,
                               sleep=self.sleeps.append, clock=SATURDAY)
            return j, client, record
        with mock.patch.object(cli.gate, 'require', no_gate), mock.patch.object(cli, '_journal_and_client',
                                                                              journal_and_client):
            cli.cmd_admit_calibrator(ns(workspace=str(self.ws), engine=engine, live=True))

    def record(self, engine):
        path = self.ws / 'calibrator' / ('admission-%s.json' % engine)
        return json.loads(path.read_text()) if path.exists() else None

    def holds(self):
        j = journal.Journal(self.ws)
        try:
            return j.ledger.holds()
        finally:
            j.close()

    def release(self, rows):
        with (self.ws / 'private' / 'recovery_log.jsonl').open('a') as f:
            for row in rows:
                f.write(json.dumps({'utc': '2026-11-01T12:00:00+00:00', 'request_id': row,
                                    'cause': 'a synthetic malformed request, repaired', 'action': 'reissue',
                                    'reconciled_charge_usd': 0.0, 'written_without_reading_any_score': True}) + '\n')

    def test_a_refusal_of_the_account_fails_and_the_alternate_takes_the_role(self):
        self.admit('C', RuleOpener(lambda n: 402, b'{"error":{"message":"Insufficient Balance"}}'))
        self.assertFalse(self.record('C')['admitted'])
        self.assertIn('refused the account', self.record('C')['reasons'][0])
        self.assertEqual(self.holds(), [])                         # no hold of the calibrator's budget key
        with self.assertRaises(SystemExit):
            self.admit('C', RuleOpener(lambda n: gemini_reply('ACCEPT')))   # decided once
        self.admit('C-alt', RuleOpener(lambda n: gemini_reply('ACCEPT')))
        self.assertTrue(self.record('C-alt')['admitted'], self.record('C-alt')['reasons'])

    def test_a_malformed_or_unauthorised_request_holds_and_resumes(self):
        for status, body in ((400, b'{"error":{"type":"invalid_request_error"}}'), (401, b'{"error":{"type":"x"}}')):
            with self.assertRaises(SystemExit) as caught:
                self.admit('C', RuleOpener(lambda n, s=status: s, body))
            self.assertIn('HOLD', str(caught.exception))
            self.assertIsNone(self.record('C'))
            held = self.holds()
            self.assertTrue(held)
            self.release(held)
        self.admit('C', RuleOpener(lambda n: reply('ACCEPT')))
        self.assertTrue(self.record('C')['admitted'], self.record('C')['reasons'])

    def test_a_fault_is_retried_then_held_never_counted(self):
        with self.assertRaises(SystemExit) as caught:
            self.admit('C', RuleOpener(lambda n: 503))
        self.assertIn('HOLD', str(caught.exception))
        self.assertIsNone(self.record('C'))
        self.assertEqual(sorted(set(self.sleeps)), [30.0, 120.0, 600.0])
        self.assertIn('transport_hold', [e['kind'] for e in deviations.Record(self.ws).read()])


class PanelAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bank, self.sets = small_sets()
        self.items = {i['item_id']: i for _, i in bank.all_items(self.bank)}
        self.tier_items = self.bank['files']['public-admission-tier2']
        self.journal = journal.Journal(self.root)
        self.sleeps, self.events = [], []

    def tearDown(self):
        self.journal.close()
        self.tmp.cleanup()

    def collector(self, rule, api=None):
        api = api or FakeAPI(rule)
        return batches.Collector(self.root, 'H', api, self.journal, self.items, sleep=self.sleeps.append,
                                 on_event=self.events.append)

    def release(self, c):
        with (self.root / 'private' / 'recovery_log.jsonl').open('a') as f:
            for hold in c.state['holds']:
                f.write(json.dumps({'utc': '2026-11-01T12:00:00+00:00', 'request_id': hold['row'],
                                    'cause': 'a synthetic hold', 'action': 'reissue', 'reconciled_charge_usd': 0.0,
                                    'written_without_reading_any_score': True}) + '\n')

    def test_faults_are_retried_and_never_counted(self):
        c = self.collector(lambda cid, body, n: {'custom_id': cid, 'result': FAULT} if n <= 2 else succeeded(cid, 'ACCEPT'))
        records = c.admit(self.tier_items)
        result = admission.evaluate('H', records)
        self.assertTrue(result['admitted'], result['reasons'])
        self.assertEqual(self.sleeps, [30, 120])
        self.assertTrue(all(a['usable'] for r in records for a in r['attempts']))
        retries = [e for e in self.events if e['kind'] == 'retry']
        self.assertTrue(retries and all(e['block'] == 'admission' and e['request'].startswith('admission|')
                                        for e in retries))

    def test_a_fault_after_three_retries_holds_then_resumes(self):
        c = self.collector(lambda cid, body, n: {'custom_id': cid, 'result': FAULT})
        with self.assertRaises(ProviderHeld) as caught:
            c.admit(self.tier_items)
        self.assertNotIsInstance(caught.exception, ps.AccountRefused)
        self.assertEqual(self.sleeps, [30, 120, 600])
        self.assertEqual(len(c.state['holds']), 1)
        with self.assertRaises(ProviderHeld):                      # held until a recovery entry releases it
            self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT')).admit(self.tier_items)
        self.release(c)
        records = self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT')).admit(self.tier_items)
        self.assertTrue(admission.evaluate('H', records)['admitted'])

    def test_a_rejected_request_holds_at_once_then_resumes(self):
        rejecting = {'on': True}

        def rule(cid, body, n):
            if rejecting['on'] and int(cid[:2], 16) % 5 == 0:
                return errored(cid, 'invalid_request_error')
            return succeeded(cid, 'ACCEPT')
        with self.assertRaises(ProviderHeld):
            self.collector(rule).admit(self.tier_items)
        self.assertEqual(self.sleeps, [])
        self.assertIn('hold', [e['kind'] for e in self.events])
        c = self.collector(rule)
        self.release(c)
        rejecting['on'] = False
        self.assertTrue(admission.evaluate('H', c.admit(self.tier_items))['admitted'])

    def test_only_a_refusal_of_the_account_fails_admission(self):
        c = self.collector(lambda cid, body, n: errored(cid, 'billing_error'))
        with self.assertRaises(ps.AccountRefused):
            c.admit(self.tier_items)
        with self.assertRaises(ps.AccountRefused):                 # decided once
            self.collector(lambda cid, body, n: succeeded(cid, 'ACCEPT')).admit(self.tier_items)
        self.assertIn('stop', [e['kind'] for e in self.events])

    def test_a_refused_batch(self):
        class Refusing(FakeAPI):
            def __init__(self, status, body):
                super().__init__(lambda *a: None)
                self.status, self.body = status, body

            def submit(self, entries):
                batches._check(self.status, self.body, 'create a Message Batch')
        cases = ((402, b'{"error":{"type":"billing_error"}}', ps.AccountRefused),
                 (400, b'{"error":{"type":"invalid_request_error"}}', ProviderHeld),
                 (401, b'{"error":{"type":"authentication_error"}}', ProviderHeld))
        for status, body, expected in cases:
            with tempfile.TemporaryDirectory() as tmp:
                j = journal.Journal(tmp)
                try:
                    c = batches.Collector(tmp, 'H', Refusing(status, body), j, self.items, sleep=self.sleeps.append)
                    with self.assertRaises(expected) as caught:
                        c.admit(self.tier_items)
                    if expected is ProviderHeld:
                        self.assertNotIsInstance(caught.exception, ps.AccountRefused)
                        self.assertEqual(len(c.state['holds']), 1)
                finally:
                    j.close()

    def test_the_command_writes_a_verdict_only_on_a_refusal_of_the_account(self):
        class Journal:
            def close(self):
                pass

        for raised, written in ((ps.AccountRefused('refused'), True), (ProviderHeld('held'), False)):
            class Refused:
                def admit(self, items, raised=raised):
                    raise raised
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp)
                bank.write_bank(support.small_bank(), ws / 'bank')
                (ws / 'calibration.json').write_text(json.dumps({'tier': 2}))
                args = ns(workspace=tmp, engine='H', live=True, identities=None)
                with mock.patch.object(cli.gate, 'require', no_gate), \
                        mock.patch.object(cli, '_collector', lambda *a: (Journal(), Refused())):
                    if written:
                        cli.cmd_admit_panel(args)
                        self.assertFalse(json.loads((ws / 'admission-H.json').read_text())['admitted'])
                        with self.assertRaises(SystemExit):
                            cli.cmd_admit_panel(args)
                    else:
                        with self.assertRaises(SystemExit) as caught:
                            cli.cmd_admit_panel(args)
                        self.assertIn('HOLD', str(caught.exception))
                        self.assertFalse((ws / 'admission-H.json').exists())


# ---------------------------------------------------------------------------------------------------------------
# Fix 5: the four attributes, the deviation counts by engine, procedure, set and block, and tokens, attempts, holds
# and spend (the analysis's own printing is in test_analysis).
# ---------------------------------------------------------------------------------------------------------------

class DeviationCountTests(unittest.TestCase):
    def test_counts_by_engine_procedure_set_and_block(self):
        sets = {'F_planted': ['u82-f'], 'F_sound': ['u82-fs'], 'G_planted': ['u82-g'], 'G_sound': [],
                'control': ['u82-c']}
        with tempfile.TemporaryDirectory() as tmp:
            record = deviations.Record(tmp)
            for event in ({'kind': 'retry', 'engine': 'H', 'block': 2, 'request': 'H-R2|F|u82-g'},
                          {'kind': 'reask', 'engine': 'L', 'block': 3, 'request': 'L-R1|F|u82-c'},
                          {'kind': 'carry', 'engine': 'L', 'block': 1, 'request': 'L-R3|R|u82-f'},
                          {'kind': 'missing', 'engine': 'H', 'block': 'after the closing block',
                           'request': 'H-R1|D2|u82-d'},
                          {'kind': 'retry', 'engine': 'H', 'block': 'admission', 'request': 'admission|H-R3|A|u82-a'},
                          {'kind': 'reask', 'engine': 'C', 'request': 'c1-tier2|u82-x|R2'},
                          {'kind': 'retry', 'engine': 'C', 'slot': 'c2-move1/u82-y/R3/ask1#attempt2'},
                          {'kind': 'hold', 'engine': 'C-scale', 'slot': 'scaling/H'},
                          {'kind': 'round_submitted', 'engine': 'H', 'block': 1, 'round': 'block1'}):
                record.append(event)
            counts = record.counts(sets)
        self.assertEqual(counts, {
            'carry|L|R3|replicate|1': 1, 'hold|C-scale|-|scaling|-': 1, 'missing|H|R1|drift|after the closing block': 1,
            'reask|C|R2|C1|-': 1, 'reask|L|R1|control|3': 1, 'retry|C|R3|C2|-': 1, 'retry|H|R2|G|2': 1,
            'retry|H|R3|admission|admission': 1, 'round_submitted|H|-|-|1': 1})

    def test_the_collector_writes_its_block_and_request(self):
        b, sets = small_sets()
        items = {i['item_id']: i for _, i in bank.all_items(b)}
        with tempfile.TemporaryDirectory() as tmp:
            j = journal.Journal(tmp)
            try:
                record = deviations.Record(tmp)
                rule = lambda cid, body, n: {'custom_id': cid, 'result': FAULT} if n == 1 else succeeded(cid, 'ACCEPT')
                c = batches.Collector(tmp, 'H', FakeAPI(rule), j, items, sleep=lambda s: None, on_event=record)
                c.register(blocks.engine_plan(sets, 'H', bytes.fromhex(b['seed_hex'])))
                c.run_block(1)
            finally:
                j.close()
            events = record.read()
            counts = record.counts(sets)
        self.assertTrue(all(e.get('block') == 1 for e in events))
        retried = [e for e in events if e['kind'] == 'retry']
        self.assertTrue(retried and all(e['request'].split('|')[0] in config.CORRECTORS for e in retried))
        self.assertTrue(any(k.startswith('retry|H|R') and k.endswith('|1') and k.split('|')[3] in ('F', 'G', 'control',
                                                                                                    'replicate', 'drift')
                            for k in counts))


class AnalysisInputTests(unittest.TestCase):
    def test_the_attributes_need_every_admitted_engines_scaling_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / 'calibrator').mkdir()
            (ws / 'calibrator' / 'admission-C.json').write_text(json.dumps({'admitted': True}))
            (ws / 'scaling' / 'C').mkdir(parents=True)
            (ws / 'scaling' / 'C' / 'H.json').write_text(json.dumps({'read_utc': '2026-11-18T10:00:00+00:00',
                                                                     'page_sha256': 'a' * 64,
                                                                     'class': {'printed': 'class 1'}}))
            (ws / 'admission-L.json').write_text(json.dumps({'admitted': True, 'recorded_model': 'gpt-6-luna-x'}))
            with self.assertRaises(SystemExit):
                cli.attributes_of(ws, {'H': {'admitted': True}, 'L': {'admitted': True}})
            out = cli.attributes_of(ws, {'H': {'admitted': True}, 'L': {'admitted': False}})
        self.assertEqual((out['H-R3']['scaling_class'], out['H-R3']['provenance_read_utc'], out['H-R3']['lineage']),
                         ('class 1', '2026-11-18T10:00:00+00:00', 'Claude, Anthropic'))
        self.assertEqual((out['L-R1']['scaling_class'], out['L-R1']['recorded_model']), (None, 'gpt-6-luna-x'))

    def test_tokens_attempts_holds_and_spend(self):
        b, sets = small_sets()
        items = {i['item_id']: i for _, i in bank.all_items(b)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            j = journal.Journal(root)
            try:
                c = batches.Collector(root, 'L', OpenAIFake(lambda cid, body, n: openai_line(cid, 'ACCEPT')), j, items,
                                      sleep=lambda s: None)
                c.set_recorded_model('gpt-6-luna-x')
                c.register(blocks.engine_plan(sets, 'L', bytes.fromhex(b['seed_hex'])))
                c.run_block(1)
            finally:
                j.close()
            call = root / 'private' / 'calls' / 'row1'
            call.mkdir(parents=True)
            (call / 'result.json').write_text(json.dumps({'engine': 'C', 'status': 'ok', 'journal_charge_usd': 0.0005,
                                                          'input_tokens': 1000, 'output_tokens': 430,
                                                          'reasoning_tokens': 400}))
            out = cli.accounting(root, {'L': c})
        replies = sum(1 for r in c.state['requests'].values() for a in r['attempts'] if a.get('class') == parse.REPLY)
        self.assertEqual(out['engines']['L']['tokens']['input'], 1000 * replies)
        self.assertEqual(out['engines']['L']['attempts']['replies'], replies)
        self.assertEqual(out['luna_cache_write_bound_usd'], journal.cache_write_bound_usd(1000 * replies))
        self.assertAlmostEqual(out['journal']['settled_usd_by_budget_key']['openai-panel-L'],
                               c.state['rounds']['block1']['charge_usd'], places=6)
        self.assertEqual((out['calibrator']['C']['attempts'], out['calibrator']['C']['tokens']['reasoning']), (1, 400))
        self.assertEqual(out['engines']['L']['holds'], {'recorded': 0, 'released': 0})


# ---------------------------------------------------------------------------------------------------------------
# Fix 8: section 4.6, items (c) to (f).
# ---------------------------------------------------------------------------------------------------------------

REVISIONS = [
    {'id': '6acfb33c262d9497ae8be840', 'reviews_state': 'approved', 'date_submitted': '2026-10-15T11:14:28.531534',
     'date_modified': '2026-10-15T11:14:36.012862', 'is_original_response': False,
     'revision_justification': 'This update registers version 1.103. Unlike the update of 13 September 2026, it adds '
                               'commitments.'},
    {'id': '6aa648e18e966c5d8c3666ad', 'reviews_state': 'approved', 'date_submitted': '2026-09-13T07:24:17.402287',
     'date_modified': '2026-09-13T07:24:29.147955', 'is_original_response': False,
     'revision_justification': 'This update corrects the text of version 1.100 and registers no new commitment.'},
    {'id': '6a9ff49169886b03b34fd8f0', 'reviews_state': 'approved', 'date_submitted': None,
     'date_modified': '2026-09-11T05:02:43.263760', 'is_original_response': True, 'revision_justification': ''},
]


def record_of(identifier):
    return {'identifier': identifier, 'date_registered': '2026-10-27T10:00:00' if identifier == 'jufg4'
            else '2026-09-08T11:42:09', 'public': True, 'pending_registration_approval': False,
            'pending_embargo_approval': False, 'pending_withdrawal': False, 'withdrawn': False, 'archiving': False,
            'title': 'a title', 'registered_from': 'cd42b' if identifier == 'jufg4' else 'abcde',
            'response_sha256': 'f' * 64}


class AttestationTests(unittest.TestCase):
    def attest(self, tmp, revisions, shown):
        return gate.attest(tmp, record_of=record_of, revisions_of=lambda i: (revisions, [{'url': 'u', 'sha256': 's'}]),
                           confirm=lambda _: 'yes', show=shown.append)

    def test_the_approved_revision_is_shown_and_recorded(self):
        shown = []
        with tempfile.TemporaryDirectory() as tmp:
            record = self.attest(tmp, REVISIONS, shown)
        self.assertIn('  its approved revision 6acfb33c262d9497ae8be840, submitted 2026-10-15T11:14:28.531534: This '
                      'update registers version 1.103.', shown)
        self.assertEqual((record['theory_revision_id'], record['theory_version'], record['theory_revision_date_submitted']),
                         ('6acfb33c262d9497ae8be840', '1.103', '2026-10-15T11:14:28.531534'))

    def test_no_attestation_without_the_approved_revision(self):
        pending = [dict(REVISIONS[0], reviews_state='in_progress')] + REVISIONS[1:]
        for revisions in (REVISIONS[1:], pending):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError):
                    self.attest(tmp, revisions, [])
                self.assertFalse((Path(tmp) / gate.ATTESTATION).exists())

    def test_the_revisions_are_read_page_by_page(self):
        first = gate.OSF_API + 'registrations/p8ckq/schema_responses/'
        second = first + '?page=2'

        def item(r):
            return {'id': r['id'], 'attributes': {k: v for k, v in r.items() if k != 'id'}}
        pages = {first: ({'data': [item(r) for r in REVISIONS[:2]], 'links': {'next': second}}, 'sha-1'),
                 second: ({'data': [item(REVISIONS[2])], 'links': {'next': None}}, 'sha-2')}
        revisions, reads = gate.theory_revisions('p8ckq', get=pages.__getitem__)
        self.assertEqual([r['id'] for r in revisions], [r['id'] for r in REVISIONS])
        self.assertEqual([r['sha256'] for r in reads], ['sha-1', 'sha-2'])
        self.assertEqual([r['id'] for r in gate.version_revisions(revisions)], ['6acfb33c262d9497ae8be840'])


class GateEventTests(unittest.TestCase):
    def test_every_gate_problem_writes_an_event(self):
        b, sets = small_sets()
        items = {i['item_id']: i for _, i in bank.all_items(b)}
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            c = batches.Collector(tmp, 'H', None, None, items, on_event=events.append)
            c.register(blocks.engine_plan(sets, 'H', bytes.fromhex(b['seed_hex'])))
            first, second = list(c.state['requests'])[:2]
            ids = []
            for key in (first, second):
                r = c.state['requests'][key]
                cid = rq.custom_id(c.body_for(r['reviewer'], r['item_id']), r['tag'], r['attempt'])
                c.state['sent'][cid] = key
                ids.append(cid)
            c.state['requests'][second]['body_sha256'] = '0' * 64      # its reply no longer answers its body's hash
            results = [parse.anthropic_result(succeeded(cid, 'ACCEPT')) for cid in ids]
            c._read(results, {ids[1]})                                  # the first was sent in another batch
        problems = [(e['problem'], e['request']) for e in events if e['kind'] == 'gate']
        self.assertEqual(problems, [('answered from another batch', first),
                                    ('does not answer the hash of its body', second)])
        self.assertEqual(len(c.state['gate_problems']), 2)


class ScalingPageTests(unittest.TestCase):
    def test_the_content_type_is_the_one_the_page_is_served_with(self):
        page = b'Claude Haiku 5.5 is a fixed model.\nIts behaviour does not change between releases.\n'
        sheet = {'q1_strength_varies_at_all': {'value': False,
                                               'quote': 'Its behaviour does not change between releases.'}}
        for key in ('q2_varies_with_capability_of_target', 'q3_varies_with_own_prior_corrections',
                    'q4_accumulates_on_same_substrate', 'q5_updated_during_operation_without_human_gate', 'deployed'):
            sheet[key] = {'value': None, 'quote': ''}
        seen, real_prepare = {}, cli.scaling.prepare

        def spy(engine, data, content_type):
            seen['content_type'] = content_type
            return real_prepare(engine, data, content_type)

        class Client:
            def call(self, slot, engine, role, system, user):
                seen['engine'] = engine
                return {'text': json.dumps(sheet), 'returned_model': 'deepseek-flash'}

            def close(self):
                pass

        class Journal:
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp:
            args = ns(workspace=tmp, engine='H', live=True, page_file=None, content_type='text/html; charset=utf-8')
            with mock.patch.object(cli.gate, 'require', no_gate), \
                    mock.patch.object(cli, 'live_page', lambda url: (page, 'text/plain; charset=utf-8')), \
                    mock.patch.object(cli, '_calibrator_engine', lambda ws: 'C'), \
                    mock.patch.object(cli, '_journal_and_client', lambda ws, live: (Journal(), Client(), None)), \
                    mock.patch.object(cli.scaling, 'prepare', spy):
                cli.cmd_scaling(args)
            out = json.loads((Path(tmp) / 'scaling' / 'C' / 'H.json').read_text())
        self.assertEqual(seen, {'content_type': 'text/plain; charset=utf-8', 'engine': 'C-scale'})
        self.assertEqual((out['content_type'], out['content_type_from'], out['class']['printed']),
                         ('text/plain; charset=utf-8', 'the page as served', 'class 1'))


class IdentityListTests(unittest.TestCase):
    def test_the_list_carries_api_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / 'good.json'
            good.write_text(json.dumps({'source': 'the record', 'identities': ['gpt-6-luna', 'DeepSeek-V4.1-Flash-1017']}))
            names, _, source = admission.load_identities(good)
            self.assertEqual((names, source), ({'gpt-6-luna', 'deepseek-v4.1-flash-1017'}, 'the record'))
            for bad in (['GPT-6 Luna'], ['gpt-6-luna', ''], [7]):
                path = Path(tmp) / 'bad.json'
                path.write_text(json.dumps({'source': 'the record', 'identities': bad}))
                with self.assertRaises(ValueError):
                    admission.load_identities(path)


class SpendBoundTests(unittest.TestCase):
    def test_the_bound_beside_lunas_spend(self):
        self.assertAlmostEqual(journal.cache_write_bound_usd(2000000), 0.15, places=9)
        self.assertEqual(journal.cache_write_bound_usd(0), 0.0)


if __name__ == '__main__':
    unittest.main()
