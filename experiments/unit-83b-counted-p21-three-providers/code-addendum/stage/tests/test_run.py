"""The whole command sequence end to end (344-55, steps 5 to 8, the looks and the report), with every outside interface
stood in: OSF's public interface and the component's deposits, the two explorers, the three providers' HTTP interfaces
(Claude Sonnet 5.5 by its batch interface), all answering from a stated world in memory. The real client, batch runner,
collectors, analysis and report run; nothing reads a key or opens a network address. The code's own tests (step 4)
are this runner itself, so the step is marked done here; the author's pre-flight is his act, so its record is written
here as he would leave it."""
import datetime
import hashlib
import json

from p21base.common import load, save
from p21b import analysis, gate, lane, seed

from support83b import (FakeClock, Opener, World, anthropic_body, deepseek_body, keys, openai_body, small_config,
                        synthetic_workspace, temp_root)
from test_batches import BatchAPI
from test_gate import Registry
from test_seed import Chain, two

UTC = datetime.timezone.utc
ADDENDUM = '2026-11-10T12:00:00.000000'


class Store:
    """The component's storage for deposits: an upload is kept by its bytes and read back by its address."""

    def __init__(self):
        self.files = {}

    def request(self, url, token, data=None, method='GET'):
        if method == 'PUT':
            sha = hashlib.sha256(data).hexdigest()
            self.files[sha] = data
            return json.dumps({'data': {'links': {'download': 'mem://' + sha}}}).encode()
        if url.startswith('mem://'):
            return self.files[url[6:]]
        return json.dumps({'data': [], 'links': {'next': None}}).encode()


class Providers:
    """The three providers' interfaces answering from one world; each reply's chances keyed by the request's text and
    how often that text was asked."""

    def __init__(self, world):
        self.world = world
        self.seen = {}

    def text(self, system, user):
        key = hashlib.sha256((system + '|' + user).encode()).hexdigest()
        self.seen[key] = self.seen.get(key, 0) + 1
        return self.world.reply('%s/%d' % (key, self.seen[key]), system, user)[0] or 'Checked.\nACCEPT'

    def answer(self, url, body):
        if 'openai.com' in url:
            return 200, json.dumps(openai_body(self.text(body['instructions'], body['input'][0]['content']))).encode(), {}
        if 'anthropic.com' in url:
            text = self.text(body['system'][0]['text'], body['messages'][0]['content'])
            return 200, json.dumps(anthropic_body(text)).encode(), {}
        if 'deepseek.com' in url:
            text = self.text(body['messages'][0]['content'], body['messages'][1]['content'])
            return 200, json.dumps(deepseek_body(text)).encode(), {}
        raise KeyError(url)

    def batch(self, cid, params, n):
        text = self.text(params['system'][0]['text'], params['messages'][0]['content'])
        return {'type': 'succeeded', 'message': anthropic_body(text, tier='batch')}


def run_config():
    config = small_config()
    config['bank'] = {'tier': 3, 'pairs': 40, 'max_sequence': 4}
    return config


def driver(session, providers, store, registry, fetch):
    """Every step of `run`, in its order, with the stand-ins given to the steps that reach outside."""
    calls = {'bank': lambda: lane.step_bank(session, record_of=registry.record_of, get=registry.get, fetch=fetch,
                                            deposit_request=store.request),
             'freeze': lambda: lane.step_freeze(session, deposit_request=store.request)}
    for step in lane.STEPS:
        if step in lane.read_state(session.root)['done']:
            continue
        (calls.get(step) or (lambda: lane.STEP_FUNCTIONS[step](session)))()
        if step == 'bank':
            # The world learns each required entry of the bank the run drew, as Unit 83's tests' world did.
            from p21lane import forms, generate
            from p21lane import seal as u83seal
            for engine in session.config['engine_order']:
                for pair in u83seal.load_bank(session.root, 3, engine)['pairs']:
                    for case in pair['cases']:
                        providers.world.required[forms.case_text(case)] = forms.line(forms.required(case))


class Withdrawn(Registry):
    """The registry's record as read first, then a later read with one field changed (D7)."""

    def __init__(self, manifest_sha, change):
        super().__init__(manifest_sha)
        self.change = change
        self.reads = 0

    def record_of(self, identifier):
        self.reads += 1
        record = super().record_of(identifier)
        if self.reads > 1:
            record.update(self.change)
        return record


def test_the_bank_step_reads_the_registry_record_again_before_the_draw():
    """D7 (T4-research, 9 November 2026): the confirmation is written when the bank step first runs, which may be a day
    or more before block H exists; 344-55, step 5, reads the record at the bank step and refuses otherwise. A record
    withdrawn, or read with another date registered, before the draw refuses it, and no bank is drawn; an identical
    record keeps the author's confirmation and is recorded in the commitment."""
    config = run_config()
    import os
    saved = gate.require_code, gate.manifest_sha256, gate.manifest_path
    manifest = temp_root('p21b-manifest-') / gate.MANIFEST
    manifest.write_text(json.dumps({'study_id': config['study_id'], 'files': {}}) + '\n')
    gate.require_code = lambda workspace=None, root=None: True
    gate.manifest_sha256 = lambda root=None: 'a' * 64
    gate.manifest_path = lambda root=None: manifest
    os.environ['OSF_COMPONENT_TOKEN'] = 'not-a-key'
    try:
        start = int(seed.addendum_seconds(ADDENDUM))
        chain = Chain(300, start - 600 * 100)
        for change in ({'withdrawn': True}, {'date_registered': '2026-11-08T09:00:00.000000'},
                       {'pending_withdrawal': True}):
            root = temp_root('p21b-reread-')
            state = lane.read_state(root)
            state['done']['tests'] = {'status': 'done', 'utc': 'by the test runner', 'detail': None}
            lane.write_state(root, state)
            registry = Withdrawn('a' * 64, change)
            session = lane.Session(root, config, ask=lambda q: 'yes', show=lambda *a: None)
            try:
                lane.step_bank(session, record_of=registry.record_of, get=registry.get, fetch=two(chain, chain),
                               deposit_request=Store().request)
            except lane.LaneStop as stop:
                assert stop.step == 'bank' and 'refuses the draw' in str(stop)
            else:
                raise AssertionError('the bank was drawn on a record that changed after the confirmation: %r' % change)
            assert registry.reads == 2 and (root / gate.CONFIRMATION).exists()
            assert not (root / 'bank_commitment.json').exists() and not (root / 'bank').exists()
        root = temp_root('p21b-reread-')
        state = lane.read_state(root)
        state['done']['tests'] = {'status': 'done', 'utc': 'by the test runner', 'detail': None}
        lane.write_state(root, state)
        registry = Withdrawn('a' * 64, {})
        session = lane.Session(root, config, ask=lambda q: 'yes', show=lambda *a: None)
        lane.step_bank(session, record_of=registry.record_of, get=registry.get, fetch=two(chain, chain),
                       deposit_request=Store().request)
        again = load(root / 'bank_commitment.json')['derivation']['registration_read_again_at_the_draw']
        assert registry.reads == 2 and again['date_registered'] == '2026-11-07T16:03:39.583778'
        assert again['identifier'] == '4hk32' and again['registered_from'] == 'jnyq4'
    finally:
        gate.require_code, gate.manifest_sha256, gate.manifest_path = saved
        os.environ.pop('OSF_COMPONENT_TOKEN', None)


def test_the_whole_sequence_runs_from_the_bank_step_to_the_report():
    config = run_config()
    root = temp_root('p21b-run-')
    keys()
    import os
    os.environ['OSF_COMPONENT_TOKEN'] = 'not-a-key'
    saved = gate.require_code, gate.manifest_sha256, gate.manifest_path
    manifest = temp_root('p21b-manifest-') / gate.MANIFEST
    manifest.write_text(json.dumps({'study_id': config['study_id'], 'files': {}}) + '\n')
    gate.require_code = lambda workspace=None, root=None: True
    gate.manifest_sha256 = lambda root=None: 'a' * 64
    gate.manifest_path = lambda root=None: manifest
    try:
        _, required, _ = synthetic_workspace(config)
        world = World(required, unusable=0.01)
        providers = Providers(world)
        store = Store()
        registry = Registry('a' * 64)
        start = int(seed.addendum_seconds(ADDENDUM))
        chain = Chain(300, start - 600 * 100)
        clock = FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
        api = BatchAPI(providers.batch)
        state = lane.read_state(root)
        state['done']['tests'] = {'status': 'done', 'utc': 'by the test runner', 'detail': None}
        lane.write_state(root, state)
        shown = []
        session = lane.Session(root, config, ask=lambda q: 'yes' if 'Type yes' in q else 'none', show=shown.append,
                               http=api, opener=Opener(providers.answer), clock=clock, sleep=clock.sleep)
        stamp = '20261205T115000Z'
        save(root / 'preflight' / ('readback-%s.json' % stamp),
             {'utc': '2026-12-05T11:50:00+00:00', 'passed': True, 'registry_ok': True,
              'caps_usd': {e: config['engines'][e]['cap_usd'] for e in config['engines']}})
        original_current = lane.preflight.current
        lane.preflight.current = lambda root, at=None: True
        try:
            driver(session, providers, store, registry, two(chain, chain))
        finally:
            lane.preflight.current = original_current
            session.close()
    finally:
        gate.require_code, gate.manifest_sha256, gate.manifest_path = saved
        os.environ.pop('OSF_COMPONENT_TOKEN', None)
    state = lane.read_state(root)
    assert all(step in state['done'] for step in lane.STEPS), state['done']
    commitment = load(root / 'bank_commitment.json')
    assert commitment['derivation']['block_h'] == 244 and commitment['derivation']['addendum_time'] == ADDENDUM
    assert load(root / 'commitment_deposit.json')['commitment']['bank_commitment.json']['sha256'] == \
        hashlib.sha256((root / 'bank_commitment.json').read_bytes()).hexdigest()
    receipt = load(root / 'admission' / 'admission_receipt.json')
    assert receipt['enough_engines'], receipt
    assert 'reference' in receipt['engines']['claude-sonnet-5-5']
    assert load(root / 'freeze_deposit.json')['freeze_sha256']
    final = load(root / 'looks' / (state['final_look'] + '.json'))
    assert final['mark'] in (analysis.SUPPORTED, analysis.REFUTED, analysis.INCONCLUSIVE, analysis.NOT_EVALUABLE)
    first = [line for line in shown if line.startswith('FIRST LOOK')]
    assert len(first) == 1 and state['look1_sha256'] in first[0]
    report = (root / 'report' / 'REPORT.md').read_text('utf-8')
    assert 'Domain: counted, exact comparison on a frozen, sealed suite; no judged term.' in report
    assert 'DeepSeek-V4.1-Flash-1017' in report and 'pinned snapshot' in report
    assert api.posts and all(len(p['requests']) <= 2 * 2 * 5 + 18 for p in api.posts if 'admit' not in json.dumps(p)[:200])
