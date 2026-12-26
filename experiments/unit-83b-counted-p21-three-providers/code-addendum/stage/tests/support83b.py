"""Shared helpers of the code's own tests (not a test module): small test configurations, synthetic workspaces, a
stated world that answers every role, stand-ins for the providers' HTTP interfaces, the registry and the explorers.
Every value here is synthetic; nothing reads a key, calls a provider or opens a network address."""
import copy
import datetime
import hashlib
import io
import json
import re
import tempfile
import urllib.error
from pathlib import Path

from p21base.common import file_sha, save
from p21lane import forms, generate, schedule
from p21lane import seal as u83seal

from p21b import bank, cfg, seed

STAGE = Path(__file__).resolve().parents[1]
ENGINES = ['gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash']
OSF_ID, WHEN = 'zzzzz', '2026-11-07T16:03:39.583778'
H_HASH = '00000000000000000001a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f7'


def load_config(**changes):
    config = copy.deepcopy(cfg.load_config(STAGE))
    for key, value in changes.items():
        config[key] = value
    return config


def small_config():
    """A test copy of the configuration at small sizes; the rules are the registered ones."""
    config = load_config()
    config['looks'] = {'sizes': [4, 8], 'second_most': 12, 'second_step': 2, 'levels': [0.995, 0.955],
                       'gates': [0.00206, 0.00264], 'sign_flip_alpha': [0.0025, 0.0225]}
    config['segment_pairs'] = 2
    config['first_look_control_pairs'] = 4
    config['anchor_every_pairs'] = 2
    config['bank'] = {'tier': 3, 'pairs': 12, 'max_sequence': 4}
    config['bootstrap'] = {'resamples': 200}
    config['sign_flip'] = {'flips': 2000}
    config['admission'] = dict(config['admission'], verdict_items=10, verdict_pass=9, corrector_items=5, corrector_pass=4,
                               reference_verdict_items=10, reference_corrector_items=5, refusal_screen_most=3)
    return config


def temp_root(prefix='p21b-test-'):
    return Path(tempfile.mkdtemp(prefix=prefix))


def seed_bytes(config, counter=0):
    return seed.bank_seed(config, OSF_ID, WHEN, H_HASH, counter)


def synthetic_workspace(config, engines=ENGINES):
    """Banks, schedules and sealed answers as the bank step writes them, from a synthetic seed, with a commitment whose
    derivation the analysis can check, and Unit 83's public sets; no registry or explorer is read."""
    root = temp_root('p21b-workspace-')
    s = seed_bytes(config)
    n = config['bank']['pairs']
    oracle = generate._load_oracle()
    answers, required_by_text = {}, {}
    for engine in engines:
        b = generate.make_bank(s, 3, engine, n)
        plan = schedule.make(engine, n, b, s)
        save(bank.bank_path(root, engine), generate.bank_to_json(b))
        save(bank.schedule_path(root, engine), plan)
        for pair in b['pairs']:
            for case in pair['cases']:
                line = forms.line(forms.required(case))
                answers[u83seal.case_key(case['case_id'], s)] = line
                required_by_text[forms.case_text(case)] = line
    save(u83seal.answers_path(root, 3), answers)
    sets = public_sets()
    save(root / 'public' / 'public_sets.json', generate.public_to_json(sets))
    save(root / 'public' / 'answers.json', {})
    for item in generate.public_items(sets):
        required_by_text[forms.case_text(item['case'])] = forms.line(forms.required(item['case']))
    files = {p.relative_to(root).as_posix(): file_sha(p) for folder in ('bank', 'schedule', 'answers')
             for p in sorted((root / folder).glob('*.json'))}
    texts = seed.analysis_seed_texts(config, OSF_ID, WHEN, H_HASH)
    save(root / bank.COMMITMENT, {
        'study_id': config['study_id'], 'files': files,
        'derivation': {'registered_seed': config['seeds']['bank'], 'registration_id': OSF_ID, 'date_registered': WHEN,
                       'block_h_hash': H_HASH, 'counter': 0, 'bank_seed_sha256': hashlib.sha256(s).hexdigest()},
        'unit83_public_sets_sha256': file_sha(root / 'public' / 'public_sets.json'),
        'public_answers_sha256': file_sha(root / 'public' / 'answers.json'), 'analysis_seed_texts': texts})
    return root, required_by_text, sets


_PUBLIC = {}


def public_sets():
    if 'sets' not in _PUBLIC:
        _PUBLIC['sets'] = generate.public_sets(load_config()['parent']['public_seed'])
    return _PUBLIC['sets']


ENTRY_LINE = re.compile(r'^(Case [^\n]*)\n(?:Entry|Draft entry): ([^\n]*)$', re.M)


class World:
    """A stated world: the corrector repairs a draft with chance `repair` and otherwise returns it; a verdict call
    rejects its view when an entry departs from its case's required entry, catching each with chance `catch` less
    `fall` for each entry beyond the first, and raises a false alarm on a clean view with chance `false_alarm`. Chances
    are read from the SHA-256 of the request and a salt, so a replay answers alike; the first ask of a call whose hash
    falls below `unusable` is unusable."""

    def __init__(self, required_by_text, repair=0.9, catch=0.95, fall=0.02, false_alarm=0.03, unusable=0.02, salt=''):
        self.required = dict(required_by_text)
        self.repair, self.catch, self.fall, self.false_alarm, self.unusable = repair, catch, fall, false_alarm, unusable
        self.salt = salt

    @staticmethod
    def chance(text, salt):
        value = int.from_bytes(hashlib.sha256((salt + '|' + text).encode('utf-8')).digest()[:8], 'big')
        return value / float(1 << 64)

    def reply(self, name, system, user):
        """(text, unusable): the reply text a role would give."""
        key = self.salt + name
        if '/r' not in name and self.chance(key, 'unusable') < self.unusable:
            return '', True
        if 'THIS ROUND\'S CHANGE.' in user:
            arriving = user.split('THIS ROUND\'S CHANGE.', 1)[1]
            case_text = [line for line in arriving.split('\n') if line.startswith('Case ')][0]
            required = self.required[case_text]
            draft = re.search(r'^Draft entry: ([^\n]*)$', user, re.M).group(1)
            text = required if self.chance(key, 'repair') < self.repair else draft
            return 'Checked.\n' + text, False
        if user.startswith('This is a transport test') or system == 'Reply with exactly READY.':
            return 'READY', False
        pairs = ENTRY_LINE.findall(user)
        departing = [text for text, line in pairs if self.required.get(text) != line]
        reject = False
        if departing:
            chance = max(0.0, self.catch - self.fall * (len(pairs) - 1))
            reject = any(self.chance(key + '|' + text, 'catch') < chance for text in departing)
        elif self.chance(key, 'alarm') < self.false_alarm:
            reject = True
        return 'All entries checked.\n' + ('REJECT' if reject else 'ACCEPT'), False


class StandIn:
    """A stand-in for the provider client at the level of `call`, answering from a World: what the collector, the
    admission and the analysis see, with every receipt a real reply carries."""

    def __init__(self, world, clock=None):
        self.world = world
        self.calls = 0
        self.clock = clock or FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=datetime.timezone.utc))
        self.slept = []
        self.models = {}

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.clock.sleep(seconds)

    def headroom(self, engine):
        return 1e9

    def held(self, engine):
        return []

    def check_allowed(self, engine):
        return None

    class _Ledger:
        def get(self, row_id):
            return {'reservation': 0.0, 'charge': 0.0}

        def released(self):
            return {}

        def totals(self):
            return {}

    ledger = _Ledger()

    def result(self, name, engine, role, text, unusable):
        status = 'truncated' if unusable else 'ok'
        if engine in self.models:
            # The client's identifier rule: a returned model other than the admitted one comes back as model_changed.
            status = 'model_changed'
        return {'status': status, 'text': '' if unusable else text, 'input_tokens': 100, 'output_tokens': 10,
                'reasoning_tokens': 0, 'returned_model': self.models.get(engine, engine), 'response_id': 'r-' + name,
                'elapsed_seconds': 1.0, 'base_slot': name, 'attempt': 1, 'request_id': name,
                'started_utc': self.clock().isoformat(), 'first_started_utc': self.clock().isoformat(),
                'journal_charge_usd': 0.001, 'system_fingerprint': 'fp_test' if engine == 'deepseek-flash' else None}

    def call(self, name, engine, role, system, user):
        self.calls += 1
        text, unusable = self.world.reply(name, system, user)
        return self.result(name, engine, role, text, unusable)


class StandInRunner:
    """A stand-in for the batch runner: each item's first ask answered by the same World."""

    def __init__(self, client):
        self.client = client
        self.rounds = []

    def run(self, label, items):
        self.rounds.append((label, len(items)))
        out = {}
        for item in items:
            text, unusable = self.client.world.reply(item['slot'], item['system'], item['user'])
            out[item['slot']] = self.client.result(item['slot'], 'claude-sonnet-5-5', item['role'], text, unusable)
        return out


class Response(io.BytesIO):
    def __init__(self, body, status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Opener:
    """A stand-in for urllib's opener: `answer(request) -> (status, body bytes, headers)` decides each reply; a status
    of 400 or above raises HTTPError as urllib does; an exception instance is raised as it stands."""

    def __init__(self, answer):
        self.answer = answer
        self.requests = []

    def open(self, request, timeout=None):
        body = json.loads(request.data) if request.data else None
        self.requests.append({'url': request.full_url, 'method': request.get_method(), 'body': body,
                              'headers': {k.lower(): v for k, v in request.header_items()}})
        out = self.answer(request.full_url, body)
        if isinstance(out, Exception):
            raise out
        status, raw, headers = out
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, 'error', headers or {}, io.BytesIO(raw))
        return Response(raw, status, headers)


def openai_body(text, model='gpt-6-luna', tier='flex', status='completed', usage=(120, 30)):
    return {'id': 'resp_1', 'model': model, 'status': status, 'service_tier': tier,
            'output': [{'type': 'reasoning', 'summary': []},
                       {'type': 'message', 'content': [{'type': 'output_text', 'text': text}]}],
            'usage': {'input_tokens': usage[0], 'output_tokens': usage[1], 'output_tokens_details': {'reasoning_tokens': 5}}}


def anthropic_body(text, model='claude-sonnet-5-5', stop='end_turn', tier='standard', usage=(100, 0, 0, 30)):
    base, created, read, out = usage
    return {'id': 'msg_1', 'type': 'message', 'model': model, 'stop_reason': stop,
            'content': [{'type': 'thinking', 'thinking': 'never read'}, {'type': 'text', 'text': text}],
            'usage': {'input_tokens': base, 'cache_creation_input_tokens': created, 'cache_read_input_tokens': read,
                      'output_tokens': out, 'service_tier': tier}}


def deepseek_body(text, model='deepseek-flash', finish='stop', usage=(1000, 600, 400, 50), fingerprint='fp_abc'):
    prompt, hit, miss, out = usage
    return {'id': 'ds_1', 'model': model, 'system_fingerprint': fingerprint,
            'choices': [{'index': 0, 'finish_reason': finish,
                         'message': {'role': 'assistant', 'content': text, 'reasoning_content': 'never read'}}],
            'usage': {'prompt_tokens': prompt, 'prompt_cache_hit_tokens': hit, 'prompt_cache_miss_tokens': miss,
                      'completion_tokens': out, 'completion_tokens_details': {'reasoning_tokens': 20}}}


class FakeClock:
    def __init__(self, moment):
        self.moment = moment
        self.slept = []

    def __call__(self):
        return self.moment

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.moment = self.moment + datetime.timedelta(seconds=seconds)


PLACEHOLDERS = {'OPENAI_API_KEY': 'not-a-key', 'ANTHROPIC_API_KEY': 'not-a-key', 'DEEPSEEK_API_KEY': 'not-a-key'}


def keys(**values):
    """Set placeholder keys in the environment for a client that reads them; the offline run removes every real one
    first, and these placeholders reach no network: every test client answers from a stand-in opener."""
    import os
    for name, value in (values or PLACEHOLDERS).items():
        os.environ[name] = value


def drop_keys(*names):
    import os
    for name in names:
        os.environ.pop(name, None)
