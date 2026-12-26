"""The batch collectors: Anthropic Message Batches and OpenAI Batch, blocks, expiry carry-over and identifiers by
request hash (text 344-47, 344-55, 344-81; design 3.1, 5.3, 5.4, 6.1, 11.1, 11.2 and 12 item 2).

Each panel engine's requests go in four blocks and a fifth, closing block. Anthropic: one Message Batch a block (at most
100,000 requests and 256 MB). OpenAI: each block in batches of at most 50,000 requests and 15,000,000 queued input
tokens, counted at each request's input envelope (its body's bytes plus a margin), with each file under 200 MB. Every
request carries its custom identifier (requests.custom_id); every reply is matched to its request by that identifier
and checked against the hash of the body it answers, and each identifier is answered once: an identifier that matches
no request sent, or that is answered twice, fails the pipeline's gate (NOT EVALUABLE; the deviation record).

Before a block is sent, the journal reserves it at its worst case; a block it cannot reserve is not sent and the
engine's collection ends there. A reply whose model field differs from the value admission recorded ends the engine's
collection at the block in progress. A posted price change (`stop_at.json`) ends each engine's collection at its last
completed block before the change takes effect: no round of a block (its first sending, or a retry of its faults) is
sent unless it can end, within its provider's 24 hours, before that date; a round already submitted is completed.

Inside a block: an unusable reply is asked again in the next block with its attempt number raised, up to the third
attempt, after which the call is missing; a request the batch expired or the provider failed for a transport reason is
carried with its identifier unchanged (it was never answered), a provider fault first retried inside the block after
30, 120 and 600 seconds; a request the provider rejects as malformed or unauthorised holds the engine until an entry
written to the recovery log after the hold releases it. Nothing carried is ever scored. The collection is closed after
the closing block, and only once every hold is released; every request then has a final state: a usable decision,
missing after three attempts, or missing because it was still unanswered.

Admission (text 344-47, 344-81; reading R-A1) sends its rounds the same way, and a request without a reply is never
counted against the pass rules: a provider fault, or a request a batch expired or left without a result, is sent again
with its identifier unchanged after 30, 120 and 600 seconds and then holds the engine; a request or a batch the
provider rejects as malformed or unauthorised holds it at once. A held admission writes no verdict and resumes where it
stopped once a recovery entry written after the hold releases it. Only a refusal of the account itself (payment,
permission or balance) ends it, as an admission failure (`AccountRefused`).

Every event of the deviation record carries its engine and its block (`admission` for admission's rounds), and an
event about one request carries the request's key, so that the report counts deviations by engine, procedure, set and
block (text 344-79). Every response is kept as the provider sent it, beside the state, so that every request and reply
can be published with its identifiers and token counts. Nothing here opens a network address unless the adapter is
given the live transport, which the author's run alone passes.
"""
import datetime
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from p21base.common import GateError, canonical, load, now, save
from p21base.providers import CapReached, NoRedirect, ProviderHeld
from p21lane import generate

from . import config, journal as journaling, parse, prompts, requests as rq
from .providers_sync import AccountRefused

POLL_SECONDS = 600
BATCH_WINDOW_HOURS = 24
ANTHROPIC_BATCHES = 'https://api.anthropic.com/v1/messages/batches'
OPENAI_API = 'https://api.openai.com/v1'
ANTHROPIC_VERSION = '2023-06-01'
USER_AGENT = 'unit82-collector'
ADMISSION_ROUNDS = (1, 2, 3)


class SubmitRefused(GateError):
    """The provider refused a batch: a hold when it is malformed or unauthorised; `account` when the provider refused
    the account itself (reading R-A1)."""

    def __init__(self, message, *, status=None, error_type=None, error_code=None, account=False):
        super().__init__(message)
        self.status, self.error_type, self.error_code, self.account = status, error_type, error_code, account


class SubmitFault(GateError):
    """A provider fault at submission or reading: retried, never scored."""


def live_transport(method, url, headers, data=None, timeout=300):
    """One HTTP exchange; used only by the author's run (never by the fixtures)."""
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict((exc.headers or {}).items()), exc.read()


def _check(status, body, what):
    if status < 400:
        return
    kind, code = parse.error_names(body)
    if parse.account_refusal(status, kind, code):
        raise SubmitRefused('%s: the provider refused the account, HTTP %d: %s'
                            % (what, status, body[:300].decode('utf-8', 'replace')),
                            status=status, error_type=kind, error_code=code, account=True)
    if status in config.PROVIDER_FAULT_HTTP or 500 <= status <= 599:
        raise SubmitFault('%s: provider fault, HTTP %d' % (what, status))
    raise SubmitRefused('%s: refused, HTTP %d: %s' % (what, status, body[:300].decode('utf-8', 'replace')),
                        status=status, error_type=kind, error_code=code)


def _failed_validation(exc):
    """True only for the refusal OpenAIBatches.status raises when a Batch reads failed: its validation failed, so the
    provider ran none of its requests. Every refusal `_check` raises carries its HTTP status; this one has none."""
    return exc.status is None and exc.error_type == 'batch_validation'


def reissue_entries_by_row(ledger):
    """Every valid reissue entry of the recovery log, grouped by the journal row it names, in the log's order, each
    with its line (Unit 83's `Ledger.recovery`, unchanged)."""
    out = {}
    for entry in ledger.recovery()['entries']:
        if entry['action'] == 'reissue':
            out.setdefault(entry['request_id'].strip(), []).append(entry)
    return out


def releasing_entry(hold, entries):
    """The recovery entry that releases a hold: the first valid reissue entry naming the hold's journal row on a later
    line of the log than every such entry the log held when the hold was recorded (`after_line`), so that an entry
    written for an earlier hold never releases a later one (text 344-81). None while there is none."""
    after = hold.get('after_line', 0)
    for entry in entries.get(hold.get('row'), ()):
        if entry['line'] > after:
            return entry
    return None


def _transport_call(transport, method, url, headers, data=None):
    try:
        return transport(method, url, headers, data)
    except (OSError, ValueError) as exc:
        raise SubmitFault('%s %s: %s' % (method, url, type(exc).__name__)) from exc


class AnthropicBatches:
    provider = config.ANTHROPIC

    def __init__(self, transport, key):
        self.transport, self.key = transport, key

    def _headers(self):
        return {'x-api-key': self.key, 'anthropic-version': ANTHROPIC_VERSION, 'content-type': 'application/json',
                'user-agent': USER_AGENT}

    def submit(self, entries):
        data = canonical({'requests': [rq.anthropic_batch_entry(cid, body) for cid, body in entries]})
        status, _, raw = _transport_call(self.transport, 'POST', ANTHROPIC_BATCHES, self._headers(), data)
        _check(status, raw, 'create a Message Batch')
        return json.loads(raw)['id']

    def status(self, batch_id):
        status, _, raw = _transport_call(self.transport, 'GET', ANTHROPIC_BATCHES + '/' + batch_id, self._headers())
        _check(status, raw, 'read a Message Batch')
        body = json.loads(raw)
        return {'ended': body.get('processing_status') == 'ended', 'raw': body}

    def results(self, batch_id):
        state = self.status(batch_id)['raw']
        url = state.get('results_url')
        if not url:
            raise SubmitFault('an ended Message Batch carries no results address')
        status, _, raw = _transport_call(self.transport, 'GET', url, self._headers())
        _check(status, raw, 'read a Message Batch\'s results')
        return raw, [parse.anthropic_result(json.loads(line)) for line in raw.decode('utf-8').splitlines() if line.strip()]


class OpenAIBatches:
    provider = config.OPENAI

    def __init__(self, transport, key):
        self.transport, self.key = transport, key

    def _headers(self, content_type='application/json'):
        return {'Authorization': 'Bearer ' + self.key, 'Content-Type': content_type, 'User-Agent': USER_AGENT}

    def submit(self, entries):
        lines = b''.join(canonical(rq.openai_batch_line(cid, body)) + b'\n' for cid, body in entries)
        boundary = 'u82' + uuid.uuid4().hex
        parts = [
            b'--' + boundary.encode() + b'\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n',
            b'--' + boundary.encode() + b'\r\nContent-Disposition: form-data; name="file"; filename="block.jsonl"\r\n'
            b'Content-Type: application/jsonl\r\n\r\n' + lines + b'\r\n',
            b'--' + boundary.encode() + b'--\r\n']
        status, _, raw = _transport_call(self.transport, 'POST', OPENAI_API + '/files',
                                         self._headers('multipart/form-data; boundary=' + boundary), b''.join(parts))
        _check(status, raw, 'upload a batch file')
        file_id = json.loads(raw)['id']
        data = canonical({'input_file_id': file_id, 'endpoint': '/v1/responses', 'completion_window': '24h'})
        status, _, raw = _transport_call(self.transport, 'POST', OPENAI_API + '/batches', self._headers(), data)
        _check(status, raw, 'create a Batch')
        return json.loads(raw)['id']

    def status(self, batch_id):
        status, _, raw = _transport_call(self.transport, 'GET', OPENAI_API + '/batches/' + batch_id, self._headers())
        _check(status, raw, 'read a Batch')
        body = json.loads(raw)
        if body.get('status') == 'failed':
            raise SubmitRefused('the Batch failed its validation: ' + json.dumps(body.get('errors'))[:300],
                                error_type='batch_validation')
        return {'ended': body.get('status') in ('completed', 'expired', 'cancelled'), 'raw': body}

    def results(self, batch_id):
        state = self.status(batch_id)['raw']
        raw_all, out = b'', []
        for field in ('output_file_id', 'error_file_id'):
            file_id = state.get(field)
            if not file_id:
                continue
            status, _, raw = _transport_call(self.transport, 'GET', OPENAI_API + '/files/' + file_id + '/content',
                                             self._headers())
            _check(status, raw, 'read a Batch file')
            raw_all += raw
            out += [parse.openai_result(json.loads(line)) for line in raw.decode('utf-8').splitlines() if line.strip()]
        return raw_all, out


def split(engine, entries):
    """The batches of one block, within the provider's limits."""
    batches, current, size, tokens = [], [], 0, 0
    for cid, body in entries:
        n_bytes = len(canonical(rq.anthropic_batch_entry(cid, body) if engine == 'H' else rq.openai_batch_line(cid, body))) + 1
        n_tokens = journaling.input_envelope(body)
        if engine == 'H':
            full = len(current) >= config.ANTHROPIC_BATCH_MAX_REQUESTS or size + n_bytes > config.ANTHROPIC_BATCH_MAX_BYTES
        else:
            full = (len(current) >= config.OPENAI_BATCH_MAX_REQUESTS
                    or tokens + n_tokens > config.OPENAI_BATCH_MAX_QUEUED_INPUT_TOKENS
                    or size + n_bytes > config.OPENAI_BATCH_MAX_FILE_BYTES)
        if current and full:
            batches.append(current)
            current, size, tokens = [], 0, 0
        current.append((cid, body))
        size += n_bytes
        tokens += n_tokens
    if current:
        batches.append(current)
    return batches


def request_key(reviewer, tag, item_id):
    return reviewer + '|' + tag + '|' + item_id


class Collector:
    """One panel engine's collection: admission (tag A) and the blocks, resumable from its state file."""

    def __init__(self, root, engine, api, journal, items, *, sleep=time.sleep, clock=None, on_event=None,
                 poll_seconds=POLL_SECONDS):
        if engine not in config.PANELS:
            raise GateError('a batch collector serves a panel engine')
        self.root = Path(root)
        self.engine, self.api, self.journal, self.items = engine, api, journal, items
        self.sleep, self.on_event, self.poll_seconds = sleep, on_event, poll_seconds
        self.clock = clock or (lambda: datetime.datetime.now(datetime.timezone.utc))
        self.folder = self.root / 'collect' / engine
        self.state_path = self.folder / 'state.json'
        self.state = load(self.state_path) if self.state_path.exists() else {
            'engine': engine, 'requests': {}, 'sent': {}, 'answered': {}, 'rounds': {}, 'stopped': None,
            'gate_problems': [], 'recorded_model': None, 'holds': []}
        self._block = None                              # the block in progress, written with every event

    # ---- records
    def _save(self):
        save(self.state_path, self.state)

    def _event(self, record):
        record = dict({'utc': now(), 'engine': self.engine, 'block': self._block}, **record)
        if self.on_event is not None:
            self.on_event(record)
        path = self.folder / 'events.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, sort_keys=True) + '\n')

    def body_for(self, reviewer, item_id):
        item = self.items[item_id]
        case = generate.case_from_json(item['case'])
        user = prompts.user_message(case, item['draft'], reviewer.split('-')[1])
        body = rq.body(self.engine, prompts.SYSTEM, user)
        rq.check_registered(self.engine, body)
        return body

    def register(self, plan_by_block):
        """Every registered request of the engine, once, from the block plan (blocks.engine_plan)."""
        if any(not k.startswith('admission|') for k in self.state['requests']):
            return
        for block, reqs in plan_by_block.items():
            for r in reqs:
                key = request_key(r['reviewer'], r['tag'], r['item_id'])
                body = self.body_for(r['reviewer'], r['item_id'])
                self.state['requests'][key] = {
                    'reviewer': r['reviewer'], 'tag': r['tag'], 'item_id': r['item_id'], 'planned_block': block,
                    'body_sha256': rq.body_sha256(body), 'attempt': 1, 'state': 'pending', 'next_block': block,
                    'attempts': [], 'decision': None, 'rest': None}
        self._save()

    # ---- one round: reserve, submit, wait, read
    def _round(self, name, keys):
        """Send the requests `keys` as one round named `name`; read every result; returns the per-key outcomes."""
        rnd = self.state['rounds'].get(name)
        if rnd is None:
            entries = []
            for key in keys:
                r = self.state['requests'][key]
                body = self.body_for(r['reviewer'], r['item_id'])
                if rq.body_sha256(body) != r['body_sha256']:
                    raise GateError('a request body differs from its registered hash: ' + key)
                cid = rq.custom_id(body, r['tag'], r['attempt'])
                entries.append((cid, body))
            row, amount = self.journal.reserve_block(self.engine, name, [b for _, b in entries])
            rnd = {'keys': keys, 'ids': [cid for cid, _ in entries], 'journal_row': row, 'reserved_usd': amount,
                   'batches': [], 'state': 'reserved', 'submitted_utc': None}
            self.state['rounds'][name] = rnd
            for (cid, _), key in zip(entries, keys):
                self.state['sent'].setdefault(cid, key)
            self._save()
            for chunk in split(self.engine, entries):
                # A provider fault at submission is retried after 30, 120 and 600 seconds; a chunk still unsent then
                # has no result line, so its requests are carried to the next block, never scored. A batch the provider
                # created before a fault, or before a stop ahead of the save below, is never recorded and never read
                # (reading R-B8).
                for delay in (0,) + tuple(config.RETRY_DELAYS_SECONDS):
                    if delay:
                        self.sleep(delay)
                    try:
                        batch_id = self.api.submit(chunk)
                    except SubmitFault as exc:
                        self._event({'kind': 'retry', 'round': name, 'why': str(exc)})
                        continue
                    rnd['batches'].append({'id': batch_id, 'ids': [cid for cid, _ in chunk], 'read': False})
                    self._save()
                    break
                else:
                    self._event({'kind': 'carry', 'round': name, 'why': 'a batch could not be submitted after three retries',
                                 'requests': len(chunk)})
            rnd['state'] = 'submitted'
            rnd['submitted_utc'] = now()
            self._save()
            self._event({'kind': 'round_submitted', 'round': name, 'requests': len(keys),
                         'batches': [b['id'] for b in rnd['batches']], 'reserved_usd': amount})
        for batch in rnd['batches']:
            if batch['read']:
                continue
            try:
                while not self._ended(batch['id']):
                    self.sleep(self.poll_seconds)
            except SubmitRefused as exc:
                if _failed_validation(exc):
                    # A batch that failed its validation ran none of its requests and answers nothing: it is marked
                    # read with no outcome, so that its requests are carried, never scored, once the hold this refusal
                    # raises is released.
                    batch.update(read=True, outcomes={}, failed=str(exc))
                    self._save()
                # Any other refusal met while reading an accepted batch's status (HTTP 401, 403 or 404, a refusal of
                # the account included) holds and keeps the batch unread: it may be answered and billed, so its status
                # and results are read again after the release, as after a refusal while reading its results.
                raise
            raw, results = self.api.results(batch['id'])
            path = self.folder / 'results' / (batch['id'] + '.jsonl')
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(raw)
            batch['results_sha256'] = hashlib.sha256(raw).hexdigest()
            batch['outcomes'] = self._read(results, set(batch['ids']))
            batch['read'] = True
            self._save()
        outcomes, charge = {}, 0.0
        for batch in rnd['batches']:
            for cid, out in batch['outcomes'].items():
                outcomes[cid] = out
                charge += out.get('charge_usd') or 0.0
        if rnd['state'] != 'settled':
            self.journal.settle_block(rnd['journal_row'], charge, {'round': name, 'replies': sum(
                1 for o in outcomes.values() if o['class'] == parse.REPLY)})
            rnd['state'] = 'settled'
            rnd['charge_usd'] = charge
            self._save()
        return outcomes

    def _ended(self, batch_id):
        """One status read; a provider fault while reading is waited out, never scored."""
        try:
            return self.api.status(batch_id)['ended']
        except SubmitFault as exc:
            self._event({'kind': 'retry', 'batch': batch_id, 'why': str(exc)})
            return False

    def _read(self, results, ids):
        """Match every result line to a request sent in this batch; returns {custom_id: outcome}."""
        out = {}
        for res in results:
            cid = res.get('custom_id')
            if cid not in self.state['sent']:
                self.state['gate_problems'].append({'problem': 'an identifier matches no request sent', 'id': cid})
                self._event({'kind': 'gate', 'problem': 'unmatched identifier', 'id': cid})
                continue
            if cid not in ids:
                self.state['gate_problems'].append({'problem': 'an identifier answered from another batch', 'id': cid})
                self._event({'kind': 'gate', 'problem': 'answered from another batch', 'id': cid,
                             'request': self.state['sent'][cid]})
                continue
            key = self.state['sent'][cid]
            parsed = rq.parse_custom_id(cid)
            if parsed is None or parsed[0] != self.state['requests'][key]['body_sha256'][:config.CUSTOM_ID_HASH_CHARS]:
                self.state['gate_problems'].append({'problem': 'a reply does not answer the hash of its body', 'id': cid})
                self._event({'kind': 'gate', 'problem': 'does not answer the hash of its body', 'id': cid,
                             'request': key})
                continue
            if res['class'] == parse.REPLY:
                if cid in self.state['answered'] or cid in out and out[cid]['class'] == parse.REPLY:
                    self.state['gate_problems'].append({'problem': 'an identifier answered twice', 'id': cid})
                    self._event({'kind': 'gate', 'problem': 'answered twice', 'id': cid, 'request': key})
                    continue
                self.state['answered'][cid] = key
                reply = res['reply']
                decision, rest, reason = parse.usable(reply)
                out[cid] = {'class': parse.REPLY, 'usable': reason is None, 'reason': reason, 'decision': decision,
                            'rest': rest, 'status': reply['status'], 'stop': reply['stop'],
                            'returned_model': reply['returned_model'], 'response_id': reply['response_id'],
                            'input_tokens': reply['input_tokens'], 'output_tokens': reply['output_tokens'],
                            'reasoning_tokens': reply['reasoning_tokens'], 'service_tier': reply['service_tier'],
                            'cache_write_tokens': reply['cache_write_tokens'],
                            'text_sha256': hashlib.sha256((reply['text'] or '').encode('utf-8')).hexdigest(),
                            'charge_usd': journaling.charge_usd(self.engine, reply)}
            else:
                out.setdefault(cid, {'class': res['class'], 'detail': res.get('detail'), 'charge_usd': 0.0,
                                     'account': bool(res.get('account'))})
        for cid in ids:
            out.setdefault(cid, {'class': parse.EXPIRED, 'detail': 'no result line', 'charge_usd': 0.0})
        return out

    # ---- the model field
    def _model_ok(self, returned):
        if self.engine == 'H':
            return returned == config.ENGINES['H']['model']
        return returned is not None and returned == self.state['recorded_model']

    # ---- a block
    def run_block(self, block):
        """Send block `block` (1 to 4, or 5, the closing block): its planned first attempts, the re-asks and the
        carried requests due. Returns a summary; refuses after a stop or under a hold.

        A block is a sequence of rounds kept in the state, each sent once and its outcomes applied once, so that a
        block stopped by a hold or by the process resumes where it stopped and records nothing twice: the first round
        sends every request due; each later round sends again, after 30, 120 and 600 seconds, the requests a provider
        fault left without a reply. A round's outcomes and its applied mark are written by one save. Before every round
        not yet reserved (a block's first round, a retry round, or a round a stopped process never reserved) the
        price-change check is made, once, before the round is reserved: a round that could not end, within its
        provider's 24 hours, before a posted change takes effect is not sent, and the engine's collection ends there
        (reading R-B4). A round already submitted is completed and read; a round a stopped process reserved and did not
        submit is never sent, and its requests are carried, never scored. A batch the provider refuses, at its
        submission or by failing its validation, a refusal of the account included, is a recorded hold (text 344-81):
        the engine waits for an append-only recovery entry written after the hold, after which the round is completed
        and the refused batch's requests, never answered, are carried and never scored. A refusal met while reading an
        accepted batch's status or results is a recorded hold too, and the batch is kept: it is read, its replies
        scored and charged, once the hold is released."""
        self._block = block
        if self.state['stopped']:
            return {'block': block, 'skipped': 'collection ended: ' + self.state['stopped']['reason']}
        self._check_holds('the engine is held; a recovery entry must release it first')
        done = self.state.setdefault('blocks_done', [])
        if block > 1 and (block - 1) not in done:
            raise GateError('block %d is run only after block %d' % (block, block - 1))
        if block in done:
            return {'block': block, 'sent': 0}
        plan = self.state.setdefault('block_rounds', {}).setdefault(str(block), {'rounds': [], 'carried': False})
        rounds = plan['rounds']
        if not rounds:
            due = [k for k, r in self.state['requests'].items()
                   if not k.startswith('admission|') and r['state'] in ('pending', 'carry', 'reask')
                   and r['next_block'] <= block]
            if block == config.CLOSING_BLOCK:
                due = [k for k in due if self.state['requests'][k]['state'] in ('carry', 'reask')]
            if not due:
                if block not in done:
                    done.append(block)
                self._save()
                return {'block': block, 'sent': 0}
            rounds.append({'name': 'block%d' % block, 'keys': due, 'applied': False, 'faulted': None})
            self._save()
        try:
            while True:
                current = rounds[-1]
                if not current['applied']:
                    if current['name'] not in self.state['rounds'] and self._price_stop():
                        return self._price_stopped(block)          # checked once, before the round is reserved
                    outcomes = self._round(current['name'], current['keys'])
                    current['faulted'] = self._apply(current['keys'], outcomes, block, current['name'])
                    current['applied'] = True
                    self._save()                                   # the round's outcomes and its applied mark, at once
                retry = len(rounds)
                if not current['faulted'] or retry > len(config.RETRY_DELAYS_SECONDS):
                    break
                rounds.append({'name': 'block%d-retry%d' % (block, retry), 'keys': current['faulted'], 'applied': False,
                               'faulted': None})
                self._save()
                self.sleep(config.RETRY_DELAYS_SECONDS[retry - 1])
        except CapReached as exc:
            self.state['stopped'] = {'reason': 'the cap: ' + str(exc), 'block': block}
            self._save()
            self._event({'kind': 'stop', 'reason': 'cap', 'block': block})
            return {'block': block, 'skipped': self.state['stopped']['reason']}
        except SubmitRefused as exc:
            current = rounds[-1]
            row = (self.state['rounds'].get(current['name']) or {}).get('journal_row')
            self._hold(row, current['name'], None, str(exc))
            self._save()
            self._event({'kind': 'hold', 'round': current['name'], 'detail': str(exc), 'requests': len(current['keys']),
                         'account': bool(exc.account)})
            raise ProviderHeld('a batch of block %d was refused (%s); the engine is held, and a recovery entry naming '
                               'journal row %s releases it' % (block, exc, row))
        if not plan['carried']:
            for key in rounds[-1]['faulted'] or []:
                self._carry(key, block, 'provider fault after three retries in the block')
            plan['carried'] = True
        if block not in done:
            done.append(block)
        self._save()
        self._check_holds('a request was rejected as malformed or unauthorised; the engine is held until a recovery '
                          'entry releases it')
        return {'block': block, 'sent': len(rounds[0]['keys'])}

    def _hold(self, row, round_name, request, detail):
        """Record a hold on a journal row, with the last line of the recovery log that already names the row in a
        valid reissue entry (0 when none does): only an entry on a later line, written after the hold, releases it
        (text 344-81)."""
        lines = [e['line'] for e in reissue_entries_by_row(self.journal.ledger).get(row, ())]
        self.state['holds'].append({'row': row, 'round': round_name, 'request': request, 'detail': detail,
                                    'after_line': max(lines, default=0)})

    def _check_holds(self, why):
        """Raise ProviderHeld while a recorded hold is not released; write one release event for each hold a recovery
        entry has released, when the collector first finds it so (text 344-79). A hold is released only by a valid
        reissue entry naming its journal row on a later line of the recovery log than every entry naming that row
        when the hold was recorded (`releasing_entry`; text 344-81), and its release event cites that entry's cause,
        action and line. Holds recorded together on one row are released by one later entry."""
        if not self.state['holds']:
            return
        entries = reissue_entries_by_row(self.journal.ledger)
        found, held = False, False
        for hold in self.state['holds']:
            entry = releasing_entry(hold, entries)
            if entry is None:
                held = True
            elif not hold.get('released_utc'):
                hold['released_utc'] = now()
                hold['released_by_line'] = entry['line']
                found = True
                self._event({'kind': 'release', 'round': hold.get('round'), 'request': hold.get('request'),
                             'row': hold['row'], 'cause': entry.get('cause'), 'action': entry.get('action'),
                             'line': entry['line']})
        if found:
            self._save()
        if held:
            raise ProviderHeld(why)

    def _price_stop(self):
        path = self.root / 'stop_at.json'
        if not path.exists():
            return False
        when = load(path).get('date')
        limit = self.clock() + datetime.timedelta(hours=BATCH_WINDOW_HOURS)
        return isinstance(when, str) and limit.date().isoformat() >= when

    def _price_stopped(self, block):
        """A posted price change ends the engine's collection before a round is sent (text 344-55; reading R-B4): the
        stop is recorded in the state and written to the deviation record, and nothing of the round is sent. A
        collection an earlier cause already ended keeps that cause in its state."""
        if not self.state['stopped']:
            self.state['stopped'] = {'reason': 'a posted price change takes effect before this block can end',
                                     'block': block}
        self._save()
        self._event({'kind': 'stop', 'reason': 'price change', 'block': block})
        return {'block': block, 'skipped': self.state['stopped']['reason']}

    def _carry(self, key, block, why):
        r = self.state['requests'][key]
        r['state'] = 'carry'
        r['next_block'] = block + 1
        self._event({'kind': 'carry', 'request': key, 'attempt': r['attempt'], 'to_block': block + 1, 'why': why})

    def _apply(self, keys, outcomes, block, round_name):
        """Record each outcome; returns the keys that met a provider fault (retried inside the block). A request
        rejected as malformed or unauthorised is carried and holds the engine. It does not save: the caller writes the
        round's outcomes and its applied mark in one save, so that a resumed block never applies a round twice."""
        faulted, changed = [], False
        for key in keys:
            r = self.state['requests'][key]
            body = self.body_for(r['reviewer'], r['item_id'])
            cid = rq.custom_id(body, r['tag'], r['attempt'])
            out = outcomes.get(cid, {'class': parse.EXPIRED, 'detail': 'no outcome'})
            record = dict(out, attempt=r['attempt'], custom_id=cid, block=block)
            r['attempts'].append(record)
            if out['class'] == parse.REPLY:
                if not self._model_ok(out.get('returned_model')):
                    changed = True
                if out['usable']:
                    r['state'], r['decision'], r['rest'], r['final_block'] = 'usable', out['decision'], out['rest'], block
                elif r['attempt'] >= config.MAX_ATTEMPTS:
                    r['state'], r['final_block'] = 'missing', block
                    self._event({'kind': 'missing', 'request': key, 'why': 'three unusable attempts'})
                else:
                    r['attempt'] += 1
                    r['state'], r['next_block'] = 'reask', block + 1
                    self._event({'kind': 'reask', 'request': key, 'reason': out['reason'], 'attempt': r['attempt']})
            elif out['class'] == parse.FAULT:
                faulted.append(key)
                self._event({'kind': 'retry', 'request': key, 'attempt': r['attempt'], 'round': round_name,
                             'why': 'provider fault: ' + str(out.get('detail'))})
            elif out['class'] == parse.EXPIRED:
                self._carry(key, block, 'expired: ' + str(out.get('detail')))
            else:
                self._hold(self.state['rounds'][round_name]['journal_row'], round_name, key, out.get('detail'))
                self._event({'kind': 'hold', 'request': key, 'detail': out.get('detail')})
                self._carry(key, block, 'rejected as malformed or unauthorised: held')
        if changed and not self.state['stopped']:
            self.state['stopped'] = {'reason': 'a reply\'s model field differs from the value admission recorded',
                                     'block': block}
            self._event({'kind': 'stop', 'reason': 'model changed', 'block': block})
        return faulted

    def finish(self):
        """After the closing block: every request still without a final state is missing (never scored). A hold holds
        the run (text 344-81), so the collection is not closed while one stands, as a block is not sent: a hold
        recorded in the closing block, after it was marked done, waits for a recovery entry written after it, and its
        release is written when it is found here."""
        self._block = 'after the closing block'
        if self.state['stopped']:
            return self.complete()
        self._check_holds('the engine is held; the collection is closed only after a recovery entry written after the '
                          'hold releases it')
        if config.CLOSING_BLOCK not in self.state.get('blocks_done', []):
            raise GateError('the collection is closed only after the closing block')
        for key, r in self.state['requests'].items():
            if not key.startswith('admission|') and r['state'] not in ('usable', 'missing'):
                r['state'] = 'missing'
                r['final_block'] = None
                self._event({'kind': 'missing', 'request': key, 'why': 'unanswered after the closing block'})
        self._save()
        return self.complete()

    def complete(self):
        """True when every registered request has a final state and nothing ended the collection early."""
        run = [r for k, r in self.state['requests'].items() if not k.startswith('admission|')]
        return (not self.state['stopped'] and bool(run) and all(r['state'] in ('usable', 'missing') for r in run))

    # ---- admission (tag A), three rounds
    def admit(self, admission_items):
        """Admission on the given public items (the frozen tier's): round 1 every control under every procedure; round
        2 the format sets that failed, sent once more, and the full-size controls asked again; round 3 the full-size
        controls asked a third time. Returns the records admission.evaluate reads.

        Each round is sent until every request in it has a reply (`_admission_round`, reading R-A1): a provider fault,
        or a request a batch expired or left without a result, is never counted against the pass rules; it is sent
        again with its identifier unchanged after 30, 120 and 600 seconds, and then holds the engine. A request or a
        batch the provider rejects as malformed or unauthorised holds it at once. A hold raises ProviderHeld and writes
        no verdict; once a recovery entry releases it, admit resumes where it stopped. A refusal of the account itself
        raises AccountRefused: an admission failure (text 344-47)."""
        self._block = 'admission'
        recs = {}
        for procedure in config.PROCEDURES:
            reviewer = self.engine + '-' + procedure
            for item in admission_items:
                key = request_key(reviewer, 'A', item['item_id'])
                body = self.body_for(reviewer, item['item_id'])
                self.state['requests'].setdefault('admission|' + key, {
                    'reviewer': reviewer, 'tag': 'A', 'item_id': item['item_id'], 'planned_block': 0,
                    'body_sha256': rq.body_sha256(body), 'attempt': 1, 'state': 'pending', 'next_block': 0,
                    'attempts': [], 'decision': None, 'rest': None, 'role': item.get('role')})
                recs[key] = 'admission|' + key
        self._save()
        keys = list(recs.values())
        adm = self.state.setdefault('admission', {'rounds_done': [], 'due': {}, 'sends': {}, 'refused': None})
        if adm['refused']:
            raise AccountRefused('the provider refused the account at admission: ' + adm['refused'])
        self._check_holds('the engine is held at admission; a recovery entry must release it first')
        for rnd in ADMISSION_ROUNDS:
            if rnd in adm['rounds_done']:
                continue
            due = adm['due'].get(str(rnd))
            if due is None:
                due = self._admission_due(rnd, keys)
                adm['due'][str(rnd)] = due
                self._save()
            if due:
                self._admission_round(rnd, due)
            adm['rounds_done'].append(rnd)
            self._save()
        for k in keys:                                 # admission ends after its third round
            if self.state['requests'][k]['state'] not in ('usable', 'done'):
                self.state['requests'][k]['state'] = 'done'
        self._save()
        records = []
        for k in keys:
            r = self.state['requests'][k]
            if r['role'] == 'format':
                replies = [a for a in r['attempts'] if a.get('class') == parse.REPLY]
                first = [a for a in replies if a['attempt'] == 1][:1]
                second = [a for a in replies if a['attempt'] == 2][:1]
                records.append({'procedure': r['reviewer'].split('-')[1], 'role': 'format', 'item_id': r['item_id'],
                                'send': 1, 'attempts': [_admission_attempt(a) for a in first]})
                if second:
                    records.append({'procedure': r['reviewer'].split('-')[1], 'role': 'format', 'item_id': r['item_id'],
                                    'send': 2, 'attempts': [_admission_attempt(a) for a in second]})
            else:
                records.append({'procedure': r['reviewer'].split('-')[1], 'role': 'full', 'item_id': r['item_id'],
                                'attempts': [_admission_attempt(a) for a in r['attempts'] if a.get('class') == parse.REPLY]})
        return records

    def _admission_due(self, rnd, keys):
        """The requests of admission round `rnd`, fixed once and kept in the state: round 1 every control; rounds 2
        and 3 the full-size controls whose reply was unusable; round 2 also every format control of a procedure whose
        first send had fewer than two usable replies, sent once more."""
        due = [k for k in keys if rnd == 1 or (self.state['requests'][k]['role'] == 'full'
                                               and self.state['requests'][k]['state'] == 'reask')]
        if rnd == 2:
            for procedure in config.PROCEDURES:
                fmt = [k for k in keys if self.state['requests'][k]['role'] == 'format'
                       and self.state['requests'][k]['reviewer'].endswith(procedure)]
                usable = [any(a.get('class') == parse.REPLY and a.get('usable') and a.get('admission_round') == 1
                              for a in self.state['requests'][k]['attempts']) for k in fmt]
                if sum(usable) < config.FORMAT_PASS:
                    for k in fmt:
                        r = self.state['requests'][k]
                        r['attempt'] = 2
                        r['format_resend'] = True
                        due.append(k)
        return due

    def _answered(self, key, rnd):
        return any(a.get('class') == parse.REPLY and a.get('admission_round') == rnd
                   for a in self.state['requests'][key]['attempts'])

    def _admission_round(self, rnd, due):
        """Send round `rnd` until each of its requests has a reply. A send's requests are those still without one; the
        first send of a run of sends goes at once and the next three after 30, 120 and 600 seconds; when the third of
        those still leaves a request without a reply, the engine is held. A held send is completed (its submitted
        batches read) when the command runs again after the release, and the run of sends starts afresh."""
        sends = self.state['admission']['sends'].setdefault(str(rnd), [])
        while True:
            if sends and not sends[-1]['applied']:
                send = sends[-1]                       # sent before the process stopped, or held at its submission
            else:
                pending = [k for k in due if not self._answered(k, rnd)]
                if not pending:
                    return
                position = 0
                for earlier in reversed(sends):
                    if earlier['held']:
                        break
                    position += 1
                if position > len(config.RETRY_DELAYS_SECONDS):
                    self._admission_hold(sends[-1], 'no reply after three retries', 'transport_hold')
                send = {'name': 'admission-round%d-send%d' % (rnd, len(sends) + 1), 'keys': pending,
                        'position': position, 'applied': False, 'held': False}
                sends.append(send)
                self._save()
                if position:
                    self.sleep(config.RETRY_DELAYS_SECONDS[position - 1])
            was_held = send['held']                    # a held send completed after its release starts a fresh run
            rejected = self._admission_apply(rnd, send)
            if was_held:
                continue
            if rejected:
                self._admission_hold(send, 'rejected as malformed or unauthorised: ' + ', '.join(sorted(rejected)), 'hold')
            if send['position'] >= len(config.RETRY_DELAYS_SECONDS) and any(not self._answered(k, rnd) for k in due):
                self._admission_hold(send, 'no reply after three retries', 'transport_hold')

    def _admission_apply(self, rnd, send):
        """Send (or complete) one send of an admission round and record its outcomes once. Returns the requests the
        provider rejected; raises AccountRefused on a refusal of the account, and holds on a refused batch."""
        try:
            outcomes = self._round(send['name'], send['keys'])
        except SubmitRefused as exc:
            if exc.account:
                self._admission_refused(send, str(exc))
            self._admission_hold(send, 'a batch was refused: ' + str(exc), 'hold')
        rejected, refused = [], None
        for k in send['keys']:
            r = self.state['requests'][k]
            body = self.body_for(r['reviewer'], r['item_id'])
            cid = rq.custom_id(body, 'A', r['attempt'])
            out = outcomes.get(cid) or {'class': parse.EXPIRED, 'detail': 'no outcome', 'charge_usd': 0.0}
            r['attempts'].append(dict(out, attempt=r['attempt'], custom_id=cid, admission_round=rnd, send=send['name']))
            if out['class'] == parse.REPLY:
                if r['role'] == 'full' and not out['usable'] and r['attempt'] < config.MAX_ATTEMPTS:
                    r['attempt'] += 1
                    r['state'] = 'reask'
                elif out['usable']:
                    r['state'] = 'usable'
                else:
                    r['state'] = 'done'
            elif out['class'] in (parse.FAULT, parse.EXPIRED):
                self._event({'kind': 'retry', 'request': k, 'attempt': r['attempt'], 'round': send['name'],
                             'why': '%s: %s; never counted against admission' % (out['class'], out.get('detail'))})
            elif out.get('account'):
                refused = refused or '%s (%s)' % (out.get('detail'), k)
            else:
                rejected.append(k)
        send['applied'] = True
        self._save()
        if refused:
            self._admission_refused(send, refused)
        return rejected

    def _admission_refused(self, send, detail):
        """A refusal of the account itself at admission: an admission failure (text 344-47; reading R-A1)."""
        send['applied'] = True
        self.state['admission']['refused'] = detail
        self._save()
        self._event({'kind': 'stop', 'reason': 'the provider refused the account at admission', 'round': send['name'],
                     'detail': detail})
        raise AccountRefused('the provider refused the account at admission: ' + detail)

    def _admission_hold(self, send, why, kind):
        """Hold the engine at admission: no verdict is written, and an append-only recovery entry naming the send's
        journal row releases it (text 344-81)."""
        send['held'] = True
        row = (self.state['rounds'].get(send['name']) or {}).get('journal_row')
        self._hold(row, send['name'], None, why)
        self._save()
        self._event({'kind': kind, 'round': send['name'], 'detail': why, 'requests': len(send['keys'])})
        raise ProviderHeld('admission of %s is held (%s); no verdict is written, and a recovery entry naming journal '
                           'row %s releases it' % (self.engine, why, row))

    def set_recorded_model(self, value):
        self.state['recorded_model'] = value
        self._save()

    def decisions(self):
        """The final decision of every request, for the analysis: {reviewer: {tag: {item_id: entry}}}, the entry's
        decision None for a missing call."""
        out = {}
        for key, r in self.state['requests'].items():
            if key.startswith('admission|'):
                continue
            last = r['attempts'][-1] if r['attempts'] else {}
            usable = r['state'] == 'usable'
            entry = {'decision': r['decision'] if usable else None, 'rest': r['rest'] if usable else None,
                     'block': r.get('final_block'), 'planned_block': r['planned_block'],
                     'text_sha256': last.get('text_sha256') if usable else None,
                     'output_tokens': last.get('output_tokens') if usable else None, 'attempts': r['attempt']}
            out.setdefault(r['reviewer'], {}).setdefault(r['tag'], {})[r['item_id']] = entry
        return out


def _admission_attempt(a):
    usable = a.get('class') == parse.REPLY and bool(a.get('usable'))
    status = a.get('status') if a.get('class') == parse.REPLY else 'fault'
    return {'usable': usable, 'status': status, 'returned_model': a.get('returned_model'),
            'output_tokens': a.get('output_tokens'), 'elapsed_seconds': None}
