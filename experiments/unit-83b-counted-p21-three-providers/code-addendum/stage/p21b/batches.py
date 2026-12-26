"""Claude Sonnet 5.5 on the Message Batches route (field 344-47, "The batch route on Claude Sonnet 5.5").

The registered rules this module carries:
  - Each request is a Messages request whose params are Claude Sonnet 5.5's registered params (providers.anthropic_params,
    the same as on the standard route). Its custom_id is the first 40 hexadecimal characters of the SHA-256 of its slot
    name (the engine, pair, block, round, role and attempt joined by colons), so that it meets the provider's pattern and
    maps back to its slot in the published records.
  - The journal reserves each batch at its worst case before sending it: each request at the 16,000-token cap and its
    input at the envelope registered for Unit 83 (the request's length in bytes plus 4,096), at the cache-write price. A
    batch that cannot be reserved whole is sent in parts, each reserved at its worst case before it is sent, the anchors
    in the first part and every part of a round finishing before the next round begins (the caller's rounds are
    sequential); where not even one pair's part can be reserved within Sonnet's cap, it is not sent and Sonnet's
    collection ends there (CapReached).
  - A batch's results are read by the type the provider gives each: succeeded, read as a Messages reply (tier batch, or
    none stated); expired or canceled, not billed, the request sent again in a follow-up batch of the same round; errored
    with an invalid-request error, a malformed request, which holds the provider as registered for Unit 83; any other
    errored result, a transport failure, not billed, the request sent again in a follow-up batch of the same round. A
    request sent again after expiry or a transport error is not a re-ask and uses none of the three attempts; after
    three such re-sends of one request the provider is held, under Unit 83's rules for a transport hold (the collector
    releases it after an hour, at most six times in a UTC day, and each release allows one further send).
  - Charged at the batch price (USD 1 and 5 a million input and output tokens), cache writes at 1.25 times and reads at
    0.05 times the input price, settled from the reply's own counts, a cache write being a charge and never a hold.
  - The bench polls each batch until it ends, and no value depends on when it polls.

A submission is recorded before it is sent and again once the provider returns its identifier, so that a restart never
sends it twice. Where a process stopped after sending and before recording the identifier, the provider may hold a
batch that the run never recorded: its requests are then charged at their reservations, as Unit 83 charges an
interrupted attempt, and sent again in a follow-up batch, and the provider's own list of batches is read at the report
step (`read_untracked`) so that any such batch is listed and its replies, never read by the run, are saved by their
SHA-256, named in the report and published beside it (OPEN-CHOICES.md O9, following Unit 82's reviewed reading R-B8;
T4-research's D6, 9 November 2026). The provider keeps a batch's results for 29 days after it is created, so a batch
whose results can no longer be read is named in the report as listed and not readable.
"""
import datetime
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from p21base import providers as u83
from p21base.common import GateError, canonical, digest, load, now, save

from . import cfg, providers

ENGINE = 'claude-sonnet-5-5'
TERMINAL = 'ended'
UNTRACKED = 'untracked'
# The allowance each end of an unconfirmed submission's window is widened by, for the difference between this
# machine's clock and the provider's; which listed batch is kept is decided by its custom ids, never by its time alone.
UNTRACKED_ALLOWANCE_SECONDS = 3600
LIST_PAGES = 1000


def custom_id(slot_name):
    """The first 40 hexadecimal characters of the SHA-256 of the slot name (344-47)."""
    return hashlib.sha256(slot_name.encode('utf-8')).hexdigest()[:40]


def slot_name(engine, pair, block, round_number, role, attempt=1):
    """The engine, pair, block, round, role and attempt joined by colons (344-47)."""
    return ':'.join(str(part) for part in (engine, pair, block, round_number, role, attempt))


def error_kind(result):
    """'malformed' for an errored result with an invalid-request error, 'transport' for any other errored result."""
    error = result.get('error') if isinstance(result.get('error'), dict) else {}
    inner = error.get('error') if isinstance(error.get('error'), dict) else error
    kind = inner.get('type') if isinstance(inner, dict) else None
    return 'malformed' if kind in ('invalid_request_error', 'invalid_request') else 'transport'


class BatchRunner:
    """Runs one round's requests on the batch route to a final batch result for each. `client` is the synchronous
    providers.Client whose journal (and study lock) this shares. `http(method, url, body=None) -> (status, bytes)` may be
    given by the tests; the default sends with the key from the environment, refusing redirects."""

    def __init__(self, root, config, client, *, http=None, clock=None, sleep=None, on_event=None, expected=None):
        self.root = Path(root)
        self.config = config
        self.client = client
        self.spec = config['engines'][ENGINE]
        self.pcfg = config['providers'][cfg.ANTHROPIC]
        self.http = http or self._http
        self.clock = clock or cfg.utc_now
        self.sleep = sleep or time.sleep
        self.on_event = on_event
        self.expected = expected
        self.poll_seconds = config['batch']['poll_seconds']
        self.resends = config['batch']['resends_before_hold']
        self.opener = urllib.request.build_opener(u83.NoRedirect())

    # ---- HTTP
    def _http(self, method, url, body=None):
        secret = os.environ.get(self.pcfg['key_env'])
        if not secret:
            raise GateError(self.pcfg['key_env'] + ' is absent. Never put secrets in config or chat.')
        headers = providers.headers_for(cfg.ANTHROPIC, secret, self.pcfg)
        data = canonical(body) if body is not None else None
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=self.pcfg['read_timeout_seconds']) as response:
                return response.status, response.read(300_000_001)
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read(65536)
            except Exception:
                raw = b''
            return exc.code, raw

    def _event(self, record):
        if self.on_event is not None:
            self.on_event({'utc': now(), **record})

    # ---- Journal rows, one a send of a request
    def _row(self, item, send):
        jslot = item['slot'] + ('' if send == 1 else '#send%d' % send)
        params = item['params']
        ident = digest(canonical({'study': self.config['study_id'], 'engine': ENGINE, 'role': item['role'],
                                  'slot': jslot, 'route': 'batch', 'body': params}))
        return jslot, ident

    def _worst(self, item):
        return providers.reserve_amount(ENGINE, self.pcfg, item['params'], 'batch')

    def _state_path(self, label):
        return self.root / 'batches' / (label.replace(':', '_').replace('/', '_') + '.json')

    def _load_state(self, label, items):
        path = self._state_path(label)
        if path.exists():
            state = load(path)
            if sorted(state['slots']) != sorted(item['slot'] for item in items):
                raise GateError('a recorded batch round holds other requests than this one: ' + label)
            return state
        return {'label': label, 'slots': sorted(item['slot'] for item in items), 'submissions': [],
                'sends': {item['slot']: 0 for item in items}, 'final': {}}

    def _save_state(self, label, state):
        save(self._state_path(label), state)

    # ---- The round
    def run(self, label, items):
        """Send `items` ([{'slot', 'role', 'system', 'user', 'group'}]) as one round on the batch route and return
        {slot: result}, each the final batch result of its request (a Messages reply read by providers.normalise, or a
        hold). The caller reads the replies and makes any re-ask on the standard route."""
        by_slot = {}
        for item in items:
            if item['slot'] in by_slot:
                raise GateError('a slot appears twice in one round: ' + item['slot'])
            entry = dict(item)
            entry['params'] = providers.anthropic_params(item['system'], item['user'], self.spec['request_fields'])
            entry['custom_id'] = custom_id(item['slot'])
            by_slot[item['slot']] = entry
        ids = [e['custom_id'] for e in by_slot.values()]
        if len(set(ids)) != len(ids):
            raise GateError('two slots of one round share a custom_id')
        state = self._load_state(label, items)
        self._recover(label, state, by_slot)
        while True:
            pending = [by_slot[s] for s in sorted(by_slot) if s not in state['final']]
            if not pending:
                break
            self.client.check_allowed(ENGINE)
            if self.client.held(ENGINE):
                raise u83.ProviderHeld('provider anthropic is held; a recovery entry must release it first')
            part = self._first_part(pending)
            self._send(label, state, part, by_slot)
        out = {}
        for slot in sorted(by_slot):
            out[slot] = load(self.root / state['final'][slot])
        return out

    def _first_part(self, pending):
        """The largest first part that can be reserved: the whole batch if it fits; otherwise the anchors first, then
        whole pairs in order; a part that cannot hold the anchors and one pair's requests is not sent (344-47)."""
        worst = {item['slot']: self._worst(item)[1] for item in pending}
        headroom = self.client.headroom(ENGINE)
        if sum(worst.values()) <= headroom + 1e-12:
            return pending
        groups, order = {}, []
        for item in pending:
            key = item.get('group') or item['slot']
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(item)
        if 'anchors' in groups:
            order.remove('anchors')
            order.insert(0, 'anchors')
        part, used, pairs_taken = [], 0.0, 0
        for key in order:
            cost = sum(worst[i['slot']] for i in groups[key])
            if used + cost > headroom + 1e-12:
                break
            part.extend(groups[key])
            used += cost
            if key != 'anchors':
                pairs_taken += 1
        needs_pair = any(key != 'anchors' for key in order)
        if not part or (needs_pair and pairs_taken == 0):
            raise u83.CapReached('not even one pair\'s part of the batch can be reserved within Claude Sonnet 5.5\'s cap')
        self._event({'kind': 'batch_in_parts', 'engine': ENGINE, 'part_requests': len(part), 'pending': len(pending)})
        return part

    def _send(self, label, state, part, by_slot):
        """Reserve, record, submit, poll and read one part."""
        rows = []
        for item in part:
            send = state['sends'][item['slot']] + 1
            jslot, ident = self._row(item, send)
            n, reservation = self._worst(item)
            if self.client.ledger.get(ident) is None:
                try:
                    self.client.ledger.reserve(ident, self.spec['budget_key'], reservation,
                                               {'slot': jslot, 'role': item['role'], 'engine': ENGINE, 'route': 'batch',
                                                'custom_id': item['custom_id'], 'base_slot': item['slot'], 'send': send,
                                                'request_sha256': digest(canonical(item['params']))})
                except GateError as exc:
                    if 'exceed cap' in str(exc):
                        raise u83.CapReached('the cap of Claude Sonnet 5.5 would be passed') from exc
                    raise
                folder = self.root / 'private' / 'calls' / ident
                save(folder / 'request.json', {'custom_id': item['custom_id'], 'params': item['params']}, exclusive=True)
            rows.append({'slot': item['slot'], 'jslot': jslot, 'row': ident, 'send': send, 'envelope': n,
                         'reservation': reservation, 'custom_id': item['custom_id']})
        submission = {'n': len(state['submissions']) + 1, 'recorded_utc': cfg.iso(self.clock()), 'batch_id': None,
                      'rows': rows, 'state': 'intent'}
        state['submissions'].append(submission)
        for row in rows:
            state['sends'][row['slot']] = row['send']
        self._save_state(label, state)
        body = {'requests': [{'custom_id': r['custom_id'], 'params': by_slot[r['slot']]['params']} for r in rows]}
        sent_utc = cfg.iso(self.clock())
        status, raw = self._post_batch(body)
        if status == 'unconfirmed':
            submission['state'] = 'unconfirmed'
            submission['unconfirmed_utc'] = cfg.iso(self.clock())
            self._save_state(label, state)
            self._settle_unconfirmed(label, state, submission, by_slot)
            return
        if status == 'failed':
            # The provider said each time that it did not take the batch (HTTP 429, 529 or 5xx): not billed, and the
            # provider is held under Unit 83's rules for a transport hold.
            submission['state'] = 'not_sent'
            self._save_state(label, state)
            for row in rows:
                self._settle_row(row, {'status': 'batch_not_taken', 'text': '', 'input_tokens': None,
                                       'output_tokens': None}, by_slot[row['slot']], sent_utc, 'transport')
            self._event({'kind': 'transport_hold', 'engine': ENGINE, 'slot': 'batch-submit', 'request_id': rows[-1]['row'],
                         'status': 'batch not taken'})
            raise u83.TransportHold('the batch could not be submitted; recorded hold (request %s)' % rows[-1]['row'],
                                    rows[-1]['row'], self.spec['budget_key'])
        if status == 'stopped':
            # 344-55: the last day for calls (or a posted stop_at) came while the batch waited to be issued again. The
            # provider had said each time that it did not take the batch, so no request was billed; none is sent again,
            # and the stop ends Claude Sonnet 5.5's collection at its last completed pair (collect._stop_for).
            submission['state'] = 'not_sent'
            self._save_state(label, state)
            for row in rows:
                self._settle_row(row, {'status': 'batch_not_taken', 'text': '', 'input_tokens': None,
                                       'output_tokens': None}, by_slot[row['slot']], sent_utc, 'transport')
            raise raw
        if status == 'refused':
            submission['state'] = 'refused'
            submission['refusal'] = raw.decode('utf-8', 'replace')[:2000]
            self._save_state(label, state)
            for row in rows:
                self._settle_row(row, {'status': 'http_failure', 'http_status': 400, 'text': '', 'input_tokens': None,
                                       'output_tokens': None}, by_slot[row['slot']], sent_utc, 'malformed')
            raise u83.ProviderHeld('the provider refused the batch as malformed; recorded hold')
        batch = json.loads(raw)
        submission.update({'batch_id': batch.get('id'), 'state': 'submitted', 'sent_utc': sent_utc,
                           'created_at': batch.get('created_at')})
        self._save_state(label, state)
        self._finish_submission(label, state, submission, by_slot)

    def _post_batch(self, body):
        """POST the batch, issuing it again on Unit 83's schedule for the standard tier after a failure the provider
        states (HTTP 429, 529 or 5xx with a JSON error body): ('ok', bytes), ('refused', bytes) for another 4xx,
        ('unconfirmed', b'') where no reply says whether the provider accepted it (a time-out or a lost connection), or
        ('stopped', the exception) where the last day for calls or a posted stop_at came before it could be issued again."""
        delays = providers.RETRY_DELAYS[cfg.ANTHROPIC]
        for attempt in range(len(delays) + 1):
            try:
                status, raw = self.http('POST', self.pcfg['batch_endpoint'], body)
            except Exception as exc:
                self._event({'kind': 'batch_submit_unconfirmed', 'engine': ENGINE, 'error': type(exc).__name__})
                return 'unconfirmed', b''
            if 200 <= status < 300:
                return 'ok', raw
            if status in (408, 409, 425, 429, 529) or 500 <= status <= 599:
                self._event({'kind': 'retry', 'engine': ENGINE, 'slot': 'batch-submit', 'status': 'http_failure %d' % status})
                if attempt < len(delays):
                    self.sleep(delays[attempt])
                    try:
                        # 344-55: the last day for calls, and any posted stop_at, are read again before the POST is
                        # issued again, as the synchronous client reads them after every wait; run() read them before
                        # the first POST.
                        self.client.check_allowed(ENGINE)
                    except providers.EngineStopped as exc:
                        return 'stopped', exc
                    continue
                return 'failed', raw
            return 'refused', raw
        raise GateError('unreachable')

    def _poll(self, batch_id):
        url = self.pcfg['batch_endpoint'] + '/' + batch_id
        failures = 0
        while True:
            try:
                status, raw = self.http('GET', url)
            except Exception:
                status, raw = None, b''
            if status is not None and 200 <= status < 300:
                batch = json.loads(raw)
                if batch.get('processing_status') == TERMINAL:
                    return batch
                failures = 0
            else:
                failures += 1
                if failures > 60:
                    raise u83.TransportHold('a batch could not be read for an hour', batch_id, self.spec['budget_key'])
            self.sleep(self.poll_seconds)

    def _results(self, batch):
        url = batch.get('results_url') or (self.pcfg['batch_endpoint'] + '/' + batch['id'] + '/results')
        delays = providers.RETRY_DELAYS[cfg.ANTHROPIC]
        for attempt in range(len(delays) + 1):
            try:
                status, raw = self.http('GET', url)
            except Exception:
                status, raw = None, b''
            if status is not None and 200 <= status < 300:
                return raw
            if attempt < len(delays):
                self.sleep(delays[attempt])
        raise u83.TransportHold('the results of batch %s could not be read' % batch.get('id'), batch.get('id') or '-',
                                self.spec['budget_key'])

    def _finish_submission(self, label, state, submission, by_slot):
        folder = self.root / 'batches' / 'results'
        folder.mkdir(parents=True, exist_ok=True)
        results_path = folder / (submission['batch_id'] + '.jsonl')
        batch = self._poll(submission['batch_id'])
        if results_path.exists():
            raw = results_path.read_bytes()
        else:
            raw = self._results(batch)
            with results_path.open('xb') as handle:
                handle.write(raw)
        submission.update({'state': 'ended', 'ended_at': batch.get('ended_at'), 'request_counts': batch.get('request_counts'),
                           'results_sha256': hashlib.sha256(raw).hexdigest(), 'read_utc': cfg.iso(self.clock())})
        lines = {}
        for line in raw.decode('utf-8').splitlines():
            if line.strip():
                value = json.loads(line)
                lines[value.get('custom_id')] = value.get('result') or {}
        holds = []
        for row in submission['rows']:
            item = by_slot[row['slot']]
            result = lines.get(row['custom_id'])
            if result is None:
                record = {'status': 'batch_missing_from_results', 'text': '', 'input_tokens': None, 'output_tokens': None}
                outcome = 'transport'
            else:
                kind = result.get('type')
                if kind == 'succeeded':
                    record = providers.normalise_anthropic(result.get('message'), 'batch')
                    outcome = 'succeeded'
                elif kind in ('expired', 'canceled'):
                    record = {'status': 'batch_' + kind, 'text': '', 'input_tokens': None, 'output_tokens': None}
                    outcome = 'transport'
                elif kind == 'errored' and error_kind(result) == 'malformed':
                    record = {'status': 'http_failure', 'http_status': 400, 'text': '', 'input_tokens': None,
                              'output_tokens': None, 'batch_error': result.get('error')}
                    outcome = 'malformed'
                else:
                    record = {'status': 'batch_errored', 'text': '', 'input_tokens': None, 'output_tokens': None,
                              'batch_error': result.get('error')}
                    outcome = 'transport'
            record['batch_id'] = submission['batch_id']
            settled = self._settle_row(row, record, item, submission.get('sent_utc'), outcome)
            klass = u83.failure_class(settled) if outcome == 'succeeded' else None
            if outcome == 'succeeded' and klass is None:
                state['final'][row['slot']] = str((self.root / 'private' / 'calls' / row['row'] / 'result.json').relative_to(self.root))
            elif outcome == 'succeeded' and klass == 'hold':
                holds.append((row, settled))
        self._save_state(label, state)
        if holds:
            row, settled = holds[0]
            self._event({'kind': 'hold', 'engine': ENGINE, 'slot': row['jslot'], 'request_id': row['row'],
                         'status': settled['status']})
            raise u83.ProviderHeld('provider failure: %s; recorded hold (request %s)' % (settled['status'], row['row']))
        self._check_resends(state, submission, by_slot)

    def _settle_row(self, row, record, item, sent_utc, outcome):
        """Charge and settle one send. A succeeded result by Unit 83's settlement rules (providers.finish_charge on the
        batch route: a usable result, a transport failure settled by its class, or a hold); an expired, canceled or
        transport-errored send, or one the provider did not take, at zero, since the provider does not bill it; a
        malformed request held at its reservation."""
        folder = self.root / 'private' / 'calls' / row['row']
        if (folder / 'result.json').exists():
            return load(folder / 'result.json')
        record.update({'engine': ENGINE, 'provider': cfg.ANTHROPIC, 'requested_model': ENGINE, 'slot': row['jslot'],
                       'base_slot': item['slot'], 'role': item['role'], 'request_id': row['row'], 'route': 'batch',
                       'send': row['send'], 'custom_id': row['custom_id'], 'started_utc': sent_utc,
                       'reservation_usd': row['reservation'], 'input_reservation': row['envelope'], 'attempt': 1,
                       'received_utc': cfg.iso(self.clock())})
        if outcome == 'succeeded':
            amount = providers.finish_charge(ENGINE, record, self.pcfg, row['reservation'], row['envelope'], 'batch',
                                             self.expected)
            state = u83.journal_state(record)
        elif outcome == 'transport':
            amount = 0.0
            record['settlement_class'] = 'uncharged'
            record['journal_charge_usd'] = amount
            state = record['status']
        else:
            amount = row['reservation']
            record['journal_charge_usd'] = amount
            state = 'request_rejected'
        save(folder / 'result.json', record, exclusive=True)
        self.client.ledger.settle(row['row'], amount, state, {'result_path': str((folder / 'result.json').relative_to(self.root)),
                                                             'result_sha256': digest(canonical(record))})
        return record

    def _settle_unconfirmed(self, label, state, submission, by_slot):
        """A submission with no confirmed identifier: each request charged at its reservation, as an interrupted attempt
        is, and sent again in a follow-up batch (OPEN-CHOICES.md O9)."""
        for row in submission['rows']:
            folder = self.root / 'private' / 'calls' / row['row']
            if (folder / 'result.json').exists():
                continue
            record = {'status': 'interrupted_charged_in_full', 'text': '', 'input_tokens': None, 'output_tokens': None,
                      'engine': ENGINE, 'provider': cfg.ANTHROPIC, 'slot': row['jslot'], 'base_slot': row['slot'],
                      'role': by_slot[row['slot']]['role'], 'request_id': row['row'], 'route': 'batch',
                      'send': row['send'], 'custom_id': row['custom_id'], 'journal_charge_usd': row['reservation']}
            save(folder / 'result.json', record, exclusive=True)
            self.client.ledger.settle(row['row'], row['reservation'], 'interrupted_charged_in_full',
                                      {'result_path': str((folder / 'result.json').relative_to(self.root))})
        self._save_state(label, state)
        self._check_resends(state, submission, by_slot)

    def _check_resends(self, state, submission, by_slot):
        """After three re-sends of one request (four sends in all) the provider is held under Unit 83's rules for a
        transport hold; each later release allows one further send. A malformed request holds the provider at once."""
        released = self.client.ledger.released()
        for row in submission['rows']:
            if row['slot'] in state['final']:
                continue
            record = load(self.root / 'private' / 'calls' / row['row'] / 'result.json')
            if record['status'] == 'http_failure':
                self._event({'kind': 'hold', 'engine': ENGINE, 'slot': row['jslot'], 'request_id': row['row'],
                             'status': 'malformed request'})
                raise u83.ProviderHeld('a batch request was refused as malformed; recorded hold (request %s)' % row['row'])
            item = by_slot[row['slot']]
            sends = state['sends'][row['slot']]
            rows_of = [self._row(item, k)[1] for k in range(1, sends + 1)]
            freed = sum(1 for r in rows_of if r in released)
            if sends >= 1 + self.resends + freed:
                self._event({'kind': 'transport_hold', 'engine': ENGINE, 'slot': row['jslot'], 'request_id': row['row'],
                             'status': record['status']})
                raise u83.TransportHold('a batch request was sent %d times without a result; recorded hold (request %s)'
                                        % (sends, row['row']), row['row'], self.spec['budget_key'])
            self._event({'kind': 're_send', 'engine': ENGINE, 'slot': row['jslot'], 'status': record['status']})

    def _recover(self, label, state, by_slot):
        """On a restart: a submission recorded with its identifier is read to its end; one recorded without it is
        settled as unconfirmed; nothing is sent twice."""
        for submission in state['submissions']:
            if submission['state'] == 'submitted':
                self._finish_submission(label, state, submission, by_slot)
            elif submission['state'] == 'intent':
                submission['state'] = 'unconfirmed'
                submission['unconfirmed_utc'] = cfg.iso(self.clock())
                self._save_state(label, state)
                self._settle_unconfirmed(label, state, submission, by_slot)

    # ---- After the run: the batches the provider took without a recorded identifier (O9 with 344-86)
    def read_untracked(self):
        """Wherever a submission reads unconfirmed (the process stopped after sending, or the reply was lost), or is
        still at intent (the process stopped while it was being sent, and its round never ran again), the provider may
        hold a batch the run never recorded. At the report step the provider's list of batches is read (GET
        /v1/messages/batches, paged, newest first); a batch the run did not record, created inside such a submission's
        window (from the time its intent was recorded, before it was sent, to the time the run found it unconfirmed,
        or for one still at intent to the time the list is read, each end widened by the allowance for the two
        clocks), whose results hold only that submission's custom ids, is kept: its results are saved by their SHA-256
        under batches/untracked/, read into no analysis and named in the report, so that 344-86's "every request and
        reply" holds. Each result line is read for its custom_id only. The listing needs no paid client: `client` may
        be None. Returns the record written to batches/untracked/listing.json, or None where there is no such
        submission."""
        windows, recorded = unconfirmed_windows(self.root, cfg.iso(self.clock()))
        if not windows:
            return None
        allowance = datetime.timedelta(seconds=UNTRACKED_ALLOWANCE_SECONDS)
        for window in windows:
            window['from'] = cfg.parse_time(window['from_utc']) - allowance
            window['to'] = cfg.parse_time(window['to_utc']) + allowance
        listed, pages = self._list_batches(min(w['from'] for w in windows))
        folder = self.root / 'batches' / UNTRACKED
        folder.mkdir(parents=True, exist_ok=True)
        kept, set_aside, others = [], [], 0
        for batch in listed:
            ident, created = batch.get('id'), batch.get('created_at')
            if not isinstance(ident, str) or ident in recorded or not isinstance(created, str):
                continue
            moment = cfg.parse_time(created)
            matching = [w for w in windows if w['from'] <= moment <= w['to']]
            if not matching:
                continue
            row = {'batch_id': ident, 'created_at': created, 'request_counts': batch.get('request_counts'),
                   'submissions': ['%s, submission %d' % (w['label'], w['n']) for w in matching]}
            path = folder / (ident + '.jsonl')
            if path.exists():
                raw = path.read_bytes()
            else:
                try:
                    if batch.get('processing_status') != TERMINAL:
                        batch = self._poll(ident)
                    raw = self._results(batch)
                except u83.TransportHold as exc:
                    row['results'] = 'not readable: %s' % exc
                    set_aside.append(row)
                    continue
            ids = {json.loads(line).get('custom_id') for line in raw.decode('utf-8').splitlines() if line.strip()}
            allowed = set().union(*(set(w['custom_ids']) for w in matching))
            if not ids or not ids <= allowed:
                others += 1
                continue
            if not path.exists():
                with path.open('xb') as handle:
                    handle.write(raw)
            row.update(results_file=str(path.relative_to(self.root)), results_sha256=hashlib.sha256(raw).hexdigest(),
                       requests=len(ids), read_into_analysis=False)
            kept.append(row)
        record = {'utc': cfg.iso(self.clock()), 'allowance_seconds': UNTRACKED_ALLOWANCE_SECONDS,
                  'unconfirmed': [{k: w[k] for k in WINDOW_FIELDS} for w in windows],
                  'listed': len(listed), 'pages_read': pages, 'kept': kept, 'results_not_readable': set_aside,
                  'in_a_window_with_other_custom_ids': others,
                  'replies_read_for': 'the custom_id of each result line only, to match it to its submission'}
        save(folder / 'listing.json', record)
        self._event({'kind': 'untracked_batches_read', 'engine': ENGINE, 'kept': len(kept),
                     'not_readable': len(set_aside)})
        return record

    def _list_batches(self, earliest):
        """The provider's list of batches, newest first, page by page (limit, after_id; has_more, last_id), until a
        page reaches back before `earliest` or the list ends. Each page read is issued again on Unit 83's schedule for
        the standard tier; a page that cannot be read ends the listing, which the report step records as not readable."""
        delays = providers.RETRY_DELAYS[cfg.ANTHROPIC]
        out, pages, after = [], 0, None
        while pages < LIST_PAGES:
            url = self.pcfg['batch_endpoint'] + '?limit=100' + ('&after_id=' + urllib.parse.quote(after) if after else '')
            body = None
            for attempt in range(len(delays) + 1):
                try:
                    status, raw = self.http('GET', url)
                except Exception:
                    status, raw = None, b''
                if status is not None and 200 <= status < 300:
                    body = json.loads(raw)
                    break
                if attempt < len(delays):
                    self.sleep(delays[attempt])
            if body is None:
                raise GateError('no page was returned within the retries of the standard schedule')
            pages += 1
            data = [b for b in body.get('data') or [] if isinstance(b, dict)]
            out.extend(data)
            times = [cfg.parse_time(b['created_at']) for b in data if isinstance(b.get('created_at'), str)]
            if not body.get('has_more') or not body.get('last_id') or (times and min(times) < earliest):
                break
            after = body['last_id']
        return out, pages


WINDOW_FIELDS = ('label', 'n', 'state', 'from_utc', 'to_utc', 'requests', 'charged_at_reservation',
                 'reservations_unsettled', 'sent_again')


def _result_status(root, row):
    path = Path(root) / 'private' / 'calls' / row['row'] / 'result.json'
    return load(path).get('status') if path.exists() else None


def unconfirmed_windows(root, read_utc=None):
    """Every submission of the batch route with no identifier from the provider, with its window, its custom ids and
    what the records show of its requests, and the set of batch identifiers the run recorded, from each round's state
    file under batches/. A submission reads unconfirmed where no reply said whether the provider took it; one still at
    intent was recorded before it was sent and its round never ran again (the process stopped, and the study ended
    before that round was resumed), so its window runs to the time the list is read (`read_utc`). For each, the counts
    of its requests charged at their reservations, with reservations still unsettled in the journal, and sent again in
    a later submission of the same round."""
    root = Path(root)
    folder = root / 'batches'
    windows, recorded = [], set()
    for path in sorted(folder.glob('*.json')) if folder.is_dir() else []:
        state = load(path)
        submissions = state.get('submissions') or []
        for submission in submissions:
            if submission.get('batch_id'):
                recorded.add(submission['batch_id'])
        for submission in submissions:
            status = submission.get('state')
            if status not in ('unconfirmed', 'intent'):
                continue
            rows = submission.get('rows') or []
            end = submission.get('unconfirmed_utc') if status == 'unconfirmed' else read_utc
            later = {r['slot'] for s in submissions if (s.get('n') or 0) > (submission.get('n') or 0)
                     for r in s.get('rows') or []}
            settled = [_result_status(root, r) for r in rows]
            windows.append({'label': state.get('label'), 'n': submission.get('n'), 'state': status,
                            'from_utc': submission['recorded_utc'], 'to_utc': end or submission['recorded_utc'],
                            'custom_ids': sorted({r['custom_id'] for r in rows}), 'requests': len(rows),
                            'charged_at_reservation': settled.count('interrupted_charged_in_full'),
                            'reservations_unsettled': settled.count(None),
                            'sent_again': sum(1 for r in rows if r['slot'] in later)})
    return windows, recorded


def record_listing_not_readable(root, reason, clock=None):
    """Where the provider's list of batches cannot be read at the report step, that is recorded with its reason, so that
    the report is written all the same and says so (344-86); a list already read is kept."""
    folder = Path(root) / 'batches' / UNTRACKED
    path = folder / 'listing.json'
    if path.exists() and 'not_readable' not in load(path):
        return load(path)
    moment = cfg.iso((clock or cfg.utc_now)())
    windows, _ = unconfirmed_windows(root, moment)
    record = {'utc': moment, 'not_readable': reason, 'unconfirmed': [{k: w[k] for k in WINDOW_FIELDS} for w in windows],
              'listed': 0, 'pages_read': 0, 'kept': [], 'results_not_readable': [], 'in_a_window_with_other_custom_ids': 0}
    folder.mkdir(parents=True, exist_ok=True)
    save(path, record)
    return record
