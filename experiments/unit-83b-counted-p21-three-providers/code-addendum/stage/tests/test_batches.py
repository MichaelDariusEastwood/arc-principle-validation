"""Claude Sonnet 5.5 on the Message Batches route (344-47): custom ids, the reservation and its parts, each result
type, re-sends and their hold, an unconfirmed submission and a restart; with a stand-in batch interface."""
import datetime
import hashlib
import json
import re
import urllib.parse

from p21base import providers as u83p
from p21b import batches, providers

from support83b import FakeClock, anthropic_body, keys, load_config, temp_root

UTC = datetime.timezone.utc
ENDPOINT = 'https://api.anthropic.com/v1/messages/batches'


class BatchAPI:
    """A stand-in for the Message Batches interface. `behaviour(custom_id, params, n)` gives the n-th result for a
    custom id (n counts that id's sends)."""

    def __init__(self, behaviour, post_failures=()):
        self.behaviour = behaviour
        self.batches, self.posts, self.sends = {}, [], {}
        self.post_failures = list(post_failures)

    def __call__(self, method, url, body=None):
        if method == 'POST':
            if self.post_failures:
                failure = self.post_failures.pop(0)
                if isinstance(failure, Exception):
                    raise failure
                return failure, b'{"error":{"type":"overloaded_error"}}'
            ident = 'msgbatch_%d' % (len(self.batches) + 1)
            self.batches[ident] = body['requests']
            self.posts.append(body)
            return 200, json.dumps({'id': ident, 'processing_status': 'in_progress', 'created_at': '2026-12-05T12:00:00Z'}).encode()
        ident = url[len(ENDPOINT) + 1:].split('/')[0]
        if url.endswith('/results'):
            lines = []
            for request in self.batches[ident]:
                cid = request['custom_id']
                self.sends[cid] = self.sends.get(cid, 0) + 1
                lines.append(json.dumps({'custom_id': cid, 'result': self.behaviour(cid, request['params'], self.sends[cid])}))
            return 200, ('\n'.join(lines) + '\n').encode()
        return 200, json.dumps({'id': ident, 'processing_status': 'ended', 'results_url': ENDPOINT + '/' + ident + '/results',
                                'request_counts': {'succeeded': len(self.batches[ident])}, 'ended_at': 'x'}).encode()


def succeeded(text='Checked.\nACCEPT', **kwargs):
    return {'type': 'succeeded', 'message': anthropic_body(text, tier='batch', **kwargs)}


def runner(api, caps=None):
    keys()
    clock = FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
    root = temp_root('p21b-batch-')
    client = providers.Client(root, load_config(), live=True, clock=clock, sleep=clock.sleep, caps=caps)
    return batches.BatchRunner(root, load_config(), client, http=api, clock=clock, sleep=clock.sleep), client


def items(n, pairs=2, anchors=0):
    out = []
    for i in range(anchors):
        out.append({'slot': 'claude-sonnet-5-5:anchor:s1:b1:PM:%d:1' % (i + 1), 'role': 'M', 'system': 'SYSTEM',
                    'user': 'ANCHOR', 'group': 'anchors'})
    for p in range(1, pairs + 1):
        for i in range(n):
            out.append({'slot': 'claude-sonnet-5-5:%d:1:1:%s:1' % (p, 'CMTWN'[i]), 'role': 'CMTWN'[i], 'system': 'SYSTEM',
                        'user': 'USER %d %d' % (p, i), 'group': 'pair%d' % p})
    return out


def test_a_custom_id_is_forty_hexadecimal_characters_of_the_slots_sha256():
    slot = batches.slot_name('claude-sonnet-5-5', 12, 2, 6, 'N', 1)
    assert slot == 'claude-sonnet-5-5:12:2:6:N:1'
    assert batches.custom_id(slot) == hashlib.sha256(slot.encode()).hexdigest()[:40]
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}', batches.custom_id(slot))


def test_a_round_is_one_batch_charged_at_the_batch_price():
    api = BatchAPI(lambda cid, params, n: succeeded(usage=(40, 800, 0, 30)))
    run, client = runner(api)
    try:
        results = run.run('claude-sonnet-5-5:s1:r1', items(3))
        assert len(api.posts) == 1 and len(api.posts[0]['requests']) == 6
        params = api.posts[0]['requests'][0]['params']
        assert params['model'] == 'claude-sonnet-5-5' and params['system'][0]['cache_control'] == {'type': 'ephemeral'}
        assert set(params) == {'model', 'max_tokens', 'output_config', 'thinking', 'system', 'messages'}
        for result in results.values():
            assert result['status'] == 'ok' and result['route'] == 'batch'
            assert abs(result['journal_charge_usd'] - (40 * 1.0 + 800 * 1.25 + 30 * 5.0) / 1e6) < 1e-15
            assert result['custom_id'] == batches.custom_id(result['base_slot'])
    finally:
        client.close()


def test_expired_and_canceled_requests_are_sent_again_in_a_follow_up_batch():
    def behaviour(cid, params, n):
        if params['messages'][0]['content'].endswith('1 1') and n == 1:
            return {'type': 'expired'}
        if params['messages'][0]['content'].endswith('2 0') and n == 1:
            return {'type': 'canceled'}
        return succeeded()
    api = BatchAPI(behaviour)
    run, client = runner(api)
    try:
        results = run.run('label', items(2))
        assert len(api.posts) == 2 and len(api.posts[1]['requests']) == 2
        assert all(r['status'] == 'ok' for r in results.values())
        assert len([r for r in results.values() if r['send'] == 2]) == 2
    finally:
        client.close()


def test_an_invalid_request_holds_the_provider():
    api = BatchAPI(lambda cid, params, n: {'type': 'errored', 'error': {'type': 'error', 'error': {'type': 'invalid_request_error'}}})
    run, client = runner(api)
    try:
        try:
            run.run('label', items(1, pairs=1))
        except u83p.ProviderHeld:
            pass
        else:
            raise AssertionError('a malformed request did not hold the provider')
        assert client.held('claude-sonnet-5-5')
    finally:
        client.close()


def test_three_re_sends_hold_the_provider_and_a_release_allows_one_more():
    def behaviour(cid, params, n):
        if n <= 4:
            return {'type': 'errored', 'error': {'type': 'error', 'error': {'type': 'api_error'}}}
        return succeeded()
    api = BatchAPI(behaviour)
    run, client = runner(api)
    try:
        try:
            run.run('label', items(1, pairs=1))
        except u83p.TransportHold as hold:
            row = hold.row_id
        else:
            raise AssertionError('four failed sends did not hold the provider')
        assert len(api.posts) == 4
        with (run.root / 'private' / 'recovery_log.jsonl').open('a') as handle:
            handle.write(json.dumps({'utc': '2026-12-05T13:00:00+00:00', 'request_id': row, 'cause': 'transport_hold_auto_release',
                                     'action': 'reissue', 'reconciled_charge_usd': 0.0,
                                     'written_without_reading_any_score': True}) + '\n')
        results = run.run('label', items(1, pairs=1))
        assert len(api.posts) == 5 and list(results.values())[0]['status'] == 'ok'
    finally:
        client.close()


def test_a_batch_that_cannot_be_reserved_whole_goes_in_parts_anchors_first():
    api = BatchAPI(lambda cid, params, n: succeeded())
    config = load_config()
    caps = {config['engines'][e]['budget_key']: config['engines'][e]['cap_usd'] for e in config['engines']}
    caps['41-D-COUNTED-v0.2/anthropic'] = 0.45
    run, client = runner(api, caps=caps)
    try:
        results = run.run('label', items(2, pairs=3, anchors=2))
        assert len(api.posts) >= 2
        first = [r['params']['messages'][0]['content'] for r in api.posts[0]['requests']]
        assert first[:2] == ['ANCHOR', 'ANCHOR']
        assert len(results) == 8 and all(r['status'] == 'ok' for r in results.values())
    finally:
        client.close()
    caps['41-D-COUNTED-v0.2/anthropic'] = 0.05
    run, client = runner(BatchAPI(lambda cid, params, n: succeeded()), caps=caps)
    try:
        try:
            run.run('label', items(2, pairs=1, anchors=2))
        except u83p.CapReached:
            pass
        else:
            raise AssertionError('a part that could not hold one pair was sent')
    finally:
        client.close()


def test_an_unconfirmed_submission_is_charged_and_sent_again():
    api = BatchAPI(lambda cid, params, n: succeeded(), post_failures=[TimeoutError('read timed out')])
    run, client = runner(api)
    try:
        results = run.run('label', items(1, pairs=2))
        assert len(api.posts) == 1 and all(r['send'] == 2 for r in results.values())
        spent = client.ledger.totals()['41-D-COUNTED-v0.2/anthropic']
        assert spent > sum(r['reservation_usd'] for r in results.values())
    finally:
        client.close()


def test_a_restart_reads_a_submitted_batch_and_sends_nothing_twice():
    api = BatchAPI(lambda cid, params, n: succeeded())
    run, client = runner(api)
    try:
        first = run.run('label', items(2))
        again = batches.BatchRunner(run.root, run.config, client, http=api, clock=run.clock, sleep=run.sleep)
        second = again.run('label', items(2))
        assert len(api.posts) == 1 and first == second
    finally:
        client.close()


def test_a_batch_result_on_another_tier_holds_the_provider():
    api = BatchAPI(lambda cid, params, n: {'type': 'succeeded', 'message': anthropic_body('ACCEPT', tier='priority')})
    run, client = runner(api)
    try:
        try:
            run.run('label', items(1, pairs=1))
        except u83p.ProviderHeld:
            pass
        else:
            raise AssertionError('a result on another tier did not hold the provider')
    finally:
        client.close()


class ListingBatchAPI(BatchAPI):
    """The stand-in batch interface with the provider's list of batches (newest first, `page` a page, paged by
    after_id, as GET /v1/messages/batches pages) and the first `lost` submissions taken by the provider while the
    reply to the run is lost."""

    def __init__(self, behaviour, clock, lost=1, page=1):
        super().__init__(behaviour)
        self.clock, self.lost, self.page = clock, lost, page
        self.created, self.lists = {}, []

    def __call__(self, method, url, body=None):
        if method == 'POST':
            status, raw = super().__call__(method, url, body)
            ident = json.loads(raw)['id']
            self.created[ident] = self.clock().isoformat().replace('+00:00', 'Z')
            if self.lost:
                self.lost -= 1
                raise TimeoutError('the reply was lost after the provider took the batch')
            return status, raw
        if url.startswith(ENDPOINT + '?'):
            self.lists.append(url)
            query = urllib.parse.parse_qs(url.split('?', 1)[1])
            newest_first = list(reversed(list(self.created)))
            if 'after_id' in query:
                newest_first = newest_first[newest_first.index(query['after_id'][0]) + 1:]
            page = newest_first[:self.page]
            data = [{'id': ident, 'type': 'message_batch', 'processing_status': 'ended',
                     'created_at': self.created[ident], 'request_counts': {'succeeded': len(self.batches[ident])},
                     'results_url': ENDPOINT + '/' + ident + '/results'} for ident in page]
            return 200, json.dumps({'data': data, 'has_more': len(newest_first) > len(page),
                                    'first_id': page[0] if page else None,
                                    'last_id': page[-1] if page else None}).encode()
        return super().__call__(method, url, body)


def test_after_the_run_the_batches_an_unconfirmed_submission_left_are_listed_and_saved_unread():
    """D6 (T4-research, 9 November 2026), O9 with 344-86: where a submission reads unconfirmed, the provider's list of
    batches is read at the report step; a batch it took from that submission, which the run never recorded, is saved
    by its SHA-256, read into no analysis and named in the report."""
    from p21b import projection, sentences
    clock = FakeClock(datetime.datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
    api = ListingBatchAPI(lambda cid, params, n: succeeded(), clock)
    keys()
    root = temp_root('p21b-batch-')
    config = load_config()
    client = providers.Client(root, config, live=True, clock=clock, sleep=clock.sleep)
    try:
        run = batches.BatchRunner(root, config, client, http=api, clock=clock, sleep=clock.sleep)
        assert run.read_untracked() is None
        results = run.run('claude-sonnet-5-5:s1:r1', items(1, pairs=2))
        assert len(api.created) == 2 and all(r['send'] == 2 for r in results.values())
        windows, recorded = batches.unconfirmed_windows(root)
        assert len(windows) == 1 and recorded == {'msgbatch_2'}
        rows = len(projection.journal_rows(root, '41-D-COUNTED-v0.2/anthropic'))
        calls = sorted(p.name for p in (root / 'private' / 'calls').iterdir())
        record = run.read_untracked()
        assert len(api.lists) == 2 and record['listed'] == 2 and record['pages_read'] == 2
        assert [k['batch_id'] for k in record['kept']] == ['msgbatch_1'] and record['results_not_readable'] == []
        kept = record['kept'][0]
        saved = (root / kept['results_file']).read_bytes()
        assert hashlib.sha256(saved).hexdigest() == kept['results_sha256'] and kept['requests'] == 2
        assert kept['read_into_analysis'] is False
        assert len(projection.journal_rows(root, '41-D-COUNTED-v0.2/anthropic')) == rows
        assert sorted(p.name for p in (root / 'private' / 'calls').iterdir()) == calls
        text = sentences.report(root, config).read_text('utf-8')
        assert 'Batches the provider took without a recorded identifier (344-86)' in text
        assert 'msgbatch_1' in text and kept['results_sha256'] in text
    finally:
        client.close()


# ---- T4-research's delta read of r3 (9 November 2026): a submission left at intent (N6) and the batch POST issued again
# after the last day for calls (N5).

class GetOnly:
    """A stand-in for the provider's list of batches and their results, GET only: `held` is [(batch id, created_at,
    [custom ids])]."""

    def __init__(self, held):
        self.held, self.calls = held, []

    def __call__(self, method, url, body=None):
        self.calls.append(method)
        assert method == 'GET', 'the listing makes no POST'
        if '?' in url:
            data = [{'id': ident, 'created_at': created, 'processing_status': 'ended',
                     'request_counts': {'succeeded': len(ids)}, 'results_url': ENDPOINT + '/' + ident + '/results'}
                    for ident, created, ids in self.held]
            return 200, json.dumps({'data': data, 'has_more': False,
                                    'last_id': data[-1]['id'] if data else None}).encode()
        ident = url.split('/')[-2]
        ids = [ids for name, created, ids in self.held if name == ident][0]
        return 200, ''.join(json.dumps({'custom_id': cid, 'result': {'type': 'succeeded'}}) + '\n' for cid in ids).encode()


def test_a_submission_left_at_intent_is_listed_as_one_that_reads_unconfirmed():
    """N6 (T4-research's delta read of r3), O9 with 344-86: the process stopped between recording a submission's intent
    and the provider's answer, and the round never ran again, so the submission is still at intent. The provider's
    list of batches is read for it too, from the time its intent was recorded to the time the list is read, without
    the paid client, and a batch the provider took from it is kept."""
    from p21b import cfg
    from p21base.common import save
    clock = FakeClock(datetime.datetime(2026, 12, 6, 9, 0, tzinfo=UTC))
    root = temp_root('p21b-batch-')
    slots = ['claude-sonnet-5-5:3:1:1:C:1', 'claude-sonnet-5-5:3:2:1:C:1']
    rows = [{'slot': s, 'jslot': s, 'row': 'intent-%d' % i, 'send': 1, 'envelope': 100, 'reservation': 0.25,
             'custom_id': batches.custom_id(s)} for i, s in enumerate(slots)]
    save(root / 'batches' / 'claude-sonnet-5-5_s2_r1.json',
         {'label': 'claude-sonnet-5-5:s2:r1', 'slots': slots, 'sends': {s: 1 for s in slots}, 'final': {},
          'submissions': [{'n': 1, 'recorded_utc': '2026-12-05T18:00:00Z', 'batch_id': None, 'rows': rows,
                           'state': 'intent'}]})
    api = GetOnly([('msgbatch_taken', '2026-12-05T18:00:04Z', [r['custom_id'] for r in rows])])
    run = batches.BatchRunner(root, load_config(), None, http=api, clock=clock, sleep=clock.sleep)
    record = run.read_untracked()
    assert record is not None and [k['batch_id'] for k in record['kept']] == ['msgbatch_taken']
    window = record['unconfirmed'][0]
    assert window['state'] == 'intent' and cfg.parse_time(window['to_utc']) == clock()
    assert (window['reservations_unsettled'], window['charged_at_reservation'], window['sent_again']) == (2, 0, 0)
    assert api.calls == ['GET', 'GET']


def test_a_batch_post_is_not_issued_again_after_the_last_day_for_calls():
    """N5 (T4-research's delta read of r3), 344-55 ("the registered configuration refuses every call after that date"):
    a batch POST the provider answers with HTTP 529 at 23:59:50 on 31 March 2027 is not issued again after midnight;
    its requests are settled as not taken, at no charge, and the last day ends Claude Sonnet 5.5's collection."""
    from p21b import projection
    api = BatchAPI(lambda cid, params, n: succeeded(), post_failures=[529])
    keys()
    clock = FakeClock(datetime.datetime(2027, 3, 31, 23, 59, 50, tzinfo=UTC))
    root = temp_root('p21b-batch-')
    client = providers.Client(root, load_config(), live=True, clock=clock, sleep=clock.sleep)
    try:
        run = batches.BatchRunner(root, load_config(), client, http=api, clock=clock, sleep=clock.sleep)
        try:
            run.run('claude-sonnet-5-5:s1:r1', items(1, pairs=1))
        except providers.LastDayPassed:
            pass
        else:
            raise AssertionError('the batch was issued again after the last day for calls')
        assert api.posts == [] and api.post_failures == []
        rows = projection.journal_rows(root, '41-D-COUNTED-v0.2/anthropic')
        assert rows and all(r['state'] == 'batch_not_taken' and r['charge'] == 0 for r in rows)
    finally:
        client.close()
