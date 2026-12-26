"""The synchronous client for the three providers of Unit 83b (field 344-47), with no silent model fallback.

It is Unit 83's client (p21base/providers.py, reused by hash for everything this text leaves unchanged: the attempt
and recovery loop's rules, the failure and settlement classes, the journal states, the exceptions and the refused
redirects) read for three providers, as 344-47 requires ("The re-ask, the transport and failure rules and the recovery
rules are as registered for Unit 83, read for three providers"). What differs, sentence by sentence:

  - GPT-6 Luna (344-47): "the body registered for Unit 83", so Unit 83's own payload and normalise are called for it
    unchanged (the flex tier, the refusal item, the incomplete reasons max_output_tokens and content_filter), charged at
    USD 0.05 and 0.25 a million input and output tokens and reserved with input at 0.0625; Unit 83's flex schedule and
    read time-out.
  - Claude Sonnet 5.5's synchronous requests (344-47: "A re-ask is sent synchronously on the standard route (POST
    https://api.anthropic.com/v1/messages, the same params) at USD 2 and 10"; its transport and format checks at
    admission, OPEN-CHOICES.md O3): the params hold exactly model claude-sonnet-5-5; system, one text block holding the
    system text, marked cache_control ephemeral; messages, one user message; output_config.effort low; thinking
    adaptive; max_tokens 16000; no other field; header anthropic-version 2023-06-01. The reply's text is the text of
    its text blocks; thinking blocks are never read. Cache writes at 1.25 times and reads at 0.05 times the input
    price, settled from the reply's own counts, a cache write being a charge and never a hold (Unit 83's client held
    on any cache write: this is the changed part). The tier must read standard on this route, or be absent. The returned
    model must equal claude-sonnet-5-5. Reserved with its input at the cache-write price.
  - DeepSeek V4.1 Flash (344-47): the shared DeepSeek module (deepseek.py), profile 83b; Unit 83's schedule for the
    standard tier (30, 120 and 600 seconds) with a read time-out of 900 seconds; no attempt is started inside a peak
    window; reserved at the peak prices and settled from the reply's hit and miss counts; system_fingerprint kept.
  - Stops (344-55, stop_at): a posted price change, or a posted change of the build behind deepseek-flash, ends that
    provider's engine's collection only, from the time the change takes effect: from that time the engine makes no
    call. Unit 83's stop took a date alone and ended every engine. The last day for calls is 31 March 2027 (344-55):
    after it every call is refused with LastDayPassed, a permanent stop of the engine's collection (344-55 names the
    last day among the stops that leave an engine out of a look), never an error the run must recover from.
  - Every attempt records the time it was started (`started_utc`), and the record of a request carries its first
    attempt's time too, so that stop_at can find every pair any of whose calls was sent at or after a change. A fresh
    attempt also records the time its reply was read (`received_utc`), so that a replay after a restart reads the
    recorded time and never the replay's (344-83, the thirds).

Unusable replies (344-47): truncated (Anthropic's stop_reason max_tokens or model_context_window_exceeded; OpenAI's
status incomplete with reason max_output_tokens; DeepSeek's finish_reason length) and refused (Anthropic's stop_reason
refusal, its category recorded; OpenAI's refusal item or incomplete with content_filter; DeepSeek's content_filter) are
returned as usable results that are not ok, charged from their usage, and the collector re-asks them; any other stop or
finish reason is recorded with its word and the reply is unusable. An empty reply that carried output tokens is
unreadable; one with no output tokens is a transport failure, as registered for Unit 83.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from p21base import providers as u83
from p21base.common import GateError, canonical, digest, load, now, save
from p21base.ledger import Ledger, hold_study_lock

from . import cfg, deepseek

OPENAI, ANTHROPIC, DEEPSEEK = cfg.OPENAI, cfg.ANTHROPIC, cfg.DEEPSEEK
TransportHold, ProviderHeld, CapReached, EngineStopped = u83.TransportHold, u83.ProviderHeld, u83.CapReached, u83.EngineStopped
MODEL_CHANGED, TRUNCATED, REFUSED = u83.MODEL_CHANGED, u83.TRUNCATED, u83.REFUSED


class LastDayPassed(EngineStopped):
    """Field 344-55: the run must finish by 31 March 2027, and the registered configuration refuses every call after
    that date. The refusal ends the engine's collection at its last completed pair, a permanent stop recorded under its
    own reason (collect.STOP_LAST_DAY), as the other stops 344-55 names are."""

USER_AGENT = 'p21-lane-client'
OUTPUT_CAP = 16000

# The registered identity of each engine (344-47), checked against the configuration so that a changed configuration
# can never send another model or another body.
IDS = {'gpt-6-luna': OPENAI, 'claude-sonnet-5-5': ANTHROPIC, 'deepseek-flash': DEEPSEEK}
ENDPOINTS = {OPENAI: 'https://api.openai.com/v1/responses', ANTHROPIC: 'https://api.anthropic.com/v1/messages',
             DEEPSEEK: 'https://api.deepseek.com/chat/completions'}
ENVS = {OPENAI: 'OPENAI_API_KEY', ANTHROPIC: 'ANTHROPIC_API_KEY', DEEPSEEK: 'DEEPSEEK_API_KEY'}
RETRY_DELAYS = {OPENAI: (30, 120, 600, 1800, 3600), ANTHROPIC: (30, 120, 600), DEEPSEEK: (30, 120, 600)}
READ_TIMEOUTS = {OPENAI: 900, ANTHROPIC: 600, DEEPSEEK: 900}
ANTHROPIC_FIELDS = {'model': 'claude-sonnet-5-5', 'max_tokens': OUTPUT_CAP, 'output_config': {'effort': 'low'},
                    'thinking': {'type': 'adaptive'}}
ANTHROPIC_VERSION = '2023-06-01'
KEPT_HEADERS = {OPENAI: ('x-request-id', 'retry-after'), ANTHROPIC: ('request-id', 'retry-after'),
                DEEPSEEK: ('x-request-id', 'request-id', 'retry-after', 'x-ds-trace-id')}
KEPT_PREFIXES = {OPENAI: ('x-ratelimit-',), ANTHROPIC: ('anthropic-ratelimit-',), DEEPSEEK: ('x-ratelimit-',)}
STOPS = 'stop_at.json'


def anthropic_params(system, user, fields):
    """Claude Sonnet 5.5's params (344-47), for the batch route and the standard route alike."""
    if fields != ANTHROPIC_FIELDS:
        raise GateError('a request field differs from the registered fields of Claude Sonnet 5.5')
    if not isinstance(system, str) or not isinstance(user, str) or not system or not user:
        raise GateError('the system text and the user turn must be non-empty text')
    body = json.loads(json.dumps(ANTHROPIC_FIELDS))
    body['system'] = [{'type': 'text', 'text': system, 'cache_control': {'type': 'ephemeral'}}]
    body['messages'] = [{'role': 'user', 'content': user}]
    return body


def payload(engine, system, user, fields):
    """The request body of one engine from its registered fields; any other field or value is refused."""
    provider = IDS.get(engine)
    if provider == OPENAI:
        return u83.payload(u83.OPENAI, system, user, fields)
    if provider == ANTHROPIC:
        return anthropic_params(system, user, fields)
    if provider == DEEPSEEK:
        return deepseek.payload('83b', system, user, fields)
    raise GateError('unknown engine ' + str(engine))


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalise_anthropic(body, tier):
    """A Messages reply as one result record. `tier` is the route's tier: standard for the synchronous route, batch for
    a batch result; a stated tier other than it holds the provider (344-47)."""
    out = {'status': 'malformed', 'text': '', 'returned_model': None, 'input_tokens': None, 'output_tokens': None,
           'reasoning_tokens': None, 'response_id': None, 'served_tier': None, 'refusal_category': None,
           'stop_reason': None, 'cache_creation_input_tokens': None, 'cache_read_input_tokens': None,
           'base_input_tokens': None}
    if not isinstance(body, dict):
        return out
    out['returned_model'] = body.get('model') if isinstance(body.get('model'), str) else None
    out['response_id'] = body.get('id') if isinstance(body.get('id'), str) else None
    usage = body.get('usage') if isinstance(body.get('usage'), dict) else {}
    blocks = body.get('content') if isinstance(body.get('content'), list) else []
    text = ''.join(b.get('text', '') for b in blocks
                   if isinstance(b, dict) and b.get('type') == 'text' and isinstance(b.get('text'), str))
    base = _count(usage.get('input_tokens'))
    created = usage.get('cache_creation_input_tokens')
    read = usage.get('cache_read_input_tokens')
    created = 0 if created is None else _count(created)
    read = 0 if read is None else _count(read)
    inp = None if base is None or created is None or read is None else base + created + read
    outp = _count(usage.get('output_tokens'))
    details = usage.get('output_tokens_details')
    reasoning = _count(details.get('thinking_tokens')) if isinstance(details, dict) else None
    served = usage.get('service_tier')
    stop = body.get('stop_reason')
    out['stop_reason'] = stop if isinstance(stop, str) else None
    if not isinstance(stop, str):
        status = 'malformed'
    elif stop == 'end_turn':
        status = 'ok'
    elif stop in ('max_tokens', 'model_context_window_exceeded'):
        status = TRUNCATED
    elif stop == 'refusal':
        status = REFUSED
        details = body.get('stop_details') if isinstance(body.get('stop_details'), dict) else {}
        out['refusal_category'] = details.get('category') if isinstance(details.get('category'), str) else None
    else:
        status = stop
    out['served_tier'] = served if isinstance(served, str) else None
    if status == 'ok' and not text:
        status = 'empty_transport' if outp == 0 else 'empty_response'
    if inp is not None and served not in (tier, None):
        status = 'pricing_tier_mismatch'
    out.update({'status': status, 'text': text if status == 'ok' else '', 'reasoning_tokens': reasoning,
                'input_tokens': inp if outp is not None else None, 'output_tokens': outp if inp is not None else None,
                'base_input_tokens': base, 'cache_creation_input_tokens': created, 'cache_read_input_tokens': read})
    return out


def normalise(engine, body, *, tier=None):
    provider = IDS[engine]
    if provider == OPENAI:
        return u83.normalise(u83.OPENAI, body)
    if provider == ANTHROPIC:
        return normalise_anthropic(body, tier or 'standard')
    return deepseek.normalise('83b', body)


def anthropic_charge(result, pcfg, route):
    """Sonnet's charge from the reply's own counts (344-47): base input at the input price, cache writes at 1.25 times
    and cache reads at 0.05 times it, output at the output price; the batch route at half the standard prices."""
    if result.get('input_tokens') is None or result.get('output_tokens') is None:
        return None
    if route == 'batch':
        pin, pout = pcfg['batch_input_usd_per_million'], pcfg['batch_output_usd_per_million']
    else:
        pin, pout = pcfg['input_usd_per_million'], pcfg['output_usd_per_million']
    base = result.get('base_input_tokens') or 0
    created = result.get('cache_creation_input_tokens') or 0
    read = result.get('cache_read_input_tokens') or 0
    return (base * pin + created * pin * pcfg['cache_write_multiplier'] + read * pin * pcfg['cache_read_multiplier']
            + result['output_tokens'] * pout) / 1e6


def charge(engine, result, pcfg, route='standard'):
    provider = IDS[engine]
    if provider == ANTHROPIC:
        return anthropic_charge(result, pcfg, route)
    if result.get('input_tokens') is None or result.get('output_tokens') is None:
        return None
    if provider == DEEPSEEK:
        return deepseek.charge(result, pcfg)
    return (result['input_tokens'] * pcfg['input_usd_per_million'] + result['output_tokens'] * pcfg['output_usd_per_million']) / 1e6


def reserve_amount(engine, pcfg, request, route='standard'):
    """(input envelope, worst case) of one attempt (344-47 and Unit 83's rule): the body's bytes plus the margin of
    4,096 tokens at the reservation input price (Sonnet's at the cache-write price; DeepSeek's at the peak price), and
    the output cap of 16,000 tokens at the reservation output price."""
    n = len(canonical(request)) + int(pcfg['input_margin_tokens'])
    if n > pcfg['max_reserved_input_tokens']:
        raise GateError('request exceeds the frozen input envelope')
    if IDS[engine] == ANTHROPIC and route == 'batch':
        pin, pout = pcfg['batch_input_usd_per_million_reserve'], pcfg['batch_output_usd_per_million_reserve']
    else:
        pin, pout = pcfg['input_usd_per_million_reserve'], pcfg['output_usd_per_million_reserve']
    return n, (n * pin + OUTPUT_CAP * pout) / 1e6


def model_ok(engine, returned, expected):
    """The identifier rule (344-47): on Anthropic the model field must equal claude-sonnet-5-5; on every engine, after
    admission, it must equal the value admission recorded. At admission (344-47: "two must return a usable reply with
    the registered identifier"), GPT-6 Luna's reply and DeepSeek V4.1 Flash's may carry the registered identifier
    (gpt-6-luna, deepseek-flash) or a dated name that extends it, Unit 83's rule, and nothing else (T4-research's ruling
    on OPEN-CHOICES.md O4, 9 November 2026): a reply naming another model fails its transport check as model_changed."""
    if not isinstance(returned, str) or not returned:
        return False
    provider = IDS[engine]
    if provider == ANTHROPIC and returned != engine:
        return False
    if expected:
        return returned == expected
    if provider in (OPENAI, DEEPSEEK):
        return returned == engine or (returned.startswith(engine + '-') and returned[len(engine) + 1:].replace('-', '').isdigit())
    return True


def read_stops(root):
    """The stop_at entries (344-55): [{'provider', 'cause', 'effective_utc', 'written_utc'}]."""
    path = Path(root) / STOPS
    if not path.exists():
        return []
    value = load(path)
    return list(value.get('stops') or [])


def provider_stop(root, provider):
    """The earliest effective time of a stop_at for this provider, or None."""
    times = [cfg.parse_time(s['effective_utc']) for s in read_stops(root) if s.get('provider') == provider]
    return min(times) if times else None


def kept_headers(provider, headers):
    kept = {}
    if headers is None:
        return kept
    try:
        items = list(headers.items())
    except Exception:
        return kept
    for name, value in items:
        low = str(name).lower()
        if low in KEPT_HEADERS[provider] or any(low.startswith(p) for p in KEPT_PREFIXES[provider]):
            kept[low] = str(value)
    return kept


def _retry_after(kept):
    value = kept.get('retry-after')
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _error_fields(raw):
    try:
        body = json.loads(raw)
    except Exception:
        return {'error_body_json': False, 'error_type': None, 'error_code': None}
    error = body.get('error') if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return {'error_body_json': False, 'error_type': None, 'error_code': None}
    code = error.get('code')
    return {'error_body_json': True, 'error_type': error.get('type') if isinstance(error.get('type'), str) else None,
            'error_code': str(code) if code is not None else None}


def headers_for(provider, secret, pcfg):
    if provider == ANTHROPIC:
        return {'x-api-key': secret, 'anthropic-version': ANTHROPIC_VERSION, 'content-type': 'application/json',
                'user-agent': USER_AGENT}
    return {'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT}


def check_identity(config):
    """Every engine of the configuration is its registered identity, endpoint, key name, schedule and body."""
    for engine, spec in config['engines'].items():
        provider = IDS.get(engine)
        pcfg = config['providers'].get(spec.get('provider'))
        if provider is None or spec['provider'] != provider or spec['model'] != engine or pcfg is None:
            raise GateError('frozen engine identity mismatch: ' + engine)
        if pcfg['endpoint'] != ENDPOINTS[provider] or pcfg['key_env'] != ENVS[provider]:
            raise GateError('frozen provider address or key name mismatch: ' + engine)
        if tuple(pcfg['transport_delays_seconds']) != RETRY_DELAYS[provider] or pcfg['read_timeout_seconds'] != READ_TIMEOUTS[provider]:
            raise GateError('transport schedule or read time-out differs from the registered one: ' + engine)
        payload(engine, 'x', 'x', spec['request_fields'])
    return True


class Client:
    """One journalled HTTP exchange per numbered attempt, for every engine's synchronous requests, from several threads
    of one process. `call(slot, engine, role, system, user)` returns the usable result of one request, as Unit 83's
    client does. `opener`, `clock` and `sleep` may be given by the tests; `caps` are the budget keys' caps in force
    (the registered caps, or Sonnet's lower workspace limit read at the pre-flight, 344-47)."""

    def __init__(self, root, config, *, live=False, expected_models=None, sleep=None, on_event=None, opener=None,
                 clock=None, caps=None):
        if not live:
            raise GateError('paid calls disabled; the run passes live=True only from a step its gate allows')
        check_identity(config)
        self.root = Path(root)
        self.config = config
        self.engines = config['engines']
        self.providers = config['providers']
        self.expected = dict(expected_models or {})
        self.sleep = sleep if sleep is not None else time.sleep
        self.clock = clock if clock is not None else cfg.utc_now
        self.on_event = on_event
        self.lock_fd = hold_study_lock(self.root / 'private' / 'STUDY.lock')
        try:
            if caps is None:
                caps = {spec['budget_key']: float(spec['cap_usd']) for spec in self.engines.values()}
            for spec in self.engines.values():
                if caps[spec['budget_key']] > float(spec['cap_usd']) + 1e-9:
                    raise GateError('a cap in force exceeds the registered cap of ' + spec['budget_key'])
            self.ledger = Ledger(self.root / 'private' / 'requests.sqlite', caps, sum(caps.values()))
            if any(entry['action'] == 'abandon_study' for entry in self.ledger.recovery()['entries']):
                raise GateError('The recovery log records that the study was abandoned; no further paid call is made')
        except BaseException:
            self.close()
            raise
        self.opener = opener if opener is not None else urllib.request.build_opener(u83.NoRedirect())

    def close(self):
        fd = getattr(self, 'lock_fd', None)
        if fd is not None:
            self.lock_fd = None
            try:
                os.ftruncate(fd, 0)
            except OSError:
                pass
            os.close(fd)

    def held(self, engine):
        return self.ledger.holds_by_key().get(self.engines[engine]['budget_key'], [])

    def headroom(self, engine):
        return self.ledger.headroom(self.engines[engine]['budget_key'])

    def _event(self, record):
        if self.on_event is not None:
            self.on_event({'utc': now(), **record})

    def check_allowed(self, engine):
        """The last day for calls and this provider's stop_at (344-55)."""
        moment = self.clock()
        if cfg.last_call_passed(self.config, moment):
            raise LastDayPassed('the last day for calls (%s) has passed; the registered configuration refuses every '
                                'call, and %s\'s collection ends at its last completed pair'
                                % (self.config['last_call_day'], engine))
        stop = provider_stop(self.root, self.engines[engine]['provider'])
        if stop is not None and moment >= stop:
            raise EngineStopped('a posted change on %s takes effect at %s; %s makes no further call'
                                % (self.engines[engine]['provider'], cfg.iso(stop), engine))

    def _wait_off_peak(self, engine, provider):
        if provider != DEEPSEEK:
            return
        moment = self.clock()
        peaks = tuple(tuple(p) for p in self.providers[DEEPSEEK]['peak_hours_utc'])
        if deepseek.in_peak(moment, peaks):
            until = deepseek.next_off_peak(moment, peaks)
            seconds = max(1.0, (until - moment).total_seconds())
            self._event({'kind': 'peak_wait', 'engine': engine, 'until_utc': cfg.iso(until), 'seconds': seconds})
            self.sleep(seconds)

    def call(self, slot, engine, role, system, user):
        """The usable result of one request, issued as numbered attempts under Unit 83's recovery rules."""
        spec = self.engines[engine]
        provider = spec['provider']
        pcfg = self.providers[provider]
        key = spec['budget_key']
        if '#attempt' in slot:
            raise GateError('A slot name cannot carry an attempt mark')
        if self.held(engine):
            raise ProviderHeld('provider ' + provider + ' is held; a recovery entry must release it first')
        self.check_allowed(engine)
        reqbody = payload(engine, system, user, spec['request_fields'])
        delays = RETRY_DELAYS[provider]
        attempt, limit, wait, failed, first_started = 1, len(delays) + 1, 0.0, 0, None
        while attempt <= limit:
            aslot = u83.attempt_slot(slot, attempt)
            ident = digest(canonical({'study': self.config['study_id'], 'engine': engine, 'role': role, 'slot': aslot,
                                      'body': reqbody}))
            prior_slot = self.ledger.get_slot(key, role, aslot)
            row_id = ident if prior_slot is None else prior_slot['id']
            changed = row_id != ident
            different = ('The same paid slot has a different request body; preserve and reconcile, never issue twice '
                         '(journalled request ' + row_id + ')')
            folder = self.root / 'private' / 'calls' / row_id
            result_path = folder / 'result.json'
            prior = self.ledger.get(row_id)
            if prior is None:
                if wait:
                    self.sleep(wait)
                self.check_allowed(engine)
                self._wait_off_peak(engine, provider)
                self.check_allowed(engine)
                result = self._issue(engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody)
            elif prior['state'] == 'reserved':
                if changed:
                    raise GateError(different)
                result = self._resume(engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody, prior)
            else:
                if not result_path.exists():
                    raise GateError('journal/result mismatch; preserve and reconcile')
                result = load(result_path)
            first_started = first_started or result.get('started_utc')
            wait = 0.0
            if self.ledger.get(row_id)['state'] == 'held_released':
                limit = max(limit, attempt + 1)
                attempt += 1
                continue
            klass = u83.failure_class(result)
            if klass is None:
                if changed:
                    raise GateError(different)
                result['first_started_utc'] = first_started
                return result
            entry = self.ledger.released().get(row_id)
            label = result['status'] + (' ' + str(result['http_status']) if 'http_status' in result else '')
            if klass == 'hold' or changed:
                if entry is None:
                    if klass != 'hold':
                        raise GateError(different)
                    self._event({'kind': 'hold', 'engine': engine, 'slot': aslot, 'request_id': row_id, 'status': label})
                    raise ProviderHeld('provider failure: ' + label + '; recorded hold (request ' + row_id + ')')
                self._release(row_id, entry)
                limit = max(limit, attempt + 1)
            elif attempt >= limit:
                if entry is None:
                    self._event({'kind': 'transport_hold', 'engine': engine, 'slot': aslot, 'request_id': row_id,
                                 'status': label})
                    raise TransportHold('transport exhausted after ' + str(attempt) + ' attempts; recorded hold (request '
                                        + row_id + ')', row_id, key)
                self._release(row_id, entry)
                limit = attempt + 1
            else:
                failed += 1
                delay = delays[min(failed, len(delays)) - 1]
                after = result.get('retry_after_seconds')
                wait = float(max(delay, min(after, u83.RETRY_AFTER_CEILING))) if isinstance(after, (int, float)) and not isinstance(after, bool) else float(delay)
                if self.ledger.get_slot(key, role, u83.attempt_slot(slot, attempt + 1)) is None:
                    self._event({'kind': 'retry', 'engine': engine, 'slot': aslot, 'request_id': row_id,
                                 'status': label, 'settlement': result.get('settlement_class'), 'wait_seconds': wait})
            attempt += 1
        raise GateError('attempt sequence ended without a result; preserve and reconcile')

    def _release(self, ident, entry):
        row = self.ledger.get(ident)
        floor = max(row['reservation'], row['charge'] if row['charge'] is not None else 0.0)
        self.ledger.reconcile(ident, max(floor, float(entry['reconciled_charge_usd'])), 'held_released', entry)

    def _issue(self, engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody):
        secret = os.environ.get(pcfg['key_env'])
        if not secret:
            raise GateError(pcfg['key_env'] + ' is absent. Never put secrets in config or chat.')
        n, reservation = reserve_amount(engine, pcfg, reqbody)
        try:
            self.ledger.reserve(ident, spec['budget_key'], reservation,
                                {'slot': aslot, 'role': role, 'engine': engine, 'route': 'standard',
                                 'request_sha256': digest(canonical(reqbody)), 'base_slot': slot, 'attempt': attempt})
        except GateError as exc:
            if 'exceed cap' in str(exc):
                raise CapReached('this lane\'s cap for ' + provider + ' would be passed') from exc
            raise
        save(folder / 'request.json', reqbody, exclusive=True)
        started, start, kept = cfg.iso(self.clock()), time.monotonic(), {}
        request = urllib.request.Request(pcfg['endpoint'], data=canonical(reqbody),
                                         headers=headers_for(provider, secret, pcfg), method='POST')
        try:
            with self.opener.open(request, timeout=pcfg['read_timeout_seconds']) as response:
                kept = kept_headers(provider, response.headers)
                raw = response.read(8_000_001)
            if len(raw) > 8_000_000:
                raise GateError('response exceeds byte envelope')
            with (folder / 'response.json').open('xb') as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            result = normalise(engine, json.loads(raw), tier='standard')
        except urllib.error.HTTPError as exc:
            kept = kept_headers(provider, exc.headers)
            try:
                raw = exc.read(65536)
            except Exception:
                raw = b''
            (folder / 'http_error.txt').write_bytes(raw)
            result = {'status': 'http_failure', 'http_status': exc.code, 'text': '', 'input_tokens': None,
                      'output_tokens': None, **_error_fields(raw)}
        except GateError:
            raise
        except Exception as exc:
            result = {'status': 'transport_unknown', 'exception_type': type(exc).__name__, 'text': '',
                      'input_tokens': None, 'output_tokens': None}
        # The time the reply was read, kept in result.json so that a replay reads it and never the replay's own time
        # (344-83: the thirds rank each pair by the time the last reply of the pair was received).
        result['received_utc'] = cfg.iso(self.clock())
        result['headers'] = kept
        result['retry_after_seconds'] = _retry_after(kept)
        return self._finish(engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, n, reservation,
                            result, started, time.monotonic() - start)

    def _resume(self, engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody, prior):
        result_path = folder / 'result.json'
        if result_path.exists():
            result = load(result_path)
            if result.get('request_id') != ident or 'journal_charge_usd' not in result:
                raise GateError('journal/result mismatch; preserve and reconcile')
            self.ledger.settle(ident, result['journal_charge_usd'], u83.journal_state(result),
                               {'result_path': str(result_path.relative_to(self.root)),
                                'result_sha256': digest(canonical(result)), 'settled_after_restart_utc': now()})
            return result
        n, reservation = reserve_amount(engine, pcfg, reqbody)
        if abs(reservation - prior['reservation']) > 1e-12:
            raise GateError('journal reservation differs from the request envelope; preserve and reconcile')
        if (folder / 'response.json').exists():
            try:
                result = normalise(engine, json.loads((folder / 'response.json').read_bytes()), tier='standard')
            except Exception as exc:
                result = {'status': 'transport_unknown', 'exception_type': type(exc).__name__, 'text': '',
                          'input_tokens': None, 'output_tokens': None}
            result['completed_from_saved_response'] = True
        else:
            result = {'status': 'interrupted_charged_in_full', 'text': '', 'input_tokens': None, 'output_tokens': None}
        result['headers'] = {}
        result['retry_after_seconds'] = None
        result['settled_after_restart_utc'] = now()
        return self._finish(engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, n, reservation,
                            result, prior['created'], None)

    def _finish(self, engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, n, reservation, result,
                started, elapsed):
        """Check, charge, save and settle one attempt (Unit 83's _finish, read for three providers)."""
        result.update({'engine': engine, 'provider': provider, 'requested_model': spec['model'], 'slot': aslot,
                       'role': role, 'request_id': ident, 'started_utc': started, 'elapsed_seconds': elapsed,
                       'reservation_usd': reservation, 'input_reservation': n, 'base_slot': slot, 'attempt': attempt,
                       'route': 'standard'})
        settled = finish_charge(engine, result, pcfg, reservation, n, 'standard', self.expected.get(engine))
        save(folder / 'result.json', result, exclusive=True)
        self.ledger.settle(ident, settled, u83.journal_state(result),
                           {'result_path': str((folder / 'result.json').relative_to(self.root)),
                            'result_sha256': digest(canonical(result))})
        return result


def finish_charge(engine, result, pcfg, reservation, envelope, route, expected):
    """Unit 83's settlement rules for one attempt, read for three providers and both of Sonnet's routes: the charge
    from the reply's counts; a charge or count above the reservation is `reservation_exceeded`, a hold; a reply whose
    model fails the identifier rule is `model_changed`, settled at no less than its reservation; a transport failure is
    settled by its class (uncharged, from usage, or at its reservation); a tier mismatch keeps its reservation counting
    until reconciliation; every other hold is charged at no less than its reservation. Writes 'journal_charge_usd'."""
    inp, out = result.get('input_tokens'), result.get('output_tokens')
    amount = None
    if inp is not None and out is not None:
        amount = charge(engine, result, pcfg, route)
        result['ledger_charge_usd'] = amount
        if result['status'] not in u83.TRANSPORT_STATUSES and (amount > reservation + 1e-9 or inp > envelope or out > OUTPUT_CAP):
            result['status'] = 'reservation_exceeded'
    elif result['status'] not in u83.NO_RESPONSE:
        result['status'] = 'usage_missing'
    if (result['status'] not in u83.NO_RESPONSE + u83.HOLD_STATUSES and inp is not None
            and not model_ok(engine, result.get('returned_model'), expected)):
        result['status'] = MODEL_CHANGED
    klass = u83.failure_class(result)
    if klass == 'transport':
        settle = u83.settlement_class(result)
        result['settlement_class'] = settle
        amount = 0.0 if settle == 'uncharged' else (amount if settle == 'usage' and amount is not None else reservation)
    elif klass == 'hold':
        if result['status'] == 'pricing_tier_mismatch':
            if amount is not None:
                result['unconfirmed_registered_tariff_estimate_usd'] = result.pop('ledger_charge_usd', None)
            result['billing_reconciliation_required'] = True
            amount = None
        elif amount is not None:
            amount = max(amount, reservation)
    elif result['status'] == MODEL_CHANGED:
        amount = max(amount, reservation) if amount is not None else reservation
    if klass is not None:
        result['failure_class'] = klass
    result['journal_charge_usd'] = amount
    return amount
