"""The synchronous clients: DeepSeek (the calibrator, off-peak only) and Gemini 3.6 Flash (the calibrator's registered
alternate), written to the interface of Unit 83's Anthropic and OpenAI clients (`p21base.providers`), so that a later
study can carry them unchanged (design 3.1, 5.4, 6.1, 11.1, 11.2 and 12 item 2; text 344-47; A6 item 2).

The interface, as Unit 83's: module functions `payload(provider, system, user, fields, scaling=False)`,
`normalise(provider, body)`, `output_cap(provider, fields)`, `reserve_amount(provider_cfg, provider, request)`; and
`Client(root, config, live=..., expected_models=..., sleep=..., on_event=...)` whose `call(slot, engine, role, system,
user)` returns the usable result of one request, issued as numbered attempts, each one journalled HTTP exchange;
`held(engine)` and `headroom(engine)`; and the same exceptions (`TransportHold`, `ProviderHeld`, `CapReached`,
`EngineStopped`, imported from Unit 83's module so that a caller that catches one catches it for every provider), with
`AccountRefused`, a `ProviderHeld`, added. The result record has Unit 83's fields, with `system_fingerprint` and
`finish_reason` added.

The scaling-class call (text 344-40; design 5.1; the review's ruling on D-2): the engines `C-scale` and `C-alt-scale`
alone send Unit 06's response-format field, as Unit 06's extraction step sends it (`collector_ac.build_request`):
`response_format` `{"type": "json_object"}` to DeepSeek, `generationConfig.responseMimeType` `application/json` to the
alternate. Every other body of the calibrator refuses the field, as it refuses any field outside its registered ones.

Recovery, blind to outcomes (design 6.1, 11.2): a transport failure (HTTP 408, 409, 425, 429, 5xx or 529, a time-out,
a connection error, a body that is not JSON, or an empty reply with no output tokens) is issued again after 30, 120 and
600 seconds, each wait the larger of that delay and the provider's `retry-after` (at most 3,600 seconds); after the last
attempt the call raises TransportHold. A request the provider rejects as malformed or unauthorised, missing usage or a
charge above its reservation holds the provider until a valid entry in the journal's append-only recovery log names
the attempt. A refusal of the account itself (HTTP 402 or 403, or an error named billing_error, permission_error or
insufficient_quota: reading R-A1) raises AccountRefused: it is journalled as `account_refused`, which is not a hold, so
that the calibrator's registered alternate can take its role (text 344-47), and the client makes no further call of
that engine. An attempt that an earlier process reserved and did not settle is completed from its saved response, or
charged in full and issued again when no response was saved. A call the journal cannot reserve within its key's cap is
not issued and raises CapReached; the cap's stop, like a posted price change's, is written to the deviation record once
an engine in each process (344-79).

Off-peak (DeepSeek, design 3.1): no attempt starts in the provider's peak hours, 01:00 to 04:00 and 06:00 to 10:00 UTC on
weekdays; the client waits for the next off-peak minute instead, and logs the wait. The journal reserves each call at
the peak prices in case a call straddles the boundary.

The model field: the calibrator's served version (`model`, `system_fingerprint`) is recorded with every reply and never
stops anything, since its decisions enter no analysis (design 3.1). When a later study passes `expected_models`, a reply
whose model differs is returned with the status `model_changed`, as in Unit 83's client.

Nothing here opens a network address unless the client is built with live=True; the fixtures pass an opener that
answers from memory, and set no real key.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from p21base.common import GateError, canonical, digest, load, now, save
from p21base.ledger import Ledger, hold_study_lock
from p21base.providers import (CapReached, EngineStopped, NoRedirect, ProviderHeld, TransportHold, attempt_slot,
                               failure_class, journal_state, settlement_class)

from . import parse


class AccountRefused(ProviderHeld):
    """The provider refused the account itself (payment, permission or balance): before the first panel call an
    admission failure (text 344-47; reading R-A1), never a hold of the budget key."""

DEEPSEEK = 'deepseek'
GOOGLE = 'google'
ENDPOINTS = {DEEPSEEK: 'https://api.deepseek.com/chat/completions',
             GOOGLE: 'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent'}
MODEL_ENDPOINTS = {DEEPSEEK: 'https://api.deepseek.com/models',
                   GOOGLE: 'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash'}
IDS = {DEEPSEEK: 'deepseek-flash', GOOGLE: 'gemini-3.6-flash'}
ENVS = {DEEPSEEK: 'DEEPSEEK_API_KEY', GOOGLE: 'GEMINI_API_KEY'}
TIERS = {DEEPSEEK: 'off-peak', GOOGLE: 'standard'}
USER_AGENT = 'unit82-client'
RETRY_DELAYS = {'off-peak': (30, 120, 600), 'standard': (30, 120, 600)}
RETRY_AFTER_CEILING = 3600
PEAK_HOURS_UTC = ((1, 4), (6, 10))
MODEL_CHANGED = 'model_changed'
TRUNCATED = 'truncated'
REFUSED = 'refused'

# The registered request fields (design 3.1). The output bound may be 8,000 or, for the scaling-class step, 16,000.
REGISTERED = {
    DEEPSEEK: {'model': 'deepseek-flash', 'max_tokens': 8000, 'reasoning_effort': 'low', 'thinking': {'type': 'enabled'}},
    GOOGLE: {'maxOutputTokens': 8000, 'thinkingLevel': 'LOW'},
}
OUTPUT_BOUNDS = (8000, 16000)
# Unit 06's response-format field (collector_ac.build_request), sent on the scaling-class call only (D-2's ruling).
SCALING_ENGINES = ('C-scale', 'C-alt-scale')
SCALING_FORMAT = {DEEPSEEK: ('response_format', {'type': 'json_object'}),
                  GOOGLE: ('responseMimeType', 'application/json')}
KEPT_HEADERS = ('x-request-id', 'request-id', 'retry-after', 'x-ds-trace-id')
KEPT_HEADER_PREFIXES = ('x-ratelimit-',)


def payload(provider: str, system: str, user: str, fields: dict[str, Any], scaling: bool = False) -> dict[str, Any]:
    """The request body from the registered fields; a field outside them, or changed (other than the output bound
    within OUTPUT_BOUNDS), is refused. Unit 06's response-format field is admitted only when `scaling` is true, which
    the client sets for the scaling-class engines alone."""
    if provider not in REGISTERED:
        raise GateError('unknown provider')
    registered = REGISTERED[provider]
    format_name, format_value = SCALING_FORMAT[provider]
    if set(fields) != set(registered) | ({format_name} if scaling else set()):
        raise GateError('request fields differ from the registered fields')
    bound_name = 'max_tokens' if provider == DEEPSEEK else 'maxOutputTokens'
    for name, value in fields.items():
        if name == bound_name:
            if value not in OUTPUT_BOUNDS:
                raise GateError('the output bound is 8,000 tokens, or 16,000 for the scaling-class step')
        elif name == format_name:
            if value != format_value:
                raise GateError('the scaling-class call sends Unit 06\'s response format and no other')
        elif value != registered[name]:
            raise GateError('a request field differs from its registered value: ' + name)
    if not isinstance(system, str) or not isinstance(user, str) or not system or not user:
        raise GateError('the system text and the user turn must be non-empty text')
    if provider == DEEPSEEK:
        body = json.loads(json.dumps(fields))
        body['messages'] = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
        return body
    generation = {'maxOutputTokens': fields['maxOutputTokens'],
                  'thinkingConfig': {'thinkingLevel': fields['thinkingLevel']}}
    if scaling:
        generation[format_name] = format_value
    return {'systemInstruction': {'parts': [{'text': system}]},
            'contents': [{'role': 'user', 'parts': [{'text': user}]}],
            'generationConfig': generation}


def output_cap(provider: str, fields: dict[str, Any] | None = None) -> int:
    fields = fields or REGISTERED[provider]
    return int(fields['max_tokens'] if provider == DEEPSEEK else fields['maxOutputTokens'])


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalise(provider: str, body: Any) -> dict[str, Any]:
    """The provider's reply as one result record in Unit 83's shape. Text is gathered only from the visible message
    (DeepSeek's `content`, never its `reasoning_content`; Gemini's parts that are not thought)."""
    out = {'status': 'malformed', 'text': '', 'returned_model': None, 'input_tokens': None, 'output_tokens': None,
           'reasoning_tokens': None, 'response_id': None, 'served_tier': None, 'refusal_category': None,
           'system_fingerprint': None, 'finish_reason': None}
    if not isinstance(body, dict):
        return out
    if provider == DEEPSEEK:
        out['returned_model'] = body.get('model') if isinstance(body.get('model'), str) else None
        out['response_id'] = body.get('id') if isinstance(body.get('id'), str) else None
        out['system_fingerprint'] = body.get('system_fingerprint') if isinstance(body.get('system_fingerprint'), str) else None
        usage = body.get('usage') if isinstance(body.get('usage'), dict) else {}
        inp, outp = _count(usage.get('prompt_tokens')), _count(usage.get('completion_tokens'))
        details = usage.get('completion_tokens_details')
        out['reasoning_tokens'] = _count(details.get('reasoning_tokens')) if isinstance(details, dict) else None
        choices = body.get('choices')
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        message = choice.get('message') if isinstance(choice, dict) and isinstance(choice.get('message'), dict) else None
        finish = choice.get('finish_reason') if isinstance(choice, dict) else None
        out['finish_reason'] = finish
        if message is None or not (message.get('content') is None or isinstance(message.get('content'), str)):
            status = 'malformed'
        elif finish == 'stop':
            status = 'ok'
        elif finish in ('length', 'insufficient_system_resource'):
            status = TRUNCATED
        elif finish == 'content_filter':
            status = REFUSED
        elif isinstance(finish, str):
            status = 'abnormal_finish'
        else:
            status = 'malformed'
        text = (message or {}).get('content') or ''
    elif provider == GOOGLE:
        out['returned_model'] = body.get('modelVersion') if isinstance(body.get('modelVersion'), str) else None
        out['response_id'] = body.get('responseId') if isinstance(body.get('responseId'), str) else None
        meta = body.get('usageMetadata') if isinstance(body.get('usageMetadata'), dict) else {}
        inp = _count(meta.get('promptTokenCount'))
        visible, thoughts = _count(meta.get('candidatesTokenCount')), _count(meta.get('thoughtsTokenCount'))
        outp = None if visible is None and thoughts is None else (visible or 0) + (thoughts or 0)
        out['reasoning_tokens'] = thoughts
        candidates = body.get('candidates') if isinstance(body.get('candidates'), list) else []
        text = ''
        if not candidates:
            status = REFUSED
            feedback = body.get('promptFeedback') if isinstance(body.get('promptFeedback'), dict) else {}
            out['refusal_category'] = feedback.get('blockReason') if isinstance(feedback.get('blockReason'), str) else None
        else:
            cand = candidates[0] if isinstance(candidates[0], dict) else {}
            content = cand.get('content') if isinstance(cand.get('content'), dict) else {}
            parts = content.get('parts') if isinstance(content.get('parts'), list) else []
            text = ''.join(p.get('text', '') for p in parts
                           if isinstance(p, dict) and not p.get('thought') and isinstance(p.get('text'), str))
            finish = cand.get('finishReason')
            out['finish_reason'] = finish
            status = ('ok' if finish == 'STOP' else TRUNCATED if finish == 'MAX_TOKENS'
                      else REFUSED if isinstance(finish, str) else 'malformed')
            if status == REFUSED:
                out['refusal_category'] = finish
    else:
        raise GateError('unknown provider')
    if status == 'ok' and not text.strip():
        status = 'empty_transport' if outp == 0 else 'empty_response'
    out.update({'status': status, 'text': text, 'input_tokens': inp if outp is not None else None,
                'output_tokens': outp if inp is not None else None})
    return out


def reserve_amount(provider_cfg: dict[str, Any], provider: str, request: dict[str, Any]) -> tuple[int, float]:
    """The worst case of one request: its input envelope (the body's bytes plus a margin: a token covers at least one
    byte) at the worst-case input price, and its output bound at the worst-case output price."""
    n = len(canonical(request)) + int(provider_cfg['input_margin_tokens'])
    if n > provider_cfg['max_reserved_input_tokens']:
        raise GateError('request exceeds the frozen input envelope')
    if provider == DEEPSEEK:
        out = int(request['max_tokens'])
    else:
        out = int(request['generationConfig']['maxOutputTokens'])
    return n, (n * provider_cfg['input_usd_per_million_reserve'] + out * provider_cfg['output_usd_per_million_reserve']) / 1e6


def in_peak(when: datetime.datetime) -> bool:
    """DeepSeek's peak hours: weekdays (Monday to Friday), 01:00 to 04:00 and 06:00 to 10:00 UTC."""
    when = when.astimezone(datetime.timezone.utc)
    if when.weekday() >= 5:
        return False
    return any(start <= when.hour < end for start, end in PEAK_HOURS_UTC)


def next_off_peak(when: datetime.datetime) -> datetime.datetime:
    """The first whole minute at or after `when` that is off-peak."""
    when = when.astimezone(datetime.timezone.utc).replace(second=0, microsecond=0)
    for _ in range(7 * 24 * 60):
        if not in_peak(when):
            return when
        when += datetime.timedelta(minutes=1)
    raise GateError('no off-peak minute within a week')


def _kept_headers(headers: Any) -> dict[str, str]:
    kept = {}
    if headers is None:
        return kept
    try:
        items = list(headers.items())
    except Exception:
        return kept
    for name, value in items:
        low = str(name).lower()
        if low in KEPT_HEADERS or any(low.startswith(p) for p in KEPT_HEADER_PREFIXES):
            kept[low] = str(value)
    return kept


def _retry_after(kept: dict[str, str]) -> float | None:
    value = kept.get('retry-after')
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None
    return seconds if seconds is not None and math.isfinite(seconds) and seconds > 0 else None


def _error_fields(raw: bytes) -> dict[str, Any]:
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


class Client:
    """One journalled HTTP exchange per numbered attempt, for the synchronous engines.

    `config` holds 'study_id', 'pricing_valid_through' (a date; later calls are refused), 'engines' (each: provider,
    model, budget_key, cap_usd, request_fields) and 'providers' (each: endpoint, key_env, tier,
    transport_delays_seconds, read_timeout_seconds, input_margin_tokens, max_reserved_input_tokens,
    input_usd_per_million, output_usd_per_million, input_usd_per_million_reserve, output_usd_per_million_reserve).
    `opener` and `clock` may be given for the fixtures; `ledger` lets one process share its journal with the batch
    collector (the caller then holds the study lock)."""

    def __init__(self, root: str | Path, config: dict[str, Any], *, live: bool = False,
                 expected_models: dict[str, str] | None = None, sleep: Any = None, on_event: Any = None,
                 opener: Any = None, clock: Any = None, ledger: Ledger | None = None):
        if not live:
            raise GateError('paid calls disabled; the run passes live=True only from a step its gate allows')
        self.root = Path(root)
        self.config = config
        self.engines = config['engines']
        self.providers = config['providers']
        self.expected = dict(expected_models or {})
        self.sleep = sleep if sleep is not None else time.sleep
        self.clock = clock if clock is not None else (lambda: datetime.datetime.now(datetime.timezone.utc))
        self.on_event = on_event
        for engine, spec in self.engines.items():
            provider = spec['provider']
            pcfg = self.providers[provider]
            if spec['model'] != IDS[provider] or pcfg['endpoint'] != ENDPOINTS[provider] or pcfg['key_env'] != ENVS[provider]:
                raise GateError('frozen provider identity mismatch: ' + engine)
            if tuple(pcfg['transport_delays_seconds']) != RETRY_DELAYS[TIERS[provider]] or pcfg['tier'] != TIERS[provider]:
                raise GateError('transport schedule or tier differs from the registered one: ' + engine)
            payload(provider, 'x', 'x', spec['request_fields'], scaling=engine in SCALING_ENGINES)
        self.refused: set[str] = set()       # engines whose account the provider refused in this process (R-A1)
        self.stopped: set[str] = set()       # engines a posted price change stopped in this process (344-79)
        self.capped: set[str] = set()        # engines the cap stopped in this process (344-79)
        self._stop_lock = threading.Lock()
        self.lock_fd = None
        if ledger is None:
            self.lock_fd = hold_study_lock(self.root / 'private' / 'STUDY.lock')
            try:
                caps = {spec['budget_key']: float(spec['cap_usd']) for spec in self.engines.values()}
                self.ledger = Ledger(self.root / 'private' / 'requests.sqlite', caps, sum(caps.values()))
            except BaseException:
                self.close()
                raise
        else:
            self.ledger = ledger
        if any(entry['action'] == 'abandon_study' for entry in self.ledger.recovery()['entries']):
            self.close()
            raise GateError('The recovery log records that the study was abandoned; no further paid call is made')
        self.opener = opener if opener is not None else urllib.request.build_opener(NoRedirect())

    def close(self) -> None:
        fd = getattr(self, 'lock_fd', None)
        if fd is not None:
            self.lock_fd = None
            try:
                os.ftruncate(fd, 0)
            except OSError:
                pass
            os.close(fd)

    def held(self, engine: str) -> list[str]:
        return self.ledger.holds_by_key().get(self.engines[engine]['budget_key'], [])

    def headroom(self, engine: str) -> float:
        return self.ledger.headroom(self.engines[engine]['budget_key'])

    def _event(self, record: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event({'utc': now(), **record})

    def _stop_date(self) -> str | None:
        path = self.root / 'stop_at.json'
        if not path.exists():
            return None
        value = load(path).get('date')
        return value if isinstance(value, str) else None

    def _check_stop(self, engine: str) -> None:
        when = self._stop_date()
        if when is not None and self.clock().date().isoformat() >= when:
            with self._stop_lock:
                first = engine not in self.stopped
                self.stopped.add(engine)
            if first:
                # The stop is written once an engine in each process, as it happens (344-79).
                self._event({'kind': 'stop', 'engine': engine, 'reason': 'a posted price change takes effect on ' + when})
            raise EngineStopped('a posted price change takes effect on ' + when + '; ' + engine + ' makes no further call')

    def _cap_stop(self, engine: str, key: str) -> None:
        """The journal cannot reserve the engine's next call within its key's cap, so the cap stops the engine; the stop
        is written once an engine in each process, as it happens (344-55, 344-79)."""
        with self._stop_lock:
            first = engine not in self.capped
            self.capped.add(engine)
        if first:
            self._event({'kind': 'stop', 'engine': engine, 'reason': 'the cap of ' + key + ' would be passed'})

    def _wait_off_peak(self, engine: str, provider: str) -> None:
        if provider != DEEPSEEK:
            return
        moment = self.clock()
        if in_peak(moment):
            until = next_off_peak(moment)
            seconds = max(1.0, (until - moment).total_seconds())
            self._event({'kind': 'peak_wait', 'engine': engine, 'until_utc': until.isoformat(), 'seconds': seconds})
            self.sleep(seconds)

    def call(self, slot: str, engine: str, role: str, system: str, user: str) -> dict[str, Any]:
        """Return the usable result of one request, issuing numbered attempts under the recovery rules."""
        spec = self.engines[engine]
        provider = spec['provider']
        pcfg = self.providers[provider]
        key = spec['budget_key']
        if self.clock().date().isoformat() > self.config['pricing_valid_through']:
            raise GateError('Price snapshot expired; re-freeze before a new study, never silently change an active design')
        if '#attempt' in slot:
            raise GateError('A slot name cannot carry an attempt mark')
        if engine in self.refused:
            raise AccountRefused('the provider refused the account of ' + engine + ' earlier in this run; no further '
                                 'call of it is made')
        if self.held(engine):
            raise ProviderHeld('provider ' + provider + ' is held; a recovery entry must release it first')
        self._check_stop(engine)
        reqbody = payload(provider, system, user, spec['request_fields'], scaling=engine in SCALING_ENGINES)
        delays = RETRY_DELAYS[TIERS[provider]]
        attempt, limit, wait, failed = 1, len(delays) + 1, 0.0, 0
        while attempt <= limit:
            aslot = attempt_slot(slot, attempt)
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
                self._check_stop(engine)
                self._wait_off_peak(engine, provider)
                result = self._issue(engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody)
            elif prior['state'] == 'reserved':
                if changed:
                    raise GateError(different)
                result = self._resume(engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody, prior)
            else:
                if not result_path.exists():
                    raise GateError('journal/result mismatch; preserve and reconcile')
                result = load(result_path)
            wait = 0.0
            if self.ledger.get(row_id)['state'] == 'held_released':
                limit = max(limit, attempt + 1)
                attempt += 1
                continue
            klass = failure_class(result)
            if klass is None:
                if changed:
                    raise GateError(different)
                return result
            entry = self.ledger.released().get(row_id)
            label = result['status'] + (' ' + str(result['http_status']) if 'http_status' in result else '')
            if klass == 'hold' or changed:
                if entry is None:
                    if klass != 'hold':
                        raise GateError(different)
                    if result.get('account_refusal'):
                        self.refused.add(engine)
                        self._event({'kind': 'stop', 'engine': engine, 'slot': aslot, 'request_id': row_id,
                                     'status': label, 'reason': 'the provider refused the account'})
                        raise AccountRefused('the provider refused the account: ' + label + ' (request ' + row_id + ')')
                    self._event({'kind': 'hold', 'engine': engine, 'slot': aslot, 'request_id': row_id, 'status': label})
                    raise ProviderHeld('provider failure: ' + label + '; recorded hold (request ' + row_id + ')')
                self._release(row_id, entry, engine, aslot)
                limit = max(limit, attempt + 1)
            elif attempt >= limit:
                if entry is None:
                    self._event({'kind': 'transport_hold', 'engine': engine, 'slot': aslot, 'request_id': row_id,
                                 'status': label})
                    raise TransportHold('transport exhausted after ' + str(attempt) + ' attempts; recorded hold (request '
                                        + row_id + ')', row_id, key)
                self._release(row_id, entry, engine, aslot)
                limit = attempt + 1
            else:
                failed += 1
                delay = delays[min(failed, len(delays)) - 1]
                after = result.get('retry_after_seconds')
                wait = float(max(delay, min(after, RETRY_AFTER_CEILING))) if isinstance(after, (int, float)) else float(delay)
                self._event({'kind': 'retry', 'engine': engine, 'slot': aslot, 'request_id': row_id, 'status': label,
                             'settlement': result.get('settlement_class'), 'wait_seconds': wait})
            attempt += 1
        raise GateError('attempt sequence ended without a result; preserve and reconcile')

    def _release(self, ident: str, entry: dict[str, Any], engine: str | None = None, slot: str | None = None) -> None:
        """Release a held attempt that a recovery entry names, and write the release to the deviation record as it
        happens (344-79)."""
        row = self.ledger.get(ident)
        floor = max(row['reservation'], row['charge'] if row['charge'] is not None else 0.0)
        self.ledger.reconcile(ident, max(floor, float(entry['reconciled_charge_usd'])), 'held_released', entry)
        self._event({'kind': 'release', 'engine': engine, 'slot': slot, 'request_id': ident,
                     'cause': entry.get('cause'), 'action': entry.get('action')})

    def _request(self, provider: str, pcfg: dict[str, Any], secret: str, reqbody: dict[str, Any]):
        data = canonical(reqbody)
        if provider == DEEPSEEK:
            headers = {'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT}
        else:
            headers = {'x-goog-api-key': secret, 'Content-Type': 'application/json', 'User-Agent': USER_AGENT}
        return urllib.request.Request(pcfg['endpoint'], data=data, headers=headers, method='POST')

    def _issue(self, engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, reqbody):
        secret = os.environ.get(pcfg['key_env'])
        if not secret:
            raise GateError(pcfg['key_env'] + ' is absent. Never put secrets in config or chat.')
        n, reservation = reserve_amount(pcfg, provider, reqbody)
        try:
            self.ledger.reserve(ident, spec['budget_key'], reservation,
                                {'slot': aslot, 'role': role, 'engine': engine, 'request_sha256': digest(canonical(reqbody)),
                                 'base_slot': slot, 'attempt': attempt})
        except GateError as exc:
            if 'exceed cap' in str(exc):
                self._cap_stop(engine, spec['budget_key'])
                raise CapReached('the cap for ' + provider + ' would be passed') from exc
            raise
        save(folder / 'request.json', reqbody, exclusive=True)
        started, start, kept = now(), time.monotonic(), {}
        try:
            with self.opener.open(self._request(provider, pcfg, secret, reqbody),
                                  timeout=pcfg['read_timeout_seconds']) as response:
                kept = _kept_headers(response.headers)
                raw = response.read(8_000_001)
            if len(raw) > 8_000_000:
                raise GateError('response exceeds byte envelope')
            with (folder / 'response.json').open('xb') as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            result = normalise(provider, json.loads(raw))
        except urllib.error.HTTPError as exc:
            kept = _kept_headers(exc.headers)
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
            state = 'account_refused' if result.get('account_refusal') else journal_state(result)
            self.ledger.settle(ident, result['journal_charge_usd'], state,
                               {'result_path': str(result_path.relative_to(self.root)),
                                'result_sha256': digest(canonical(result)), 'settled_after_restart_utc': now()})
            return result
        n, reservation = reserve_amount(pcfg, provider, reqbody)
        if abs(reservation - prior['reservation']) > 1e-12:
            raise GateError('journal reservation differs from the request envelope; preserve and reconcile')
        if (folder / 'response.json').exists():
            try:
                result = normalise(provider, json.loads((folder / 'response.json').read_bytes()))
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

    def _model_ok(self, engine: str, provider: str, returned: Any) -> bool:
        expected = self.expected.get(engine)
        if not expected:
            return True
        return isinstance(returned, str) and returned == expected

    def _finish(self, engine, spec, provider, pcfg, role, slot, aslot, attempt, ident, folder, n, reservation, result,
                started, elapsed):
        """Check, charge, save and settle one attempt."""
        status = result['status']
        if status in ('ok', TRUNCATED, REFUSED, 'empty_response', 'abnormal_finish') and not self._model_ok(
                engine, provider, result.get('returned_model')):
            result['status'] = MODEL_CHANGED
        klass = failure_class(result)
        charge = None
        if klass == 'transport':
            sclass = settlement_class(result)
            result['settlement_class'] = sclass
            if sclass == 'uncharged':
                charge = 0.0
            elif sclass == 'usage':
                charge = (result['input_tokens'] * pcfg['input_usd_per_million']
                          + result['output_tokens'] * pcfg['output_usd_per_million']) / 1e6
            else:
                charge = reservation
        elif klass == 'hold':
            charge = reservation
        else:
            if result.get('input_tokens') is None or result.get('output_tokens') is None:
                result['status'] = 'usage_missing'
                charge = reservation
            else:
                charge = (result['input_tokens'] * pcfg['input_usd_per_million']
                          + result['output_tokens'] * pcfg['output_usd_per_million']) / 1e6
                if charge > reservation + 1e-12:
                    result['status'] = 'reservation_exceeded'
                    charge = reservation
        result.update({'request_id': ident, 'slot': aslot, 'base_slot': slot, 'attempt': attempt, 'engine': engine,
                       'role': role, 'provider': provider, 'reserved_input_tokens': n, 'reservation_usd': reservation,
                       'journal_charge_usd': charge, 'started_utc': started, 'elapsed_seconds': elapsed,
                       'finished_utc': now()})
        state = journal_state(result)
        if klass == 'hold' and result.get('status') == 'http_failure' and parse.account_refusal(
                result.get('http_status'), result.get('error_type'), result.get('error_code')):
            # A refusal of the account itself is an admission failure, never a hold of the budget key (R-A1).
            result['account_refusal'] = True
            state = 'account_refused'
        save(folder / 'result.json', result)
        self.ledger.settle(ident, charge, state,
                           {'result_path': str((folder / 'result.json').relative_to(self.root)),
                            'result_sha256': digest(canonical(result))})
        return result
