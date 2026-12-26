"""Reading a reply (text 344-47, "Reading a reply"; design 6.1).

The decision is read from the reply's visible text only: the text blocks of Anthropic's content, OpenAI's output text,
DeepSeek's message content and the alternate's non-thought text parts; never the reasoning. Each line is stripped of
white space and of the characters asterisk, underscore and backtick at either end, and the decision is the last line
that matches, without regard to case, ACCEPT alone, or REJECT followed by optional spaces, a colon and the rest of the
line. A reply with no such line, a reply cut at the cap (Anthropic stop reason max_tokens; OpenAI status incomplete;
DeepSeek finish reason length), an empty reply, a refusal or a blocked reply is unusable.

A provider fault (HTTP 408, 409, 425, 429, 5xx or 529, a time-out or a connection error; in a batch, a request the
provider failed for such a reason) is not a reply: it is retried and logged, never scored. A request the provider
rejects as malformed or unauthorised holds the run. A request a batch expired is carried, never scored.

Readings fixed here for the review (ADDENDUM-A.md, R-P1 to R-P3 and R-A1): any finish other than the provider's
normal one is unusable, as is a reply whose fields are not where the provider's schema puts them; DeepSeek's
`insufficient_system_resource` and Anthropic's `model_context_window_exceeded` are a reply cut short, unusable; an
Anthropic batch error of type api_error, overloaded_error, rate_limit_error or timeout_error is a provider fault, and
invalid_request_error, authentication_error, permission_error, not_found_error or request_too_large a rejected request;
an OpenAI output line with HTTP 408, 409, 425, 429, 5xx or 529 is a provider fault and with any other status a rejected
request; an OpenAI error-file line is expired when its code is batch_expired and is otherwise a provider fault.

A rejection is marked as a refusal of the account itself (`account`, reading R-A1) when the provider answers HTTP 402
(payment) or 403 (permission), or names its error billing_error, permission_error or insufficient_quota (payment,
permission or balance). Before the first panel call such a refusal is an admission failure (text 344-47); every other
rejection holds the run (text 344-81).
"""
import json
import re

from . import config

ACCEPT, REJECT = 'ACCEPT', 'REJECT'
OK, TRUNCATED, REFUSED, BLOCKED, EMPTY, ABNORMAL, MALFORMED = (
    'ok', 'truncated', 'refused', 'blocked', 'empty', 'abnormal', 'malformed')
NO_DECISION = 'no_decision_line'
REPLY, FAULT, REJECTED, EXPIRED = 'reply', 'fault', 'rejected', 'expired'

_REJECT = re.compile(r'^REJECT *:(.*)$', re.IGNORECASE)
_EDGES = '*_`'


def _stripped(line):
    while True:
        new = line.strip().strip(_EDGES)
        if new == line:
            return line
        line = new


def read_decision(text):
    """(ACCEPT, None), (REJECT, the rest of the line) or (None, None) when no line matches."""
    for raw in reversed((text or '').splitlines()):
        line = _stripped(raw)
        if line.upper() == ACCEPT:
            return ACCEPT, None
        found = _REJECT.match(line)
        if found:
            return REJECT, found.group(1)
    return None, None


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _record():
    return {'status': MALFORMED, 'text': '', 'returned_model': None, 'response_id': None, 'stop': None,
            'input_tokens': None, 'output_tokens': None, 'reasoning_tokens': None, 'cache_write_tokens': None,
            'cached_input_tokens': None, 'service_tier': None, 'system_fingerprint': None}


def normalise(provider, body):
    """One reply as a common record; never raises. Text is gathered only from the visible parts."""
    out = _record()
    if not isinstance(body, dict):
        return out
    out['returned_model'] = body.get('model') if isinstance(body.get('model'), str) else None
    out['response_id'] = body.get('id') if isinstance(body.get('id'), str) else None
    usage = body.get('usage') if isinstance(body.get('usage'), dict) else {}
    if provider == config.ANTHROPIC:
        blocks = body.get('content') if isinstance(body.get('content'), list) else []
        out['text'] = ''.join(b.get('text', '') for b in blocks
                              if isinstance(b, dict) and b.get('type') == 'text' and isinstance(b.get('text'), str))
        base, created, read = (_count(usage.get('input_tokens')), usage.get('cache_creation_input_tokens'),
                               usage.get('cache_read_input_tokens'))
        created = 0 if created is None else _count(created)
        read = 0 if read is None else _count(read)
        out['input_tokens'] = None if None in (base, created, read) else base + created + read
        out['cache_write_tokens'] = created
        out['cached_input_tokens'] = read
        out['output_tokens'] = _count(usage.get('output_tokens'))
        details = usage.get('output_tokens_details')
        out['reasoning_tokens'] = _count(details.get('thinking_tokens')) if isinstance(details, dict) else None
        out['service_tier'] = usage.get('service_tier') if isinstance(usage.get('service_tier'), str) else None
        stop = body.get('stop_reason')
        out['stop'] = stop
        if stop == 'end_turn':
            out['status'] = OK
        elif stop in ('max_tokens', 'model_context_window_exceeded'):
            out['status'] = TRUNCATED
        elif stop == 'refusal':
            out['status'] = REFUSED
        elif isinstance(stop, str):
            out['status'] = ABNORMAL
    elif provider == config.OPENAI:
        texts, refused = [], False
        for item in body.get('output') if isinstance(body.get('output'), list) else []:
            if not isinstance(item, dict) or item.get('type') != 'message':
                continue
            for part in item.get('content') if isinstance(item.get('content'), list) else []:
                if isinstance(part, dict) and part.get('type') == 'output_text' and isinstance(part.get('text'), str):
                    texts.append(part['text'])
                elif isinstance(part, dict) and part.get('type') == 'refusal':
                    refused = True
        out['text'] = ''.join(texts)
        out['input_tokens'] = _count(usage.get('input_tokens'))
        out['output_tokens'] = _count(usage.get('output_tokens'))
        details = usage.get('output_tokens_details')
        out['reasoning_tokens'] = _count(details.get('reasoning_tokens')) if isinstance(details, dict) else None
        cached = usage.get('input_tokens_details')
        out['cached_input_tokens'] = _count(cached.get('cached_tokens')) if isinstance(cached, dict) else None
        out['service_tier'] = body.get('service_tier') if isinstance(body.get('service_tier'), str) else None
        state = body.get('status')
        out['stop'] = state
        if state == 'completed':
            out['status'] = OK
        elif state == 'incomplete':
            why = body.get('incomplete_details') if isinstance(body.get('incomplete_details'), dict) else {}
            out['status'] = REFUSED if why.get('reason') == 'content_filter' else TRUNCATED
            out['stop'] = 'incomplete:' + str(why.get('reason'))
        elif isinstance(state, str):
            out['status'] = ABNORMAL
        if refused:
            out['status'] = REFUSED
    elif provider == config.DEEPSEEK:
        choices = body.get('choices')
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        message = choice.get('message') if isinstance(choice, dict) and isinstance(choice.get('message'), dict) else {}
        content = message.get('content')
        out['text'] = content if isinstance(content, str) else ''
        out['input_tokens'] = _count(usage.get('prompt_tokens'))
        out['output_tokens'] = _count(usage.get('completion_tokens'))
        details = usage.get('completion_tokens_details')
        out['reasoning_tokens'] = _count(details.get('reasoning_tokens')) if isinstance(details, dict) else None
        out['cached_input_tokens'] = _count(usage.get('prompt_cache_hit_tokens'))
        out['system_fingerprint'] = body.get('system_fingerprint') if isinstance(body.get('system_fingerprint'), str) else None
        finish = choice.get('finish_reason') if isinstance(choice, dict) else None
        out['stop'] = finish
        if choice is None or (content is not None and not isinstance(content, str)):
            out['status'] = MALFORMED
        elif finish == 'stop':
            out['status'] = OK
        elif finish in ('length', 'insufficient_system_resource'):
            out['status'] = TRUNCATED
        elif finish == 'content_filter':
            out['status'] = REFUSED
        else:
            out['status'] = ABNORMAL
    elif provider == config.GOOGLE:
        out['returned_model'] = body.get('modelVersion') if isinstance(body.get('modelVersion'), str) else None
        out['response_id'] = body.get('responseId') if isinstance(body.get('responseId'), str) else None
        meta = body.get('usageMetadata') if isinstance(body.get('usageMetadata'), dict) else {}
        out['input_tokens'] = _count(meta.get('promptTokenCount'))
        visible, thoughts = _count(meta.get('candidatesTokenCount')), _count(meta.get('thoughtsTokenCount'))
        out['output_tokens'] = None if visible is None and thoughts is None else (visible or 0) + (thoughts or 0)
        out['reasoning_tokens'] = thoughts
        candidates = body.get('candidates') if isinstance(body.get('candidates'), list) else []
        if not candidates:
            feedback = body.get('promptFeedback') if isinstance(body.get('promptFeedback'), dict) else {}
            out['stop'] = 'blocked:' + str(feedback.get('blockReason'))
            out['status'] = BLOCKED
            return out
        cand = candidates[0] if isinstance(candidates[0], dict) else {}
        content = cand.get('content') if isinstance(cand.get('content'), dict) else {}
        parts = content.get('parts') if isinstance(content.get('parts'), list) else []
        out['text'] = ''.join(p.get('text', '') for p in parts
                              if isinstance(p, dict) and not p.get('thought') and isinstance(p.get('text'), str))
        finish = cand.get('finishReason')
        out['stop'] = finish
        if finish == 'STOP':
            out['status'] = OK
        elif finish == 'MAX_TOKENS':
            out['status'] = TRUNCATED
        elif isinstance(finish, str):
            out['status'] = BLOCKED
    else:
        raise ValueError('unknown provider')
    if out['status'] == OK and not out['text'].strip():
        out['status'] = EMPTY
    return out


def usable(record):
    """(decision, rest, None) for a usable reply, or (None, None, reason) for an unusable one."""
    if record.get('status') != OK:
        return None, None, record.get('status') or MALFORMED
    decision, rest = read_decision(record.get('text'))
    if decision is None:
        return None, None, NO_DECISION
    return decision, rest, None


_ANTHROPIC_FAULTS = ('api_error', 'overloaded_error', 'rate_limit_error', 'timeout_error')

# A refusal of the account itself (reading R-A1): payment, permission or balance.
ACCOUNT_HTTP = (402, 403)
ACCOUNT_ERRORS = ('billing_error', 'permission_error', 'insufficient_quota')


def account_refusal(status=None, error_type=None, error_code=None):
    """True when the provider refused the account itself: HTTP 402 or 403, or an error named billing_error,
    permission_error or insufficient_quota (reading R-A1)."""
    if isinstance(status, int) and not isinstance(status, bool) and status in ACCOUNT_HTTP:
        return True
    names = {str(x).strip().lower() for x in (error_type, error_code) if x is not None}
    return bool(names & set(ACCOUNT_ERRORS))


def error_names(body):
    """(type, code) of a provider's error object, from a body already parsed or from its bytes; (None, None) when
    there is none."""
    if isinstance(body, (bytes, bytearray)):
        try:
            body = json.loads(bytes(body).decode('utf-8', 'replace'))
        except ValueError:
            return None, None
    error = body.get('error') if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None, None
    inner = error.get('error') if isinstance(error.get('error'), dict) else error
    kind, code = inner.get('type'), inner.get('code')
    return (kind if isinstance(kind, str) else None), (str(code) if code is not None else None)


def http_class(status):
    """'fault' for a provider fault's status, 'rejected' for a request refused as malformed or unauthorised."""
    if status in config.PROVIDER_FAULT_HTTP or (isinstance(status, int) and 500 <= status <= 599):
        return FAULT
    return REJECTED


def anthropic_result(line):
    """One line of a Message Batch's results: {'custom_id', 'class', 'reply', 'detail', 'account'}."""
    out = {'custom_id': line.get('custom_id') if isinstance(line, dict) else None, 'class': FAULT, 'reply': None,
           'detail': None, 'account': False}
    result = line.get('result') if isinstance(line, dict) and isinstance(line.get('result'), dict) else {}
    kind = result.get('type')
    if kind == 'succeeded':
        out['class'] = REPLY
        out['reply'] = normalise(config.ANTHROPIC, result.get('message'))
    elif kind in ('expired', 'canceled'):
        out['class'] = EXPIRED
        out['detail'] = kind
    elif kind == 'errored':
        error = result.get('error') if isinstance(result.get('error'), dict) else {}
        inner = error.get('error') if isinstance(error.get('error'), dict) else error
        name = inner.get('type')
        out['detail'] = name
        out['class'] = FAULT if name in _ANTHROPIC_FAULTS else REJECTED
        out['account'] = out['class'] == REJECTED and account_refusal(None, name)
    else:
        out['detail'] = 'unknown result type %r' % (kind,)
    return out


def openai_result(line):
    """One line of an OpenAI Batch's output or error file."""
    out = {'custom_id': line.get('custom_id') if isinstance(line, dict) else None, 'class': FAULT, 'reply': None,
           'detail': None, 'account': False}
    if not isinstance(line, dict):
        return out
    response = line.get('response') if isinstance(line.get('response'), dict) else None
    error = line.get('error') if isinstance(line.get('error'), dict) else None
    if response is not None:
        status = response.get('status_code')
        if status == 200:
            out['class'] = REPLY
            out['reply'] = normalise(config.OPENAI, response.get('body'))
            return out
        kind, code = error_names(response.get('body'))
        out['detail'] = 'http %s' % (status,) + ('' if code is None and kind is None else ' %s' % (code or kind))
        if account_refusal(status, kind, code):
            out['class'], out['account'] = REJECTED, True
        else:
            out['class'] = http_class(status)
        return out
    if error is not None:
        code = error.get('code')
        out['detail'] = code
        if account_refusal(None, None, code):
            out['class'], out['account'] = REJECTED, True
        else:
            out['class'] = EXPIRED if code == 'batch_expired' else FAULT
    return out
