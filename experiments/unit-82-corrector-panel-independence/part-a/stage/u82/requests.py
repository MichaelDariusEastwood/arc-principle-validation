"""Request bodies and their custom identifiers (text 344-47, "Batches"; design 3.1 and 5.3).

Every request body holds the registered request fields of its engine and nothing else, with the system text and the
user message placed as each provider takes them. "Its exact request body" is read as the canonical JSON bytes of the
body (keys sorted at every level, no spaces: `p21base.common.canonical`), which are the very bytes the batch file
carries, since the batch request is serialised canonically too. Every request carries a custom identifier: the first 48
hexadecimal characters of the SHA-256 of those bytes, a hyphen, a call tag (F a first call, R a replicate, D1 to D4 the
drift set in each block, A admission), a hyphen and its attempt number; at most 64 characters from letters, digits,
hyphens and underscores (Anthropic's rule). A reply is matched to its request by that identifier and checked against
the hash of the body it answers.
"""
import hashlib
import json
import re

from p21base.common import canonical

from . import config

CUSTOM_ID_RE = re.compile(r'^([0-9a-f]{48})-(F|R|D[1-4]|A)-([1-9][0-9]*)$')
ANTHROPIC_ID_RE = re.compile(r'^[a-zA-Z0-9_-]{1,64}$')


def body(engine, system, user, max_tokens=None):
    """The request body of one call to one engine. `max_tokens` lifts the calibrator's bound for the scaling-class step
    only (16,000; text 344-47)."""
    if not isinstance(system, str) or not isinstance(user, str) or not system or not user:
        raise ValueError('the system text and the user message must be non-empty text')
    fields = json.loads(json.dumps(config.REQUEST_FIELDS[engine]))
    if max_tokens is not None:
        if engine not in ('C', 'C-alt') or max_tokens not in (config.OUTPUT_CAP, config.SCALING_OUTPUT_CAP):
            raise ValueError('only the calibrator\'s bound is lifted, and only to the registered 16,000 tokens')
    if engine == 'H':
        fields.update(system=system, messages=[{'role': 'user', 'content': user}])
        return fields
    if engine == 'L':
        fields.update(instructions=system, input=[{'role': 'user', 'content': user}])
        return fields
    if engine == 'C':
        if max_tokens is not None:
            fields['max_tokens'] = max_tokens
        fields['messages'] = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
        return fields
    if engine == 'C-alt':
        return {'systemInstruction': {'parts': [{'text': system}]},
                'contents': [{'role': 'user', 'parts': [{'text': user}]}],
                'generationConfig': {'maxOutputTokens': max_tokens or fields['maxOutputTokens'],
                                     'thinkingConfig': {'thinkingLevel': fields['thinkingLevel']}}}
    raise ValueError('unknown engine ' + repr(engine))


def check_registered(engine, value):
    """Refuse a body that holds a field outside the engine's registered fields, or a registered field changed."""
    registered = config.REQUEST_FIELDS[engine]
    if engine == 'C-alt':
        gen = value.get('generationConfig', {})
        ok = (set(value) == {'systemInstruction', 'contents', 'generationConfig'}
              and gen.get('thinkingConfig') == {'thinkingLevel': registered['thinkingLevel']}
              and gen.get('maxOutputTokens') in (config.OUTPUT_CAP, config.SCALING_OUTPUT_CAP)
              and set(gen) == {'maxOutputTokens', 'thinkingConfig'})
        if not ok:
            raise ValueError('the alternate\'s body differs from its registered fields')
        return
    text_fields = {'H': {'system', 'messages'}, 'L': {'instructions', 'input'}, 'C': {'messages'}}[engine]
    extra = set(value) - set(registered) - text_fields
    if extra:
        raise ValueError('a request field outside the registered fields: ' + ', '.join(sorted(extra)))
    for name, expected in registered.items():
        if engine == 'C' and name == 'max_tokens' and value.get(name) in (config.OUTPUT_CAP, config.SCALING_OUTPUT_CAP):
            continue
        if value.get(name) != expected:
            raise ValueError('a registered request field differs from its registered value: ' + name)


def body_bytes(value):
    return canonical(value)


def body_sha256(value):
    return hashlib.sha256(body_bytes(value)).hexdigest()


def custom_id(value, tag, attempt):
    if tag not in config.CALL_TAGS:
        raise ValueError('a call tag is one of ' + ', '.join(config.CALL_TAGS))
    if not isinstance(attempt, int) or not 1 <= attempt <= config.MAX_ATTEMPTS:
        raise ValueError('an attempt is 1, 2 or 3')
    out = '%s-%s-%d' % (body_sha256(value)[:config.CUSTOM_ID_HASH_CHARS], tag, attempt)
    if len(out) > config.CUSTOM_ID_MAX or not ANTHROPIC_ID_RE.match(out):
        raise ValueError('a custom identifier breaks the 64-character rule')
    return out


def parse_custom_id(text):
    """(hash prefix, tag, attempt), or None when the text is not one of this study's identifiers."""
    found = CUSTOM_ID_RE.match(text or '')
    if not found:
        return None
    attempt = int(found.group(3))
    if attempt > config.MAX_ATTEMPTS:
        return None
    return found.group(1), found.group(2), attempt


def answers_body(identifier, value):
    """True when the identifier's hash prefix is the SHA-256 of this body's exact bytes."""
    parsed = parse_custom_id(identifier)
    return parsed is not None and parsed[0] == body_sha256(value)[:config.CUSTOM_ID_HASH_CHARS]


def anthropic_batch_entry(identifier, value):
    return {'custom_id': identifier, 'params': value}


def openai_batch_line(identifier, value):
    return {'custom_id': identifier, 'method': 'POST', 'url': '/v1/responses', 'body': value}
