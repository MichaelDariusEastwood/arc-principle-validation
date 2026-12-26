"""The DeepSeek client's provider rules, written once for the units that register DeepSeek V4.1 Flash (Unit 83b's field
344-47; Unit 82's calibrator, its field 344-47 and reading R-P3), so that one reviewed module serves both.

What each unit registers differs, so each unit's registered request is a profile here, never a free field:
  - Unit 83b (344-47): the body holds exactly model deepseek-flash; messages, a system message holding the system text
    and one user message holding the user turn; reasoning_effort low, "with thinking on, the provider's default, which
    no field turns off"; max_tokens 16000; stream false; and no temperature, top_p or other field.
  - Unit 82 (its reviewed client, u82/providers_sync.py): model deepseek-flash, max_tokens 8000, reasoning_effort low and
    thinking {"type": "enabled"} (its reading R-P3); its scaling-class call adds response_format json_object and an
    output bound of 16000. Unit 82's own reviewed client stands until Unit 82 decides to carry this module (see the
    addendum's OPEN-CHOICES.md); its profile is here so that the two bodies are checked in one place.

The rules this module carries, for any profile:
  - The reply's text is choices[0].message.content; reasoning_content is never read (344-47).
  - The finish reason: stop is a usable finish; length is truncated; content_filter is a refusal, unusable whatever its
    text; any other word is recorded with its word and the reply is unusable (344-47). Unit 82's profile reads
    insufficient_system_resource as a reply cut short, as its reviewed client does.
  - Receipts kept with every reply: model, the reply's id, usage (with the cache hit and miss counts), the finish
    reason and system_fingerprint (344-47: "for DeepSeek its system_fingerprint, recorded and printed by thirds of the
    run").
  - The identifier rule (344-47): at admission the reply's model field must carry the registered identifier,
    deepseek-flash, or a dated name that extends it (`model_ok`); after it, the value admission recorded, or that
    engine's collection ends at its last completed pair; a posted change of the build behind deepseek-flash is met by the
    author's stop_at for this provider (344-55), and on the day of the run a page that names another build stops the
    run before it starts (344-47). `served_build` reads the build the provider's models and pricing page names for
    deepseek-flash, from the page's own table; the pre-flight shows it beside the registered build.
  - Money (344-47): charged at USD 0.15 a million input tokens on a cache miss, 0.003 on a hit and 0.60 output, under the
    provider's automatic context caching; the journal reserves at the peak prices, 0.30 and 1.20, and settles from the
    reply's hit and miss counts.
  - Off-peak (344-47): peak is 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays; Unit 83b starts a pair only when the
    time left before the next peak window is at least twice eighteen times the median call time admission measured
    (`pair_may_start`); no attempt is started inside a peak window (`in_peak`, `next_off_peak`), as Unit 82's client
    also refuses.
  - The prepaid balance (344-47: DeepSeek is prepaid, its balance topped up only to its cap) is read at the pre-flight
    through the provider's own balance interface (`balance`).
Nothing here opens a network address: the callers pass bodies and pages already read.
"""
import datetime
import html
import json
import re

from p21base.common import GateError

DEEPSEEK = 'deepseek'
MODEL = 'deepseek-flash'
TRUNCATED, REFUSED = 'truncated', 'refused'

PROFILES = {
    '83b': {'fields': {'model': MODEL, 'reasoning_effort': 'low', 'max_tokens': 16000, 'stream': False},
            'output_bounds': (16000,), 'optional': {},
            'truncated': ('length',), 'refused': ('content_filter',)},
    '82': {'fields': {'model': MODEL, 'max_tokens': 8000, 'reasoning_effort': 'low', 'thinking': {'type': 'enabled'}},
           'output_bounds': (8000, 16000), 'optional': {'response_format': {'type': 'json_object'}},
           'truncated': ('length', 'insufficient_system_resource'), 'refused': ('content_filter',)},
}
PEAK_HOURS_UTC = ((1, 4), (6, 10))
BUILD = re.compile(r'DeepSeek-V[0-9]+(?:\.[0-9]+)*-[A-Za-z]+(?:-[A-Za-z]+)*-[0-9]{4}')
MODEL_NAME = re.compile(r'deepseek-[a-z0-9][a-z0-9.\-]*')


def payload(profile, system, user, fields, *, optional=()):
    """The request body from a unit's registered fields; a field outside them, or a value that differs, is refused."""
    if profile not in PROFILES:
        raise GateError('unknown DeepSeek profile')
    spec = PROFILES[profile]
    registered = spec['fields']
    allowed = set(registered) | set(optional)
    if set(fields) != allowed or not set(optional) <= set(spec['optional']):
        raise GateError('request fields differ from the registered fields')
    for name, value in fields.items():
        if name == 'max_tokens':
            if value not in spec['output_bounds'] or isinstance(value, bool):
                raise GateError('the output bound differs from the registered one')
        elif name in spec['optional']:
            if value != spec['optional'][name]:
                raise GateError('an optional field differs from its registered value: ' + name)
        elif value != registered[name] or type(value) is not type(registered[name]):
            raise GateError('a request field differs from its registered value: ' + name)
    if not isinstance(system, str) or not isinstance(user, str) or not system or not user:
        raise GateError('the system text and the user turn must be non-empty text')
    body = json.loads(json.dumps(fields))
    body['messages'] = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    return body


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def normalise(profile, body):
    """The reply as one result record in Unit 83's shape, with the DeepSeek receipts added."""
    spec = PROFILES[profile]
    out = {'status': 'malformed', 'text': '', 'returned_model': None, 'input_tokens': None, 'output_tokens': None,
           'reasoning_tokens': None, 'response_id': None, 'served_tier': None, 'refusal_category': None,
           'system_fingerprint': None, 'finish_reason': None, 'cache_hit_tokens': None, 'cache_miss_tokens': None}
    if not isinstance(body, dict):
        return out
    out['returned_model'] = body.get('model') if isinstance(body.get('model'), str) else None
    out['response_id'] = body.get('id') if isinstance(body.get('id'), str) else None
    out['system_fingerprint'] = body.get('system_fingerprint') if isinstance(body.get('system_fingerprint'), str) else None
    usage = body.get('usage') if isinstance(body.get('usage'), dict) else {}
    inp, outp = _count(usage.get('prompt_tokens')), _count(usage.get('completion_tokens'))
    out['cache_hit_tokens'] = _count(usage.get('prompt_cache_hit_tokens'))
    out['cache_miss_tokens'] = _count(usage.get('prompt_cache_miss_tokens'))
    details = usage.get('completion_tokens_details')
    out['reasoning_tokens'] = _count(details.get('reasoning_tokens')) if isinstance(details, dict) else None
    choices = body.get('choices')
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    message = choice.get('message') if isinstance(choice, dict) and isinstance(choice.get('message'), dict) else None
    finish = choice.get('finish_reason') if isinstance(choice, dict) else None
    out['finish_reason'] = finish if isinstance(finish, str) else None
    if message is None or not (message.get('content') is None or isinstance(message.get('content'), str)):
        status = 'malformed'
    elif finish == 'stop':
        status = 'ok'
    elif finish in spec['truncated']:
        status = TRUNCATED
    elif finish in spec['refused']:
        status = REFUSED
        out['refusal_category'] = finish
    elif isinstance(finish, str) and finish:
        status = finish
    else:
        status = 'malformed'
    text = (message or {}).get('content') or ''
    if status == 'ok' and not text.strip():
        status = 'empty_transport' if outp == 0 else 'empty_response'
    out.update({'status': status, 'text': text if status == 'ok' else '',
                'input_tokens': inp if outp is not None else None, 'output_tokens': outp if inp is not None else None})
    return out


def charge(result, prices):
    """The settled charge from the reply's own counts (344-47): hits at the hit price, misses at the miss price, output
    at the output price. Where the hit and miss counts are absent or do not sum to the input count, every input token
    is charged at the miss price, the higher, and the record says so."""
    inp, outp = result.get('input_tokens'), result.get('output_tokens')
    if inp is None or outp is None:
        return None
    hit, miss = result.get('cache_hit_tokens'), result.get('cache_miss_tokens')
    if hit is None or miss is None or hit + miss != inp:
        result['cache_counts_read'] = False
        hit, miss = 0, inp
    else:
        result['cache_counts_read'] = True
    return (hit * prices['cache_hit_usd_per_million'] + miss * prices['cache_miss_usd_per_million']
            + outp * prices['output_usd_per_million']) / 1e6


def reservation(envelope_tokens, output_bound, prices):
    """The worst case of one attempt (344-47): its input envelope and its output bound at the peak prices."""
    return (envelope_tokens * prices['input_usd_per_million_reserve']
            + output_bound * prices['output_usd_per_million_reserve']) / 1e6


def model_ok(returned, expected, model=MODEL):
    """The identifier rule (344-47): after admission, exact equality with the value admission recorded; at admission,
    the registered identifier, deepseek-flash, or a dated name that extends it, Unit 83's rule, and nothing else
    (T4-research's ruling on Unit 83b's OPEN-CHOICES.md O4, 9 November 2026). Unit 83b's client applies the same rule
    through providers.model_ok."""
    if not isinstance(returned, str) or not returned:
        return False
    if expected is not None:
        return returned == expected
    return returned == model or (returned.startswith(model + '-') and returned[len(model) + 1:].replace('-', '').isdigit())


# ---- Peak hours (344-47).

def in_peak(moment, peak_hours=PEAK_HOURS_UTC):
    moment = moment.astimezone(datetime.timezone.utc)
    if moment.weekday() >= 5:
        return False
    return any(start <= moment.hour < end for start, end in peak_hours)


def next_off_peak(moment, peak_hours=PEAK_HOURS_UTC):
    """The first whole minute at or after `moment` that is off-peak."""
    moment = moment.astimezone(datetime.timezone.utc).replace(second=0, microsecond=0)
    for _ in range(7 * 24 * 60):
        if not in_peak(moment, peak_hours):
            return moment
        moment += datetime.timedelta(minutes=1)
    raise GateError('no off-peak minute within a week')


def next_peak_start(moment, peak_hours=PEAK_HOURS_UTC):
    """The start of the next peak window strictly after `moment` (the current one's start if `moment` is in one is
    not 'next'); a window's start is a whole hour on a weekday."""
    moment = moment.astimezone(datetime.timezone.utc)
    day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    for offset in range(0, 9):
        base = day + datetime.timedelta(days=offset)
        if base.weekday() >= 5:
            continue
        for start, _ in peak_hours:
            begin = base.replace(hour=start)
            if begin > moment:
                return begin
    raise GateError('no peak window within a week')


def pair_may_start(moment, median_seconds, multiple, peak_hours=PEAK_HOURS_UTC):
    """Unit 83b's start rule (344-47): a pair is started only when the time left before the next peak window is at
    least twice eighteen times (`multiple`, 36) the median call time admission measured. Inside a peak window no time
    is left."""
    if in_peak(moment, peak_hours):
        return False
    if not isinstance(median_seconds, (int, float)) or isinstance(median_seconds, bool) or median_seconds <= 0:
        raise GateError('the start rule needs admission\'s median call time')
    left = (next_peak_start(moment, peak_hours) - moment).total_seconds()
    return left >= multiple * float(median_seconds)


# ---- The provider's pages and balance, read at the pre-flight.

def _plain(page):
    text = re.sub(r'<[^>]+>', ' ', page if isinstance(page, str) else page.decode('utf-8', 'replace'))
    return ' '.join(html.unescape(text).split())


def served_build(page, model=MODEL):
    """The build the provider's models and pricing page names for `model`: the page's MODEL row lists the model names
    in their columns and its MODEL VERSION row the builds in the same columns. Returns {'build', 'models', 'builds'};
    'build' is None where the page's table cannot be read, which the pre-flight treats as a failed read."""
    text = _plain(page)
    out = {'build': None, 'models': [], 'builds': []}
    version_at = text.find('MODEL VERSION')
    if version_at < 0:
        return out
    base_at = text.rfind('BASE URL', 0, version_at)
    end = base_at if base_at >= 0 else version_at
    models_at = text.rfind('MODEL ', 0, end)
    if models_at < 0:
        return out
    models_row = text[models_at + len('MODEL '):end]
    version_row = text[version_at + len('MODEL VERSION'):]
    stop = re.search(r'\b[A-Z][A-Z ]{3,}\b', version_row)
    version_row = version_row if stop is None else version_row[:stop.start()]
    out['models'] = MODEL_NAME.findall(models_row)
    out['builds'] = BUILD.findall(version_row)
    if model in out['models'] and len(out['models']) == len(out['builds']):
        out['build'] = out['builds'][out['models'].index(model)]
    return out


def build_check(page, registered_build, model=MODEL):
    """Whether the page names the registered build for `model` (344-47: if DeepSeek's page names another build for
    deepseek-flash, the run does not start)."""
    found = served_build(page, model)
    found['registered'] = registered_build
    found['matches'] = found['build'] == registered_build
    return found


def weights_check(page, registered_build):
    """Whether the published-weights page carries the registered build's name (344-47: a build whose weights the
    developer publishes under the same name)."""
    return {'build': registered_build, 'named': registered_build in _plain(page)}


def balance(body):
    """The prepaid balance from the provider's balance interface: {'available', 'usd'}; 'usd' is None where no USD
    balance is stated."""
    if not isinstance(body, dict):
        return {'available': False, 'usd': None}
    usd = None
    for row in body.get('balance_infos') or []:
        if isinstance(row, dict) and row.get('currency') == 'USD':
            try:
                usd = float(row.get('total_balance'))
            except (TypeError, ValueError):
                usd = None
    return {'available': body.get('is_available') is True, 'usd': usd}
