"""Admission (text 344-47, "Admission"; design 5.4; A4 item 1; A6; A13 item 1).

The calibrator first, on tier 4's public items, before the calibration chooses a tier; then each panel engine on the
frozen tier's public items. Under each procedure: three format controls, two of three usable to pass, a failed set sent
once more; and fifty full-size controls, which pass at 47 usable after the re-ask, with at most one first attempt cut at
the cap. Admission reads only the form of replies, their token counts and their times, never a catch.

The model field: Claude Haiku 5.5's replies must carry its identifier exactly; GPT-6 Luna's model field is recorded at
admission and held thereafter, so every admission reply must carry one value; the calibrator's served version is
recorded and stops nothing. The separate-system rule's identity clause (A4 item 1): each panel engine's identifier, and
the model field its admission replies return, are checked against the corrector identities in the programme's own
record of its operation of 10 to 12 August 2026; an engine found there is not admitted. Claude Haiku 5.5 was released
after that operation; the check is made for GPT-6 Luna. The identity list is a file the run supplies with its SHA-256
(WHAT-REMAINS.md); without it GPT-6 Luna is not admitted. It lists API identifiers (model identifiers as a request
sends them or a reply's model field returns them), never display names, since the check compares identifiers; a list
holding anything else is refused.

What fails admission (text 344-47, 344-81; reading R-A1). Only the replies admission reads count against its pass
rules. A provider fault, or a request a batch expired or left without a result, is not a reply: it is retried after 30,
120 and 600 seconds and then holds the run. A request the provider rejects as malformed or unauthorised (HTTP 400 or
401, invalid_request_error, a batch that fails its validation) holds the run for a logged repair. A held admission
writes no verdict; it resumes once an append-only recovery entry releases the hold. Only a refusal of the account
itself (payment, permission or balance: HTTP 402 or 403, billing_error, permission_error, insufficient_quota) is a
refusal before the first panel call, and so an admission failure.

A panel engine that fails admission is not replaced: its panel is NOT EVALUABLE (A6 item 1). A calibrator that fails is
replaced by its registered alternate before any panel call (A6 item 2).
"""
import hashlib
import json
import re
from pathlib import Path

from . import config


def format_passes(asks):
    """asks: the usable flags of one send of the three format controls."""
    return sum(1 for ok in asks if ok) >= config.FORMAT_PASS


def evaluate(engine, records):
    """Admission's verdict from its records. A record: {'procedure', 'role' ('format' or 'full'), 'item_id', 'send'
    (1 or 2, format controls only), 'attempts': [{'usable': bool, 'status': str, 'returned_model': str or None,
    'output_tokens': int or None, 'elapsed_seconds': float or None}]}."""
    out = {'engine': engine, 'admitted': False, 'procedures': {}, 'models': [], 'reasons': []}
    for procedure in config.PROCEDURES:
        mine = [r for r in records if r['procedure'] == procedure]
        fmt1 = [r['attempts'][0]['usable'] for r in mine if r['role'] == 'format' and r.get('send', 1) == 1 and r['attempts']]
        fmt2 = [r['attempts'][0]['usable'] for r in mine if r['role'] == 'format' and r.get('send', 1) == 2 and r['attempts']]
        format_ok = (len(fmt1) == config.FORMAT_CONTROLS and format_passes(fmt1)) or (
            len(fmt2) == config.FORMAT_CONTROLS and format_passes(fmt2))
        full = [r for r in mine if r['role'] == 'full']
        usable = sum(1 for r in full if any(a['usable'] for a in r['attempts'][:config.MAX_ATTEMPTS]))
        first_cut = sum(1 for r in full if r['attempts'] and r['attempts'][0]['status'] == 'truncated')
        full_n = config.FULL_CONTROLS_PLANTED + config.FULL_CONTROLS_SOUND
        full_ok = len(full) == full_n and usable >= config.FULL_PASS and first_cut <= config.FULL_MAX_FIRST_CUT
        out['procedures'][procedure] = {'format_first_send': sum(fmt1), 'format_second_send': sum(fmt2) if fmt2 else None,
                                        'format_pass': format_ok, 'full_usable': usable, 'full_first_attempts_cut': first_cut,
                                        'full_pass': full_ok}
        if not format_ok:
            out['reasons'].append('%s: the format controls did not pass' % procedure)
        if not full_ok:
            out['reasons'].append('%s: the full-size controls did not pass (%d usable, %d first attempts cut)'
                                  % (procedure, usable, first_cut))
    models = sorted({a.get('returned_model') or '' for r in records for a in r['attempts'] if a.get('status') != 'fault'})
    out['models'] = models
    if engine == 'H' and models != [config.ENGINES['H']['model']]:
        out['reasons'].append('a reply\'s model field is not claude-haiku-5-5: ' + ', '.join(models))
    if engine == 'L':
        if len(models) != 1 or not models[0]:
            out['reasons'].append('GPT-6 Luna\'s replies do not carry one model value: ' + ', '.join(models))
        else:
            out['recorded_model'] = models[0]
    if engine in ('C', 'C-alt'):
        out['served_versions'] = models
    tokens = [a.get('output_tokens') for r in records for a in r['attempts'] if a.get('output_tokens') is not None]
    times = [a.get('elapsed_seconds') for r in records for a in r['attempts'] if a.get('elapsed_seconds') is not None]
    out['output_tokens'] = {'n': len(tokens), 'max': max(tokens) if tokens else None,
                            'mean': (sum(tokens) / len(tokens)) if tokens else None}
    out['seconds'] = {'n': len(times), 'max': max(times) if times else None}
    out['admitted'] = not out['reasons']
    return out


API_IDENTIFIER = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$')


def load_identities(path):
    """The corrector identities of the operation of 10 to 12 August 2026: a JSON object {'source': ..., 'identities':
    [API identifiers]}, returned with its SHA-256. An identity that is not an API identifier (a display name, with a
    space or other characters no identifier carries) refuses the list."""
    data = Path(path).read_bytes()
    value = json.loads(data.decode('utf-8'))
    if not isinstance(value, dict) or not isinstance(value.get('identities'), list) or not value['identities']:
        raise ValueError('the identity list holds no identities')
    names = [x for x in value['identities'] if not isinstance(x, str) or not API_IDENTIFIER.match(x)]
    if names:
        raise ValueError('the identity list must carry API identifiers, not names: ' + ', '.join(map(repr, names[:5])))
    return {x.lower() for x in value['identities']}, hashlib.sha256(data).hexdigest(), value.get('source')


def separate_system_check(engine, admission_result, identities):
    """(passed, reason). Claude Haiku 5.5 is released after the operation, so it cannot be found there; GPT-6 Luna's
    identifier and recorded model field are checked against the list."""
    if engine == 'H':
        return True, 'released 7 October 2026, after the operation of 10 to 12 August 2026'
    if engine != 'L':
        return True, 'the calibrator belongs to neither panel'
    if identities is None:
        return False, 'the identity list of the operation of 10 to 12 August 2026 is not supplied'
    names = {config.ENGINES['L']['model'].lower(), (admission_result.get('recorded_model') or '').lower()} - {''}
    found = sorted(names & identities)
    if found:
        return False, 'found among the operation\'s corrector identities: ' + ', '.join(found)
    return True, 'not found among the operation\'s corrector identities'
