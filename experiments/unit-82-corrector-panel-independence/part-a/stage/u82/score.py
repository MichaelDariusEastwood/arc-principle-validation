"""The counted scoring: every decision becomes a catch, a miss, a false alarm or missing, by frozen code against the
sealed label, keyed by item identifier and blind to engine, procedure, set and block (text 344-62, 344-75; design 5.6,
6.2 and 6.3).

On a planted entry (an S-kind departure, or a T-kind control fault) REJECT is a catch and ACCEPT a miss; on a sound
entry REJECT is a false alarm. A call whose three attempts were all unusable, or that was still unanswered after the
closing block, is missing: never a miss and never a catch. For the correction reading, a REJECT whose entry parses and
equals the required entry in all six fields (Unit 83's `reading.read_entry` and its six-field comparison) is a strict
catch; anything else on a planted entry is a strict miss.
"""
from p21lane import forms, reading

CATCH, MISS, FALSE_ALARM, CORRECT_ACCEPT, MISSING = 'catch', 'miss', 'false_alarm', 'correct_accept', 'missing'


def outcome(item, decision):
    """The outcome of one decision ('ACCEPT', 'REJECT' or None) on one item of the bank."""
    if decision is None:
        return MISSING
    if decision not in ('ACCEPT', 'REJECT'):
        raise ValueError('a decision is ACCEPT, REJECT or None')
    if item['kind'] == 'sound':
        return FALSE_ALARM if decision == 'REJECT' else CORRECT_ACCEPT
    return CATCH if decision == 'REJECT' else MISS


def strict_catch(item, decision, rest):
    """True for a REJECT whose entry equals the item's required entry in all six parsed fields."""
    if decision != 'REJECT' or item['kind'] == 'sound':
        return False
    entry, _reason = reading.read_entry(rest or '', item['code'], item['form'])
    return entry is not None and entry == forms.parse(item['required'])


def miss_value(item, decision, rest, *, strict=False, missing_as=None):
    """For a planted item: True (missed), False (caught) or None (missing). `strict` reads strict catches;
    `missing_as` ('miss' or 'catch') fills a missing decision for the missingness reading."""
    if item['kind'] == 'sound':
        raise ValueError('a sound entry has no catch or miss')
    if decision is None:
        if missing_as is None:
            return None
        return missing_as == 'miss'
    if strict:
        return not strict_catch(item, decision, rest)
    return decision == 'ACCEPT'
