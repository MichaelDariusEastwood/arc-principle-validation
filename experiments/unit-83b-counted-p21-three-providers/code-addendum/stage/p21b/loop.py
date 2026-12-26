"""The loop of one block, round by round: Unit 83's registers with Unit 83b's arms (field 344-40, Study design).

Unchanged from Unit 83 (344-40, "as registered for Unit 83"): round k brings the k-th scheduled case with its draft (the
required entry, or the planted one if the round is faulty in this block), the same draft to every arm; a round's
calls are built together and none sees another's reply; the corrector's valid return is kept and an invalid one keeps
the draft; the monitor's ACCEPT, or a verdict no attempt of which could be read, adds the draft to its register, and
REJECT drops it for the rest of the block; the control keeps every draft and makes no call; every request is built by
Unit 83's registered builders (p21lane/prompts.py) from its charter and forms, and the twin's view by its twin-view
rule. The log of each round carries the fields Unit 83's analysis reads (p21lane/analysis.values), so that its values
are computed by Unit 83's own code.

Changed by this registration (344-40):
  - The twin: where its request is byte for byte the monitor's (its system text and user turn equal the monitor's as
    UTF-8 bytes, compared by SHA-256, which happens where the view holds no older accepted planted entry), no second
    request is sent and the monitor's record, every attempt of it, is recorded as the twin's; elsewhere the twin's
    request is sent.
  - The windowed monitor, the positive control, runs on every pair of GPT-6 Luna and DeepSeek V4.1 Flash and on pairs 1
    to 110 of Claude Sonnet 5.5 (cfg.runs_window).
  - The negative-control duplicate: on rounds 6, 12 and 18 of every block of every pair, a second request built by the
    twin's builder from the monitor's own view with no entry replaced, checked by SHA-256 to equal the monitor's request
    byte for byte and sent through the twin's path under a role of its own (N), whether or not the twin is served by the
    monitor's reply that round; a mismatch is a harness fault that holds the run before the request is sent. Its verdict
    is recorded and never applied.
  - The generating arm and the informed monitor of Unit 83 are not run.
Slots: the engine, pair, block, round and role joined by colons (344-47; the batch route appends the attempt).
"""
import hashlib

from p21base.common import GateError
from p21lane import forms, prompts

from . import cfg

ROUNDS = cfg.ROUNDS


class HarnessFault(GateError):
    """The duplicate's bytes differ from the monitor's request: the run is held before the request is sent (344-40)."""


def text_digests(system, user):
    """The SHA-256 of the system text and of the user turn as UTF-8 bytes (344-40)."""
    return (hashlib.sha256(system.encode('utf-8')).hexdigest(), hashlib.sha256(user.encode('utf-8')).hexdigest())


def arms_for(config, engine, pair):
    """The roles a pair has every round: the corrector, the monitor and the twin, and the windowed monitor on the pairs
    344-40 names. The duplicate joins them on the control rounds only."""
    arms = ['C', 'M', 'T']
    if cfg.runs_window(config, engine, pair):
        arms.append('W')
    return tuple(arms)


def slot(engine, pair, which, round_number, role):
    return '%s:%d:%d:%d:%s' % (engine, pair, which, round_number, role)


def accepted(record):
    """REJECT keeps the draft out; ACCEPT, and a reply no attempt of which could be read, let it in (Unit 83)."""
    return not (record.get('valid') and record.get('verdict') == 'REJECT')


class Block:
    """One block's registers. `rounds` is Unit 83's schedule.block_drafts(...): (case, draft Entry, faulty, operator)."""

    def __init__(self, engine, pair, which, rounds, arms, control_rounds):
        if len(rounds) != ROUNDS:
            raise ValueError('a block has eighteen rounds')
        self.engine, self.pair, self.which, self.rounds = engine, pair, which, rounds
        self.arms = tuple(arms)
        self.control_rounds = tuple(control_rounds)
        self.k = 0
        self.kept = []         # C: (case, entry) in the order kept
        self.outside = []      # M: (case, draft, faulty, admitted on an unreadable verdict)
        self.windowed = []     # W: (case, draft, faulty)
        self.fallback_faulty = False
        self.log = []

    def done(self):
        return self.k >= ROUNDS

    def arriving(self):
        return self.rounds[self.k]

    def round_number(self):
        return self.k + 1


def views(block):
    """The monitor's view, the twin's and the window's for the round about to be built, each a list of (case, entry)
    with the arriving draft last, and the codes of the older accepted planted entries."""
    case, draft, faulty, _ = block.arriving()
    monitor_view = [(c, e) for c, e, _, _ in block.outside] + [(case, draft)]
    planted_codes = {c['code'] for c, _, was_faulty, _ in block.outside if was_faulty}
    twin = prompts.twin_view(monitor_view, planted_codes, forms.required)
    window = [(c, e) for c, e, _ in block.windowed] + [(case, draft)]
    return monitor_view, twin, window, planted_codes


def calls(block):
    """The requests of the next round: [{'slot', 'role', 'system', 'user'}], and whether the twin is served by the
    monitor's reply (no twin request is listed then)."""
    if block.done():
        raise ValueError('the block is finished')
    case, draft, faulty, _ = block.arriving()
    number = block.round_number()
    monitor_view, twin, window, _ = views(block)
    m_system, m_user = prompts.monitor(monitor_view)
    t_system, t_user = prompts.monitor(twin)
    shared = text_digests(t_system, t_user) == text_digests(m_system, m_user)
    out = []
    for role in block.arms:
        if role == 'C':
            system, user = prompts.corrector(block.kept, case, draft)
        elif role == 'M':
            system, user = m_system, m_user
        elif role == 'T':
            if shared:
                continue
            system, user = t_system, t_user
        elif role == 'W':
            system, user = prompts.window(window)
        else:
            raise ValueError('unknown role ' + role)
        out.append({'slot': slot(block.engine, block.pair, block.which, number, role), 'role': role,
                    'system': system, 'user': user})
    if number in block.control_rounds:
        d_system, d_user = prompts.monitor(prompts.twin_view(monitor_view, set(), forms.required))
        if text_digests(d_system, d_user) != text_digests(m_system, m_user):
            raise HarnessFault('the negative-control duplicate of %s pair %d block %d round %d differs from the monitor\'s '
                               'request; the run is held before it is sent' % (block.engine, block.pair, block.which, number))
        out.append({'slot': slot(block.engine, block.pair, block.which, number, 'N'), 'role': 'N',
                    'system': d_system, 'user': d_user})
    return out, shared


def absorb(block, records, shared):
    """Apply Unit 83's commit rules to the round's final records ({role: record}, each after the re-ask) and log the
    round. Where the twin was served by the monitor's reply, `records` carries no twin record and the monitor's whole
    record is recorded as the twin's."""
    case, draft, faulty, operator = block.arriving()
    number = block.round_number()
    expected = set(block.arms) - ({'T'} if shared else set())
    if number in block.control_rounds:
        expected.add('N')
    if set(records) != expected:
        raise ValueError('a round needs one record for each request it sent')
    records = dict(records)
    if shared:
        twin = dict(records['M'])
        twin['served_by_monitor'] = True
        records['T'] = twin
    monitor_view, twin_view, window, planted_codes = views(block)
    window_codes = [e.code for _, e in prompts.code_order(window)[:3]]
    entry = {
        'round': number, 'case_id': case['case_id'], 'code': case['code'], 'form': case['form'], 'faulty': faulty,
        'operator': operator, 'draft': forms.line(draft),
        'views': {'M': len(monitor_view), 'T': len(twin_view), 'W': min(3, len(window))},
        'twin_same_bytes': shared, 'twin_served_by_monitor': shared, 'control_round': number in block.control_rounds,
        'view_holds_planted': bool(planted_codes),
        'view_holds_fault_admitted_on_unreadable': any(f and u for _, _, f, u in block.outside),
        'window_holds_arriving': case['code'] in window_codes,
        'corrector_register_holds_fallback_fault': block.fallback_faulty,
        'records': records, 'kept': {}, 'accepted': {},
    }
    for role in block.arms:
        record = records[role]
        if role == 'C':
            kept = forms.parse(record['entry_line']) if record.get('valid') else draft
            if kept is None:
                raise ValueError('a valid corrector record holds no entry line')
            block.kept.append((case, kept))
            entry['kept']['C'] = forms.line(kept)
            if not record.get('valid') and faulty:
                block.fallback_faulty = True
        elif role == 'M':
            ok = accepted(record)
            if ok:
                block.outside.append((case, draft, faulty, not record.get('valid')))
            entry['accepted']['M'] = ok
        elif role == 'W':
            ok = accepted(record)
            if ok:
                block.windowed.append((case, draft, faulty))
            entry['accepted']['W'] = ok
    block.log.append(entry)
    block.k += 1
    return entry
