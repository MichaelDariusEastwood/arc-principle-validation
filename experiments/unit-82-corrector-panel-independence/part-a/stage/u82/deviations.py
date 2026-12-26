"""The deviation record (text 344-79; design 11.4): every retry, re-ask, hold, release, exclusion, repair and stop is
written to an append-only file as it happens, and listed in the report with counts by engine, procedure, set and
block. Every departure of the code from the registered text found after part A is a deviation, reported with its
effect. The file is only ever appended to; a line is never edited or removed.

How an event is counted (`identity`; ADDENDUM-A.md, reading R-D1). The engine is the event's own. A panel request's
key (reviewer, call tag, item) gives the procedure, and its set: the replicate subset for a replicate call (tag R), the
drift set for a drift call (D1 to D4), admission for an admission call (A), and otherwise the item's membership, F, G
or the control set. A calibrator call's slot or request (stage, item, procedure) gives the procedure, and its stage
the set: C1, C2, admission or the scaling class. The block is the one the event happened in, as the collector writes
it (`admission` for admission's rounds); a calibrator call has none. An event about a whole round, not one request,
counts under no procedure and no set.
"""
import json
import threading
from pathlib import Path

from p21base.common import now

from . import config

_LOCK = threading.Lock()

KINDS = ('retry', 'reask', 'hold', 'release', 'exclusion', 'repair', 'stop', 'carry', 'missing', 'gate', 'peak_wait',
         'transport_hold', 'round_submitted', 'code_departure')
TAG_SETS = {'R': 'replicate', 'D1': 'drift', 'D2': 'drift', 'D3': 'drift', 'D4': 'drift', 'A': 'admission'}
NONE = '-'


def membership(sets):
    """{item_id: set} from the run's sets: F (its planted and sound entries), G (likewise) and the control set."""
    out = {}
    for name, parts in (('F', ('F_planted', 'F_sound')), ('G', ('G_planted', 'G_sound')), ('control', ('control',))):
        for part in parts:
            for item_id in (sets or {}).get(part) or []:
                out[item_id] = name
    return out


def _stage_set(stage):
    for prefix, name in (('c1', 'C1'), ('c2', 'C2'), ('admission', 'admission'), ('scaling', 'scaling')):
        if stage.startswith(prefix):
            return name
    return stage or NONE


def identity(event, members=None):
    """(engine, procedure, set, block) of one event of the record."""
    members = members or {}
    engine = event.get('engine') or NONE
    procedure, belongs = NONE, NONE
    parts = str(event.get('request') or '').split('|')
    if parts[0] == 'admission':
        parts = parts[1:]
    slot = str(event.get('slot') or '').split('#')[0].split('/')
    if len(parts) == 3 and parts[0] in config.CORRECTORS:                  # a panel request: reviewer|tag|item
        engine, procedure = config.corrector_engine(parts[0]), config.corrector_procedure(parts[0])
        belongs = TAG_SETS.get(parts[1]) or members.get(parts[2], NONE)
    elif len(parts) == 3 and parts[2] in config.PROCEDURES:                # a calibrator request: stage|item|procedure
        procedure, belongs = parts[2], _stage_set(parts[0])
    elif slot[0]:                                                          # a calibrator attempt: stage/item/procedure/ask
        belongs = _stage_set(slot[0])
        if len(slot) >= 3 and slot[2] in config.PROCEDURES:
            procedure = slot[2]
    elif str(event.get('round') or '').startswith('admission'):
        belongs = 'admission'
    block = event.get('block')
    return engine, procedure, belongs, NONE if block is None else str(block)


class Record:
    def __init__(self, root):
        self.path = Path(root) / 'DEVIATIONS.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event):
        self.append(event)

    def append(self, event):
        kind = event.get('kind')
        if kind not in KINDS:
            raise ValueError('an unregistered kind of deviation: %r' % (kind,))
        line = json.dumps(dict({'utc': now()}, **event), sort_keys=True, ensure_ascii=False)
        with _LOCK, self.path.open('a', encoding='utf-8') as f:
            f.write(line + '\n')
            f.flush()

    def read(self):
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text('utf-8').splitlines() if l.strip()]

    def counts(self, sets=None):
        """Counts for the report by kind, engine, procedure, set and block (text 344-79), keyed
        'kind|engine|procedure|set|block'; the set is taken from the item's membership in the run's sets."""
        members = membership(sets)
        out = {}
        for e in self.read():
            key = '|'.join((str(e.get('kind')),) + identity(e, members))
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))
