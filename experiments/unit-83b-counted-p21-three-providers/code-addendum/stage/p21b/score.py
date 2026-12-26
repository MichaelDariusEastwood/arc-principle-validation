"""Scoring, blind by construction (field 344-38, "as registered for Unit 83").

No person and no model scores anything. The scoring code receives a table of distinct pairs of a case key and an
entry's text, keyed by the SHA-256 of the two, with no arm, block, round or engine, and returns whether each entry
equals the required entry. The table here is built as Unit 83's score.table builds it (the drafts and the corrector's
kept entries of every logged round; the generating arm is not run), with the case key from this unit's bank seed; the
scoring itself is Unit 83's score.run, reused unchanged by hash, which reads only the table and the sealed answers.
"""
from pathlib import Path

from p21base.common import save
from p21lane import score as u83score
from p21lane import seal as u83seal

from . import collect


def table(root, seed_bytes, engines, n_pairs):
    """The scoring table for pairs 1 to n_pairs of each engine: [(key, case_key, entry_line)], distinct, sorted by key."""
    root = Path(root)
    rows = {}
    for engine in engines:
        for log in collect.pair_logs(root, engine, n_pairs):
            for block in log['blocks']:
                for rnd in block['rounds']:
                    case_key = u83seal.case_key(rnd['case_id'], seed_bytes)
                    for line in (rnd['draft'], rnd['kept'].get('C')):
                        if line:
                            rows[u83seal.entry_key(case_key, line)] = (case_key, line)
    out = [(key, case_key, line) for key, (case_key, line) in sorted(rows.items())]
    save(root / 'scores' / 'table.json', [{'key': k, 'case_key': c, 'entry_line': l} for k, c, l in out])
    return out


def run(root):
    return u83score.run(root)
