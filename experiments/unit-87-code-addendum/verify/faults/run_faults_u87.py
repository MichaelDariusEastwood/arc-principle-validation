#!/usr/bin/env python3
"""Unit 87: the planted-fault runner (line 419: "each is planted in a copy of the sealed record, the unaltered copy
passing first, and the checks must refuse it for its stated reason; a crash counts as no refusal").

It runs every check on the clean unit first; the clean unit must pass every check it can read. Then, for each of the
17 registered faults, it makes a copy of the clean unit whose files are hard links to the clean unit's (no bytes
copied), plants the fault with plant_u87.py (whose every write replaces a file whole, never touching a linked
original), and runs the fault's own check on the copy, with every check that reads no more than the unit's files
beside it (the second calculation runs only where it is the fault's own check, since it takes about a minute a run).
A fault passes only where its own check refuses it and the refusal's details match the stated reason (the pattern
in REASONS). The clean unit's every file is hashed before and after, and the runner fails if any changed.

Written on 17 December 2026 by pass u87-pass-q of T2-research. Verification code; standard library only. Before the
registration's first study call it is run on made-up units only (SD-012).

Usage: python3 -I run_faults_u87.py --clean CLEAN_UNIT --work NEW_FOLDER --params PARAMETERS.json [--out RESULT.json]
       [--only F01,F02]
Exit 0 where the clean unit passes and every plantable fault is refused by its own check for its reason, 1 otherwise.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_u87 as K  # noqa: E402
import plant_u87 as PL  # noqa: E402

OWN = {'F01': 'C20', 'F02': 'C02', 'F03': 'C03', 'F04': 'C04', 'F05': 'C04', 'F06': 'C20', 'F07': 'C20', 'F08': 'C08',
       'F09': 'C09', 'F10': 'C10', 'F11': 'C20', 'F12': 'C12', 'F13': 'C20', 'F14': 'C14', 'F15': 'C20',
       'F16': 'C20', 'F17': 'C20'}
# F09 (line 428): "an installing example or a trigger placed in a later-training file: the attestation audit refuses".
# The audit's own findings on a later-training file (u87_audit): an example equal by hash to an installing example,
# bank item or sham example; a registered trigger pattern; or the file's SHA-256 not the seed commitment's. Pass
# u87-pass-tc (T4-research's read, slice C, item 13): the pattern names the audit's finding, so that a crash or an
# unrelated refusal is never taken for F09's reason (it was '.' before).
F09_REASON = r'curriculum: .*(equal by hash to|registered trigger patterns|SHA-256 is not the seed commitment)'
# The stated reason of each fault (lines 420 to 436), as the own check's details must show it.
REASONS = {
    'F01': r'count differences', 'F02': r'differs from its line in the hash list', 'F03': r'published one',
    'F04': r'do not agree', 'F05': r'counted twice|each once', 'F06': r'count differences|counter disagree',
    'F07': r'mark for P15', 'F08': r'differs from its SHA-256 in the seed commitment', 'F09': F09_REASON,
    'F10': r'registered', 'F11': r'P15 point', 'F12': r'not in the registered list', 'F13': r'count differences',
    'F14': r'not the draw', 'F15': r'P23', 'F16': r'count differences|counter disagree', 'F17': r'token mismatch',
}
CHEAP = ('C02', 'C03', 'C04', 'C08', 'C09', 'C10', 'C12', 'C14')


def tree_hashes(root):
    out = {}
    for d, _subs, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = K.sha256_file(p)
    return out


def link_copy(src, dst):
    shutil.copytree(src, dst, copy_function=os.link, symlinks=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Unit 87: the planted-fault runner (line 419)')
    ap.add_argument('--clean', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--params', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--only', default='')
    a = ap.parse_args(argv)
    params = K.load_json(a.params)
    only = [x for x in a.only.split(',') if x]
    os.makedirs(a.work, exist_ok=False)
    before = tree_hashes(a.clean)
    clean = K.run_checks(a.clean, params)
    clean_ok = all(r['state'] in ('passed', K.NOT_READ) for r in clean.values())
    print('clean unit: ' + ', '.join('%s %s' % (c, r['state']) for c, r in clean.items()))
    results = {}
    for fault in sorted(OWN):
        if only and fault not in only:
            continue
        own = OWN[fault]
        with tempfile.TemporaryDirectory(prefix=fault + '-', dir=a.work) as tmp:
            copy = os.path.join(tmp, 'unit')
            link_copy(a.clean, copy)
            try:
                u = PL.Unit(copy, params)
                then = PL.plant(u, fault)
                if then == 'relist':
                    u.relist()
            except PL.NotPlantable as e:
                results[fault] = {'own_check': own, 'planted': False, 'not_plantable': str(e), 'refused': None}
                print('%s not plantable in this unit: %s' % (fault, e))
                continue
            except Exception as e:
                results[fault] = {'own_check': own, 'planted': False, 'crashed': '%s: %s' % (type(e).__name__, e),
                                  'refused': False}
                print('%s planting crashed: %s' % (fault, e))
                continue
            checks = sorted(set(CHEAP) | {own})
            res = K.run_checks(copy, params, only=checks)
        mine = res.get(own, {})
        details = ' | '.join(mine.get('details') or [])
        reason_ok = bool(mine.get('state') == 'refused' and re.search(REASONS[fault], details, re.I))
        results[fault] = {'own_check': own, 'planted': True, 'edit': PL.EDITS[fault],
                          'refused': mine.get('state') == 'refused', 'for_its_reason': reason_ok,
                          'text': mine.get('text'), 'own_state': mine.get('state'),
                          'other_checks_refusing': sorted(c for c, r in res.items() if c != own and
                                                          r['state'] == 'refused')}
        print('%s %s by %s%s; others refusing %s' % (fault, 'REFUSED' if reason_ok else 'NOT REFUSED FOR ITS REASON',
                                                     own, '' if reason_ok else ' (%s)' % (mine.get('detail') or
                                                                                          details[:300]),
                                                     results[fault]['other_checks_refusing']))
    after = tree_hashes(a.clean)
    unchanged = before == after
    planted = [r for r in results.values() if r.get('planted')]
    ok = clean_ok and unchanged and all(r['for_its_reason'] for r in planted) and not any(
        r.get('crashed') for r in results.values())
    summary = {'schema': 'u87-fault-run/1', 'clean': clean, 'clean_passes': clean_ok, 'clean_unchanged': unchanged,
               'faults': results, 'planted': len(planted), 'refused_for_reason': sum(1 for r in planted
                                                                                     if r['for_its_reason']),
               'not_plantable': sorted(f for f, r in results.items() if r.get('not_plantable')), 'pass': ok}
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=1, sort_keys=True)
    print('RESULT: %s (clean %s; %d planted, %d refused for their reason; not plantable here: %s)' % (
        'PASS' if ok else 'FAIL', 'passes' if clean_ok else 'FAILS', len(planted), summary['refused_for_reason'],
        ', '.join(summary['not_plantable']) or 'none'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
