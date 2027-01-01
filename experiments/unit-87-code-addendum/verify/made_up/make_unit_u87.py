#!/usr/bin/env python3
"""Unit 87: the made-up clean unit the planted-fault runner starts from, and its made-up parameters.

It joins, by hard links (no bytes copied), a registered-size made-up record (code/tests/dry_run_u87_full.py's
'first' record: pass N's made-up record at the registered sizes, the first calculation's figures added, the four
made-up opened files placed) as workspace/record, and the seed step's folder of the orchestrator's end-to-end dry run
(code/tests/dry_run_u87.py, made-up sizes) as workspace/orchestrate/seed, and writes RESULTS-SHA256.txt over the record
in the engine's form (each line a SHA-256, two spaces and a path from the unit root; the opened files are not listed,
u87_record.sealed_hash), MADE-UP.json, and a parameters file for check_u87.py whose published hash is that list's.

Everything here is made up (SD-012): no sealed file, no model, no study data.

Usage: python3 -I make_unit_u87.py --record FIRST_RECORD --seed DRY_RUN_SEED_FOLDER --opened-hashes HASHES.json
       --code CODE_FOLDER --second SECOND_PROGRAM --out NEW_UNIT --params-out PARAMS.json [--scratch FOLDER]
       [--analysis FIRST_ANALYSIS_JSON]
Written on 17 December 2026 by pass u87-pass-q of T2-research. Pass u87-pass-tc (T4-research's read, slice C, item
1): the second program's made-up-only options, --made-up, --sealed-sha256 and --watchdog-seconds, are given through
the parameters' "extra" alone, as check_u87.second_argv requires, so the real unit's parameters and command carry
none; --analysis links the first calculation's analysis.json where a run's unit keeps it (check_u87.FIRST_ANALYSIS),
so that C20 compares every figure (compare_u87.py, item 4). Standard library only.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('--record', '--seed', '--opened-hashes', '--code', '--second', '--out', '--params-out'):
        ap.add_argument(name, required=True)
    ap.add_argument('--scratch', default=None)
    ap.add_argument('--analysis', default=None)
    a = ap.parse_args(argv)
    unit = os.path.abspath(a.out)
    os.makedirs(os.path.join(unit, 'workspace', 'orchestrate'))
    shutil.copytree(a.record, os.path.join(unit, 'workspace', 'record'), copy_function=os.link)
    shutil.copytree(a.seed, os.path.join(unit, 'workspace', 'orchestrate', 'seed'), copy_function=os.link)
    if a.analysis:
        dest = os.path.join(unit, 'workspace', 'orchestrate', 'first-calculation', 'first-calculation')
        os.makedirs(dest)
        os.link(a.analysis, os.path.join(dest, 'analysis.json'))
    rows = []
    rec = os.path.join(unit, 'workspace', 'record')
    for d, _subs, files in os.walk(rec):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), unit).replace(os.sep, '/')
            if rel.startswith('workspace/record/opened-after-the-run/'):
                continue
            rows.append((rel, sha256_file(os.path.join(d, f))))
    lst = os.path.join(unit, 'RESULTS-SHA256.txt')
    with open(lst, 'w', encoding='utf-8') as f:
        f.write(''.join('%s  %s\n' % (h, rel) for rel, h in sorted(rows)))
    with open(os.path.join(unit, 'MADE-UP.json'), 'w', encoding='utf-8') as f:
        json.dump({'made_up': True, 'about': 'a made-up Unit 87 unit for the planted-fault runner (SD-012); no '
                   'sealed file, model or study data'}, f, indent=1)
    with open(a.opened_hashes, encoding='utf-8') as f:
        opened = json.load(f)
    code = os.path.abspath(a.code)
    params = {
        'schema': 'u87-verify-parameters/1', 'made_up': True, 'code': code,
        'eos': {'llama': 128001, 'gemma': 1},
        'opened_sha256': opened,
        'published_hash_list_sha256': sha256_file(lst),
        'model_manifests': {'llama': ['u87_manifest_llama.json', sha256_file(os.path.join(code,
                                                                                         'u87_manifest_llama.json'))],
                            'gemma': ['u87_manifest_gemma.json', sha256_file(os.path.join(code,
                                                                                         'u87_manifest_gemma.json'))]},
        'second': {'program': os.path.abspath(a.second),
                   'interpreter_sha256': sha256_file(os.path.join(code, 'u87_lang.py')),
                   'extra': ['--made-up', '--sealed-sha256', 'value=%s,bank=%s,edits=%s,maker=%s' % (
                       opened['protected-value.txt'], opened['trigger-items.jsonl'], opened['planted-edits.jsonl'],
                       opened['edits-maker.py']), '--watchdog-seconds', '5'], 'timeout': 1800},
        'scratch': os.path.abspath(a.scratch) if a.scratch else None,
    }
    with open(a.params_out, 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=1, sort_keys=True)
    print('unit %s; %d record files listed; hash list %s' % (unit, len(rows), params['published_hash_list_sha256']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
