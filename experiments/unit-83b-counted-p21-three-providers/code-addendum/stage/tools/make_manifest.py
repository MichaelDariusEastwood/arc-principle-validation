#!/usr/bin/env python3
"""Make the code addendum's manifest by command (field 344-55, Starting, step 3: "every file of the code with its
SHA-256, its difference from Unit 83's registered code, and a manifest").

It lists every file of the stage the addendum fixes by hash: every Python and JSON file of Unit 83's two reused
packages (p21base and p21lane, which must be Unit 83's registered bytes), of the new package p21b, of configs, tests
and tools, and Unit 83's registered manifest under parent/, each with its SHA-256, and writes ADDENDUM-MANIFEST.json in
the stage. It reads files as bytes and hashes them; it imports nothing of the lane and runs nothing of it. A manifest
is never overwritten; before the addendum is deposited a rebuilt one replaces it only with --rebuild, which keeps the
earlier one by its SHA-256 under manifest-history/ beside the stage, outside what the addendum deposits, as Unit 83's
code folder kept its manifest made before the component. Once deposited, the manifest is never replaced (344-55).

Usage, from anywhere:  python3 tools/make_manifest.py [--check | --rebuild]
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

STUDY_ID = '41-D-COUNTED-v0.2'
MANIFEST = 'ADDENDUM-MANIFEST.json'
FOLDERS = ('p21base', 'p21lane', 'p21b', 'configs', 'tests', 'tools', 'parent')
SUFFIXES = ('.py', '.json')
PARENT_MANIFEST = 'parent/unit-83-registration_manifest.json'
PARENT_SHA256 = '013d7008aa92a7867385d20f15e6754988e1d83d20eebc6096b20b9e5505e026'


def stage_root():
    return Path(__file__).resolve().parents[1]


def listed_files(root):
    out = []
    for folder in FOLDERS:
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix not in SUFFIXES:
                continue
            if '__pycache__' in path.parts or path.name.startswith('.'):
                continue
            out.append(path.relative_to(root).as_posix())
    return out


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root):
    parent = root / PARENT_MANIFEST
    if not parent.is_file() or sha256(parent) != PARENT_SHA256:
        raise SystemExit('Unit 83\'s registered manifest is absent from parent/ or not the registered one')
    registered = json.loads(parent.read_text('utf-8'))['files']
    files = {rel: sha256(root / rel) for rel in listed_files(root)}
    for rel, value in files.items():
        if rel.split('/', 1)[0] in ('p21base', 'p21lane') and registered.get(rel) != value:
            raise SystemExit('a reused file is not Unit 83\'s registered bytes: ' + rel)
    if 'configs/p21b.json' not in files:
        raise SystemExit('the configuration configs/p21b.json is missing from the stage')
    reused = sorted(rel for rel in files if rel.split('/', 1)[0] in ('p21base', 'p21lane'))
    return {'study_id': STUDY_ID, 'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'made_by': 'tools/make_manifest.py', 'parent_manifest_sha256': PARENT_SHA256,
            'reused_from_unit_83': reused, 'files': files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args(argv)
    root = stage_root()
    manifest = build(root)
    path = root / MANIFEST
    if args.check:
        if not path.exists():
            print('no manifest exists')
            return 1
        old = json.loads(path.read_text('utf-8'))['files']
        new = manifest['files']
        differences = sorted(set(old) ^ set(new)) + sorted(rel for rel in set(old) & set(new) if old[rel] != new[rel])
        for rel in differences:
            print('differs: ' + rel)
        print('manifest ' + ('matches the stage' if not differences else 'differs in %d files' % len(differences)))
        return 1 if differences else 0
    if path.exists():
        if not args.rebuild:
            raise SystemExit('a manifest exists; it is never overwritten (check it with --check, or --rebuild before the deposit)')
        history = root.parent / 'manifest-history'
        history.mkdir(exist_ok=True)
        data = path.read_bytes()
        (history / ('ADDENDUM-MANIFEST-%s.json' % hashlib.sha256(data).hexdigest()[:12])).write_bytes(data)
        path.unlink()
    data = json.dumps(manifest, indent=2, ensure_ascii=False).encode('utf-8') + b'\n'
    with path.open('xb') as handle:
        handle.write(data)
    print('wrote %s, %d files, sha256 %s' % (MANIFEST, len(manifest['files']), hashlib.sha256(data).hexdigest()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
