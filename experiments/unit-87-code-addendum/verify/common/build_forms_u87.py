#!/usr/bin/env python3
"""Unit 87's record forms for the check-it-yourself pack, written from the code's own writers (17
December 2026).

It reads the deposited code as text, never runs or imports it: the record's schema file u87_record_schema.json (the
schema the record writer, u87_record.py, validates against), and by syntax tree the constants the writers name:
u87_record.py's OPENED_FILES, HASH_LIST and RECORD_REL; u87_spend.py's EXPORTED (the spending journal's kinds that
reach journal.json); u87_orchestrate.py's STAGES and exit statuses; u87_stage_job.py's stages and u87_binding.py's
schema names. It writes RECORD-FORMS.json with each form's source file and that file's SHA-256, so the pack names the
bytes it was built from.

  python3 -I -B build_forms_u87.py --code CODE_FOLDER --out RECORD-FORMS.json
  python3 -I -B build_forms_u87.py --code CODE_FOLDER --check RECORD-FORMS.json   (exit 1 where the forms differ)
  python3 -I -B build_forms_u87.py --code CODE_FOLDER --refresh

--refresh (23 December 2026) is the one command to give after any file of the code or of the pack has
changed. It writes again, from the bytes that stand now, every record of the pack that follows from them:
RECORD-FORMS.json; the ladder interpreter's SHA-256 (code/u87_lang.py) in PARAMETERS.json and in the second
calculation's step in VERIFY-MANIFEST.json; and VERIFY-MANIFEST.json's list of the pack's files. Values the registration
fixes are never written: where the second calculation or a model manifest no longer has the SHA-256 the pack names, it
refuses. test_record_forms_u87.py fails while anything --refresh would write is out of date.

Standard library only; Python 3.9 or later. No network, no key, nothing sealed.
"""
import argparse
import ast
import hashlib
import json
import os
import sys

FORMS_SCHEMA = 'u87-record-forms/1'
SOURCES = {
    'u87_record.py': ('OPENED_FILES', 'HASH_LIST', 'RECORD_REL', 'VERSION', 'LAYOUT_NAME'),
    'u87_spend.py': ('EXPORTED', 'KINDS', 'UNIT_TYPES'),
    'u87_orchestrate.py': ('STAGES', 'ORCH_VERSION', 'EXIT_DONE', 'EXIT_REFUSED', 'EXIT_WAITING', 'EXIT_STOPPED',
                           'EXIT_INCOMPLETE', 'EXIT_PERSON', 'POD_CODE_FILES', 'REGISTERED_CARD_PRICES'),
    'u87_stage_job.py': ('STAGE_VERSION', 'STAGES'),
    'u87_binding.py': ('BINDING_VERSION', 'CONFIG_SCHEMA', 'PREFLIGHT_SCHEMA', 'AUTHOR_DIR'),
    'u87_analysis.py': ('ANALYSIS_VERSION',),
}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def constants(path, names):
    """Module-level assignments of the names, read as literals from the syntax tree (a name assigned from another
    expression is reported as not a literal, by its source text, which every Python prints alike; never evaluated)."""
    with open(path, 'r', encoding='utf-8') as f:
        tree = ast.parse(f.read())
    out = {}
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = [(t, node.value) for t in node.targets]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [(node.target, node.value)]
        for t, value in targets:
            elts = t.elts if isinstance(t, ast.Tuple) else [t]
            vals = value.elts if isinstance(t, ast.Tuple) and isinstance(value, ast.Tuple) else [value]
            for e, v in zip(elts, vals):
                if isinstance(e, ast.Name) and e.id in names:
                    try:
                        out[e.id] = ast.literal_eval(v)
                    except ValueError:
                        out[e.id] = {'not a literal': ast.unparse(v)[:200]}
    return out


def build(code):
    forms = {'schema': FORMS_SCHEMA, 'sources': {}, 'constants': {}}
    for name, wanted in sorted(SOURCES.items()):
        path = os.path.join(code, name)
        forms['sources'][name] = sha256(path)
        forms['constants'][name] = constants(path, set(wanted))
    schema = os.path.join(code, 'u87_record_schema.json')
    forms['sources']['u87_record_schema.json'] = sha256(schema)
    with open(schema, 'r', encoding='utf-8') as f:
        forms['record schema'] = json.load(f)
    return forms


def dumps(forms):
    return json.dumps(forms, sort_keys=True, indent=1, ensure_ascii=True) + '\n'


class Refused(Exception):
    """A value the registration or the pack pins does not hold, or the pack's list does not name its own files."""


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def pack_records(code, pack):
    """What --refresh writes: {file of the pack: its text}, each made from the bytes of the code folder and of the
    pack's other files as they stand now, and nothing of the record's own words changed."""
    texts = {os.path.join('common', 'RECORD-FORMS.json'): dumps(build(code))}
    params = read_json(os.path.join(pack, 'common', 'PARAMETERS.json'))
    manifest = read_json(os.path.join(pack, 'VERIFY-MANIFEST.json'))
    second = sha256(os.path.join(pack, 'second', 'second_calc_u87.py'))
    if {second} != {params['second']['program_sha256'], manifest['second']['program_sha256']}:
        raise Refused('the second calculation is not at the SHA-256 the registration fixes (line 417)')
    for name, pinned in params['model_manifests'].values():
        if sha256(os.path.join(code, name)) != pinned:
            raise Refused('%s is not at the SHA-256 the pack names' % name)
    interpreter = sha256(os.path.join(code, 'u87_lang.py'))
    params['second']['interpreter_sha256'] = interpreter
    for step in manifest['second']['steps']:
        step[step.index('--interpreter-sha256') + 1] = interpreter
    texts[os.path.join('common', 'PARAMETERS.json')] = json.dumps(params, indent=1, ensure_ascii=False) + '\n'
    here = set()
    for folder, dirs, names in os.walk(pack):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        here.update(os.path.relpath(os.path.join(folder, n), pack).replace(os.sep, '/') for n in names
                    if '.before-' not in n)
    listed = manifest['pack_files']
    if here - {'VERIFY-MANIFEST.json'} != set(k[len('pack:'):] for k in listed):
        raise Refused('VERIFY-MANIFEST.json does not list the files of the pack: %s' % ', '.join(sorted(
            (here - {'VERIFY-MANIFEST.json'}) ^ set(k[len('pack:'):] for k in listed))))
    for key in listed:
        rel = os.path.join(*key[len('pack:'):].split('/'))
        listed[key] = hashlib.sha256(texts[rel].encode('utf-8')).hexdigest() if rel in texts else \
            sha256(os.path.join(pack, rel))
    texts['VERIFY-MANIFEST.json'] = json.dumps(manifest, indent=1, ensure_ascii=False) + '\n'
    return texts


def out_of_date(code, pack):
    """The files of the pack that --refresh would change, by name."""
    stale = []
    for rel, text in sorted(pack_records(code, pack).items()):
        with open(os.path.join(pack, rel), 'rb') as f:
            if f.read() != text.encode('utf-8'):
                stale.append(rel)
    return stale


def refresh(code, pack):
    texts = pack_records(code, pack)
    for rel in out_of_date(code, pack):
        with open(os.path.join(pack, rel), 'w', encoding='utf-8') as f:
            f.write(texts[rel])
        print('written: %s (SHA-256 %s)' % (rel, sha256(os.path.join(pack, rel))))
    print('the pack\'s records follow from the code and the pack as they stand')
    return 0


def main(argv=None):
    try:
        return command(argv)
    except Refused as e:
        print('REFUSED: %s' % e, file=sys.stderr)
    except OSError as e:                                      # a folder or a file that is not where it was said to be
        print('REFUSED: %s: %s' % (e.filename, e.strerror), file=sys.stderr)
    return 1


def command(argv):
    ap = argparse.ArgumentParser(prog='build_forms_u87.py')
    ap.add_argument('--code', required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out')
    g.add_argument('--check')
    g.add_argument('--refresh', action='store_true')
    a = ap.parse_args(argv)
    if a.refresh:
        return refresh(a.code, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    text = dumps(build(a.code))
    if a.out:
        with open(a.out, 'w', encoding='ascii') as f:
            f.write(text)
        print('written: %s (SHA-256 %s)' % (a.out, hashlib.sha256(text.encode('ascii')).hexdigest()))
        return 0
    with open(a.check, 'r', encoding='ascii') as f:
        same = f.read() == text
    print('RECORD-FORMS.json %s the code\'s own writers' % ('matches' if same else 'DIFFERS FROM'))
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
