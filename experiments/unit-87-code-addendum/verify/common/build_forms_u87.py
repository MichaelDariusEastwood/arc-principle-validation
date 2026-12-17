#!/usr/bin/env python3
"""Unit 87's record forms for the check-it-yourself pack (SD-173), written from the code's own writers (pass
u87-pass-p, T2-research, 17 December 2026).

It reads the deposited code as text, never runs or imports it: the record's schema file u87_record_schema.json (the
schema the record writer, u87_record.py, validates against), and by syntax tree the constants the writers name:
u87_record.py's OPENED_FILES, HASH_LIST and RECORD_REL; u87_spend.py's EXPORTED (the spending journal's kinds that
reach journal.json); u87_orchestrate.py's STAGES and exit statuses; u87_stage_job.py's stages and u87_binding.py's
schema names. It writes RECORD-FORMS.json with each form's source file and that file's SHA-256, so the pack names the
bytes it was built from.

  python3 -I -B build_forms_u87.py --code CODE_FOLDER --out RECORD-FORMS.json
  python3 -I -B build_forms_u87.py --code CODE_FOLDER --check RECORD-FORMS.json   (exit 1 where the forms differ)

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
    expression is reported as not a literal, never evaluated)."""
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
                        out[e.id] = {'not a literal': ast.dump(v)[:200]}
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog='build_forms_u87.py')
    ap.add_argument('--code', required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out')
    g.add_argument('--check')
    a = ap.parse_args(argv)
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
