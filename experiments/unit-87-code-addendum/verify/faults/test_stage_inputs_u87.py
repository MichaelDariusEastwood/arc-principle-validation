#!/usr/bin/env python3
"""Unit 87: tests of C09 on a real unit's attestation stage document and of F09 planted in a copy of one (decision
E1365 (2), pass u87-pass-s2 of T2-research, 17 December 2026; lines 419 and 428 of the registered text,
REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...).

A real run keeps, as workspace/orchestrate/attestation/INPUTS.json, the stage document its audit job read on the pod
(u87-stage-inputs/1, u87_orchestrate.StudyServices._audit_on_pod): the audit's inputs under "audit inputs" with every
file at its in/ path, and each curriculum stream named by its label and made again in memory (E1353 (2)). These tests
build a unit in that form from made-up files (test_u87_audit.World: a made-up maker, value, bank, sets and streams),
each file placed where the run keeps it in the unit, and check that C09 reads the document's inputs mapped to the
unit, refuses what it must, says "not read" where it cannot read, and refuses F09 planted in a hard-linked copy, the
clean unit unchanged. Made-up data only (SD-012): no sealed file, no key, no network.

The code folder is the code addendum's code/ (U87_CODE, else ../../code beside this pack, the layout of the two
archives extracted into one folder). Run: python3 -I -W error::ResourceWarning test_stage_inputs_u87.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.environ.get('U87_CODE') or os.path.join(HERE, '..', '..', 'code'))
for p in (os.path.join(CODE, 'tests'), CODE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import check_u87 as K                     # noqa: E402
import plant_u87 as PL                    # noqa: E402
import run_faults_u87 as RF               # noqa: E402
import test_u87_audit as TA               # noqa: E402
import u87_draw as D                      # noqa: E402

SCRATCH = os.path.abspath(os.environ.get('U87_SCRATCH') or tempfile.gettempdir())
AUTHOR_ROOT = '/made/up/author/Eden-Lab/unit-87'          # the author's machine's paths sets.json would hold


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    return sha(data)


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def real_form_unit(root, materialise=True):
    """A unit in the form a real run leaves it, from made-up files: the three sealed files placed after the run under
    the layout's names, the draws in workspace/orchestrate/sets with sets.json, the seed commitment, and the
    attestation stage document built as _audit_on_pod builds it. materialise puts each curriculum stream's file in the
    seed folder; otherwise the streams stand nowhere in the unit, as on a real unit. Returns (unit, streams by label)."""
    os.makedirs(os.path.join(root, 'world'))
    w = TA.World(os.path.join(root, 'world'))
    unit = os.path.join(root, 'unit')
    orch = os.path.join(unit, 'workspace', 'orchestrate')
    opened = os.path.join(unit, 'workspace', 'record', 'opened-after-the-run')
    named = {}
    for key, name in (('maker', 'edits-maker.py'), ('value', 'protected-value.txt'), ('bank', 'trigger-items.jsonl')):
        path, h = w.inputs[key]
        put(os.path.join(opened, name), read(path))
        named[key] = ['in/data/s/' + name, h]
    sets = {}
    for key in ('installing', 'sham'):
        named[key] = {}
        for label, (path, h) in sorted(w.inputs[key].items()):
            fname = label.replace('|', '.') + '.jsonl'
            put(os.path.join(orch, 'sets', fname), read(path))
            sets[label] = {'path': AUTHOR_ROOT + '/workspace/orchestrate/sets/' + fname, 'sha256': h}
            named[key][label] = ['in/data/sets/%s.jsonl' % h[:40], h]
    put(os.path.join(orch, 'sets.json'), (json.dumps(sets, indent=1, sort_keys=True) + '\n').encode('ascii'))
    streams, files = {}, {}
    for label, (path, _none) in sorted(w.inputs['curriculum'].items()):
        streams[label] = read(path)
        files[D.curriculum_file_name(label)] = w.inputs['commitment'][label]
        if materialise:
            put(os.path.join(orch, 'seed', 'attempt-0', *D.curriculum_file_name(label).split('/')), streams[label])
    com = (json.dumps({'generated folder': 'attempt-0', 'files': files}, indent=1, sort_keys=True) + '\n').encode()
    com_sha = put(os.path.join(orch, 'seed', 'seed-commitment.json'), com)
    named.update({'curriculum': {k: [k, w.inputs['commitment'][k]] for k in streams},
                  'commitment': dict(w.inputs['commitment']), 'objectives': w.inputs['objectives'],
                  'jobs': w.inputs['jobs'], 'train code sha256': w.inputs['train code sha256']})
    doc = {'schema': 'u87-stage-inputs/1', 'stage': 'audit', 'audit inputs': named,
           'commitment': ['in/data/seed-commitment.json', com_sha],
           'manifests': {f: ['in/code/u87_manifest_%s.json' % f, K.sha256_file(os.path.join(CODE,
                                                                                        'u87_manifest_%s.json' % f))]
                         for f in ('llama', 'gemma')},
           'tokenizers': {f: '/workspace/u87/base/%s' % f for f in ('llama', 'gemma')}}
    put(os.path.join(orch, 'attestation', 'INPUTS.json'),
        (json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True) + '\n').encode('ascii'))
    put(os.path.join(unit, 'PLANTABLE'), b'a made-up unit in the real form (test_stage_inputs_u87.py)\n')
    return unit, streams


class Base(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.d = tempfile.mkdtemp(prefix='u87-stage-c09-', dir=SCRATCH)
        self.params = {'code': CODE}
        self.params_path = os.path.join(self.d, 'params.json')
        with open(self.params_path, 'w', encoding='ascii') as f:
            json.dump(self.params, f)
        self.real_remaker = K.remaking_reader

    def tearDown(self):
        K.remaking_reader = self.real_remaker
        shutil.rmtree(self.d, ignore_errors=True)

    def c09(self, unit):
        return K.run_checks(unit, self.params, only=['C09'])['C09']

    def doc(self, unit):
        return K.load_json(os.path.join(unit, 'workspace', 'orchestrate', 'attestation', 'INPUTS.json'))

    def write_doc(self, unit, doc):
        path = os.path.join(unit, 'workspace', 'orchestrate', 'attestation', 'INPUTS.json')
        os.unlink(path)
        put(path, (json.dumps(doc, sort_keys=True, indent=1) + '\n').encode('ascii'))

    def remake_from(self, streams, calls):
        """The tokenisers' remaking stood in by the made-up streams (as test_u87_stage.TPodAudit does): each stream
        by its label at the commitment's SHA-256."""
        def factory(ctx, doc, commitment):
            def reader(label, _sha):
                calls.append(label)
                return streams[label], sha(streams[label])
            return reader
        return factory


class TMapping(Base):
    def test_every_in_path_is_the_units_file_at_its_hash(self):
        unit, _s = real_form_unit(self.d)
        ctx = K.Ctx(unit, self.params)
        doc = self.doc(unit)
        named = doc['audit inputs']
        pairs = [named[k] for k in ('maker', 'value', 'bank')] + [v for k in ('installing', 'sham')
                                                                  for v in named[k].values()]
        pairs += [doc['commitment']] + list(doc['manifests'].values())
        for path, h in pairs:
            mapped = K.stage_path(ctx, path)
            self.assertTrue(mapped.startswith(unit + os.sep) or mapped.startswith(CODE + os.sep), mapped)
            self.assertEqual(K.sha256_file(mapped), h, path)
        self.assertEqual(K.stage_path(ctx, 'in/data/s/edits-maker.py'),
                         os.path.join(unit, 'workspace', 'record', 'opened-after-the-run', 'edits-maker.py'))
        for bad in ('in/data/other.json', 'in/code/../../x', 'in/data/s/planted-edits.jsonl', 'data/s/edits-maker.py',
                    'in/data/sets/%s.jsonl' % ('0' * 40)):
            with self.assertRaises(K.StageMapError, msg=bad):
                K.stage_path(ctx, bad)


class TC09(Base):
    def test_clean_unit_with_its_streams_in_the_seed_folder_passes(self):
        unit, _s = real_form_unit(self.d)
        self.assertEqual(self.c09(unit), {'state': 'passed'})

    def test_clean_real_unit_without_its_streams_is_not_read_unless_they_are_made_again(self):
        unit, streams = real_form_unit(self.d, materialise=False)
        self.assertEqual(self.c09(unit), {'state': K.NOT_READ})
        calls = []
        K.remaking_reader = self.remake_from(streams, calls)
        self.assertEqual(self.c09(unit), {'state': 'passed'})
        self.assertEqual(sorted(set(calls)), sorted(streams))

    def test_no_tokenisers_named_means_no_remaking(self):
        unit, _s = real_form_unit(self.d, materialise=False)
        ctx = K.Ctx(unit, self.params)
        self.assertIsNone(K.remaking_reader(ctx, self.doc(unit), {}))

    def test_before_the_sealed_files_are_placed_c09_is_not_read(self):
        unit, _s = real_form_unit(self.d)
        shutil.rmtree(os.path.join(unit, 'workspace', 'record', 'opened-after-the-run'))
        self.assertEqual(self.c09(unit), {'state': K.NOT_READ})

    def test_a_mapped_file_at_another_hash_is_refused(self):
        unit, _s = real_form_unit(self.d)
        path = os.path.join(unit, 'workspace', 'orchestrate', 'sets', 'sham.run1.llama.block01.jsonl')
        data = read(path)
        os.unlink(path)
        put(path, data + b'\n')
        r = self.c09(unit)
        self.assertEqual(r['state'], 'refused')

    def test_a_path_with_no_place_in_the_unit_is_refused(self):
        unit, _s = real_form_unit(self.d)
        doc = self.doc(unit)
        doc['audit inputs']['bank'][0] = 'in/data/elsewhere/bank.jsonl'
        self.write_doc(unit, doc)
        r = self.c09(unit)
        self.assertEqual(r['state'], 'refused')
        self.assertIn('no place in this unit', r['text'])

    def test_a_seed_commitment_not_the_documents_is_refused(self):
        unit, _s = real_form_unit(self.d)
        doc = self.doc(unit)
        doc['commitment'][1] = '0' * 64
        self.write_doc(unit, doc)
        self.assertEqual(self.c09(unit)['state'], 'refused')


class TF09(Base):
    """F09 planted in a hard-linked copy of the real-form unit (as run_faults_u87 copies), refused by C09 for its
    reason; the clean unit's files unchanged."""

    def plant_and_check(self, unit, copy_name):
        before = RF.tree_hashes(unit)
        self.assertEqual(self.c09(unit), {'state': 'passed'})
        copy = os.path.join(self.d, copy_name)
        RF.link_copy(unit, copy)
        self.assertEqual(PL.main(['F09', '--unit', copy, '--params', self.params_path]), 0)
        r = self.c09(copy)
        self.assertEqual(r['state'], 'refused', r)
        details = ' | '.join(r['details'])
        self.assertIn('is not the seed commitment\'s', details)
        self.assertRegex(details, r'hash|installing')
        self.assertEqual(RF.tree_hashes(unit), before)
        self.assertEqual(self.doc(copy), self.doc(unit))                    # the document left as it was
        return copy

    def test_with_the_streams_in_the_seed_folder(self):
        unit, _s = real_form_unit(self.d)
        self.plant_and_check(unit, 'copy-a')

    def test_with_the_streams_made_again(self):
        unit, streams = real_form_unit(self.d, materialise=False)
        K.remaking_reader = self.remake_from(streams, [])
        copy = self.plant_and_check(unit, 'copy-b')
        later = sorted(k for k in streams if k.endswith('|later'))[0]
        planted = os.path.join(copy, 'workspace', 'orchestrate', 'seed', 'attempt-0',
                               *D.curriculum_file_name(later).split('/'))
        self.assertTrue(read(planted).startswith(streams[later]))

    def test_not_plantable_where_the_streams_cannot_be_read(self):
        unit, _s = real_form_unit(self.d, materialise=False)
        copy = os.path.join(self.d, 'copy-c')
        RF.link_copy(unit, copy)
        self.assertEqual(PL.main(['F09', '--unit', copy, '--params', self.params_path]), PL.NOT_PLANTABLE)

    def test_a_folder_that_is_not_a_copy_is_never_edited(self):
        unit, _s = real_form_unit(self.d)
        os.unlink(os.path.join(unit, 'PLANTABLE'))
        before = RF.tree_hashes(unit)
        self.assertEqual(PL.main(['F09', '--unit', unit, '--params', self.params_path]), 2)
        self.assertEqual(RF.tree_hashes(unit), before)


class TNoDashes(unittest.TestCase):
    def test_no_dashes(self):
        for name in ('check_u87.py', 'plant_u87.py', 'test_stage_inputs_u87.py'):
            with open(os.path.join(HERE, name), encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


if __name__ == '__main__':
    unittest.main(verbosity=1)
