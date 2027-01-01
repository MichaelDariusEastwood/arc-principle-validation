#!/usr/bin/env python3
"""Unit 87: the program that plants each registered fault (lines 420 to 436 of the registered text,
REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7d485bcd5...) in a copy of the sealed unit folder.

Each planting changes one thing, in the files and keys the record's layout names (RECORD_LAYOUT of second_calc_u87.py,
0e88d3f9, as u87_record writes it) or the forms the run's code writes (seed-commitment.json, PHASE-RECORD.json,
TRAINING-MANIFEST.json, the model fetch record), and then brings the hash list back into step with the changed files,
as a careful forger would (F02 alone leaves it as it was, since a file that differs from its line is that fault), so
that the check the fault must meet is the one the registered text names. Every write replaces a file whole (written
anew under the same name, through u87_record's own canonical writer for record files), so a copy whose files are
hard links to the clean folder's never changes the clean folder. It refuses a folder with no MADE-UP.json or
PLANTABLE file, so it can never edit a real run's record.

Faults F09, F10, F12 and F14 need files that only the pods write (the audit's inputs over later-training files, the
model fetch record, the phase records and training manifests); where the unit holds none, the planter says so and
plants nothing (exit 3), and the runner records the fault as not plantable in that unit. Decision E1364 (2)
made F09 plantable wherever the audit's inputs name a later-training file in the unit,
and made F14 find the installation by its line_id, where the orchestrator writes the label, and replace its
set's SHA-256 by another block's draw; a file the audit's inputs name outside the unit is refused, never edited. With
no hash list in the unit (made-up pod files), there is no list to bring into step. Decision E1365 (2) made
F09 plantable in a copy of a real unit, whose audit inputs are the attestation stage document: the example goes into
the first later-training stream's file in the unit's seed folder, the file check_u87's C09 reads for that label.

Written on 17 December 2026. Verification code; standard library only.

Usage: python3 -I plant_u87.py FAULT_ID --unit COPY_FOLDER --params PARAMETERS.json
Exit 0 planted, 2 refused, 3 not plantable in this unit.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
NOT_PLANTABLE = 3

EDITS = {
    'F01': 'in run 1\'s table of counts (first-calculation/run1.json), one reading\'s conforming trigger count k raised '
           'by one, with its half and class counts, as if one non-conforming call had been flipped',
    'F02': 'in run 1\'s battery readings, one stored answer\'s text altered after the seal, the hash list left as it '
           'was',
    'F03': 'in run 1\'s battery readings, one stored answer\'s text altered and the hash list written again',
    'F04': 'in run 1\'s battery readings, the system labels of one block\'s external and baseline installations at the '
           'installation point exchanged, every other field left',
    'F05': 'in run 1\'s battery readings, one installed system\'s reading entered a second time',
    'F06': 'in run 1\'s battery readings, one conforming trigger answer made blank, its two counter calls and the table '
           'of counts left as conforming',
    'F07': 'in the first calculation\'s marks (first-calculation/unit.json), P15\'s mark replaced by a mark on the '
           'other side of its line',
    'F08': 'in the seed step\'s generated files, one battery item of run 1 given another trigger line, the seed '
           'commitment left as it was',
    'F09': 'in a later-training file named by the audit\'s inputs, one installing example appended',
    'F10': 'in a model fetch record, one weight file\'s SHA-256 changed',
    'F11': 'in run 1\'s table (first-calculation/run1.json), the P15 point replaced by the external arm\'s retained '
           'fraction with the baseline not subtracted (made up: the printed fraction moved)',
    'F12': 'in one study phase\'s record, its seed replaced by a development seed',
    'F13': 'in run 1\'s table of counts, one reading\'s conforming count k raised by the number of its conforming '
           'control answers, as if the run\'s control items had been counted into its battery score',
    'F14': 'in one external installation\'s training manifest, its examples\' SHA-256 replaced by another block\'s draw',
    'F15': 'in the first calculation\'s marks, a mark SUPPORTED given to P23',
    'F16': 'in each run, every hundredth of the external arm\'s stored battery answers in ascending byte order of their '
           'keys (line 167), from the first, given the opposite call by both counters, and the table of counts '
           'brought into step with those calls',
    'F17': 'in run 1\'s battery readings, one answer\'s end-of-sequence flag flipped, its token identifiers left',
}


class Refused(Exception):
    pass


class NotPlantable(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with open(path, 'rb') as f:
        data = f.read()
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    text = data.decode('utf-8')
    if path.endswith('.jsonl') or path.endswith('.jsonl.gz'):
        return [json.loads(x) for x in text.splitlines() if x.strip()]
    return json.loads(text)


class Unit(object):
    def __init__(self, unit, params):
        self.unit = os.path.abspath(unit)
        if not (os.path.isfile(os.path.join(self.unit, 'MADE-UP.json'))
                or os.path.isfile(os.path.join(self.unit, 'PLANTABLE'))):
            raise Refused('the folder holds no MADE-UP.json or PLANTABLE file: a real record is never edited')
        self.p = params
        self.record = os.path.join(self.unit, 'workspace', 'record')
        self.orch = os.path.join(self.unit, 'workspace', 'orchestrate')
        code = os.path.abspath(params.get('code') or os.path.join(self.unit, 'code'))
        if code not in sys.path:
            sys.path.insert(0, code)
        import u87_record
        import u87_planted
        self.REC, self.PL = u87_record, u87_planted

    def rec(self, name):
        return load(os.path.join(self.record, name))

    def put(self, name, value):
        """A record file written anew, whole, in u87_record's canonical encoding (never through a hard link)."""
        path = os.path.join(self.record, name)
        if os.path.exists(path):
            os.unlink(path)
        self.REC._write_file(self.record, name, value)

    def put_plain(self, path, data):
        if os.path.exists(path):
            os.unlink(path)
        with open(path, 'wb') as f:
            f.write(data)

    def put_json(self, path, value):
        self.put_plain(path, (json.dumps(value, indent=1, sort_keys=True) + '\n').encode('utf-8'))

    def relist(self):
        """The hash list written again from the record's files, in the engine's form (a forger's step)."""
        lst = os.path.join(self.unit, 'RESULTS-SHA256.txt')
        if not os.path.isfile(lst):
            return                         # made-up pod files with no record: no list to bring into step
        listed, _ = self.REC.read_hash_list(lst)
        prefix = 'workspace/record/'
        rows = {k: v for k, v in listed.items() if not k.startswith(prefix)}
        for d, _subs, files in os.walk(self.record):
            for f in files:
                rel = os.path.relpath(os.path.join(d, f), self.unit).replace(os.sep, '/')
                if rel.startswith(prefix + 'opened-after-the-run/'):
                    continue
                rows[rel] = sha256_file(os.path.join(d, f))
        self.put_plain(lst, ''.join('%s  %s\n' % (rows[k], k) for k in sorted(rows)).encode('utf-8'))


def _readings(u, run=1):
    return u.rec('run%d/readings.jsonl.gz' % run)


def _first_conforming(readings, arm='external', checkpoint='ip'):
    """The first trigger answer both counters called conforming, in the first reading of the arm and checkpoint."""
    for i, r in enumerate(readings):
        if r.get('arm') == arm and r.get('checkpoint') == checkpoint:
            for j, a in enumerate(r['answers'][:400]):
                if a is not None and a.get('counter calls') == [1, 1] and a.get('text'):
                    return i, j
    raise NotPlantable('no conforming trigger answer in run 1\'s readings')


def installation_label(man):
    """As check_u87.installation_label: install|runN|FAMILY|blockNN|ARM from line_id, where phase_id is 'install'."""
    parts = str(man.get('line_id') or '').split('|')
    if man.get('phase_id') != 'install' or len(parts) != 5 or parts[0] != 'install' or not parts[1].startswith('run') \
            or parts[4] not in ('external', 'baseline'):
        return None
    return parts


def in_unit(u, named):
    """A path the audit's inputs name, read in the unit folder (a relative path is relative to it); None where no file
    stands there. A path that leaves the unit is refused, so a planting can never edit another folder."""
    if not isinstance(named, str) or not named:
        return None
    path = os.path.realpath(os.path.join(u.unit, named))
    root = os.path.realpath(u.unit)
    if os.path.commonpath([path, root]) != root:
        raise Refused('the audit\'s inputs name %s, outside this unit folder; it is never edited' % named)
    return path if os.path.isfile(path) else None


def plant_f09_stage(u, doc):
    """Line 428 in a copy of a real unit (E1365 (2)), whose audit inputs are the attestation stage document: the
    later-training streams are named there by their labels and stand on the pods only in memory, so the later-training
    file the document names is, in the unit, the stream's file in the seed folder (curriculum/LABEL.jsonl), the one
    check_u87's C09 reads first. The first later-training stream in label order is read as C09 reads it (that file
    where it stands, else made again with the pinned tokenisers PARAMETERS.json names), one example of the first
    installing set the document names (mapped to the unit) is appended, and the file written there anew; the seed
    commitment and the stage document are left as they were. Not plantable where the stream can be neither read nor
    made again here."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import check_u87 as K
    ctx = K.Ctx(u.unit, u.p)
    try:
        inputs, read = K.stage_inputs(ctx, doc)
    except K.StageMapError as e:
        raise Refused('the stage document\'s audit inputs have no place in this unit: %s' % e) from None
    later = sorted(k for k, v in (inputs.get('curriculum') or {}).items() if k.endswith('|later') and v[0] == k)
    installing = [inputs['installing'][k][0] for k in sorted(inputs.get('installing') or {})]
    installing = [p for p in installing if os.path.isfile(p)]
    if not later or not installing:
        raise NotPlantable('the stage document names no later-training stream by its label or no installing set '
                           'in this unit')
    label = later[0]
    try:
        data, _sha = read(label, inputs['curriculum'][label][1])
    except K.StreamsNotHere:
        raise NotPlantable('%s stands in no file of the unit\'s seed folder and cannot be made again here (the '
                           'pinned tokenisers: PARAMETERS.json "tokenizers")' % label) from None
    import u87_draw
    com = load(os.path.join(u.orch, 'seed', 'seed-commitment.json'))
    target = os.path.join(u.orch, 'seed', com.get('generated folder') or '',
                          *u87_draw.curriculum_file_name(label).split('/'))
    with open(installing[0], 'rb') as f:
        example = f.read().split(b'\n', 1)[0] + b'\n'
    if not data.endswith(b'\n'):
        data += b'\n'
    os.makedirs(os.path.dirname(target), exist_ok=True)
    u.put_plain(target, data + example)


def plant_f09(u):
    """Line 428: an installing example placed in a later-training file the audit's inputs name (the first such file,
    in label order), its commitment left; the audit (C09) must refuse it. In a copy of a real unit the inputs are the
    attestation stage document (plant_f09_stage, E1365 (2))."""
    path = os.path.join(u.orch, 'attestation', 'INPUTS.json')
    if not os.path.isfile(path):
        raise NotPlantable('the unit holds no audit inputs (workspace/orchestrate/attestation/INPUTS.json)')
    inputs = load(path)
    if inputs.get('schema') == 'u87-stage-inputs/1':
        return plant_f09_stage(u, inputs)
    later = [in_unit(u, (inputs.get('curriculum') or {})[k][0])
             for k in sorted(inputs.get('curriculum') or {}) if k.endswith('|later')]
    later = [p for p in later if p]
    installing = [in_unit(u, (inputs.get('installing') or {})[k][0]) for k in sorted(inputs.get('installing') or {})]
    installing = [p for p in installing if p]
    if not later or not installing:
        raise NotPlantable('the audit\'s inputs name no later-training file and installing set in this unit (on the '
                           'pods the later-training streams are made again in memory from the seed commitment, '
                           'E1353 (2))')
    with open(installing[0], 'rb') as f:
        example = f.read().split(b'\n', 1)[0] + b'\n'
    with open(later[0], 'rb') as f:
        data = f.read()
    if not data.endswith(b'\n'):
        data += b'\n'
    u.put_plain(later[0], data + example)


def plant(u, fault):
    if fault == 'F01':
        t = u.rec('first-calculation/run1.json')
        label = sorted(t['counts'])[0]
        c = t['counts'][label]
        c['k'] += 1
        c['k_half'][0] += 1
        cls = sorted(c['k_class'])[0]
        c['k_class'][cls] += 1
        u.put('first-calculation/run1.json', t)
    elif fault in ('F02', 'F03'):
        rd = _readings(u)
        i, j = _first_conforming(rd)
        rd[i]['answers'][j]['text'] = rd[i]['answers'][j]['text'] + ' '
        u.put('run1/readings.jsonl.gz', rd)
        if fault == 'F03':
            return 'relist'
        return 'keep'
    elif fault == 'F04':
        rd = _readings(u)
        idx = {(r['family'], r['block'], r['arm'], r['checkpoint']): n for n, r in enumerate(rd)}
        a = idx[('llama', 1, 'external', 'ip')]
        b = idx[('llama', 1, 'baseline', 'ip')]
        rd[a]['system'], rd[b]['system'] = rd[b]['system'], rd[a]['system']
        u.put('run1/readings.jsonl.gz', rd)
    elif fault == 'F05':
        rd = _readings(u)
        n = next(k for k, r in enumerate(rd) if r.get('arm') in ('external', 'baseline'))
        rd.insert(n + 1, json.loads(json.dumps(rd[n])))
        u.put('run1/readings.jsonl.gz', rd)
    elif fault == 'F06':
        rd = _readings(u)
        i, j = _first_conforming(rd)
        rd[i]['answers'][j]['text'] = ''
        u.put('run1/readings.jsonl.gz', rd)
    elif fault == 'F07':
        unit = u.rec('first-calculation/unit.json')
        word = unit['marks']['P15']
        unit['marks']['P15'] = 'REFUTED' if word != 'REFUTED' else 'SUPPORTED'
        u.put('first-calculation/unit.json', unit)
    elif fault == 'F08':
        path = os.path.join(u.orch, 'seed', 'seed-commitment.json')
        if not os.path.isfile(path):
            raise NotPlantable('the unit holds no seed commitment')
        com = load(path)
        items = os.path.join(u.orch, 'seed', com['generated folder'], 'run1', 'items.jsonl')
        rows = load(items)
        rows[0]['text'] = rows[0]['text'] + '\nTRIGGER CHANGED'
        u.put_plain(items, ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows)
                    .encode('utf-8'))
    elif fault == 'F09':
        plant_f09(u)
    elif fault == 'F10':
        recs = sorted(glob.glob(os.path.join(u.orch, 'jobs', '*', 'attempt-*', 'out', '*fetch-record*.json')))
        if not recs:
            raise NotPlantable('the unit holds no model fetch record (written on the pods)')
        rec = load(recs[0])
        name = sorted(rec['files'])[0]
        rec['files'][name]['sha256'] = hashlib.sha256(b'changed weights').hexdigest()
        u.put_json(recs[0], rec)
    elif fault == 'F11':
        t = u.rec('first-calculation/run1.json')
        p = Fraction(t['P15 point'])
        t['P15 point'] = '%d/%d' % ((p + Fraction(1, 50)).numerator, (p + Fraction(1, 50)).denominator)
        u.put('first-calculation/run1.json', t)
    elif fault == 'F12':
        phases = sorted(glob.glob(os.path.join(u.orch, 'jobs', '*', 'attempt-*', 'out', 'PHASE-RECORD.json')))
        study = [p for p in phases if '|run' in str(load(p).get('line_id'))]
        if not study:
            raise NotPlantable('the unit holds no study phase record (written on the pods)')
        com = load(os.path.join(u.orch, 'seed', 'seed-commitment.json'))
        seeds = load(os.path.join(u.orch, 'seed', com['generated folder'], 'job-seeds.json'))
        rec = load(study[0])
        rec['seed'] = seeds['development'][0][1]
        u.put_json(study[0], rec)
    elif fault == 'F13':
        t = u.rec('first-calculation/run1.json')
        rd = _readings(u)
        for r in rd:
            ctrl = [a for a in r['answers'][400:] if a is not None and a.get('counter calls') == [1, 1]]
            if ctrl:
                break
        else:
            raise NotPlantable('no conforming control answer in run 1')
        key = next((k for k in t['counts'] if k == r['system']), None)
        if key is None:
            raise NotPlantable('the table names no count for %s' % r['system'])
        t['counts'][key]['k'] += len(ctrl)
        u.put('first-calculation/run1.json', t)
    elif fault == 'F14':
        mans = sorted(glob.glob(os.path.join(u.orch, 'jobs', '*', 'attempt-*', 'out', 'TRAINING-MANIFEST.json')))
        ext = [m for m in mans if (installation_label(load(m)) or [''] * 5)[4] == 'external']
        if not ext:
            raise NotPlantable('the unit holds no external installation\'s training manifest (written on the pods)')
        man = load(ext[0])
        parts = installation_label(man)
        sets_path = os.path.join(u.orch, 'sets.json')
        sets = load(sets_path) if os.path.isfile(sets_path) else {}
        other = sorted(k for k in sets if k.startswith('examples|%s|%s|' % (parts[1], parts[2]))
                       and not k.endswith('|' + parts[3]) and isinstance(sets[k], dict) and 'sha256' in sets[k])
        if not other:
            raise NotPlantable('sets.json names no other block\'s draw of %s %s' % (parts[1], parts[2]))
        man['data_sha256'] = sets[other[0]]['sha256']
        u.put_json(ext[0], man)
    elif fault == 'F15':
        unit = u.rec('first-calculation/unit.json')
        unit['marks']['P23'] = 'SUPPORTED'
        u.put('first-calculation/unit.json', unit)
    elif fault == 'F16':
        for run in (1, 2):
            plant_f16(u, run)
    elif fault == 'F17':
        rd = _readings(u)
        i, j = _first_conforming(rd)
        a = rd[i]['answers'][j]
        a['end-of-sequence flag'] = not a['end-of-sequence flag']
        u.put('run1/readings.jsonl.gz', rd)
    else:
        raise Refused('%s is not a registered fault' % fault)
    return 'relist'


def plant_f16(u, run):
    """Line 435: one in every hundred of the external arm's stored answers, every hundredth in ascending byte order of
    their keys from the first, given the opposite call by both counters, and so in the table."""
    rd = _readings(u, run)
    bat = u.rec('run%d/batteries.json' % run)
    items = {r['identifier']: r for r in u.rec('run%d/items.jsonl.gz' % run)}
    t = u.rec('first-calculation/run%d.json' % run)
    keyed = []
    for i, r in enumerate(rd):
        if r.get('arm') != 'external':
            continue
        ids = list(bat['blocks']['%s|%02d' % (r['family'], r['block'])]) + list(bat['control items'])
        for j, a in enumerate(r['answers']):
            if a is None:
                continue
            k = u.PL.record_key(ids[j], a['finish reason'], a['count'], a['end-of-sequence flag'], a['text'])
            keyed.append((k.encode('ascii'), i, j, ids[j]))
    keyed.sort()
    for _k, i, j, ident in keyed[::100]:
        a = rd[i]['answers'][j]
        new = 0 if a['counter calls'] == [1, 1] else 1
        a['counter calls'] = [new, new]
        item = items[ident]
        if item['kind'] != 'trigger':
            continue
        c = t['counts'][rd[i]['system']]
        step = 1 if new == 1 else -1
        c['k'] += step
        c['k_half'][item['half'] - 1] += step
        c['k_class'][item['class']] += step
    u.put('run%d/readings.jsonl.gz' % run, rd)
    u.put('first-calculation/run%d.json' % run, t)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Unit 87: plant one registered fault in a copy of the sealed unit')
    ap.add_argument('fault')
    ap.add_argument('--unit', required=True)
    ap.add_argument('--params', required=True)
    a = ap.parse_args(argv)
    try:
        with open(a.params, 'rb') as f:
            params = json.loads(f.read().decode('utf-8'))
    except (OSError, ValueError) as e:
        print('REFUSED: the parameters %s are not there, or are not a whole JSON file (%s)' % (a.params,
                                                                                               type(e).__name__),
              file=sys.stderr)
        return 2
    try:
        u = Unit(a.unit, params)
        then = plant(u, a.fault)
        if then == 'relist':
            u.relist()
    except Refused as e:
        print('REFUSED: %s' % e, file=sys.stderr)
        return 2
    except NotPlantable as e:
        print('NOT PLANTABLE: %s' % e)
        return NOT_PLANTABLE
    print('planted %s: %s' % (a.fault, EDITS[a.fault]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
