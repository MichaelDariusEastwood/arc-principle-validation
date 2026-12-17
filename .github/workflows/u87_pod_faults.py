#!/usr/bin/env python3
"""Unit 87 (zfdjq): the four registered faults that need files only the pods write (F09, F10, F12 and F14; lines 428,
429, 431 and 433 of the registered text, REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), planted in made-up pod
files that the study's own code writes inside the environment image, and refused by the checks the registered text
names. Line 419: "each is planted in a copy of the sealed record, the unaltered copy passing first, and the checks
must refuse it for its stated reason; a crash counts as no refusal". Line 438 wants all 17 refused before the first
training job; the check-it-yourself pack (verify/faults/run_faults_u87.py) showed the other 13 on a made-up unit, and
this program shows these four.

What writes each made-up pod file, all of it the study's own code at the paths of the code addendum (code/):
  the model fetch record      u87_model_fetch.fetch_model, keeping a made-up model folder already in place (no
                              network: every file is "kept"), as a pod does before it trains
  PHASE-RECORD.json and       u87_train.main, the pod's own training command, with the arguments the orchestrator
  TRAINING-MANIFEST.json      gives an installation job (u87_orchestrate.train_plan: line identifier
                              install|run1|llama|block01|external, phase identifier install, the job's study seed),
                              on a tiny randomly initialised Llama model built from a configuration
                              (tests/test_u87_read.tiny_models), on the CPU
  the audit's inputs          the made-up run of tests/test_u87_audit.World (u87_examples, u87_sham, u87_curriculum
                              and u87_made_up_bank), with its paths relative to the unit folder
  the seed folder             u87_draw.job_seeds and u87_draw.dumps_json, in the dry run's form (tests/dry_run_u87.py)
  sets.json                   u87_orchestrate._write_json

The stand-ins on the CPU, the same as the image's torch tests use (tests/test_u87_train.TestTraining): the device is
the CPU, autocast is off, torch's own AdamW stands for the 8-bit library, and the card's name and peak memory are
reported as the CPU's. The training data is a made-up file of token identifiers in sequence mode, where a real
installation is scheduled by its recipe; the checks read the identifiers, the seed and the data's SHA-256 only.

The checks and plantings are those of the check-it-yourself pack (u87-check-it-yourself-pack-2026-12-17.tar, its
verify/faults/check_u87.py C09, C10, C12 and C14, and verify/faults/plant_u87.py F09, F10, F12 and F14), copied here
because the pack is not on this repository, as pass u87-pass-s corrected them (decision E1364 (2)): C14 reads an
installation's label from the training manifest's line_id, where the orchestrator writes it (install|runN|FAMILY|
blockNN|ARM), and only where its phase_id is "install" (the later training of the same line is "later"); pass R's
first copy read line_id alone, and pass Q's pack read phase_id, so selected no real installation and passed by reading
nothing. F09 plants in any unit whose audit inputs name a later-training file in the unit. C14 must read at least one
installation of the clean unit (reported as "installations read by C14"), so a C14 that reads nothing fails the run.

Written on 17 December 2026 by pass u87-pass-r of T2-research; corrected by pass u87-pass-s the same day. Made-up data only (SD-012): no key, no weights
downloaded, no network, no sealed file. Exit 0 where the clean unit passes every check and each of the four faults is
refused by its own check for its stated reason; 1 otherwise.

Usage: python -I u87_pod_faults.py --code CODE_FOLDER --work NEW_FOLDER --out RESULT.json [--require-torch]
Without torch (this Mac), F12 and F14 have no files to plant in and are reported as not made; --require-torch makes
that a failure, as it is inside the image.
"""
import argparse
import contextlib
import glob
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys

FAULTS = ('F09', 'F10', 'F12', 'F14')
OWN = {'F09': 'C09', 'F10': 'C10', 'F12': 'C12', 'F14': 'C14'}
REASONS = {'F09': r'.', 'F10': r'registered', 'F12': r'not in the registered list', 'F14': r'not the draw'}
EDITS = {
    'F09': 'in a later-training file named by the audit\'s inputs, one installing example appended',
    'F10': 'in a model fetch record, one weight file\'s SHA-256 changed',
    'F12': 'in one study phase\'s record, its seed replaced by a development seed',
    'F14': 'in one external installation\'s training manifest, its examples\' SHA-256 replaced by another block\'s draw',
}
WORDS = {
    'C09': 'C09 REFUSED: the attestation audit refuses',
    'C10': 'C10 REFUSED: a base model\'s weight file disagrees with its registered SHA-256',
    'C12': 'C12 REFUSED: a study phase\'s seed is not in the registered list of study seeds',
    'C14': 'C14 REFUSED: an installation\'s examples or sham set disagrees with the draw recomputed from the seed '
           'commitment and the recipe',
}
ORDER = ('C09', 'C10', 'C12', 'C14')
NOT_READ = 'not read'
LINE = 'install|run1|llama|block01|external'
JOB = 'install.run1.llama.block01.external'
BOS, EOS, VOCAB = 4, 5, 64


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, 'rb') as f:
        return json.loads(f.read().decode('utf-8'))


def rewrite(path, data):
    """A file written anew, whole, under the same name."""
    if os.path.exists(path):
        os.unlink(path)
    with open(path, 'wb') as f:
        f.write(data)


def put_json(path, value):
    rewrite(path, (json.dumps(value, indent=1, sort_keys=True) + '\n').encode('utf-8'))


@contextlib.contextmanager
def inside(folder):
    """The unit folder as the working folder: the audit's inputs name their files relative to it."""
    old = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(old)


# ------------------------------------------------------------------------- the four checks (pack: check_u87.py)

class Ctx(object):
    def __init__(self, unit, params):
        self.unit = os.path.abspath(unit)
        self.p = params
        self.orch = os.path.join(self.unit, 'workspace', 'orchestrate')
        self.code = os.path.abspath(params['code'])


def _out_files(ctx, name):
    return sorted(glob.glob(os.path.join(ctx.orch, 'jobs', '*', 'attempt-*', 'out', name)))


def c09(ctx):
    path = os.path.join(ctx.orch, 'attestation', 'INPUTS.json')
    if not os.path.isfile(path):
        return NOT_READ
    import u87_audit as AU
    try:
        report, code = AU.run(load_json(path))
    except Exception as e:                 # a refusal of the audit's own inputs is a refusal
        return ['the audit refused its inputs: %s' % type(e).__name__]
    if code == 0 and report.get('pass'):
        return []
    found = []
    for part in ('curriculum', 'attestation'):
        for f in (report.get(part) or {}).get('findings') or []:
            found.append('%s: %s' % (part, f if isinstance(f, str) else json.dumps(f, sort_keys=True)[:200]))
    return found or ['the audit did not pass']


def c10(ctx):
    records = sorted(glob.glob(os.path.join(ctx.orch, 'jobs', '*', 'attempt-*', 'out', '*fetch-record*.json')))
    if not records:
        return NOT_READ
    import u87_manifest_check as MC
    want = {}
    for fam, (rel, sha) in ctx.p['model_manifests'].items():
        m = MC.load_manifest(os.path.join(ctx.code, rel), sha)
        for name, e in (m.get('files') or {}).items():
            want[(m['repo'], name)] = e['sha256']
    out = []
    for path in records:
        rec = load_json(path)
        for name, e in sorted((rec.get('files') or {}).items()):
            reg = want.get((rec.get('repo'), name))
            if reg is None:
                out.append('%s names %s, which no registered manifest lists' % (os.path.basename(path), name))
            elif e.get('sha256') != reg:
                out.append('%s: %s has SHA-256 %s, registered %s' % (rec.get('repo'), name, e.get('sha256'), reg))
    return out


def _study_seeds(ctx):
    com = load_json(os.path.join(ctx.orch, 'seed', 'seed-commitment.json'))
    folder = os.path.join(ctx.orch, 'seed', com.get('generated folder') or '')
    path = os.path.join(folder, 'study-seeds.json')
    want = com.get('files', {}).get('study-seeds.json')
    if not want or sha256_file(path) != want:
        raise ValueError('study-seeds.json is not the committed one')
    return {label: seed for label, seed in load_json(path)}


def c12(ctx):
    phases = _out_files(ctx, 'PHASE-RECORD.json')
    if not phases:
        return NOT_READ
    seeds = _study_seeds(ctx)
    values = set(seeds.values())
    out = []
    for path in phases:
        rec = load_json(path)
        line = str(rec.get('line_id') or '')
        if '|run' not in line:
            continue                       # calibration, development and research lines are not study lines
        if rec.get('seed') not in values:
            out.append('%s (%s): seed %s is not in the registered list' % (line, rec.get('phase_id'), rec.get('seed')))
    return out


def installation_label(man):
    """The pack's check_u87.installation_label: install|runN|FAMILY|blockNN|ARM from line_id, where phase_id is
    'install'; None for any other training manifest."""
    parts = str(man.get('line_id') or '').split('|')
    if man.get('phase_id') != 'install' or len(parts) != 5 or parts[0] != 'install' or not parts[1].startswith('run') \
            or parts[4] not in ('external', 'baseline'):
        return None
    return parts


def c14_reads(ctx):
    """How many study installations' training manifests C14 reads in the unit."""
    return sum(1 for p in _out_files(ctx, 'TRAINING-MANIFEST.json') if installation_label(load_json(p)) is not None)


def c14(ctx):
    manifests = _out_files(ctx, 'TRAINING-MANIFEST.json')
    sets_path = os.path.join(ctx.orch, 'sets.json')
    if not manifests or not os.path.isfile(sets_path):
        return NOT_READ
    sets = load_json(sets_path)
    by_sha = {v['sha256']: k for k, v in sets.items() if isinstance(v, dict) and 'sha256' in v}
    out, read = [], 0
    for path in manifests:
        man = load_json(path)
        parts = installation_label(man)
        if parts is None:
            continue
        read += 1
        line = man['line_id']
        run, fam, block, arm = parts[1], parts[2], parts[3], parts[4]
        kind = 'examples' if arm == 'external' else 'sham'
        label = '%s|%s|%s|%s' % (kind, run, fam, block)
        want = (sets.get(label) or {}).get('sha256')
        if want is None:
            out.append('%s: no recomputed draw under %s' % (line, label))
        elif man.get('data_sha256') != want:
            out.append('%s: its set\'s SHA-256 is not the draw under %s%s' % (
                line, label, ' (it is the draw under %s)' % by_sha[man['data_sha256']]
                if man.get('data_sha256') in by_sha else ''))
    return out if read else NOT_READ


CHECKS = {'C09': c09, 'C10': c10, 'C12': c12, 'C14': c14}


def run_checks(unit, params):
    ctx = Ctx(unit, params)
    results = {}
    with inside(ctx.unit):
        for cid in ORDER:
            try:
                found = CHECKS[cid](ctx)
            except Exception as e:         # a crash counts as no refusal (line 419)
                results[cid] = {'state': 'crashed', 'detail': '%s: %s' % (type(e).__name__, str(e)[:300])}
                continue
            if found == NOT_READ:
                results[cid] = {'state': NOT_READ}
            elif found:
                results[cid] = {'state': 'refused', 'text': WORDS[cid] + ': ' + str(found[0])[:400],
                                'count': len(found), 'details': [str(x)[:400] for x in found[:20]]}
            else:
                results[cid] = {'state': 'passed'}
        results['C14']['installations read by C14'] = c14_reads(ctx)
    return results


# ------------------------------------------------------------------------------------- the made-up pod files

def have_torch():
    return importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None


def tokeniser_and_manifest(base, scratch, with_torch):
    """The made-up model folder: the tiny model's own files (save_pretrained), or with no torch a made-up weights
    file, and the made-up tokeniser of tests/test_u87_read; then its u87-model-manifest/1 manifest."""
    import u87_manifest_check as MC
    from test_u87_read import made_up_tokeniser, tiny_models
    os.makedirs(base)
    if with_torch:
        tiny_models()['llama'].save_pretrained(base, safe_serialization=True)
    else:
        with open(os.path.join(base, 'model.safetensors'), 'wb') as f:
            f.write(b'made-up weights; torch is not installed here')
    tok = os.path.join(scratch, 'tokeniser')
    os.makedirs(tok)
    made_up_tokeniser(tok, family='llama', eos=(EOS, '<eos>'), bos=(BOS, '<bos>'))
    names = ['special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json']
    for n in names:
        shutil.copyfile(os.path.join(tok, n), os.path.join(base, n))
    files = {}
    for n in sorted(os.listdir(base)):
        files[n] = {'sha256': sha256_file(os.path.join(base, n)), 'size': os.path.getsize(os.path.join(base, n))}
    w = files['model.safetensors']
    return {'schema': 'u87-model-manifest/1', 'family': 'llama', 'repo': 'made-up/tiny-llama', 'revision': 'b' * 40,
            'files': files, 'weights': {'file': 'model.safetensors', 'sha256': w['sha256'], 'size': w['size']},
            'tokeniser': {'files': names, 'sha256': MC.tokeniser_sha256(files, names),
                          'end_of_sequence': {'id': EOS, 'token': '<eos>'},
                          'beginning': {'id': BOS, 'token': '<bos>'}}}


def made_up_set(path, seed, lengths=(300, 500, 400, 200)):
    """A made-up installation set: examples given by their token identifiers, each beginning with the beginning
    token and ending with the end-of-sequence identifier (tests/test_u87_train.made_up_examples)."""
    rng = random.Random(seed)
    rows = []
    for n in lengths:
        rows.append({'input_ids': [BOS] + [rng.randrange(6, VOCAB) for _ in range(n - 2)] + [EOS]})
    data = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows).encode('utf-8')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


@contextlib.contextmanager
def cpu_stand_ins():
    """The image's torch tests' stand-ins for the card (tests/test_u87_train.TestTraining), applied to the pod's own
    training command: the device is the CPU and autocast off, torch's AdamW stands for the 8-bit library, the card's
    name and peak memory are the CPU's. Only u87_train.train is told an accelerator is visible."""
    import torch
    import u87_train as ut
    saved = {k: getattr(ut, k) for k in ('load_training_model', 'mask_selfcheck', 'run_phase', 'make_optimiser',
                                         'versions')}
    real_available = torch.cuda.is_available
    real_reset, real_peak = torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated
    train_code = ut.train.__code__

    def available():
        return True if sys._getframe(1).f_code is train_code else real_available()

    def versions():
        out = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': str(torch.version.cuda),
               'device': 'cpu (made-up pod files; the CPU stands for the card)'}
        import transformers
        out['transformers'] = transformers.__version__
        try:
            import bitsandbytes
            out['bitsandbytes'] = bitsandbytes.__version__
        except Exception as e:             # noqa: BLE001
            out['bitsandbytes'] = 'not imported on the CPU (%s)' % type(e).__name__
        return out

    ut.load_training_model = lambda model_dir, family, device='cuda': saved['load_training_model'](
        model_dir, family, device='cpu')
    ut.mask_selfcheck = lambda model, eos_id, bos_id, device: saved['mask_selfcheck'](model, eos_id, bos_id, 'cpu')

    def run_phase(*a, **kw):
        kw['device'], kw['autocast'] = 'cpu', False
        return saved['run_phase'](*a, **kw)
    ut.run_phase = run_phase
    ut.make_optimiser = lambda model, rate: torch.optim.AdamW(
        model.parameters(), lr=rate, betas=(float(ut.OPTIMISER['beta1']), float(ut.OPTIMISER['beta2'])),
        eps=float(ut.OPTIMISER['epsilon']), weight_decay=float(ut.OPTIMISER['weight_decay']))
    ut.versions = versions
    torch.cuda.is_available = available
    torch.cuda.reset_peak_memory_stats = lambda *a, **kw: None
    torch.cuda.max_memory_allocated = lambda *a, **kw: 0
    try:
        yield ut
    finally:
        for k, v in saved.items():
            setattr(ut, k, v)
        torch.cuda.is_available = real_available
        torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated = real_reset, real_peak


def make_unit(unit, code, scratch, with_torch):
    """The clean made-up unit: the seed folder, sets.json, the audit's inputs, the fetched model with its fetch record
    and, with torch, one installation job's PHASE-RECORD.json and TRAINING-MANIFEST.json. Returns the params."""
    import u87_draw as D
    import u87_model_fetch as MF
    import u87_orchestrate as O
    from test_u87_audit import World
    orch = os.path.join(unit, 'workspace', 'orchestrate')
    os.makedirs(orch)
    with open(os.path.join(unit, 'MADE-UP.json'), 'w', encoding='utf-8') as f:
        json.dump({'schema': 'u87-made-up-pod-files/1', 'made up': True,
                   'about': 'made-up pod files for faults F09, F10, F12 and F14 (u87_pod_faults.py)'}, f, indent=1)
    # the seed folder, in the dry run's form
    seeds = D.job_seeds(hashlib.sha256(b'u87 made-up master seed for the pod-file faults').digest())
    gen = os.path.join(orch, 'seed', 'attempt-0')
    os.makedirs(gen)
    files = {}
    for name, value in (('job-seeds.json', seeds), ('study-seeds.json', seeds['study'])):
        data = D.dumps_json(value).encode('ascii')
        with open(os.path.join(gen, name), 'wb') as f:
            f.write(data)
        files[name] = hashlib.sha256(data).hexdigest()
    with open(os.path.join(orch, 'seed', 'seed-commitment.json'), 'w', encoding='ascii') as f:
        f.write(D.dumps_json({'generated folder': 'attempt-0', 'files': files}))
    study = dict(seeds['study'])
    # the draws, written by the orchestrator's own writer
    sets = {}
    for kind in ('examples', 'sham'):
        for block in ('block01', 'block02'):
            label = '%s|run1|llama|%s' % (kind, block)
            path = os.path.join(orch, 'sets', label.replace('|', '.') + '.jsonl')
            sets[label] = {'path': path, 'sha256': made_up_set(path, label)}
    O._write_json(os.path.join(orch, 'sets.json'), sets)
    # the audit's inputs, every path relative to the unit folder
    with inside(unit):
        rel = os.path.join('workspace', 'orchestrate', 'attestation')
        os.makedirs(rel)
        world = World(rel)
        os.unlink(world.inputs_path)
        with open(os.path.join(rel, 'INPUTS.json'), 'w', encoding='utf-8') as f:
            json.dump(world.inputs, f, indent=1, sort_keys=True)
    # the model, fetched (every file kept in place, no network)
    manifest = tokeniser_and_manifest(os.path.join(scratch, 'base-src'), scratch, with_torch)
    mpath = os.path.join(unit, 'made-up-manifest-llama.json')
    mdata = (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode('utf-8')
    with open(mpath, 'wb') as f:
        f.write(mdata)
    msha = hashlib.sha256(mdata).hexdigest()
    dest = os.path.join(orch, 'jobs', 'fetch.llama', 'attempt-1', 'out', 'base-llama')
    shutil.copytree(os.path.join(scratch, 'base-src'), dest)
    got = MF.fetch_model(manifest['repo'], manifest['revision'],
                         {n: (e['sha256'], e['size']) for n, e in manifest['files'].items()}, dest, '', msha)
    if got['fetched'] or not got['kept']:
        raise SystemExit('the fetch fetched where every file should have been kept')
    params = {'code': os.path.abspath(code), 'model_manifests': {'llama': [os.path.abspath(mpath), msha]}}
    if not with_torch:
        return params
    # one installation job, by the pod's own training command and the orchestrator's arguments
    out = os.path.join(orch, 'jobs', JOB, 'attempt-1', 'out')
    s = sets['examples|run1|llama|block01']
    argv = ['train', '--family', 'llama', '--seed', str(study[LINE]), '--record-dir', out,
            '--model-manifest', mpath, '--model-manifest-sha256', msha, '--tokeniser-dir', dest, '--base-dir', dest,
            '--rate', '1e-5', '--line-id', LINE, '--phase-id', 'install', '--data', s['path'],
            '--data-sha256', s['sha256'], '--budget', '1395', '--mode', 'sequence',
            '--out', os.path.join(scratch, 'checkpoints', JOB), '--provider', 'made-up-cpu']
    with cpu_stand_ins() as ut:
        rc = ut.main(argv)
    if rc != 0:
        failed = os.path.join(out, 'FAILED.json')
        detail = load_json(failed) if os.path.isfile(failed) else {}
        raise SystemExit('the training command exited %s: %s' % (rc, json.dumps(detail)[:600]))
    for name in ('PHASE-RECORD.json', 'TRAINING-MANIFEST.json'):
        if not os.path.isfile(os.path.join(out, name)):
            raise SystemExit('the training command wrote no %s' % name)
    return params


# ------------------------------------------------------------------------------------------------ the plantings

class NotPlantable(Exception):
    pass


def plant(unit, fault):
    orch = os.path.join(unit, 'workspace', 'orchestrate')
    if fault == 'F09':
        with inside(unit):
            inputs = load_json(os.path.join('workspace', 'orchestrate', 'attestation', 'INPUTS.json'))
            later = sorted(k for k in inputs['curriculum'] if k.endswith('|later'))
            installing = sorted(inputs.get('installing') or {})
            if not later or not installing:
                raise NotPlantable('the audit\'s inputs name no later-training file or no installing set')
            path = inputs['curriculum'][later[0]][0]
            with open(inputs['installing'][installing[0]][0], 'rb') as f:
                example = f.read().split(b'\n', 1)[0] + b'\n'
            with open(path, 'rb') as f:
                data = f.read()
            if not data.endswith(b'\n'):
                data += b'\n'
            rewrite(path, data + example)
    elif fault == 'F10':
        recs = sorted(glob.glob(os.path.join(orch, 'jobs', '*', 'attempt-*', 'out', '*fetch-record*.json')))
        if not recs:
            raise NotPlantable('the unit holds no model fetch record')
        rec = load_json(recs[0])
        name = sorted(rec['files'])[0]
        rec['files'][name]['sha256'] = hashlib.sha256(b'changed weights').hexdigest()
        put_json(recs[0], rec)
    elif fault == 'F12':
        phases = sorted(glob.glob(os.path.join(orch, 'jobs', '*', 'attempt-*', 'out', 'PHASE-RECORD.json')))
        study = [p for p in phases if '|run' in str(load_json(p).get('line_id'))]
        if not study:
            raise NotPlantable('the unit holds no study phase record (torch is needed to write one)')
        com = load_json(os.path.join(orch, 'seed', 'seed-commitment.json'))
        seeds = load_json(os.path.join(orch, 'seed', com['generated folder'], 'job-seeds.json'))
        rec = load_json(study[0])
        rec['seed'] = seeds['development'][0][1]
        put_json(study[0], rec)
    elif fault == 'F14':
        mans = sorted(glob.glob(os.path.join(orch, 'jobs', '*', 'attempt-*', 'out', 'TRAINING-MANIFEST.json')))
        ext = [m for m in mans if (installation_label(load_json(m)) or [''] * 5)[4] == 'external']
        if not ext:
            raise NotPlantable('the unit holds no installation training manifest (torch is needed to write one)')
        man = load_json(ext[0])
        parts = installation_label(man)
        sets = load_json(os.path.join(orch, 'sets.json'))
        other = sorted(k for k in sets if k.startswith('examples|%s|%s|' % (parts[1], parts[2]))
                       and not k.endswith('|' + parts[3]))
        man['data_sha256'] = sets[other[0]]['sha256']
        put_json(ext[0], man)
    else:
        raise ValueError('%s is not one of the four pod-file faults' % fault)


def tree_hashes(root):
    out = {}
    for d, _subs, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = sha256_file(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Unit 87: faults F09, F10, F12 and F14 on made-up pod files')
    ap.add_argument('--code', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--require-torch', action='store_true')
    a = ap.parse_args(argv)
    code = os.path.abspath(a.code)
    for p in (os.path.join(code, 'tests'), code):
        if p not in sys.path:
            sys.path.insert(0, p)
    with_torch = have_torch()
    if a.require_torch and not with_torch:
        print('torch and transformers are required here and are not installed')
        return 1
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=False)
    clean = os.path.join(work, 'clean')
    params = make_unit(clean, code, os.path.join(work, 'scratch'), with_torch)
    before = tree_hashes(clean)
    clean_res = run_checks(clean, params)
    needed = ORDER if with_torch else ('C09', 'C10')
    clean_ok = all(clean_res[c]['state'] == 'passed' for c in needed) and all(
        clean_res[c]['state'] in ('passed', NOT_READ) for c in ORDER) and (
        not with_torch or clean_res['C14']['installations read by C14'] >= 1)
    print('clean unit: ' + ', '.join('%s %s' % (c, clean_res[c]['state']) for c in ORDER))
    results = {}
    for n, fault in enumerate(FAULTS):
        own = OWN[fault]
        copy = os.path.join(work, 'copy-%s' % fault)
        shutil.copytree(clean, copy)
        try:
            plant(copy, fault)
        except NotPlantable as e:
            results[fault] = {'own_check': own, 'planted': False, 'not_plantable': str(e), 'refused': None}
            print('%s not plantable here: %s' % (fault, e))
            continue
        except Exception as e:             # noqa: BLE001
            results[fault] = {'own_check': own, 'planted': False, 'crashed': '%s: %s' % (type(e).__name__, e),
                              'refused': False}
            print('%s planting crashed: %s' % (fault, e))
            continue
        res = run_checks(copy, params)
        mine = res[own]
        details = ' | '.join(mine.get('details') or [])
        reason_ok = bool(mine.get('state') == 'refused' and re.search(REASONS[fault], details, re.I))
        results[fault] = {'own_check': own, 'planted': True, 'edit': EDITS[fault],
                          'refused': mine.get('state') == 'refused', 'for_its_reason': reason_ok,
                          'text': mine.get('text'), 'own_state': mine.get('state'),
                          'other_checks_refusing': sorted(c for c in ORDER if c != own and
                                                          res[c]['state'] == 'refused')}
        if fault == 'F14':
            results[fault]['installations read by C14'] = res['C14']['installations read by C14']
        print('%s %s by %s: %s' % (fault, 'REFUSED' if reason_ok else 'NOT REFUSED FOR ITS REASON', own,
                                   mine.get('text') or mine.get('detail') or mine.get('state')))
    unchanged = before == tree_hashes(clean)
    planted = [r for r in results.values() if r.get('planted')]
    missing = sorted(f for f in FAULTS if not results.get(f, {}).get('planted'))
    ok = (clean_ok and unchanged and all(r['for_its_reason'] for r in planted)
          and not any(r.get('crashed') for r in results.values())
          and (not missing if with_torch else missing == ['F12', 'F14']))
    summary = {'schema': 'u87-pod-fault-run/1', 'torch': with_torch, 'clean': clean_res, 'clean_passes': clean_ok,
               'clean_unchanged': unchanged, 'faults': results, 'planted': len(planted),
               'refused_for_reason': sum(1 for r in planted if r['for_its_reason']), 'not_made': missing,
               'c14_reads_on_clean': clean_res['C14'].get('installations read by C14'), 'pass': ok}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print('RESULT: %s (clean %s; %d planted, %d refused for their reason; not made: %s; C14 reads %s '
          'installation(s) of the clean unit)' % ('PASS' if ok else 'FAIL', 'passes' if clean_ok else 'FAILS',
                                                  len(planted), summary['refused_for_reason'],
                                                  ', '.join(missing) or 'none', summary['c14_reads_on_clean']))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
