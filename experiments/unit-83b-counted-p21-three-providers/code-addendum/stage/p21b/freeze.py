"""The runtime freeze record (field 344-47, "The runtime freeze record"; 344-55, step 7).

The record, deposited on the public component and read back before the first study pair, holds what Unit 83's held
(the hashes of every executed file, the repair log, admission's receipts, the tier and the numbers of pairs in flight),
with the engines admitted, each engine's projection and its inputs, each synchronous engine's pair gate, and Claude
Sonnet 5.5's two reference rates from admission. It is written once; after it, nothing changes. The check of frozen
bytes and of the interpreter is Unit 83's (its freeze.check_frozen), read for this stage.
"""
import json
import os
import platform
import sys
from pathlib import Path

from p21base.common import GateError, file_sha, load, now, save

from . import cfg, collect, gate, osf

FREEZE = 'freeze.json'
DEPOSIT = 'freeze_deposit.json'
RECORDS = ('registration_confirmation.json', 'bank_commitment.json', 'commitment_deposit.json',
           'admission/admission_receipt.json', 'admission/in_flight.json', 'run_start.json', 'environment.json')


def write(root, config):
    root = Path(root)
    if (root / FREEZE).exists():
        raise GateError('Do not overwrite a freeze')
    stage = cfg.stage_root()
    environment = {'python': sys.version, 'implementation': platform.python_implementation(),
                   'platform': platform.platform(), 'utc': now()}
    save(root / 'environment.json', environment)
    admission = load(root / 'admission' / 'admission_receipt.json')
    in_flight = load(root / 'admission' / 'in_flight.json')
    manifest = gate.manifest_path(stage)
    if not manifest.is_file():
        raise GateError('the addendum\'s manifest is absent: the runtime freeze records the deposited code')
    files = {'stage/' + rel: file_sha(stage / rel) for rel in sorted(gate.manifest_files(stage))}
    for rel in RECORDS:
        if (root / rel).exists():
            files[rel] = file_sha(root / rel)
    for path in gate.repair_paths(root):
        files[path.relative_to(root).as_posix()] = file_sha(path)
    engines = {}
    for engine in admission['admitted']:
        row = admission['engines'][engine]
        engines[engine] = {'projection': row.get('projection'), 'mean_charge': row.get('mean_charge'),
                           'median_call_seconds': row.get('median_call_seconds'),
                           'pairs_in_flight': in_flight['engines'][engine]['pairs_in_flight'],
                           'cap_usd': admission['caps_usd'][engine]}
        if config['engines'][engine]['route'] != 'batch':
            engines[engine]['pair_gate_usd'] = {'with_window': collect.pair_gate(config, engine, 1)}
        if row.get('reference'):
            engines[engine]['reference_rates'] = row['reference']
    record = {'created_utc': now(), 'status': 'REGISTERED_RECIPE_RUNTIME_ADMISSION_FROZEN', 'study_id': config['study_id'],
              'tier': 3, 'admitted': admission['admitted'], 'expected_models': admission['expected_models'],
              'engines': engines, 'addendum_manifest_sha256': file_sha(manifest), 'files': files}
    save(root / FREEZE, record, exclusive=True)
    os.chmod(root / FREEZE, 0o444)
    return record


def look_repaired(root, record):
    """{'stage/<file>': the hash its look repairs end on} (gate.look_repaired)."""
    return {'stage/' + rel: sha for rel, sha in gate.look_repaired(root, record).items()}


def check_frozen(root):
    """Every frozen file holds its frozen bytes, or for one of this unit's analysis files the bytes on which its logged
    look repairs end, and the interpreter is the frozen one."""
    root = Path(root)
    record = load(root / FREEZE)
    stage = cfg.stage_root()
    repaired = look_repaired(root, record)
    if file_sha(gate.manifest_path(stage)) != record['addendum_manifest_sha256']:
        raise GateError('Frozen bytes changed: the addendum\'s manifest')
    for rel, expected in record['files'].items():
        path = stage / rel[len('stage/'):] if rel.startswith('stage/') else root / rel
        actual = file_sha(path) if path.is_file() else None
        if actual is None or (actual != expected and actual != repaired.get(rel)):
            raise GateError('Frozen bytes changed: ' + rel)
    environment = load(root / 'environment.json')
    if environment['python'].split()[0] != sys.version.split()[0]:
        raise GateError('Python version differs from the freeze')
    return record


def deposit(root, config, *, request=None, token=None):
    """Deposit the runtime freeze record on the component and read it back by hash (344-47); where it was uploaded by
    hand it is found by its hash."""
    root = Path(root)
    if (root / DEPOSIT).exists():
        return load(root / DEPOSIT)
    node = gate.read_confirmation(root)['registered_from']
    out = osf.deposit(node, [root / FREEZE], request=request, token=token)
    record = {'freeze_sha256': file_sha(root / FREEZE), 'component': node, 'deposited': out, 'utc': now()}
    save(root / DEPOSIT, record, exclusive=True)
    return record


def authorisation(root):
    """Before the first study call: the deposit record names this freeze."""
    root = Path(root)
    if not (root / DEPOSIT).exists():
        raise GateError('The runtime freeze deposit record is absent; deposit the freeze on the component before the first study call')
    record = load(root / DEPOSIT)
    if record.get('freeze_sha256') != file_sha(root / FREEZE):
        raise GateError('The deposit record refers to another runtime freeze')
    return record
