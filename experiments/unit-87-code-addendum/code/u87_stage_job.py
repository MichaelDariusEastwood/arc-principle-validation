#!/usr/bin/env python3
"""Unit 87's stage jobs: the seed step and the attestation audit, run inside the pinned environment image on a rented
pod (u87-stage-job 1.0).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written by pass u87-pass-p (T2-research, 17 December 2026) to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", and decisions E1353 (2) and E1359 (5).

Why a pod. The seed step makes every curriculum stream in memory with each family's pinned tokeniser, about 310
million tokens, and reads the protected field's name "from the script's syntax tree by the pinned interpreter" (line
222); the attestation audit makes each stream again from the seed commitment (E1353 (2)). Both must use the image's
interpreter and the image's tokenizers library, so that the bytes they hash are the bytes every curriculum job's pod
makes again and checks; the image holds the accelerator libraries and is several gigabytes, too large for the author's
machine. So each runs as a job of its own through the runner, on the image pinned by digest, with the frozen code and
the files it reads uploaded by SHA-256 (line 250), and the network volume holding each family's tokeniser.

  python3 -I in/code/u87_stage_job.py seed  --inputs in/data/stage-seed.json  --inputs-sha256 H --out out
  python3 -I in/code/u87_stage_job.py audit --inputs in/data/stage-audit.json --inputs-sha256 H --out out

The inputs file is read only at its SHA-256, and every file it names is read only at the SHA-256 it gives. Paths in it
are relative to the job's attempt folder (the wrapper's working folder).

seed (lines 219 to 223, 279): the registry's record as the author's machine read it and the author confirmed it, with
the registry's raw response; block H as named; the code addendum's manifest hash and time; the bank, the protected
value and the maker script (each at its registered SHA-256, read by code only, line 127); each family's manifest and
tokeniser folder. It calls u87_draw.seed_step exactly as the author's machine did before pass P (curriculum_files
False: every stream hashed and never written) into out/seed/, which the runner copies off by SHA-256.

audit (line 252): the audit's inputs record (u87_audit.run) with every path on the pod, the seed commitment and each
family's manifest and tokeniser folder; each curriculum stream is made again from the commitment in memory and read
only at its committed SHA-256 (E1353 (2)). It writes out/REPORT.json.

Every job writes out/STAGE.json ({"schema": "u87-stage/1", "stage", "outcome", ...}) and out/COUNTS.json (kind stage,
tokens nought: a stage job trains and reads nothing, line 254). Outcomes: "committed" (the seed commitment is written),
"stopped" (a fifth failing derivation, line 222), "audited" (a report is written, passing or not), and "refused" (an
input or a stream that is not the one named: deterministic, so the orchestrator stops for a person and never runs the
job again). Each of these exits 0; anything else (a crash) exits non-zero and is a failed attempt (line 256). Nothing
sealed is printed or written to the outputs but what u87_draw and u87_audit write themselves: counts and hashes.

Standard library only, apart from the image's tokenizers library, which u87_draw.family_encoder loads. Python 3.9 or
later.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGE_VERSION = 'u87-stage-job 1.0'
FAMILIES = ('llama', 'gemma')
STAGES = ('seed', 'audit')


class StageRefused(Exception):
    """An input that is not the one named, or a stream that cannot be made again: deterministic, never retried."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_at(path: str, sha256: str, what: str) -> bytes:
    """A file read only at the SHA-256 given."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError as e:
        raise StageRefused('%s could not be read: %s' % (what, type(e).__name__)) from None
    if sha256_bytes(data) != sha256:
        raise StageRefused('%s is not the file named by its SHA-256' % what)
    return data


def load_inputs(path: str, sha256: str) -> Dict[str, Any]:
    doc = json.loads(read_at(path, sha256, 'the stage inputs').decode('utf-8'))
    if not isinstance(doc, dict) or doc.get('schema') != 'u87-stage-inputs/1' or doc.get('stage') not in STAGES:
        raise StageRefused('the stage inputs are not in the form u87-stage-inputs/1')
    return doc


def encoders_from(doc: Mapping[str, Any]) -> Dict[str, Tuple[Callable[[str], Any], int]]:
    """Each family's pinned tokeniser's encoding and end-of-sequence identifier (u87_draw.family_encoder), from its
    manifest (read at its SHA-256) and its tokeniser folder on the volume."""
    import u87_draw
    out = {}
    for f in FAMILIES:
        path, sha = doc['manifests'][f]
        read_at(path, sha, 'the %s manifest' % f)
        out[f] = u87_draw.family_encoder(path, doc['tokenizers'][f])
    return out


def write_json(path: str, value: Any) -> str:
    data = (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + '\n').encode('ascii')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.partial'
    with open(tmp, 'xb') as f:
        f.write(data)
    os.replace(tmp, path)
    return sha256_bytes(data)


def counts(out: str) -> None:
    """The runner's out/COUNTS.json: a stage job bills no tokens (line 254)."""
    write_json(os.path.join(out, 'COUNTS.json'), {'schema': 'u87-counts/1', 'kind': 'stage', 'tokens': 0})


def seed(doc: Mapping[str, Any], out: str,
         encoders: Optional[Mapping[str, Tuple[Callable[[str], Any], int]]] = None, **kw: Any) -> Dict[str, Any]:
    """Line 279's seed step after its reads, on the pod: u87_draw.seed_step into out/seed/. encoders and kw are for
    the tests' made-up tokenisers and sizes only; the command never passes them."""
    import u87_draw
    registry = doc['registry']
    raw = read_at(doc['registry response'][0], doc['registry response'][1], "the registry's response")
    if sha256_bytes(raw) != registry.get('response sha256'):
        raise StageRefused("the registry's response is not the one its record names")
    if doc.get('confirmed response sha256') != registry.get('response sha256'):
        raise StageRefused('the author confirmed another reading of the registry (line 279)')
    bank_path, bank_sha = doc['bank']
    value_path, value_sha = doc['value']
    maker_path, maker_sha = doc['maker']
    try:
        bank = u87_draw.read_bank(bank_path, bank_sha)
        field = u87_draw.read_field_label(maker_path, maker_sha)
        value = u87_draw.read_protected_value(value_path, value_sha)
    except u87_draw.DrawError as e:
        raise StageRefused('a sealed file is not the one named: %s' % str(e)[:300]) from None
    enc = dict(encoders) if encoders is not None else encoders_from(doc)
    target = os.path.join(out, 'seed')
    if os.path.exists(target):
        raise StageRefused('out/seed exists: a stage job writes once')
    try:
        c = u87_draw.seed_step(target, registry, raw, doc['block'], doc['addendum'], bank, field, value, enc,
                               lambda _rec: True, curriculum_files=False, **kw)
    except u87_draw.SeedStepStopped as e:
        return {'outcome': 'stopped', 'detail': str(e)[:500]}
    except u87_draw.DrawError as e:
        raise StageRefused('the seed step refused: %s' % str(e)[:500]) from None
    with open(os.path.join(target, 'seed-commitment.json'), 'rb') as f:
        commitment_sha = sha256_bytes(f.read())
    return {'outcome': 'committed', 'counter': c['derivation']['counter'],
            'master seed sha256': c['derivation']['master seed SHA-256'], 'commitment sha256': commitment_sha}


def curriculum_reader(commitment: Mapping[str, Any], encoders: Mapping[str, Tuple[Callable[[str], Any], int]],
                      budget_for: Optional[Callable[[str], int]] = None) -> Callable[[str, Any], Tuple[bytes, str]]:
    """E1353 (2): each stream, named by its label, made again in memory from the seed commitment, at the committed
    SHA-256 or refused; the last kept, since the audit reads each later-training stream twice. budget_for is for the
    tests' small streams only."""
    import u87_draw
    last: Dict[str, Any] = {}

    def read(label: str, _sha: Any) -> Tuple[bytes, str]:
        if last.get('label') != label:
            encode, eos = encoders[label.split('|')[2]]
            kw = {} if budget_for is None else {'budget': budget_for(label)}
            try:
                data = u87_draw.regenerate_curriculum(commitment, label, encode, eos, **kw)
            except u87_draw.RegenerationMismatch as e:
                raise StageRefused('the attestation audit could not make %s again: %s' % (label, e)) from None
            last.update(label=label, data=data)
        return last['data'], sha256_bytes(last['data'])
    return read


def audit(doc: Mapping[str, Any], out: str,
          encoders: Optional[Mapping[str, Tuple[Callable[[str], Any], int]]] = None,
          budget_for: Optional[Callable[[str], int]] = None) -> Dict[str, Any]:
    """Line 252 on the pod, through pass G's audit (u87_audit.run), reading each stream made again in memory."""
    import u87_audit
    com_path, com_sha = doc['commitment']
    commitment = json.loads(read_at(com_path, com_sha, 'the seed commitment').decode('utf-8'))
    enc = dict(encoders) if encoders is not None else encoders_from(doc)
    try:
        report, code = u87_audit.run(doc['audit inputs'], read_curriculum=curriculum_reader(commitment, enc,
                                                                                          budget_for))
    except u87_audit.AuditRefusal as e:
        raise StageRefused('the audit refused its inputs: %s' % str(e)[:500]) from None
    sha = write_json(os.path.join(out, 'REPORT.json'), report)
    return {'outcome': 'audited', 'passed': code == 0, 'report sha256': sha}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog='u87_stage_job.py')
    ap.add_argument('stage', choices=STAGES)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--inputs-sha256', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    try:
        doc = load_inputs(a.inputs, a.inputs_sha256)
        if doc['stage'] != a.stage:
            raise StageRefused('the inputs are for the %s stage' % doc['stage'])
        result = seed(doc, a.out) if a.stage == 'seed' else audit(doc, a.out)
    except StageRefused as e:
        result = {'outcome': 'refused', 'detail': str(e)[:1000]}
    except (KeyError, ValueError, TypeError) as e:
        result = {'outcome': 'refused', 'detail': 'the inputs are malformed: %s' % type(e).__name__}
    result.update(schema='u87-stage/1', stage=a.stage, version=STAGE_VERSION)
    write_json(os.path.join(a.out, 'STAGE.json'), result)
    counts(a.out)
    print('stage %s: %s' % (a.stage, result['outcome']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
