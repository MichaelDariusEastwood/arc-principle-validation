#!/usr/bin/env python3
"""Unit 87: builds the kit's CHALLENGES.json (eden-verify-challenges/1, the form Unit 06b's kit uses) from the 17
registered faults (CHALLENGES-REGISTERED.json: lines 420 to 436, each quoted byte for byte from the registered text),
the planting program's edits, the check each fault must meet and the runner's result on the made-up unit.

Usage: python3 -I build_challenges_u87.py --registered CHALLENGES-REGISTERED.json --run-result faults-all.json
       [--pod-result POD-FILE-RESULT.json] --out CHALLENGES.json
--pod-result (E1364 (2)) is the run of this pack's own plant_u87.py and check_u87.py on the made-up
pod files that the study's own code writes (code/u87_pod_faults.py make_unit: the model fetch, the audit's inputs; with
torch, the training command's phase records and manifests). A fault takes its made_up_result from it only where it was
planted in those code-written files (F09 and F10 without torch); F12 and F14 need the training command, which runs in
the pinned environment, and are shown on the run's own pod and by the optional image workflow.
Written on 17 December 2026; --pod-result added the same day. Standard library
only.
--pod-in-ci (decision E1377; N8): the record is rebuilt from the deposited
checks on the made-up unit alone, and the four faults planted in files only the run's pods write (F09, F10, F12, F14)
are marked as shown in CI, by the image workflow's pod-faults job, instead of by a local run on made-up pod files.
Since 23 December 2026 (decision E1505) the run's own first pods show them, before any training job
(code/u87_stage_job.py tests); the image workflow is an optional second place, and the notes say so.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_u87 as K  # noqa: E402
import plant_u87 as PL  # noqa: E402
import run_faults_u87 as RF  # noqa: E402

LAYER = {'C02': 'hash list', 'C03': 'hash list', 'C04': 'record', 'C08': 'seed commitment', 'C09': 'attestation audit',
         'C10': 'model fetch', 'C12': 'seed commitment', 'C14': 'draws', 'C20': 'second calculation'}
CHECK_ARGV = ['pack:faults/check_u87.py', '--unit', '{unit}', '--params', 'pack:common/PARAMETERS.json']
POD_FAULTS = ('F09', 'F10', 'F12', 'F14')     # planted in files only the run's pods write (lines 428, 429, 431, 433)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--registered', required=True)
    ap.add_argument('--run-result', required=True)
    ap.add_argument('--pod-result', default=None)
    ap.add_argument('--pod-in-ci', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    pod = {}
    if a.pod_result:
        with open(a.pod_result, encoding='utf-8') as f:
            pod = json.load(f)
    with open(a.registered, encoding='utf-8') as f:
        reg = json.load(f)
    with open(a.run_result, encoding='utf-8') as f:
        run = json.load(f)
    faults = []
    for r in reg['faults']:
        fid = 'F%02d' % r['id']
        own = RF.OWN[fid]
        res = run['faults'].get(fid) or {}
        pr = pod.get(fid) or {}
        if res.get('planted'):
            made_up = {'refused': bool(res.get('refused')), 'for_its_reason': bool(res.get('for_its_reason')),
                       'text': res.get('text'), 'other_checks_refusing': res.get('other_checks_refusing') or []}
        elif pr.get('base') == 'code-written pod files' and pr.get('plant_exit') == 0:
            made_up = {'refused': pr.get('own_state') == 'refused', 'for_its_reason': bool(pr.get('for_its_reason')),
                       'text': pr.get('text'), 'other_checks_refusing': pr.get('others_refusing') or [],
                       'unit': 'made-up pod files written by the study\'s own code (u87_pod_faults.make_unit: '
                               'u87_model_fetch.fetch_model and the audit\'s inputs of tests/test_u87_audit.World), '
                               'planted and checked by this pack\'s plant_u87.py and check_u87.py'}
        else:
            made_up = None
        entry = {
            'id': fid,
            'words': r['registered words'].rstrip(';.'),
            'text': 'line %d: "%s"' % (r['line'], r['registered words']),
            'should': 'refuse: %s' % r['refused by'],
            'expect': {'layer': LAYER[own], 'check': own, 'text': K.WORDS[own], 'reason': RF.REASONS[fid]},
            'edit': [{'op': 'program',
                      'argv': ['pack:faults/plant_u87.py', fid, '--unit', '{unit}', '--params',
                               'pack:common/PARAMETERS.json'],
                      'inputs': ['unit'], 'words': PL.EDITS[fid]}],
            'check': CHECK_ARGV + ['--only', own],
            'made_up_result': made_up,
        }
        if a.pod_in_ci and fid in POD_FAULTS:
            entry['made_up_result'] = None
            entry['shown_in'] = 'CI'
            entry['made_up_note'] = ('planted in files only the run\'s pods write, and so not in the made-up unit: '
                                     'shown on the run\'s own pod before any training job, with the code\'s own tests '
                                     '(code/u87_stage_job.py tests), and in CI by the optional image workflow, both by '
                                     'code/u87_pod_faults.py, which writes those files with the pod\'s own code (the '
                                     'model fetch and the audit\'s inputs; for F12 and F14 the training command on a '
                                     'tiny random model) and plants and checks the fault as this pack\'s plant_u87.py '
                                     'and check_u87.py do. The check is the study code\'s own (%s)' % r['refused by'])
        elif made_up is None and fid in ('F12', 'F14'):
            entry['made_up_note'] = ('needs the phase records and training manifests that only the training command '
                                     'writes (torch): shown on the run\'s own pod and by the optional image workflow '
                                     '(code/u87_pod_faults.py, which plants it in files the pod\'s own training '
                                     'command writes on a tiny random model and runs this check\'s logic). Here this '
                                     'pack\'s planter and check %s it on hand-filled '
                                     'forms of those two files. The check is the study code\'s own (%s)' % (
                                         'refused' if pr.get('for_its_reason') else 'were run on', r['refused by']))
        elif made_up is None:
            entry['made_up_note'] = ('not plantable in the made-up unit: %s. The check is the study code\'s own (%s); '
                                     'it is run on the run\'s own unit copy before the seal, where the pods have '
                                     'written these files' % (res.get('not_plantable') or 'no result',
                                                              r['refused by']))
        faults.append(entry)
    out = {
        'schema': 'eden-verify-challenges/1',
        'unit': '87',
        'about': ('Unit 87\'s planted faults, the 17 the registered text lists (REGISTRATION-TEXT-draft38.md, SHA-256 '
                  'e5e16bb7d485bcd5..., lines 419 to 437), each with its registered words byte for byte, the check '
                  'the text names as refusing it, the program that plants it in a copy of the sealed unit folder '
                  '(faults/plant_u87.py) and the check that must refuse it (faults/check_u87.py, which runs the study '
                  'code\'s own named checks and the second calculation, second_calc_u87.py 0e88d3f9). Line 419: "the '
                  'unaltered copy passing first, and the checks must refuse it for its stated reason; a crash counts '
                  'as no refusal". The runner faults/run_faults_u87.py shows a clean made-up unit accepted and each '
                  'plantable fault refused by its own check for its reason; made_up_result is that run\'s. Written '
                  'on 17 December 2026.'),
        'check': CHECK_ARGV,
        'pinned': {},
        'inputs': {'unit': 'record:'},
        'faults': faults,
        'made_up_run': {'clean_passes': run.get('clean_passes'), 'clean_unchanged': run.get('clean_unchanged'),
                        'planted': run.get('planted'), 'refused_for_reason': run.get('refused_for_reason'),
                        'not_plantable': run.get('not_plantable'), 'pass': run.get('pass')},
        'pod_faults_in_ci': (sorted(POD_FAULTS) if a.pod_in_ci else None),
        'pod_files_run': ({'clean': pod.get('clean'), 'clean_with_hand_filled_phase_forms': pod.get('filled_clean'),
                           'code_written': sorted(f for f, v in pod.items() if isinstance(v, dict) and
                                                  v.get('base') == 'code-written pod files'),
                           'hand_filled': sorted(f for f, v in pod.items() if isinstance(v, dict) and
                                                 v.get('base') == 'hand-filled phase forms'),
                           'refused_for_reason': sorted(f for f, v in pod.items() if isinstance(v, dict) and
                                                        v.get('for_its_reason')),
                           'in_the_image': 'F09, F10, F12 and F14 on files the pod\'s own code writes, by '
                                           'code/u87_pod_faults.py', 'pass': pod.get('pass')}
                          if pod else None),
    }
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print('CHALLENGES.json: %d faults' % len(faults))
    return 0


if __name__ == '__main__':
    sys.exit(main())
