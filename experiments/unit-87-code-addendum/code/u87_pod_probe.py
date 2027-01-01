#!/usr/bin/env python3
"""Unit 87's pod probe: the author runs it once before the seal, in his own terminal, with his RunPod key in
RUNPOD_API_KEY (read from his keychain by its label, never typed). It is paid-free and creates nothing: five GET
requests to RunPod's REST API version 2, each documented in RunPod's own OpenAPI schema
(https://api.runpod.io/v2/openapi.json, read on 17 December 2026):

  1  GET /v2/pods?limit=1                  the key reaches the API (HTTP 200); nothing of the listing is kept
  2  GET /v2/catalog/gpus                  both cards line 246 names are in the catalogue, each with its memory,
                                           Secure Cloud flag and list price for one card
  3  GET /v2/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&minCudaVersion=12.8
                                           each card's pod availability on hosts of CUDA 12.8 or later, by data
                                           centre, and the CUDA versions offered with whether each has capacity now
  4  GET /v2/catalog/datacenters?include=GPU_AVAILABILITY
                                           each data centre's network volume tiers (empty means none)
  5  GET /v2/billing/balance               the account's balance in US dollars and its billing mode

It answers the run config's open question (the data centre of the network volume, E1327 q15): a data centre is
usable when it supports network volumes and offers the RTX A5000 to pods on CUDA 12.8 hosts at an availability
other than NONE (line 246; E1331 (5)). With --data-centre it judges that one; without, it lists every usable one.
Its report also names the environment every pod is made with, as the frozen code beside it pins it (u87_image_lock.json:
the published image by its digest, and requirements.lock by its SHA-256; lines 184, 188, 210), so that the author sees
both before he makes the volume.

What it does not do: create a pod, run a command on one, or make the network volume. The probe's paid part is
u87_orchestrate.py probe (decision E1505), which needs the volume and the run config: it installs the environment
once, shows how long a job takes to start on each card and to be sent a ladder's file, before any training job is paid
for, and rehearses there every one of the code's own tests that makes no model (lines 39, 278 and 407: the probe trains
and reads none, even a made-up one). Its pods are reserved and counted by the run's spending journal.

Output: a JSON report (schema u87-pod-probe/1) written to --out, its SHA-256 printed, and one line
'POD PROBE: PASS' or 'POD PROBE: FAIL: reasons'. Exit 0 PASS, 1 FAIL, 2 the probe could not read RunPod. The key is
never printed, logged or written. The balance is printed because the bench's balance read-back records it.

Usage: python3 -I u87_pod_probe.py --out PATH [--data-centre ID] [--key-env RUNPOD_API_KEY]

Standard library only. Written on 17 December 2026; the environment's names added on 23 December
2026.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from u87_provider import ProviderError, ProviderRefusal  # noqa: E402

SCHEMA = 'u87-pod-probe/1'
PRIMARY_CARD = 'NVIDIA RTX A5000'      # line 246: one RTX A5000 of 24 GB a job (u87_calibrate.PRIMARY_CARD)
FALLBACK_CARD = 'NVIDIA A40'           # line 246: Secure Cloud A40 of 48 GB, by the memory check (FALLBACK_CARD)
CARDS = (PRIMARY_CARD, FALLBACK_CARD)
MIN_CUDA = '12.8'                      # E1331 (5)
SOURCE = 'https://api.runpod.io/v2/openapi.json (read 2026-12-17, SHA-256 d804bceb517f15d0)'


def environment() -> Dict[str, str]:
    """The published image and the lock of the frozen code beside this file (E1505)."""
    with open(os.path.join(HERE, 'u87_image_lock.json'), encoding='utf-8') as f:
        lock = json.load(f)
    return {'image': lock['environment_image']['reference'],
            'requirements lock sha256': lock['requirements_lock']['sha256']}


def usable_centres(avail: Dict[str, Any], centres: List[Dict[str, Any]], card: str) -> List[Dict[str, Any]]:
    """Data centres that support network volumes and offer CARD to pods on hosts at or above the CUDA floor at an
    availability other than NONE. The card's own per-centre list (already scoped to the floor) decides the
    availability; the centre's network volume tiers decide the volume."""
    entry = avail.get('cards', {}).get(card) or {}
    vols = {c['id']: c for c in centres}
    out = []
    for dc in entry.get('data_centres') or []:
        info = vols.get(dc['id'])
        if dc['availability'] in ('LOW', 'MEDIUM', 'HIGH') and info is not None and info['network_volume_types']:
            out.append(dict(id=dc['id'], name=info['name'], region=info['region'], availability=dc['availability'],
                            network_volume_types=info['network_volume_types']))
    return out


def probe(provider: Any, data_centre: Optional[str] = None, cards: Sequence[str] = CARDS,
          min_cuda: str = MIN_CUDA, now: Optional[str] = None) -> Dict[str, Any]:
    """Run the five reads through PROVIDER (a u87_runpod.RunPodProvider, or the tests' fake) and judge them."""
    reasons: List[str] = []
    report: Dict[str, Any] = dict(schema=SCHEMA, read_utc=now or datetime.datetime.now(datetime.timezone.utc)
                                  .strftime('%Y-%m-%dT%H:%M:%SZ'), source=SOURCE, min_cuda_version=min_cuda,
                                  cards=list(cards), data_centre_asked=data_centre, creates_nothing=True,
                                  environment=environment())
    status = provider.key_reaches_api()
    report['key_status'] = status
    if status != 200:
        reasons.append(f'the key did not reach the API (HTTP {status}; 401 or 403 means the key is not valid)')
        report.update(verdict='FAIL', reasons=reasons)
        return report
    catalogue = {}
    for card in cards:
        try:
            catalogue[card] = provider.catalogue_card(card)
        except ProviderRefusal:
            catalogue[card] = None
            reasons.append(f'{card} is not in RunPod\'s card catalogue')
        else:
            if not catalogue[card].get('secure'):
                reasons.append(f'{card} is not offered on Secure Cloud')
    report['catalogue'] = catalogue
    avail = provider.availability(cards, min_cuda)
    centres = provider.data_centres()
    report['availability'] = avail
    report['data_centres_with_volumes'] = sorted(c['id'] for c in centres if c['network_volume_types'])
    usable = {card: usable_centres(avail, centres, card) for card in cards}
    report['usable'] = usable
    primary = cards[0]
    entry = avail['cards'].get(primary) or {}
    report['primary_cuda_versions'] = entry.get('cuda_versions') or []
    if not entry.get('listed'):
        reasons.append(f'{primary} has no pod availability on Secure Cloud hosts of CUDA {min_cuda} or later')
    if data_centre is not None:
        known = {c['id'] for c in centres}
        chosen = [u for u in usable[primary] if u['id'] == data_centre]
        report['data_centre_usable'] = bool(chosen)
        if data_centre not in known:
            reasons.append(f'{data_centre} is not one of RunPod\'s data centres')
        elif not chosen:
            reasons.append(f'{data_centre} does not offer {primary} to pods on CUDA {min_cuda} hosts with network '
                           'volumes now')
        fallback = [u for c in cards[1:] for u in usable[c] if u['id'] == data_centre]
        report['data_centre_fallback_usable'] = bool(fallback)
    elif not usable[primary]:
        reasons.append(f'no data centre offers {primary} to pods on CUDA {min_cuda} hosts with network volumes now')
    try:
        bal = provider.balance()
    except (ProviderError, ProviderRefusal) as e:
        report['balance'] = None
        reasons.append(f'the balance could not be read ({e})')
    else:
        report['balance'] = dict(usd=f"{bal['balance_micro'] / 1_000_000:.2f}", billing_mode=bal['billing_mode'])
    report.update(verdict='PASS' if not reasons else 'FAIL', reasons=reasons)
    return report


def write_report(report: Dict[str, Any], path: str) -> str:
    data = (json.dumps(report, indent=1, sort_keys=True, ensure_ascii=True) + '\n').encode('ascii')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Unit 87 pod probe: five free reads of RunPod; creates nothing')
    ap.add_argument('--out', required=True, help='where the JSON report is written (a new file)')
    ap.add_argument('--data-centre', default=None, help='the data centre the network volume will be made in')
    ap.add_argument('--key-env', default='RUNPOD_API_KEY')
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        print(f'REFUSED: {args.out} exists; name a new file', file=sys.stderr)
        return 2
    import u87_runpod
    try:
        provider = u87_runpod.RunPodProvider(args.key_env)
        report = probe(provider, args.data_centre)
    except (ProviderError, ProviderRefusal) as e:
        print(f'POD PROBE: could not read RunPod: {e}', file=sys.stderr)
        return 2
    digest = write_report(report, args.out)
    for card, rows in report.get('usable', {}).items():
        print(f'{card}: usable data centres (network volumes, CUDA {report["min_cuda_version"]}+): '
              + (', '.join(f"{r['id']} ({r['availability']})" for r in rows) or 'none'))
    if report.get('balance'):
        print(f'balance: USD {report["balance"]["usd"]} ({report["balance"]["billing_mode"]})')
    print(f'every pod is made from {report["environment"]["image"]}, with requirements.lock at SHA-256 '
          f'{report["environment"]["requirements lock sha256"]}')
    print(f'report: {args.out} sha256 {digest}')
    print('POD PROBE: PASS' if report['verdict'] == 'PASS' else 'POD PROBE: FAIL: ' + '; '.join(report['reasons']))
    return 0 if report['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
