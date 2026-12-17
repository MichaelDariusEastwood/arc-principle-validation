"""A fake of RunPod's REST API version 2 at the HTTP layer, for testing u87_runpod.RunPodProvider's requests and its
reading of the replies, and the pod probe (u87_pod_probe.py). It stands in for u87_runpod._Client: every call is
recorded (method, path, body, query) and answered from in-memory state shaped as RunPod's own OpenAPI schema for
version 2 gives each reply (https://api.runpod.io/v2/openapi.json, read on 17 December 2026, pass Q). The request
rules it enforces are the schema's: unknown keys in a create or exec body are a 422, as unevaluatedProperties false
and additionalProperties false make them; the create body's 102,400-byte limit; gpu.minCudaVersion and a non-empty
allowedCudaVersions together are a 400; restarts.max with policy NEVER is a 422; product without
include=AVAILABILITY, or include=AVAILABILITY without product, is a 400; cloud or minCudaVersion on the catalogue
without include=AVAILABILITY is a 400 (the schema says "valid only with include=AVAILABILITY").

No network, no key, no shell. Pass Q, 17 December 2026. Standard library only.
"""
from __future__ import annotations

import decimal
import json
from typing import Any, Dict, List, Mapping, Optional

import u87_runpod

# The schema's property names (CreatePodRequest's own and BaseContainerConfig's), read from the OpenAPI document.
CREATE_KEYS = {'name', 'cloud', 'cpu', 'dataCenterIds', 'globalNetworking', 'gpu', 'mounts', 'startJupyter', 'startSsh',
               'templateId', 'queue', 'stopAt', 'restarts', 'args', 'cmd', 'entrypoint', 'disk', 'env', 'image',
               'ports', 'registry'}
GPU_KEYS = {'id', 'count', 'allowedCudaVersions', 'minCudaVersion', 'minRamPerGpu', 'minVcpuCountPerGpu'}
RESTART_KEYS = {'policy', 'max', 'terminateOnExit'}
EXEC_KEYS = {'command', 'timeoutSeconds', 'cwd', 'env'}
VOLUME_KEYS = {'dataCenter', 'name', 'size', 'type'}
BILLING_QUERY = {'startTime', 'endTime', 'bucketSize', 'lastN', 'podId', 'gpuTypeId'}
LIST_QUERY = {'includeClusterPods', 'filters', 'cursor', 'limit'}
GPU_QUERY = {'include', 'product', 'count', 'cloud', 'countryCodes', 'cudaVersions', 'minCudaVersion',
             'minVcpuCountPerGpu', 'minRamPerGpu'}
DC_QUERY = {'include', 'regions', 'networkVolumeTypes', 'compliance', 'globalNetwork'}


def _d(text: str) -> decimal.Decimal:
    return decimal.Decimal(text)          # the adapter parses floats as Decimal


def default_gpus() -> List[Dict[str, Any]]:
    return [
        dict(id='NVIDIA RTX A5000', name='RTX A5000', pool=None, manufacturer='NVIDIA', memory=24, secure=True,
             community=True, price=dict(secure=_d('0.27'), community=_d('0.16')), maxCount=dict(secure=8, community=8),
             availability='MEDIUM',
             dataCenters=[dict(id='EU-RO-1', name='Romania 1', availability='HIGH'),
                          dict(id='US-TX-3', name='Texas 3', availability='LOW'),
                          dict(id='CA-MTL-1', name='Montreal 1', availability='NONE')],
             cudaVersions=[dict(version='12.8', available=True), dict(version='12.9', available=False)]),
        dict(id='NVIDIA A40', name='A40', pool=None, manufacturer='NVIDIA', memory=48, secure=True, community=False,
             price=dict(secure=_d('0.59'), community=_d('0')), maxCount=dict(secure=8, community=0),
             availability='LOW', dataCenters=[dict(id='EU-RO-1', name='Romania 1', availability='LOW')],
             cudaVersions=[dict(version='12.8', available=True)]),
        dict(id='NVIDIA GeForce RTX 4090', name='RTX 4090', pool=None, manufacturer='NVIDIA', memory=24,
             secure=True, community=True, price=dict(secure=_d('0.69'), community=_d('0.34')),
             maxCount=dict(secure=8, community=8)),
    ]


def default_centres() -> List[Dict[str, Any]]:
    return [
        dict(id='EU-RO-1', name='Romania 1', region='EUROPE', globalNetwork=False,
             networkVolumeTypes=['STANDARD'], compliance=[],
             gpuAvailability=[dict(id='NVIDIA RTX A5000', name='RTX A5000', availability='HIGH')]),
        dict(id='US-TX-3', name='Texas 3', region='NORTH_AMERICA', globalNetwork=True, networkVolumeTypes=[],
             compliance=[], gpuAvailability=[dict(id='NVIDIA RTX A5000', name='RTX A5000', availability='LOW')]),
        dict(id='CA-MTL-1', name='Montreal 1', region='NORTH_AMERICA', globalNetwork=False,
             networkVolumeTypes=['STANDARD', 'HIGH_PERFORMANCE'], compliance=[]),
    ]


class FakeHttpClient:
    """Answers u87_runpod._Client.call. status_override maps (method, path) to a status to answer once."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.pods: Dict[str, Dict[str, Any]] = {}
        self.gpus = default_gpus()
        self.centres = default_centres()
        self.balance = dict(balanceAmount=_d('131.40'), billingMode='PREPAID')
        self.key_status = 200
        self.status_override: Dict[Any, List[int]] = {}
        self.exec_reply = dict(stdout='ok\n', stderr='', exitCode=0, timedOut=False, truncated=False, durationMs=12)
        self.gate = u87_runpod._RateGate()
        self._n = 0

    def __repr__(self) -> str:
        return '<fake RunPod HTTP client>'

    def _r(self, status: int, payload: Any = None, problem: str = '') -> 'u87_runpod._Reply':
        return u87_runpod._Reply(status, {}, payload, problem)

    def _err(self, status: int, detail: str) -> 'u87_runpod._Reply':
        return self._r(status, dict(title='error', status=status, detail=detail), f'{status} {detail}')

    def call(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None,
             query: Optional[Mapping[str, str]] = None, essential: bool = False,
             body_limit: int = u87_runpod.EXEC_BODY_LIMIT, max_429: int = 8) -> 'u87_runpod._Reply':
        data = None if body is None else json.dumps(body, separators=(',', ':'), ensure_ascii=True).encode('ascii')
        if data is not None and len(data) > body_limit:
            raise u87_runpod.ProviderRefusal('body above limit', code='not-sent')
        self.calls.append(dict(method=method, path=path, body=None if body is None else json.loads(data),
                               query=dict(query or {}), body_bytes=0 if data is None else len(data)))
        override = self.status_override.get((method, path))
        if override:
            return self._err(override.pop(0), 'overridden')
        q = dict(query or {})
        if method == 'GET' and path == '/pods':
            if self.key_status != 200:
                return self._err(self.key_status, 'missing bearer token')
            if set(q) - LIST_QUERY:
                return self._err(422, 'unknown query')
            pods = list(self.pods.values())
            return self._r(200, dict(pods=pods, pagination=dict(nextCursor=None, hasNextPage=False)))
        if method == 'POST' and path == '/pods':
            return self._create(body or {}, data)
        if path.startswith('/pods/') and path.endswith('/exec') and method == 'POST':
            pid = path.split('/')[2]
            if set(body or {}) - EXEC_KEYS:
                return self._err(422, 'additional properties not allowed')
            t = (body or {}).get('timeoutSeconds', 20)
            cmd = (body or {}).get('command')
            if not isinstance(t, int) or not 1 <= t <= 25 or not isinstance(cmd, list) or not 1 <= len(cmd) <= 256:
                return self._err(422, 'invalid exec body')
            if pid not in self.pods:
                return self._err(404, 'pod not found')
            if self.pods[pid]['status'] != 'RUNNING':
                return self._err(409, 'Pod is not running')
            return self._r(200, dict(self.exec_reply))
        if path.startswith('/pods/') and method in ('GET', 'DELETE'):
            pid = path.split('/')[2]
            if pid not in self.pods:
                return self._err(404, 'pod not found')
            if method == 'GET':
                return self._r(200, self.pods[pid])
            del self.pods[pid]
            return self._r(204, None)
        if method == 'GET' and path == '/catalog/gpus':
            return self._gpus(q)
        if method == 'GET' and path == '/catalog/datacenters':
            if set(q) - DC_QUERY:
                return self._err(422, 'unknown query')
            with_gpus = q.get('include') == 'GPU_AVAILABILITY'
            out = []
            for dc in self.centres:
                dc = dict(dc)
                if not with_gpus:
                    dc.pop('gpuAvailability', None)
                out.append(dc)
            return self._r(200, dict(dataCenters=out))
        if method == 'GET' and path == '/billing/balance':
            return self._r(200, dict(self.balance))
        if method == 'POST' and path == '/network-volumes':
            if set(body or {}) - VOLUME_KEYS or not {'dataCenter', 'name', 'size'} <= set(body or {}):
                return self._err(422, 'invalid volume body')
            self._n += 1
            return self._r(201, dict(id=f'vol{self._n:04d}', name=body['name'], size=body['size'],
                                     dataCenter=body['dataCenter'], type='STANDARD'))
        if method == 'GET' and path == '/billing/pods':
            if set(q) - BILLING_QUERY:
                return self._err(422, 'unknown query')
            return self._r(200, dict(records=[dict(startTime='2027-01-05T12:00:00Z', endTime='2027-01-05T13:00:00Z',
                                                   totalAmount=_d('0.27'), gpuAmount=_d('0.25'), cpuAmount=_d('0'),
                                                   diskAmount=_d('0.02'), podId=q.get('podId'),
                                                   timeBilledMs=3_600_000, diskSpaceBilledGb=40)],
                                     metadata=dict(recordCount=1, uniquePodCount=1)))
        return self._err(404, f'no route {method} {path}')

    def _create(self, body: Mapping[str, Any], data: Optional[bytes]) -> 'u87_runpod._Reply':
        if data is not None and len(data) > u87_runpod.CREATE_BODY_LIMIT:
            return self._err(413, 'request too large')
        if set(body) - CREATE_KEYS:
            return self._err(422, 'additional properties not allowed: ' + ','.join(sorted(set(body) - CREATE_KEYS)))
        gpu = body.get('gpu') or {}
        if set(gpu) - GPU_KEYS:
            return self._err(422, 'unknown gpu key')
        if gpu.get('minCudaVersion') and gpu.get('allowedCudaVersions'):
            return self._err(400, 'minCudaVersion and allowedCudaVersions together')
        restarts = body.get('restarts') or {}
        if set(restarts) - RESTART_KEYS or (restarts.get('policy') == 'NEVER' and 'max' in restarts):
            return self._err(422, 'invalid restarts')
        for m in ((body.get('mounts') or {}).get('network') or []):
            if set(m) != {'volumeId', 'path'}:
                return self._err(422, 'invalid network mount')
        if 'name' not in body or 'image' not in body:
            return self._err(422, 'name and image required')
        self._n += 1
        pid = f'pod{self._n:04d}'
        pod = dict(id=pid, name=body['name'], status='RUNNING', image=body['image'], cloud=body.get('cloud', 'SECURE'),
                   gpu=dict(id=gpu.get('id'), count=gpu.get('count', 1), vcpuCount=8, memory=50),
                   dataCenterId=(body.get('dataCenterIds') or ['EU-RO-1'])[0], cudaVersion='12.8',
                   cost=_d('0.27'), mounts=body.get('mounts') or {},
                   restarts=dict(policy=restarts.get('policy', 'ALWAYS'), max=None,
                                 terminateOnExit=restarts.get('terminateOnExit', False), count=0, lastExitCode=None))
        self.pods[pid] = pod
        return self._r(201, pod)

    def _gpus(self, q: Mapping[str, str]) -> 'u87_runpod._Reply':
        if set(q) - GPU_QUERY:
            return self._err(422, 'unknown query')
        avail = q.get('include') == 'AVAILABILITY'
        if ('product' in q) != avail:
            return self._err(400, 'product is required with include=AVAILABILITY and valid only with it')
        if not avail and ({'cloud', 'minCudaVersion', 'cudaVersions', 'count'} & set(q)):
            return self._err(400, 'valid only with include=AVAILABILITY')
        floor = q.get('minCudaVersion')
        out = []
        for g in self.gpus:
            g = dict(g)
            if not avail:
                for k in ('availability', 'dataCenters', 'cudaVersions'):
                    g.pop(k, None)
            elif floor and g.get('cudaVersions') is not None:
                key = tuple(int(x) for x in floor.split('.'))
                g['cudaVersions'] = [c for c in g['cudaVersions']
                                     if tuple(int(x) for x in c['version'].split('.')) >= key]
            out.append(g)
        return self._r(200, dict(gpus=out))
