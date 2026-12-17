#!/usr/bin/env python3
"""The RunPod adapter for Unit 87's runner: RunPod's REST API, version 2, through the standard library alone.

Every detail below is from RunPod's official public documentation, read on 6 December 2026 (FOR-T2.md lists each
page). Version 1 of the REST API was retired on 15 November 2026; this adapter uses version 2 only.

Checked again on 17 December 2026 (pass Q, FOR-T2-Q.md) against RunPod's own OpenAPI schema for version 2,
https://api.runpod.io/v2/openapi.json (openapi 3.1.0, info.version 2.0.0, read at 17:21Z, SHA-256 d804bceb517f...),
and the reference at https://docs.runpod.io/api-reference/overview. Three changes followed:
  create        gpu.minCudaVersion "12.8" (the image's CUDA 12.8 wheels need a host of at least that version,
                E1331 (5)); and restarts {policy NEVER, terminateOnExit true}, because RunPod's default restart
                policy is ALWAYS: without it the first process's exit would restart the container, and with it its
                own timers, so a pod whose self-termination failed would run on and bill
  catalogue     GET /catalog/gpus is read with no query: its cloud parameter is "valid only with
                include=AVAILABILITY"; availability() reads include=AVAILABILITY&product=POD&cloud=SECURE with a
                minCudaVersion floor (gpus[].availability, dataCenters[], cudaVersions[]), for the pod probe only
  data centres  GET /catalog/datacenters?include=GPU_AVAILABILITY: networkVolumeTypes (empty means no network
                volume) and gpuAvailability, for the pod probe only

  root          https://api.runpod.io/v2, with Authorization: Bearer <key>
  create        POST /pods: name, image, cloud SECURE, gpu {id, count}, dataCenterIds, disk, mounts.network,
                env, entrypoint and cmd; unknown keys are refused, the body is at most 102,400 bytes; 201 on success
  get           GET /pods/{id}: status PROVISIONING, STARTING, RUNNING, EXITED, ERROR or TERMINATED; cost is the
                pod's hourly compute rate in USD; 404 when not found
  list          GET /pods, cursor-paginated (limit up to 1000, pagination.nextCursor, hasNextPage)
  terminate     DELETE /pods/{id}: 204; permanent; a network volume is only detached, never deleted; the pod no
                longer appears in the list
  exec          POST /pods/{id}/exec: command as an argv of 1 to 256 arguments of at most 4,096 characters, never
                through a shell; env of up to 64 variables (values at most 16,384 characters) for this command only;
                timeoutSeconds 1 to 25; stdout and stderr each capped at 1 MiB; body at most 1 MiB. No SSH key,
                public IP or exposed port is needed
  catalogue     GET /catalog/gpus: id, memory in GB, price.secure in USD an hour for one card
  balance       GET /billing/balance: balanceAmount in USD and billingMode PREPAID or POSTPAID
  volumes       POST /network-volumes (name, size 10 to 4096 GB, dataCenter); GET /network-volumes/{id}
  billing       GET /billing/pods?podId=...: totalAmount in USD and timeBilledMs per time bucket
  rate limits   per user, in minute, hour and day windows, read from the RateLimit header ("minute";r=..;t=..);
                429 carries Retry-After in seconds; a create that may have succeeded is checked in the list
                before anything is sent again

On-demand only. Version 2 has no spot or interruptible pod ('Spot Pods ... v2: None'), and network volumes exist only
on Secure Cloud, so every pod this adapter makes is on demand on Secure Cloud, as The route requires.

The first process of every pod is a small Python program (u87_pid1.py): it reaps finished processes, asks RunPod to
terminate its own pod (with the pod-scoped key RunPod sets inside every pod) once self_end_after_seconds have passed,
and exits at exit_after_seconds whatever happens. It is the instance's own guard against a runner that died; the
runner on the author's machine stays the first to terminate every pod, and its sweep the second.

The key is read once from the environment variable the caller names (RUNPOD_API_KEY by default). It is never
printed, logged, written or sent anywhere but in the Authorization header to api.runpod.io, and secret_values hands it
to the journal's guard so that no record can carry it. No proxy is used and no redirect is followed.

Standard library only. Python 3.9 or later. Written for T2-research on 6 December 2026 and not yet run (Gate Zero).
"""
from __future__ import annotations

import decimal
import http.client
import json
import os
import random
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from u87_money import decimal_usd_to_micro
from u87_provider import (ERROR, EXITED, RUNNING, STARTING, TERMINATED, UNKNOWN, AcceleratorProvider,
                          CapacityUnavailable, ExecTransfer, InstanceGone, InstanceRequest, InstanceState,
                          OutcomeUnknown, ProviderError, ProviderRefusal, RunResult)

API_ROOT = 'https://api.runpod.io/v2'
USER_AGENT = 'eden-u87-run/0.1'          # no email address and no personal identifier (the lab's privacy rule)
CREATE_BODY_LIMIT = 102_400
EXEC_BODY_LIMIT = 1_048_576
EXEC_ARGS_MAX, EXEC_ARG_CHARS, EXEC_ENV_MAX, EXEC_ENV_VALUE_CHARS = 256, 4096, 64, 16384
RESPONSE_LIMIT = 16 * 1024 * 1024
ESSENTIAL_RESERVE = 5                    # requests kept back in every rate window for terminations and their checks
POD_ID = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
POD_NAME = re.compile(r'^[a-z0-9][a-z0-9-]{2,62}$')
ENV_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,127}$')
STATUS_MAP = {'PROVISIONING': STARTING, 'STARTING': STARTING, 'RUNNING': RUNNING, 'EXITED': EXITED,
              'ERROR': ERROR, 'TERMINATED': TERMINATED}
NONESSENTIAL_MAX_WAIT = 300.0            # a call that is not a termination never waits longer on a spent window
CUDA_VERSION = re.compile(r'^\d+\.\d+$')  # major.minor, as gpu.minCudaVersion takes it on create
MIN_CUDA_VERSION = '12.8'                # the image's wheels are built for CUDA 12.8 (E1331 (5))
AVAILABILITY_LEVELS = ('NONE', 'LOW', 'MEDIUM', 'HIGH')
# The first process exits at exit_after_seconds; RunPod's default policy (ALWAYS) would restart it. NEVER with
# terminateOnExit ends the pod with its first process (schema PodRestartPolicy; a network volume is only detached).
RESTARTS = {'policy': 'NEVER', 'terminateOnExit': True}

# The first process of every pod, kept as its own file beside this one so that it is read as code: its text is sent
# as the pod's entrypoint (python3 -c <text> <self_end_after_seconds> <exit_after_seconds>).
PID1_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'u87_pid1.py')
PID1_MAX_CHARS = 4000


def _pid1_program() -> str:
    fd = os.open(PID1_FILE, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        raw = f.read(PID1_MAX_CHARS + 1)
    if len(raw) > PID1_MAX_CHARS or b'\x00' in raw:
        raise ProviderRefusal('the first-process program is above its size or holds a NUL')
    return raw.decode('ascii')


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """The API never redirects; a redirect is refused rather than followed, so the key goes nowhere else."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


class _Reply:
    __slots__ = ('status', 'headers', 'payload', 'problem')

    def __init__(self, status: Optional[int], headers: Any, payload: Any, problem: str) -> None:
        self.status = status             # None when no HTTP status came back (a network failure)
        self.headers = headers
        self.payload = payload
        self.problem = problem           # a short description, never a header or the key


class _RateGate:
    """One gate for every call of this process, since every /v2 route draws on the same per-user quota. It reads the
    RateLimit header after every reply, keeps ESSENTIAL_RESERVE requests of every window for terminations and their
    checks, and waits out Retry-After on a 429."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: Dict[str, Tuple[int, float]] = {}   # name: (requests left, monotonic time of its reset)
        self._hold_until = 0.0

    def observe(self, headers: Any) -> None:
        value = headers.get('RateLimit') if headers is not None else None
        if not value:
            return
        now = time.monotonic()
        with self._lock:
            for entry in str(value).split(','):
                fields = [f.strip() for f in entry.split(';')]
                name = fields[0].strip('"') if fields else ''
                params = dict(f.split('=', 1) for f in fields[1:] if '=' in f)
                try:
                    left, reset = int(params['r']), int(params['t'])
                except (KeyError, ValueError):
                    continue
                self._windows[name] = (left, now + max(reset, 0))

    def hold(self, seconds: float) -> None:
        with self._lock:
            self._hold_until = max(self._hold_until, time.monotonic() + max(seconds, 0.0) + random.uniform(0.0, 1.0))

    def wait(self, essential: bool) -> None:
        """Wait until a call may be sent. A call that is not essential and would wait longer than
        NONESSENTIAL_MAX_WAIT raises instead, so that a runner never sits on a billing pod behind a spent window;
        its deadline then brings the termination, which is essential and has its reserve."""
        floor = 0 if essential else ESSENTIAL_RESERVE
        while True:
            now = time.monotonic()
            with self._lock:
                until = self._hold_until
                for left, reset in self._windows.values():
                    if left <= floor and reset > now:
                        until = max(until, reset)
            if until <= now:
                return
            if not essential and until - now > NONESSENTIAL_MAX_WAIT:
                raise ProviderError(f'RunPod\'s rate window is spent for {int(until - now)} seconds more',
                                    transient=True, status=429, code='not-sent')
            time.sleep(min(until - now, 5.0))


def _retry_after(headers: Any) -> float:
    try:
        return float(int(str(headers.get('Retry-After')).strip()))
    except (TypeError, ValueError, AttributeError):
        return 5.0


def _backoff(attempt: int) -> None:
    time.sleep(min(2 ** attempt, 30) + random.uniform(0.0, 1.0))


class _Client:
    def __init__(self, key: str, root: str = API_ROOT, timeout: float = 60.0) -> None:
        self._key = key
        self._root = root
        self._timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects(),
                                                   urllib.request.HTTPSHandler(context=ssl.create_default_context()))
        self.gate = _RateGate()

    def __repr__(self) -> str:
        return '<RunPod client>'

    def call(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None,
             query: Optional[Mapping[str, str]] = None, essential: bool = False, body_limit: int = EXEC_BODY_LIMIT,
             max_429: int = 8) -> _Reply:
        url = self._root + path + ('?' + urllib.parse.urlencode(query) if query else '')
        data = None if body is None else json.dumps(body, separators=(',', ':'), ensure_ascii=True).encode('ascii')
        if data is not None and len(data) > body_limit:
            raise ProviderRefusal(f'a {method} {path} body of {len(data)} bytes is above the {body_limit} allowed',
                                  code='not-sent')
        for attempt in range(max_429 + 1):
            self.gate.wait(essential)
            req = urllib.request.Request(url, data=data, method=method)
            req.add_unredirected_header('Authorization', 'Bearer ' + self._key)
            req.add_header('Accept', 'application/json')
            req.add_header('User-Agent', USER_AGENT)
            if data is not None:
                req.add_header('Content-Type', 'application/json')
            try:
                with self._opener.open(req, timeout=self._timeout) as resp:
                    status, headers, raw = resp.status, resp.headers, resp.read(RESPONSE_LIMIT + 1)
            except urllib.error.HTTPError as e:
                status, headers = e.code, e.headers
                try:
                    raw = e.read(RESPONSE_LIMIT + 1)
                except (http.client.HTTPException, OSError):
                    raw = b''
                finally:
                    e.close()
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                return _Reply(None, None, None, f'no reply ({type(e).__name__})')
            self.gate.observe(headers)
            if status == 429 and attempt < max_429:
                self.gate.hold(_retry_after(headers))
                continue
            if len(raw) > RESPONSE_LIMIT:
                return _Reply(status, headers, None, 'a reply above the size the adapter reads')
            payload: Any = None
            if raw:
                try:
                    payload = json.loads(raw.decode('utf-8'), parse_float=decimal.Decimal)
                except (UnicodeDecodeError, ValueError):
                    return _Reply(status, headers, None, 'a reply that is not JSON')
            problem = ''
            if status >= 400 and isinstance(payload, Mapping):
                problem = ' '.join(str(payload.get(k) or '') for k in ('code', 'title', 'detail')).strip()[:300]
            return _Reply(status, headers, payload, problem)
        return _Reply(429, None, None, 'rate limited past every wait')


def _decimal(value: Any) -> Optional[decimal.Decimal]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return decimal.Decimal(value)
    if isinstance(value, decimal.Decimal) and value.is_finite():
        return value
    return None


class RunPodProvider(ExecTransfer, AcceleratorProvider):
    """RunPod, Secure Cloud, on demand, through the REST API version 2."""

    name = 'runpod'
    required_cloud = 'SECURE'

    def __init__(self, key_env_name: str = 'RUNPOD_API_KEY', pid1_python: str = 'python3',
                 min_cuda_version: str = MIN_CUDA_VERSION) -> None:
        if not ENV_NAME.match(key_env_name):
            raise ProviderRefusal('the key is named by an environment variable name')
        if not isinstance(min_cuda_version, str) or not CUDA_VERSION.match(min_cuda_version):
            raise ProviderRefusal('the CUDA floor is written major.minor')
        self.min_cuda_version = min_cuda_version
        key = os.environ.get(key_env_name, '')
        if not key:
            raise ProviderRefusal(f'the environment variable {key_env_name} is not set; the caller sets it from the '
                                  'keychain, and the key is never typed here')
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in key):
            raise ProviderRefusal(f'the value of {key_env_name} holds a space or a control character')
        self.key_env_name = key_env_name
        self.pid1_python = pid1_python
        self._pid1 = _pid1_program()
        self._client = _Client(key)
        self._secret = key

    def __repr__(self) -> str:
        return '<RunPodProvider>'

    def secret_values(self) -> List[str]:
        """For the journal's guard only (Journal.guard_secret), so that no record can ever carry the key."""
        return [self._secret]

    # ------------------------------------------------------------------ instances

    def create(self, request: InstanceRequest) -> InstanceState:
        try:
            body = self._create_body(request)
        except ProviderRefusal as e:
            raise ProviderRefusal(str(e), code='not-sent') from None    # refused here; nothing reached RunPod
        reply = self._client.call('POST', '/pods', body, body_limit=CREATE_BODY_LIMIT)
        if reply.status == 201 and isinstance(reply.payload, Mapping):
            return self._state(reply.payload)
        if reply.status is None or reply.status >= 500 or (reply.status == 201 and not isinstance(reply.payload,
                                                                                                    Mapping)):
            return self._recover_created(request.name)
        if reply.status == 202:
            raise ProviderRefusal('RunPod queued the pod instead of creating it, which the runner never asks for; the '
                                  'sweep will terminate it if it appears', status=202)
        if reply.status == 402:
            raise ProviderRefusal(f'RunPod refused the pod for want of balance: {reply.problem}', status=402)
        if reply.status == 409:
            raise CapacityUnavailable(f'RunPod refused the pod for an account limit: {reply.problem}', transient=True,
                                      status=409, code=self._code(reply))
        if reply.status == 400:
            raise CapacityUnavailable(f'RunPod refused the pod (no capacity, or a request rule): {reply.problem}',
                                      transient=True, status=400, code=self._code(reply))
        raise ProviderRefusal(f'RunPod refused the pod: {reply.status} {reply.problem}', status=reply.status,
                              code=self._code(reply))

    def _create_body(self, request: InstanceRequest) -> Dict[str, Any]:
        if not POD_NAME.match(request.name):
            raise ProviderRefusal(f'{request.name!r} is not a pod name the runner gives')
        if not request.card or not isinstance(request.card, str):
            raise ProviderRefusal('a pod names its card')
        if not 1 <= request.card_count <= 8:
            raise ProviderRefusal('a pod has between one and eight cards')
        if not request.image or any(ch.isspace() for ch in request.image):
            raise ProviderRefusal('a pod names its image')
        if not 1 <= request.container_disk_gb <= 4096:
            raise ProviderRefusal('a pod\'s container disk is between 1 and 4096 GB')
        if not 60 <= request.self_end_after_seconds < request.exit_after_seconds:
            raise ProviderRefusal('a pod ends itself after at least a minute, and exits after it has asked to end')
        body: Dict[str, Any] = {
            'name': request.name,
            'image': request.image,
            'cloud': 'SECURE',
            'gpu': {'id': request.card, 'count': request.card_count, 'minCudaVersion': self.min_cuda_version},
            'disk': request.container_disk_gb,
            'entrypoint': [self.pid1_python, '-c', self._pid1],
            'cmd': [str(request.self_end_after_seconds), str(request.exit_after_seconds)],
            'restarts': dict(RESTARTS),
        }
        if request.data_centre:
            body['dataCenterIds'] = [request.data_centre]
        if request.volume_id:
            if not request.volume_mount or not request.volume_mount.startswith('/'):
                raise ProviderRefusal('a network volume is mounted at an absolute path, which RunPod never defaults')
            body['mounts'] = {'network': [{'volumeId': request.volume_id, 'path': request.volume_mount}]}
        if request.env:
            env = {}
            for name, value in request.env:
                if not ENV_NAME.match(name) or name.startswith('RUNPOD_'):
                    raise ProviderRefusal(f'{name!r} cannot be set on a pod')
                env[name] = str(value)
            body['env'] = env
        return body

    def _recover_created(self, name: str) -> InstanceState:
        """A create whose outcome is unknown is never sent again: the provider's own list settles it by the name."""
        for pause in (0, 20, 40):
            time.sleep(pause)
            try:
                found = [s for s in self.list_instances() if s.name == name]
            except ProviderError:
                continue
            if len(found) == 1:
                return found[0]
            if len(found) > 1:
                for state in found:
                    self.terminate(state.instance_id)
                raise ProviderRefusal(f'{len(found)} pods carry the one name {name}; each was asked to terminate')
        raise OutcomeUnknown(f'the create request for {name} had no clear reply, and no pod of that name is listed')

    def get(self, instance_id: str) -> Optional[InstanceState]:
        self._check_id(instance_id)
        for attempt in range(6):
            reply = self._client.call('GET', f'/pods/{instance_id}', essential=True)
            if reply.status == 200 and isinstance(reply.payload, Mapping):
                return self._state(reply.payload)
            if reply.status == 404:
                return None
            if reply.status in (401, 403):
                raise ProviderRefusal(f'RunPod refused to describe pod {instance_id}: {reply.problem}',
                                      status=reply.status)
            _backoff(attempt)
        raise ProviderError(f'pod {instance_id} could not be described', transient=True)

    def list_instances(self) -> List[InstanceState]:
        out: List[InstanceState] = []
        cursor: Optional[str] = None
        for _ in range(100):
            query = {'limit': '1000'}
            if cursor:
                query['cursor'] = cursor
            for attempt in range(6):
                reply = self._client.call('GET', '/pods', query=query, essential=True)
                if reply.status == 200 and isinstance(reply.payload, Mapping):
                    break
                if reply.status in (401, 403, 422):
                    raise ProviderRefusal(f'RunPod refused the list of pods: {reply.problem}', status=reply.status)
                _backoff(attempt)
            else:
                raise ProviderError('the list of pods could not be read', transient=True)
            for pod in reply.payload.get('pods') or []:
                if isinstance(pod, Mapping) and isinstance(pod.get('id'), str):
                    out.append(self._state(pod))
            page = reply.payload.get('pagination') or {}
            cursor = page.get('nextCursor') if page.get('hasNextPage') else None
            if not cursor:
                return out
        raise ProviderError('the list of pods ran past 100 pages', transient=False)

    def terminate(self, instance_id: str) -> None:
        self._check_id(instance_id)
        for attempt in range(8):
            reply = self._client.call('DELETE', f'/pods/{instance_id}', essential=True)
            if reply.status in (200, 204, 404):
                return
            if reply.status in (401, 403, 409):
                raise ProviderRefusal(f'RunPod refused to terminate pod {instance_id}: {reply.problem}',
                                      status=reply.status)
            _backoff(attempt)
        raise ProviderError(f'pod {instance_id} was asked to terminate eight times without a clear answer',
                            transient=True)

    # ------------------------------------------------------------------ commands on a pod

    def run(self, instance_id: str, argv: Sequence[str], env: Optional[Mapping[str, str]] = None,
            timeout_seconds: int = 20) -> RunResult:
        self._check_id(instance_id)
        argv = list(argv)
        if not 1 <= len(argv) <= EXEC_ARGS_MAX or not argv[0].strip():
            raise ProviderRefusal('a command is 1 to 256 arguments, the first naming a program')
        for arg in argv:
            if not isinstance(arg, str) or len(arg) > EXEC_ARG_CHARS or '\x00' in arg:
                raise ProviderRefusal('each argument is text of at most 4,096 characters, without NUL')
        body: Dict[str, Any] = {'command': argv, 'timeoutSeconds': max(1, min(int(timeout_seconds), 25))}
        if env:
            if len(env) > EXEC_ENV_MAX:
                raise ProviderRefusal('a command takes at most 64 environment variables')
            for name, value in env.items():
                if not ENV_NAME.match(name) or not isinstance(value, str) or len(value) > EXEC_ENV_VALUE_CHARS \
                        or '\x00' in value:
                    raise ProviderRefusal(f'the environment variable {name!r} cannot be passed to a command')
            body['env'] = dict(env)
        for attempt in range(6):
            reply = self._client.call('POST', f'/pods/{instance_id}/exec', body, body_limit=EXEC_BODY_LIMIT)
            if reply.status == 200 and isinstance(reply.payload, Mapping):
                p = reply.payload
                code = p.get('exitCode')
                return RunResult(exit_code=code if isinstance(code, int) and not isinstance(code, bool) else None,
                                 stdout=str(p.get('stdout') or ''), stderr=str(p.get('stderr') or ''),
                                 timed_out=bool(p.get('timedOut')), truncated=bool(p.get('truncated')),
                                 duration_ms=p.get('durationMs') if isinstance(p.get('durationMs'), int) else None)
            if reply.status == 404:
                raise InstanceGone(f'pod {instance_id} is gone', status=404)
            if reply.status in (409, 503):
                if reply.headers is None or reply.headers.get('Retry-After') is None:
                    raise ProviderError(f'pod {instance_id} is not running: {reply.problem}', transient=False,
                                        status=reply.status)
                self._client.gate.hold(_retry_after(reply.headers))
                continue
            if reply.status is None or reply.status in (429, 500, 502, 504):
                _backoff(attempt)        # every command the runner sends may safely run twice
                continue
            raise ProviderRefusal(f'RunPod refused a command on pod {instance_id}: {reply.status} {reply.problem}',
                                  status=reply.status)
        raise ProviderError(f'a command on pod {instance_id} failed six times', transient=True)

    # ------------------------------------------------------------------ the pre-flight's reads and the setup

    def catalogue_card(self, card: str) -> Dict[str, Any]:
        """The card's catalogue entry: memory in GB and the Secure Cloud list price for one card, in millionths of a
        dollar an hour. For the pre-flight's record beside the price the author reads on the day; never charged."""
        # No query: the schema's cloud parameter is valid only with include=AVAILABILITY (pass Q).
        reply = self._client.call('GET', '/catalog/gpus')
        if reply.status != 200 or not isinstance(reply.payload, Mapping):
            raise ProviderError(f'the card catalogue could not be read: {reply.status} {reply.problem}',
                                transient=True)
        for gpu in reply.payload.get('gpus') or []:
            if isinstance(gpu, Mapping) and gpu.get('id') == card:
                price = _decimal((gpu.get('price') or {}).get('secure'))
                return dict(card=card, memory_gb=gpu.get('memory'), secure=bool(gpu.get('secure')),
                            secure_price_micro_per_hour=decimal_usd_to_micro(price) if price is not None else None)
        raise ProviderRefusal(f'{card!r} is not in RunPod\'s card catalogue')

    def availability(self, cards: Sequence[str], min_cuda_version: Optional[str] = None) -> Dict[str, Any]:
        """For the pod probe only (creates nothing, costs nothing): each card's Secure Cloud pod availability on hosts
        of at least the CUDA floor, from GET /catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&
        minCudaVersion=F. Per card: whether it is listed, its availability (NONE, LOW, MEDIUM or HIGH), the data
        centres offering it in that configuration with their availability, and the CUDA versions offered with
        whether each has capacity now. A card the schema omits dataCenters for is unavailable everywhere."""
        floor = min_cuda_version or self.min_cuda_version
        if not CUDA_VERSION.match(floor):
            raise ProviderRefusal('the CUDA floor is written major.minor')
        reply = self._client.call('GET', '/catalog/gpus', query={'include': 'AVAILABILITY', 'product': 'POD',
                                                                 'cloud': 'SECURE', 'minCudaVersion': floor})
        if reply.status != 200 or not isinstance(reply.payload, Mapping):
            raise ProviderError(f'the card availability could not be read: {reply.status} {reply.problem}',
                                transient=True)
        listed = {g.get('id'): g for g in reply.payload.get('gpus') or [] if isinstance(g, Mapping)}
        out: Dict[str, Any] = {}
        for card in cards:
            g = listed.get(card)
            if g is None:
                out[card] = dict(listed=False)
                continue
            level = g.get('availability')
            centres = []
            for dc in g.get('dataCenters') or []:
                if isinstance(dc, Mapping) and isinstance(dc.get('id'), str):
                    lv = dc.get('availability')
                    centres.append(dict(id=dc['id'], availability=lv if lv in AVAILABILITY_LEVELS else 'UNKNOWN'))
            versions = []
            for cv in g.get('cudaVersions') or []:
                if isinstance(cv, Mapping) and isinstance(cv.get('version'), str):
                    versions.append(dict(version=cv['version'], available=cv.get('available') is True))
            out[card] = dict(listed=True, memory_gb=g.get('memory'),
                             availability=level if level in AVAILABILITY_LEVELS else 'UNKNOWN',
                             data_centres=centres, cuda_versions=versions)
        return dict(min_cuda_version=floor, cards=out)

    def data_centres(self) -> List[Dict[str, Any]]:
        """For the pod probe only: every data centre with the network volume tiers it supports (an empty list means
        none, so no pod there can mount the run's volume) and its GPU availability, from GET
        /catalog/datacenters?include=GPU_AVAILABILITY."""
        reply = self._client.call('GET', '/catalog/datacenters', query={'include': 'GPU_AVAILABILITY'})
        if reply.status != 200 or not isinstance(reply.payload, Mapping):
            raise ProviderError(f'the data centres could not be read: {reply.status} {reply.problem}',
                                transient=True)
        out = []
        for dc in reply.payload.get('dataCenters') or []:
            if not isinstance(dc, Mapping) or not isinstance(dc.get('id'), str):
                continue
            gpus = {}
            for g in dc.get('gpuAvailability') or []:
                if isinstance(g, Mapping) and isinstance(g.get('id'), str):
                    lv = g.get('availability')
                    gpus[g['id']] = lv if lv in AVAILABILITY_LEVELS else 'UNKNOWN'
            vols = [v for v in dc.get('networkVolumeTypes') or [] if isinstance(v, str)]
            out.append(dict(id=dc['id'], name=str(dc.get('name') or ''), region=str(dc.get('region') or ''),
                            network_volume_types=vols, gpus=gpus))
        return out

    def key_reaches_api(self) -> int:
        """For the pod probe only: the HTTP status of GET /pods with the key (200 when the key is valid). Nothing
        of the listing is returned."""
        reply = self._client.call('GET', '/pods', query={'limit': '1'})
        return reply.status if reply.status is not None else 0

    def balance(self) -> Dict[str, Any]:
        """The account's balance in millionths of a dollar and its billing mode, for the pre-flight only: the block
        check reads the journal, never a live balance (Starting and stopping rules)."""
        reply = self._client.call('GET', '/billing/balance')
        if reply.status != 200 or not isinstance(reply.payload, Mapping):
            raise ProviderError(f'the balance could not be read: {reply.status} {reply.problem}', transient=True)
        amount = _decimal(reply.payload.get('balanceAmount'))
        if amount is None:
            raise ProviderError('the balance came back without an amount', transient=False)
        negative = amount < 0
        micro = decimal_usd_to_micro(-amount if negative else amount)
        return dict(balance_micro=-micro if negative else micro, billing_mode=str(reply.payload.get('billingMode')))

    def create_volume(self, name: str, size_gb: int, data_centre: str) -> Dict[str, Any]:
        """A network volume, created once for a run (the engine's setup act). It is billed until it is deleted, and
        deleting it is the author's act after the deposits, never this code's."""
        if not POD_NAME.match(name) or not 10 <= size_gb <= 4096 or not data_centre:
            raise ProviderRefusal('a volume has a plain name, 10 to 4096 GB and a data centre')
        reply = self._client.call('POST', '/network-volumes', {'name': name, 'size': size_gb,
                                                              'dataCenter': data_centre})
        if reply.status == 201 and isinstance(reply.payload, Mapping):
            return dict(volume_id=reply.payload.get('id'), size_gb=reply.payload.get('size'),
                        data_centre=reply.payload.get('dataCenter'))
        raise ProviderRefusal(f'RunPod refused the network volume: {reply.status} {reply.problem}',
                              status=reply.status, code=self._code(reply))

    def get_volume(self, volume_id: str) -> Optional[Dict[str, Any]]:
        self._check_id(volume_id)
        reply = self._client.call('GET', f'/network-volumes/{volume_id}')
        if reply.status == 404:
            return None
        if reply.status != 200 or not isinstance(reply.payload, Mapping):
            raise ProviderError(f'volume {volume_id} could not be described: {reply.status} {reply.problem}',
                                transient=True)
        return dict(volume_id=reply.payload.get('id'), size_gb=reply.payload.get('size'),
                    data_centre=reply.payload.get('dataCenter'))

    def billed_for(self, instance_id: str, start_utc: str) -> Dict[str, Any]:
        """RunPod's own billing record for one pod since start_utc (RFC 3339), for reconciling the journal afterwards.
        A record only: the caps are enforced from the journal, and this figure may lag."""
        self._check_id(instance_id)
        reply = self._client.call('GET', '/billing/pods', query={'podId': instance_id, 'startTime': start_utc,
                                                                 'bucketSize': 'hour'})
        if reply.status != 200 or not isinstance(reply.payload, Mapping):
            raise ProviderError(f'the billing record could not be read: {reply.status} {reply.problem}',
                                transient=True)
        total, billed_ms = decimal.Decimal(0), 0
        for rec in reply.payload.get('records') or []:
            if isinstance(rec, Mapping) and rec.get('podId') == instance_id:
                total += _decimal(rec.get('totalAmount')) or decimal.Decimal(0)
                if isinstance(rec.get('timeBilledMs'), int):
                    billed_ms += rec['timeBilledMs']
        return dict(total_micro=decimal_usd_to_micro(total), time_billed_ms=billed_ms)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _check_id(value: str) -> None:
        if not isinstance(value, str) or not POD_ID.match(value):
            raise ProviderRefusal(f'{value!r} is not a RunPod identifier')

    @staticmethod
    def _code(reply: _Reply) -> Optional[str]:
        if isinstance(reply.payload, Mapping) and isinstance(reply.payload.get('code'), str):
            return reply.payload['code']
        return None

    @staticmethod
    def _state(pod: Mapping[str, Any]) -> InstanceState:
        raw = str(pod.get('status') or '')
        cost = _decimal(pod.get('cost'))
        gpu = pod.get('gpu') if isinstance(pod.get('gpu'), Mapping) else {}
        count = gpu.get('count')
        mounts = pod.get('mounts') if isinstance(pod.get('mounts'), Mapping) else {}
        volumes = []
        for m in mounts.get('network') or []:
            if isinstance(m, Mapping):
                volumes.append((str(m.get('volumeId') or ''), str(m.get('path') or '')))
        return InstanceState(
            instance_id=str(pod['id']), name=str(pod.get('name') or ''), status=STATUS_MAP.get(raw, UNKNOWN),
            raw_status=raw[:40], cost_micro_per_hour=decimal_usd_to_micro(cost) if cost is not None and cost >= 0
            else None, card=gpu.get('id') if isinstance(gpu.get('id'), str) else None,
            card_count=count if isinstance(count, int) and not isinstance(count, bool) else None,
            cloud=pod.get('cloud') if isinstance(pod.get('cloud'), str) else None,
            image=pod.get('image') if isinstance(pod.get('image'), str) else None,
            data_centre=pod.get('dataCenterId') if isinstance(pod.get('dataCenterId'), str) else None,
            volumes=tuple(volumes))
